#!/usr/bin/env python
"""Minimal ReAct-Energy + predicted-class kNN screen on a DINOv2 LoRA checkpoint.

This is a development-only screen. It loads an existing DINOv2-B/14 LoRA
checkpoint produced by run_ovr_formal.py, extracts features for the same v23
roles, and compares traditional post-hoc detectors with a class-conditional
kNN veto:

    REC-kNN = min(ReAct-Energy ID quantile, predicted-class kNN ID quantile)

The candidate is therefore a conjunctive detector: a sample is accepted only
if both the global clipped-energy evidence and the local visual-manifold
evidence exceed their respective class-aware ID quantiles.

Test_OOD is forbidden by construction; only the audited v23 development folds
are evaluated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.fusion import empirical_id_cdf, predicted_class_id_cdf
from mineral_ftof.knn import predicted_class_knn_cosine
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import (
    LinearHead,
    fit_react_threshold,
    logits,
    max_logit_score,
    msp_score,
    negative_entropy_score,
    react_features,
    teacher_score,
)

from run_pilot import extract, make_extractor


ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")
PRIMARY_METHOD = "rec_knn"


def role_rows(rows, role, limit, namespace):
    return deterministic_limit([row for row in rows if row["role"] == role], limit, namespace)


def write_evidence(
    path,
    arrays,
    classes,
    predictions,
    react_energy_raw,
    react_energy_quantile,
    knn_raw,
    knn_quantile,
    nearest_indices,
    final_score,
    threshold,
):
    fields = (
        "role", "path", "true_group", "teacher_class",
        "react_energy_raw", "react_energy_quantile",
        "predicted_class_knn50_cosine", "knn_class_quantile",
        "nearest_train_id_path", "limiting_evidence",
        "rec_knn_score", "threshold", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            for index in range(len(final_score[role])):
                accepted = bool(final_score[role][index] >= threshold)
                teacher_class = classes[int(predictions[role][index])]
                energy_q = float(react_energy_quantile[role][index])
                knn_q = float(knn_quantile[role][index])
                limiting = "react_energy" if energy_q <= knn_q else "predicted_class_knn"
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "teacher_class": teacher_class,
                    "react_energy_raw": float(react_energy_raw[role][index]),
                    "react_energy_quantile": energy_q,
                    "predicted_class_knn50_cosine": float(knn_raw[role][index]),
                    "knn_class_quantile": knn_q,
                    "nearest_train_id_path": arrays["train_id"]["paths"][
                        int(nearest_indices[role][index])
                    ],
                    "limiting_evidence": limiting,
                    "rec_knn_score": float(final_score[role][index]),
                    "threshold": float(threshold),
                    "accepted_as_id": accepted,
                    "final_prediction": teacher_class if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v23")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/v23")
    parser.add_argument("--output-root", type=Path, default=project / "results/v23_screens/rec_knn_screen")
    parser.add_argument("--knn-k", type=int, default=50)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    fold = str(config["fold"])
    seed = int(config["seed"])
    if fold not in ("fold1", "fold2", "fold3"):
        raise RuntimeError(f"Unexpected fold in checkpoint: {fold}")
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only DINOv2-B/14 LoRA checkpoints are supported")
    if config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint lacks the Test_OOD guard")

    manifest = args.manifest_dir / f"{fold}.csv"
    verify_manifest_lock(manifest, fold)
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != config.get("manifest_sha256"):
        raise RuntimeError("Checkpoint and manifest hashes differ")
    weight_path = project / "weights" / "dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != config.get("dinov2_weight_sha256"):
        raise RuntimeError("Checkpoint and DINOv2 weight hashes differ")

    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")
    max_train = int(config.get("max_train_per_class", 300))
    max_eval = int(config.get("max_eval_per_class", 200))
    if max_train <= 0 or max_eval <= 0:
        raise RuntimeError("Checkpoint training/evaluation caps must be positive")
    selected_rows = {
        "train_id": role_rows(rows, "train_id", max_train, f"rec-knn-v1:{fold}:train-id"),
    }
    for role in ROLES:
        selected_rows[role] = role_rows(rows, role, max_eval, f"rec-knn-v1:{fold}:{role}")
    if any(not values for values in selected_rows.values()):
        raise RuntimeError("A required role is empty")

    classes = list(checkpoint["classes"])
    manifest_classes = sorted({row["label"] for row in rows if row["role"] == "train_id"})
    if classes != manifest_classes:
        raise RuntimeError("Checkpoint class order differs from manifest")
    train_label_counts = {}
    for row in selected_rows["train_id"]:
        train_label_counts[row["label"]] = train_label_counts.get(row["label"], 0) + 1
    tail_classes = sorted(classes, key=lambda name: (train_label_counts.get(name, 0), name))[
        : max(1, len(classes) // 3)
    ]

    device = "cuda"
    backbone, transform = make_extractor("dinov2_vitb14", device)
    selected_blocks = inject_dinov2_qv_lora(
        backbone,
        last_blocks=4,
        rank=int(config["lora_rank"]),
        alpha=float(config["lora_alpha"]),
        dropout=float(config["lora_dropout"]),
    )
    if selected_blocks != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected LoRA blocks: {selected_blocks}")
    load_trainable_state_dict(backbone, checkpoint["backbone_trainable"])
    teacher = LinearHead(backbone.num_features, len(classes)).to(device)
    teacher.load_state_dict(checkpoint["teacher_head"])
    backbone.eval()
    teacher.eval()

    arrays = {
        role: extract(
            backbone,
            ManifestImageDataset(args.data_root, values, transform),
            device,
            args.feature_batch_size,
            args.workers,
        )
        for role, values in selected_rows.items()
    }
    teacher_logits = {role: logits(teacher, arrays[role]["features"], device) for role in ROLES}
    predictions = {role: teacher_logits[role].argmax(axis=1) for role in ROLES}

    react_threshold = fit_react_threshold(
        arrays["train_id"]["features"], float(config.get("react_quantile", 0.90))
    )
    react_logits = {
        role: logits(
            teacher, react_features(arrays[role]["features"], react_threshold), device
        )
        for role in ROLES
    }

    knn_raw = {}
    nearest_indices = {}
    memory_counts = None
    for role in ROLES:
        knn_raw[role], nearest_indices[role], current_counts = predicted_class_knn_cosine(
            arrays[role]["features"],
            predictions[role],
            arrays["train_id"]["features"],
            arrays["train_id"]["labels"],
            len(classes),
            k=args.knn_k,
            chunk_size=1024,
            device=device,
        )
        if memory_counts is not None and current_counts != memory_counts:
            raise RuntimeError("kNN memory counts changed between roles")
        memory_counts = current_counts

    react_energy_raw = {role: teacher_score(react_logits[role]) for role in ROLES}
    react_energy_quantile = {
        role: empirical_id_cdf(react_energy_raw["calibration_id"], react_energy_raw[role])
        for role in ROLES
    }
    knn_quantile = {}
    knn_reference = None
    for role in ROLES:
        knn_quantile[role], current = predicted_class_id_cdf(
            knn_raw["threshold_id"],
            predictions["threshold_id"],
            knn_raw[role],
            predictions[role],
            len(classes),
            min_count=20,
        )
        if knn_reference is not None and current != knn_reference:
            raise RuntimeError("kNN reference counts changed between roles")
        knn_reference = current

    rec_knn = {
        role: np.minimum(react_energy_quantile[role], knn_quantile[role])
        for role in ROLES
    }
    methods = {
        "teacher_msp": ({role: msp_score(teacher_logits[role]) for role in ROLES}, predictions),
        "teacher_maxlogit": ({role: max_logit_score(teacher_logits[role]) for role in ROLES}, predictions),
        "teacher_negative_entropy": ({role: negative_entropy_score(teacher_logits[role]) for role in ROLES}, predictions),
        "teacher_energy": ({role: teacher_score(teacher_logits[role]) for role in ROLES}, predictions),
        "teacher_react_energy": (react_energy_raw, predictions),
        "predicted_class_knn": (knn_raw, predictions),
        PRIMARY_METHOD: (rec_knn, predictions),
    }

    payload_methods = {}
    for name, (score_map, pred_map) in methods.items():
        threshold = id_threshold(score_map["threshold_id"])
        payload_methods[name] = evaluate_method(
            name,
            score_map["threshold_id"],
            score_map["test_id"],
            score_map["ood_test"],
            arrays["ood_test"]["names"],
            arrays["test_id"]["labels"],
            pred_map["test_id"],
            pred_map["ood_test"],
            threshold,
            classes,
            tail_classes,
        )

    reference = payload_methods["teacher_react_energy"]
    candidate = payload_methods[PRIMARY_METHOD]
    gains = {
        "macro_far": reference["macro_far"] - candidate["macro_far"],
        "macro_auroc_id_positive": (
            candidate["macro_auroc_id_positive"] - reference["macro_auroc_id_positive"]
        ),
        "standard_fpr95": reference["standard_fpr95"] - candidate["standard_fpr95"],
        "macro_f1_k1": candidate["macro_f1_k1"] - reference["macro_f1_k1"],
    }
    gate = {
        "passed": bool(
            gains["macro_far"] >= 0.01
            and gains["macro_auroc_id_positive"] >= 0.0
            and gains["standard_fpr95"] >= 0.0
            and gains["macro_f1_k1"] >= -0.005
        ),
        "gains": gains,
    }
    payload = {
        "config": config,
        "fold": fold,
        "seed": seed,
        "classes": classes,
        "react_activation_threshold": react_threshold,
        "knn_k": args.knn_k,
        "memory_counts": {str(key): value for key, value in memory_counts.items()},
        "methods": payload_methods,
        "primary_method": PRIMARY_METHOD,
        "gate": gate,
        "forbidden_test_ood": True,
        "evidence_level": "development fold REC-kNN screen; not held-out Test_OOD",
    }
    output = args.output_root / (
        f"rec_knn_{fold}_seed{seed}_"
        f"{hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:10]}"
    )
    output.mkdir(parents=True, exist_ok=True)
    write_evidence(
        output / "rec_knn_evidence.csv",
        arrays,
        classes,
        predictions,
        react_energy_raw,
        react_energy_quantile,
        knn_raw,
        knn_quantile,
        nearest_indices,
        rec_knn,
        candidate["threshold"],
    )
    (output / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (output / "config.json").write_text(
        json.dumps(
            {key: value for key, value in payload.items() if key != "methods"},
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    for name, metric in payload_methods.items():
        print(f"{name:30s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"FPR95={metric['standard_fpr95']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f}")
    print("Gate:", json.dumps(gate))
    print(f"result: {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
