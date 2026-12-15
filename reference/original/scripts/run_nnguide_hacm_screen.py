#!/usr/bin/env python
"""Zero-training Teacher-aligned NNGuide with hierarchical calibration."""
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
from mineral_ftof.fusion import (
    calibrated_boundary_margin,
    hierarchical_predicted_class_id_cdf,
)
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import LinearHead, logits
from mineral_ftof.nnguide import nnguide_score
from mineral_ftof.ovr import OVRHead, teacher_aligned_ovr_score

from run_pilot import extract, make_extractor


ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")
PRIMARY_METHOD = "oe_aligned_nnguide_hacm"


def _role(rows, role):
    return [row for row in rows if row["role"] == role]


def _hierarchical_maps(raw, predictions, classes):
    fallback_scores = np.concatenate((raw["calibration_id"], raw["threshold_id"]))
    fallback_predictions = np.concatenate(
        (predictions["calibration_id"], predictions["threshold_id"])
    )
    mapped = {}
    metadata = None
    for role in ROLES:
        mapped[role], current = hierarchical_predicted_class_id_cdf(
            raw["threshold_id"],
            predictions["threshold_id"],
            fallback_scores,
            fallback_predictions,
            raw[role],
            predictions[role],
            len(classes),
            min_count=20,
        )
        if metadata is not None and current != metadata:
            raise RuntimeError("Hierarchical references changed between roles")
        metadata = current
    return mapped, metadata, fallback_scores, fallback_predictions


def _calibrated_margin(raw, predictions, classes):
    quantile, metadata, fallback_scores, fallback_predictions = _hierarchical_maps(
        raw, predictions, classes
    )
    raw_threshold = id_threshold(raw["threshold_id"])
    boundaries, boundary_metadata = hierarchical_predicted_class_id_cdf(
        raw["threshold_id"],
        predictions["threshold_id"],
        fallback_scores,
        fallback_predictions,
        np.full(len(classes), raw_threshold, dtype=np.float64),
        np.arange(len(classes), dtype=np.int64),
        len(classes),
        min_count=20,
    )
    if boundary_metadata != metadata:
        raise RuntimeError("Score and boundary references differ")
    margin = {
        role: calibrated_boundary_margin(
            quantile[role], raw[role], predictions[role], boundaries, raw_threshold
        )
        for role in ROLES
    }
    for role in ROLES:
        if not np.array_equal(margin[role] >= 0.0, raw[role] >= raw_threshold):
            raise RuntimeError("Calibrated margin changed its raw operating decision")
    return margin, quantile, metadata, boundaries, raw_threshold


def _write_evidence(
    path,
    arrays,
    classes,
    predictions,
    aligned_raw,
    nnguide_raw,
    guidance,
    nearest_indices,
    memory_aligned,
    nnguide_quantile,
    boundaries,
    margin,
):
    fields = (
        "role", "path", "true_group", "teacher_class", "teacher_aligned_ovr",
        "nnguide_guidance", "nnguide_raw_id_score", "nearest_train_id_path",
        "nearest_train_id_class", "nearest_train_id_aligned_ovr",
        "predicted_class_id_quantile", "predicted_class_boundary_quantile",
        "calibrated_margin", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            for index in range(len(margin[role])):
                memory_index = int(nearest_indices[role][index])
                teacher_index = int(predictions[role][index])
                accepted = bool(margin[role][index] >= 0.0)
                teacher_class = classes[teacher_index]
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "teacher_class": teacher_class,
                    "teacher_aligned_ovr": float(aligned_raw[role][index]),
                    "nnguide_guidance": float(guidance[role][index]),
                    "nnguide_raw_id_score": float(nnguide_raw[role][index]),
                    "nearest_train_id_path": arrays["train_id"]["paths"][memory_index],
                    "nearest_train_id_class": arrays["train_id"]["names"][memory_index],
                    "nearest_train_id_aligned_ovr": float(memory_aligned[memory_index]),
                    "predicted_class_id_quantile": float(nnguide_quantile[role][index]),
                    "predicted_class_boundary_quantile": float(boundaries[teacher_index]),
                    "calibrated_margin": float(margin[role][index]),
                    "accepted_as_id": accepted,
                    "final_prediction": teacher_class if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-hacm", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_nnguide_hacm")
    parser.add_argument("--max-memory-per-class", type=int, default=1000)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    if args.max_memory_per_class != 1000 or args.knn_k != 10:
        raise RuntimeError("Frozen protocol requires memory cap 1000 and k=10")

    checkpoint_path = args.checkpoint.resolve()
    reference_path = args.reference_hacm.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    fold, seed = str(config["fold"]), int(config["seed"])
    if fold != "fold1" or seed != 42:
        raise RuntimeError("This frozen screen is restricted to Fold1/seed42")
    if int(config.get("oe_epochs", 0)) != 3:
        raise RuntimeError("NNGuide screen requires the audited OE=3 checkpoint")
    if config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint lacks the Test_OOD guard")
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only the audited DINOv2-B/14 checkpoint is supported")

    protocol_path = project / "docs/protocols_dev/NNGUIDE_HACM_SCREEN_PROTOCOL.md"
    manifest = args.manifest_dir / f"{fold}.csv"
    verify_manifest_lock(manifest, fold)
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != config["manifest_sha256"]:
        raise RuntimeError("Checkpoint and manifest hashes differ")
    weight_path = project / "weights/dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != config["dinov2_weight_sha256"]:
        raise RuntimeError("Checkpoint and DINOv2 weight hashes differ")

    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")
    train_rows = deterministic_limit(
        _role(rows, "train_id"),
        args.max_memory_per_class,
        "nnguide-hacm-v1:fold1:train-id",
    )
    role_rows = {role: _role(rows, role) for role in ROLES}
    if not train_rows or any(not values for values in role_rows.values()):
        raise RuntimeError("A required ID/evaluation role is empty")

    classes = list(checkpoint["classes"])
    manifest_classes = sorted({row["label"] for row in rows if row["role"] == "train_id"})
    if classes != manifest_classes:
        raise RuntimeError("Checkpoint class order differs from manifest")

    device = "cuda"
    backbone, transform = make_extractor("dinov2_vitb14", device)
    selected = inject_dinov2_qv_lora(
        backbone,
        last_blocks=4,
        rank=int(config["lora_rank"]),
        alpha=float(config["lora_alpha"]),
        dropout=float(config["lora_dropout"]),
    )
    if selected != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected LoRA blocks: {selected}")
    load_trainable_state_dict(backbone, checkpoint["backbone_trainable"])
    teacher = LinearHead(backbone.num_features, len(classes)).to(device)
    teacher.load_state_dict(checkpoint["teacher_head"])
    ovr = OVRHead(backbone.num_features, len(classes)).to(device)
    ovr.load_state_dict(checkpoint["ovr_head"])
    backbone.eval(); teacher.eval(); ovr.eval()

    arrays = {
        "train_id": extract(
            backbone,
            ManifestImageDataset(args.data_root, train_rows, transform),
            device,
            args.feature_batch_size,
            args.workers,
        )
    }
    arrays.update({
        role: extract(
            backbone,
            ManifestImageDataset(args.data_root, values, transform),
            device,
            args.feature_batch_size,
            args.workers,
        )
        for role, values in role_rows.items()
    })

    all_roles = ("train_id",) + ROLES
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in all_roles
    }
    ovr_logits = {role: logits(ovr, arrays[role]["features"], device) for role in all_roles}
    predictions = {role: teacher_logits[role].argmax(axis=1) for role in all_roles}
    aligned_raw = {
        role: teacher_aligned_ovr_score(ovr_logits[role], predictions[role])
        for role in all_roles
    }

    hacm_margin, _, _, _, _ = _calibrated_margin(
        {role: aligned_raw[role] for role in ROLES}, predictions, classes
    )

    nnguide_raw = {}
    guidance = {}
    nearest_indices = {}
    for role in ROLES:
        nnguide_raw[role], guidance[role], nearest_indices[role] = nnguide_score(
            arrays[role]["features"],
            aligned_raw[role],
            arrays["train_id"]["features"],
            aligned_raw["train_id"],
            k=args.knn_k,
            chunk_size=1024,
            device=device,
        )
    nnguide_margin, nnguide_quantile, nnguide_metadata, boundaries, raw_threshold = (
        _calibrated_margin(nnguide_raw, predictions, classes)
    )

    full_train = _role(rows, "train_id")
    train_counts = {name: sum(row["label"] == name for row in full_train) for name in classes}
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        : max(1, len(classes) // 3)
    ]
    methods = {
        "oe_hacm_recomputed": (hacm_margin, 0.0),
        "oe_aligned_nnguide_raw": (nnguide_raw, raw_threshold),
        PRIMARY_METHOD: (nnguide_margin, 0.0),
    }
    metrics = {}
    for name, (scores, threshold) in methods.items():
        metrics[name] = evaluate_method(
            name,
            scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold,
            classes, tail_classes,
        )

    reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference_payload["config"]["fold"] != fold or reference_payload["config"]["seed"] != seed:
        raise RuntimeError("Reference HACM fold/seed differs")
    reference = reference_payload["methods"]["oe_ovr_aligned_calibrated_margin"]
    baseline_keys = (
        "macro_far", "macro_auroc_id_positive", "standard_fpr95", "macro_f1_k1"
    )
    if any(
        abs(metrics["oe_hacm_recomputed"][key] - reference[key]) > 1e-10
        for key in baseline_keys
    ):
        raise RuntimeError("Recomputed HACM does not reproduce the audited reference")

    candidate = metrics[PRIMARY_METHOD]
    gains = {
        "macro_far": reference["macro_far"] - candidate["macro_far"],
        "macro_auroc_id_positive": (
            candidate["macro_auroc_id_positive"] - reference["macro_auroc_id_positive"]
        ),
        "standard_fpr95": reference["standard_fpr95"] - candidate["standard_fpr95"],
        "macro_f1_k1": candidate["macro_f1_k1"] - reference["macro_f1_k1"],
    }
    checks = {
        "macro_far_improves_5pp": gains["macro_far"] >= 0.05,
        "macro_auroc_improves_2pp": gains["macro_auroc_id_positive"] >= 0.02,
        "fpr95_improves_5pp": gains["standard_fpr95"] >= 0.05,
        "macro_f1_k1_within_0p5pp": gains["macro_f1_k1"] >= -0.005,
        "threshold_id_acceptance_94_to_96": (
            0.94 <= candidate["threshold_id_acceptance"] <= 0.96
        ),
    }

    resolved = {
        "protocol": "teacher-aligned-nnguide-hacm-screen-v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": _file_sha256(protocol_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "reference_hacm": str(reference_path),
        "reference_hacm_sha256": _file_sha256(reference_path),
        "manifest_sha256": manifest_sha,
        "implementation_sha256": {
            "runner": _file_sha256(Path(__file__).resolve()),
            "nnguide": _file_sha256(project / "src/mineral_ftof/nnguide.py"),
            "fusion": _file_sha256(project / "src/mineral_ftof/fusion.py"),
            "metrics": _file_sha256(project / "src/mineral_ftof/metrics.py"),
        },
        "fold": fold,
        "seed": seed,
        "memory_samples_per_class_cap": args.max_memory_per_class,
        "memory_sample_count": len(train_rows),
        "knn_k": args.knn_k,
        "base_confidence": "teacher-aligned sigmoid OvR",
        "nnguide_reference_metadata": {
            str(key): value for key, value in nnguide_metadata.items()
        },
        "threshold_rule": "hierarchical predicted-class calibrated margin >= 0",
        "forbidden_test_ood": True,
        "evidence_level": "consumed Fold1 development screen; not held-out evidence",
    }
    token = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:10]
    output = args.output_root / f"nnguide_hacm_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    _write_evidence(
        output / "nnguide_hacm_evidence.csv",
        arrays, classes, predictions, aligned_raw, nnguide_raw, guidance,
        nearest_indices, aligned_raw["train_id"], nnguide_quantile, boundaries,
        nnguide_margin,
    )
    payload = {
        "config": resolved,
        "methods": metrics,
        "primary_method": PRIMARY_METHOD,
        "gate": {"gains": gains, "checks": checks, "passed": all(checks.values())},
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, metric in metrics.items():
        print(
            f"{name:34s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} "
            f"K+1F1={metric['macro_f1_k1']:.4f}"
        )
    print("Gate:", json.dumps(payload["gate"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
