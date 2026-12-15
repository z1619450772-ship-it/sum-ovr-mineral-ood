#!/usr/bin/env python
"""Audited cross-state fusion of ID-only Energy and OE negative entropy."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, read_manifest
from mineral_ftof.fusion import (
    ecdf_fusion,
    empirical_id_cdf,
    energy_known_score,
    predicted_class_id_cdf,
)
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import (
    LinearHead,
    generalized_entropy_score,
    logits,
    negative_entropy_score,
)

from run_pilot import extract, make_extractor


ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")
ID_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
PRIMARY_ID_WEIGHT = 0.75
CLASS_CDF_WEIGHTS = (0.25, 0.50, 0.75)


def select_role(rows, role):
    return [row for row in rows if row["role"] == role]


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"config", "backbone_trainable", "teacher_head", "classes"}
    if not required.issubset(checkpoint):
        raise RuntimeError(f"Checkpoint lacks {sorted(required - checkpoint.keys())}")
    return checkpoint


def validate_pair(id_path, id_checkpoint, oe_path, oe_checkpoint):
    id_config = id_checkpoint["config"]
    oe_config = oe_checkpoint["config"]
    for field in ("fold", "seed", "manifest_sha256", "dinov2_weight_sha256", "backbone"):
        if id_config.get(field) != oe_config.get(field):
            raise RuntimeError(f"Checkpoint pair differs on {field}")
    if id_checkpoint["classes"] != oe_checkpoint["classes"]:
        raise RuntimeError("Checkpoint pair has different class order")
    if int(oe_config.get("oe_epochs", 0)) <= 0:
        raise RuntimeError("Exposure checkpoint is not OE-trained")
    if id_config.get("forbidden_test_ood") is not True or oe_config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Both checkpoints must certify the Test_OOD guard")
    if Path(oe_config.get("resume_teacher", "")).resolve() != id_path.resolve():
        raise RuntimeError("OE checkpoint was not resumed from the supplied ID checkpoint")
    if oe_config.get("resume_teacher_sha256") != _file_sha256(id_path):
        raise RuntimeError("OE parent hash does not match the supplied ID checkpoint")
    if id_config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only the audited DINOv2-B/14 pair is supported")


def extract_teacher_bundle(checkpoint, roles, data_root, device, batch_size, workers):
    config = checkpoint["config"]
    classes = list(checkpoint["classes"])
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
    backbone.eval()
    teacher.eval()

    arrays = {}
    output_logits = {}
    for role, role_rows in roles.items():
        array = extract(
            backbone,
            ManifestImageDataset(data_root, role_rows, transform),
            device,
            batch_size,
            workers,
        )
        output_logits[role] = logits(teacher, array["features"], device)
        arrays[role] = {
            "paths": array["paths"],
            "names": array["names"],
            "labels": array["labels"],
        }
    del teacher, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return arrays, output_logits


def score_bundle(reference, values):
    return {role: empirical_id_cdf(reference, value) for role, value in values.items()}


def assert_same_samples(left, right):
    for role in ROLES:
        if list(left[role]["paths"]) != list(right[role]["paths"]):
            raise RuntimeError(f"Model sample order differs for {role}")
        if list(left[role]["names"]) != list(right[role]["names"]):
            raise RuntimeError(f"Model labels differ for {role}")


def write_evidence(path, arrays, classes, id_predictions, raw_id, raw_oe,
                   id_quantiles, oe_quantiles, fused_scores, threshold):
    fields = (
        "role", "path", "true_group", "id_teacher_class", "id_energy_raw",
        "oe_negative_entropy_raw", "id_energy_quantile", "oe_entropy_quantile",
        "id_contribution", "oe_contribution", "branch_disagreement",
        "fused_id_score", "threshold", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            for index in range(len(fused_scores[role])):
                q_id = float(id_quantiles[role][index])
                q_oe = float(oe_quantiles[role][index])
                accepted = bool(fused_scores[role][index] >= threshold)
                predicted = classes[int(id_predictions[role][index])]
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "id_teacher_class": predicted,
                    "id_energy_raw": float(raw_id[role][index]),
                    "oe_negative_entropy_raw": float(raw_oe[role][index]),
                    "id_energy_quantile": q_id,
                    "oe_entropy_quantile": q_oe,
                    "id_contribution": PRIMARY_ID_WEIGHT * q_id,
                    "oe_contribution": (1.0 - PRIMARY_ID_WEIGHT) * q_oe,
                    "branch_disagreement": abs(q_id - q_oe),
                    "fused_id_score": float(fused_scores[role][index]),
                    "threshold": float(threshold),
                    "accepted_as_id": accepted,
                    "final_prediction": predicted if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--id-checkpoint", type=Path, required=True)
    parser.add_argument("--oe-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_preserved_exposure")
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    id_path = args.id_checkpoint.resolve()
    oe_path = args.oe_checkpoint.resolve()
    id_checkpoint = load_checkpoint(id_path)
    oe_checkpoint = load_checkpoint(oe_path)
    validate_pair(id_path, id_checkpoint, oe_path, oe_checkpoint)
    config = id_checkpoint["config"]
    fold = str(config["fold"])
    seed = int(config["seed"])

    protocol_path = project / "docs/protocols_dev/PRESERVED_EXPOSURE_PROTOCOL.md"
    gen_protocol_path = project / "docs/protocols_dev/GEN_SCREEN_PROTOCOL.md"
    class_energy_protocol_path = project / "docs/protocols_dev/CLASS_ENERGY_PROTOCOL.md"
    manifest = args.manifest_dir / f"{fold}.csv"
    verify_manifest_lock(manifest, fold)
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != config["manifest_sha256"]:
        raise RuntimeError("Checkpoint and current manifest hashes differ")
    weight_path = project / "weights" / "dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != config["dinov2_weight_sha256"]:
        raise RuntimeError("Checkpoint and DINOv2 weight hashes differ")
    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")
    roles = {role: select_role(rows, role) for role in ROLES}
    if any(not value for value in roles.values()):
        raise RuntimeError({role: len(value) for role, value in roles.items()})
    classes = list(id_checkpoint["classes"])
    if classes != sorted({row["label"] for row in rows if row["role"] == "train_id"}):
        raise RuntimeError("Checkpoint class order differs from manifest")

    id_arrays, id_logits = extract_teacher_bundle(
        id_checkpoint, roles, args.data_root, "cuda", args.feature_batch_size, args.workers
    )
    del id_checkpoint
    oe_arrays, oe_logits = extract_teacher_bundle(
        oe_checkpoint, roles, args.data_root, "cuda", args.feature_batch_size, args.workers
    )
    del oe_checkpoint
    assert_same_samples(id_arrays, oe_arrays)

    raw_id = {role: energy_known_score(id_logits[role]) for role in ROLES}
    raw_oe = {role: negative_entropy_score(oe_logits[role]) for role in ROLES}
    raw_oe_gen = {role: generalized_entropy_score(oe_logits[role], 0.1) for role in ROLES}
    q_id = score_bundle(raw_id["calibration_id"], raw_id)
    q_oe = score_bundle(raw_oe["calibration_id"], raw_oe)
    q_oe_gen = score_bundle(raw_oe_gen["calibration_id"], raw_oe_gen)
    id_predictions = {role: id_logits[role].argmax(axis=1) for role in ROLES}
    oe_predictions = {role: oe_logits[role].argmax(axis=1) for role in ("test_id", "ood_test")}
    class_energy = {}
    class_reference_counts = None
    for role in ROLES:
        mapped, counts = predicted_class_id_cdf(
            raw_id["calibration_id"], id_predictions["calibration_id"],
            raw_id[role], id_predictions[role], len(classes), min_count=20,
        )
        class_energy[role] = mapped
        if class_reference_counts is None:
            class_reference_counts = counts
        elif counts != class_reference_counts:
            raise RuntimeError("Class-reference counts changed across roles")
    train_counts = {
        name: sum(row["role"] == "train_id" and row["label"] == name for row in rows)
        for name in classes
    }
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        : max(1, len(classes) // 3)
    ]
    method_scores = {
        "id_energy_raw": raw_id,
        "id_energy_classcdf": class_energy,
        "oe_negative_entropy_raw": raw_oe,
        "oe_gen_g0.1_raw": raw_oe_gen,
    }
    # Shrink the classwise empirical CDF toward the global ID empirical CDF.
    # Both terms are fitted exclusively on Calibration-ID.
    for class_weight in CLASS_CDF_WEIGHTS:
        method_scores[f"id_energy_shrinkcdf_w{class_weight:.2f}"] = {
            role: ecdf_fusion(
                q_id[role], class_energy[role], 1.0 - class_weight
            )
            for role in ROLES
        }
    for id_weight in ID_WEIGHTS:
        method_scores[f"pefx_idw{id_weight:.2f}"] = {
            role: ecdf_fusion(q_id[role], q_oe[role], id_weight) for role in ROLES
        }
        method_scores[f"pefx_gen_idw{id_weight:.2f}"] = {
            role: ecdf_fusion(q_id[role], q_oe_gen[role], id_weight) for role in ROLES
        }

    methods = {}
    for name, scores in method_scores.items():
        threshold = id_threshold(scores["threshold_id"])
        predictions = oe_predictions if name.startswith("oe_") else id_predictions
        methods[name] = evaluate_method(
            name,
            scores["threshold_id"],
            scores["test_id"],
            scores["ood_test"],
            id_arrays["ood_test"]["names"],
            id_arrays["test_id"]["labels"],
            predictions["test_id"],
            predictions["ood_test"],
            threshold,
            classes,
            tail_classes,
        )

    primary_name = f"pefx_idw{PRIMARY_ID_WEIGHT:.2f}"
    primary = methods[primary_name]
    gate_checks = {
        "far_improves_1pp_vs_id_energy": primary["macro_far"] <= methods["id_energy_raw"]["macro_far"] - 0.01,
        "auroc_not_worse_vs_id_energy": primary["macro_auroc_id_positive"] >= methods["id_energy_raw"]["macro_auroc_id_positive"],
        "fpr95_not_worse_vs_id_energy": primary["standard_fpr95"] <= methods["id_energy_raw"]["standard_fpr95"],
        "f1_within_0p5pp_vs_id_energy": primary["macro_f1_k1"] >= methods["id_energy_raw"]["macro_f1_k1"] - 0.005,
    }
    correlations = {
        role: float(spearmanr(q_id[role], q_oe[role]).statistic) for role in ROLES
    }
    disagreement = {
        role: {
            "mean": float(np.mean(np.abs(q_id[role] - q_oe[role]))),
            "q95": float(np.quantile(np.abs(q_id[role] - q_oe[role]), 0.95)),
        }
        for role in ROLES
    }
    resolved = {
        "protocol": "preserved-exposure-fusion-v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": _file_sha256(protocol_path),
        "gen_screen_protocol_sha256": _file_sha256(gen_protocol_path),
        "class_energy_protocol_sha256": _file_sha256(class_energy_protocol_path),
        "evidence_level": "consumed development fold; not held-out Test_OOD",
        "fold": fold,
        "seed": seed,
        "id_checkpoint": str(id_path),
        "id_checkpoint_sha256": _file_sha256(id_path),
        "oe_checkpoint": str(oe_path),
        "oe_checkpoint_sha256": _file_sha256(oe_path),
        "manifest_sha256": manifest_sha,
        "id_weights": list(ID_WEIGHTS),
        "primary_id_weight": PRIMARY_ID_WEIGHT,
        "class_cdf_weights": list(CLASS_CDF_WEIGHTS),
        "class_energy_reference_counts": class_reference_counts,
        "weight_policy": "retrospective three-fold development diagnostic; locked before exact rerun and all future seeds/Test_OOD",
        "calibration_rule": "each branch empirical CDF fit on its own Calibration-ID scores",
        "threshold_rule": "5th percentile of Threshold-ID fused score",
        "prediction_rule": "ID-only Teacher argmax after acceptance",
        "forbidden_test_ood": True,
        "role_counts": {role: len(value) for role, value in roles.items()},
    }
    token = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:10]
    output = args.output_root / f"pefx_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    primary_scores = method_scores[primary_name]
    write_evidence(
        output / "pefx_evidence.csv", id_arrays, classes, id_predictions,
        raw_id, raw_oe, q_id, q_oe, primary_scores, methods[primary_name]["threshold"],
    )
    gen_candidate = methods["oe_gen_g0.1_raw"]
    gen_reference = methods["oe_negative_entropy_raw"]
    gen_checks = {
        "far_improves_1pp": gen_candidate["macro_far"] <= gen_reference["macro_far"] - 0.01,
        "auroc_not_worse": gen_candidate["macro_auroc_id_positive"] >= gen_reference["macro_auroc_id_positive"],
        "fpr95_not_worse": gen_candidate["standard_fpr95"] <= gen_reference["standard_fpr95"],
        "f1_within_0p5pp": gen_candidate["macro_f1_k1"] >= gen_reference["macro_f1_k1"] - 0.005,
    }
    class_candidate = methods["id_energy_classcdf"]
    class_reference = methods["id_energy_raw"]
    class_checks = {
        "far_improves_1pp": class_candidate["macro_far"] <= class_reference["macro_far"] - 0.01,
        "auroc_not_worse": class_candidate["macro_auroc_id_positive"] >= class_reference["macro_auroc_id_positive"],
        "fpr95_not_worse": class_candidate["standard_fpr95"] <= class_reference["standard_fpr95"],
        "f1_within_0p5pp": class_candidate["macro_f1_k1"] >= class_reference["macro_f1_k1"] - 0.005,
    }
    payload = {
        "config": resolved,
        "methods": methods,
        "primary_method": primary_name,
        "fold1_gate": {"passed": bool(all(gate_checks.values())), "checks": gate_checks},
        "gen_gate": {"passed": bool(all(gen_checks.values())), "checks": gen_checks},
        "class_energy_gate": {"passed": bool(all(class_checks.values())), "checks": class_checks},
        "branch_spearman": correlations,
        "branch_disagreement": disagreement,
        "warning": "Development OOD is consumed; final Test_OOD remains forbidden.",
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, metric in methods.items():
        print(
            f"{name:26s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} F1={metric['macro_f1_k1']:.4f}"
        )
    print("PEF-X gate:", json.dumps(payload["fold1_gate"]))
    print("GEN gate:", json.dumps(payload["gen_gate"]))
    print("PCEC gate:", json.dumps(payload["class_energy_gate"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
