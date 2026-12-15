#!/usr/bin/env python
"""Auxiliary-supervised linear stacking of ID-only and OE teacher evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import read_manifest
from mineral_ftof.fusion import empirical_id_cdf, energy_known_score
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import negative_entropy_score
from mineral_ftof.stacking import MODES, exposure_features, fit_exposure_gate

from run_preserved_exposure_fusion import (
    extract_teacher_bundle,
    load_checkpoint,
    select_role,
    validate_pair,
)


EVAL_ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")
ALL_ROLES = ("train_aux",) + EVAL_ROLES
FEATURE_NAMES = {
    "id": ("q_id_energy",),
    "oe": ("q_oe_entropy",),
    "pair": ("q_id_energy", "q_oe_entropy"),
    "full": ("q_id_energy", "q_oe_entropy", "branch_disagreement"),
}


def assert_same_samples(left, right):
    for role in ALL_ROLES:
        if list(left[role]["paths"]) != list(right[role]["paths"]):
            raise RuntimeError(f"Model sample order differs for {role}")
        if list(left[role]["names"]) != list(right[role]["names"]):
            raise RuntimeError(f"Model labels differ for {role}")


def gate_scores(model, q_id, q_oe, mode):
    return {
        role: model.predict_proba(
            exposure_features(q_id[role], q_oe[role], mode)
        )[:, 1].astype(np.float64)
        for role in EVAL_ROLES
    }


def write_evidence(
    path, arrays, classes, predictions, q_id, q_oe, scores, model, threshold,
):
    coef = model.coef_[0]
    fields = (
        "role", "path", "true_group", "q_id_energy", "q_oe_entropy",
        "branch_disagreement", "id_contribution", "oe_contribution",
        "disagreement_contribution", "linear_logit", "id_probability",
        "threshold", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            x = exposure_features(q_id[role], q_oe[role], "full")
            linear = x @ coef + float(model.intercept_[0])
            for index in range(len(x)):
                accepted = bool(scores[role][index] >= threshold)
                predicted = classes[int(predictions[role][index])]
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "q_id_energy": float(x[index, 0]),
                    "q_oe_entropy": float(x[index, 1]),
                    "branch_disagreement": float(x[index, 2]),
                    "id_contribution": float(x[index, 0] * coef[0]),
                    "oe_contribution": float(x[index, 1] * coef[1]),
                    "disagreement_contribution": float(x[index, 2] * coef[2]),
                    "linear_logit": float(linear[index]),
                    "id_probability": float(scores[role][index]),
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
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_eacs")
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

    protocol_path = project / "docs/protocols_dev/EXPOSURE_AWARE_STACKING_PROTOCOL.md"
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
    roles = {role: select_role(rows, role) for role in ALL_ROLES}
    if any(not value for value in roles.values()):
        raise RuntimeError({role: len(value) for role, value in roles.items()})
    classes = list(id_checkpoint["classes"])
    expected_classes = sorted({
        row["label"] for row in rows if row["role"] == "train_id"
    })
    if classes != expected_classes:
        raise RuntimeError("Checkpoint class order differs from manifest")

    id_arrays, id_logits = extract_teacher_bundle(
        id_checkpoint, roles, args.data_root, "cuda",
        args.feature_batch_size, args.workers,
    )
    del id_checkpoint
    oe_arrays, oe_logits = extract_teacher_bundle(
        oe_checkpoint, roles, args.data_root, "cuda",
        args.feature_batch_size, args.workers,
    )
    del oe_checkpoint
    assert_same_samples(id_arrays, oe_arrays)

    raw_id = {role: energy_known_score(id_logits[role]) for role in ALL_ROLES}
    raw_oe = {role: negative_entropy_score(oe_logits[role]) for role in ALL_ROLES}
    q_id = {
        role: empirical_id_cdf(raw_id["calibration_id"], raw_id[role])
        for role in ALL_ROLES
    }
    q_oe = {
        role: empirical_id_cdf(raw_oe["calibration_id"], raw_oe[role])
        for role in ALL_ROLES
    }
    id_predictions = {
        role: id_logits[role].argmax(axis=1) for role in ("test_id", "ood_test")
    }
    oe_predictions = {
        role: oe_logits[role].argmax(axis=1) for role in ("test_id", "ood_test")
    }

    models = {}
    score_sets = {}
    for mode in MODES:
        model = fit_exposure_gate(
            exposure_features(q_id["calibration_id"], q_oe["calibration_id"], mode),
            exposure_features(q_id["train_aux"], q_oe["train_aux"], mode),
            seed=seed,
        )
        models[mode] = model
        score_sets[f"eacs_{mode}"] = gate_scores(model, q_id, q_oe, mode)
    score_sets["id_energy_raw"] = {role: raw_id[role] for role in EVAL_ROLES}
    score_sets["oe_negative_entropy_raw"] = {
        role: raw_oe[role] for role in EVAL_ROLES
    }

    train_counts = {
        name: sum(row["role"] == "train_id" and row["label"] == name for row in rows)
        for name in classes
    }
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        :max(1, len(classes) // 3)
    ]
    methods = {}
    for name, scores in score_sets.items():
        threshold = id_threshold(scores["threshold_id"])
        predictions = oe_predictions if name == "oe_negative_entropy_raw" else id_predictions
        methods[name] = evaluate_method(
            name, scores["threshold_id"], scores["test_id"], scores["ood_test"],
            id_arrays["ood_test"]["names"], id_arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold,
            classes, tail_classes,
        )

    candidate = methods["eacs_full"]
    endpoint_id = methods["id_energy_raw"]
    endpoint_oe = methods["oe_negative_entropy_raw"]
    checks = {
        "far_improves_1pp_vs_best_endpoint":
            candidate["macro_far"] <= min(endpoint_id["macro_far"], endpoint_oe["macro_far"]) - 0.01,
        "auroc_not_worse_than_best_endpoint":
            candidate["macro_auroc_id_positive"] >= max(
                endpoint_id["macro_auroc_id_positive"],
                endpoint_oe["macro_auroc_id_positive"],
            ),
        "fpr95_not_worse_than_best_endpoint":
            candidate["standard_fpr95"] <= min(
                endpoint_id["standard_fpr95"], endpoint_oe["standard_fpr95"]
            ),
        "f1_within_0p5pp_of_best_endpoint":
            candidate["macro_f1_k1"] >= max(
                endpoint_id["macro_f1_k1"], endpoint_oe["macro_f1_k1"]
            ) - 0.005,
        "threshold_id_acceptance_94_to_96":
            0.94 <= candidate["threshold_id_acceptance"] <= 0.96,
    }
    coefficients = {
        mode: {
            "feature_names": list(FEATURE_NAMES[mode]),
            "coef": models[mode].coef_[0].tolist(),
            "intercept": float(models[mode].intercept_[0]),
            "iterations": int(models[mode].n_iter_[0]),
        }
        for mode in MODES
    }
    resolved = {
        "protocol": "exposure-aware-cross-state-stacking-v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": _file_sha256(protocol_path),
        "evidence_level": "consumed development fold; not held-out Test_OOD",
        "fold": fold,
        "seed": seed,
        "id_checkpoint": str(id_path),
        "id_checkpoint_sha256": _file_sha256(id_path),
        "oe_checkpoint": str(oe_path),
        "oe_checkpoint_sha256": _file_sha256(oe_path),
        "manifest_sha256": manifest_sha,
        "training_groups": {"positive": "Calibration-ID", "negative": "Train-Aux"},
        "logistic": {
            "C": 1.0, "penalty": "l2", "solver": "lbfgs",
            "class_weight": "balanced", "max_iter": 1000,
        },
        "calibration_rule": "each branch ID-ECDF fit on Calibration-ID",
        "threshold_rule": "Threshold-ID 5th percentile only",
        "prediction_rule": "ID-only Teacher argmax after acceptance",
        "forbidden_test_ood": True,
        "role_counts": {role: len(value) for role, value in roles.items()},
    }
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"eacs_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    write_evidence(
        output / "eacs_evidence.csv", id_arrays, classes, id_predictions,
        q_id, q_oe, score_sets["eacs_full"], models["full"],
        methods["eacs_full"]["threshold"],
    )
    payload = {
        "config": resolved,
        "coefficients": coefficients,
        "methods": methods,
        "gate": {"passed": bool(all(checks.values())), "checks": checks},
        "warning": "Development OOD is consumed; final Test_OOD remains forbidden.",
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, metric in methods.items():
        print(
            f"{name:26s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} "
            f"F1={metric['macro_f1_k1']:.4f}"
        )
    print("Full coefficients:", json.dumps(coefficients["full"]))
    print("EACS gate:", json.dumps(payload["gate"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()

