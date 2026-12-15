#!/usr/bin/env python
"""Leakage-controlled post-hoc Energy--OvR fusion on one completed formal run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, read_manifest
from mineral_ftof.fusion import ecdf_fusion, empirical_id_cdf, energy_known_score, metric_gate
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import LinearHead, logits, max_logit_score
from mineral_ftof.ovr import OVRHead, ovr_score

from run_pilot import extract, make_extractor


ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)
PRIMARY_ALPHA = 0.25
ENERGY_TEMPERATURE = 1.0


def select_role(rows, role):
    return [row for row in rows if row["role"] == role]


def score_bundle(calibration, role_values):
    return {
        role: empirical_id_cdf(calibration, values)
        for role, values in role_values.items()
    }


def write_evidence(path, arrays, classes, teacher_predictions, ovr_logits,
                   ovr_quantiles, energy_quantiles, fused_scores, threshold):
    fields = (
        "role", "path", "true_group", "teacher_class", "top_known_expert",
        "ovr_evidence", "ovr_id_quantile", "energy_id_quantile",
        "fused_id_score", "threshold", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            evidence = torch.sigmoid(torch.as_tensor(ovr_logits[role])).numpy()
            experts = evidence.argmax(axis=1)
            for index in range(len(evidence)):
                accepted = bool(fused_scores[role][index] >= threshold)
                teacher_class = classes[int(teacher_predictions[role][index])]
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "teacher_class": teacher_class,
                    "top_known_expert": classes[int(experts[index])],
                    "ovr_evidence": float(evidence[index, experts[index]]),
                    "ovr_id_quantile": float(ovr_quantiles[role][index]),
                    "energy_id_quantile": float(energy_quantiles[role][index]),
                    "fused_id_score": float(fused_scores[role][index]),
                    "threshold": float(threshold),
                    "accepted_as_id": accepted,
                    "final_prediction": teacher_class if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Audited Energy--OvR fusion evaluation")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_fusion")
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Fusion feature extraction requires a visible CUDA GPU")
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    fold = str(config["fold"])
    if fold not in {"fold1", "fold2", "fold3"}:
        raise RuntimeError(f"Unsupported checkpoint fold: {fold}")
    if config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint does not certify the Test_OOD guard")
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only the audited DINOv2-B/14 formal checkpoint is supported")

    manifest = args.manifest_dir / f"{fold}.csv"
    verify_manifest_lock(manifest, fold)
    actual_manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if actual_manifest_sha != config["manifest_sha256"]:
        raise RuntimeError("Checkpoint and current manifest hashes differ")
    weight_path = project / "weights" / "dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != config["dinov2_weight_sha256"]:
        raise RuntimeError("Checkpoint and current DINOv2 weight hashes differ")

    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")
    roles = {
        role: select_role(rows, role)
        for role in ("calibration_id", "threshold_id", "test_id", "ood_test")
    }
    if any(not role_rows for role_rows in roles.values()):
        raise RuntimeError({role: len(role_rows) for role, role_rows in roles.items()})

    classes = list(checkpoint["classes"])
    manifest_classes = sorted({row["label"] for row in rows if row["role"] == "train_id"})
    if classes != manifest_classes:
        raise RuntimeError("Checkpoint class order differs from the locked manifest")

    device = "cuda"
    backbone, transform = make_extractor("dinov2_vitb14", device)
    selected = inject_dinov2_qv_lora(
        backbone, last_blocks=4, rank=int(config["lora_rank"]),
        alpha=float(config["lora_alpha"]), dropout=float(config["lora_dropout"]),
    )
    if selected != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected LoRA blocks: {selected}")
    load_trainable_state_dict(backbone, checkpoint["backbone_trainable"])
    teacher = LinearHead(backbone.num_features, len(classes)).to(device)
    teacher.load_state_dict(checkpoint["teacher_head"])
    ovr = OVRHead(backbone.num_features, len(classes)).to(device)
    ovr.load_state_dict(checkpoint["ovr_head"])

    # LoRA modules were injected after make_extractor() called eval(); recurse
    # again so their dropout is disabled for deterministic evaluation.
    backbone.eval()
    teacher.eval()
    ovr.eval()

    arrays = {
        role: extract(
            backbone, ManifestImageDataset(args.data_root, role_rows, transform),
            device, args.feature_batch_size, args.workers,
        )
        for role, role_rows in roles.items()
    }
    eval_roles = tuple(roles)
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in eval_roles
    }
    ovr_logits = {
        role: logits(ovr, arrays[role]["features"], device) for role in eval_roles
    }
    teacher_predictions = {
        role: teacher_logits[role].argmax(axis=1) for role in ("test_id", "ood_test")
    }
    raw_energy = {
        role: energy_known_score(teacher_logits[role], ENERGY_TEMPERATURE)
        for role in eval_roles
    }
    raw_ovr = {role: ovr_score(ovr_logits[role]) for role in eval_roles}
    energy_q = score_bundle(raw_energy["calibration_id"], raw_energy)
    ovr_q = score_bundle(raw_ovr["calibration_id"], raw_ovr)

    tail_counts = {
        name: sum(row["label"] == name for row in rows if row["role"] == "train_id")
        for name in classes
    }
    tail_classes = sorted(classes, key=lambda name: (tail_counts[name], name))[
        :max(1, len(classes) // 3)
    ]

    method_scores = {
        "teacher_energy_raw": raw_energy,
        "teacher_maxlogit_raw": {
            role: max_logit_score(teacher_logits[role]) for role in eval_roles
        },
        "ovr_hard_w0p2_raw": raw_ovr,
    }
    for alpha in ALPHAS:
        method_scores[f"dual_ecdf_a{alpha:.2f}"] = {
            role: ecdf_fusion(ovr_q[role], energy_q[role], alpha)
            for role in eval_roles
        }

    metrics = {}
    for name, scores in method_scores.items():
        threshold = id_threshold(scores["threshold_id"])
        metrics[name] = evaluate_method(
            name, scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            teacher_predictions["test_id"], teacher_predictions["ood_test"],
            threshold, classes, tail_classes,
        )

    primary_name = f"dual_ecdf_a{PRIMARY_ALPHA:.2f}"
    gates = {
        "vs_energy": metric_gate(metrics[primary_name], metrics["teacher_energy_raw"]),
        "vs_maxlogit": metric_gate(metrics[primary_name], metrics["teacher_maxlogit_raw"]),
    }
    correlations = {}
    for role in ("calibration_id", "threshold_id", "test_id", "ood_test"):
        correlations[role] = float(spearmanr(raw_ovr[role], raw_energy[role]).statistic)

    resolved = {
        "protocol": "energy-ovr-ecdf-fusion-v1",
        "evidence_level": "consumed development fold; not held-out Test_OOD",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "fold": fold,
        "seed": config["seed"],
        "manifest_sha256": actual_manifest_sha,
        "energy_temperature": ENERGY_TEMPERATURE,
        "alphas": list(ALPHAS),
        "primary_alpha": PRIMARY_ALPHA,
        "alpha_selection_record": "0.25 Pareto-dominates Energy on Fold1/seed42 after the predeclared grid",
        "calibration_rule": "component empirical CDFs fit on Calibration-ID only",
        "threshold_rule": "5th percentile of Threshold-ID fused score",
        "alpha_policy": "alpha=0.25 selected once on Fold1/seed42; locked for confirmation; full grid always reported",
        "forbidden_test_ood": True,
        "role_counts": {role: len(role_rows) for role, role_rows in roles.items()},
    }
    token = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:10]
    output = args.output_root / f"dual_{fold}_seed{config['seed']}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    primary_scores = method_scores[primary_name]
    write_evidence(
        output / "dual_evidence.csv", arrays, classes, teacher_predictions,
        ovr_logits, ovr_q, energy_q, primary_scores, metrics[primary_name]["threshold"],
    )
    payload = {
        "config": resolved,
        "spearman_ovr_energy": correlations,
        "methods": metrics,
        "primary_method": primary_name,
        "primary_gates": gates,
        "warning": (
            "Fold1 OOD is consumed development data. Endpoints and all alpha values "
            "are reported; do not select a weight per seed or on Test_OOD."
        ),
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for name, metric in metrics.items():
        print(
            f"{name:24s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} "
            f"K+1F1={metric['macro_f1_k1']:.4f}"
        )
    print("Spearman(OvR, Energy):", json.dumps(correlations))
    print("Primary gates:", json.dumps(gates))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
