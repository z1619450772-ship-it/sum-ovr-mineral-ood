#!/usr/bin/env python
"""Official ViM score plus hierarchical mineral class calibration."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import LinearHead, logits
from mineral_ftof.ovr import OVRHead, teacher_aligned_ovr_score
from mineral_ftof.vim import fit_vim, vim_score

from run_nnguide_hacm_screen import ROLES, _calibrated_margin, _role
from run_pilot import extract, make_extractor


PRIMARY_METHOD = "oe_vim_hacm"


def _write_evidence(
    path, arrays, classes, predictions, energy, residual, virtual_logit,
    raw, quantile, boundaries, margin,
):
    fields = (
        "role", "path", "true_group", "teacher_class", "teacher_energy",
        "vim_residual_norm", "vim_virtual_ood_logit", "vim_raw_id_score",
        "predicted_class_id_quantile", "predicted_class_boundary_quantile",
        "calibrated_margin", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            for index in range(len(raw[role])):
                class_index = int(predictions[role][index])
                accepted = bool(margin[role][index] >= 0.0)
                class_name = classes[class_index]
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "teacher_class": class_name,
                    "teacher_energy": float(energy[role][index]),
                    "vim_residual_norm": float(residual[role][index]),
                    "vim_virtual_ood_logit": float(virtual_logit[role][index]),
                    "vim_raw_id_score": float(raw[role][index]),
                    "predicted_class_id_quantile": float(quantile[role][index]),
                    "predicted_class_boundary_quantile": float(boundaries[class_index]),
                    "calibrated_margin": float(margin[role][index]),
                    "accepted_as_id": accepted,
                    "final_prediction": class_name if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-hacm", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_vim_hacm")
    parser.add_argument("--max-memory-per-class", type=int, default=1000)
    parser.add_argument("--principal-dimension", type=int, default=512)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    if args.max_memory_per_class != 1000 or args.principal_dimension != 512:
        raise RuntimeError("Frozen protocol requires memory cap 1000 and DIM=512")

    checkpoint_path = args.checkpoint.resolve()
    reference_path = args.reference_hacm.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    fold, seed = str(config["fold"]), int(config["seed"])
    if fold != "fold1" or seed != 42 or int(config.get("oe_epochs", 0)) != 3:
        raise RuntimeError("Screen requires audited Fold1/seed42 OE=3 checkpoint")
    if config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint lacks the Test_OOD guard")
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only audited DINOv2-B/14 is supported")

    protocol_path = project / "docs/protocols_dev/VIM_HACM_SCREEN_PROTOCOL.md"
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
        _role(rows, "train_id"), args.max_memory_per_class,
        "posthoc-v1:fold1:train-id",
    )
    role_rows = {role: _role(rows, role) for role in ROLES}
    if not train_rows or any(not values for values in role_rows.values()):
        raise RuntimeError("A required ID/evaluation role is empty")
    classes = list(checkpoint["classes"])
    if classes != sorted({row["label"] for row in rows if row["role"] == "train_id"}):
        raise RuntimeError("Checkpoint class order differs from manifest")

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
    backbone.eval(); teacher.eval(); ovr.eval()

    arrays = {
        "train_id": extract(
            backbone, ManifestImageDataset(args.data_root, train_rows, transform),
            device, args.feature_batch_size, args.workers,
        )
    }
    arrays.update({
        role: extract(
            backbone, ManifestImageDataset(args.data_root, values, transform),
            device, args.feature_batch_size, args.workers,
        )
        for role, values in role_rows.items()
    })
    all_roles = ("train_id",) + ROLES
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in all_roles
    }
    predictions = {role: teacher_logits[role].argmax(axis=1) for role in all_roles}
    ovr_logits = {role: logits(ovr, arrays[role]["features"], device) for role in ROLES}
    aligned_raw = {
        role: teacher_aligned_ovr_score(ovr_logits[role], predictions[role])
        for role in ROLES
    }
    hacm_margin, _, _, _, _ = _calibrated_margin(aligned_raw, predictions, classes)

    weight = teacher.linear.weight.detach().cpu().numpy()
    bias = teacher.linear.bias.detach().cpu().numpy()
    model = fit_vim(
        arrays["train_id"]["features"], weight, bias, args.principal_dimension
    )
    raw, energy, residual, virtual_logit = {}, {}, {}, {}
    for role in ROLES:
        raw[role], energy[role], residual[role], virtual_logit[role] = vim_score(
            model, arrays[role]["features"], teacher_logits[role]
        )
    vim_margin, vim_quantile, vim_metadata, boundaries, raw_threshold = (
        _calibrated_margin(raw, predictions, classes)
    )

    full_train = _role(rows, "train_id")
    train_counts = {name: sum(row["label"] == name for row in full_train) for name in classes}
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        : max(1, len(classes) // 3)
    ]
    methods = {
        "oe_hacm_recomputed": (hacm_margin, 0.0),
        "oe_vim_raw": (raw, raw_threshold),
        PRIMARY_METHOD: (vim_margin, 0.0),
    }
    metrics = {
        name: evaluate_method(
            name, scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold,
            classes, tail_classes,
        )
        for name, (scores, threshold) in methods.items()
    }

    reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference_payload["config"]["fold"] != fold or reference_payload["config"]["seed"] != seed:
        raise RuntimeError("Reference HACM fold/seed differs")
    reference = reference_payload["methods"]["oe_ovr_aligned_calibrated_margin"]
    baseline_keys = (
        "macro_far", "macro_auroc_id_positive", "standard_fpr95", "macro_f1_k1"
    )
    if any(abs(metrics["oe_hacm_recomputed"][key] - reference[key]) > 1e-10
           for key in baseline_keys):
        raise RuntimeError("Recomputed HACM does not reproduce audited reference")
    candidate = metrics[PRIMARY_METHOD]
    gains = {
        "macro_far": reference["macro_far"] - candidate["macro_far"],
        "macro_auroc_id_positive": candidate["macro_auroc_id_positive"] - reference["macro_auroc_id_positive"],
        "standard_fpr95": reference["standard_fpr95"] - candidate["standard_fpr95"],
        "macro_f1_k1": candidate["macro_f1_k1"] - reference["macro_f1_k1"],
    }
    checks = {
        "macro_far_improves_5pp": gains["macro_far"] >= 0.05,
        "macro_auroc_improves_2pp": gains["macro_auroc_id_positive"] >= 0.02,
        "fpr95_improves_5pp": gains["standard_fpr95"] >= 0.05,
        "macro_f1_k1_within_0p5pp": gains["macro_f1_k1"] >= -0.005,
        "threshold_id_acceptance_94_to_96": 0.94 <= candidate["threshold_id_acceptance"] <= 0.96,
    }
    resolved = {
        "protocol": "vim-hacm-screen-v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": _file_sha256(protocol_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "reference_hacm": str(reference_path),
        "reference_hacm_sha256": _file_sha256(reference_path),
        "manifest_sha256": manifest_sha,
        "implementation_sha256": {
            "runner": _file_sha256(Path(__file__).resolve()),
            "vim": _file_sha256(project / "src/mineral_ftof/vim.py"),
            "calibration_helper": _file_sha256(project / "scripts/run_nnguide_hacm_screen.py"),
            "metrics": _file_sha256(project / "src/mineral_ftof/metrics.py"),
        },
        "fold": fold, "seed": seed,
        "memory_samples_per_class_cap": args.max_memory_per_class,
        "memory_sample_count": len(train_rows),
        "principal_dimension": model.principal_dimension,
        "null_dimension": int(model.null_space.shape[1]),
        "alpha": model.alpha,
        "origin_norm": float(np.linalg.norm(model.origin)),
        "vim_reference_metadata": {str(k): v for k, v in vim_metadata.items()},
        "forbidden_test_ood": True,
        "evidence_level": "consumed Fold1 development screen; not held-out evidence",
    }
    token = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:10]
    output = args.output_root / f"vim_hacm_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    _write_evidence(
        output / "vim_hacm_evidence.csv", arrays, classes, predictions, energy,
        residual, virtual_logit, raw, vim_quantile, boundaries, vim_margin,
    )
    payload = {
        "config": resolved, "methods": metrics, "primary_method": PRIMARY_METHOD,
        "gate": {"gains": gains, "checks": checks, "passed": all(checks.values())},
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, metric in metrics.items():
        print(f"{name:28s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"FPR95={metric['standard_fpr95']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f}")
    print("Gate:", json.dumps(payload["gate"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
