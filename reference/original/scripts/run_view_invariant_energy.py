#!/usr/bin/env python
"""Frozen two-view View-Invariant Energy (VIE) development screen."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, read_manifest
from mineral_ftof.fusion import empirical_id_cdf, energy_known_score
from mineral_ftof.invariance import geometric_evidence, mean_view_logits, negative_view_js
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import LinearHead, logits

from run_pilot import extract, make_extractor


ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")
VIEWS = ("identity", "horizontal_flip")
PRIMARY_METHOD = "view_invariant_energy"


class FixedView:
    def __init__(self, base_transform, horizontal_flip: bool):
        self.base_transform = base_transform
        self.horizontal_flip = horizontal_flip

    def __call__(self, image):
        if self.horizontal_flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return self.base_transform(image)


def select_role(rows, role):
    return [row for row in rows if row["role"] == role]


def load_id_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"config", "backbone_trainable", "teacher_head", "classes"}
    if not required.issubset(checkpoint):
        raise RuntimeError(f"Checkpoint lacks {sorted(required - checkpoint.keys())}")
    config = checkpoint["config"]
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only the audited DINOv2-B/14 checkpoint is supported")
    if config.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint does not certify the Test_OOD guard")
    if int(config.get("oe_epochs", 0)) != 0:
        raise RuntimeError("VIE screen requires the ID-only Teacher checkpoint")
    return checkpoint


def extract_view_bundle(checkpoint, roles, data_root, device, batch_size, workers):
    config = checkpoint["config"]
    classes = list(checkpoint["classes"])
    backbone, base_transform = make_extractor("dinov2_vitb14", device)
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
    collected = {role: [] for role in ROLES}
    transforms = {
        "identity": FixedView(base_transform, horizontal_flip=False),
        "horizontal_flip": FixedView(base_transform, horizontal_flip=True),
    }
    for view_name in VIEWS:
        transform = transforms[view_name]
        for role, role_rows in roles.items():
            array = extract(
                backbone,
                ManifestImageDataset(data_root, role_rows, transform),
                device,
                batch_size,
                workers,
            )
            current_logits = logits(teacher, array["features"], device)
            if role not in arrays:
                arrays[role] = {
                    "paths": array["paths"],
                    "names": array["names"],
                    "labels": array["labels"],
                }
            else:
                if list(arrays[role]["paths"]) != list(array["paths"]):
                    raise RuntimeError(f"View sample order differs for {role}")
                if not np.array_equal(arrays[role]["labels"], array["labels"]):
                    raise RuntimeError(f"View labels differ for {role}")
            collected[role].append(current_logits)
    view_logits = {role: np.stack(collected[role], axis=1) for role in ROLES}
    del teacher, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return arrays, view_logits


def score_bundle(reference, values):
    return {role: empirical_id_cdf(reference, value) for role, value in values.items()}


def write_evidence(path, arrays, classes, predictions, raw_original, raw_mean,
                   stability, q_energy, q_stability, full_score, threshold):
    fields = (
        "role", "path", "true_group", "predicted_class",
        "original_energy", "mean_view_energy", "view_js_divergence",
        "energy_id_quantile", "stability_id_quantile", "vie_id_score",
        "threshold", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            for index in range(len(full_score[role])):
                accepted = bool(full_score[role][index] >= threshold)
                predicted = classes[int(predictions[role][index])]
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "predicted_class": predicted,
                    "original_energy": float(raw_original[role][index]),
                    "mean_view_energy": float(raw_mean[role][index]),
                    "view_js_divergence": float(-stability[role][index]),
                    "energy_id_quantile": float(q_energy[role][index]),
                    "stability_id_quantile": float(q_stability[role][index]),
                    "vie_id_score": float(full_score[role][index]),
                    "threshold": float(threshold),
                    "accepted_as_id": accepted,
                    "final_prediction": predicted if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--id-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_vie")
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    checkpoint_path = args.id_checkpoint.resolve()
    checkpoint = load_id_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    fold = str(config["fold"])
    seed = int(config["seed"])
    protocol_path = project / "docs/protocols_dev/VIEW_INVARIANT_ENERGY_PROTOCOL.md"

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
    classes = list(checkpoint["classes"])
    if classes != sorted({row["label"] for row in rows if row["role"] == "train_id"}):
        raise RuntimeError("Checkpoint class order differs from manifest")

    arrays, view_logits = extract_view_bundle(
        checkpoint, roles, args.data_root, "cuda", args.feature_batch_size, args.workers
    )
    del checkpoint
    original_logits = {role: values[:, 0, :] for role, values in view_logits.items()}
    averaged_logits = {role: mean_view_logits(values) for role, values in view_logits.items()}
    raw_original = {role: energy_known_score(values) for role, values in original_logits.items()}
    raw_mean = {role: energy_known_score(values) for role, values in averaged_logits.items()}
    stability = {role: negative_view_js(values) for role, values in view_logits.items()}
    q_energy = score_bundle(raw_mean["calibration_id"], raw_mean)
    q_stability = score_bundle(stability["calibration_id"], stability)
    full_score = {
        role: geometric_evidence(q_energy[role], q_stability[role]) for role in ROLES
    }
    predictions_original = {
        role: original_logits[role].argmax(axis=1) for role in ("test_id", "ood_test")
    }
    predictions_mean = {
        role: averaged_logits[role].argmax(axis=1) for role in ("test_id", "ood_test")
    }

    train_counts = {
        name: sum(row["role"] == "train_id" and row["label"] == name for row in rows)
        for name in classes
    }
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        : max(1, len(classes) // 3)
    ]
    method_defs = {
        "original_energy": (raw_original, predictions_original),
        "mean_view_energy": (raw_mean, predictions_mean),
        "view_stability": (q_stability, predictions_mean),
        PRIMARY_METHOD: (full_score, predictions_mean),
    }
    methods = {}
    for name, (scores, predictions) in method_defs.items():
        threshold = id_threshold(scores["threshold_id"])
        methods[name] = evaluate_method(
            name,
            scores["threshold_id"],
            scores["test_id"],
            scores["ood_test"],
            arrays["ood_test"]["names"],
            arrays["test_id"]["labels"],
            predictions["test_id"],
            predictions["ood_test"],
            threshold,
            classes,
            tail_classes,
        )
    baseline = methods["original_energy"]
    candidate = methods[PRIMARY_METHOD]
    gate_checks = {
        "far_improves_1pp": candidate["macro_far"] <= baseline["macro_far"] - 0.01,
        "auroc_not_worse": candidate["macro_auroc_id_positive"] >= baseline["macro_auroc_id_positive"],
        "fpr95_not_worse": candidate["standard_fpr95"] <= baseline["standard_fpr95"],
        "f1_within_0p5pp": candidate["macro_f1_k1"] >= baseline["macro_f1_k1"] - 0.005,
        "threshold_acceptance_94_to_96": 0.94 <= candidate["threshold_id_acceptance"] <= 0.96,
    }
    resolved = {
        "protocol": "view-invariant-energy-v1",
        "protocol_path": str(protocol_path),
        "protocol_sha256": _file_sha256(protocol_path),
        "evidence_level": "consumed development fold; not held-out Test_OOD",
        "fold": fold,
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "manifest_sha256": manifest_sha,
        "dinov2_weight_sha256": _file_sha256(weight_path),
        "views": list(VIEWS),
        "aggregation": "mean_logits",
        "stability": "negative_Jensen-Shannon_divergence",
        "fusion": "geometric_mean_of_separate_calibration_id_ECDF_quantiles",
        "primary_method": PRIMARY_METHOD,
        "feature_batch_size": args.feature_batch_size,
        "workers": args.workers,
        "forbidden_test_ood": True,
    }
    token = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:10]
    output = args.output_root / f"vie_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    primary_threshold = methods[PRIMARY_METHOD]["threshold"]
    write_evidence(
        output / "vie_evidence.csv", arrays, classes, predictions_mean,
        raw_original, raw_mean, stability, q_energy, q_stability,
        full_score, primary_threshold,
    )
    payload = {
        "config": resolved,
        "classes": classes,
        "tail_classes": tail_classes,
        "methods": methods,
        "gate": {"passed": bool(all(gate_checks.values())), "checks": gate_checks},
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for name, metric in methods.items():
        print(
            f"{name:24s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} F1={metric['macro_f1_k1']:.4f}"
        )
    print("VIE gate:", json.dumps(payload["gate"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
