#!/usr/bin/env python
"""One-time prospective v24 evaluation of the frozen v23-final EABV method.

Same frozen checkpoints, thresholds, references, and implementation as the
consumed final holdout run; the ONLY difference is the OOD evaluation rows
(balanced 32-species V24_OOD instead of the locked 15-species Test_OOD).

Integrity chain enforced here:
  checkpoint config.manifest_sha256 == manifests/v23_final/fold1.csv sha256
  == v24 lock.base_manifest_sha256, and the v24 manifest's non-ood_test rows
  hash to the lock's base_non_ood_rows_sha256. Energy/HACM/veto thresholds
  re-derived from those rows must replay the frozen final values within 1e-9.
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
from mineral_ftof.fusion import (
    calibrated_boundary_margin,
    empirical_id_cdf,
    energy_known_score,
    hierarchical_predicted_class_id_cdf,
)
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.knn import predicted_class_knn_cosine
from mineral_ftof.manifest import _file_sha256
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import LinearHead, logits, max_logit_score, msp_score
from mineral_ftof.ovr import OVRHead, teacher_aligned_ovr_score
from mineral_ftof.safeguard import (
    bounded_veto_margin,
    fit_auxiliary_veto_threshold,
)

from run_pilot import extract, make_extractor


ROLES = ("calibration_id", "threshold_id", "test_id", "ood_test")
PRIMARY_METHOD = "energy_anchored_bounded_oe_hacm_knn_veto"
TARGET_ID_ACCEPTANCE = 0.94
REPLAY_TOLERANCE = 1e-9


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


def _write_evidence(
    path,
    arrays,
    classes,
    oe_predictions,
    id_predictions,
    aligned_raw,
    hacm_margin,
    hacm_quantile,
    knn_raw,
    knn_quantile,
    nearest_indices,
    id_energy_raw,
    id_energy_quantile,
    energy_margin,
    auxiliary_joint,
    veto_margin,
    threshold,
):
    fields = (
        "role", "path", "true_group", "oe_teacher_class", "id_teacher_class",
        "id_energy_raw", "id_energy_quantile",
        "teacher_aligned_ovr", "hacm_margin", "hacm_id_quantile",
        "predicted_class_knn50_cosine", "knn_class_id_quantile",
        "nearest_train_id_path", "auxiliary_joint_id_score",
        "auxiliary_limiting_evidence", "energy_anchor_margin",
        "final_limiting_evidence", "bounded_veto_margin", "threshold",
        "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            for index in range(len(veto_margin[role])):
                accepted = bool(veto_margin[role][index] >= threshold)
                oe_class = classes[int(oe_predictions[role][index])]
                id_class = classes[int(id_predictions[role][index])]
                auxiliary_limiting = (
                    "oe_hacm" if hacm_quantile[role][index] <= knn_quantile[role][index]
                    else "predicted_class_knn"
                )
                final_limiting = (
                    "id_energy_anchor"
                    if energy_margin[role][index] <= veto_margin[role][index]
                    else "auxiliary_veto"
                )
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "oe_teacher_class": oe_class,
                    "id_teacher_class": id_class,
                    "id_energy_raw": float(id_energy_raw[role][index]),
                    "id_energy_quantile": float(id_energy_quantile[role][index]),
                    "teacher_aligned_ovr": float(aligned_raw[role][index]),
                    "hacm_margin": float(hacm_margin[role][index]),
                    "hacm_id_quantile": float(hacm_quantile[role][index]),
                    "predicted_class_knn50_cosine": float(knn_raw[role][index]),
                    "knn_class_id_quantile": float(knn_quantile[role][index]),
                    "nearest_train_id_path": arrays["train_id"]["paths"][
                        int(nearest_indices[role][index])
                    ],
                    "auxiliary_joint_id_score": float(auxiliary_joint[role][index]),
                    "auxiliary_limiting_evidence": auxiliary_limiting,
                    "energy_anchor_margin": float(energy_margin[role][index]),
                    "final_limiting_evidence": final_limiting,
                    "bounded_veto_margin": float(veto_margin[role][index]),
                    "threshold": float(threshold),
                    "accepted_as_id": accepted,
                    "final_prediction": id_class if accepted else "unknown",
                })


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--id-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--frozen-final-metrics", type=Path, required=True,
        help="metrics.json of the consumed v23 final holdout run (threshold replay anchor)",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=project / "results/v24_prospective")
    parser.add_argument("--max-memory-per-class", type=int, default=1000)
    parser.add_argument("--knn-k", type=int, default=50)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    consumed_lock = args.output_root / ".v24_consumed"
    if consumed_lock.exists():
        raise SystemExit(
            f"FATAL: v24 prospective set already consumed ({consumed_lock}). "
            "Delete only for a documented, non-tuning rerun."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    if args.max_memory_per_class != 1000 or args.knn_k != 50:
        raise RuntimeError("Frozen protocol requires memory cap 1000 and k=50")

    checkpoint_path = args.checkpoint.resolve()
    id_checkpoint_path = args.id_checkpoint.resolve()
    final_metrics_path = args.frozen_final_metrics.resolve()
    for name, path in (
        ("OE checkpoint", checkpoint_path),
        ("ID checkpoint", id_checkpoint_path),
        ("Frozen final metrics", final_metrics_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found: {path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    id_checkpoint = torch.load(id_checkpoint_path, map_location="cpu", weights_only=True)
    frozen = json.loads(final_metrics_path.read_text(encoding="utf-8"))["config"]
    config = checkpoint["config"]
    id_config = id_checkpoint["config"]
    fold, seed = str(config["fold"]), int(config["seed"])
    if fold not in ("fold1", "fold2", "fold3") or seed not in (42, 2026, 3407):
        raise RuntimeError("Frozen evaluation requires Fold1--3 and seed 42/2026/3407")
    for field in (
        "fold", "seed", "manifest_sha256", "dinov2_weight_sha256", "backbone"
    ):
        if config.get(field) != id_config.get(field):
            raise RuntimeError(f"ID/OE checkpoint pair differs on {field}")
    if checkpoint.get("classes") != id_checkpoint.get("classes"):
        raise RuntimeError("ID/OE checkpoint pair has different class order")
    if int(id_config.get("oe_epochs", 0)) != 0:
        raise RuntimeError("ID checkpoint must be ID-only")
    if int(config.get("oe_epochs", 0)) != 3:
        raise RuntimeError("Safeguarded screen requires the audited OE=3 checkpoint")
    if not (
        config.get("final_test_ood_used_once")
        and id_config.get("final_test_ood_used_once")
    ):
        raise RuntimeError("v24 evaluation requires the consumed final checkpoint pair")
    if Path(config.get("resume_teacher", "")).resolve() != id_checkpoint_path:
        raise RuntimeError("OE checkpoint was not resumed from supplied ID checkpoint")
    if config.get("resume_teacher_sha256") != _file_sha256(id_checkpoint_path):
        raise RuntimeError("OE parent hash differs from supplied ID checkpoint")
    if config.get("backbone") != "dinov2_vitb14":
        raise RuntimeError("Only the audited DINOv2-B/14 checkpoint is supported")
    if _file_sha256(checkpoint_path) != frozen.get("oe_checkpoint_sha256"):
        raise RuntimeError("OE checkpoint differs from the frozen final run")
    if _file_sha256(id_checkpoint_path) != frozen.get("id_checkpoint_sha256"):
        raise RuntimeError("ID checkpoint differs from the frozen final run")

    # v24 manifest lock verification + ID-row identity with the frozen final.
    lock_path = args.manifest_dir / "manifest_lock.json"
    manifest = args.manifest_dir / f"{fold}.csv"
    if not manifest.is_file() or not lock_path.is_file():
        raise FileNotFoundError("v24 manifest and manifest_lock.json are both required")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != lock["folds"][fold]["sha256"]:
        raise RuntimeError("v24 manifest differs from its lock")
    if lock.get("base_manifest_sha256") != config["manifest_sha256"]:
        raise RuntimeError(
            "v24 lock base manifest differs from the checkpoint's training manifest"
        )
    if lock.get("base_manifest_sha256") != frozen.get("manifest_sha256"):
        raise RuntimeError("v24 lock base manifest differs from the frozen final run")
    spec_path = Path(lock["spec_path"])
    if _file_sha256(spec_path) != lock.get("spec_sha256"):
        raise RuntimeError("DATASET_V24_SPEC.md changed after the lock was written")

    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("v24 manifest must not contain locked Test_OOD paths")
    kept_rows = [row for row in rows if row["role"] != "ood_test"]
    canonical = json.dumps(
        [{key: str(value) for key, value in row.items()} for row in kept_rows],
        sort_keys=True,
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != lock.get("base_non_ood_rows_sha256"):
        raise RuntimeError("v24 manifest ID/base rows differ from the locked base rows")
    if not any(row["relative_path"].startswith("V24_OOD/") for row in rows):
        raise RuntimeError("v24 manifest lacks V24_OOD rows")
    if any(
        row["role"] == "ood_test" and not row["relative_path"].startswith("V24_OOD/")
        for row in rows
    ):
        raise RuntimeError("v24 ood_test rows must live under V24_OOD/")

    weight_path = project / "weights/dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != config["dinov2_weight_sha256"]:
        raise RuntimeError("Checkpoint and DINOv2 weight hashes differ")

    train_rows = deterministic_limit(
        _role(rows, "train_id"),
        args.max_memory_per_class,
        f"energy-safeguarded-knn-v1:{fold}:train-id",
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

    teacher_logits = {role: logits(teacher, arrays[role]["features"], device) for role in ROLES}
    ovr_logits = {role: logits(ovr, arrays[role]["features"], device) for role in ROLES}
    predictions = {role: teacher_logits[role].argmax(axis=1) for role in ROLES}
    aligned_raw = {
        role: teacher_aligned_ovr_score(ovr_logits[role], predictions[role])
        for role in ROLES
    }
    del teacher, ovr, backbone
    torch.cuda.empty_cache()

    id_backbone, id_transform = make_extractor("dinov2_vitb14", device)
    id_selected = inject_dinov2_qv_lora(
        id_backbone,
        last_blocks=4,
        rank=int(id_config["lora_rank"]),
        alpha=float(id_config["lora_alpha"]),
        dropout=float(id_config["lora_dropout"]),
    )
    if id_selected != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected ID LoRA blocks: {id_selected}")
    load_trainable_state_dict(id_backbone, id_checkpoint["backbone_trainable"])
    id_teacher = LinearHead(id_backbone.num_features, len(classes)).to(device)
    id_teacher.load_state_dict(id_checkpoint["teacher_head"])
    id_backbone.eval(); id_teacher.eval()
    id_energy_raw = {}
    id_msp_raw = {}
    id_maxlogit_raw = {}
    id_predictions = {}
    for role, values in role_rows.items():
        id_array = extract(
            id_backbone,
            ManifestImageDataset(args.data_root, values, id_transform),
            device,
            args.feature_batch_size,
            args.workers,
        )
        if list(id_array["paths"]) != list(arrays[role]["paths"]):
            raise RuntimeError(f"ID/OE sample order differs for {role}")
        id_values = logits(id_teacher, id_array["features"], device)
        id_energy_raw[role] = energy_known_score(id_values)
        id_msp_raw[role] = msp_score(id_values)
        id_maxlogit_raw[role] = max_logit_score(id_values)
        id_predictions[role] = id_values.argmax(axis=1)
    id_energy_quantile = {
        role: empirical_id_cdf(id_energy_raw["calibration_id"], id_energy_raw[role])
        for role in ROLES
    }
    id_energy_threshold = id_threshold(id_energy_raw["threshold_id"])
    id_energy_boundary = float(empirical_id_cdf(
        id_energy_raw["calibration_id"], np.asarray([id_energy_threshold])
    )[0])
    energy_margin = {
        role: calibrated_boundary_margin(
            id_energy_quantile[role],
            id_energy_raw[role],
            np.zeros(len(id_energy_raw[role]), dtype=np.int64),
            np.asarray([id_energy_boundary]),
            id_energy_threshold,
        )
        for role in ROLES
    }
    for role in ROLES:
        if not np.array_equal(
            energy_margin[role] >= 0.0,
            id_energy_raw[role] >= id_energy_threshold,
        ):
            raise RuntimeError("Calibrated Energy anchor changed its raw decision")
    del id_teacher, id_backbone, id_checkpoint
    torch.cuda.empty_cache()

    aligned_quantile, aligned_metadata, fallback_scores, fallback_predictions = (
        _hierarchical_maps(aligned_raw, predictions, classes)
    )
    raw_threshold = id_threshold(aligned_raw["threshold_id"])
    class_boundaries, boundary_metadata = hierarchical_predicted_class_id_cdf(
        aligned_raw["threshold_id"],
        predictions["threshold_id"],
        fallback_scores,
        fallback_predictions,
        np.full(len(classes), raw_threshold, dtype=np.float64),
        np.arange(len(classes), dtype=np.int64),
        len(classes),
        min_count=20,
    )
    if boundary_metadata != aligned_metadata:
        raise RuntimeError("HACM score and boundary references differ")
    hacm_margin = {
        role: calibrated_boundary_margin(
            aligned_quantile[role],
            aligned_raw[role],
            predictions[role],
            class_boundaries,
            raw_threshold,
        )
        for role in ROLES
    }
    for role in ROLES:
        if not np.array_equal(
            hacm_margin[role] >= 0.0, aligned_raw[role] >= raw_threshold
        ):
            raise RuntimeError("Recomputed HACM changed its raw operating decision")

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
    knn_quantile, knn_metadata, _, _ = _hierarchical_maps(
        knn_raw, predictions, classes
    )

    hacm_quantile = {
        role: empirical_id_cdf(hacm_margin["calibration_id"], hacm_margin[role])
        for role in ROLES
    }
    joint = {
        role: np.minimum(hacm_quantile[role], knn_quantile[role])
        for role in ROLES
    }
    rethresholded_three_branch = {
        role: np.minimum(id_energy_quantile[role], joint[role])
        for role in ROLES
    }
    veto_threshold, fitted_acceptance = fit_auxiliary_veto_threshold(
        energy_margin["threshold_id"],
        joint["threshold_id"],
        target_acceptance=TARGET_ID_ACCEPTANCE,
    )
    bounded_veto = {
        role: bounded_veto_margin(
            energy_margin[role], joint[role], veto_threshold
        )
        for role in ROLES
    }
    subset_checks = {
        role: bool(np.all(
            (bounded_veto[role] >= 0.0) <= (energy_margin[role] >= 0.0)
        ))
        for role in ROLES
    }
    if not all(subset_checks.values()):
        raise RuntimeError("Bounded-veto acceptance is not a subset of Energy")

    # Threshold replay: prove the method is bit-identical to the frozen final.
    replay = {
        "energy_raw_threshold": (
            id_energy_threshold, frozen["energy_raw_threshold"]
        ),
        "energy_calibrated_boundary": (
            id_energy_boundary, frozen["energy_calibrated_boundary"]
        ),
        "auxiliary_veto_threshold": (
            veto_threshold, frozen["auxiliary_veto_threshold"]
        ),
        "fitted_threshold_id_acceptance": (
            fitted_acceptance, frozen["fitted_threshold_id_acceptance"]
        ),
    }
    for name, (current, expected) in replay.items():
        if abs(float(current) - float(expected)) > REPLAY_TOLERANCE:
            raise RuntimeError(
                f"Threshold replay failed for {name}: {current} != {expected}"
            )
    if {str(k): v for k, v in memory_counts.items()} != frozen.get("memory_counts"):
        raise RuntimeError("kNN memory counts differ from the frozen final run")
    if {str(k): v for k, v in aligned_metadata.items()} != frozen.get(
        "aligned_reference_metadata"
    ):
        raise RuntimeError("HACM reference metadata differs from the frozen final run")

    full_train = _role(rows, "train_id")
    train_counts = {name: sum(row["label"] == name for row in full_train) for name in classes}
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        : max(1, len(classes) // 3)
    ]
    methods = {
        "id_msp_raw": (
            id_msp_raw,
            id_threshold(id_msp_raw["threshold_id"]),
            id_predictions,
        ),
        "id_maxlogit_raw": (
            id_maxlogit_raw,
            id_threshold(id_maxlogit_raw["threshold_id"]),
            id_predictions,
        ),
        "id_energy_raw": (
            id_energy_raw,
            id_energy_threshold,
            id_predictions,
        ),
        "oe_hacm_recomputed": (hacm_margin, 0.0, predictions),
        "predicted_class_knn50_percentile": (
            knn_quantile,
            id_threshold(knn_quantile["threshold_id"]),
            predictions,
        ),
        "oe_hacm_predicted_class_knn_min": (
            joint,
            id_threshold(joint["threshold_id"]),
            predictions,
        ),
        "rethresholded_three_branch_ablation": (
            rethresholded_three_branch,
            id_threshold(rethresholded_three_branch["threshold_id"]),
            id_predictions,
        ),
        PRIMARY_METHOD: (
            bounded_veto,
            0.0,
            id_predictions,
        ),
    }
    metrics = {}
    for name, (scores, threshold, method_predictions) in methods.items():
        metrics[name] = evaluate_method(
            name,
            scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            method_predictions["test_id"], method_predictions["ood_test"], threshold,
            classes, tail_classes,
        )

    baseline = metrics["id_energy_raw"]
    candidate = metrics[PRIMARY_METHOD]
    gains = {
        "macro_far": baseline["macro_far"] - candidate["macro_far"],
        "macro_auroc_id_positive": (
            candidate["macro_auroc_id_positive"] - baseline["macro_auroc_id_positive"]
        ),
        "standard_fpr95": baseline["standard_fpr95"] - candidate["standard_fpr95"],
        "macro_f1_k1": candidate["macro_f1_k1"] - baseline["macro_f1_k1"],
    }
    checks = {
        "macro_far_improves_1pp_vs_id_energy": gains["macro_far"] >= 0.01,
        "macro_auroc_not_worse_vs_id_energy": gains["macro_auroc_id_positive"] >= 0.0,
        "fpr95_not_worse_vs_id_energy": gains["standard_fpr95"] >= 0.0,
        "macro_f1_k1_within_0p5pp_vs_id_energy": gains["macro_f1_k1"] >= -0.005,
        "threshold_id_acceptance_93p5_to_94p5": (
            0.935 <= candidate["threshold_id_acceptance"] <= 0.945
        ),
        "accepted_set_subset_of_id_energy": all(subset_checks.values()),
        "threshold_replay_matches_frozen_final": True,
    }

    resolved = {
        "protocol": "ftof-v24-prospective",
        "spec_path": str(spec_path),
        "spec_sha256": _file_sha256(spec_path),
        "v24_manifest_lock_sha256": _file_sha256(lock_path),
        "oe_checkpoint": str(checkpoint_path),
        "oe_checkpoint_sha256": _file_sha256(checkpoint_path),
        "id_checkpoint": str(id_checkpoint_path),
        "id_checkpoint_sha256": _file_sha256(id_checkpoint_path),
        "frozen_final_metrics": str(final_metrics_path),
        "frozen_final_metrics_sha256": _file_sha256(final_metrics_path),
        "manifest_sha256": manifest_sha,
        "base_manifest_sha256": lock["base_manifest_sha256"],
        "implementation_sha256": {
            "runner": _file_sha256(Path(__file__).resolve()),
            "knn": _file_sha256(project / "src/mineral_ftof/knn.py"),
            "prototype_normalization": _file_sha256(project / "src/mineral_ftof/prototype.py"),
            "fusion": _file_sha256(project / "src/mineral_ftof/fusion.py"),
            "safeguard": _file_sha256(project / "src/mineral_ftof/safeguard.py"),
            "metrics": _file_sha256(project / "src/mineral_ftof/metrics.py"),
        },
        "fold": fold,
        "seed": seed,
        "memory_samples_per_class_cap": args.max_memory_per_class,
        "knn_k": args.knn_k,
        "memory_counts": {str(key): value for key, value in memory_counts.items()},
        "aligned_reference_metadata": {str(key): value for key, value in aligned_metadata.items()},
        "knn_reference_metadata": {str(key): value for key, value in knn_metadata.items()},
        "fusion_rule": "fixed_energy_anchor_and_minimum_oe_hacm_knn_auxiliary_veto",
        "energy_raw_threshold": id_energy_threshold,
        "energy_calibrated_boundary": id_energy_boundary,
        "target_threshold_id_acceptance": TARGET_ID_ACCEPTANCE,
        "fitted_threshold_id_acceptance": fitted_acceptance,
        "auxiliary_veto_threshold": veto_threshold,
        "acceptance_subset_checks": subset_checks,
        "threshold_rule": "fixed_zero_margin; Energy boundary unchanged; veto fit on Threshold-ID only",
        "threshold_replay": {
            name: {"current": float(current), "frozen": float(expected)}
            for name, (current, expected) in replay.items()
        },
        "v24_ood_species": lock["folds"][fold]["ood_species"],
        "v24_ood_images": lock["folds"][fold]["ood_images"],
        "evidence_level": (
            "prospective balanced-species confirmation; frozen v23-final method; "
            "single read; does not replace the locked v23 Test_OOD primary table"
        ),
    }
    token = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:10]
    output = args.output_root / f"v24_prospective_{fold}_seed{seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    _write_evidence(
        output / "v24_prospective_evidence.csv",
        arrays, classes, predictions, id_predictions,
        aligned_raw, hacm_margin, hacm_quantile,
        knn_raw, knn_quantile, nearest_indices,
        id_energy_raw, id_energy_quantile,
        energy_margin, joint, bounded_veto, candidate["threshold"],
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
    consumed_lock.parent.mkdir(parents=True, exist_ok=True)
    consumed_lock.write_text(
        json.dumps({
            "status": "consumed",
            "metrics_path": str(result),
            "note": "Delete this lock only for a documented, non-tuning rerun.",
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for name, metric in metrics.items():
        print(
            f"{name:42s} FAR={metric['macro_far']:.4f} "
            f"AUROC={metric['macro_auroc_id_positive']:.4f} "
            f"FPR95={metric['standard_fpr95']:.4f} "
            f"K+1F1={metric['macro_f1_k1']:.4f}"
        )
    print("Gate:", json.dumps(payload["gate"]))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
