#!/usr/bin/env python
"""Frozen-DINO directional screen for semantic multi-abstention OCL.

This script is deliberately limited to consumed Fold1--Fold3 and never reads
Test_OOD. It is a cheap go/no-go screen, not the formal LoRA experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.abstention import (
    auxiliary_group_ids, multi_abstention_score,
    train_decoupled_classifier, train_multi_abstention,
)
from mineral_ftof.models import logits, teacher_score, train_teacher
from mineral_ftof.calibration import id_threshold

# Reuse the already tested local DINO loader and feature extraction path.
from run_pilot import extract, make_extractor


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([r for r in rows if r["role"] == role], limit, namespace)


def abstention_profile(values, classes, group_names, sample_labels):
    probabilities = torch.softmax(torch.as_tensor(values, dtype=torch.float32), dim=1)
    abstention = probabilities[:, classes:].numpy()
    total = abstention.sum(axis=1, keepdims=True)
    conditional = abstention / np.maximum(total, 1e-12)
    entropy = -(conditional * np.log(np.maximum(conditional, 1e-12))).sum(axis=1)
    result = {}
    for label in sorted(set(sample_labels.tolist())):
        mask = sample_labels == label
        mean_conditional = conditional[mask].mean(axis=0)
        result[label] = {
            "mean_total_rejection_mass": float(abstention[mask].sum(axis=1).mean()),
            "mean_conditional_entropy": float(entropy[mask].mean()),
            "dominant_group": group_names[int(np.argmax(mean_conditional))],
            "conditional_group_distribution": {
                name: float(value) for name, value in zip(group_names, mean_conditional)
            },
        }
    return result


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="MSAD-OCL frozen-feature direction screen")
    parser.add_argument("--fold", choices=["fold1", "fold2", "fold3"], default="fold1")
    parser.add_argument("--backbone", choices=["resnet18", "dinov2_vitb14"],
                        default="dinov2_vitb14")
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/pilots")
    parser.add_argument("--max-train-per-class", type=int, default=300)
    parser.add_argument("--max-eval-per-class", type=int, default=150)
    parser.add_argument("--max-aux-per-class", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--classifier-epochs", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--aux-weight", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = args.manifest_dir / f"{args.fold}.csv"
    rows = read_manifest(manifest)
    if any(r["relative_path"].startswith("Test_OOD/") for r in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")

    full_train_rows = [r for r in rows if r["role"] == "train_id"]
    roles = {
        "train_id": select_rows(rows, "train_id", args.max_train_per_class,
                                f"{args.fold}:msad:train"),
        "train_aux": select_rows(rows, "train_aux", args.max_aux_per_class,
                                 f"{args.fold}:msad:aux"),
        "threshold_id": select_rows(rows, "threshold_id", args.max_eval_per_class,
                                    f"{args.fold}:msad:thr"),
        "test_id": select_rows(rows, "test_id", args.max_eval_per_class,
                               f"{args.fold}:msad:idtest"),
        "ood_test": select_rows(rows, "ood_test", args.max_eval_per_class,
                                f"{args.fold}:msad:ood"),
    }
    if any(not value for value in roles.values()):
        raise RuntimeError({key: len(value) for key, value in roles.items()})

    resolved = vars(args).copy()
    resolved.update({
        "device": device,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "role_counts": {key: len(value) for key, value in roles.items()},
        "evidence_level": "consumed-development frozen-feature directional screen",
        "forbidden_test_ood": True,
    })
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"msad_{args.fold}_{args.backbone}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, default=str), encoding="utf-8"
    )

    extractor, transform = make_extractor(args.backbone, device)
    arrays = {}
    for role, role_rows in roles.items():
        arrays[role] = extract(
            extractor,
            ManifestImageDataset(args.data_root, role_rows, transform),
            device,
            args.batch_size,
            args.workers,
        )
    del extractor
    if device == "cuda":
        torch.cuda.empty_cache()

    classes = sorted({r["label"] for r in full_train_rows})
    counts = {c: sum(r["label"] == c for r in full_train_rows) for c in classes}
    tail_classes = sorted(classes, key=lambda c: (counts[c], c))[:max(1, len(classes) // 3)]
    teacher, teacher_history = train_teacher(
        arrays["train_id"]["features"], arrays["train_id"]["labels"], len(classes),
        device, args.epochs, args.head_lr, 256, args.seed,
    )

    aux_labels = arrays["train_aux"]["names"]
    aux_sources = np.asarray([r["source_group"] for r in roles["train_aux"]])
    semantic_sampling_ids, semantic_sampling_names = auxiliary_group_ids(
        aux_labels, aux_sources, "semantic"
    )
    if len(semantic_sampling_names) != 10:
        raise RuntimeError(f"Expected 10 Train_OOD classes, found {semantic_sampling_names}")
    grouping = {}
    detectors = {}
    histories = {}
    for mode in ("single", "hash", "semantic"):
        group_ids, group_names = auxiliary_group_ids(
            aux_labels, aux_sources, mode, groups=len(set(aux_labels.tolist())),
            namespace=f"msad-ocl-v1:{args.fold}:{args.seed}",
        )
        detector, history = train_multi_abstention(
            teacher,
            arrays["train_id"]["features"],
            arrays["train_id"]["labels"],
            arrays["train_aux"]["features"],
            group_ids,
            len(classes),
            len(group_names),
            device,
            args.epochs,
            args.head_lr,
            256,
            args.aux_weight,
            args.seed,
            aux_sampling_group_ids=semantic_sampling_ids,
        )
        grouping[mode] = {
            "names": group_names,
            "counts": np.bincount(group_ids, minlength=len(group_names)).tolist(),
        }
        detectors[mode] = detector
        histories[mode] = history

    classifier, classifier_history = train_decoupled_classifier(
        detectors["semantic"],
        arrays["train_id"]["features"],
        arrays["train_id"]["labels"],
        len(classes),
        device,
        args.classifier_epochs,
        args.head_lr,
        256,
        args.seed + 20,
    )

    eval_roles = ("threshold_id", "test_id", "ood_test")
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in eval_roles
    }
    detector_logits = {
        mode: {
            role: logits(model, arrays[role]["features"], device) for role in eval_roles
        }
        for mode, model in detectors.items()
    }
    classifier_logits = {
        role: logits(classifier, arrays[role]["features"], device) for role in ("test_id", "ood_test")
    }

    teacher_scores = {role: teacher_score(teacher_logits[role]) for role in eval_roles}
    detector_scores = {
        mode: {
            role: multi_abstention_score(values, len(classes))
            for role, values in role_logits.items()
        }
        for mode, role_logits in detector_logits.items()
    }
    teacher_pred = {
        role: np.argmax(teacher_logits[role], axis=1) for role in ("test_id", "ood_test")
    }
    detector_pred = {
        mode: {
            role: np.argmax(values[role][:, :len(classes)], axis=1)
            for role in ("test_id", "ood_test")
        }
        for mode, values in detector_logits.items()
    }
    classifier_pred = {
        role: np.argmax(classifier_logits[role], axis=1) for role in ("test_id", "ood_test")
    }

    method_defs = {
        "teacher_energy": (teacher_scores, teacher_pred),
        "ocl_single": (detector_scores["single"], detector_pred["single"]),
        "hash_m10": (detector_scores["hash"], detector_pred["hash"]),
        "semantic_m10": (detector_scores["semantic"], detector_pred["semantic"]),
        "semantic_m10_decoupled": (detector_scores["semantic"], classifier_pred),
    }
    payload = {
        "config": resolved,
        "classes": classes,
        "train_class_counts": counts,
        "tail_classes": tail_classes,
        "aux_grouping": grouping,
        "methods": {},
    }
    for name, (scores, predictions) in method_defs.items():
        threshold = id_threshold(scores["threshold_id"])
        payload["methods"][name] = evaluate_method(
            name, scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold, classes, tail_classes,
        )

    semantic = payload["methods"]["semantic_m10"]
    single = payload["methods"]["ocl_single"]
    decoupled = payload["methods"]["semantic_m10_decoupled"]
    hashed = payload["methods"]["hash_m10"]
    payload["deltas"] = {
        "single_minus_semantic_macro_far_pp":
            100 * (single["macro_far"] - semantic["macro_far"]),
        "semantic_minus_hash_macro_far_pp":
            100 * (hashed["macro_far"] - semantic["macro_far"]),
        "semantic_minus_single_auroc_pp":
            100 * (semantic["macro_auroc_id_positive"] - single["macro_auroc_id_positive"]),
        "decoupled_minus_joint_macro_f1_k1_pp":
            100 * (decoupled["macro_f1_k1"] - semantic["macro_f1_k1"]),
    }
    payload["semantic_abstention_profile"] = abstention_profile(
        detector_logits["semantic"]["ood_test"],
        len(classes),
        grouping["semantic"]["names"],
        arrays["ood_test"]["names"],
    )
    payload["training"] = {
        "teacher_loss": teacher_history,
        "detector_loss": histories,
        "classifier_loss": classifier_history,
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, metric in payload["methods"].items():
        print(f"{name:25s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f}")
    print(json.dumps(payload["deltas"], indent=2))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
