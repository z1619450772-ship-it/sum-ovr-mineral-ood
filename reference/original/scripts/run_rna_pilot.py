#!/usr/bin/env python
"""Frozen-DINO RNA adapter screen on consumed development folds only."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from mineral_ftof.abstention import (
    auxiliary_group_ids,
    multi_abstention_score,
    train_multi_abstention,
)
from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import logits, teacher_score, train_teacher
from mineral_ftof.rna import representation_norm_score, train_rna_adapter

from run_pilot import extract, make_extractor


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([r for r in rows if r["role"] == role], limit, namespace)


def norm_profile(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(str)
    return {
        name: {
            "count": int(np.sum(labels == name)),
            "mean": float(scores[labels == name].mean()),
            "std": float(scores[labels == name].std()),
            "q05": float(np.quantile(scores[labels == name], 0.05)),
            "q50": float(np.quantile(scores[labels == name], 0.50)),
        }
        for name in sorted(set(labels.tolist()))
    }


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="RNA frozen-DINO direction screen")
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
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--aux-weight", type=float, default=0.05)
    parser.add_argument("--rna-weight", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = args.manifest_dir / f"{args.fold}.csv"
    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")

    full_train_rows = [row for row in rows if row["role"] == "train_id"]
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
        "evidence_level": "consumed-development frozen-feature RNA adapter screen",
        "forbidden_test_ood": True,
    })
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"rna_{args.fold}_{args.backbone}_{token}"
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

    classes = sorted({row["label"] for row in full_train_rows})
    counts = {name: sum(row["label"] == name for row in full_train_rows) for name in classes}
    count_array = np.asarray([counts[name] for name in classes], dtype=np.int64)
    tail_classes = sorted(classes, key=lambda name: (counts[name], name))[
        :max(1, len(classes) // 3)
    ]

    teacher, teacher_history = train_teacher(
        arrays["train_id"]["features"], arrays["train_id"]["labels"], len(classes),
        device, args.epochs, args.head_lr, args.train_batch_size, args.seed,
    )
    aux_sources = np.asarray([row["source_group"] for row in roles["train_aux"]])
    aux_group_ids, aux_names = auxiliary_group_ids(
        arrays["train_aux"]["names"], aux_sources, "semantic"
    )
    single_ids = np.zeros(len(arrays["train_aux"]["features"]), dtype=np.int64)
    ocl, ocl_history = train_multi_abstention(
        teacher,
        arrays["train_id"]["features"],
        arrays["train_id"]["labels"],
        arrays["train_aux"]["features"],
        single_ids,
        len(classes),
        1,
        device,
        args.epochs,
        args.head_lr,
        args.train_batch_size,
        args.aux_weight,
        args.seed,
        aux_sampling_group_ids=aux_group_ids,
    )

    variants = {
        "la_aux_bn": {"rna_weight": 0.0, "use_aux_bn": True},
        "rna_no_aux_bn": {"rna_weight": args.rna_weight, "use_aux_bn": False},
        "rna_full": {"rna_weight": args.rna_weight, "use_aux_bn": True},
    }
    rna_models = {}
    rna_history = {}
    for name, settings in variants.items():
        model, history = train_rna_adapter(
            arrays["train_id"]["features"],
            arrays["train_id"]["labels"],
            arrays["train_aux"]["features"],
            aux_group_ids,
            count_array,
            len(classes),
            device,
            epochs=args.epochs,
            lr=args.head_lr,
            batch_size=args.train_batch_size,
            rna_weight=settings["rna_weight"],
            tau=args.tau,
            use_aux_bn=settings["use_aux_bn"],
            seed=args.seed,
        )
        rna_models[name] = model
        rna_history[name] = history

    eval_roles = ("threshold_id", "test_id", "ood_test")
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in eval_roles
    }
    ocl_logits = {
        role: logits(ocl, arrays[role]["features"], device) for role in eval_roles
    }
    teacher_predictions = {
        role: np.argmax(teacher_logits[role], axis=1) for role in ("test_id", "ood_test")
    }
    ocl_predictions = {
        role: np.argmax(ocl_logits[role][:, :len(classes)], axis=1)
        for role in ("test_id", "ood_test")
    }

    method_defs = {
        "teacher_energy": (
            {role: teacher_score(teacher_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "ocl_single": (
            {
                role: multi_abstention_score(ocl_logits[role], len(classes))
                for role in eval_roles
            },
            ocl_predictions,
        ),
        "raw_dino_norm": (
            {
                role: np.linalg.norm(arrays[role]["features"], axis=1).astype(np.float64)
                for role in eval_roles
            },
            teacher_predictions,
        ),
    }
    profiles = {}
    for name, model in rna_models.items():
        role_logits = {}
        role_scores = {}
        for role in eval_roles:
            role_logits[role], role_scores[role] = representation_norm_score(
                model, arrays[role]["features"], device
            )
        role_predictions = {
            role: np.argmax(role_logits[role], axis=1) for role in ("test_id", "ood_test")
        }
        method_defs[name] = (role_scores, role_predictions)
        profiles[name] = {
            "id_by_class": norm_profile(
                role_scores["test_id"], arrays["test_id"]["names"]
            ),
            "ood_by_class": norm_profile(
                role_scores["ood_test"], arrays["ood_test"]["names"]
            ),
            "aux_by_class": norm_profile(
                representation_norm_score(
                    model, arrays["train_aux"]["features"], device
                )[1],
                arrays["train_aux"]["names"],
            ),
        }

    payload = {
        "config": resolved,
        "classes": classes,
        "train_class_counts": counts,
        "tail_classes": tail_classes,
        "aux_classes": aux_names,
        "methods": {},
        "norm_profiles": profiles,
        "training": {
            "teacher_loss": teacher_history,
            "ocl_loss": ocl_history,
            "rna": rna_history,
        },
    }
    for name, (scores, predictions) in method_defs.items():
        threshold = id_threshold(scores["threshold_id"])
        payload["methods"][name] = evaluate_method(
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

    baseline = payload["methods"]["ocl_single"]
    full = payload["methods"]["rna_full"]
    control = payload["methods"]["la_aux_bn"]
    payload["deltas"] = {
        "ocl_minus_rna_full_macro_far_pp":
            100 * (baseline["macro_far"] - full["macro_far"]),
        "rna_full_minus_ocl_auroc_pp":
            100 * (full["macro_auroc_id_positive"]
                   - baseline["macro_auroc_id_positive"]),
        "rna_full_minus_ocl_k1_f1_pp":
            100 * (full["macro_f1_k1"] - baseline["macro_f1_k1"]),
        "la_control_minus_rna_full_macro_far_pp":
            100 * (control["macro_far"] - full["macro_far"]),
        "rna_full_minus_la_control_auroc_pp":
            100 * (full["macro_auroc_id_positive"]
                   - control["macro_auroc_id_positive"]),
    }

    result = output / "metrics.json"
    result.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    for name, metric in payload["methods"].items():
        print(f"{name:24s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f} "
              f"IDacc={metric['id_accuracy']:.4f} "
              f"tailAccept={metric['tail_acceptance']:.4f}")
    print(json.dumps(payload["deltas"], indent=2))
    print(f"result: {result}")


if __name__ == "__main__":
    main()

