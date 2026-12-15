#!/usr/bin/env python
"""Frozen-DINO DODA screen on consumed development folds only."""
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
from mineral_ftof.doda import (
    calibrated_log_energy,
    doda_stream,
    fit_energy_filter,
    global_log_energy,
    initial_outlier_distribution,
    stable_hash_order,
)
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import logits, teacher_score, train_teacher

from run_pilot import extract, make_extractor


ORDER_SEEDS = (42, 3407, 2026)


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([r for r in rows if r["role"] == role], limit, namespace)


def split_mixed(values, id_count):
    return values[:id_count], values[id_count:]


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="DODA frozen-feature direction screen")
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
    parser.add_argument("--alpha", type=float, default=3.0)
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
        "order_seeds": ORDER_SEEDS,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "role_counts": {key: len(value) for key, value in roles.items()},
        "evidence_level": "consumed-development frozen-feature DODA screen",
        "forbidden_test_ood": True,
    })
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"doda_{args.fold}_{args.backbone}_{token}"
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
    counts = {name: sum(r["label"] == name for r in full_train_rows) for name in classes}
    tail_classes = sorted(classes, key=lambda c: (counts[c], c))[:max(1, len(classes) // 3)]

    teacher, teacher_history = train_teacher(
        arrays["train_id"]["features"], arrays["train_id"]["labels"], len(classes),
        device, args.epochs, args.head_lr, 256, args.seed,
    )
    aux_sources = np.asarray([row["source_group"] for row in roles["train_aux"]])
    aux_sampling_ids, aux_names = auxiliary_group_ids(
        arrays["train_aux"]["names"], aux_sources, "semantic"
    )
    single_ids = np.zeros(len(arrays["train_aux"]["features"]), dtype=np.int64)
    detector, detector_history = train_multi_abstention(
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
        256,
        args.aux_weight,
        args.seed,
        aux_sampling_group_ids=aux_sampling_ids,
    )

    all_roles = ("train_id", "train_aux", "threshold_id", "test_id", "ood_test")
    detector_logits = {
        role: logits(detector, arrays[role]["features"], device) for role in all_roles
    }
    id_logits = {role: value[:, :len(classes)] for role, value in detector_logits.items()}
    predictions = {
        role: np.argmax(id_logits[role], axis=1) for role in ("test_id", "ood_test")
    }

    pooled = initial_outlier_distribution(id_logits["train_aux"])
    balanced = initial_outlier_distribution(
        id_logits["train_aux"], arrays["train_aux"]["names"], class_balanced=True
    )
    energy_filter = fit_energy_filter(id_logits["train_id"], alpha=args.alpha)

    method_defs = {
        "teacher_energy": (
            {
                role: teacher_score(logits(teacher, arrays[role]["features"], device))
                for role in ("threshold_id", "test_id", "ood_test")
            },
            predictions,
        ),
        "ocl_single": (
            {
                role: multi_abstention_score(detector_logits[role], len(classes))
                for role in ("threshold_id", "test_id", "ood_test")
            },
            predictions,
        ),
        "ocl_id_energy": (
            {
                role: global_log_energy(id_logits[role])
                for role in ("threshold_id", "test_id", "ood_test")
            },
            predictions,
        ),
        "static_pooled": (
            {
                role: calibrated_log_energy(id_logits[role], pooled)
                for role in ("threshold_id", "test_id", "ood_test")
            },
            predictions,
        ),
        "static_balanced": (
            {
                role: calibrated_log_energy(id_logits[role], balanced)
                for role in ("threshold_id", "test_id", "ood_test")
            },
            predictions,
        ),
    }

    mixed_logits = np.concatenate([id_logits["test_id"], id_logits["ood_test"]], axis=0)
    mixed_paths = np.concatenate([arrays["test_id"]["paths"], arrays["ood_test"]["paths"]])
    threshold_paths = arrays["threshold_id"]["paths"]
    doda_audit = {}
    for init_name, initial in (("pooled", pooled), ("balanced", balanced)):
        for order_seed in ORDER_SEEDS:
            namespace = f"doda-v1:{args.fold}:{order_seed}"
            threshold_order = stable_hash_order(threshold_paths, namespace + ":threshold")
            threshold_scores, threshold_audit = doda_stream(
                id_logits["threshold_id"], initial, energy_filter, threshold_order
            )
            mixed_order = stable_hash_order(mixed_paths, namespace + ":mixed")
            mixed_scores, mixed_audit = doda_stream(
                mixed_logits, initial, energy_filter, mixed_order
            )
            id_scores, ood_scores = split_mixed(mixed_scores, len(id_logits["test_id"]))
            name = f"doda_{init_name}_order{order_seed}"
            method_defs[name] = (
                {
                    "threshold_id": threshold_scores,
                    "test_id": id_scores,
                    "ood_test": ood_scores,
                },
                predictions,
            )
            doda_audit[name] = {
                "threshold_stream": threshold_audit,
                "mixed_stream": mixed_audit,
            }

    payload = {
        "config": resolved,
        "classes": classes,
        "train_class_counts": counts,
        "tail_classes": tail_classes,
        "aux_classes": aux_names,
        "energy_filter": energy_filter,
        "initial_distribution": {
            "pooled": pooled.tolist(),
            "class_balanced": balanced.tolist(),
        },
        "methods": {},
        "doda_audit": doda_audit,
        "training": {
            "teacher_loss": teacher_history,
            "detector_loss": detector_history,
        },
    }
    for name, (scores, method_predictions) in method_defs.items():
        threshold = id_threshold(scores["threshold_id"])
        payload["methods"][name] = evaluate_method(
            name,
            scores["threshold_id"],
            scores["test_id"],
            scores["ood_test"],
            arrays["ood_test"]["names"],
            arrays["test_id"]["labels"],
            method_predictions["test_id"],
            method_predictions["ood_test"],
            threshold,
            classes,
            tail_classes,
        )

    baseline = payload["methods"]["ocl_single"]
    summaries = {}
    for init_name in ("pooled", "balanced"):
        names = [f"doda_{init_name}_order{seed}" for seed in ORDER_SEEDS]
        summaries[init_name] = {
            "macro_far_mean": float(np.mean([payload["methods"][n]["macro_far"] for n in names])),
            "macro_far_std": float(np.std([payload["methods"][n]["macro_far"] for n in names])),
            "macro_auroc_mean": float(np.mean([
                payload["methods"][n]["macro_auroc_id_positive"] for n in names
            ])),
            "macro_auroc_std": float(np.std([
                payload["methods"][n]["macro_auroc_id_positive"] for n in names
            ])),
            "id_acceptance_mean": float(np.mean([
                payload["methods"][n]["id_acceptance"] for n in names
            ])),
        }
        summaries[init_name]["baseline_minus_doda_far_pp"] = (
            100 * (baseline["macro_far"] - summaries[init_name]["macro_far_mean"])
        )
        summaries[init_name]["doda_minus_baseline_auroc_pp"] = (
            100 * (summaries[init_name]["macro_auroc_mean"]
                   - baseline["macro_auroc_id_positive"])
        )
    payload["order_summary"] = summaries

    result = output / "metrics.json"
    result.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    for name, metric in payload["methods"].items():
        print(f"{name:30s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f} "
              f"IDaccept={metric['id_acceptance']:.4f}")
    print(json.dumps(summaries, indent=2))
    print(f"result: {result}")


if __name__ == "__main__":
    main()

