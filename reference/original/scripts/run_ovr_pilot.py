#!/usr/bin/env python
"""Frozen-DINO one-vs-rest rejection-head screen on consumed dev folds."""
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
from mineral_ftof.manifest import verify_manifest_lock
from mineral_ftof.models import logits, teacher_score, train_teacher
from mineral_ftof.ovr import (
    binary_score,
    ovr_score,
    train_binary_head,
    train_ovr_head,
)

from run_pilot import extract, make_extractor


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([r for r in rows if r["role"] == role], limit, namespace)


def weight_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def expert_profile(values, group_names, classes):
    probabilities = torch.sigmoid(torch.as_tensor(values, dtype=torch.float32)).numpy()
    top = probabilities.argmax(axis=1)
    maximum = probabilities.max(axis=1)
    groups = np.asarray(group_names).astype(str)
    result = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        counts = np.bincount(top[mask], minlength=len(classes))
        order = np.argsort(-counts)[:5]
        result[group] = {
            "count": int(mask.sum()),
            "mean_max_probability": float(maximum[mask].mean()),
            "mean_active_heads_at_0p5": float((probabilities[mask] >= 0.5).sum(axis=1).mean()),
            "top_firing_experts": [
                {"class": classes[idx], "count": int(counts[idx])}
                for idx in order if counts[idx] > 0
            ],
        }
    return result


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="OvR frozen-feature direction screen")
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
    parser.add_argument("--ocl-aux-weight", type=float, default=0.05)
    parser.add_argument("--hard-aux-weights", type=float, nargs="+",
                        default=[0.05, 0.2, 1.0])
    parser.add_argument("--mean-aux-weight", type=float, default=1.0)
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
    verify_manifest_lock(manifest, args.fold)
    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")

    full_train_rows = [row for row in rows if row["role"] == "train_id"]
    # Reuse the exact deterministic subsets used by the preceding MSAD/DODA/RNA screens.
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

    gate = {
        "primary": "macro_far at threshold fixed by 95% threshold-ID acceptance",
        "pass_if_far_gain_pp_at_least": 2.0,
        "and_auroc_delta_pp_at_least": -0.5,
        "and_k1_f1_delta_pp_at_least": -1.0,
        "selection": "lowest Fold1 macro FAR; tie-break by highest AUROC",
        "confirmation": "lock selected weight before Fold2 and Fold3",
    }
    resolved = vars(args).copy()
    resolved.update({
        "device": device,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "role_counts": {key: len(value) for key, value in roles.items()},
        "evidence_level": "consumed-development frozen-feature OVR screen",
        "forbidden_test_ood": True,
        "pre_registered_gate": gate,
    })
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"ovr_{args.fold}_{args.backbone}_{token}"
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
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], single_ids,
        len(classes), 1, device,
        args.epochs, args.head_lr, args.train_batch_size, args.ocl_aux_weight, args.seed,
        aux_sampling_group_ids=aux_group_ids,
    )

    variant_specs = {
        "ovr_id_only": {"aux_mode": "none", "aux_weight": 0.0},
        f"ovr_mean_w{weight_tag(args.mean_aux_weight)}": {
            "aux_mode": "mean", "aux_weight": args.mean_aux_weight,
        },
    }
    for weight in args.hard_aux_weights:
        variant_specs[f"ovr_hard_w{weight_tag(weight)}"] = {
            "aux_mode": "hard", "aux_weight": weight,
        }

    ovr_models = {}
    ovr_history = {}
    for name, spec in variant_specs.items():
        model, history = train_ovr_head(
            teacher,
            arrays["train_id"]["features"], arrays["train_id"]["labels"],
            arrays["train_aux"]["features"], aux_group_ids,
            len(classes), device,
            aux_mode=spec["aux_mode"], epochs=args.epochs, lr=args.head_lr,
            batch_size=args.train_batch_size, aux_weight=spec["aux_weight"],
            seed=args.seed,
        )
        ovr_models[name] = model
        ovr_history[name] = history

    binary, binary_history = train_binary_head(
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], aux_group_ids,
        len(classes), device,
        epochs=args.epochs, lr=args.head_lr,
        batch_size=args.train_batch_size, seed=args.seed,
    )

    eval_roles = ("threshold_id", "test_id", "ood_test")
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in eval_roles
    }
    ocl_logits = {role: logits(ocl, arrays[role]["features"], device) for role in eval_roles}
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
            {role: multi_abstention_score(ocl_logits[role], len(classes))
             for role in eval_roles},
            ocl_predictions,
        ),
    }
    binary_scores = {
        role: binary_score(logits(binary, arrays[role]["features"], device))
        for role in eval_roles
    }
    method_defs["binary_global_teacherpred"] = (binary_scores, teacher_predictions)

    activation_profiles = {}
    for name, model in ovr_models.items():
        role_logits = {
            role: logits(model, arrays[role]["features"], device) for role in eval_roles
        }
        scores = {role: ovr_score(role_logits[role]) for role in eval_roles}
        own_predictions = {
            role: np.argmax(role_logits[role], axis=1) for role in ("test_id", "ood_test")
        }
        method_defs[f"{name}_teacherpred"] = (scores, teacher_predictions)
        method_defs[f"{name}_selfpred"] = (scores, own_predictions)
        activation_profiles[name] = {
            "id": expert_profile(role_logits["test_id"], arrays["test_id"]["names"], classes),
            "ood": expert_profile(role_logits["ood_test"], arrays["ood_test"]["names"], classes),
        }

    payload = {
        "config": resolved,
        "classes": classes,
        "train_class_counts": counts,
        "tail_classes": tail_classes,
        "aux_classes": aux_names,
        "variant_specs": variant_specs,
        "methods": {},
        "activation_profiles": activation_profiles,
        "training": {
            "teacher_loss": teacher_history,
            "ocl_loss": ocl_history,
            "ovr": ovr_history,
            "binary": binary_history,
        },
    }
    for name, (scores, predictions) in method_defs.items():
        threshold = id_threshold(scores["threshold_id"])
        payload["methods"][name] = evaluate_method(
            name,
            scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold,
            classes, tail_classes,
        )

    hard_methods = [
        f"ovr_hard_w{weight_tag(weight)}_teacherpred" for weight in args.hard_aux_weights
    ]
    selected = min(
        hard_methods,
        key=lambda name: (
            payload["methods"][name]["macro_far"],
            -payload["methods"][name]["macro_auroc_id_positive"],
        ),
    )
    baseline = payload["methods"]["ocl_single"]
    candidate = payload["methods"][selected]
    deltas = {
        "selected_method": selected,
        "ocl_minus_selected_macro_far_pp":
            100 * (baseline["macro_far"] - candidate["macro_far"]),
        "selected_minus_ocl_auroc_pp":
            100 * (candidate["macro_auroc_id_positive"]
                   - baseline["macro_auroc_id_positive"]),
        "selected_minus_ocl_k1_f1_pp":
            100 * (candidate["macro_f1_k1"] - baseline["macro_f1_k1"]),
    }
    deltas["screen_gate_passed"] = bool(
        deltas["ocl_minus_selected_macro_far_pp"] >= gate["pass_if_far_gain_pp_at_least"]
        and deltas["selected_minus_ocl_auroc_pp"] >= gate["and_auroc_delta_pp_at_least"]
        and deltas["selected_minus_ocl_k1_f1_pp"] >= gate["and_k1_f1_delta_pp_at_least"]
    )
    payload["deltas"] = deltas

    result = output / "metrics.json"
    result.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    for name, metric in payload["methods"].items():
        print(f"{name:32s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f} "
              f"IDacc={metric['id_accuracy']:.4f} "
              f"tailAccept={metric['tail_acceptance']:.4f}")
    print(json.dumps(deltas, indent=2))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
