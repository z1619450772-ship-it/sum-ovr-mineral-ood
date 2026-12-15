#!/usr/bin/env python
"""Minimal AuxOE detector screen on dataset_v23 frozen DINOv2 features.

No backbone training.  Reuses the audited v23 manifests and never reads Test_OOD.
For each fold it:
  * extracts frozen DINOv2-B/14 features for ID and Train_OOD;
  * trains an ID teacher head on ID only;
  * trains two OE detectors that are allowed to see Train_OOD:
      - `aux_binary`: a global ID-vs-Train_OOD linear detector;
      - `aux_ocl`: a K+1 linear detector (one trainable unknown class);
  * calibrates every detector at the 95% Threshold-ID acceptance point and
    reports raw detectors plus pre-declared Energy/ViM/kNN fusions.

Pre-declared primary candidate: class_rank_neg_vim_knn_aux.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from mineral_ftof.abstention import multi_abstention_score, train_multi_abstention
from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.fusion import predicted_class_id_cdf
from mineral_ftof.knn import predicted_class_knn_cosine
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import (
    LinearHead,
    fit_react_threshold,
    logits,
    max_logit_score,
    msp_score,
    negative_entropy_score,
    react_features,
    teacher_score,
    train_teacher,
)
from mineral_ftof.ovr import binary_score, train_binary_head
from mineral_ftof.vim import fit_vim, vim_score

from run_pilot import extract, make_extractor


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([r for r in rows if r["role"] == role], limit, namespace)


def fit_pca(features, dim):
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0, keepdims=True)
    centered = features - mean
    covariance = centered.T @ centered / max(len(features), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:dim]
    components = np.ascontiguousarray(eigenvectors[:, order])
    return mean, components


def project_pca(features, mean, components):
    features = np.asarray(features, dtype=np.float64)
    return (features - mean) @ components


def fit_mahalanobis(features, labels, classes, shrinkage=0.05):
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    means = np.zeros((classes, features.shape[1]), dtype=np.float64)
    for c in range(classes):
        mask = labels == c
        if not np.any(mask):
            raise ValueError(f"Class {c} has no training samples")
        means[c] = features[mask].mean(axis=0)
    centered = features - means[labels]
    covariance = centered.T @ centered / max(len(features), 1)
    covariance += np.eye(features.shape[1], dtype=np.float64) * shrinkage
    inverse = np.linalg.pinv(covariance)
    return means, inverse


def mahalanobis_score(features, means, inverse):
    features = np.asarray(features, dtype=np.float64)
    distances = np.empty((len(features), len(means)), dtype=np.float64)
    for c, mean in enumerate(means):
        delta = features - mean
        distances[:, c] = np.einsum("ij,jk,ik->i", delta, inverse, delta)
    return -np.min(distances, axis=1)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["fold1", "fold2", "fold3"], default="fold1")
    parser.add_argument("--backbone", choices=["dinov2_vitb14"], default="dinov2_vitb14")
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v23")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/v23")
    parser.add_argument("--output-root", type=Path, default=project / "results/v23_screens/auxoe_screen")
    parser.add_argument("--max-train-per-class", type=int, default=300)
    parser.add_argument("--max-aux-per-class", type=int, default=300)
    parser.add_argument("--max-eval-per-class", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--react-quantile", type=float, default=0.90)
    parser.add_argument("--maha-pca-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a visible CUDA GPU")
    device = "cuda"

    manifest = args.manifest_dir / f"{args.fold}.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest}")
    verify_manifest_lock(manifest, args.fold)
    rows = read_manifest(manifest)
    if any(r["relative_path"].startswith("Test_OOD/") for r in rows):
        raise RuntimeError("Forbidden Test_OOD path detected in manifest")

    full_train_rows = [r for r in rows if r["role"] == "train_id"]
    classes = sorted({r["label"] for r in full_train_rows})
    roles = {
        "train_id": select_rows(rows, "train_id", args.max_train_per_class,
                                f"auxoe-v23:{args.fold}:train"),
        "train_aux": select_rows(rows, "train_aux", args.max_aux_per_class,
                                 f"auxoe-v23:{args.fold}:aux"),
        "threshold_id": select_rows(rows, "threshold_id", args.max_eval_per_class,
                                    f"auxoe-v23:{args.fold}:threshold"),
        "test_id": select_rows(rows, "test_id", args.max_eval_per_class,
                               f"auxoe-v23:{args.fold}:test"),
        "ood_test": select_rows(rows, "ood_test", args.max_eval_per_class,
                                f"auxoe-v23:{args.fold}:ood"),
    }
    if any(not value for value in roles.values()):
        raise RuntimeError({key: len(value) for key, value in roles.items()})

    config = vars(args).copy()
    config.update({
        "device": device,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "manifest_lock_sha256": _file_sha256(args.manifest_dir / "manifest_lock.json"),
        "role_counts": {key: len(value) for key, value in roles.items()},
        "evidence_level": "minimal frozen-feature AuxOE screen; not Test_OOD",
    })
    run_token = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
    output = args.output_root / f"{args.fold}_{args.backbone}_{run_token}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    model, transform = make_extractor(args.backbone, device)
    arrays = {}
    for role, role_rows in roles.items():
        arrays[role] = extract(
            model, ManifestImageDataset(args.data_root, role_rows, transform),
            device, args.batch_size, args.workers,
        )
    del model
    torch.cuda.empty_cache()

    teacher, teacher_history = train_teacher(
        arrays["train_id"]["features"], arrays["train_id"]["labels"], len(classes),
        device, args.epochs, args.head_lr, 256, args.seed,
    )

    single_ids = np.zeros(len(arrays["train_aux"]["features"]), dtype=np.int64)
    binary, binary_history = train_binary_head(
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], single_ids,
        len(classes), device,
        epochs=args.epochs, lr=args.head_lr, batch_size=256, seed=args.seed,
    )
    ocl, ocl_history = train_multi_abstention(
        teacher,
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], single_ids,
        len(classes), 1, device,
        args.epochs, args.head_lr, 256, 0.05, args.seed,
        aux_sampling_group_ids=single_ids,
    )

    eval_roles = ("threshold_id", "test_id", "ood_test")
    teacher_logits = {role: logits(teacher, arrays[role]["features"], device) for role in eval_roles}
    binary_logits = {role: logits(binary, arrays[role]["features"], device) for role in eval_roles}
    ocl_logits = {role: logits(ocl, arrays[role]["features"], device) for role in eval_roles}
    predictions = {role: np.argmax(teacher_logits[role], axis=1) for role in eval_roles}

    react_threshold = fit_react_threshold(arrays["threshold_id"]["features"], args.react_quantile)
    rectified = {role: react_features(arrays[role]["features"], react_threshold) for role in eval_roles}
    react_logits = {role: logits(teacher, rectified[role], device) for role in eval_roles}

    pca_mean, pca_components = fit_pca(
        arrays["train_id"]["features"], min(args.maha_pca_dim, arrays["train_id"]["features"].shape[1])
    )
    projected_train = project_pca(arrays["train_id"]["features"], pca_mean, pca_components)
    projected_roles = {role: project_pca(arrays[role]["features"], pca_mean, pca_components) for role in eval_roles}
    means, inverse = fit_mahalanobis(projected_train, arrays["train_id"]["labels"], len(classes))

    weight = teacher.linear.weight.detach().cpu().numpy()
    bias = teacher.linear.bias.detach().cpu().numpy()
    vim_model = fit_vim(arrays["train_id"]["features"], weight, bias, principal_dimension=512)

    scores = {}
    for role in eval_roles:
        scores.setdefault("msp", {})[role] = msp_score(teacher_logits[role])
        scores.setdefault("max_logit", {})[role] = max_logit_score(teacher_logits[role])
        scores.setdefault("negative_entropy", {})[role] = negative_entropy_score(teacher_logits[role])
        scores.setdefault("energy", {})[role] = teacher_score(teacher_logits[role])
        scores.setdefault("react_energy", {})[role] = teacher_score(react_logits[role])
        scores.setdefault("mahalanobis", {})[role] = mahalanobis_score(projected_roles[role], means, inverse)
        vim_out = vim_score(vim_model, arrays[role]["features"], teacher_logits[role])
        scores.setdefault("vim", {})[role] = vim_out[0]
        scores.setdefault("aux_binary", {})[role] = binary_score(binary_logits[role])
        scores.setdefault("aux_ocl", {})[role] = multi_abstention_score(ocl_logits[role], len(classes))

    knn_scores = {}
    for role in eval_roles:
        kth, _, _ = predicted_class_knn_cosine(
            arrays[role]["features"], predictions[role],
            arrays["train_id"]["features"], arrays["train_id"]["labels"],
            len(classes), k=args.knn_k, device="cpu",
        )
        knn_scores[role] = kth
    scores["predicted_class_knn"] = knn_scores

    def l2_norm(values):
        values = np.asarray(values, dtype=np.float32)
        return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-12)

    def max_cosine(query, memory, chunk=1024):
        query = l2_norm(query)
        memory = l2_norm(memory)
        out = np.empty(len(query), dtype=np.float64)
        for start in range(0, len(query), chunk):
            block = query[start:start + chunk]
            out[start:start + chunk] = (block @ memory.T).max(axis=1)
        return out

    id_memory = arrays["train_id"]["features"].astype(np.float32)
    aux_memory = arrays["train_aux"]["features"].astype(np.float32)
    id_nearest = {role: max_cosine(arrays[role]["features"], id_memory) for role in eval_roles}
    aux_nearest = {role: max_cosine(arrays[role]["features"], aux_memory) for role in eval_roles}
    for role in eval_roles:
        scores.setdefault("aux_nearest", {})[role] = -aux_nearest[role]
        scores.setdefault("id_aux_contrast", {})[role] = id_nearest[role] - aux_nearest[role]
        scores.setdefault("id_aux_contrast_knn", {})[role] = knn_scores[role] - aux_nearest[role]

    cdf_maps = {}
    for detector_name in ("negative_entropy", "vim", "predicted_class_knn", "aux_ocl"):
        cdf_maps[detector_name] = {}
        for role in eval_roles:
            mapped, _ = predicted_class_id_cdf(
                scores[detector_name]["threshold_id"],
                predictions["threshold_id"],
                scores[detector_name][role],
                predictions[role],
                len(classes),
                min_count=20,
            )
            cdf_maps[detector_name][role] = mapped
    scores["class_rank_neg_vim_knn"] = {
        role: (cdf_maps["negative_entropy"][role]
               + cdf_maps["vim"][role]
               + cdf_maps["predicted_class_knn"][role]) / 3.0
        for role in eval_roles
    }
    scores["class_rank_neg_vim_aux"] = {
        role: (cdf_maps["negative_entropy"][role]
               + cdf_maps["vim"][role]
               + cdf_maps["aux_ocl"][role]) / 3.0
        for role in eval_roles
    }
    scores["class_rank_neg_vim_knn_aux"] = {
        role: (cdf_maps["negative_entropy"][role]
               + cdf_maps["vim"][role]
               + cdf_maps["predicted_class_knn"][role]
               + cdf_maps["aux_ocl"][role]) / 4.0
        for role in eval_roles
    }

    margins = {}
    for name, score_map in scores.items():
        threshold = id_threshold(score_map["threshold_id"])
        margins[name] = {role: score_map[role] - threshold for role in eval_roles}

    margins["aux_binary_energy_min"] = {
        role: np.minimum(margins["aux_binary"][role], margins["energy"][role]) for role in eval_roles
    }
    margins["aux_binary_energy_mean"] = {
        role: 0.5 * (margins["aux_binary"][role] + margins["energy"][role]) for role in eval_roles
    }
    margins["aux_binary_vim_mean"] = {
        role: 0.5 * (margins["aux_binary"][role] + margins["vim"][role]) for role in eval_roles
    }
    margins["aux_binary_knn_min"] = {
        role: np.minimum(margins["aux_binary"][role], margins["predicted_class_knn"][role]) for role in eval_roles
    }
    margins["aux_binary_vim_energy_mean"] = {
        role: (margins["aux_binary"][role] + margins["vim"][role] + margins["energy"][role]) / 3.0
        for role in eval_roles
    }
    margins["aux_ocl_energy_mean"] = {
        role: 0.5 * (margins["aux_ocl"][role] + margins["energy"][role]) for role in eval_roles
    }
    margins["id_aux_contrast_vim_mean"] = {
        role: 0.5 * (margins["id_aux_contrast"][role] + margins["vim"][role]) for role in eval_roles
    }
    margins["id_aux_contrast_energy_mean"] = {
        role: 0.5 * (margins["id_aux_contrast"][role] + margins["energy"][role]) for role in eval_roles
    }
    margins["aux_nearest_vim_mean"] = {
        role: 0.5 * (margins["aux_nearest"][role] + margins["vim"][role]) for role in eval_roles
    }
    margins["id_aux_contrast_vim_energy_mean"] = {
        role: (margins["id_aux_contrast"][role] + margins["vim"][role] + margins["energy"][role]) / 3.0
        for role in eval_roles
    }
    margins["id_aux_contrast_knn_vim_mean"] = {
        role: (margins["id_aux_contrast_knn"][role] + margins["vim"][role]) / 2.0
        for role in eval_roles
    }

    train_counts = {name: sum(r["label"] == name for r in full_train_rows) for name in classes}
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[: max(1, len(classes) // 3)]
    payload = {
        "config": config,
        "classes": classes,
        "train_class_counts": train_counts,
        "tail_classes": tail_classes,
        "training": {
            "teacher_loss": teacher_history,
            "aux_binary_loss": binary_history,
            "aux_ocl_loss": ocl_history,
        },
        "methods": {},
    }
    for name, margin_map in margins.items():
        threshold = id_threshold(margin_map["threshold_id"])
        payload["methods"][name] = evaluate_method(
            name, margin_map["threshold_id"], margin_map["test_id"], margin_map["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold,
            classes, tail_classes,
        )

    traditional = [
        name for name in ("msp", "max_logit", "negative_entropy", "energy",
                          "react_energy", "mahalanobis", "vim", "predicted_class_knn")
        if name in payload["methods"]
    ]
    best_traditional = max(
        traditional, key=lambda name: payload["methods"][name]["macro_auroc_id_positive"]
    )
    reference = payload["methods"][best_traditional]
    candidate = payload["methods"]["class_rank_neg_vim_knn_aux"]
    gains = {
        "reference": best_traditional,
        "macro_far_pp": 100 * (reference["macro_far"] - candidate["macro_far"]),
        "macro_auroc_pp": 100 * (candidate["macro_auroc_id_positive"] - reference["macro_auroc_id_positive"]),
        "fpr95_pp": 100 * (reference["standard_fpr95"] - candidate["standard_fpr95"]),
        "macro_f1_k1_pp": 100 * (candidate["macro_f1_k1"] - reference["macro_f1_k1"]),
    }
    payload["gate_vs_best_traditional"] = {
        "candidate": "class_rank_neg_vim_knn_aux",
        "reference": best_traditional,
        "gains": gains,
        "checks": {
            "macro_far_improves_1pp": gains["macro_far_pp"] >= 1.0,
            "fpr95_improves_1pp": gains["fpr95_pp"] >= 1.0,
            "macro_auroc_not_worse_0p5pp": gains["macro_auroc_pp"] >= -0.5,
            "macro_f1_k1_within_0p5pp": gains["macro_f1_k1_pp"] >= -0.5,
        },
    }

    result_path = output / "metrics.json"
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"fold={args.fold} seed={args.seed}")
    print(f"{'method':28s} {'FAR':>8s} {'AUROC':>8s} {'FPR95':>8s} {'F1_K+1':>8s} {'ID_ACC':>8s}")
    for name, metric in payload["methods"].items():
        print(f"{name:28s} {metric['macro_far']:8.4f} {metric['macro_auroc_id_positive']:8.4f} "
              f"{metric['standard_fpr95']:8.4f} {metric['macro_f1_k1']:8.4f} {metric['id_accuracy']:8.4f}")
    print(json.dumps(payload["gate_vs_best_traditional"], indent=2))
    print(f"result: {result_path}")


if __name__ == "__main__":
    main()
