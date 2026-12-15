#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mineral_ftof.calibration import IDReferenceECDF, fixed_fusion, id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import logits, ocl_score, teacher_score, train_ocl, train_teacher


def make_extractor(name: str, device: str):
    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        model.fc = nn.Identity()
        transform = weights.transforms()
    elif name == "dinov2_vitb14":
        import timm
        from timm.data import create_transform, resolve_model_data_config
        from timm.layers import resample_abs_pos_embed
        weight_path = Path(__file__).resolve().parents[1] / "weights" / "dinov2_vitb14_pretrain.pth"
        if not weight_path.is_file():
            raise FileNotFoundError(
                f"Local DINOv2 weight not found: {weight_path}. "
                "Use the official Meta CDN command documented in README.md."
            )
        model = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224
        )
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        state.pop("mask_token", None)
        if state["pos_embed"].shape != model.pos_embed.shape:
            state["pos_embed"] = resample_abs_pos_embed(
                state["pos_embed"], new_size=model.patch_embed.grid_size,
                num_prefix_tokens=model.num_prefix_tokens,
            )
        model.load_state_dict(state, strict=True)
        data_config = resolve_model_data_config(model)
        data_config["input_size"] = (3, 224, 224)
        data_config["crop_pct"] = 1.0
        transform = create_transform(**data_config, is_training=False)
    else:
        raise ValueError(name)
    model = model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, transform


@torch.inference_mode()
def extract(model, dataset, device, batch_size, workers):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.startswith("cuda"))
    features, labels, names, paths = [], [], [], []
    for images, y, label, path in tqdm(loader, desc="features", leave=False):
        value = model(images.to(device, non_blocking=True)).float()
        if value.ndim > 2:
            value = value.flatten(1)
        features.append(value.cpu().numpy()); labels.append(y.numpy())
        names.extend(label); paths.extend(path)
    return {
        "features": np.concatenate(features), "labels": np.concatenate(labels),
        "names": np.asarray(names), "paths": np.asarray(paths),
    }


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([r for r in rows if r["role"] == role], limit, namespace)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Frozen-feature Teacher/OCL/FTOF development pilot")
    parser.add_argument("--fold", choices=["fold1", "fold2", "fold3"], default="fold1")
    parser.add_argument("--backbone", choices=["resnet18", "dinov2_vitb14"], default="resnet18")
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/pilots")
    parser.add_argument("--max-train-per-class", type=int, default=300)
    parser.add_argument("--max-eval-per-class", type=int, default=150)
    parser.add_argument("--max-aux-per-class", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--aux-weight", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = args.manifest_dir / f"{args.fold}.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Build manifests first: {manifest}")
    rows = read_manifest(manifest)
    if any(r["relative_path"].startswith("Test_OOD/") for r in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")

    full_train_rows = [r for r in rows if r["role"] == "train_id"]
    roles = {
        "train_id": select_rows(rows, "train_id", args.max_train_per_class, f"{args.fold}:train"),
        "train_aux": select_rows(rows, "train_aux", args.max_aux_per_class, f"{args.fold}:aux"),
        "calibration_id": select_rows(rows, "calibration_id", args.max_eval_per_class, f"{args.fold}:cal"),
        "threshold_id": select_rows(rows, "threshold_id", args.max_eval_per_class, f"{args.fold}:thr"),
        "test_id": select_rows(rows, "test_id", args.max_eval_per_class, f"{args.fold}:idtest"),
        "ood_test": select_rows(rows, "ood_test", args.max_eval_per_class, f"{args.fold}:ood"),
    }
    if any(len(value) == 0 for value in roles.values()):
        raise RuntimeError({key: len(value) for key, value in roles.items()})

    resolved = vars(args).copy()
    resolved.update({"device": device, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                     "role_counts": {key: len(value) for key, value in roles.items()},
                     "evidence_level": "consumed-development frozen-feature pilot"})
    run_token = hashlib.sha256(json.dumps(resolved, sort_keys=True, default=str).encode()).hexdigest()[:10]
    output = args.output_root / f"{args.fold}_{args.backbone}_{run_token}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(resolved, indent=2, default=str), encoding="utf-8")

    model, transform = make_extractor(args.backbone, device)
    arrays = {}
    for role, role_rows in roles.items():
        arrays[role] = extract(model, ManifestImageDataset(args.data_root, role_rows, transform),
                               device, args.batch_size, args.workers)
    del model
    if device == "cuda": torch.cuda.empty_cache()

    classes = sorted({r["label"] for r in full_train_rows})
    # Pilot caps equalize many classes, so tail membership must use the full split.
    train_class_counts = {c: sum(r["label"] == c for r in full_train_rows) for c in classes}
    tail_classes = sorted(classes, key=lambda c: (train_class_counts[c], c))[:max(1, len(classes)//3)]
    teacher, teacher_history = train_teacher(
        arrays["train_id"]["features"], arrays["train_id"]["labels"], len(classes), device,
        args.epochs, args.head_lr, 256, args.seed,
    )
    ocl, ocl_history = train_ocl(
        teacher, arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], len(classes), device,
        args.epochs, args.head_lr, 256, args.aux_weight, args.seed,
    )

    t_logits = {role: logits(teacher, value["features"], device) for role, value in arrays.items() if role != "train_aux"}
    o_logits = {role: logits(ocl, value["features"], device) for role, value in arrays.items() if role != "train_aux"}
    t_scores = {role: teacher_score(value) for role, value in t_logits.items()}
    o_scores = {role: ocl_score(value) for role, value in o_logits.items()}
    t_ecdf = IDReferenceECDF().fit(t_scores["calibration_id"])
    o_ecdf = IDReferenceECDF().fit(o_scores["calibration_id"])
    t_rank = {role: t_ecdf.transform(value) for role, value in t_scores.items()}
    o_rank = {role: o_ecdf.transform(value) for role, value in o_scores.items()}
    f_scores = {role: fixed_fusion(t_rank[role], o_rank[role]) for role in t_rank}

    teacher_pred = {role: np.argmax(t_logits[role], axis=1) for role in ("test_id", "ood_test")}
    ocl_pred = {role: np.argmax(o_logits[role][:, :-1], axis=1) for role in ("test_id", "ood_test")}
    payload = {"config": resolved, "classes": classes, "train_class_counts": train_class_counts,
               "tail_classes": tail_classes, "methods": {}}
    method_defs = {
        "teacher": (t_rank, teacher_pred),
        "ocl": (o_rank, ocl_pred),
        "ftof": (f_scores, teacher_pred),
    }
    for name, (scores, prediction) in method_defs.items():
        threshold = id_threshold(scores["threshold_id"])
        payload["methods"][name] = evaluate_method(
            name, scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            prediction["test_id"], prediction["ood_test"], threshold, classes, tail_classes,
        )
    payload["training"] = {"teacher_loss": teacher_history, "ocl_loss": ocl_history}
    ocl_far = payload["methods"]["ocl"]["per_class_far"]
    ftof_far = payload["methods"]["ftof"]["per_class_far"]
    improvements = {label: ocl_far[label] - ftof_far[label] for label in sorted(ocl_far)}
    best_label = max(improvements, key=improvements.get)
    remaining = [label for label in improvements if label != best_label]
    payload["deltas"] = {
        "ocl_minus_ftof_macro_far_pp": 100 * (payload["methods"]["ocl"]["macro_far"] - payload["methods"]["ftof"]["macro_far"]),
        "teacher_minus_ftof_macro_far_pp": 100 * (payload["methods"]["teacher"]["macro_far"] - payload["methods"]["ftof"]["macro_far"]),
        "best_improvement_ood_class": best_label,
        "leave_best_improvement_out_ocl_minus_ftof_far_pp": 100 * float(np.mean([improvements[x] for x in remaining])) if remaining else 0.0,
        "per_ood_class_ocl_minus_ftof_far_pp": {label: 100 * value for label, value in improvements.items()},
    }
    result_path = output / "metrics.json"
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for name, metric in payload["methods"].items():
        print(f"{name:8s} FAR={metric['macro_far']:.4f} AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"K+1={metric['id_macro_k1']:.4f} Comb4Q95={metric['comb4_q95']:.4f}")
    print(json.dumps(payload["deltas"], indent=2))
    print(f"result: {result_path}")


if __name__ == "__main__":
    main()

