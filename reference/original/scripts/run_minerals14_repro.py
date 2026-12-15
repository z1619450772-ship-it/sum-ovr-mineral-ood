#!/usr/bin/env python
"""One-shot minerals-14-00627 (Ji et al. 2024) reproduction on the v23 protocol.

Trains ResNet50 on fold1 train_id (ID-only), sweeps channel-GAP Conv2d feature
layers with OCSVM using ONLY Calibration/Threshold-ID + Train_OOD for layer
selection, then reads v23 Test_OOD and v24 ONCE each. All decisions are frozen
in MINERALS14_REPRO_SPEC.md (v1.0). This is the documented, non-tuning rerun
authorized on 2026-08-19; it neither deletes nor modifies the consumed locks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.models import sqrt_inverse_weights

SWEEP_CAP = 200
FINAL_CAP = 500
AUX_SEL_CAP = 500
SWEEP_NS = "minerals14-ocsvm-sweep-v1"
FINAL_NS = "minerals14-ocsvm-final-v1"
AUX_SEL_NS = "minerals14-ocsvm-auxsel-v1"
NU = 0.5
FAITHFUL_LAYER = 2  # a priori fixed, per Ji et al. 2024 "second layer"


def training_transform():
    # Identical to run_ovr_formal.training_transform (project standard).
    return transforms.Compose([
        transforms.RandomResizedCrop(
            224, scale=(0.80, 1.0), ratio=(0.90, 1.10),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15, interpolation=InterpolationMode.BICUBIC),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        ),
    ])


def train_resnet50(model, dataset, classes, class_weights, args, device):
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        count = 0
        for images, labels, _, _ in tqdm(
            loader, desc=f"resnet50 epoch {epoch + 1}/{args.epochs}", leave=False
        ):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            values = model(images).float()
            loss = F.cross_entropy(values, labels, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            count += len(labels)
        print(f"epoch {epoch + 1}: ce={total_loss / max(count, 1):.4f}")
    model.eval()


class LayerTap:
    """Forward pass that also returns channel-GAP vectors of every Conv2d."""

    def __init__(self, model):
        self.buffers = []
        self.handles = []
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        self.num_layers = len(convs)

        def make_hook(index):
            def hook(_module, _inputs, output):
                self.buffers[index].append(
                    output.detach().mean(dim=(2, 3)).float().cpu()
                )
            return hook

        for index, conv in enumerate(convs):
            self.buffers.append([])
            self.handles.append(conv.register_forward_hook(make_hook(index)))

    def run(self, model, dataset, device, batch_size, workers, desc):
        for buffer in self.buffers:
            buffer.clear()
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=workers, pin_memory=device.startswith("cuda"),
        )
        logits_all, labels_all, names_all, paths_all = [], [], [], []
        with torch.inference_mode():
            for images, y, label, path in tqdm(loader, desc=desc, leave=False):
                values = model(images.to(device, non_blocking=True)).float()
                logits_all.append(values.cpu().numpy())
                labels_all.append(y.numpy())
                names_all.extend(label)
                paths_all.extend(path)
        layers = [torch.cat(buffer).numpy() for buffer in self.buffers]
        return {
            "layers": layers,
            "logits": np.concatenate(logits_all),
            "labels": np.concatenate(labels_all),
            "names": np.asarray(names_all),
            "paths": np.asarray(paths_all),
        }

    def close(self):
        for handle in self.handles:
            handle.remove()


def fit_ocsvm(features):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM

    scaler = StandardScaler().fit(features)
    dim = features.shape[1]
    svm = OneClassSVM(kernel="rbf", gamma=1.0 / dim, nu=NU)
    svm.fit(scaler.transform(features))
    return scaler, svm


def decision(scaler, svm, features):
    return svm.decision_function(scaler.transform(features))


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v23")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/v23_final")
    parser.add_argument("--v24-data-root", type=Path, default=project.parent / "dataset_v24")
    parser.add_argument("--v24-manifest-dir", type=Path, default=project / "manifests/v24")
    parser.add_argument("--output-root", type=Path, default=project / "results/minerals14_repro")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path,
                        help="Resume from a previously saved ResNet50 checkpoint")
    args = parser.parse_args()

    if args.seed not in (42, 2026, 3407):
        raise RuntimeError("Seed must be one of 42, 2026, 3407")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a visible CUDA GPU")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"

    # Manifest locks (same verification discipline as the frozen evaluators).
    manifest = args.manifest_dir / "fold1.csv"
    verify_manifest_lock(manifest, "fold1")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    v24_lock_path = args.v24_manifest_dir / "manifest_lock.json"
    v24_manifest = args.v24_manifest_dir / "fold1.csv"
    v24_lock = json.loads(v24_lock_path.read_text(encoding="utf-8"))
    v24_manifest_sha = hashlib.sha256(v24_manifest.read_bytes()).hexdigest()
    if v24_manifest_sha != v24_lock["folds"]["fold1"]["sha256"]:
        raise RuntimeError("v24 manifest differs from its lock")
    if v24_lock.get("base_manifest_sha256") != manifest_sha:
        raise RuntimeError("v24 base manifest differs from manifests/v23_final")
    spec_path = project / "specs/MINERALS14_REPRO_SPEC.md"
    if not spec_path.is_file():
        raise RuntimeError("MINERALS14_REPRO_SPEC.md is required before any read")

    rows = read_manifest(manifest)
    for row in rows:
        if row["relative_path"].startswith("Test_OOD/") and row["role"] != "ood_test":
            raise RuntimeError("Test_OOD path outside ood_test role")
    v24_rows = read_manifest(args.v24_manifest_dir / "fold1.csv")
    kept_v24 = [r for r in v24_rows if r["role"] != "ood_test"]
    kept_base = [r for r in rows if r["role"] != "ood_test"]
    canonical = lambda rs: hashlib.sha256(json.dumps(
        [{k: str(v) for k, v in r.items()} for r in rs], sort_keys=True
    ).encode()).hexdigest()
    if canonical(kept_v24) != canonical(kept_base):
        raise RuntimeError("v24 and v23 manifests differ on non-ood rows")
    v24_ood_rows = [r for r in v24_rows if r["role"] == "ood_test"]
    if not v24_ood_rows or any(
        not r["relative_path"].startswith("V24_OOD/") for r in v24_ood_rows
    ):
        raise RuntimeError("v24 ood_test rows must live under V24_OOD/")

    classes = sorted({r["label"] for r in rows if r["role"] == "train_id"})
    if len(classes) != 36:
        raise RuntimeError("Expected the 36-class all-ID fold1")

    # Frozen role selections (all deterministic, ID/aux only).
    train_full = [r for r in rows if r["role"] == "train_id"]
    train_final = deterministic_limit(train_full, FINAL_CAP, f"{FINAL_NS}:fold1")
    sweep_paths = {
        r["relative_path"]
        for r in deterministic_limit(train_full, SWEEP_CAP, f"{SWEEP_NS}:fold1")
    }
    aux_sel = deterministic_limit(
        [r for r in rows if r["role"] == "train_aux"], AUX_SEL_CAP,
        f"{AUX_SEL_NS}:fold1",
    )
    role_rows = {
        "calibration_id": [r for r in rows if r["role"] == "calibration_id"],
        "threshold_id": [r for r in rows if r["role"] == "threshold_id"],
        "test_id": [r for r in rows if r["role"] == "test_id"],
        "ood_test": [r for r in rows if r["role"] == "ood_test"],
    }
    if any(not v for v in role_rows.values()) or not train_final or not aux_sel:
        raise RuntimeError("A required role is empty")

    # ResNet50 (ImageNet-1K v2), fc -> 36.
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)
    eval_transform = weights.transforms()

    args.output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_root / f"resnet50_minerals14_seed{args.seed}.pt"
    label_idx = {name: i for i, name in enumerate(classes)}
    train_labels = np.array([label_idx[r["label"]] for r in train_full])
    class_weights = sqrt_inverse_weights(train_labels, len(classes), device)
    train_config = {
        "backbone": "resnet50_imagenet1k_v2",
        "fold": "fold1",
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": 0.01,
        "class_weighting": "sqrt_inverse",
        "augmentation": "run_ovr_formal.training_transform",
        "manifest_sha256": manifest_sha,
        "classes": classes,
        "id_only": True,
        "train_images": len(train_full),
    }
    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    if checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if saved["config"] != train_config:
            raise RuntimeError("Saved checkpoint config differs from this run")
        model.load_state_dict(saved["model"])
        print(f"loaded checkpoint {checkpoint_path}")
    else:
        train_resnet50(
            model,
            ManifestImageDataset(args.data_root, train_full, training_transform()),
            len(classes), class_weights, args, device,
        )
        torch.save({"config": train_config, "model": model.state_dict()},
                   checkpoint_path)
        print(f"saved checkpoint {checkpoint_path}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    tap = LayerTap(model)
    print(f"tapping {tap.num_layers} Conv2d layers")

    def run(rows_subset, root, desc):
        return tap.run(
            model, ManifestImageDataset(root, rows_subset, eval_transform),
            device, args.feature_batch_size, args.workers, desc,
        )

    feats = {
        "train_final": run(train_final, args.data_root, "features train-cap500"),
        "calibration_id": run(role_rows["calibration_id"], args.data_root,
                              "features calibration"),
        "threshold_id": run(role_rows["threshold_id"], args.data_root,
                            "features threshold"),
        "test_id": run(role_rows["test_id"], args.data_root, "features test-id"),
        "aux_sel": run(aux_sel, args.data_root, "features aux-sel"),
        "ood_test": run(role_rows["ood_test"], args.data_root, "features Test_OOD"),
        "v24_ood": run(v24_ood_rows, args.v24_data_root, "features V24_OOD"),
    }
    tap.close()
    sweep_index = np.array(
        [p in sweep_paths for p in feats["train_final"]["paths"]]
    )
    if sweep_index.sum() == 0:
        raise RuntimeError("Sweep subset not found in the final-fit extraction")

    predictions = {
        role: feats[role]["logits"].argmax(axis=1)
        for role in ("test_id", "ood_test", "v24_ood")
    }

    # Layer sweep: selection uses ONLY Calibration/Threshold-ID + Train_OOD.
    id_sel_features = None
    sweep_records = []
    for index in range(tap.num_layers):
        train_layers = feats["train_final"]["layers"][index]
        scaler, svm = fit_ocsvm(train_layers[sweep_index])
        id_scores = decision(
            scaler, svm,
            np.concatenate([
                feats["calibration_id"]["layers"][index],
                feats["threshold_id"]["layers"][index],
            ]),
        )
        aux_scores = decision(scaler, svm, feats["aux_sel"]["layers"][index])
        id_acc = float(np.mean(id_scores > 0.0))
        ood_acc = float(np.mean(aux_scores <= 0.0))
        sweep_records.append({
            "layer": index + 1,
            "feature_dim": int(train_layers.shape[1]),
            "selection_id_acceptance": id_acc,
            "selection_aux_rejection": ood_acc,
            "selection_overall": (id_acc + ood_acc) / 2.0,
        })
    best = max(
        sweep_records,
        key=lambda r: (r["selection_overall"], -r["layer"]),
    )
    print(
        f"selected layer {best['layer']} (overall {best['selection_overall']:.4f}); "
        f"faithful layer {FAITHFUL_LAYER}"
    )

    full_train = train_full
    train_counts = {name: sum(r["label"] == name for r in full_train) for name in classes}
    tail_classes = sorted(classes, key=lambda n: (train_counts[n], n))[
        : max(1, len(classes) // 3)
    ]

    def evaluate_variant(name, layer_number):
        index = layer_number - 1
        scaler, svm = fit_ocsvm(feats["train_final"]["layers"][index])
        scores = {
            role: decision(scaler, svm, feats[role]["layers"][index])
            for role in ("threshold_id", "test_id", "ood_test", "v24_ood")
        }
        protocol_threshold = float(id_threshold(scores["threshold_id"]))
        native = {}
        for ood_role, ood_name in (("ood_test", "v23_test_ood"), ("v24_ood", "v24")):
            id_acc = float(np.mean(scores["test_id"] > 0.0))
            ood_acc = float(np.mean(scores[ood_role] <= 0.0))
            native[ood_name] = {
                "id_acceptance": id_acc,
                "ood_rejection": ood_acc,
                "overall": (id_acc + ood_acc) / 2.0,
            }
        result = {"layer": layer_number, "feature_dim": int(
            feats["train_final"]["layers"][index].shape[1]
        ), "native_operating_point": native}
        for tag, threshold in (("native", 0.0), ("protocol95", protocol_threshold)):
            result[tag] = {
                "v23_test_ood": evaluate_method(
                    f"{name}_{tag}",
                    scores["threshold_id"], scores["test_id"], scores["ood_test"],
                    feats["ood_test"]["names"], feats["test_id"]["labels"],
                    predictions["test_id"], predictions["ood_test"], threshold,
                    classes, tail_classes,
                ),
                "v24": evaluate_method(
                    f"{name}_{tag}",
                    scores["threshold_id"], scores["test_id"], scores["v24_ood"],
                    feats["v24_ood"]["names"], feats["test_id"]["labels"],
                    predictions["test_id"], predictions["v24_ood"], threshold,
                    classes, tail_classes,
                ),
            }
        return result

    variants = {
        "m14_fair_selected_layer": evaluate_variant(
            "m14_fair", best["layer"]
        ),
        "m14_faithful_layer2": evaluate_variant(
            "m14_faithful", FAITHFUL_LAYER
        ),
    }

    id_classification_accuracy = float(np.mean(
        predictions["test_id"] == feats["test_id"]["labels"]
    ))

    resolved = {
        "protocol": "minerals14-ocsvm-repro-v1",
        "spec_path": str(spec_path),
        "spec_sha256": _file_sha256(spec_path),
        "manifest_sha256": manifest_sha,
        "v24_manifest_sha256": v24_manifest_sha,
        "v24_lock_sha256": _file_sha256(v24_lock_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "train_config": train_config,
        "ocsvm": {
            "kernel": "rbf", "gamma": "1/feature_dim", "nu": NU,
            "scaler": "StandardScaler fit on the OCSVM fit subset",
            "sweep_fit_cap_per_class": SWEEP_CAP,
            "final_fit_cap_per_class": FINAL_CAP,
            "aux_selection_cap_per_class": AUX_SEL_CAP,
            "sweep_namespace": SWEEP_NS,
            "final_namespace": FINAL_NS,
            "aux_namespace": AUX_SEL_NS,
        },
        "selection_rule": (
            "max overall=mean(ID acceptance, aux rejection) on "
            "Calibration-ID+Threshold-ID vs Train_OOD; ties prefer lower layer"
        ),
        "faithful_layer": FAITHFUL_LAYER,
        "implementation_sha256": {
            "runner": _file_sha256(Path(__file__).resolve()),
            "metrics": _file_sha256(project / "src/mineral_ftof/metrics.py"),
            "calibration": _file_sha256(project / "src/mineral_ftof/calibration.py"),
        },
        "id_classification_accuracy": id_classification_accuracy,
        "evidence_level": (
            "documented non-tuning rerun of consumed v23 Test_OOD and v24; "
            "baseline-only; frozen methods and primary table unaffected"
        ),
    }
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"minerals14_repro_fold1_seed{args.seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": resolved,
        "layer_sweep": sweep_records,
        "variants": variants,
    }
    result = output / "metrics.json"
    result.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, variant in variants.items():
        for tag in ("native", "protocol95"):
            for ood_name in ("v23_test_ood", "v24"):
                metric = variant[tag][ood_name]
                print(
                    f"{name:28s} {tag:10s} {ood_name:12s} "
                    f"FAR={metric['macro_far']:.4f} "
                    f"AUROC={metric['macro_auroc_id_positive']:.4f} "
                    f"FPR95={metric['standard_fpr95']:.4f} "
                    f"K+1F1={metric['macro_f1_k1']:.4f}"
                )
    print(f"result: {result}")


if __name__ == "__main__":
    main()
