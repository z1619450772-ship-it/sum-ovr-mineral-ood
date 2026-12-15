#!/usr/bin/env python
"""Small, preregistered shared-LoRA Joint OE--OvR alignment pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.joint import joint_alignment_loss
from mineral_ftof.lora import (
    inject_dinov2_qv_lora,
    load_trainable_state_dict,
    lora_parameters,
    trainable_state_dict,
)
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.models import LinearHead, sqrt_inverse_weights
from mineral_ftof.ovr import OVRHead

from run_ovr_formal import training_transform, validate_id
from run_pilot import make_extractor


def limited(rows, role, limit, namespace):
    selected = [row for row in rows if row["role"] == role]
    return deterministic_limit(selected, limit, namespace)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Joint OE--OvR shared-LoRA pilot")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_joint_pilot")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-train-per-class", type=int, default=100)
    parser.add_argument("--max-aux-per-class", type=int, default=100)
    parser.add_argument("--max-calibration-per-class", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lora-lr", type=float, default=1e-5)
    parser.add_argument("--ovr-lr", type=float, default=1e-4)
    parser.add_argument("--ovr-id-weight", type=float, default=0.5)
    parser.add_argument("--oe-weight", type=float, default=0.05)
    parser.add_argument("--ovr-aux-weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if args.epochs != 3:
        raise RuntimeError("Protocol v1 locks the pilot to exactly 3 epochs")
    locked = (args.ovr_id_weight, args.oe_weight, args.ovr_aux_weight)
    if locked != (0.5, 0.05, 0.2):
        raise RuntimeError("Protocol v1 locks loss weights to 0.5/0.05/0.2")
    if (args.max_train_per_class, args.max_aux_per_class) != (100, 100):
        raise RuntimeError("Protocol v1 locks ID/aux caps to 100 per class")
    if args.max_calibration_per_class != 100 or args.batch_size != 64:
        raise RuntimeError("Protocol v1 locks calibration cap/batch size to 100/64")
    if (args.lora_lr, args.ovr_lr) != (1e-5, 1e-4):
        raise RuntimeError("Protocol v1 locks LoRA/OvR learning rates")
    if not torch.cuda.is_available():
        raise RuntimeError("Joint alignment requires a visible CUDA GPU")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda"
    amp = not args.no_amp

    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base = checkpoint["config"]
    fold = str(base["fold"])
    if int(base.get("oe_epochs", 0)) <= 0:
        raise RuntimeError("Pilot must start from an OE-trained checkpoint")
    if base.get("forbidden_test_ood") is not True:
        raise RuntimeError("Checkpoint lacks the Test_OOD guard")
    if int(base["seed"]) != args.seed:
        raise RuntimeError("Pilot seed must match checkpoint seed")

    manifest = args.manifest_dir / f"{fold}.csv"
    verify_manifest_lock(manifest, fold)
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != base["manifest_sha256"]:
        raise RuntimeError("Checkpoint and manifest hashes differ")
    weight_path = project / "weights" / "dinov2_vitb14_pretrain.pth"
    if _file_sha256(weight_path) != base["dinov2_weight_sha256"]:
        raise RuntimeError("Checkpoint and DINOv2 weight hashes differ")

    rows = read_manifest(manifest)
    if any(row["relative_path"].startswith("Test_OOD/") for row in rows):
        raise RuntimeError("Forbidden Test_OOD path detected")
    roles = {
        "train_id": limited(
            rows, "train_id", args.max_train_per_class,
            f"{fold}:joint-v1:train-id",
        ),
        "train_aux": limited(
            rows, "train_aux", args.max_aux_per_class,
            f"{fold}:joint-v1:train-aux",
        ),
        "calibration_id": limited(
            rows, "calibration_id", args.max_calibration_per_class,
            f"{fold}:joint-v1:calibration-id",
        ),
    }
    if any(not value for value in roles.values()):
        raise RuntimeError({key: len(value) for key, value in roles.items()})
    classes = list(checkpoint["classes"])
    manifest_classes = sorted(
        {row["label"] for row in rows if row["role"] == "train_id"}
    )
    if classes != manifest_classes:
        raise RuntimeError("Checkpoint class order differs from manifest")

    protocol = project / "docs/protocols_dev/JOINT_ALIGNMENT_PROTOCOL.md"
    resolved = dict(base)
    resolved.update(
        {
            "joint_protocol": "joint-oe-ovr-shared-lora-pilot-v1",
            "joint_protocol_sha256": _file_sha256(protocol),
            "joint_resume_checkpoint": str(checkpoint_path),
            "joint_resume_sha256": _file_sha256(checkpoint_path),
            "joint_alignment_epochs": args.epochs,
            "joint_max_train_per_class": args.max_train_per_class,
            "joint_max_aux_per_class": args.max_aux_per_class,
            "joint_max_calibration_per_class": args.max_calibration_per_class,
            "joint_lora_lr": args.lora_lr,
            "joint_ovr_lr": args.ovr_lr,
            "joint_ovr_id_weight": args.ovr_id_weight,
            "joint_oe_weight": args.oe_weight,
            "joint_ovr_aux_weight": args.ovr_aux_weight,
            "joint_role_counts": {key: len(value) for key, value in roles.items()},
            "joint_selection": "final epoch; Calibration-ID monitoring only",
            "forbidden_test_ood": True,
            "evidence_level": "small capped Fold1 development pilot",
        }
    )
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    output = args.output_root / f"joint_{fold}_seed{args.seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, default=str), encoding="utf-8"
    )

    backbone, eval_transform = make_extractor("dinov2_vitb14", device)
    selected_blocks = inject_dinov2_qv_lora(
        backbone,
        last_blocks=4,
        rank=int(base["lora_rank"]),
        alpha=float(base["lora_alpha"]),
        dropout=float(base["lora_dropout"]),
    )
    if selected_blocks != [8, 9, 10, 11]:
        raise RuntimeError(f"Unexpected LoRA blocks: {selected_blocks}")
    load_trainable_state_dict(backbone, checkpoint["backbone_trainable"])
    teacher = LinearHead(backbone.num_features, len(classes)).to(device)
    teacher.load_state_dict(checkpoint["teacher_head"])
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    ovr = OVRHead(backbone.num_features, len(classes)).to(device)
    ovr.load_state_dict(checkpoint["ovr_head"])

    selected_labels = np.asarray([row["label_idx"] for row in roles["train_id"]])
    class_weights = sqrt_inverse_weights(selected_labels, len(classes), device)
    id_loader = DataLoader(
        ManifestImageDataset(args.data_root, roles["train_id"], training_transform()),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed + 301),
    )
    aux_loader = DataLoader(
        ManifestImageDataset(args.data_root, roles["train_aux"], training_transform()),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed + 302),
    )
    validation_loader = DataLoader(
        ManifestImageDataset(args.data_root, roles["calibration_id"], eval_transform),
        batch_size=128,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    lora = lora_parameters(backbone)
    optimizer = torch.optim.AdamW(
        [
            {"params": lora, "lr": args.lora_lr, "weight_decay": 0.01},
            {"params": ovr.parameters(), "lr": args.ovr_lr, "weight_decay": 0.01},
        ]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    for epoch in range(args.epochs):
        backbone.train()
        teacher.eval()
        ovr.train()
        aux_iter = iter(aux_loader)
        totals = {
            "loss": 0.0,
            "teacher_id_loss": 0.0,
            "ovr_id_loss": 0.0,
            "oe_loss": 0.0,
            "ovr_aux_loss": 0.0,
            "aux_entropy": 0.0,
            "aux_max_probability": 0.0,
        }
        seen = 0
        for id_images, labels, _, _ in id_loader:
            try:
                aux_images, _, _, _ = next(aux_iter)
            except StopIteration:
                aux_iter = iter(aux_loader)
                aux_images, _, _, _ = next(aux_iter)
            id_images = id_images.to(device, non_blocking=True)
            aux_images = aux_images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                id_features = backbone(id_images)
                aux_features = backbone(aux_images)
                total, parts = joint_alignment_loss(
                    teacher(id_features),
                    teacher(aux_features),
                    ovr(id_features),
                    ovr(aux_features),
                    labels,
                    class_weights,
                    ovr_id_weight=args.ovr_id_weight,
                    oe_weight=args.oe_weight,
                    ovr_aux_weight=args.ovr_aux_weight,
                )
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora + list(ovr.parameters()), 1.0)
            scaler.step(optimizer)
            scaler.update()
            count = len(labels)
            totals["loss"] += float(total.detach()) * count
            for name, value in parts.items():
                totals[name] += float(value) * count
            seen += count
        validation = validate_id(
            backbone, teacher, validation_loader, len(classes), device, amp
        )
        record = {
            "epoch": epoch + 1,
            **{key: value / max(seen, 1) for key, value in totals.items()},
            "validation": validation,
            "successful_steps": len(id_loader),
        }
        history.append(record)
        (output / "joint_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps(record), flush=True)

    model_path = output / "model.pt"
    torch.save(
        {
            "config": json.loads(json.dumps(resolved, default=str)),
            "backbone_trainable": trainable_state_dict(backbone),
            "teacher_head": teacher.state_dict(),
            "ovr_head": ovr.state_dict(),
            "classes": classes,
        },
        model_path,
    )
    print(f"model: {model_path}")
    print(f"history: {output / 'joint_history.json'}")


if __name__ == "__main__":
    main()
