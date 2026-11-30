#!/usr/bin/env python
"""Locked two-stage DINOv2-LoRA + OVR formal development experiment.

Stage 1 adapts DINOv2 using ID data only and selects the checkpoint using only
Calibration-ID macro accuracy. Stage 2 freezes that representation and trains
the locked hard-negative OVR head (aux weight 0.2) and protocol-matched heads.
Test_OOD is forbidden by construction.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from mineral_ftof.abstention import (
    auxiliary_group_ids,
    multi_abstention_score,
    train_multi_abstention,
)
from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.lora import (
    inject_dinov2_qv_lora,
    load_trainable_state_dict,
    lora_parameters,
    trainable_state_dict,
)
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.metrics import evaluate_method
from mineral_ftof.oe import (
    balanced_energy_regularization,
    free_energy,
    uniform_oe_loss,
    uniform_reference,
)
from mineral_ftof.models import (
    LinearHead,
    fit_react_threshold,
    logits,
    max_logit_score,
    msp_score,
    negative_entropy_score,
    react_features,
    sqrt_inverse_weights,
    teacher_score,
)
from mineral_ftof.ovr import binary_score, ovr_score, train_binary_head, train_ovr_head

from run_pilot import extract, make_extractor


LOCKED_OVR_AUX_WEIGHT = 0.2


def select_rows(rows, role, limit, namespace):
    return deterministic_limit([row for row in rows if row["role"] == role], limit, namespace)


def write_ovr_evidence(path, role_logits, arrays, teacher_predictions, classes, threshold):
    fields = (
        "role", "path", "true_group", "top_known_expert", "teacher_class",
        "top_evidence", "runner_up_evidence", "evidence_margin",
        "active_heads_at_0p5", "threshold", "accepted_as_id", "final_prediction",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for role in ("test_id", "ood_test"):
            values = torch.sigmoid(torch.as_tensor(role_logits[role])).numpy()
            order = np.argsort(-values, axis=1)
            top = order[:, 0]
            runner = order[:, 1]
            active = (values >= 0.5).sum(axis=1)
            for index in range(len(values)):
                accepted = bool(values[index, top[index]] >= threshold)
                predicted = classes[teacher_predictions[role][index]] if accepted else "unknown"
                writer.writerow({
                    "role": role,
                    "path": arrays[role]["paths"][index],
                    "true_group": arrays[role]["names"][index],
                    "top_known_expert": classes[top[index]],
                    "teacher_class": classes[teacher_predictions[role][index]],
                    "top_evidence": float(values[index, top[index]]),
                    "runner_up_evidence": float(values[index, runner[index]]),
                    "evidence_margin": float(values[index, top[index]] - values[index, runner[index]]),
                    "active_heads_at_0p5": int(active[index]),
                    "threshold": float(threshold),
                    "accepted_as_id": accepted,
                    "final_prediction": predicted,

                })

def training_transform():
    # Conservative geometry/color perturbations: orientation is not diagnostic,
    # while aggressive color destruction would be geologically inappropriate.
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


@torch.inference_mode()
def validate_id(backbone, head, loader, classes, device, amp):
    backbone.eval()
    head.eval()
    correct = np.zeros(classes, dtype=np.int64)
    counts = np.zeros(classes, dtype=np.int64)
    loss_sum = 0.0
    seen = 0
    for images, labels, _, _ in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=amp and device == "cuda"):
            values = head(backbone(images))
            loss = F.cross_entropy(values, labels)
        predictions = values.argmax(dim=1)
        y = labels.cpu().numpy()
        ok = (predictions == labels).cpu().numpy()
        counts += np.bincount(y, minlength=classes)
        correct += np.bincount(y, weights=ok, minlength=classes).astype(np.int64)
        loss_sum += float(loss) * len(labels)
        seen += len(labels)
    valid = counts > 0
    return {
        "loss": loss_sum / max(seen, 1),
        "accuracy": float(correct.sum() / max(counts.sum(), 1)),
        "macro_accuracy": float(np.mean(correct[valid] / counts[valid])),
    }


def train_id_lora(backbone, head, train_dataset, validation_dataset, class_weights,
                  classes, device, output, *, epochs, lora_lr, head_lr, batch_size,
                  workers, warmup_epochs, amp, seed):
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=workers, pin_memory=device == "cuda", generator=generator,
        persistent_workers=workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=max(batch_size, 64), shuffle=False,
        num_workers=workers, pin_memory=device == "cuda",
        persistent_workers=workers > 0,
    )
    lora = lora_parameters(backbone)
    if not lora:
        raise RuntimeError("No trainable LoRA parameters found")
    optimizer = torch.optim.AdamW([
        {"params": lora, "lr": lora_lr, "weight_decay": 0.01},
        {"params": head.parameters(), "lr": head_lr, "weight_decay": 0.01},
    ])
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = min(total_steps - 1, warmup_epochs * len(train_loader))

    def multiplier(step):
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    history = []
    best = None
    best_macro = -math.inf
    for epoch in range(epochs):
        backbone.train()
        head.train()
        loss_sum = 0.0
        seen = 0
        for images, labels, _, _ in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=amp and device == "cuda"):
                values = head(backbone(images))
                loss = F.cross_entropy(values, labels, weight=class_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora + list(head.parameters()), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(labels)
            seen += len(labels)
        validation = validate_id(
            backbone, head, validation_loader, classes, device, amp
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(seen, 1),
            "validation": validation,
            "lora_lr": optimizer.param_groups[0]["lr"],
            "head_lr": optimizer.param_groups[1]["lr"],
        }
        history.append(record)
        (output / "teacher_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps(record), flush=True)
        if validation["macro_accuracy"] > best_macro:
            best_macro = validation["macro_accuracy"]
            best = {
                "epoch": epoch + 1,
                "macro_accuracy": best_macro,
                "backbone_trainable": trainable_state_dict(backbone),
                "teacher_head": {
                    key: value.detach().cpu().clone() for key, value in head.state_dict().items()
                },
            }
            torch.save(best, output / "best_teacher.pt")
    if best is None:
        raise RuntimeError("Teacher training produced no checkpoint")
    load_trainable_state_dict(backbone, best["backbone_trainable"])
    head.load_state_dict(best["teacher_head"])
    return history, best["epoch"]




@torch.inference_mode()
def estimate_energy_reference(
    backbone, head, dataset, classes, device, *, batch_size, workers, amp,
    temperature,
):
    loader = DataLoader(
        dataset, batch_size=max(batch_size, 64), shuffle=False,
        num_workers=workers, pin_memory=device == "cuda",
        persistent_workers=workers > 0,
    )
    backbone.eval()
    head.eval()
    energies = []
    counts = np.zeros(classes, dtype=np.int64)
    for images, _, _, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.float16,
            enabled=amp and device == "cuda",
        ):
            logits = head(backbone(images))
        energies.append(free_energy(logits, temperature).cpu().numpy())
        counts += np.bincount(
            logits.argmax(dim=1).cpu().numpy(), minlength=classes
        )
    if not energies or counts.sum() == 0:
        raise RuntimeError("Energy reference dataset is empty")
    prior = (counts.astype(np.float64) + 1.0) / (counts.sum() + classes)
    return np.concatenate(energies), prior, counts


def train_energy_oe_lora(
    backbone, head, id_dataset, aux_dataset, validation_dataset,
    aux_reference_dataset, class_weights, classes, device, output, *,
    epochs, lr, oe_weight, batch_size, workers, amp, seed,
    balanced, energy_gamma, energy_alpha, energy_temperature,
    margin_in_quantile, margin_out_quantile,
):
    """Continue LoRA with EnergyOE or prior-normalized Balanced EnergyOE."""
    if epochs <= 0:
        return []
    id_loader = DataLoader(
        id_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=workers, pin_memory=device == "cuda",
        generator=torch.Generator().manual_seed(seed + 101),
        persistent_workers=workers > 0,
    )
    aux_loader = DataLoader(
        aux_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=workers, pin_memory=device == "cuda",
        generator=torch.Generator().manual_seed(seed + 102),
        persistent_workers=workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=max(batch_size, 64), shuffle=False,
        num_workers=workers, pin_memory=device == "cuda",
        persistent_workers=workers > 0,
    )
    lora = lora_parameters(backbone)
    if not lora:
        raise RuntimeError("No trainable LoRA parameters found for EnergyOE")
    for parameter in head.parameters():
        parameter.requires_grad = False

    id_energy, _, _ = estimate_energy_reference(
        backbone, head, validation_dataset, classes, device,
        batch_size=batch_size, workers=workers, amp=amp,
        temperature=energy_temperature,
    )
    aux_energy, aux_prior, aux_counts = estimate_energy_reference(
        backbone, head, aux_reference_dataset, classes, device,
        batch_size=batch_size, workers=workers, amp=amp,
        temperature=energy_temperature,
    )
    margin_in = float(np.quantile(id_energy, margin_in_quantile))
    margin_out = float(np.quantile(aux_energy, margin_out_quantile))
    if margin_out <= margin_in:
        raise RuntimeError(
            f"Invalid empirical margins: m_out={margin_out:.4f} "
            f"must exceed m_in={margin_in:.4f}"
        )
    reference = {
        "margin_in": margin_in,
        "margin_out": margin_out,
        "margin_in_quantile": margin_in_quantile,
        "margin_out_quantile": margin_out_quantile,
        "id_energy_mean": float(id_energy.mean()),
        "aux_energy_mean": float(aux_energy.mean()),
        "aux_prediction_counts": aux_counts.tolist(),
        "aux_prediction_prior_laplace": aux_prior.tolist(),
    }
    aux_prior = torch.tensor(aux_prior, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(lora, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    history = []
    for epoch in range(epochs):
        backbone.train()
        head.eval()
        aux_iter = iter(aux_loader)
        totals = {
            "loss": 0.0, "id_loss": 0.0, "oe_loss": 0.0,
            "ood_entropy": 0.0, "ood_max_probability": 0.0,
            "id_energy": 0.0, "aux_energy": 0.0, "balance_mean": 0.0,
        }
        seen = 0
        steps = 0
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
            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=amp and device == "cuda",
            ):
                id_logits = head(backbone(id_images))
                aux_logits = head(backbone(aux_images))
            id_loss = F.cross_entropy(
                id_logits.float(), labels, weight=class_weights
            )
            _, entropy, max_probability = uniform_oe_loss(aux_logits)
            oe_loss, energy_diag = balanced_energy_regularization(
                id_logits, aux_logits, aux_prior,
                margin_in=margin_in, margin_out=margin_out,
                gamma=energy_gamma if balanced else 0.0,
                alpha=energy_alpha if balanced else 0.0,
                temperature=energy_temperature,
            )
            loss = id_loss + oe_weight * oe_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
            scaler.step(optimizer)
            scaler.update()
            count = len(labels)
            totals["loss"] += float(loss.detach()) * count
            totals["id_loss"] += float(id_loss.detach()) * count
            totals["oe_loss"] += float(oe_loss.detach()) * count
            totals["ood_entropy"] += float(entropy) * count
            totals["ood_max_probability"] += float(max_probability) * count
            totals["id_energy"] += float(energy_diag["id_energy"]) * count
            totals["aux_energy"] += float(energy_diag["aux_energy"]) * count
            totals["balance_mean"] += float(energy_diag["balance_mean"]) * count
            seen += count
            steps += 1
        validation = validate_id(
            backbone, head, validation_loader, classes, device, amp
        )
        record = {
            "epoch": epoch + 1,
            **{key: value / max(seen, 1) for key, value in totals.items()},
            "validation": validation,
            "lr": optimizer.param_groups[0]["lr"],
            "oe_weight": oe_weight,
            "oe_objective": (
                "prior_normalized_balanced_energy" if balanced else "energy"
            ),
            "energy_gamma": energy_gamma if balanced else 0.0,
            "energy_alpha": energy_alpha if balanced else 0.0,
            "energy_temperature": energy_temperature,
            "energy_reference": reference,
            "successful_steps": steps,
        }
        history.append(record)
        (output / "oe_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps({"oe": record}), flush=True)
    for parameter in head.parameters():
        parameter.requires_grad = True
    return history
def train_oe_lora(backbone, head, id_dataset, aux_dataset, validation_dataset,
                  class_weights, classes, device, output, *, epochs, lr,
                  oe_weight, batch_size, workers, amp, seed):
    """Continue the ID teacher with canonical OE-uniform; save final epoch only."""
    if epochs <= 0:
        return []
    generator_id = torch.Generator().manual_seed(seed + 101)
    generator_aux = torch.Generator().manual_seed(seed + 102)
    id_loader = DataLoader(
        id_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=workers, pin_memory=device == "cuda", generator=generator_id,
        persistent_workers=workers > 0,
    )
    aux_loader = DataLoader(
        aux_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=workers, pin_memory=device == "cuda", generator=generator_aux,
        persistent_workers=workers > 0,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=max(batch_size, 64), shuffle=False,
        num_workers=workers, pin_memory=device == "cuda",
        persistent_workers=workers > 0,
    )
    lora = lora_parameters(backbone)
    if not lora:
        raise RuntimeError("No trainable LoRA parameters found for OE")
    for parameter in head.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.AdamW(lora, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    history = []
    reference = uniform_reference(classes)
    for epoch in range(epochs):
        backbone.train()
        head.eval()
        aux_iter = iter(aux_loader)
        totals = {"loss": 0.0, "id_loss": 0.0, "oe_loss": 0.0,
                  "ood_entropy": 0.0, "ood_max_probability": 0.0}
        seen = 0
        steps = 0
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
            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=amp and device == "cuda",
            ):
                id_logits = head(backbone(id_images))
                aux_logits = head(backbone(aux_images))
            id_loss = F.cross_entropy(id_logits.float(), labels, weight=class_weights)
            oe_loss, entropy, max_probability = uniform_oe_loss(aux_logits)
            loss = id_loss + oe_weight * oe_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora, 1.0)
            scaler.step(optimizer)
            scaler.update()
            count = len(labels)
            totals["loss"] += float(loss.detach()) * count
            totals["id_loss"] += float(id_loss.detach()) * count
            totals["oe_loss"] += float(oe_loss.detach()) * count
            totals["ood_entropy"] += float(entropy) * count
            totals["ood_max_probability"] += float(max_probability) * count
            seen += count
            steps += 1
        validation = validate_id(
            backbone, head, validation_loader, classes, device, amp
        )
        record = {
            "epoch": epoch + 1,
            **{key: value / max(seen, 1) for key, value in totals.items()},
            "validation": validation,
            "lr": optimizer.param_groups[0]["lr"],
            "oe_weight": oe_weight,
            "uniform_reference": reference,
            "successful_steps": steps,
        }
        history.append(record)
        (output / "oe_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps({"oe": record}), flush=True)
    for parameter in head.parameters():
        parameter.requires_grad = True
    return history


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Locked DINOv2-LoRA + OVR formal run")
    parser.add_argument("--fold", choices=["fold1", "fold2", "fold3"], default="fold1")
    parser.add_argument("--data-root", type=Path, default=project.parent / "dataset_v22")
    parser.add_argument("--manifest-dir", type=Path, default=project / "manifests/dev_v22")
    parser.add_argument("--output-root", type=Path, default=project / "results/archive_dev_v22/results_formal")
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--max-eval-per-class", type=int, default=0)
    parser.add_argument("--max-aux-per-class", type=int, default=0)
    parser.add_argument("--teacher-epochs", type=int, default=8)
    parser.add_argument("--oe-epochs", type=int, default=0)
    parser.add_argument("--oe-lr", type=float, default=1e-5)
    parser.add_argument("--oe-weight", type=float, default=0.02)
    parser.add_argument(
        "--oe-objective",
        choices=["uniform", "energy", "balanced_energy"],
        default="uniform",
    )
    parser.add_argument("--energy-gamma", type=float, default=1.0)
    parser.add_argument("--energy-alpha", type=float, default=0.5)
    parser.add_argument("--energy-temperature", type=float, default=1.0)
    parser.add_argument(
        "--energy-margin-in-quantile", type=float, default=0.90
    )
    parser.add_argument(
        "--energy-margin-out-quantile", type=float, default=0.10
    )
    parser.add_argument("--head-epochs", type=int, default=25)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--ocl-aux-weight", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume-teacher", type=Path)
    parser.add_argument(
        "--allow-final-test-ood",
        action="store_true",
        help=(
            "Allow Test_OOD rows only in the ood_test role for the final "
            "all-36-class held-out evaluation. Never use for development folds."
        ),
    )
    parser.add_argument(
        "--skip-ood-eval",
        action="store_true",
        help=(
            "Train and save model heads without reading or evaluating OOD "
            "features. Used by the final pipeline so Test_OOD is consumed "
            "only once by the final evaluator."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.energy_margin_in_quantile < 1.0:
        raise ValueError("--energy-margin-in-quantile must be in (0, 1)")
    if not 0.0 < args.energy_margin_out_quantile < 1.0:
        raise ValueError("--energy-margin-out-quantile must be in (0, 1)")
    if args.energy_temperature <= 0 or args.energy_alpha < 0:
        raise ValueError("Energy temperature must be positive and alpha non-negative")
    if not math.isfinite(args.energy_gamma):
        raise ValueError("--energy-gamma must be finite")
    if args.oe_objective != "uniform" and args.oe_epochs <= 0:
        raise ValueError("Energy objectives require --oe-epochs > 0")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("Formal LoRA training requires a visible CUDA GPU")
    device = "cuda"
    amp = not args.no_amp
    manifest = args.manifest_dir / f"{args.fold}.csv"
    verify_manifest_lock(manifest, args.fold)
    rows = read_manifest(manifest)
    test_ood_paths = [
        row for row in rows if row["relative_path"].startswith("Test_OOD/")
    ]
    if test_ood_paths:
        allowed = args.allow_final_test_ood and all(
            row["role"] == "ood_test" for row in test_ood_paths
        )
        if not allowed:
            raise RuntimeError(
                "Forbidden Test_OOD path detected; final held-out evaluation "
                "requires --allow-final-test-ood and ood_test-only placement"
            )

    role_limits = {
        "train_id": args.max_train_per_class,
        "train_aux": args.max_aux_per_class,
        "calibration_id": args.max_eval_per_class,
        "threshold_id": args.max_eval_per_class,
        "test_id": args.max_eval_per_class,
        "ood_test": args.max_eval_per_class,
    }
    selected_role_names = (
        ("train_id", "train_aux", "calibration_id")
        if args.skip_ood_eval
        else tuple(role_limits)
    )
    roles = {
        role: select_rows(
            rows, role, role_limits[role], f"{args.fold}:ovr-formal:{role}"
        )
        for role in selected_role_names
    }
    if any(not value for value in roles.values()):
        raise RuntimeError({key: len(value) for key, value in roles.items()})
    full_train_rows = [row for row in rows if row["role"] == "train_id"]
    classes = sorted({row["label"] for row in full_train_rows})
    counts = {name: sum(row["label"] == name for row in full_train_rows) for name in classes}
    tail_classes = sorted(classes, key=lambda name: (counts[name], name))[
        :max(1, len(classes) // 3)
    ]
    weight_path = project / "weights" / "dinov2_vitb14_pretrain.pth"
    weight_sha256 = _file_sha256(weight_path)

    resolved = vars(args).copy()
    resolved.update({
        "device": device,
        "amp": amp,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "backbone": "dinov2_vitb14",
        "lora_blocks": "last_4_qv",
        "locked_ovr_aux_weight": LOCKED_OVR_AUX_WEIGHT,
        "teacher_selection": "Calibration-ID macro accuracy only",
        "threshold_rule": "5th percentile of Threshold-ID score",
        "react_quantile": 0.90,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "dinov2_weight_sha256": weight_sha256,
        "torch_version": torch.__version__,
        "timm_version": version("timm"),
        "torchvision_version": version("torchvision"),
        "gpu_name": torch.cuda.get_device_name(0),
        "resume_teacher_sha256": (
            _file_sha256(args.resume_teacher) if args.resume_teacher else None
        ),
        "role_counts": {key: len(value) for key, value in roles.items()},
        "forbidden_test_ood": not args.allow_final_test_ood,
        "final_test_ood_used_once": args.allow_final_test_ood,
        "evidence_level": (
            "final held-out Test_OOD evaluation; read once after method freeze"
            if args.allow_final_test_ood
            else "formal LoRA development fold; not held-out Test_OOD"
        ),
    })
    token = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode()
    ).hexdigest()[:10]
    if args.oe_epochs <= 0:
        prefix = "ovr_lora"
    elif args.oe_objective == "uniform":
        prefix = "oe_ovr_lora"
    elif args.oe_objective == "energy":
        prefix = "energyoe_ovr_lora"
    else:
        prefix = "pnbe_ovr_lora"
    output = args.output_root / f"{prefix}_{args.fold}_seed{args.seed}_{token}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(resolved, indent=2, default=str), encoding="utf-8"
    )

    backbone, eval_transform = make_extractor("dinov2_vitb14", device)
    selected_blocks = inject_dinov2_qv_lora(
        backbone, last_blocks=4, rank=args.lora_rank,
        alpha=args.lora_alpha, dropout=args.lora_dropout,
    )
    teacher = LinearHead(backbone.num_features, len(classes)).to(device)
    selected_labels = np.asarray([row["label_idx"] for row in roles["train_id"]])
    class_weights = sqrt_inverse_weights(selected_labels, len(classes), device)
    if args.resume_teacher:
        checkpoint = torch.load(args.resume_teacher, map_location="cpu", weights_only=True)
        if "config" not in checkpoint or "classes" not in checkpoint:
            raise RuntimeError(
                "--resume-teacher must be an audited model.pt with config/classes, "
                "not a legacy best_teacher.pt"
            )
        base_config = checkpoint["config"]
        if base_config["fold"] != args.fold:
            raise RuntimeError("Resume checkpoint fold does not match --fold")
        if int(base_config["seed"]) != args.seed:
            raise RuntimeError("Resume checkpoint seed does not match --seed")
        if base_config["manifest_sha256"] != resolved["manifest_sha256"]:
            raise RuntimeError("Resume checkpoint manifest hash mismatch")
        if list(checkpoint["classes"]) != classes:
            raise RuntimeError("Resume checkpoint class order mismatch")
        if int(base_config.get("oe_epochs", 0)) != 0:
            raise RuntimeError("OE continuation requires an ID-only base checkpoint")
        expected_lora = (
            int(base_config["lora_rank"]),
            float(base_config["lora_alpha"]),
            float(base_config["lora_dropout"]),
        )
        requested_lora = (args.lora_rank, args.lora_alpha, args.lora_dropout)
        if expected_lora != requested_lora:
            raise RuntimeError(
                f"Resume LoRA config {expected_lora} != requested {requested_lora}"
            )
        base_final = bool(base_config.get("final_test_ood_used_once"))
        if base_final != args.allow_final_test_ood:
            raise RuntimeError(
                "Resume checkpoint final-Test-OOD mode differs from requested run"
            )
        if not base_final and base_config.get("forbidden_test_ood") is not True:
            raise RuntimeError("Resume checkpoint lacks the Test_OOD guard")
        load_trainable_state_dict(backbone, checkpoint["backbone_trainable"])
        teacher.load_state_dict(checkpoint["teacher_head"])
        teacher_history = []
        best_epoch = -1
    else:
        teacher_history, best_epoch = train_id_lora(
            backbone,
            teacher,
            ManifestImageDataset(args.data_root, roles["train_id"], training_transform()),
            ManifestImageDataset(args.data_root, roles["calibration_id"], eval_transform),
            class_weights,
            len(classes), device, output,
            epochs=args.teacher_epochs, lora_lr=args.lora_lr, head_lr=args.head_lr,
            batch_size=args.batch_size, workers=args.workers,
            warmup_epochs=args.warmup_epochs, amp=amp, seed=args.seed,
        )

    id_train_dataset = ManifestImageDataset(
        args.data_root, roles["train_id"], training_transform()
    )
    aux_train_dataset = ManifestImageDataset(
        args.data_root, roles["train_aux"], training_transform()
    )
    calibration_dataset = ManifestImageDataset(
        args.data_root, roles["calibration_id"], eval_transform
    )
    if args.oe_objective == "uniform":
        oe_history = train_oe_lora(
            backbone, teacher, id_train_dataset, aux_train_dataset,
            calibration_dataset, class_weights, len(classes), device, output,
            epochs=args.oe_epochs, lr=args.oe_lr, oe_weight=args.oe_weight,
            batch_size=args.batch_size, workers=args.workers, amp=amp,
            seed=args.seed,
        )
    else:
        oe_history = train_energy_oe_lora(
            backbone, teacher, id_train_dataset, aux_train_dataset,
            calibration_dataset,
            ManifestImageDataset(
                args.data_root, roles["train_aux"], eval_transform
            ),
            class_weights, len(classes), device, output,
            epochs=args.oe_epochs, lr=args.oe_lr, oe_weight=args.oe_weight,
            batch_size=args.batch_size, workers=args.workers, amp=amp,
            seed=args.seed,
            balanced=args.oe_objective == "balanced_energy",
            energy_gamma=args.energy_gamma,
            energy_alpha=args.energy_alpha,
            energy_temperature=args.energy_temperature,
            margin_in_quantile=args.energy_margin_in_quantile,
            margin_out_quantile=args.energy_margin_out_quantile,
        )

    # Stage 2 consumes detached cached features, so the backbone is functionally
    # frozen without clearing requires_grad flags needed for the compact LoRA checkpoint.
    backbone.eval()
    arrays = {}
    for role, role_rows in roles.items():
        arrays[role] = extract(
            backbone,
            ManifestImageDataset(args.data_root, role_rows, eval_transform),
            device,
            args.feature_batch_size,
            args.workers,
        )
    if device == "cuda":
        torch.cuda.empty_cache()

    aux_sources = np.asarray([row["source_group"] for row in roles["train_aux"]])
    aux_group_ids, aux_names = auxiliary_group_ids(
        arrays["train_aux"]["names"], aux_sources, "semantic"
    )
    ovr, ovr_history = train_ovr_head(
        teacher,
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], aux_group_ids,
        len(classes), device,
        aux_mode="hard", epochs=args.head_epochs, lr=args.head_lr,
        batch_size=256, aux_weight=LOCKED_OVR_AUX_WEIGHT, seed=args.seed,
    )
    ovr_id_only, ovr_id_only_history = train_ovr_head(
        teacher,
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], aux_group_ids,
        len(classes), device,
        aux_mode="none", epochs=args.head_epochs, lr=args.head_lr,
        batch_size=256, aux_weight=0.0, seed=args.seed,
    )
    ovr_mean, ovr_mean_history = train_ovr_head(
        teacher,
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], aux_group_ids,
        len(classes), device,
        aux_mode="mean", epochs=args.head_epochs, lr=args.head_lr,
        batch_size=256, aux_weight=LOCKED_OVR_AUX_WEIGHT, seed=args.seed,
    )


    binary, binary_history = train_binary_head(
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], aux_group_ids,
        len(classes), device,
        epochs=args.head_epochs, lr=args.head_lr, batch_size=256, seed=args.seed,
    )

    single_ids = np.zeros(len(arrays["train_aux"]["features"]), dtype=np.int64)
    ocl, ocl_history = train_multi_abstention(
        teacher,
        arrays["train_id"]["features"], arrays["train_id"]["labels"],
        arrays["train_aux"]["features"], single_ids,
        len(classes), 1, device,
        args.head_epochs, args.head_lr, 256, args.ocl_aux_weight, args.seed,
        aux_sampling_group_ids=aux_group_ids,
    )

    if args.skip_ood_eval:
        torch.save({
            "config": json.loads(json.dumps(resolved, default=str)),
            "backbone_trainable": trainable_state_dict(backbone),
            "ovr_id_only_head": ovr_id_only.state_dict(),
            "ovr_mean_head": ovr_mean.state_dict(),
            "teacher_head": teacher.state_dict(),
            "ovr_head": ovr.state_dict(),
            "ocl_head": ocl.state_dict(),
            "binary_head": binary.state_dict(),
            "threshold": None,
            "classes": classes,
        }, output / "model.pt")
        (output / "training_complete.json").write_text(
            json.dumps({
                "status": "training_only",
                "test_ood_consumed": False,
                "model_path": str(output / "model.pt"),
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"result: {output / 'model.pt'}")
        return

    eval_roles = ("threshold_id", "test_id", "ood_test")
    teacher_logits = {
        role: logits(teacher, arrays[role]["features"], device) for role in eval_roles
    }
    # Fit ReAct only on ID training activations; no OOD split is consulted.
    # The one locked clipping threshold is then reused for every evaluation role.
    react_threshold = fit_react_threshold(
        arrays["train_id"]["features"], resolved["react_quantile"]
    )
    react_logits = {
        role: logits(
            teacher, react_features(arrays[role]["features"], react_threshold), device
        )
        for role in eval_roles
    }
    ovr_logits = {role: logits(ovr, arrays[role]["features"], device) for role in eval_roles}
    ovr_id_only_logits = {
        role: logits(ovr_id_only, arrays[role]["features"], device) for role in eval_roles
    }
    ovr_mean_logits = {
        role: logits(ovr_mean, arrays[role]["features"], device) for role in eval_roles
    }
    ocl_logits = {role: logits(ocl, arrays[role]["features"], device) for role in eval_roles}
    binary_logits = {
        role: logits(binary, arrays[role]["features"], device) for role in eval_roles
    }
    teacher_predictions = {
        role: np.argmax(teacher_logits[role], axis=1) for role in ("test_id", "ood_test")
    }
    ocl_predictions = {
        role: np.argmax(ocl_logits[role][:, :len(classes)], axis=1)
        for role in ("test_id", "ood_test")
    }
    ovr_predictions = {
        role: np.argmax(ovr_logits[role], axis=1) for role in ("test_id", "ood_test")
    }
    methods = {
        "teacher_msp": (
            {role: msp_score(teacher_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "teacher_maxlogit": (
            {role: max_logit_score(teacher_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "teacher_negative_entropy": (
            {role: negative_entropy_score(teacher_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "teacher_energy": (
            {role: teacher_score(teacher_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "teacher_react_energy": (
            {role: teacher_score(react_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "ocl_single": (
            {role: multi_abstention_score(ocl_logits[role], len(classes))
             for role in eval_roles},
            ocl_predictions,
        ),
        "binary_global_teacherpred": (
            {role: binary_score(binary_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "ovr_id_only_teacherpred": (
            {role: ovr_score(ovr_id_only_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "ovr_mean_w0p2_teacherpred": (
            {role: ovr_score(ovr_mean_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
        "ovr_hard_w0p2_selfpred": (
            {role: ovr_score(ovr_logits[role]) for role in eval_roles},
            ovr_predictions,
        ),
        "ovr_hard_w0p2_teacherpred": (
            {role: ovr_score(ovr_logits[role]) for role in eval_roles},
            teacher_predictions,
        ),
    }
    payload = {
        "config": resolved,
        "trainable_parameters": {
            "lora": int(sum(parameter.numel() for parameter in lora_parameters(backbone))),
            "teacher_head": int(sum(parameter.numel() for parameter in teacher.parameters())),
        },
        "selected_lora_blocks": selected_blocks,
        "best_teacher_epoch": best_epoch,
        "classes": classes,
        "train_class_counts": counts,
        "tail_classes": tail_classes,
        "aux_classes": aux_names,
        "react_activation_threshold": react_threshold,
        "methods": {},
        "training": {
            "teacher": teacher_history,
            "oe_uniform": oe_history,
            "ovr": ovr_history,
            "ovr_id_only": ovr_id_only_history,
            "ovr_mean": ovr_mean_history,
            "binary": binary_history,
            "ocl": ocl_history,
        },
    }
    for name, (scores, predictions) in methods.items():
        threshold = id_threshold(scores["threshold_id"])
        payload["methods"][name] = evaluate_method(
            name,
            scores["threshold_id"], scores["test_id"], scores["ood_test"],
            arrays["ood_test"]["names"], arrays["test_id"]["labels"],
            predictions["test_id"], predictions["ood_test"], threshold,
            classes, tail_classes,
        )
    baseline = payload["methods"]["ocl_single"]
    candidate = payload["methods"]["ovr_hard_w0p2_teacherpred"]
    payload["deltas"] = {
        "ocl_minus_ovr_macro_far_pp":
            100 * (baseline["macro_far"] - candidate["macro_far"]),
        "ovr_minus_ocl_auroc_pp":
            100 * (candidate["macro_auroc_id_positive"]
                   - baseline["macro_auroc_id_positive"]),
        "ovr_minus_ocl_k1_f1_pp":
            100 * (candidate["macro_f1_k1"] - baseline["macro_f1_k1"]),
    }
    write_ovr_evidence(
        output / "ovr_evidence.csv",
        ovr_logits,
        arrays,
        teacher_predictions,
        classes,
        candidate["threshold"],
    )

    torch.save({
        "config": json.loads(json.dumps(resolved, default=str)),
        "backbone_trainable": trainable_state_dict(backbone),
        "ovr_id_only_head": ovr_id_only.state_dict(),
        "ovr_mean_head": ovr_mean.state_dict(),
        "teacher_head": teacher.state_dict(),
        "ovr_head": ovr.state_dict(),
        "ocl_head": ocl.state_dict(),
        "binary_head": binary.state_dict(),
        "threshold": payload["methods"]["ovr_hard_w0p2_teacherpred"]["threshold"],
        "classes": classes,
    }, output / "model.pt")
    result = output / "metrics.json"
    result.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    for name, metric in payload["methods"].items():
        print(f"{name:30s} FAR={metric['macro_far']:.4f} "
              f"AUROC={metric['macro_auroc_id_positive']:.4f} "
              f"K+1F1={metric['macro_f1_k1']:.4f} IDacc={metric['id_accuracy']:.4f}")
    print(json.dumps(payload["deltas"], indent=2))
    print(f"result: {result}")


if __name__ == "__main__":
    main()
