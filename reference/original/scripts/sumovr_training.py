"""Unchanged ID teacher objective/schedule, with batch progress added.
Adapted verbatim from run_ovr_formal.train_id_lora; historical code stays untouched.
"""
import json
import math
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from mineral_ftof.lora import lora_parameters, trainable_state_dict, load_trainable_state_dict
from run_ovr_formal import validate_id


def train_id_lora_progress(backbone, head, train_dataset, validation_dataset, class_weights,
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
    step_audit = []
    best = None
    best_macro = -math.inf
    for epoch in range(epochs):
        backbone.train()
        head.train()
        loss_sum = 0.0
        seen = 0
        successful_steps = skipped_steps = 0
        for images, labels, _, _ in tqdm(train_loader, desc=f'ID-LoRA epoch {epoch+1}/{epochs}', mininterval=10):
            images, labels = images.to(device, non_blocking=True), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=amp and device == "cuda"):
                values = head(backbone(images))
                loss = F.cross_entropy(values, labels, weight=class_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora + list(head.parameters()), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                successful_steps += 1
            else:
                skipped_steps += 1
            # Preserve the historical attempted-step schedule for comparability.
            scheduler.step()
            loss_sum += float(loss.detach()) * len(labels)
            seen += len(labels)
        step_audit.append({'epoch': epoch + 1, 'successful_steps': successful_steps,
                           'amp_skipped_steps': skipped_steps, 'schedule': 'historical attempted-step'})
        (output / 'optimizer_step_audit.json').write_text(json.dumps(step_audit, indent=2))
        print(json.dumps({'optimizer_step_audit': step_audit[-1]}), flush=True)
        if successful_steps == 0:
            raise RuntimeError('No successful optimizer updates in this epoch; refusing completed teacher')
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
