"""Matched image/augmentation streams and epoch-resumable LoRA fine-tuning."""
from pathlib import Path
import hashlib
import io
import random
import time
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from stagea_spec import PROJECT, schedule_factor, epoch_seed, epoch_order


def seed_all(seed):
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    value = torch.initial_seed() % (2**32)
    random.seed(value); np.random.seed(value)


def guard_rows(rows, allowed):
    for r in rows:
        prefix = 'Train_OOD/' if r['role'] == 'train_aux' else 'ID/'
        if (r['role'] not in allowed or not r['relative_path'].startswith(prefix)
                or Path(r['relative_path']).is_absolute() or '..' in Path(r['relative_path']).parts):
            raise RuntimeError('Forbidden image role/path')


class CheckedImages(Dataset):
    def __init__(self, rows, transform, expected_hashes, allowed):
        guard_rows(rows, allowed)
        if len(rows) != len(expected_hashes):
            raise ValueError('Image hash/row count mismatch')
        self.rows, self.transform, self.hashes = rows, transform, list(expected_hashes)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        content = (PROJECT.parent / 'dataset_v23' / r['relative_path']).read_bytes()
        if len(content) != r['bytes'] or hashlib.sha256(content).hexdigest() != self.hashes[index]:
            raise RuntimeError('Image bytes differ from pinned development inventory: ' + r['relative_path'])
        with Image.open(io.BytesIO(content)) as im:
            image = self.transform(im.convert('RGB'))
        return image, int(r['label_idx']), r['label'], r['relative_path']


def make_loader(dataset, batch, seed, epoch, workers, device, training):
    generator = torch.Generator().manual_seed(epoch_seed(seed, epoch))
    order = epoch_order(len(dataset), seed, epoch) if training else np.arange(len(dataset))
    loader = DataLoader(dataset, batch_size=batch, sampler=order.tolist(),
        drop_last=training, num_workers=workers, generator=generator,
        worker_init_fn=seed_worker, persistent_workers=False, pin_memory=device == 'cuda',
        multiprocessing_context='spawn' if workers else None)
    return loader, order


def build_models(seed, device, classes):
    import sys
    sys.path.insert(0, str(PROJECT / 'scripts'))
    from run_pilot import make_extractor
    from mineral_ftof.lora import inject_dinov2_qv_lora, trainable_state_dict
    from mineral_ftof.models import LinearHead
    from weight_runtime import runtime
    rt = runtime()
    seed_all(seed)
    model, transform = make_extractor('dinov2_vitb14', device)
    selected = inject_dinov2_qv_lora(model, last_blocks=4, rank=16, alpha=16., dropout=.05)
    head = LinearHead(768, classes).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if selected != [8, 9, 10, 11] or trainable != 196608:
        raise RuntimeError('Unexpected LoRA configuration')
    initial = dict(lora_sha256=rt.tensor_digest(trainable_state_dict(model)),
        teacher_sha256=rt.tensor_digest(head.state_dict()), trainable_lora=trainable,
        trainable_teacher=sum(p.numel() for p in head.parameters()))
    return model, head, transform, initial


def train_teacher(rt, model, head, train_ds, val_ds, weights, classes, seed,
                  budget, out, identity, args, progress):
    from mineral_ftof.lora import lora_parameters, trainable_state_dict, load_trainable_state_dict
    from run_ovr_formal import validate_id
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    params = lora_parameters(model)
    if not params:
        raise RuntimeError('No trainable LoRA parameters')
    steps = len(train_ds) // args.teacher_batch
    if steps < 1:
        raise RuntimeError('Insufficient Stage-A rows for a full training batch')
    total = args.teacher_epochs * steps
    warmup = min(total - 1, steps)
    optimizer = torch.optim.AdamW([
        dict(params=params, lr=2e-4, weight_decay=.01),
        dict(params=head.parameters(), lr=.001, weight_decay=.01)])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step: schedule_factor(step, total, warmup))
    scaler = torch.amp.GradScaler('cuda', enabled=args.device == 'cuda')
    history, best = [], None
    path = out / 'latest_teacher.pt'
    if path.exists():
        ck = rt.load_torch(path)
        if ck['identity'] != identity or ck['epoch'] != len(ck['history']):
            raise RuntimeError('Stage-A resume identity changed')
        if ck['epoch'] > args.teacher_epochs:
            raise RuntimeError('Cannot shorten an existing Stage-A run')
        load_trainable_state_dict(model, ck['backbone_trainable']); head.load_state_dict(ck['teacher_head'])
        optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler']); history, best = ck['history'], ck['best']
        print(f'RESUME Teacher seed={seed} budget={budget}: {len(history)}/{args.teacher_epochs}', flush=True)
    for epoch in range(len(history), args.teacher_epochs):
        # Reseeding at every epoch makes a saved-epoch restart independent of persistent
        # worker RNG state. Both budget arms receive the same streams, unlike old runs.
        seed_all(epoch_seed(seed, epoch))
        loader, order = make_loader(train_ds, args.teacher_batch, seed, epoch, args.workers, args.device, True)
        model.train(); head.train()
        began = tick = time.monotonic()
        loss_sum = seen = successful = skipped = 0
        for step, (images, labels, _, _) in enumerate(loader):
            images, labels = images.to(args.device, non_blocking=True), labels.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.device == 'cuda'):
                loss = F.cross_entropy(head(model(images)), labels, weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite Stage-A loss')
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.)
            old_scale = scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old_scale:
                successful += 1
            else:
                skipped += 1
            scheduler.step()  # Same attempted-step convention as the historical teacher.
            loss_sum += float(loss.detach()) * len(labels); seen += len(labels)
            if time.monotonic() - tick >= 15 or step + 1 == steps:
                elapsed = time.monotonic() - began
                remaining = (args.teacher_epochs - epoch - 1) * steps + steps - step - 1
                progress.update('stageA_training_batch', teacher_seed=seed, budget=budget,
                    epoch=epoch + 1, epochs=args.teacher_epochs, batch=step + 1, batches=steps,
                    teacher_training_eta_seconds=round(elapsed / (step + 1) * remaining, 1),
                    teacher_job=args.teacher_job, teacher_jobs=args.teacher_jobs)
                print(f'[StageA {args.teacher_job}/{args.teacher_jobs}] seed={seed} budget={budget} '
                      f'epoch={epoch+1}/{args.teacher_epochs} batch={step+1}/{steps} '
                      f'this-teacher-train-ETA={elapsed/(step+1)*remaining/3600:.2f}h', flush=True)
                tick = time.monotonic()
        if successful == 0:
            raise RuntimeError('No successful optimizer updates in epoch')
        vl, _ = make_loader(val_ds, max(args.teacher_batch, 64), seed, 0, args.workers, args.device, False)
        with progress.heartbeat('stageA_ID_validation_only', teacher_seed=seed, budget=budget, epoch=epoch + 1):
            validation = validate_id(model, head, vl, classes, args.device, args.device == 'cuda')
        record = dict(epoch=epoch + 1, train_loss=loss_sum / seen, validation=validation,
            lora_lr=optimizer.param_groups[0]['lr'], head_lr=optimizer.param_groups[1]['lr'],
            seconds=time.monotonic() - began, successful_steps=successful, amp_skipped_steps=skipped,
            attempted_steps=(epoch + 1) * steps, id_order_sha256=rt.digest(order.tolist()),
            augmentation_epoch_seed=epoch_seed(seed, epoch))
        history.append(record)
        if best is None or validation['macro_accuracy'] > best['macro_accuracy']:
            best = dict(epoch=epoch + 1, macro_accuracy=validation['macro_accuracy'], validation=validation,
                backbone_trainable=trainable_state_dict(model),
                teacher_head={k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        payload = dict(identity=identity, epoch=epoch + 1, history=history, best=best,
            backbone_trainable=trainable_state_dict(model),
            teacher_head={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict())
        rt.save_torch(path, payload); rt.write_json(out / 'teacher_history.json', history)
        progress.update('stageA_epoch_saved', teacher_seed=seed, budget=budget, **record)
        del loader, vl
    # Export the best ID-selected checkpoint, NOT necessarily the last epoch.
    result = dict(identity=identity, config=dict(seed=seed, oe_epochs=0, teacher_epochs=args.teacher_epochs,
        lora_rank=16, lora_alpha=16., lora_dropout=.05), history=history,
        classes=identity.get('classes', list(range(classes))),
        selected_epoch=best['epoch'], validation=best['validation'],
        backbone_trainable=best['backbone_trainable'], teacher_head=best['teacher_head'])
    rt.save_torch(out / 'teacher_complete.pt', result)
    load_trainable_state_dict(model, best['backbone_trainable']); head.load_state_dict(best['teacher_head'])
    return result
