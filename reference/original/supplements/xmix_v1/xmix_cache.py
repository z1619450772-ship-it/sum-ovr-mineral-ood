"""Resumable, float32, dev-only CLS shards; no new external downloads."""
from __future__ import annotations
import io
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from common import digest, sha, freeze_json, write_json, read_json, load_npz, save_npz
from patt_inputs import PROJECT
from inputs import smoke_indices
from xmix_method import LayerCapture

ALLOWED = ('train_id', 'train_aux', 'calibration_id')
SHARD = 512


def selection(inputs, parents, smoke):
    selected = {}
    for role in ALLOWED:
        a = parents[role]
        ix = np.arange(len(a['paths']))
        if smoke:
            if role == 'calibration_id':
                parts = []
                for fit in (True, False):
                    eligible = np.flatnonzero(inputs.base.cal_fit == fit)
                    parts.extend(eligible[smoke_indices(a['names'][eligible], 2)])
                ix = np.array(sorted(parts))
            else:
                ix = smoke_indices(a['names'], 4)
        selected[role] = ix
    return selected


def image_inventory(inputs, selected):
    records = []
    for role in ALLOWED:
        for i in selected[role]:
            r = inputs.base.rows[role][i]
            p = PROJECT.parent / 'dataset_v23' / r['relative_path']
            if r['role'] != role or '..' in Path(r['relative_path']).parts:
                raise RuntimeError('Image not in allowlisted development role')
            st = p.stat()
            if st.st_size != r['bytes']:
                raise RuntimeError('Image size differs from manifest: '+str(p))
            records.append((role, r['relative_path'], st.st_size, st.st_mtime_ns))
    return digest(records)


class CheckedImages(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import hashlib
        r = self.rows[i]
        content = (PROJECT.parent/'dataset_v23'/r['relative_path']).read_bytes()
        if len(content) != r['bytes']:
            raise RuntimeError('Image size changed during extraction')
        with Image.open(io.BytesIO(content)) as im:
            image = self.transform(im.convert('RGB'))
        return image, hashlib.sha256(content).hexdigest()


def load_backbone(inputs, device):
    import sys
    sys.path.insert(0, str(PROJECT/'scripts'))
    from run_pilot import make_extractor
    from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
    model, transform = make_extractor('dinov2_vitb14', device)
    cfg = inputs.base.ck['config']
    blocks = inject_dinov2_qv_lora(model, last_blocks=4, rank=int(cfg['lora_rank']),
        alpha=float(cfg['lora_alpha']), dropout=float(cfg['lora_dropout']))
    if blocks != [8, 9, 10, 11]:
        raise RuntimeError('Unexpected LoRA placement')
    load_trainable_state_dict(model, inputs.base.ck['backbone_trainable'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if len(model.blocks) != 12:
        raise RuntimeError('Expected 12-block DINOv2-B')
    return model, transform


def extract_banks(inputs, parents, selected, out, token, args, progress):
    root = out/'cache'
    root.mkdir(exist_ok=True)
    # Upper bound includes uncompressed arrays and 512 MB for outputs; reserve 1 GB.
    missing = sum(min(SHARD, len(ix)-s) for role, ix in selected.items()
        for s in range(0, len(ix), SHARD) if not (root/role/f'{s:07d}.npz').exists())
    need = missing * 12 * 768 * 4 + 512_000_000
    if shutil.disk_usage(out).free < need + 1_000_000_000:
        raise RuntimeError(f'Insufficient disk: need about {(need+1e9)/1e9:.2f} GB free; no files deleted')
    banks, all_records = {}, []
    model = capture = transform = None
    total = sum(len(v) for v in selected.values())
    done, actual, began = 0, 0, time.monotonic()
    try:
        for role, ix in selected.items():
            folder = root/role
            folder.mkdir(exist_ok=True)
            expected_paths = parents[role]['paths'][ix]
            unit = np.empty((len(ix), 12, 768), dtype=np.float32)
            norms = np.empty(len(ix), dtype=np.float32)
            for start in range(0, len(ix), SHARD):
                stop = min(start+SHARD, len(ix))
                indices = ix[start:stop]
                rows = [inputs.base.rows[role][int(i)] for i in indices]
                path = folder/f'{start:07d}.npz'
                desc = dict(run_hash=token, role=role, start=start, stop=stop,
                    rows_sha256=digest(rows), dtype='float32')
                if path.exists():
                    a = load_npz(path)
                    if read_json(path.with_suffix('.json')) != desc:
                        raise RuntimeError('Cache provenance mismatch')
                else:
                    if model is None:
                        with progress.heartbeat('load_frozen_DINOv2_and_ID_LoRA'):
                            model, transform = load_backbone(inputs, args.device)
                            capture = LayerCapture(model)
                    dl = DataLoader(CheckedImages(rows, transform), batch_size=args.extract_batch,
                        shuffle=False, num_workers=args.workers, pin_memory=args.device == 'cuda')
                    chunks, ns, hashes, final = [], [], [], []
                    last_tick = time.monotonic()
                    offset = 0
                    for images, hh in dl:
                        f, u, norm = capture(images.to(args.device, non_blocking=True))
                        chunks.append(u.cpu().numpy()); ns.append(norm.cpu().numpy())
                        final.append(f.cpu().numpy()); hashes.extend(hh)
                        offset += len(images)
                        if time.monotonic()-last_tick > 15:
                            progress.update('extract_batch', role=role, role_done=start+offset,
                                role_total=len(ix), images_done=done+offset, images_total=total)
                            last_tick = time.monotonic()
                    f = np.concatenate(final)
                    ref = parents[role]['features'][indices]
                    max_error = float(np.abs(f-ref).max())
                    if not np.allclose(f, ref, atol=3e-4, rtol=3e-4):
                        raise RuntimeError(f'Original feature replay failed: {role}, max error={max_error}')
                    a = dict(unit=np.concatenate(chunks), norm=np.concatenate(ns),
                        paths=expected_paths[start:stop], image_sha256=np.asarray(hashes),
                        replay_max_abs=np.asarray(max_error))
                    # Metadata before npz commit: an interrupted .partial is safe to replace.
                    freeze_json(path.with_suffix('.json'), desc)
                    save_npz(path, a)
                    actual += stop-start
                if (a['unit'].shape != (stop-start, 12, 768)
                        or a['norm'].shape != (stop-start,)
                        or not np.array_equal(a['paths'], expected_paths[start:stop])
                        or not np.isfinite(a['unit']).all() or not np.isfinite(a['norm']).all()
                        or (a['norm'] <= 0).any()
                        or not np.allclose(np.linalg.norm(a['unit'], axis=2), 1., atol=2e-6)):
                    raise RuntimeError('Invalid CLS cache')
                unit[start:stop], norms[start:stop] = a['unit'], a['norm']
                all_records.append(dict(role=role, start=start, stop=stop,
                    replay_max_abs=float(a['replay_max_abs']), shard_sha256=sha(path)))
                done += stop-start
                speed = actual/max(time.monotonic()-began, 1e-9)
                progress.update('feature_shard_complete', role=role, images_done=done,
                    images_total=total, percent=round(done/total*100, 2),
                    inference_images_per_second=round(speed, 2),
                    extraction_eta_seconds=round((total-done)/speed, 1) if speed else None)
            banks[role] = dict(unit=unit, norm=norms, paths=expected_paths,
                lookup={str(p):i for i,p in enumerate(expected_paths)})
        write_json(out/'feature_replay_audit.json', all_records)
        return banks
    finally:
        if capture is not None:
            capture.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def locate(banks, array):
    for role, bank in banks.items():
        if str(array['paths'][0]) in bank['lookup']:
            try:
                ix = np.array([bank['lookup'][str(p)] for p in array['paths']])
            except KeyError as exc:
                raise RuntimeError('Mixed/missing roles in feature request') from exc
            return role, ix
    raise RuntimeError('Feature request outside development banks')
