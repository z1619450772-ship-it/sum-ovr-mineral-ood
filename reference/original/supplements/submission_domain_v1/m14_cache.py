"""Only allowed development image I/O; compact, SHA-checked ResNet shards."""
import hashlib
import io
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50, ResNet50_Weights

from m14_inputs import allowed_rows, DATA_ROOT, RESNET_SHA, LAYER
from domain import mean_abs
from common import (digest, load_npz, save_npz, read_json, freeze_json,
                    row_arrays, validate_cache, write_json)

SHARD = 512


def layer_mapping(model):
    convs = [(n, m) for n, m in model.named_modules()
             if isinstance(m, torch.nn.Conv2d) and '.downsample.' not in n]
    if len(convs) != 49 or convs[1][0] != LAYER or convs[1][1].out_channels != 64:
        raise RuntimeError('Unexpected second main-path convolution')
    return convs[1][1]


class CheckedDevelopmentImages(Dataset):
    def __init__(self, inputs, role, rows, transform):
        self.role, self.rows, self.transform = role, allowed_rows(role, rows), transform
        original = 'train_id' if role == 'train_bank' else role
        self.hashes = inputs.expected_hashes[original]
        if any(r['relative_path'] not in self.hashes for r in rows):
            raise RuntimeError('Image not in pinned development SHA inventory')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        raw = (DATA_ROOT / r['relative_path']).read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        if len(raw) != r['bytes'] or h != self.hashes[r['relative_path']]:
            raise RuntimeError('Development image bytes changed: ' + r['relative_path'])
        with Image.open(io.BytesIO(raw)) as im:
            image = self.transform(im.convert('RGB'))
        return image, h


def validate_arrays(q, rows, hashes=None):
    validate_cache(q, rows, 64)
    if (q['logits'].shape != (len(rows), 36) or not np.isfinite(q['logits']).all()
            or q['features'].dtype != np.float32 or np.any(q['features'] < 0)):
        raise RuntimeError('Invalid mean-abs feature/logit shard')
    if hashes is not None and not np.array_equal(q['image_sha256'], np.array(hashes)):
        raise RuntimeError('Auxiliary shard image hashes differ')
    return q


class Extractor:
    def __init__(self, inputs, device, batch=128, workers=4):
        self.inputs, self.device, self.batch, self.workers = inputs, device, batch, workers
        self.model = resnet50(weights=None, num_classes=36).to(device)
        self.model.load_state_dict(inputs.ck['model'], strict=True)
        self.model.eval().requires_grad_(False)
        self.transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
        self.current = None

        def hook(module, args, output):
            self.current = mean_abs(output)

        self.handle = layer_mapping(self.model).register_forward_hook(hook)

    def forward(self, role, rows, progress=None, pad_to=None):
        ds = CheckedDevelopmentImages(self.inputs, role, rows, self.transform)
        loader = DataLoader(ds, batch_size=self.batch, num_workers=self.workers,
                            shuffle=False, pin_memory=self.device.startswith('cuda'))
        features, logits, hashes = [], [], []
        began = time.monotonic()
        with torch.inference_mode():
            for step, (images, hh) in enumerate(loader, 1):
                self.current = None
                actual = len(images)
                if pad_to is not None and actual < pad_to:
                    # Match the legacy CUDA convolution batch shape for a small
                    # numeric probe; repeated padding is never fitted/evaluated.
                    images = torch.cat((images, images[:1].expand(pad_to-actual, -1, -1, -1)))
                z = self.model(images.to(self.device, non_blocking=True)).float()
                if self.current is None or self.current.shape != (len(images), 64):
                    raise RuntimeError('ResNet shallow hook failed')
                features.append(self.current[:actual].cpu().numpy())
                logits.append(z[:actual].cpu().numpy())
                hashes.extend(hh)
                if progress and (step == 1 or step % 4 == 0 or step == len(loader)):
                    progress.update('resnet_development_forward', role=role, images_done=len(hashes),
                        images_total=len(rows), stage_eta_seconds=round(
                            (time.monotonic() - began) / step * (len(loader) - step), 1))
        return validate_arrays({**row_arrays(rows), 'features': np.concatenate(features),
                                'logits': np.concatenate(logits), 'image_sha256': np.array(hashes)}, rows,
                               [ds.hashes[r['relative_path']] for r in rows])

    def probe(self, inherited):
        """Metadata-selected eight images per old role; no performance selection."""
        report = {}
        for role in ('train_bank', 'calibration_id'):
            a, rows = inherited[role], self.inputs.rows[role]
            ix = np.arange(min(8, len(rows)))
            q = self.forward(role, [rows[int(i)] for i in ix], pad_to=128)
            old_f, old_z = a['features'][ix], a['logits'][ix]
            fe = float(np.max(np.abs(q['features'] - old_f)))
            ze = float(np.max(np.abs(q['logits'] - old_z)))
            if (not np.allclose(q['features'], old_f, atol=2e-5, rtol=1e-5)
                    or not np.allclose(q['logits'], old_z, atol=1e-4, rtol=1e-5)
                    or not np.array_equal(q['logits'].argmax(1), old_z.argmax(1))):
                raise RuntimeError('Inherited ResNet mean-abs/Teacher numeric probe failed')
            report[role] = dict(rows=len(ix), computational_batch=128,
                max_abs_feature_error=fe, max_abs_logit_error=ze,
                predicted_labels_equal=True, image_hashes_equal=True,
                feature_tolerance=dict(atol=2e-5, rtol=1e-5), logit_tolerance=dict(atol=1e-4, rtol=1e-5))
        return report

    def auxiliary(self, out, token, progress):
        rows = self.inputs.rows['train_aux']
        pieces, done = [], 0
        began = time.monotonic()
        for start in range(0, len(rows), SHARD):
            rr = rows[start:start + SHARD]
            path = out / 'cache/train_aux' / f'{start:07d}.npz'
            expected = dict(run_hash=token, role='train_aux', start=start, stop=start + len(rr),
                rows_sha256=digest(rr), image_inventory=self.inputs.new_aux_inventory,
                resnet_sha256=RESNET_SHA, layer=LAYER, aggregation='mean(abs(raw_conv_output))')
            if path.exists():
                if read_json(path.with_suffix('.json')) != expected:
                    raise RuntimeError('Wrong ResNet auxiliary shard identity')
                q = load_npz(path)
                validate_arrays(q, rr, [self.inputs.expected_hashes['train_aux'][r['relative_path']] for r in rr])
            else:
                q = self.forward('train_aux', rr, progress)
                freeze_json(path.with_suffix('.json'), expected)
                save_npz(path, q)
            pieces.append(q)
            done += len(rr)
            progress.update('resnet_auxiliary_shard', images_done=done, images_total=len(rows),
                shards_done=len(pieces), total_shards=(len(rows) + SHARD - 1) // SHARD,
                percent=round(100 * done / len(rows), 2),
                stage_eta_seconds=round((time.monotonic() - began) / done * (len(rows) - done), 1))
        return {k: np.concatenate([q[k] for q in pieces]) for k in pieces[0]}

    def close(self):
        self.handle.remove()
        del self.model


def load_features(inputs, out, token, args, progress, probe_only=False):
    features = {r: inputs.inherited(r) for r in ('train_bank', 'calibration_id')}
    extractor = Extractor(inputs, args.device, args.extract_batch, args.workers)
    try:
        with progress.heartbeat('audit_existing_mean_abs_caches', layer=LAYER):
            probe = extractor.probe(features)
        write_json(out / 'resnet_cache_probe.json', probe)
        if probe_only:
            return features
        features['train_aux'] = extractor.auxiliary(out, token, progress)
    finally:
        extractor.close()
    return features
