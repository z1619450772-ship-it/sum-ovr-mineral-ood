"""Formula-aligned ResNet mean-absolute features + safe array-only OCSVM state."""
from __future__ import annotations

import json
import time
import warnings
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights

from mineral_ftof.data import ManifestImageDataset, deterministic_limit
from mineral_ftof.models import msp_score
from mineral_ftof.fusion import energy_known_score
from mineral_ftof.calibration import id_threshold

from common import (PROJECT, TEST_ROLES, BANK_NS, digest, sha, row_arrays,
                    save_npz, load_npz, write_json, read_json, freeze_json,
                    validate_cache, require_frozen)

LAYER = 'layer1.0.conv1'
GRID = tuple((nu, factor / 64.) for nu in (.01, .05, .1, .5) for factor in (.1, 1., 10.))


def mean_abs(output):
    if output.ndim != 4:
        raise ValueError('Expected NCHW convolution activations')
    return output.detach().abs().mean(dim=(2, 3)).float()


def image_inventory(rows, data_root):
    result = []
    for r in rows:
        st = (data_root / r['relative_path']).stat()
        if st.st_size != r['bytes']:
            raise RuntimeError(f'Image size changed: {r["relative_path"]}')
        result.append((r['relative_path'], st.st_size, st.st_mtime_ns))
    return digest(result)


class Extractor:
    def __init__(self, inputs, device, batch, workers, progress, root, token):
        self.device, self.batch, self.workers = device, batch, workers
        self.progress, self.root, self.token = progress, root, token
        self.model = resnet50(weights=None, num_classes=len(inputs.classes)).to(device)
        self.model.load_state_dict(inputs.resnet_checkpoint['model'], strict=True)
        self.model.eval().requires_grad_(False)
        convs = [(n, m) for n, m in self.model.named_modules()
                 if isinstance(m, torch.nn.Conv2d) and '.downsample.' not in n]
        if len(convs) != 49 or convs[1][0] != LAYER:
            raise RuntimeError('Unexpected second-main-convolution mapping')
        self.transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
        self.current = None

        def capture(module, args, output):
            self.current = mean_abs(output)

        self.handle = convs[1][1].register_forward_hook(capture)

    def get(self, role, rows, frozen=None):
        if role in TEST_ROLES:
            require_frozen(frozen)
        data_root = PROJECT.parent / ('dataset_v24' if role == 'ood_v24' else 'dataset_v23')
        inventory = image_inventory(rows, data_root)
        path = self.root / 'm14/cache' / f'{role}.npz'
        expected_meta = {'token': self.token, 'role': role, 'layer': LAYER,
                         'aggregation': 'mean(abs(raw_conv_output))', 'inventory': inventory}
        if path.exists():
            arrays = load_npz(path)
            if json.loads(str(arrays.pop('metadata'))) != expected_meta:
                raise RuntimeError('M14 feature cache provenance changed')
            return validate_cache(arrays, rows, 64)
        loader = DataLoader(ManifestImageDataset(data_root, rows, self.transform),
                            batch_size=self.batch, num_workers=self.workers,
                            shuffle=False, pin_memory=self.device.startswith('cuda'))
        features, logits, paths = [], [], []
        began = time.monotonic()
        with torch.inference_mode():
            for step, (images, _, _, pp) in enumerate(loader, 1):
                self.current = None
                z = self.model(images.to(self.device, non_blocking=True)).float()
                if self.current is None or self.current.shape[1] != 64:
                    raise RuntimeError('Feature hook failed')
                features.append(self.current.cpu().numpy())
                logits.append(z.cpu().numpy())
                paths.extend(pp)
                if step == 1 or step % 25 == 0 or step == len(loader):
                    elapsed = time.monotonic() - began
                    self.progress.update('m14_extract', role=role, batch=step, batches=len(loader),
                        images_done=len(paths), images_total=len(rows),
                        stage_eta_seconds=round(elapsed / step * (len(loader)-step), 1))
        if paths != [r['relative_path'] for r in rows]:
            raise RuntimeError('Feature extraction order mismatch')
        arrays = {**row_arrays(rows), 'features': np.concatenate(features), 'logits': np.concatenate(logits)}
        validate_cache(arrays, rows, 64)
        if not np.isfinite(arrays['logits']).all():
            raise RuntimeError('Non-finite ResNet logits')
        save_npz(path, {**arrays, 'metadata': np.array(json.dumps(expected_meta, sort_keys=True))})
        return arrays

    def close(self):
        self.handle.remove()


def rbf_decision(model, features, *, chunk=256, progress=None, description='ocsvm_predict'):
    x = np.asarray(features, dtype=np.float64)
    x = (x - model['mean']) / model['scale']
    result = []
    for start in range(0, len(x), chunk):
        distance = cdist(x[start:start+chunk], model['support'], metric='sqeuclidean')
        distance *= -float(model['gamma'])
        np.exp(distance, out=distance)
        result.append(distance @ model['dual'] + float(model['intercept']))
        if progress and (start == 0 or start // chunk % 20 == 0 or start + chunk >= len(x)):
            progress.update(description, samples_done=min(start+chunk, len(x)), samples_total=len(x),
                            support_vectors=len(model['support']))
    scores = np.concatenate(result)
    if not np.isfinite(scores).all():
        raise RuntimeError('Non-finite OCSVM prediction')
    return scores


def fit_model(features, nu, gamma, standardize, progress, description):
    x = np.asarray(features, dtype=np.float64)
    if standardize:
        scaler = StandardScaler().fit(x)
        mean, scale = scaler.mean_, scaler.scale_
    else:
        mean, scale = np.zeros(x.shape[1]), np.ones(x.shape[1])
    x = np.ascontiguousarray((x-mean)/scale)
    svm = OneClassSVM(kernel='rbf', nu=nu, gamma=gamma, tol=.001,
                      cache_size=512, shrinking=True, max_iter=-1)
    began = time.monotonic()
    with progress.heartbeat(description, n_fit=len(x), nu=nu, gamma=gamma):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            svm.fit(x)
    if svm.fit_status_ != 0:
        raise RuntimeError('OCSVM solver did not converge')
    model = {'support': svm.support_vectors_, 'dual': svm.dual_coef_[0],
             'intercept': np.array(svm.intercept_[0]), 'gamma': np.array(gamma),
             'mean': mean, 'scale': scale}
    # A saved model is pure numeric npz, never an untrusted pickle/joblib object.
    probe = np.asarray(features[:min(64, len(features))], dtype=np.float64)
    restored = rbf_decision(model, probe)
    reference = svm.decision_function((probe-mean)/scale)
    error = float(np.max(np.abs(restored-reference)))
    if not np.allclose(restored, reference, atol=1e-8, rtol=1e-9):
        raise RuntimeError(f'OCSVM array replay disagrees with sklearn: {error}')
    offdiag = cdist(x[:128], x[:128], metric='sqeuclidean')
    kernel = np.exp(-gamma*offdiag)
    triangle = kernel[np.triu_indices(len(kernel), 1)]
    meta = {'nu': nu, 'gamma': gamma, 'standardize': standardize, 'fit_n': len(x),
            'support_vectors': len(svm.support_vectors_),
            'support_fraction': len(svm.support_vectors_)/len(x),
            'fit_status': int(svm.fit_status_), 'n_iter': int(svm.n_iter_),
            'fit_seconds': time.monotonic()-began, 'array_replay_max_abs_error': error,
            'kernel_offdiag_median_probe': float(np.median(triangle)),
            'kernel_offdiag_zero_fraction_probe': float((triangle == 0).mean()),
            'warnings': [str(w.message) for w in caught]}
    return model, meta


def macro_auc(id_score, aux_score, names):
    return float(np.mean([roc_auc_score(
        np.r_[np.ones(len(id_score)), np.zeros((names == name).sum())],
        np.r_[id_score, aux_score[names == name]]) for name in sorted(set(names))]))


def choose_candidate(records):
    valid = [r for r in records if r.get('status') == 'valid' and np.isfinite(r['macro_auroc'])]
    if not valid:
        raise RuntimeError('No numerically valid OCSVM candidates')
    best = max(r['macro_auroc'] for r in valid)
    return min((r for r in valid if best-r['macro_auroc'] <= 1e-12), key=lambda r: (r['nu'], r['gamma']))


def train_domain(inputs, root, token, extractor, progress):
    out = root / 'm14'
    out.mkdir(exist_ok=True)
    large = extractor.get('train_bank', inputs.large)
    calibration = extractor.get('calibration_id', inputs.rows['calibration_id'])
    aux = extractor.get('aux_dev', inputs.aux_dev)
    small = large['features'][inputs.small_indices]
    selection_path = out / 'selection.json'
    if selection_path.exists():
        selection = read_json(selection_path)
        if selection['token'] != token:
            raise RuntimeError('M14 selection provenance mismatch')
    else:
        # Real-development technical pilot; no test/threshold role is read here.
        pilot_rows = deterministic_limit(inputs.rows['train_id'], 50, BANK_NS)
        index = {r['relative_path']: i for i, r in enumerate(inputs.large)}
        pilot = large['features'][[index[r['relative_path']] for r in pilot_rows]]
        _, pilot_meta = fit_model(pilot, .05, 1/64., True, progress, 'm14_smoke_fit')
        write_json(out / 'smoke.json', pilot_meta)
        records = []
        for i, (nu, gamma) in enumerate(GRID, 1):
            path = out / f'candidate_{i:02d}.json'
            if path.exists():
                record = read_json(path)
                if record['token'] != token or record['nu'] != nu or record['gamma'] != gamma:
                    raise RuntimeError('Candidate provenance mismatch')
            else:
                progress.update('m14_candidate', candidate=i, candidates=len(GRID), nu=nu, gamma=gamma)
                model, meta = fit_model(small, nu, gamma, True, progress, f'm14_fit_candidate_{i:02d}')
                a = rbf_decision(model, calibration['features'], progress=progress, description=f'm14_dev_id_{i:02d}')
                b = rbf_decision(model, aux['features'], progress=progress, description=f'm14_dev_aux_{i:02d}')
                record = {'token': token, 'candidate': i, 'status': 'valid', **meta,
                          'macro_auroc': macro_auc(a, b, aux['names']),
                          'id_native_acceptance': float((a > 0).mean()),
                          'aux_native_rejection': float((b <= 0).mean())}
                freeze_json(path, record)
            records.append(record)
        selected = choose_candidate(records)
        selection = {'token': token, 'selection_role': 'Calibration-ID + balanced Train-OOD subset',
                     'rule': 'max macro AUROC; ties within 1e-12: lower nu then gamma',
                     'records': records, 'selected': selected}
        freeze_json(selection_path, selection)
    for name, nu, gamma, standardize in (
        ('m14_formula', .5, 2048., False),
        ('m14_dev', selection['selected']['nu'], selection['selected']['gamma'], True)):
        path = out / f'{name}.npz'
        if path.exists():
            model = load_npz(path)
            if json.loads(str(model['metadata']))['token'] != token:
                raise RuntimeError('Final OCSVM provenance mismatch')
            continue
        model, meta = fit_model(large['features'], nu, gamma, standardize, progress, f'm14_final_fit_{name}')
        save_npz(path, {**model, 'metadata': np.array(json.dumps({'token': token, 'name': name, **meta}))})
        write_json(out / f'{name}_fit.json', meta)


def score_domain(arrays, root, progress):
    scores = {'resnet_msp': msp_score(arrays['logits']),
              'resnet_energy': energy_known_score(arrays['logits'])}
    for name in ('m14_formula', 'm14_dev'):
        scores[name] = rbf_decision(load_npz(root / 'm14' / f'{name}.npz'), arrays['features'],
                                  progress=progress, description=f'{name}_predict')
    return scores


def threshold_domain(inputs, root, token, extractor, progress):
    out = root / 'm14'
    path = out / 'thresholds.json'
    if path.exists():
        value = read_json(path)
        if value['token'] != token:
            raise RuntimeError('M14 threshold provenance mismatch')
        for name, expected in value['models'].items():
            if sha(out / name) != expected:
                raise RuntimeError('OCSVM changed after thresholding')
        load_npz(out / 'threshold_scores.npz', value['threshold_scores_sha256'])
        return
    arrays = extractor.get('threshold_id', inputs.rows['threshold_id'])
    scores = score_domain(arrays, root, progress)
    cuts = {n: id_threshold(s, .95) for n, s in scores.items()}
    save_npz(out / 'threshold_scores.npz', {**row_arrays(inputs.rows['threshold_id']),
                                         **scores, 'prediction': arrays['logits'].argmax(1)})
    freeze_json(path, {'token': token, 'thresholds': cuts,
        'threshold_scores_sha256': sha(out / 'threshold_scores.npz'),
        'models': {f'{n}.npz': sha(out / f'{n}.npz') for n in ('m14_formula', 'm14_dev')},
        'acceptance': {n: float((s >= cuts[n]).mean()) for n, s in scores.items()}})
