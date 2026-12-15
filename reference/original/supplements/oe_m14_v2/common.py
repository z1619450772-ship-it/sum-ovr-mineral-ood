"""I/O, provenance and progress for the isolated OE/M14 supplement."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch

from mineral_ftof.data import read_manifest, deterministic_limit

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PARENT = PROJECT / 'results/sumovr_confirmation_v1/cf0a90d8312a2f76'
RESNET = PROJECT / 'results/minerals14_repro/resnet50_minerals14_seed2026.pt'
RESNET_SHA = '9090d4714090023f1a4d5c765bfd43c84e05b8bfdca58573aab4270b9483cea9'
SEEDS = (3407, 2027)
HEADS = (('ce_000', 0.), ('oe_050', .5), ('oe_020', .2), ('oe_100', 1.))
TEST_ROLES = ('test_id', 'ood_v23', 'ood_v24')
ROLES = ('threshold_id',) + TEST_ROLES
BANK_NS = 'oe-m14-v2-nested-bank:fold1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f'Refusing to overwrite frozen data: {path}')
    else:
        write_json(path, value)


def mark_sha(path):
    Path(path).with_suffix('.sha256').write_text(sha(path) + '\n')


def verify_sha(path, expected=None):
    path = Path(path)
    declared = path.with_suffix('.sha256').read_text().strip()
    if expected is not None and declared != expected:
        raise RuntimeError(f'Sidecar changed: {path}')
    if len(declared) != 64 or sha(path) != declared:
        raise RuntimeError(f'Checksum failed: {path}')
    return declared


def save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    mark_sha(path)


def load_npz(path, expected=None):
    verify_sha(path, expected)
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    torch.save(value, tmp)
    os.replace(tmp, path)
    mark_sha(path)


def load_torch(path, expected=None):
    verify_sha(path, expected)
    return torch.load(path, map_location='cpu', weights_only=True)


def row_arrays(rows):
    return {'labels': np.array([r['label_idx'] for r in rows], dtype=np.int64),
            'names': np.array([r['label'] for r in rows]),
            'paths': np.array([r['relative_path'] for r in rows])}


def validate_cache(arrays, rows, dim):
    for key, expected in row_arrays(rows).items():
        if key not in arrays or not np.array_equal(arrays[key], expected):
            raise RuntimeError(f'Cache order/labels mismatch: {key}')
    x = arrays['features']
    if x.shape != (len(rows), dim) or not np.isfinite(x).all():
        raise RuntimeError('Invalid cached features')
    return arrays


def nested_banks(rows):
    small = deterministic_limit(rows, 200, BANK_NS)
    large = deterministic_limit(rows, 500, BANK_NS)
    index = {r['relative_path']: i for i, r in enumerate(large)}
    if not all(r['relative_path'] in index for r in small):
        raise RuntimeError('Developer fit bank is not nested')
    return small, large, np.array([index[r['relative_path']] for r in small], dtype=np.int64)


class Progress:
    def __init__(self, root):
        self.root = Path(root)
        self.started = time.time()
        self.lock = threading.Lock()
        self.value = {}

    def update(self, stage, **fields):
        with self.lock:
            self.value = {'status': 'running', 'pid': os.getpid(), 'stage': stage,
                          'updated_utc': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                          'elapsed_seconds': round(time.time() - self.started, 2), **fields}
            write_json(self.root / 'progress.json', self.value)
            print(json.dumps(self.value, ensure_ascii=False), flush=True)

    @contextmanager
    def heartbeat(self, stage, **fields):
        self.update(stage, **fields)
        stop = threading.Event()
        began = time.monotonic()

        def tick():
            while not stop.wait(20):
                self.update(stage, operation_elapsed_seconds=round(time.monotonic() - began, 1), **fields)

        thread = threading.Thread(target=tick, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()


class Inputs:
    """No Test arrays are opened during construction or preflight."""
    def __init__(self):
        self.parent = read_json(PARENT / 'protocol.json')
        if digest(self.parent)[:16] != PARENT.name:
            raise RuntimeError('Parent protocol token mismatch')
        for name, expected in self.parent['source_hashes'].items():
            if sha(PROJECT / name) != expected:
                raise RuntimeError(f'Locked source changed: {name}')
        self.rows = {}
        manifests = {}
        for version, folder in [('v23', 'v23_final'), ('v24', 'v24')]:
            path = PROJECT / 'manifests' / folder / 'fold1.csv'
            lock = read_json(path.parent / 'manifest_lock.json')
            expected = self.parent['data_audit']['manifest_hashes'][version]
            if sha(path) != expected or lock['folds']['fold1']['sha256'] != expected:
                raise RuntimeError(f'Manifest changed: {version}')
            manifests[version] = read_manifest(path)
        base = manifests['v23']
        if [r for r in base if r['role'] != 'ood_test'] != [r for r in manifests['v24'] if r['role'] != 'ood_test']:
            raise RuntimeError('v24 non-OOD rows differ from v23')
        for role in ('train_id', 'train_aux', 'calibration_id', 'threshold_id', 'test_id'):
            self.rows[role] = [r for r in base if r['role'] == role]
        for version in ('v23', 'v24'):
            self.rows['ood_' + version] = [r for r in manifests[version] if r['role'] == 'ood_test']
        counts = {'train_id': 90770, 'train_aux': 21489, 'calibration_id': 5698,
                  'threshold_id': 5609, 'test_id': 11492, 'ood_v23': 32579, 'ood_v24': 9051}
        if {r: len(v) for r, v in self.rows.items()} != counts:
            raise RuntimeError('Unexpected role counts')
        self.classes = self.parent['data_audit']['classes']
        self.train_counts = dict(Counter(r['label'] for r in self.rows['train_id']))
        if len(self.classes) != 36 or self.train_counts != self.parent['data_audit']['train_counts_full']:
            raise RuntimeError('Class map/count mismatch')
        for role in ('train_id', 'calibration_id', 'threshold_id', 'test_id'):
            if any(self.classes[r['label_idx']] != r['label'] for r in self.rows[role]):
                raise RuntimeError('Label index mismatch')
        expected_prefix = {r: 'ID/' for r in ('train_id', 'calibration_id', 'threshold_id', 'test_id')}
        expected_prefix.update(train_aux='Train_OOD/', ood_v23='Test_OOD/', ood_v24='V24_OOD/')
        for role, rows in self.rows.items():
            paths = [r['relative_path'] for r in rows]
            if len(set(paths)) != len(paths) or any(not p.startswith(expected_prefix[role]) or '..' in Path(p).parts for p in paths):
                raise RuntimeError(f'Invalid role/path: {role}')
        if set(self.classes) & {r['label'] for r in self.rows['train_aux']}:
            raise RuntimeError('Auxiliary and ID labels overlap')
        self.checkpoints, self.input_hashes = {}, {}
        for seed in SEEDS:
            home = PARENT / f'seed{seed}'
            if read_json(home / 'COMPLETE.json')['status'] != 'complete':
                raise RuntimeError('Incomplete parent run')
            ck = load_torch(home / 'teacher_complete.pt')
            if ck['config']['seed'] != seed or ck['classes'] != self.classes or ck['protocol_hash'] != digest(self.parent):
                raise RuntimeError('Teacher provenance mismatch')
            self.checkpoints[seed] = ck
            for name in ('teacher_complete.pt', 'head_sum_ovr.pt', 'head_hard_020.pt'):
                self.input_hashes[str(home / name)] = verify_sha(home / name)
            for role in ('train_id', 'train_aux') + ROLES:
                p = self.cache_path(seed, role)
                if not p.is_file():
                    raise RuntimeError(f'Required existing cache not found: {p}')
                # Only declaration for evaluation caches; actual verification happens at their legal stage.
                declared = p.with_suffix('.sha256').read_text().strip()
                if len(declared) != 64:
                    raise RuntimeError('Invalid cache sidecar')
                self.input_hashes[str(p)] = declared
                if role in ('train_id', 'train_aux'):
                    verify_sha(p, declared)
            self.input_hashes[str(home / 'thresholds_before_test.json')] = sha(home / 'thresholds_before_test.json')
        if sha(RESNET) != RESNET_SHA:
            raise RuntimeError('ResNet checkpoint mismatch')
        self.resnet_checkpoint = torch.load(RESNET, map_location='cpu', weights_only=True)
        config = self.resnet_checkpoint['config']
        if config['classes'] != self.classes or config['seed'] != 2026 or not config['id_only']:
            raise RuntimeError('ResNet config mismatch')
        self.input_hashes[str(RESNET)] = RESNET_SHA
        self.small, self.large, self.small_indices = nested_banks(self.rows['train_id'])
        if (len(self.small), len(self.large)) != (7200, 17753):
            raise RuntimeError('Unexpected nested bank counts')
        self.aux_dev = deterministic_limit(self.rows['train_aux'], 200, 'oe-m14-v2-aux-dev:fold1')
        if len(self.aux_dev) != 2000:
            raise RuntimeError('Unexpected auxiliary development size')

    def cache_path(self, seed, role):
        kind = 'train_full' if role in ('train_id', 'train_aux') else 'eval'
        return PARENT / f'seed{seed}' / 'cache' / kind / f'{role}.npz'

    def cache(self, seed, role, frozen=None):
        if role in TEST_ROLES:
            require_frozen(frozen)
        path = self.cache_path(seed, role)
        return validate_cache(load_npz(path, self.input_hashes[str(path)]), self.rows[role], 768)


def require_frozen(path):
    if path is None or not Path(path).is_file():
        raise RuntimeError('Test access prohibited before global model/threshold freeze')
    value = read_json(path)
    if value.get('state') != 'all_models_and_thresholds_frozen':
        raise RuntimeError('Invalid freeze gate')
    for filename, expected in value['artifacts'].items():
        if sha(Path(path).parent / filename) != expected:
            raise RuntimeError(f'Frozen artifact changed: {filename}')
    return value
