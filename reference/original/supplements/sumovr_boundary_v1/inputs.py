"""Allowlisted development inputs; never open Threshold-ID/Test image or cache."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT / 'supplements/oe_m14_v2'))
from common import sha, digest, read_json, load_torch, load_npz, validate_cache, verify_sha
from mineral_ftof.data import read_manifest
from method import fold_labels, calibration_partition

PARENT = PROJECT / 'results/sumovr_confirmation_v1/cf0a90d8312a2f76'
ALLOWED = ('train_id', 'train_aux', 'calibration_id')


class Inputs:
    def __init__(self, seed=3407):
        if seed not in (3407, 2027):
            raise ValueError('Only existing ID-only teacher seeds are supported')
        self.seed = seed
        parent = read_json(PARENT / 'protocol.json')
        if digest(parent)[:16] != PARENT.name:
            raise RuntimeError('Parent protocol hash mismatch')
        for filename, expected in parent['source_hashes'].items():
            if sha(PROJECT / filename) != expected:
                raise RuntimeError(f'Locked core source changed: {filename}')
        manifest = PROJECT / 'manifests/v23_final/fold1.csv'
        if sha(manifest) != parent['data_audit']['manifest_hashes']['v23']:
            raise RuntimeError('Manifest changed')
        # Manifest metadata contains test rows, but none are retained or scored.
        all_rows = read_manifest(manifest)
        self.rows = {role: [r for r in all_rows if r['role'] == role] for role in ALLOWED}
        del all_rows
        if {r: len(v) for r, v in self.rows.items()} != dict(train_id=90770, train_aux=21489, calibration_id=5698):
            raise RuntimeError('Unexpected development counts')
        self.classes = parent['data_audit']['classes']
        self.counts = dict(Counter(r['label'] for r in self.rows['train_id']))
        if self.counts != parent['data_audit']['train_counts_full']:
            raise RuntimeError('Train counts changed')
        for role, rows in self.rows.items():
            prefix = 'Train_OOD/' if role == 'train_aux' else 'ID/'
            if any(not r['relative_path'].startswith(prefix) or '..' in Path(r['relative_path']).parts for r in rows):
                raise RuntimeError('Invalid development path')
            if role != 'train_aux' and any(self.classes[r['label_idx']] != r['label'] for r in rows):
                raise RuntimeError('Label mapping mismatch')
        if set(self.classes) & {r['label'] for r in self.rows['train_aux']}:
            raise RuntimeError('ID/aux class overlap')
        self.home = PARENT / f'seed{seed}'
        teacher = self.home / 'teacher_complete.pt'
        self.ck = load_torch(teacher)
        cfg = self.ck['config']
        if (cfg['oe_epochs'] != 0 or cfg['seed'] != seed or self.ck['classes'] != self.classes
                or self.ck['protocol_hash'] != digest(parent)):
            raise RuntimeError('Teacher is not the pinned ID-only model')
        self.hashes = {str(manifest): sha(manifest), str(teacher): verify_sha(teacher),
                       str(PARENT / 'protocol.json'): sha(PARENT / 'protocol.json')}
        for role in ('train_id', 'train_aux'):
            path = self.cache_path(role)
            self.hashes[str(path)] = verify_sha(path)
        base = PROJECT / 'weights/dinov2_vitb14_pretrain.pth'
        if sha(base) != parent['data_audit']['base_weight_sha256']:
            raise RuntimeError('Backbone weight changed')
        self.hashes[str(base)] = sha(base)
        inventory = []
        for r in self.rows['calibration_id']:
            stat = (PROJECT.parent / 'dataset_v23' / r['relative_path']).stat()
            if stat.st_size != r['bytes']:
                raise RuntimeError('Calibration image changed size')
            inventory.append((r['relative_path'], stat.st_size, stat.st_mtime_ns))
        self.cal_inventory = digest(inventory)
        self.heldout = fold_labels(Counter(r['label'] for r in self.rows['train_aux']))
        self.cal_fit = calibration_partition(self.rows['calibration_id'])

    def cache_path(self, role):
        if role not in ('train_id', 'train_aux'):
            raise ValueError('Parent cache access denied: ' + role)
        return self.home / 'cache/train_full' / (role + '.npz')

    def cache(self, role):
        path = self.cache_path(role)
        return validate_cache(load_npz(path, self.hashes[str(path)]), self.rows[role], 768)


def subset(arrays, mask):
    return {key: value[mask] for key, value in arrays.items()}


def smoke_indices(names, count=4):
    names = np.asarray(names)
    return np.sort(np.concatenate([np.flatnonzero(names == c)[:count] for c in np.unique(names)]))
