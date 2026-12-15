"""P2-B: development-only mineral-domain comparison, pinned ResNet and P2-A."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'supplements/submission_baselines_v1'))
from p2_inputs import BaselineInputs, SEEDS, FOLDS, ROLES, P1
from common import (sha, digest, read_json, load_npz, row_arrays, load_torch,
                    validate_cache, verify_sha)
from run_xmix import safe_child, verify_artifacts
from domain import LAYER, image_inventory
from mineral_ftof.data import deterministic_limit

P2A = PROJECT / 'results/submission_baselines_dev_v1/a1d9ff6c95e5145c'
OLD = PROJECT / 'results/oe_m14_v2/64c5e4594c6aedc9'
RESNET = PROJECT / 'results/minerals14_repro/resnet50_minerals14_seed2026.pt'
RESNET_SHA = '9090d4714090023f1a4d5c765bfd43c84e05b8bfdca58573aab4270b9483cea9'
PDF = PROJECT.parent / 'MVA-Energy/references/minerals-14-00627.pdf'
DATA_ROOT = PROJECT.parent / 'dataset_v23'
BANK_NS = 'oe-m14-v2-nested-bank:fold1'
INNER_NS = 'p2b-id-inner-v1:'
ALLOWED = ('train_bank', 'calibration_id', 'train_aux')
OLD_CACHE_SHA = {
    'train_bank': '4bdeea2ce7f0932176ddf350fc3b2389d8b2bd600d21519c56f89fef43e46978',
    'calibration_id': 'ce83025e06315457ffc12f2526619712678649e475d7cdb51ffcab14e3c61018',
}


def inner_split(rows):
    """Metadata-only 4/5 vs 1/5 split, globally consistent by filename group."""
    if not rows or any(r['role'] != 'train_id' for r in rows):
        raise ValueError('Nested ID selection must use Train-ID bank only')
    fit = np.array([int(hashlib.sha256((INNER_NS + r['source_group']).encode()).hexdigest(), 16)
                    % 5 != 0 for r in rows])
    if not fit.any() or fit.all():
        raise RuntimeError('Empty nested fit or validation partition')
    before = {r['source_group'] for r, f in zip(rows, fit) if f}
    after = {r['source_group'] for r, f in zip(rows, fit) if not f}
    if before & after:
        raise RuntimeError('Nested filename-group overlap')
    return fit


def allowed_rows(role, rows):
    if role not in ALLOWED or not rows:
        raise ValueError('Forbidden or empty ResNet feature role')
    original = 'train_id' if role == 'train_bank' else role
    prefix = 'Train_OOD/' if role == 'train_aux' else 'ID/'
    if any(r['role'] != original or not r['relative_path'].startswith(prefix)
           or '..' in Path(r['relative_path']).parts for r in rows):
        raise RuntimeError('Image request outside development allowlist')
    if len({r['relative_path'] for r in rows}) != len(rows):
        raise RuntimeError('Duplicated development paths')
    return rows


class DomainInputs:
    def __init__(self, smoke=False):
        self.baselines = BaselineInputs()
        self.base = self.baselines.by_seed[2027].base
        self.classes, self.counts, self.heldouts = (self.baselines.classes,
            self.baselines.counts, self.baselines.heldouts)
        self.locked_sources = dict(self.baselines.locked_sources)
        self.origin_hashes = dict(self.baselines.origin_hashes)
        p, c = read_json(P2A / 'protocol.json'), read_json(P2A / 'COMPLETE.json')
        if (digest(p)[:16] != P2A.name or p['smoke'] or p['teacher_seeds'] != list(SEEDS)
                or p['holdouts'] != self.heldouts or c['status'] != 'p2a_two_seed_development_complete'
                or c['final_test_read'] or c['backbone_trained']):
            raise RuntimeError('Expected pinned complete P2-A development evidence')
        verify_artifacts(P2A, c)
        self.p2a_complete = c
        for rel, expected in {**p['ancestor_sources'], **p['sources']}.items():
            if sha(safe_child(PROJECT, rel)) != expected:
                raise RuntimeError('P2-A source changed: ' + rel)
            self.locked_sources[rel] = expected
        for name in ('protocol.json', 'COMPLETE.json'):
            self.origin_hashes[str(P2A / name)] = sha(P2A / name)
        if sha(RESNET) != RESNET_SHA:
            raise RuntimeError('ResNet checkpoint changed')
        import torch
        self.ck = torch.load(RESNET, map_location='cpu', weights_only=True)
        cfg = self.ck['config']
        manifest_hash = sha(PROJECT / 'manifests/v23_final/fold1.csv')
        if (cfg['seed'] != 2026 or not cfg['id_only'] or cfg['classes'] != self.classes
                or cfg['train_images'] != 90770 or cfg['epochs'] != 15
                or cfg['manifest_sha256'] != manifest_hash
                or self.ck['model']['fc.weight'].shape != (36, 2048)):
            raise RuntimeError('Wrong ResNet ID-only dataset/classes/training identity')
        self.origin_hashes[str(RESNET)] = RESNET_SHA
        self.origin_hashes[str(PDF)] = sha(PDF)
        self.old_protocol = read_json(OLD / 'protocol.json')
        if (digest(self.old_protocol)[:16] != OLD.name
                or self.old_protocol['manifest_hashes']['v23'] != manifest_hash
                or self.old_protocol['classes'] != self.classes
                or self.old_protocol['input_hashes'].get(str(RESNET)) != RESNET_SHA
                or self.old_protocol['m14']['layer'] != LAYER):
            raise RuntimeError('Legacy allowed cache lineage differs')
        self.origin_hashes[str(OLD / 'protocol.json')] = sha(OLD / 'protocol.json')
        for rel, expected in self.old_protocol['source_hashes'].items():
            if sha(safe_child(PROJECT, rel)) != expected:
                raise RuntimeError('Legacy cache producer changed: ' + rel)
            self.locked_sources[rel] = expected
        # Only these two development cache files, never legacy test caches/models/metrics.
        for role, expected in OLD_CACHE_SHA.items():
            path = OLD / 'm14/cache' / (role + '.npz')
            verify_sha(path, expected)
            self.origin_hashes[str(path)] = expected
        self.large_rows = deterministic_limit(self.base.rows['train_id'], 500, BANK_NS)
        self.bank_rows = deterministic_limit(self.base.rows['train_id'], 8 if smoke else 200, BANK_NS)
        self.rows = dict(train_bank=self.bank_rows,
                        calibration_id=self.base.rows['calibration_id'],
                        train_aux=self.base.rows['train_aux'])
        if (len(self.large_rows) != 17753 or len(self.bank_rows) != (288 if smoke else 7200)):
            raise RuntimeError('Unexpected fixed per-class fitting bank size')
        if smoke:
            cal = self.rows['calibration_id']
            ix = []
            for f in (False, True):
                for name in self.classes:
                    eligible = [i for i, r in enumerate(cal) if r['label'] == name and self.base.cal_fit[i] == f]
                    ix.extend(eligible[:2])
            self.rows['calibration_id'] = [cal[i] for i in sorted(ix)]
            self.rows['train_aux'] = deterministic_limit(self.rows['train_aux'], 4, 'p2b-aux-technical-v1')
        for role, rr in self.rows.items():
            allowed_rows(role, rr)
        self.inner_fit = inner_split(self.bank_rows)
        full_part = inner_split(deterministic_limit(self.base.rows['train_id'], 200, BANK_NS))
        if not smoke and (int(full_part.sum()), int((~full_part).sum())) != (5756, 1444):
            raise RuntimeError('Nested metadata split changed')
        self.split_audit = dict(bank_rows=len(self.bank_rows), cap_per_ID_class=8 if smoke else 200,
            fit_rows=int(self.inner_fit.sum()), validation_rows=int((~self.inner_fit).sum()),
            filename_group_overlap=0, split_rule='SHA256(INNER_NS + source_group) mod5; fit !=0',
            namespace=INNER_NS, fit_class_counts=dict(Counter(r['label'] for r, f in zip(self.bank_rows, self.inner_fit) if f)),
            validation_class_counts=dict(Counter(r['label'] for r, f in zip(self.bank_rows, self.inner_fit) if not f)),
            warning='Filename groups are not certified specimen identities; cross-species numeric IDs can collide.')
        # Existing pinned image SHA inventories, not test arrays or images.
        hashes = self.baselines.by_seed[2027].old_image_hashes()
        self.expected_hashes = {role: {r['relative_path']: str(h) for r, h in
            zip(self.base.rows[role], hashes[role])} for role in ('train_id', 'train_aux', 'calibration_id')}
        self.old_cache_inventories = {role: image_inventory(
            self.large_rows if role == 'train_bank' else self.base.rows['calibration_id'], DATA_ROOT)
            for role in OLD_CACHE_SHA}
        self.new_aux_inventory = image_inventory(self.rows['train_aux'], DATA_ROOT)

    def verify_unchanged(self):
        self.baselines.verify_unchanged()
        verify_artifacts(P2A, self.p2a_complete)
        for path, expected in self.origin_hashes.items():
            if sha(path) != expected:
                raise RuntimeError('Pinned P2-B input changed: ' + path)
        for rel, expected in self.locked_sources.items():
            if sha(PROJECT / rel) != expected:
                raise RuntimeError('Pinned ancestor changed: ' + rel)
        if image_inventory(self.rows['train_aux'], DATA_ROOT) != self.new_aux_inventory:
            raise RuntimeError('Auxiliary image inventory changed during execution')

    def inherited(self, role):
        if role not in OLD_CACHE_SHA:
            raise ValueError('Legacy cache role forbidden')
        q = load_npz(OLD / 'm14/cache' / (role + '.npz'), OLD_CACHE_SHA[role])
        meta = __import__('json').loads(str(q.pop('metadata')))
        expected = dict(token=digest(self.old_protocol), role=role, layer=LAYER,
            aggregation='mean(abs(raw_conv_output))', inventory=self.old_cache_inventories[role])
        if meta != expected:
            raise RuntimeError('Inherited mean-abs feature identity changed')
        full = self.large_rows if role == 'train_bank' else self.base.rows['calibration_id']
        validate_cache(q, full, 64)
        if q['logits'].shape != (len(full), 36) or not np.isfinite(q['logits']).all():
            raise RuntimeError('Invalid inherited ResNet logits')
        lookup = {str(p): i for i, p in enumerate(q['paths'])}
        ix = np.array([lookup[r['relative_path']] for r in self.rows[role]])
        return {k: v[ix] for k, v in q.items()}

    def fold_roles(self, fold, features):
        if fold not in FOLDS or set(features) != set(ALLOWED):
            raise ValueError('Unexpected domain feature scope')
        cal = features['calibration_id']
        flags = {r['relative_path']: bool(f) for r, f in zip(self.base.rows['calibration_id'], self.base.cal_fit)}
        fit = np.array([flags[str(p)] for p in cal['paths']])
        aux = features['train_aux']
        held = np.isin(aux['names'], self.heldouts[FOLDS.index(fold)])
        arrays = dict(dev_threshold={k: v[fit] for k, v in cal.items()},
                      dev_id={k: v[~fit] for k, v in cal.items()},
                      dev_ood={k: v[held] for k, v in aux.items()})
        train_aux = {k: v[~held] for k, v in aux.items()}
        if set(train_aux['names']) & set(arrays['dev_ood']['names']):
            raise RuntimeError('Heldout mineral used for OCSVM selection')
        lookup = {r['relative_path']: r for rr in self.rows.values() for r in rr}
        records = {r: [lookup[str(p)] for p in a['paths']] for r, a in arrays.items()}
        return train_aux, arrays, records
