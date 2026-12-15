"""Second P1 seed: immutable seed3407 development features and controls."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'supplements/submission_closure_v2'))
from loss_inputs import tensor_digest
from seed_inputs import assert_distinct_teachers
from patt_inputs import PattInputs
from confirmation import third_holdout
from xmix_cache import selection
from xmix_method import mix
from common import sha, read_json, digest, load_npz, load_torch
from run_xmix import verify_artifacts, safe_child

MIX_PARENT = PROJECT / 'results/xmix_dev_v1/5711d4190350fda3'
CONFIRM_PARENT = PROJECT / 'results/equal_confirm_v1/646e498878248f56'
FIRST_STAGE = PROJECT / 'results/submission_loss_dev_v2/b7e47ef163a6b94e'
TEACHER_SEED = HEAD_SEED = 3407
FOLDS = ('fold1', 'fold2', 'fold3')
ROLES = ('dev_threshold', 'dev_id', 'dev_ood')
ALLOWED = ('train_id', 'train_aux', 'calibration_id')
EXPECTED_HOLDOUTS = [['Barite', 'Molybdenite'], ['Dolomite', 'Vesuvianite'],
                     ['Apatite', 'Zircon']]


def control_source(fold, arm):
    if fold not in FOLDS or arm not in ('last_uniform', 'equal_uniform'):
        raise ValueError('Non-allowlisted seed3407 control')
    return (MIX_PARENT / fold / arm if fold != 'fold3'
            else CONFIRM_PARENT / fold / f'headseed{HEAD_SEED}' / arm)


class SecondInputs:
    def __init__(self):
        self.patt = PattInputs()
        self.base = self.patt.base
        self.classes, self.counts = self.patt.classes, self.patt.counts
        self.origin_hashes = dict(self.patt.origin_hashes)
        self.locked_sources = {}
        self.protocols, self.completes = {}, {}
        for parent, expected_status in ((MIX_PARENT, 'dev_screen_complete'),
                                       (CONFIRM_PARENT, 'head_confirmation_complete'),
                                       (FIRST_STAGE, 'p1_first_seed_development_complete')):
            p, c = read_json(parent / 'protocol.json'), read_json(parent / 'COMPLETE.json')
            if (digest(p)[:16] != parent.name or p['smoke'] or c['status'] != expected_status
                    or c['final_test_read'] or c['backbone_trained']
                    or p['epochs'] != 25 or p['batch_size'] != 256):
                raise RuntimeError('Invalid pinned development parent: ' + str(parent))
            if parent == MIX_PARENT and p['seed'] != TEACHER_SEED:
                raise RuntimeError('Wrong multi-layer feature seed')
            if parent == CONFIRM_PARENT and (p['teacher_seed'] != TEACHER_SEED or p['audit_only']):
                raise RuntimeError('Wrong fixed-route Teacher seed')
            if parent == FIRST_STAGE and (p['teacher_seed'] != 2027 or p['head_seed'] != HEAD_SEED):
                raise RuntimeError('Wrong first-stage seed pair')
            verify_artifacts(parent, c)
            source_groups = ('source_hashes', 'parent_sources') if parent != FIRST_STAGE else (
                'sources', 'ancestor_sources')
            for group in source_groups:
                for rel, expected in p.get(group, {}).items():
                    if sha(safe_child(PROJECT, rel)) != expected:
                        raise RuntimeError('Ancestor changed: ' + rel)
                    if rel in self.locked_sources and self.locked_sources[rel] != expected:
                        raise RuntimeError('Conflicting ancestor identity')
                    self.locked_sources[rel] = expected
            for filename in ('protocol.json', 'COMPLETE.json'):
                self.origin_hashes[str(parent / filename)] = sha(parent / filename)
            self.protocols[str(parent)], self.completes[str(parent)] = p, c
        if self.base.ck['config']['seed'] != TEACHER_SEED or self.base.ck['config']['oe_epochs'] != 0:
            raise RuntimeError('Only seed3407 ID-only Teacher is allowed')
        other_path = self.base.home.parent / 'seed2027/teacher_complete.pt'
        other = load_torch(other_path)
        self.seed_audit = assert_distinct_teachers(other, self.base.ck)
        self.origin_hashes[str(other_path)] = sha(other_path)
        self.heldouts = self.base.heldout + [third_holdout(Counter(
            r['label'] for r in self.base.rows['train_aux']), self.base.heldout)]
        if (len(self.classes) != 36 or self.heldouts != EXPECTED_HOLDOUTS
                or self.protocols[str(FIRST_STAGE)]['holdouts'] != self.heldouts):
            raise RuntimeError('Dataset/holdout mapping changed')
        for fold in FOLDS:
            for arm in ('last_uniform', 'equal_uniform'):
                source = control_source(fold, arm)
                for name in ('latest.pt', 'latest.sha256', 'history.json', 'metrics.json',
                             'dev_scores.npz', 'dev_scores.sha256'):
                    if not (source / name).is_file():
                        raise RuntimeError('Missing parent control: ' + str(source / name))

    def verify_unchanged(self):
        for path, expected in self.origin_hashes.items():
            if sha(path) != expected:
                raise RuntimeError('Pinned input changed: ' + path)
        for rel, expected in self.locked_sources.items():
            if sha(PROJECT / rel) != expected:
                raise RuntimeError('Ancestor source changed: ' + rel)
        for parent, complete in self.completes.items():
            verify_artifacts(Path(parent), complete)


def validate_layer_shard(q, rows):
    n = len(rows)
    if not np.array_equal(q['paths'], np.array([r['relative_path'] for r in rows])):
        raise RuntimeError('Layer shard order mismatch')
    if (q['unit'].shape != (n, 12, 768) or q['norm'].shape != (n,)
            or q['image_sha256'].shape != (n,)
            or q['unit'].dtype != np.float32 or not np.isfinite(q['unit']).all()
            or not np.isfinite(q['norm']).all() or np.any(q['norm'] <= 0)
            or any(len(str(h)) != 64 for h in q['image_sha256'])
            or not np.allclose(np.linalg.norm(q['unit'], axis=2), 1., atol=2e-6)):
        raise RuntimeError('Invalid pinned layer shard')


def load_development(inputs, smoke, progress):
    """Stream old seed3407 CLS shards into compact in-memory equal features."""
    train, cal = inputs.patt.arrays()
    original = {**train, 'calibration_id': cal}
    selected = selection(inputs, original, smoke)
    parents, views, banks, audits = {}, {}, {}, {}
    token = digest(inputs.protocols[str(MIX_PARENT)])
    for role in ALLOWED:
        a, ix, rows = original[role], selected[role], inputs.base.rows[role]
        equal = np.empty((len(ix), 768), dtype=np.float32)
        hashes = np.empty(len(ix), dtype='<U64')
        maximum_norm_error = 0.
        for start in np.unique((ix // 512) * 512):
            start = int(start)
            stop = min(start + 512, len(rows))
            path = MIX_PARENT / 'cache' / role / f'{start:07d}.npz'
            d = read_json(path.with_suffix('.json'))
            if (d['run_hash'] != token or d['role'] != role or d['start'] != start
                    or d['stop'] != stop or d['rows_sha256'] != digest(rows[start:stop])):
                raise RuntimeError('Layer shard provenance mismatch')
            q = load_npz(path)
            validate_layer_shard(q, rows[start:stop])
            dest = np.flatnonzero((ix >= start) & (ix < stop))
            src = ix[dest] - start
            equal[dest] = mix(q['unit'][src], np.ones(12) / 12, q['norm'][src])
            hashes[dest] = q['image_sha256'][src]
            norm = np.linalg.norm(a['features'][ix[dest]], axis=1)
            err = np.max(np.abs(norm - q['norm'][src]) / q['norm'][src])
            maximum_norm_error = max(maximum_norm_error, float(err))
        if maximum_norm_error > 1e-4:
            raise RuntimeError('Wrong seed or incompatible last-layer norm')
        parents[role] = {k: v[ix] for k, v in a.items()}
        views[role] = equal
        pp = parents[role]['paths']
        banks[role] = dict(paths=pp, image_sha256=hashes,
                           lookup={str(p): i for i, p in enumerate(pp)})
        audits[role] = dict(rows=len(ix), source=str(MIX_PARENT / 'cache' / role),
                           teacher_seed=TEACHER_SEED, max_last_norm_relative_error=maximum_norm_error,
                           no_image_io=True, no_new_disk_cache=True, full_12_layer_bank_retained=False)
        progress.update('reuse_seed3407_layer_shards', role=role, rows=len(ix),
                        teacher_seed=TEACHER_SEED, no_new_features=True)
    return parents, views, banks, audits
