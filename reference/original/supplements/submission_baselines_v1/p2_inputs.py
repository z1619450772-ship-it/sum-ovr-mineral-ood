"""P2-A: pinned two-seed development features, never new image extraction."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'supplements/submission_closure_v2'))
sys.path.insert(0, str(PROJECT / 'supplements/submission_loss_seed3407_v1'))
from loss_inputs import LossInputs, CLOSURE, load_development as load_first
from second_inputs import SecondInputs, load_development as load_second, FIRST_STAGE
from second_inputs import FOLDS, ROLES, HEAD_SEED, EXPECTED_HOLDOUTS, tensor_digest
from run_second import check_paired_roles
from compact_cache import select_indices
from inputs import smoke_indices
from run_confirmation import prepare
from common import read_json, digest, sha, load_npz, load_torch
from run_xmix import safe_child, verify_artifacts

SEEDS = (2027, 3407)
P1 = {2027: FIRST_STAGE, 3407: PROJECT / 'results/submission_loss_seed3407_dev_v1/8bf23553d7e92000'}
ALLOWED = ('train_id', 'train_aux', 'calibration_id')


def control_source(seed, fold, arm):
    if seed not in SEEDS or fold not in FOLDS or arm not in ('equal_uniform', 'last_uniform'):
        raise ValueError('Non-allowlisted P1 control')
    return P1[seed] / fold / arm


def old_oe_source(fold, arm):
    if fold not in FOLDS or arm not in ('last_oe050', 'equal_oe050'):
        raise ValueError('Non-allowlisted seed2027 OE source')
    return CLOSURE / fold / arm


class BaselineInputs:
    def __init__(self):
        self.by_seed = {2027: LossInputs(), 3407: SecondInputs()}
        self.locked_sources, self.origin_hashes = {}, {}
        self.protocols, self.completes = {}, {}
        for seed, inp in self.by_seed.items():
            if (inp.base.ck['config']['seed'] != seed or inp.base.ck['config']['oe_epochs'] != 0
                    or inp.heldouts != EXPECTED_HOLDOUTS or len(inp.classes) != 36):
                raise RuntimeError('Wrong development Teacher/data identity')
            for rel, expected in inp.locked_sources.items():
                if rel in self.locked_sources and self.locked_sources[rel] != expected:
                    raise RuntimeError('Conflicting ancestor identity')
                self.locked_sources[rel] = expected
            self.origin_hashes.update(inp.origin_hashes)
            root = P1[seed]
            p, c = read_json(root / 'protocol.json'), read_json(root / 'COMPLETE.json')
            status = ('p1_first_seed_development_complete' if seed == 2027 else
                      'p1_second_seed_development_complete')
            if (digest(p)[:16] != root.name or p['smoke'] or p['teacher_seed'] != seed
                    or p['head_seed'] != HEAD_SEED or p['epochs'] != 25 or p['batch_size'] != 256
                    or p['holdouts'] != EXPECTED_HOLDOUTS or c['status'] != status
                    or c['final_test_read'] or c['backbone_trained']):
                raise RuntimeError('Invalid pinned P1 development result')
            verify_artifacts(root, c)
            for rel, expected in {**p['ancestor_sources'], **p['sources']}.items():
                if sha(safe_child(PROJECT, rel)) != expected:
                    raise RuntimeError('Locked source changed: ' + rel)
                if rel in self.locked_sources and self.locked_sources[rel] != expected:
                    raise RuntimeError('Conflicting P1 source identity')
                self.locked_sources[rel] = expected
            self.protocols[seed], self.completes[seed] = p, c
            for filename in ('protocol.json', 'COMPLETE.json'):
                self.origin_hashes[str(root / filename)] = sha(root / filename)
        a, b = self.by_seed[2027], self.by_seed[3407]
        if (a.classes != b.classes or a.counts != b.counts
                or any(a.base.rows[r] != b.base.rows[r] for r in ALLOWED)
                or not np.array_equal(a.base.cal_fit, b.base.cal_fit)):
            raise RuntimeError('Two seeds do not share the locked development protocol')
        self.classes, self.counts, self.heldouts = a.classes, a.counts, a.heldouts
        self.seed_audit = b.seed_audit

    def verify_unchanged(self):
        for inp in self.by_seed.values():
            inp.verify_unchanged()
        for path, expected in self.origin_hashes.items():
            if sha(path) != expected:
                raise RuntimeError('Pinned input changed: ' + path)
        for rel, expected in self.locked_sources.items():
            if sha(PROJECT / rel) != expected:
                raise RuntimeError('Ancestor source changed: ' + rel)
        for seed in SEEDS:
            verify_artifacts(P1[seed], self.completes[seed])


def load_development(inputs, seed, smoke, progress):
    if seed not in SEEDS:
        raise ValueError('Unexpected Teacher seed')
    inp = inputs.by_seed[seed]
    loader = load_first if seed == 2027 else load_second
    # Read complete, validated old shards; smoke selects enough Train-ID rows
    # for the fixed ViM principal dimension 512. No new feature bank is written.
    parents, views, banks, audit = loader(inp, False, progress)
    if smoke:
        selected = select_indices(inp, True)
        selected['train_id'] = smoke_indices(parents['train_id']['names'], 16)
        for role in ALLOWED:
            ix = selected[role]
            parents[role] = {k: v[ix] for k, v in parents[role].items()}
            views[role] = views[role][ix]
            pp, hh = banks[role]['paths'][ix], banks[role]['image_sha256'][ix]
            banks[role] = dict(paths=pp, image_sha256=hh,
                               lookup={str(p): i for i, p in enumerate(pp)})
            audit[role] = {**audit[role], 'rows': len(ix), 'technical_smoke_selection': True}
        if len(parents['train_id']['paths']) <= 512:
            raise RuntimeError('Smoke bank must support the unchanged ViM D=512')
    if set(parents) != set(ALLOWED):
        raise RuntimeError('Unexpected feature role')
    return parents, views, banks, audit


def prepare_fold(inputs, seed, parents, banks, fold, smoke):
    if seed not in SEEDS or fold not in FOLDS:
        raise ValueError('Unexpected fold/seed')
    inp = inputs.by_seed[seed]
    fit = {r['relative_path']: bool(v) for r, v in
           zip(inp.base.rows['calibration_id'], inp.base.cal_fit)}
    split = SimpleNamespace(base=SimpleNamespace(rows=inp.base.rows,
        cal_fit=np.array([fit[str(p)] for p in parents['calibration_id']['paths']])))
    data, arrays, rows, audit = prepare(split, parents, banks,
                                      inputs.heldouts[FOLDS.index(fold)], False)
    if not smoke:
        for teacher_seed in SEEDS:
            if read_json(P1[teacher_seed] / fold / 'data_audit.json') != audit:
                raise RuntimeError('P1/P2 fitting/evaluation audit differs')
            check_paired_roles(arrays, load_npz(
                control_source(teacher_seed, fold, 'equal_uniform') / 'dev_scores.npz'))
    return data, arrays, rows, audit


def query_pool(inputs, parents):
    """Only Calibration-ID and the union of the six metadata-held-out species."""
    names = set(sum(inputs.heldouts, []))
    aux = parents['train_aux']
    ix = np.flatnonzero(np.isin(aux['names'], sorted(names)))
    return {'calibration_id': parents['calibration_id'],
            'heldout_pool': {k: v[ix] for k, v in aux.items()}}


def fit_bank(train, role):
    if role != 'train_id':
        raise ValueError('Statistical detectors may fit Train-ID only')
    if (not {'features', 'labels', 'paths', 'names'} <= set(train)
            or any(np.asarray(train[k]).shape != (len(train['paths']),) for k in ('labels', 'paths', 'names'))
            or len(np.unique(train['paths'])) != len(train['paths'])
            or train['features'].shape != (len(train['paths']), 768)
            or not np.isfinite(train['features']).all()
            or any(not str(p).startswith('ID/') for p in train['paths'])):
        raise RuntimeError('Invalid Train-ID fitting bank')
    return train
