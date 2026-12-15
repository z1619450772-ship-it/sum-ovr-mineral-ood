"""Predeclared Stage-A budget comparison; never final evaluation."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/stagea_budget_dev_v1'
sys.path.append(str(PROJECT / 'scripts'))
sys.path.insert(0, str(PROJECT / 'supplements/experiment_closure_v1'))
from closure_spec import (Arm, SEEDS, HEAD_SEED, STANDARD_FOLDS, EVAL_ROLES,
                          METRICS, guard_roles, inside, digest, sha, read_json)

BUDGETS = (8, 16)
ARMS = (Arm('equal_uniform', 'ovr', .2, .5), Arm('equal_sum', 'ovr', .2, 0.),
        Arm('equal_oe050', 'oe', 0., .5), Arm('last_uniform', 'ovr', .2, .5, route='last'))
ROLES = ('train_id', 'train_aux', 'calibration_id')
SHARD = 512


def setup(mode):
    return dict(seeds=(2027,) if mode == 'smoke' else SEEDS,
        budgets=BUDGETS, actual_epochs={8: 2, 16: 3} if mode == 'smoke' else {8: 8, 16: 16},
        folds=('fold1',) if mode == 'smoke' else STANDARD_FOLDS,
        teacher_batch=8 if mode == 'smoke' else 64,
        head_batch=32 if mode == 'smoke' else 256,
        head_epochs=2 if mode == 'smoke' else 50)


def schedule_factor(step, total_steps, warmup_steps):
    import math
    if not 0 <= warmup_steps < total_steps or step < 0:
        raise ValueError('Invalid attempted-step schedule')
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.), 1.)
    return .5 * (1. + math.cos(math.pi * progress))


def epoch_seed(seed, epoch):
    return int(seed + 100003 * epoch)


def epoch_order(n, seed, epoch):
    import numpy as np
    return np.random.default_rng(epoch_seed(seed, epoch)).permutation(n)


def verify_output(out):
    out = Path(out)
    p, c = read_json(out / 'protocol.json'), read_json(out / 'COMPLETE.json')
    if digest(p)[:16] != out.name.removeprefix('smoke_') or sha(out / 'protocol.json') != c['protocol_sha256']:
        raise RuntimeError('Protocol identity changed')
    for record in (p, c):
        if record.get('final_test_read') or record.get('v24_read') or record.get('base_weights_trained'):
            raise RuntimeError('Forbidden test/base-weight training flag')
    for rel, expected in p['source_hashes'].items():
        if sha(inside(PROJECT, rel)) != expected:
            raise RuntimeError('Frozen source changed: ' + rel)
    for path, expected in p['reference_hashes'].items():
        if sha(path) != expected:
            raise RuntimeError('Read-only reference changed: ' + path)
    for rel, expected in c['artifacts'].items():
        if sha(inside(out, rel)) != expected:
            raise RuntimeError('Run artifact changed: ' + rel)
    return c
