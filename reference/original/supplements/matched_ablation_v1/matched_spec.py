"""Fixed 0.2/1.0, five-fold matched controls; development only."""
from pathlib import Path
import csv
import sys

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/matched_ablation_dev_v1'
sys.path.insert(0, str(PROJECT / 'supplements/weight_confirmation_v1'))
from confirmation_spec import (CLOSURE, WEIGHTS, verify_parents as verify_previous,
    verify_output as verify_confirmation, center_parity)
from closure_spec import Arm, SEEDS, HEAD_SEED, EVAL_ROLES, EXPECTED_PAIRS, STANDARD_FOLDS
from weight_spec import (BUDGET, METRICS, sha, digest, read_json, inside, guard_roles,
                        verify_output as verify_locked_output)

CONFIRMATION = PROJECT / 'results/weight_confirmation_dev_v1/ea61edd823a2d5eb'
CONFIRMATION_COMPLETE = '0b2a189611813f365591e13e67872ffaffde1f11baa0e46ddf9b4ee9bfc84983'
FOLDS = tuple(f'fold{i}' for i in range(1, 6))
MAIN = Arm('equal_complete_uni100', 'ovr', .2, 1.)
ARMS = (MAIN, Arm('equal_idonly', 'ovr', 0., 0.), Arm('equal_sum', 'ovr', .2, 0.),
        Arm('equal_uniform_only_uni100', 'ovr', 0., 1.),
        Arm('last_sum', 'ovr', .2, 0., route='last'),
        Arm('last_complete_uni100', 'ovr', .2, 1., route='last'),
        Arm('equal_oe_uni100', 'oe', 0., 1.))
BY_NAME = {a.name: a for a in ARMS}


def reference(seed, fold, arm):
    if seed not in SEEDS or fold not in FOLDS or arm not in ARMS:
        raise ValueError('Non-allowlisted reference request')
    extra = fold not in STANDARD_FOLDS
    source_fold, root, name = fold, None, None
    if arm == MAIN:
        root, name = (CONFIRMATION if extra else WEIGHTS), 'ovr_abs020_uni100'
    elif arm.name == 'equal_idonly':
        root, name, source_fold = BUDGET, 'equal_idonly', 'fold1' if extra else fold
    elif arm.name == 'equal_sum':
        root, name = CLOSURE, 'equal_sum'
        if not extra:
            root = BUDGET
    elif arm.name == 'last_sum' and not extra:
        root, name = CLOSURE, 'last_sum'
    elif arm.family == 'oe' and not extra:
        root, name = WEIGHTS, 'oe_uni100'
    if root is None:
        return None
    folder = root / f'seed{seed}' / source_fold / name
    metrics = {s: folder / ('epoch_50/metrics.json' if root == BUDGET else f'{s}/metrics.json')
               for s in arm.scores}
    return dict(root=root, checkpoint=folder / 'epoch_50.pt', folder=folder,
                packed=folder / ('epoch_50/dev_scores.npz' if root == BUDGET else 'dev_scores.npz'),
                source_fold=source_fold, source_method=name, route=arm.route,
                metrics=metrics, idonly_transfer=source_fold != fold)


def configuration(mode):
    if mode not in ('full', 'smoke', 'replay'):
        raise ValueError('Unknown mode')
    seeds = [2027] if mode == 'smoke' else list(SEEDS)
    folds = ['fold1', 'fold4'] if mode == 'smoke' else list(FOLDS)
    new = replay = scores = 0
    for seed in seeds:
        for fold in folds:
            for arm in ARMS:
                old = reference(seed, fold, arm)
                if mode == 'replay' and old is None:
                    continue
                new += old is None
                replay += old is not None
                scores += len(arm.scores)
    return dict(seeds=seeds, folds=folds, epochs=2 if mode == 'smoke' else 50,
                batch_size=32 if mode == 'smoke' else 256,
                new_heads=new, replay_conditions=replay, rows=scores)


def active_arms(seed, fold, mode):
    return tuple(a for a in ARMS if mode != 'replay' or reference(seed, fold, a) is not None)


def validate_rows(rows, mode):
    cfg = configuration(mode)
    expected = {(s, f, a.name, k) for s in cfg['seeds'] for f in cfg['folds']
                for a in active_arms(s, f, mode) for k in a.scores}
    actual = [(int(r['teacher_seed']), r['fold'], r['method'], r['score']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError('Missing, duplicated or forbidden matrix cell')


def guard_data(data, arrays, fold):
    guard_roles(data, arrays)
    if fold not in FOLDS:
        raise ValueError('Unregistered fold')
    names = lambda a: set(map(str, a['names']))
    ids, aux, ood = names(data['train_id']), names(data['train_aux']), names(arrays['dev_ood'])
    if len(ids) != 36 or len(aux) != 8 or ood != set(EXPECTED_PAIRS[int(fold[-1])-1]) or ids & (aux | ood):
        raise RuntimeError('Changed labels or forbidden overlap')


def validate_checkpoint(ck, ref, arm, seed, initial_hash):
    from weight_method import check_history
    if ck.get('epoch') != 50:
        raise RuntimeError('Reference is not a completed 50-epoch head')
    expected = dict(teacher_seed=seed, head_seed=HEAD_SEED, fold=ref['source_fold'], batch_size=256)
    if ref['root'] == BUDGET:
        expected.update(arm=ref['source_method'], run_hash=digest(read_json(BUDGET / 'protocol.json')))
        if any(ck.get(k) != v for k, v in expected.items()):
            raise RuntimeError('Legacy budget-head identity changed')
        if arm.name == 'equal_idonly' and ck.get('auxiliary_exposure') is not False:
            raise RuntimeError('Transferred ID-only model must have no auxiliary exposure')
    else:
        expected.update(method=ref['source_method'], family=arm.family, absolute_weight=arm.absolute,
                        uniform_weight=arm.uniform, epochs=50, initial_sha256=initial_hash,
                        run_hash=digest(read_json(ref['root'] / 'protocol.json')))
        ident = ck.get('identity', {})
        if any(ident.get(k) != v for k, v in expected.items()) or ident.get('feature_route', 'equal') != arm.route:
            raise RuntimeError('Reference checkpoint identity changed')
    check_history(ck['history'], None, 50)


def id_stream_parity(history, expected):
    from weight_method import check_history
    check_history(history, None, 50)
    check_history(expected, None, 50)
    if any(a[k] != b[k] for a, b in zip(history, expected)
           for k in ('id_order_sha256', 'optimizer_steps')):
        raise RuntimeError('ID-only transfer has a different ID training stream')


def load_reference_pack(path, expected_sha):
    """Legacy budget NPZ has no sidecar: use the explicit preflight-pinned SHA."""
    import numpy as np
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or sha(path) != expected_sha:
        raise RuntimeError('Pinned reference score pack changed')
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def verify_parents():
    refs = verify_previous()
    if sha(CONFIRMATION / 'COMPLETE.json') != CONFIRMATION_COMPLETE:
        raise RuntimeError('Selected-weight confirmation parent changed')
    verify_confirmation(CONFIRMATION)
    for name in ('protocol.json', 'COMPLETE.json', 'summary.csv'):
        refs[str(CONFIRMATION / name)] = sha(CONFIRMATION / name)
    for seed in SEEDS:
        for fold in FOLDS:
            for arm in ARMS:
                ref = reference(seed, fold, arm)
                if ref is None:
                    continue
                ck = ref['checkpoint']
                for path in (ck, ck.with_suffix('.sha256'), ref['folder'] / 'history.json',
                             ref['packed'], *ref['metrics'].values()):
                    refs[str(path)] = sha(path)
    return refs


def verify_output(out):
    c = verify_locked_output(out)
    p = read_json(Path(out) / 'protocol.json')
    with (Path(out) / 'summary.csv').open() as f:
        validate_rows(list(csv.DictReader(f)), p['mode'])
    cfg = configuration(p['mode'])
    if c.get('new_heads') != cfg['new_heads'] or c.get('rows') != cfg['rows']:
        raise RuntimeError('Completion counts changed')
    return c
