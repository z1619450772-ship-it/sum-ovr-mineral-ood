"""Two selected weight candidates on the already-disclosed extra development folds."""
from pathlib import Path
import csv
import sys

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/weight_confirmation_dev_v1'
sys.path.insert(0, str(PROJECT / 'supplements/experiment_closure_v1'))
from closure_spec import Arm, SEEDS, HEAD_SEED, EVAL_ROLES, METRICS, EXPECTED_PAIRS
from weight_spec import digest, sha, read_json, inside, metric_parity
from weight_spec import verify_output as verify_locked_output

FOLDS = ('fold4', 'fold5')
CENTER = Arm('ovr_abs020_uni050', 'ovr', .2, .5)
CANDIDATES = (Arm('ovr_abs020_uni100', 'ovr', .2, 1.),
              Arm('ovr_abs040_uni050', 'ovr', .4, .5))
ARMS = (CENTER, *CANDIDATES)
CLOSURE = PROJECT / 'results/experiment_closure_dev_v1/8dc20e57117315c1'
WEIGHTS = PROJECT / 'results/weight_sensitivity_dev_v1/aaf53d1231f9cab8'
PARENT_LOCKS = {
    CLOSURE: 'a5cc70b7d23ff504311836a92dc7069d211aee7f8c210f0c0295d51510bf4ab4',
    WEIGHTS: '1906325aa1d6840f1e828777a5dc40c19e0e84e9161bee815870b462d5f72b34',
}


def configuration(mode):
    if mode not in ('full', 'smoke', 'replay'):
        raise ValueError('Unknown result mode')
    seeds = (2027,) if mode == 'smoke' else SEEDS
    arms = (CENTER,) if mode == 'replay' else ARMS
    return dict(seeds=list(seeds), folds=list(FOLDS),
                epochs=2 if mode == 'smoke' else 50,
                batch_size=32 if mode == 'smoke' else 256,
                new_heads=0 if mode == 'replay' else len(seeds) * len(FOLDS) * len(CANDIDATES),
                replay_heads=len(seeds) * len(FOLDS), rows=len(seeds) * len(FOLDS) * len(arms))


def allowed_rows(mode):
    cfg = configuration(mode)
    arms = (CENTER,) if mode == 'replay' else ARMS
    return {(seed, fold, arm.name, 'ovr') for seed in cfg['seeds'] for fold in FOLDS for arm in arms}


def validate_rows(rows, mode):
    actual = [(int(r['teacher_seed']), r['fold'], r['method'], r['score']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != allowed_rows(mode):
        raise RuntimeError('Missing, duplicated or forbidden matrix cell')


def center_files(seed, fold):
    if seed not in SEEDS or fold not in FOLDS:
        raise ValueError('Only the two fixed extra development folds are allowed')
    folder = CLOSURE / f'seed{seed}' / fold / 'equal_uniform'
    return folder / 'epoch_50.pt', folder / 'ovr/metrics.json'


def validate_center(ck, seed, fold, initial_hash, parent_hash):
    from weight_method import check_history
    expected = dict(run_hash=parent_hash, teacher_seed=seed, fold=fold, method='equal_uniform',
                    family='ovr', feature_route='equal', absolute_weight=.2, uniform_weight=.5,
                    initial_sha256=initial_hash, head_seed=HEAD_SEED, batch_size=256, epochs=50)
    if ck.get('identity') != expected or ck.get('epoch') != 50:
        raise RuntimeError('Historical extra-fold center identity mismatch')
    check_history(ck['history'], None, 50)


def center_parity(actual, expected):
    deltas = metric_parity(actual, expected)
    for key in ('accepted_id_error', 'id_macro_correct_accepted'):
        deltas[key] = float(actual[key]) - float(expected[key])
    for key in ('acceptance', 'correct_and_accepted'):
        deltas['tail_' + key] = (float(actual['id_groups_macro']['tail'][key])
                                - float(expected['id_groups_macro']['tail'][key]))
    if any(abs(v) > 1e-9 for v in deltas.values()):
        raise RuntimeError('Historical ID/tail metric changed')
    return deltas


def guard_data(data, arrays, fold):
    from weight_spec import guard_roles
    guard_roles(data, arrays)
    if fold not in FOLDS:
        raise ValueError('Unregistered fold')
    names = lambda a: set(map(str, a['names']))
    id_names, aux_names, ood_names = names(data['train_id']), names(data['train_aux']), names(arrays['dev_ood'])
    if (len(id_names) != 36 or len(aux_names) != 8
            or ood_names != set(EXPECTED_PAIRS[int(fold[-1]) - 1])
            or id_names & (aux_names | ood_names)):
        raise RuntimeError('Changed class coverage or ID/auxiliary label overlap')


def verify_parents():
    from closure_spec import verify_output as verify_closure
    refs = {}
    for root, fn in ((CLOSURE, verify_closure), (WEIGHTS, verify_locked_output)):
        if sha(root / 'COMPLETE.json') != PARENT_LOCKS[root]:
            raise RuntimeError('Pinned parent completion changed: ' + str(root))
        complete = fn(root)
        if complete.get('mode') != 'full':
            raise RuntimeError('Full completed parents are required')
        for name in ('protocol.json', 'COMPLETE.json', 'summary.csv'):
            refs[str(root / name)] = sha(root / name)
    for seed in SEEDS:
        for fold in FOLDS:
            ck, metrics = center_files(seed, fold)
            for path in (ck, ck.with_suffix('.sha256'), ck.parent / 'history.json', metrics):
                refs[str(path)] = sha(path)
    return refs


def verify_output(out):
    c = verify_locked_output(out)
    p = read_json(Path(out) / 'protocol.json')
    with (Path(out) / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    validate_rows(rows, p['mode'])
    cfg = configuration(p['mode'])
    if c.get('rows') != cfg['rows'] or c.get('new_heads') != cfg['new_heads']:
        raise RuntimeError('Completion matrix count changed')
    return c
