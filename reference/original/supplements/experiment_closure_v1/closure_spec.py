"""Fixed, development-only supplement; no model selection or final-data access."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import sys

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/experiment_closure_dev_v1'
sys.path.insert(0, str(PROJECT / 'supplements/weight_sensitivity_v1'))
from weight_spec import (SEEDS, HEAD_SEED, BUDGET, OE50, METRICS, EVAL_ROLES,
                         digest, sha, read_json, inside, guard_roles, metric_parity)

STANDARD_FOLDS = ('fold1', 'fold2', 'fold3')
EXTRA_FOLDS = ('fold4', 'fold5')
COVERAGES = (.90, .925, .95, .975)
EXPECTED_PAIRS = (
    ('Barite', 'Molybdenite'), ('Dolomite', 'Vesuvianite'), ('Apatite', 'Zircon'),
    ('Muscovite', 'Titanite'), ('Rutile', 'Spinel'),
)


@dataclass(frozen=True)
class Arm:
    name: str
    family: str
    absolute: float
    uniform: float
    route: str = 'equal'
    replay: str = ''

    @property
    def scores(self):
        if self.family == 'ovr':
            return ('ovr',)
        if self.family == 'oe':
            return ('msp', 'energy')
        if self.family == 'statistical':
            return ('negative_distance',)
        raise ValueError('Unknown method family')


REPLAYS = (
    Arm('equal_uniform', 'ovr', .2, .5, replay='equal_uniform'),
    Arm('equal_sum', 'ovr', .2, 0., replay='equal_sum'),
    Arm('equal_idonly', 'ovr', 0., 0., replay='equal_idonly'),
    Arm('equal_oe050', 'oe', 0., .5, replay='equal_oe050'),
)
NEW_STANDARD = (
    Arm('equal_uniform_only', 'ovr', 0., .5),
    Arm('last_sum', 'ovr', .2, 0., route='last'),
    Arm('last_uniform', 'ovr', .2, .5, route='last'),
)
NEW_COVERAGE = (
    Arm('equal_uniform', 'ovr', .2, .5),
    Arm('equal_sum', 'ovr', .2, 0.),
    Arm('last_uniform', 'ovr', .2, .5, route='last'),
    Arm('equal_oe050', 'oe', 0., .5),
)


def all_pairs(counts):
    if len(counts) != 10 or min(counts.values()) < 1:
        raise ValueError('Exactly ten nonempty standard auxiliary labels required')
    ordered = sorted(counts, key=lambda n: (counts[n], n))
    key = lambda n: hashlib.sha256(('sumovr-boundary-v1:aux:' + n).encode()).digest()
    small, large = sorted(ordered[:5], key=key), sorted(ordered[5:], key=key)
    pairs = [tuple(sorted((small[i], large[i]))) for i in range(5)]
    if tuple(pairs) != EXPECTED_PAIRS:
        raise RuntimeError('Metadata-only five-fold ordering changed')
    return pairs


def matrix(mode):
    if mode == 'replay':
        return SEEDS, STANDARD_FOLDS, {f: REPLAYS for f in STANDARD_FOLDS}
    if mode == 'smoke':
        return (2027,), ('fold1', 'fold4'), {'fold1': NEW_STANDARD, 'fold4': NEW_COVERAGE}
    return SEEDS, STANDARD_FOLDS + EXTRA_FOLDS, {
        f: REPLAYS + NEW_STANDARD if f in STANDARD_FOLDS else NEW_COVERAGE
        for f in STANDARD_FOLDS + EXTRA_FOLDS}


def planned(mode):
    seeds, folds, arms = matrix(mode)
    new = len(seeds) * sum(sum(not a.replay for a in arms[f]) for f in folds)
    replay = len(seeds) * sum(sum(bool(a.replay) for a in arms[f]) for f in folds)
    fits = 0 if mode == 'replay' else len(seeds) * 2
    scores = len(seeds) * sum(sum(len(a.scores) for a in arms[f]) for f in folds)
    stats = 0 if mode == 'replay' else len(seeds) * len(folds) * 2
    return dict(new_heads=new, historical_heads=replay, normalization_fits=fits,
                head_score_rows=scores, statistical_score_rows=stats, total_rows=scores + stats)


def reference_files(seed, fold, arm):
    if seed not in SEEDS or fold not in STANDARD_FOLDS or not arm.replay:
        raise ValueError('Invalid historical reference')
    if arm.family == 'oe':
        base = OE50 / f'seed{seed}' / fold / arm.replay
        return base / 'latest.pt', {s: base / s / 'metrics.json' for s in arm.scores}
    base = BUDGET / f'seed{seed}' / fold / arm.replay
    return base / 'epoch_50.pt', {'ovr': base / 'epoch_50/metrics.json'}


def arms_json(mode):
    _, folds, arms = matrix(mode)
    return {f: [asdict(a) for a in arms[f]] for f in folds}


def validate_rows(rows, mode):
    seeds, folds, arms = matrix(mode)
    expected = {(seed, fold, a.name, score) for seed in seeds for fold in folds
                for a in arms[fold] for score in a.scores}
    if mode != 'replay':
        expected.update((seed, fold, route + '_maha_pp_lw', 'negative_distance')
                        for seed in seeds for fold in folds for route in ('last', 'equal'))
    actual = [(int(r['teacher_seed']), r['fold'], r['method'], r['score']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError('Duplicate/missing/non-allowlisted matrix cell')


def verify_output(out):
    out = Path(out)
    p, c = read_json(out / 'protocol.json'), read_json(out / 'COMPLETE.json')
    if digest(p)[:16] != out.name.removeprefix('smoke_').removeprefix('replay_'):
        raise RuntimeError('Protocol directory identity mismatch')
    if sha(out / 'protocol.json') != c['protocol_sha256']:
        raise RuntimeError('Protocol bytes changed')
    for x in (p, c):
        if any(x.get(k) for k in ('final_test_read', 'v24_read', 'backbone_trained')):
            raise RuntimeError('Forbidden final-data/backbone flag')
    for rel, expected in p['source_hashes'].items():
        if sha(inside(PROJECT, rel)) != expected:
            raise RuntimeError('Frozen source changed: ' + rel)
    for path, expected in p['reference_hashes'].items():
        if sha(path) != expected:
            raise RuntimeError('Read-only historical input changed: ' + path)
    for rel, expected in c['artifacts'].items():
        if sha(inside(out, rel)) != expected:
            raise RuntimeError('Output bytes changed: ' + rel)
    return c
