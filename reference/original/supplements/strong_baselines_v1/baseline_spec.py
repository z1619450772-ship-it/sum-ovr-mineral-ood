"""Predeclared cached-feature baseline matrix. No final-data entry point."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import sys

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/strong_baselines_dev_v1'
SEEDS = (2027, 3407)
FOLDS = tuple(f'fold{i}' for i in range(1, 6))
HEAD_SEED = 3407
EVAL_ROLES = ('dev_threshold', 'dev_id', 'dev_ood')
TRAIN_ROLES = ('train_id', 'train_aux')
NECO_DIMS = (64, 256, 512)
EXPECTED_PAIRS = (
    ('Barite', 'Molybdenite'), ('Dolomite', 'Vesuvianite'), ('Apatite', 'Zircon'),
    ('Muscovite', 'Titanite'), ('Rutile', 'Spinel'),
)
METRICS = ('macro_far', 'macro_auroc', 'fpr_id_at_ood95', 'macro_f1_k1',
           'oscr_v2', 'id_acceptance', 'macro_far_at_id95_roc',
           'tail_acceptance', 'tail_correct_accepted', 'id_macro_correct_accepted',
           'accepted_id_error')
MATCHED_ROOT = PROJECT / 'results/matched_ablation_dev_v1/11a97e145d3662e6'


@dataclass(frozen=True)
class Arm:
    name: str
    family: str
    coefficient: float = .5
    gap: float = 1.
    logit_adjust: bool = False
    balanced_binary: bool = False
    hidden_binary: bool = False

    @property
    def scores(self):
        if self.family == 'energy':
            return ('energy', 'energy_prior_norm')
        if self.family == 'imood':
            # Author inference: no second normalization after adaptive training.
            return ('binary',)
        return ('binary', 'binary_prior_norm')


ARMS = (
    Arm('energy_gap1_l001', 'energy', .01, 1.),
    Arm('energy_gap1_l010', 'energy', .1, 1.),
    Arm('energy_gap2_l001', 'energy', .01, 2.),
    Arm('energy_gap2_l010', 'energy', .1, 2.),
    Arm('bindisc_bce', 'binary'),
    Arm('bindisc_bce_cb', 'binary', balanced_binary=True),
    Arm('bindisc_logit_adjust', 'binary', logit_adjust=True),
    Arm('bindisc_mlp36', 'binary', hidden_binary=True),
    Arm('imood_logit_adjust_l050', 'imood', .5, logit_adjust=True),
    Arm('imood_logit_adjust_l100', 'imood', 1., logit_adjust=True),
)
BY_NAME = {a.name: a for a in ARMS}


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


def inside(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe relative artifact path')
    p = (Path(root) / p).resolve()
    if not p.is_relative_to(Path(root).resolve()):
        raise ValueError('Artifact escapes root')
    return p


def configuration(mode):
    if mode not in ('full', 'smoke'):
        raise ValueError('Unknown mode')
    smoke = mode == 'smoke'
    seeds = [2027] if smoke else list(SEEDS)
    # Exercise the original and the additional-fold loaders in the smoke.
    folds = ['fold1', 'fold4'] if smoke else list(FOLDS)
    cells = len(seeds) * len(folds)
    return dict(seeds=seeds, folds=folds, epochs=2 if smoke else 50,
                batch_size=32 if smoke else 256, new_heads=cells * len(ARMS),
                # 18 new-head score variants; 4 matched references + 4 posthoc.
                rows=cells * (sum(len(a.scores) for a in ARMS) + 8))


def assert_identity(data, arrays, fold, complete=True):
    import numpy as np
    if set(data) != set(TRAIN_ROLES) or set(arrays) != set(EVAL_ROLES):
        raise RuntimeError('Forbidden feature role: final roles cannot enter this runner')
    if fold not in FOLDS:
        raise ValueError('Unexpected fold')
    for role, a in {**data, **arrays}.items():
        paths = list(map(str, a['paths']))
        x = np.asarray(a['features'])
        if (x.ndim != 2 or x.shape[1] != 768 or len(x) != len(paths) or not len(x)
                or x.dtype != np.float32 or not np.isfinite(x).all()
                or len(paths) != len(set(paths))
                or any('..' in Path(p).parts or Path(p).is_absolute() for p in paths)):
            raise RuntimeError('Invalid development features/paths: ' + role)
        prefix = 'Train_OOD/' if role in ('train_aux', 'dev_ood') else 'ID/'
        if any(not p.startswith(prefix) for p in paths):
            raise RuntimeError('Image role boundary violated')
    names = lambda a: set(map(str, a['names']))
    ids, aux, ood = names(data['train_id']), names(data['train_aux']), names(arrays['dev_ood'])
    if (len(ids) != 36 or len(aux) != 8 or ood != set(EXPECTED_PAIRS[int(fold[-1])-1])
            or ids & (aux | ood) or aux & ood):
        raise RuntimeError('ID / allowed eight auxiliary / two held-out labels changed')
    pools = [set(map(str, a['paths'])) for a in (*data.values(), *arrays.values())]
    if any(a & b for i, a in enumerate(pools) for b in pools[i+1:]):
        raise RuntimeError('Fit / threshold / evaluation path overlap')
    if complete and (len(data['train_id']['paths']) != 90770
                     or len(arrays['dev_threshold']['paths']) + len(arrays['dev_id']['paths']) != 5698):
        raise RuntimeError('Full development sample count changed')


def reference_runtime():
    sys.path.insert(0, str(PROJECT / 'supplements/matched_ablation_v1'))
    import matched_spec as ms
    from weight_runtime import runtime
    from closure_runner import prepare_extra, view
    from weight_runner import snapshot_sources
    return runtime(), ms, prepare_extra, view, snapshot_sources


def collect_references(inputs, ms):
    """Only pinned development results; no final result or score file is opened."""
    p, c = read_json(MATCHED_ROOT / 'protocol.json'), read_json(MATCHED_ROOT / 'COMPLETE.json')
    if (digest(p)[:16] != MATCHED_ROOT.name or p['mode'] != 'full'
            or c['status'] != 'matched_ablation_complete' or c['rows'] != 80
            or c['protocol_sha256'] != sha(MATCHED_ROOT / 'protocol.json')
            or p['final_test_read'] or c['final_test_read'] or p['backbone_trained']):
        raise RuntimeError('Need the pinned complete five-fold matched development run')
    for rel, h in c['artifacts'].items():
        if sha(inside(MATCHED_ROOT, rel)) != h:
            raise RuntimeError('Matched-development artifact changed: ' + rel)
    refs = dict(inputs.origin_hashes)
    for name in ('protocol.json', 'COMPLETE.json', 'summary.csv'):
        refs[str(MATCHED_ROOT / name)] = sha(MATCHED_ROOT / name)
    for seed in SEEDS:
        for fold in FOLDS:
            for arm in (ms.MAIN, ms.BY_NAME['equal_oe_uni100']):
                old = ms.reference(seed, fold, arm)
                root = old['root'] if old else MATCHED_ROOT
                folder = old['folder'] if old else root / f'seed{seed}' / fold / arm.name
                ck = old['checkpoint'] if old else folder / 'epoch_50.pt'
                paths = [ck, ck.with_suffix('.sha256'), folder / 'history.json',
                         folder / 'dev_scores.npz', root / 'protocol.json', root / 'COMPLETE.json']
                paths += [folder / s / 'metrics.json' for s in arm.scores]
                for path in paths:
                    refs[str(path)] = sha(path)
    return refs


def reference_location(ms, seed, fold, arm):
    old = ms.reference(seed, fold, arm)
    if old:
        return old['folder'], old['checkpoint']
    folder = MATCHED_ROOT / f'seed{seed}' / fold / arm.name
    return folder, folder / 'epoch_50.pt'


def serializable_arms():
    return [asdict(a) for a in ARMS]


def validate_matrix(rows, mode):
    cfg = configuration(mode)
    methods = [(a.name, s) for a in ARMS for s in a.scores]
    methods += [('sum_ovr_reference', 'ovr'), ('oe_reference', 'msp'),
                ('oe_reference', 'energy'), ('oe_reference', 'energy_prior_norm')]
    methods += [('teacher_fdbd', 'boundary_distance')]
    methods += [(f'teacher_neco_d{d}', 'neco_maxlogit') for d in NECO_DIMS]
    expected = {(s, f, m, k) for s in cfg['seeds'] for f in cfg['folds'] for m, k in methods}
    actual = [(int(r['teacher_seed']), r['fold'], r['method'], r['score']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected or len(rows) != cfg['rows']:
        raise RuntimeError('Incomplete/duplicated/unregistered baseline result matrix')
