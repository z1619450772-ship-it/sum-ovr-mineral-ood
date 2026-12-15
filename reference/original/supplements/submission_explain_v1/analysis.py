"""Fixed-prediction explanation and paired class/group uncertainty; no fitting."""
import hashlib
import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from mineral_ftof.calibration import id_threshold

GROUPS = ('ID_correct_accepted', 'ID_correct_rejected', 'ID_wrong_accepted',
          'ID_wrong_rejected', 'OOD_rejected', 'OOD_accepted')
LAYERS = tuple(f'layer{i:02d}_logit_contribution' for i in range(1, 13))
COVERAGES = (.90, .925, .95, .975)


def wilson(successes, n):
    if not 0 <= successes <= n or n <= 0:
        raise ValueError('Wilson needs valid binomial counts')
    z = 1.959963984540054
    p = successes / n
    center = (p + z*z/(2*n))/(1 + z*z/n)
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return max(0., float(center-radius)), min(1., float(center+radius))


def outcome(role, correct, accepted):
    if role == 'dev_id':
        return 'ID_' + ('correct_' if correct else 'wrong_') + ('accepted' if accepted else 'rejected')
    if role == 'dev_ood':
        return 'OOD_accepted' if accepted else 'OOD_rejected'
    raise ValueError('Only evaluation roles can supply cases')


def choose_cases(rows, maximum=3):
    """Existing path-SHA namespace, one per label first, then SHA remainder."""
    if maximum < 1:
        raise ValueError('Positive case budget required')
    selected = []
    for group in GROUPS:
        eligible = [r for r in rows if r['outcome_group'] == group]
        eligible.sort(key=lambda r: hashlib.sha256(('equal-confirm-case-v1:' + r['path']).encode()).digest())
        first, rest, seen = [], [], set()
        for row in eligible:
            if row['label'] in seen:
                rest.append(row)
            else:
                first.append(row)
                seen.add(row['label'])
        selected.extend((first + rest)[:maximum])
    return selected


def binary_metrics(scores, cut):
    a, b = scores['dev_id'], scores['dev_ood']
    y = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
    rejected = np.r_[a, b] < cut
    return dict(binary_F1_OOD_positive=float(f1_score(y, rejected, zero_division=0)),
        AUPR_OOD=float(average_precision_score(y, -np.r_[a, b])),
        OOD_prevalence=len(b)/(len(a)+len(b)), evaluation_ID_n=len(a), evaluation_OOD_n=len(b))


def operating_curve(methods, names):
    rows = []
    for name, item in methods.items():
        scores = item['scores']
        for coverage in COVERAGES:
            cut = id_threshold(scores['dev_threshold'], coverage)
            ai, ao = scores['dev_id'] >= cut, scores['dev_ood'] >= cut
            rows.append(dict(method=name, target_ID_coverage=coverage, threshold=cut,
                calibration_acceptance=float((scores['dev_threshold'] >= cut).mean()),
                evaluation_ID_acceptance=float(ai.mean()), micro_FAR=float(ao.mean()),
                macro_FAR=float(np.mean([ao[names == c].mean() for c in np.unique(names)]))))
    return rows


def weighted_auc(scores, positive, weights):
    """Weighted pairwise AUROC with half credit for EXACT score ties."""
    values, inv = np.unique(np.asarray(scores), return_inverse=True)
    positive = np.asarray(positive, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    p = np.bincount(inv[positive], weights=weights[positive], minlength=len(values))
    n = np.bincount(inv[~positive], weights=weights[~positive], minlength=len(values))
    if p.sum() <= 0 or n.sum() <= 0:
        raise ValueError('AUROC needs positive weight in each class')
    return float(np.dot(p, np.cumsum(n)-.5*n) / (p.sum()*n.sum()))


class FixedMetrics:
    """Precompute score tie bins and task labels for repeated weighted replay."""
    def __init__(self, scores, prediction, labels, ood_names, cut, k=36):
        self.ni = len(labels)
        self.names, self.labels = np.asarray(ood_names), np.asarray(labels)
        self.scores = np.r_[scores['dev_id'], scores['dev_ood']].astype(float)
        self.accept = self.scores >= cut
        self.truth = np.r_[labels, np.full(len(ood_names), k)]
        self.pred = np.where(self.accept, np.r_[prediction['dev_id'], prediction['dev_ood']], k)
        self.k = k
        _, self.inv = np.unique(self.scores, return_inverse=True)
        self.bins = int(self.inv.max()) + 1
        self.ood_classes = [(self.names == name) for name in sorted(set(self.names))]
        self.tp_ids = self.truth == self.pred

    def evaluate(self, weights):
        w = np.asarray(weights, dtype=float)
        if w.shape != self.scores.shape or np.any(w < 0) or not np.isfinite(w).all():
            raise ValueError('Invalid replay weights')
        ip = np.bincount(self.inv[:self.ni], weights=w[:self.ni], minlength=self.bins)
        aurocs, fars = [], []
        for mask in self.ood_classes:
            ow = w[self.ni:][mask]
            neg = np.bincount(self.inv[self.ni:][mask], weights=ow, minlength=self.bins)
            if ip.sum() <= 0 or ow.sum() <= 0:
                raise ValueError('A class disappeared in bootstrap')
            aurocs.append(np.dot(ip, np.cumsum(neg)-.5*neg)/(ip.sum()*ow.sum()))
            fars.append(np.dot(ow, self.accept[self.ni:][mask])/ow.sum())
        tp = np.bincount(self.truth[self.tp_ids], weights=w[self.tp_ids], minlength=self.k+1)
        true = np.bincount(self.truth, weights=w, minlength=self.k+1)
        predicted = np.bincount(self.pred, weights=w, minlength=self.k+1)
        f1 = np.divide(2*tp, true+predicted, out=np.zeros(self.k+1), where=(true+predicted)>0).mean()
        return np.array([np.mean(fars), np.mean(aurocs), f1], dtype=float)


def group_partitions(id_names, ood_names, id_groups, ood_groups):
    """Class-stratified, filename-group units on BOTH ID and OOD sides."""
    parts = []
    for offset, names, groups in ((0, id_names, id_groups), (len(id_names), ood_names, ood_groups)):
        for name in sorted(set(names)):
            ix = np.flatnonzero(np.asarray(names) == name)
            unique, inv = np.unique(np.asarray(groups)[ix], return_inverse=True)
            parts.append((ix+offset, inv, len(unique)))
    return parts


def paired_bootstrap(methods, arrays, records, classes, repeats=2000, seed=2718, progress=None):
    if repeats < 100 or 'equal_uniform' not in methods:
        raise ValueError('At least 100 repetitions and fixed candidate required')
    ni, no = len(arrays['dev_id']['paths']), len(arrays['dev_ood']['paths'])
    parts = group_partitions(arrays['dev_id']['names'], arrays['dev_ood']['names'],
        np.array([r['source_group'] for r in records['dev_id']]),
        np.array([r['source_group'] for r in records['dev_ood']]))
    evaluator = {name: FixedMetrics(m['scores'], m['pred'], arrays['dev_id']['labels'],
        arrays['dev_ood']['names'], m['metrics']['threshold'], len(classes)) for name, m in methods.items()}
    observed = {name: m.evaluate(np.ones(ni+no)) for name, m in evaluator.items()}
    for name, v in observed.items():
        expected = np.array([methods[name]['metrics'][k] for k in ('macro_far','macro_auroc','macro_f1_k1')])
        if not np.allclose(v, expected, atol=1e-12, rtol=0):
            raise RuntimeError('Weighted evaluator failed locked metric replay: ' + name)
    names = [name for name in methods if name != 'equal_uniform']
    draws = {name: np.empty((repeats, 3)) for name in names}
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        weights = np.empty(ni+no)
        for ix, inv, count in parts:
            multiplicity = rng.multinomial(count, np.full(count, 1/count))
            weights[ix] = multiplicity[inv]
        values = {name: m.evaluate(weights) for name, m in evaluator.items()}
        for name in names:
            draws[name][repeat] = values['equal_uniform']-values[name]
        if progress and (repeat == 0 or (repeat+1) % 100 == 0 or repeat+1 == repeats):
            progress.update('paired_FAR_AUROC_F1_bootstrap', completed_repetitions=repeat+1,
                            total_repetitions=repeats, percent=round(100*(repeat+1)/repeats,1))
    rows = []
    for name in names:
        for j, key in enumerate(('macro_far','macro_auroc','macro_f1_k1')):
            ci = np.quantile(draws[name][:,j],[.025,.975])
            rows.append(dict(reference=name,candidate='equal_uniform',metric=key,
                delta_candidate_minus_reference=float(observed['equal_uniform'][j]-observed[name][j]),
                ci95_lower=float(ci[0]),ci95_upper=float(ci[1]),repeats=repeats,
                direction='negative improves' if key=='macro_far' else 'positive improves',
                scope='fixed models, thresholds, classes; paired class-stratified filename-group bootstrap on ID and OOD; no multiplicity adjustment'))
    return rows


def convergence(history):
    if len(history) < 10 or [r['epoch'] for r in history] != list(range(1,len(history)+1)):
        raise ValueError('Expected consecutive history with at least 10 epochs')
    out = dict(epochs=len(history), optimizer_steps=history[-1]['optimizer_steps'])
    for key in ('loss','id_loss','aux_loss'):
        earlier = np.mean([r[key] for r in history[-10:-5]])
        later = np.mean([r[key] for r in history[-5:]])
        out[key+'_previous5_mean'],out[key+'_last5_mean'] = float(earlier),float(later)
        out[key+'_relative_drop_percent'] = float(100*(earlier-later)/abs(earlier)) if earlier != 0 else None
    out['fully_converged_claim'] = False
    return out
