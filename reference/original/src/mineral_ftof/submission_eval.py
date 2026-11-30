"""Frozen-model supplementary evaluation; no training or test-set fitting.

This module deliberately does not alter the historical metrics implementation.
OSCR v2 integrates in score-threshold order and groups equal scores.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from .calibration import id_threshold
from .fusion import (empirical_id_cdf, hierarchical_predicted_class_id_cdf,
                     calibrated_boundary_margin)
from .safeguard import fit_auxiliary_veto_threshold, bounded_veto_margin


def oscr_v2(id_score, labels, prediction, ood_score):
    a, b = np.asarray(id_score), np.asarray(ood_score)
    if not len(a) or not len(b):
        raise ValueError("OSCR needs nonempty ID and OOD arrays")
    values, inv = np.unique(np.r_[a, b], return_inverse=True)
    correct = np.asarray(labels) == np.asarray(prediction)
    ni = np.bincount(inv[:len(a)], weights=correct, minlength=len(values))
    no = np.bincount(inv[len(a):], minlength=len(values))
    ccr = np.r_[0., np.cumsum(ni[::-1]) / len(a)]
    fpr = np.r_[0., np.cumsum(no[::-1]) / len(b)]
    return float(np.trapz(ccr, fpr))


def fpr_at_95(positive, negative):
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    fpr, tpr, _ = roc_curve(y, np.r_[positive, negative], drop_intermediate=False)
    return float(fpr[np.flatnonzero(tpr >= .95)[0]])


def evaluate(scores, predictions, arrays, classes, train_counts, threshold, ood_role):
    a = np.asarray(scores['test_id'], dtype=float)
    b = np.asarray(scores[ood_role], dtype=float)
    th = np.asarray(scores['threshold_id'], dtype=float)
    if not all(len(v) and np.isfinite(v).all() for v in (a, b, th)):
        raise ValueError('Empty or non-finite score array')
    if not np.isfinite(threshold):
        raise ValueError('Non-finite threshold')
    y = arrays['test_id']['labels'].astype(int)
    p = np.asarray(predictions['test_id'], dtype=int)
    op = np.asarray(predictions[ood_role], dtype=int)
    ol = arrays[ood_role]['names']
    if len(y) != len(a) or len(p) != len(a) or len(op) != len(b) or len(ol) != len(b):
        raise ValueError('Prediction/score/label length mismatch')
    k = len(classes)
    if np.any((p < 0) | (p >= k)) or np.any((op < 0) | (op >= k)):
        raise ValueError('Prediction outside ID class range')
    ai, ao = a >= threshold, b >= threshold
    per_ood = {}
    for name in sorted(set(ol)):
        mask = ol == name
        per_ood[str(name)] = {
            'n': int(mask.sum()), 'accepted': int(ao[mask].sum()),
            'far': float(ao[mask].mean()),
            'auroc': float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(mask.sum())],
                                         np.r_[a, b[mask]])),
        }
    ordered = sorted(range(k), key=lambda c: (train_counts[classes[c]], classes[c]))
    tail, middle, head = np.array_split(ordered, 3)
    groups = {'tail': set(tail), 'middle': set(middle), 'head': set(head)}
    per_id = {}
    for i, name in enumerate(classes):
        m = y == i
        if not m.any():
            raise ValueError(f'No Test-ID examples for {name}')
        per_id[name] = {
            'n': int(m.sum()), 'train_n': train_counts[name],
            'closed_recall': float((p[m] == y[m]).mean()),
            'acceptance': float(ai[m].mean()),
            'correct_and_accepted': float((ai[m] & (p[m] == y[m])).mean()),
            'group': next(g for g, ids in groups.items() if i in ids),
        }
    group_metrics = {
        g: {key: float(np.mean([per_id[classes[i]][key] for i in ids]))
            for key in ('closed_recall', 'acceptance', 'correct_and_accepted')}
        for g, ids in groups.items() if ids
    }
    return {
        'threshold': float(threshold), 'threshold_id_acceptance': float((th >= threshold).mean()),
        'id_acceptance': float(ai.mean()), 'id_accuracy': float((p == y).mean()),
        'id_macro_recall': float(np.mean([v['closed_recall'] for v in per_id.values()])),
        'id_macro_correct_accepted': float(np.mean([v['correct_and_accepted'] for v in per_id.values()])),
        'accepted_id_error': float((p[ai] != y[ai]).mean()) if ai.any() else None,
        'macro_far': float(np.mean([v['far'] for v in per_ood.values()])),
        'micro_far': float(ao.mean()), 'worst_class_far': max(v['far'] for v in per_ood.values()),
        'macro_auroc': float(np.mean([v['auroc'] for v in per_ood.values()])),
        'micro_auroc': float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])),
        'fpr_id_at_ood95': fpr_at_95(-b, -a),
        'far_ood_at_id95_roc': fpr_at_95(a, b),
        'macro_f1_k1': float(f1_score(np.r_[y, np.full(len(b), k)],
                            np.r_[np.where(ai, p, k), np.where(ao, op, k)],
                            labels=np.arange(k + 1), average='macro', zero_division=0)),
        'oscr_v2': oscr_v2(a, y, p, b), 'per_ood': per_ood, 'per_id': per_id,
        'id_groups_macro': group_metrics,
    }


def hierarchical_maps(raw, predictions, classes):
    fallback = np.r_[raw['calibration_id'], raw['threshold_id']]
    fp = np.r_[predictions['calibration_id'], predictions['threshold_id']]
    mapped = {}
    for role in raw:
        mapped[role], metadata = hierarchical_predicted_class_id_cdf(
            raw['threshold_id'], predictions['threshold_id'], fallback, fp,
            raw[role], predictions[role], classes, min_count=20)
    return mapped, fallback, fp, metadata


def hacm_scores(raw, predictions, classes):
    mapped, fallback, fp, metadata = hierarchical_maps(raw, predictions, classes)
    threshold = id_threshold(raw['threshold_id'])
    bounds, _ = hierarchical_predicted_class_id_cdf(
        raw['threshold_id'], predictions['threshold_id'], fallback, fp,
        np.full(classes, threshold), np.arange(classes), classes, min_count=20)
    margins = {r: calibrated_boundary_margin(mapped[r], raw[r], predictions[r], bounds, threshold)
               for r in raw}
    if any(not np.array_equal(margins[r] >= 0, raw[r] >= threshold) for r in raw):
        raise RuntimeError('HACM changed the raw operating decisions')
    return margins, metadata


def veto_scores(anchor, auxiliary, target=.94):
    cut, coverage = fit_auxiliary_veto_threshold(anchor['threshold_id'], auxiliary['threshold_id'], target)
    scores = {r: bounded_veto_margin(anchor[r], auxiliary[r], cut) for r in anchor}
    if any(np.any((scores[r] >= 0) & (anchor[r] < 0)) for r in scores):
        raise RuntimeError('Acceptance subset invariant failed')
    return scores, {'auxiliary_threshold': float(cut), 'threshold_id_acceptance': float(coverage)}


def global_knn(query, memory, *, k=50, device='cpu', chunk=256):
    """Global normalized kNN, using the SAME capped bank as class kNN.

    Negative squared Euclidean distance is monotone in cosine similarity.
    Returned score is kth cosine (higher ID-like), not a class-conditioned variant.
    """
    if k < 1 or len(memory) < k:
        raise ValueError('Invalid k or insufficient memory')
    q = torch.nn.functional.normalize(torch.as_tensor(query, dtype=torch.float32, device=device), dim=1)
    m = torch.nn.functional.normalize(torch.as_tensor(memory, dtype=torch.float32, device=device), dim=1)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(q), chunk):
            parts.append(torch.topk(q[start:start+chunk] @ m.T, k=k, dim=1).values[:, -1].cpu().numpy())
    return np.concatenate(parts).astype(float)


def fit_mahalanobis(features, labels, classes):
    x = np.asarray(features, dtype=np.float64)
    means = np.stack([x[np.asarray(labels) == i].mean(axis=0) for i in range(classes)])
    centered = x - means[np.asarray(labels, dtype=int)]
    cov = LedoitWolf(assume_centered=True).fit(centered)
    return means, cov.precision_, float(cov.shrinkage_)


def mahalanobis_score(features, means, precision, chunk=1024):
    means = np.asarray(means, dtype=np.float64)
    mp = means @ precision
    m2 = np.sum(mp * means, axis=1)
    out = []
    for start in range(0, len(features), chunk):
        x = np.asarray(features[start:start+chunk], dtype=np.float64)
        dist = np.sum((x @ precision) * x, axis=1)[:, None] - 2*x @ mp.T + m2
        out.append(-np.maximum(dist, 0).min(axis=1))
    return np.concatenate(out)


def paired_group_far_ci(reference_accept, candidate_accept, names, groups, *, repeats=2000, seed=2718):
    """Class-stratified group bootstrap, FIXED model/threshold/classes.

    Positive difference means reduced FAR. Filename-derived groups do not
    certify specimen identity. This CI does not measure training uncertainty.
    """
    if repeats < 100:
        raise ValueError('Use at least 100 bootstrap replicates')
    names, groups = np.asarray(names), np.asarray(groups)
    delta = np.asarray(reference_accept, dtype=float) - np.asarray(candidate_accept, dtype=float)
    if len(delta) != len(names) or len(groups) != len(names):
        raise ValueError('Bootstrap arrays must align')
    rng = np.random.default_rng(seed)
    draws = np.zeros(repeats)
    observed = []
    class_names = sorted(set(names))
    for name in class_names:
        mask = names == name
        _, inv = np.unique(groups[mask], return_inverse=True)
        numerator = np.bincount(inv, weights=delta[mask])
        denominator = np.bincount(inv)
        observed.append(float(delta[mask].mean()))
        for start in range(0, repeats, 32):
            n = min(32, repeats-start)
            ix = rng.integers(0, len(denominator), size=(n, len(denominator)))
            draws[start:start+n] += numerator[ix].sum(axis=1) / denominator[ix].sum(axis=1) / len(class_names)
    return {'delta_macro_far_reference_minus_candidate': float(np.mean(observed)),
            'ci95': np.quantile(draws, [.025, .975]).tolist(), 'replicates': repeats,
            'scope': 'descriptive paired class-stratified filename-group bootstrap; fixed model and thresholds; no multiplicity adjustment'}
