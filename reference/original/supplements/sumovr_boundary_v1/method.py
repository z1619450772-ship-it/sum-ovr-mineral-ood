"""Small-head development controls; no image backbone or test-set access.

The clipped relative loss follows MVOL (AAAI 2025), equations 5--7.
Combining it with Sum-OvR is a hypothesis, NOT a reproduction of full MVOL.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch.nn import functional as F

SPECS = (
    dict(name="sum", weight=.2, relative="none", beta=0., mining=False),
    dict(name="sum_strong", weight=.4, relative="none", beta=0., mining=False),
    dict(name="sum_uniform", weight=.2, relative="uniform", beta=.5, mining=False),
    dict(name="sum_mvol", weight=.2, relative="clipped", beta=.5, mining=False),
    dict(name="sum_mining", weight=.2, relative="none", beta=0., mining=True),
)


def relative_loss(logits, mode, epsilon):
    if logits.ndim != 2 or logits.shape[1] < 2 or not 0 < epsilon < 1:
        raise ValueError("Invalid relative-loss input")
    p = logits.softmax(dim=1)
    if mode == "clipped":
        # Neither differentiate through nor renormalize the clipped target.
        target = p.detach().clamp(max=epsilon)
    elif mode == "uniform":
        target = torch.full_like(logits, 1. / logits.shape[1])
    elif mode == "none":
        target = torch.zeros_like(logits)
    else:
        raise ValueError(mode)
    loss = -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    # Analytical per-example logit gradients, before batch averaging.
    grad = p.detach() * target.sum(dim=1, keepdim=True) - target
    return loss, target, grad


def auxiliary_loss(logits, spec, epsilon):
    absolute = F.softplus(logits).sum(dim=1).mean()
    relative, target, gradient = relative_loss(logits, spec['relative'], epsilon)
    return spec['weight'] * absolute + spec['beta'] * relative, {
        'absolute': absolute, 'relative': relative,
        'target_mass': target.sum(dim=1).mean(),
        'relative_logit_gradient': spec['beta'] * gradient.norm(dim=1).mean(),
        'absolute_logit_gradient': (spec['weight'] * logits.detach().sigmoid()).norm(dim=1).mean(),
        'clipped_fraction': (logits.detach().softmax(1) > epsilon).float().mean(),
    }


def sampling_probabilities(names, scores=None):
    """Equal class mass; mining mixes 50% uniform with 50% rank-band [50,95%).

    Excluded extreme ranks still have positive probability in the random half.
    Stable ranking resolves ties; a constant-score class falls back to uniform.
    """
    names = np.asarray(names)
    if names.ndim != 1 or not len(names):
        raise ValueError("Empty auxiliary pool")
    if scores is not None:
        scores = np.asarray(scores)
        if scores.shape != names.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid mining scores")
    groups = np.unique(names)
    prob = np.zeros(len(names), dtype=np.float64)
    for name in groups:
        ix = np.flatnonzero(names == name)
        prob[ix] = 1. / (len(groups) * len(ix))
        if scores is not None and np.ptp(scores[ix]) > 1e-12 and len(ix) >= 4:
            order = ix[np.argsort(scores[ix], kind='stable')]
            band = order[int(.50 * len(ix)):max(int(.50 * len(ix)) + 1, int(.95 * len(ix)))]
            prob[ix] *= .5
            prob[band] += .5 / (len(groups) * len(band))
    if not np.isfinite(prob).all() or np.any(prob <= 0):
        raise RuntimeError("Invalid sampling distribution")
    return prob / prob.sum()


def fold_labels(counts):
    """Two disjoint held-out pairs, each small+large by metadata, never scores."""
    if len(counts) != 10 or min(counts.values()) < 1:
        raise ValueError("Expected ten auxiliary classes")
    ordered = sorted(counts, key=lambda n: (counts[n], n))
    key = lambda n: hashlib.sha256(('sumovr-boundary-v1:aux:' + n).encode()).digest()
    small, large = sorted(ordered[:5], key=key), sorted(ordered[5:], key=key)
    return [sorted((small[i], large[i])) for i in range(2)]


def calibration_partition(rows):
    # Group on source_group globally, not independently per class.
    fit = np.array([int(hashlib.sha256(('sumovr-boundary-v1:cal:' + r['source_group']).encode()).hexdigest(), 16) % 2 == 0 for r in rows])
    for label in set(r['label'] for r in rows):
        ix = np.array([r['label'] == label for r in rows])
        if not fit[ix].any() or fit[ix].all():
            raise RuntimeError(f"Calibration split missing class {label}")
    return fit


def passed_gate(reference, candidate):
    """Project screening thresholds, NOT benchmark standards or significance tests."""
    delta = {key: candidate[key] - reference[key] for key in
             ('macro_far', 'macro_auroc', 'macro_f1_k1', 'id_acceptance')}
    tail = candidate['id_groups_macro']['tail']['acceptance'] - reference['id_groups_macro']['tail']['acceptance']
    improvements = [reference['per_ood'][c]['far'] - candidate['per_ood'][c]['far'] for c in reference['per_ood']]
    checks = dict(far=delta['macro_far'] <= -.03,
                  auroc=delta['macro_auroc'] >= -.005,
                  f1=delta['macro_f1_k1'] >= -.005,
                  id_coverage=abs(delta['id_acceptance']) <= .005,
                  tail_coverage=tail >= -.01,
                  both_ood_classes_improve=min(improvements) > 0)
    return dict(passed=all(checks.values()), checks=checks, deltas=delta, tail_delta=tail)
