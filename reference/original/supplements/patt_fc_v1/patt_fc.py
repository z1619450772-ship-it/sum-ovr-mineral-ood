"""PATT-FC-inspired calibration for a frozen affine OvR head.

Reference: He et al., AAAI 2025, doi:10.1609/aaai.v39i3.32357, Eq. 9.
Adaptations: exact class-balanced expectations (not random balanced subsets),
equal ID/aux pool mass, balanced auxiliary species, OvR logit attribution,
and unchanged sigmoid-max rejection / independent Teacher classification.
This is not the full PATT training method or a verbatim author-code port.
"""
from __future__ import annotations

import numpy as np
import torch

HOSTS = ('sum', 'sum_strong', 'sum_uniform')
PRIMARY = 'sum_uniform_patt_fc'
ROLES = ('dev_threshold', 'dev_id', 'dev_ood')


def matrix(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or not len(a) or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a nonempty finite matrix')
    return a


def linear_logits(features, weight, bias, mask=None, chunk=1024):
    x, w = matrix(features, 'features'), matrix(weight, 'weight')
    b = np.asarray(bias, dtype=np.float64)
    if chunk < 1 or x.shape[1] != w.shape[1] or b.shape != (len(w),) or not np.isfinite(b).all():
        raise ValueError('Invalid affine head dimensions/bias/chunk')
    a = np.ones(x.shape[1]) if mask is None else np.asarray(mask, dtype=np.float64)
    if a.shape != (x.shape[1],) or not np.isfinite(a).all() or np.any((a < 0) | (a > 2)):
        raise ValueError('Mask must be finite and in [0,2]')
    # FP64 accumulation for deterministic post-hoc statistics, not training.
    w = w.astype(np.float64)
    z = np.concatenate([(x[i:i+chunk].astype(np.float64) * a) @ w.T + b
                        for i in range(0, len(x), chunk)])
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite logits')
    return z


def known_score(logits):
    # Same FP32 sigmoid-max convention as the pinned development screen.
    z = matrix(logits, 'logits')
    return torch.from_numpy(z.astype(np.float32)).sigmoid().max(1).values.numpy().astype(float)


def balanced_masses(groups):
    g = np.asarray(groups)
    if g.ndim != 1 or not len(g):
        raise ValueError('Empty/invalid groups')
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    return 1. / (len(counts) * counts[inv])


def scale_attention(raw):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 1 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError('Invalid attention vector')
    span = float(np.ptp(raw))
    degenerate = span <= 1e-12 * max(1., float(np.max(np.abs(raw))))
    # A constant/unidentifiable contrast must not destroy the entire feature.
    mask = np.ones_like(raw) if degenerate else 2. * (raw - raw.min()) / span
    return mask, degenerate


def fit_attention(id_features, id_labels, aux_features, aux_groups, weight, bias,
                  prior_counts, *, chunk=1024):
    """Only caller-supplied TRAIN arrays may enter this fit function.

    A_d = E_class-balanced-ID[h_d W_y,d / pi_y]
          - E_species-balanced-aux[h_d W_argmax(z),d / pi_argmax(z)].
    An omitted global factor 1/2 cancels exactly under min-max scaling.
    Both balancing and inverse pi are intentional: as in the PATT motivation,
    this emphasizes rare classes beyond mere equal class averaging.
    """
    xi, xa, w = matrix(id_features, 'ID'), matrix(aux_features, 'aux'), matrix(weight, 'weight')
    y, groups = np.asarray(id_labels), np.asarray(aux_groups)
    counts = np.asarray(prior_counts, dtype=np.float64)
    if (y.shape != (len(xi),) or not np.issubdtype(y.dtype, np.integer)
            or groups.shape != (len(xa),) or xi.shape[1] != xa.shape[1]
            or xi.shape[1] != w.shape[1] or chunk < 1
            or counts.shape != (len(w),) or not np.isfinite(counts).all() or np.any(counts <= 0)
            or not np.array_equal(np.unique(y), np.arange(len(w)))):
        raise ValueError('Invalid labels, counts, groups or feature dimensions')
    prior = counts / counts.sum()
    pred = linear_logits(xa, w, bias, chunk=chunk).argmax(1)
    imass, amass = balanced_masses(y), balanced_masses(groups)

    def expectation(x, labels, mass):
        total = np.zeros(w.shape[1], dtype=np.float64)
        for start in range(0, len(x), chunk):
            sl = slice(start, start+chunk)
            labels_part = labels[sl]
            contribution = x[sl].astype(np.float64) * w[labels_part].astype(np.float64)
            total += np.sum(contribution * (mass[sl] / prior[labels_part])[:, None], axis=0)
        return total

    id_term = expectation(xi, y, imass)
    aux_term = expectation(xa, pred, amass)
    raw = id_term - aux_term
    mask, degenerate = scale_attention(raw)
    return dict(mask=mask, raw=raw, id_term=id_term, aux_term=aux_term,
                aux_prediction=pred, prior=prior, degenerate=degenerate,
                stats=dict(id_fit_n=len(xi), aux_fit_n=len(xa), aux_species=len(np.unique(groups)),
                           inverse_prior_max=float(1/prior.min()),
                           mask_min=float(mask.min()), mask_max=float(mask.max()),
                           mask_mean=float(mask.mean()), mask_std=float(mask.std()),
                           attenuated_channels=int((mask < 1).sum()),
                           amplified_channels=int((mask > 1).sum()),
                           aux_prediction_counts=np.bincount(pred, minlength=len(w)).tolist()))


def guard_against(reference, candidate, far_gain):
    """Prospective module-screen rules; do not rewrite the old screen gate."""
    needed = ('macro_far','macro_auroc','macro_f1_k1','id_acceptance',
              'accepted_id_error','macro_far_at_id95_roc')
    if any(m.get(k) is None or not np.isfinite(m[k]) for m in (reference,candidate) for k in needed):
        return dict(passed=False,checks={'finite_defined_metrics':False},deltas={},tail_delta=None)
    delta = {k: candidate[k]-reference[k] for k in
             ('macro_far', 'macro_auroc', 'macro_f1_k1', 'id_acceptance',
              'accepted_id_error', 'macro_far_at_id95_roc')}
    tail = candidate['id_groups_macro']['tail']['acceptance']-reference['id_groups_macro']['tail']['acceptance']
    checks = dict(far=delta['macro_far'] <= -far_gain,
                  auroc=delta['macro_auroc'] >= -.005, f1=delta['macro_f1_k1'] >= -.005,
                  id_coverage_not_sacrificed=delta['id_acceptance'] >= -.005,
                  tail_coverage=tail >= -.005,
                  accepted_error=delta['accepted_id_error'] <= .005,
                  matched_coverage=delta['macro_far_at_id95_roc'] <= .005,
                  both_ood_classes_nonworse=all(candidate['per_ood'][c]['far'] <= v['far']
                      for c,v in reference['per_ood'].items()))
    return dict(passed=all(checks.values()), checks=checks, deltas=delta, tail_delta=tail)


def promotion_gate(host, uniform, original_sum, candidate, degenerate=False):
    own = guard_against(host, candidate, .02)
    best = guard_against(uniform, candidate, .02)
    tail_floor = candidate['id_groups_macro']['tail']['acceptance'] >= original_sum['id_groups_macro']['tail']['acceptance']-.01
    return dict(passed=bool(own['passed'] and best['passed'] and tail_floor and not degenerate),
                against_host=own, against_uniform=best,
                original_sum_tail_floor=bool(tail_floor), nondegenerate=not degenerate)
