"""ORA (NeurIPS 2025) geometry plus a separately declared mineral fusion pilot.

Independent FP64 implementation of paper Eqs. (1)-(3); not copied author code.
The balanced Train-ID standardization / sum with OvR max-logit is our adaptation,
NOT a published ORA result or a calibrated posterior probability.
"""
from __future__ import annotations
import numpy as np

PRIMARY = 'uniform_ora'
ARMS = ('uniform_maxlogit', 'ora', 'fdbd_sample', 'fdbd_cb',
        'uniform_fdbd_cb', PRIMARY)


def finite(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite geometry input')
    return a


def class_mass(labels, classes):
    y = np.asarray(labels)
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= classes)):
        raise ValueError('Invalid Train-ID labels')
    counts = np.bincount(y, minlength=classes)
    if np.any(counts == 0):
        raise ValueError('Every ID class must have training features')
    return 1. / (classes * counts[y])


def fit_centers(features, labels, classes):
    x = finite(features)
    mass = class_mass(labels, classes)
    if x.ndim != 2 or len(x) != len(mass):
        raise ValueError('Invalid feature shape')
    means = np.stack([x[np.asarray(labels) == c].mean(0) for c in range(classes)])
    return dict(class_means=means, balanced=means.mean(0), sample=x.mean(0))


def fit_scale(values, labels, classes):
    v = finite(values)
    mass = class_mass(labels, classes)
    if v.ndim != 1 or len(v) != len(mass):
        raise ValueError('Invalid score shape')
    mean = float(mass @ v)
    std = float(np.sqrt(mass @ ((v - mean) ** 2)))
    if std <= 1e-12 * max(1., abs(mean)):
        raise ValueError('Degenerate training score; refuse to invent a fusion scale')
    return dict(mean=mean, std=std, weighting='equal mass per Train-ID class', n=len(v))


def standardized(values, scale):
    if not np.isfinite([scale['mean'], scale['std']]).all() or scale['std'] <= 0:
        raise ValueError('Invalid frozen scale')
    return (finite(values) - scale['mean']) / scale['std']


def geometry(features, weight, bias, center, chunk=1024):
    """Larger ORA means more ID-like. Witness is MAX-angle, NOT nearest class.

    Compute projection angles through scalar products, avoiding N x K x D tensors.
    Reject undefined geometry instead of silently replacing NaNs with good scores.
    fdbd is the sum of pairwise boundary distances / distance to supplied center.
    With sample center this matches the original fDBD score formula.
    """
    w, b, mu = finite(weight), finite(bias), finite(center)
    x = np.asarray(features)
    if (w.ndim != 2 or len(w) < 2 or b.shape != (len(w),) or mu.shape != (w.shape[1],)
            or x.ndim != 2 or x.shape[1] != w.shape[1] or len(x) == 0 or chunk < 1):
        raise ValueError('Invalid affine model / feature shape')
    k = len(w)
    pair_norm = np.linalg.norm(w[:, None, :] - w[None, :, :], axis=2)
    if np.any(pair_norm[~np.eye(k, dtype=bool)] <= 1e-12):
        raise ValueError('Coincident/parallel equal-weight experts: undefined pairwise projection')
    output = {s: [] for s in ('ora', 'fdbd', 'maxlogit', 'expert', 'witness',
                              'witness_distance', 'nearest_distance', 'center_distance')}
    for start in range(0, len(x), chunk):
        h = finite(x[start:start+chunk])
        z = h @ w.T + b
        pred = z.argmax(1)
        m = z[np.arange(len(h)), pred]
        u = h - mu
        radius = np.linalg.norm(u, axis=1)
        if np.any(radius <= 1e-12):
            raise ValueError('Feature at reference center: undefined angle')
        r2 = radius ** 2
        angles = np.zeros((len(h), k))
        distance = np.zeros_like(angles)
        for c in range(k):
            take = np.flatnonzero(pred != c)
            if not len(take):
                continue
            n = (w[pred[take]] - w[c]) / pair_norm[pred[take], c, None]
            d = (m[take] - z[take, c]) / pair_norm[pred[take], c]
            dot = np.einsum('ij,ij->i', u[take], n)
            projected2 = r2[take] - 2*d*dot + d*d
            if np.any(projected2 <= 1e-24 * np.maximum(1., r2[take])):
                raise ValueError('Projection at reference center: undefined angle')
            cosine = (r2[take] - d*dot) / (radius[take] * np.sqrt(projected2))
            if np.any(np.abs(cosine) > 1 + 1e-10):
                raise ValueError('Unstable projection cosine')
            angles[take, c] = np.arccos(np.clip(cosine, -1., 1.)) / np.pi
            distance[take, c] = d
        # Exclude the self-comparison explicitly, including exact-tie cases.
        angles[np.arange(len(h)), pred] = -np.inf
        witness = angles.argmax(1)
        score = angles[np.arange(len(h)), witness]
        fdbd = distance.sum(1) / radius
        witness_distance = distance[np.arange(len(h)), witness].copy()
        distance[np.arange(len(h)), pred] = np.inf
        values = dict(ora=score, fdbd=fdbd, maxlogit=m, expert=pred, witness=witness,
                      witness_distance=witness_distance, nearest_distance=distance.min(1),
                      center_distance=radius)
        for name, value in values.items():
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite geometry output')
            output[name].append(value)
    return {name: np.concatenate(values) for name, values in output.items()}


def module_gate(original, maxlogit, distance_fusion, angle_only, candidate, original_sum, smoke=False):
    # Imported lazily: pure geometry tests do not need the project pipeline.
    from patt_fc import guard_against
    guards = dict(vs_original_uniform=guard_against(original, candidate, .02),
                  vs_monotone_control=guard_against(maxlogit, candidate, .02),
                  vs_distance_fusion=guard_against(distance_fusion, candidate, .01))
    tail_floor = candidate['id_groups_macro']['tail']['acceptance'] >= original_sum['id_groups_macro']['tail']['acceptance']-.01
    # If ORA alone suffices, a two-branch mineral contribution is not established.
    complementarity = (candidate['macro_far'] <= angle_only['macro_far']-.01
                       and candidate['macro_f1_k1'] >= angle_only['macro_f1_k1']-.005)
    return dict(passed=bool(all(g['passed'] for g in guards.values()) and tail_floor
                            and complementarity and not smoke),
                guards=guards, original_sum_tail_floor=bool(tail_floor),
                gain_over_ora_only=bool(complementarity), smoke=smoke)
