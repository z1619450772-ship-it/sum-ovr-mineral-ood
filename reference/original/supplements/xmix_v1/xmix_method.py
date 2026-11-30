"""X-Maha-inspired feature mixing; no final-test or image I/O here.

Wei et al., NeurIPS 2025, Eq. 3/5; author peft_vit.py uses final-LN,
then L2-normalized CLS from all 12 blocks. For OvR only, restore the
sample's ORIGINAL final-layer norm, preserving the absolute-score channel.
This norm restoration and the OvR head are project adaptations, not X-Maha.
"""
from __future__ import annotations
import numpy as np
import torch

ARMS = ('last_uniform', 'equal_uniform', 'xmix_uniform')
PRIMARY = 'xmix_uniform'


class LayerCapture:
    """Observe blocks without replacing their forward or touching LoRA."""
    def __init__(self, model):
        self.model = model
        self.values = []
        self.handles = [b.register_forward_hook(self._hook) for b in model.blocks]

    def _hook(self, module, args, output):
        if output.ndim != 3:
            raise RuntimeError('Expected batch/token/channel block output')
        self.values.append(self.model.norm(output[:, 0, :]).detach())

    @torch.inference_mode()
    def __call__(self, images):
        self.values = []
        final = self.model(images)
        if len(self.values) != len(self.handles):
            raise RuntimeError('A block hook was skipped')
        h = torch.stack(self.values, dim=1)
        if not torch.allclose(h[:, -1], final, atol=2e-5, rtol=2e-5):
            raise RuntimeError('Captured last CLS differs from original forward')
        norms = h.norm(dim=2, keepdim=True)
        if not torch.isfinite(h).all() or (norms <= 1e-8).any():
            raise RuntimeError('Invalid/zero layer feature')
        return final, h / norms, norms[:, -1, 0]

    def close(self):
        for h in self.handles:
            h.remove()
        self.values = []


def layer_weights(unit, chunk=512):
    """Natural-frequency Train-ID total variance; no OOD or labels used."""
    if unit.ndim != 3 or not len(unit):
        raise ValueError('Expected N x L x D features')
    n, layers, dim = unit.shape
    sums = np.zeros((layers, dim), dtype=np.float64)
    squares = np.zeros(layers, dtype=np.float64)
    for start in range(0, n, chunk):
        x = np.asarray(unit[start:start+chunk], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite training features')
        sums += x.sum(axis=0)
        squares += np.square(x).sum(axis=(0, 2))
    variance = squares / n - np.square(sums / n).sum(axis=1)
    if np.min(variance) < -1e-10:
        raise ValueError('Invalid negative variance')
    variance = np.maximum(variance, 0.)
    if variance.sum() <= 1e-12:
        raise ValueError('Degenerate layers: no identifiable variance weights')
    return variance / variance.sum(), variance


def mix(unit, weights, norm=None, chunk=512):
    weights = np.asarray(weights, dtype=np.float64)
    if (unit.ndim != 3 or not len(unit) or weights.shape != (unit.shape[1],)
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.isclose(weights.sum(), 1., atol=1e-10)):
        raise ValueError('Invalid convex layer weights')
    if norm is not None and (np.shape(norm) != (len(unit),)
            or not np.isfinite(norm).all() or np.any(norm <= 0)):
        raise ValueError('Invalid last-layer norms')
    result = np.empty((len(unit), unit.shape[2]), dtype=np.float32)
    for start in range(0, len(unit), chunk):
        x = unit[start:start+chunk]
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite layer features')
        h = np.einsum('nld,l->nd', x.astype(np.float64), weights)
        if norm is not None:
            h *= norm[start:start+chunk, None]
        result[start:start+chunk] = h
    return result


def contributions(unit, norm, alpha, weight, bias, expert):
    """Exact fixed-expert logit decomposition, not causal/physical attribution."""
    w = np.asarray(weight, dtype=np.float64)[expert]
    terms = np.einsum('nld,nd->nl', np.asarray(unit, dtype=np.float64), w)
    terms *= np.asarray(norm)[:, None] * np.asarray(alpha)[None, :]
    return terms, terms.sum(axis=1) + np.asarray(bias)[expert]


def fit_maha(x, y, classes, ridge=1e-4):
    """Tied natural-frequency covariance; same fixed ridge in both controls."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    if (x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all()
            or not np.array_equal(np.unique(y), np.arange(classes))):
        raise ValueError('Missing class or invalid Mahalanobis fit')
    means = np.stack([x[y == c].mean(axis=0) for c in range(classes)])
    residual = x - means[y]
    cov = residual.T @ residual / len(x)
    scale = float(np.trace(cov) / x.shape[1])
    if scale <= 1e-15 or not np.isfinite(scale):
        raise ValueError('Degenerate covariance')
    regularized = cov + ridge * scale * np.eye(x.shape[1])
    chol = np.linalg.cholesky(regularized)
    whitener = np.linalg.solve(chol, np.eye(x.shape[1])).T
    return dict(means=means, whitener=whitener, ridge_absolute=np.array(ridge * scale))


def maha_score(x, fitted, chunk=512):
    means, transform = fitted['means'], fitted['whitener']
    wm = means @ transform
    scores = []
    for start in range(0, len(x), chunk):
        q = np.asarray(x[start:start+chunk], dtype=np.float64) @ transform
        d = (q*q).sum(1)[:, None] + (wm*wm).sum(1)[None, :] - 2*q@wm.T
        if not np.isfinite(d).all() or np.min(d) < -1e-6:
            raise ValueError('Invalid squared Mahalanobis distance')
        scores.append(-np.maximum(d.min(axis=1), 0.))
    return np.concatenate(scores)
