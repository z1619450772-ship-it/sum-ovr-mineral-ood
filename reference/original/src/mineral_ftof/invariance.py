from __future__ import annotations

import numpy as np
import torch


def mean_view_logits(view_logits) -> np.ndarray:
    """Average deterministic-view logits; input shape is [N, V, K]."""
    values = np.asarray(view_logits, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1] < 2 or values.shape[2] < 2:
        raise ValueError("view_logits must be a non-empty [N, V, K] array with V,K >= 2")
    if not np.isfinite(values).all():
        raise ValueError("view_logits must be finite")
    return values.mean(axis=1)


def negative_view_js(view_logits) -> np.ndarray:
    """Return negative Jensen-Shannon divergence (larger means more invariant)."""
    values = np.asarray(view_logits, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1] < 2 or values.shape[2] < 2:
        raise ValueError("view_logits must be a non-empty [N, V, K] array with V,K >= 2")
    if not np.isfinite(values).all():
        raise ValueError("view_logits must be finite")
    tensor = torch.as_tensor(values, dtype=torch.float64)
    log_prob = torch.log_softmax(tensor, dim=2)
    prob = log_prob.exp()
    mean_prob = prob.mean(dim=1)
    mean_log_prob = mean_prob.clamp_min(torch.finfo(mean_prob.dtype).tiny).log()
    mean_entropy = -(mean_prob * mean_log_prob).sum(dim=1)
    view_entropy = -(prob * log_prob).sum(dim=2).mean(dim=1)
    js = (mean_entropy - view_entropy).clamp_min(0.0)
    return (-js).cpu().numpy().astype(np.float64)


def geometric_evidence(first_quantile, second_quantile) -> np.ndarray:
    """Equal-weight product-of-experts fusion of two calibrated ID cues."""
    first = np.asarray(first_quantile, dtype=np.float64)
    second = np.asarray(second_quantile, dtype=np.float64)
    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape or first.size == 0:
        raise ValueError("quantile inputs must be equal-length non-empty vectors")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("quantile inputs must be finite")
    if np.any((first <= 0.0) | (first >= 1.0)) or np.any((second <= 0.0) | (second >= 1.0)):
        raise ValueError("half-count ECDF quantiles must lie strictly inside (0, 1)")
    return np.sqrt(first * second)
