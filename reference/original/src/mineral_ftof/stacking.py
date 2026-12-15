from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


MODES = ("id", "oe", "pair", "full")


def exposure_features(q_id, q_oe, mode: str = "full") -> np.ndarray:
    """Build bounded, directly interpretable cross-state evidence features."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    left = np.asarray(q_id, dtype=np.float64)
    right = np.asarray(q_oe, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or len(left) != len(right):
        raise ValueError("q_id and q_oe must be equal-length vectors")
    if len(left) == 0 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("quantile vectors must be non-empty and finite")
    if np.any((left < 0) | (left > 1)) or np.any((right < 0) | (right > 1)):
        raise ValueError("quantile features must lie in [0, 1]")
    if mode == "id":
        return left[:, None]
    if mode == "oe":
        return right[:, None]
    pair = np.column_stack((left, right))
    if mode == "pair":
        return pair
    return np.column_stack((pair, np.abs(left - right)))


def fit_exposure_gate(id_features, aux_features, seed: int = 42):
    """Fit the frozen L2 logistic gate on Calibration-ID vs Train-Aux."""
    known = np.asarray(id_features, dtype=np.float64)
    outlier = np.asarray(aux_features, dtype=np.float64)
    if known.ndim != 2 or outlier.ndim != 2:
        raise ValueError("feature arrays must be matrices")
    if known.shape[1] != outlier.shape[1] or known.shape[1] == 0:
        raise ValueError("ID/Aux feature dimensions must match and be nonzero")
    if len(known) < 2 or len(outlier) < 2:
        raise ValueError("both training groups require at least two samples")
    x = np.concatenate((known, outlier), axis=0)
    y = np.concatenate((
        np.ones(len(known), dtype=np.int64),
        np.zeros(len(outlier), dtype=np.int64),
    ))
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    model.fit(x, y)
    if not bool(model.n_iter_[0] < model.max_iter):
        raise RuntimeError("Exposure gate failed to converge")
    return model

