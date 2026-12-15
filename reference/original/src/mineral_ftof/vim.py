from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class ViMModel:
    origin: np.ndarray
    null_space: np.ndarray
    alpha: float
    principal_dimension: int


def fit_vim(features, weight, bias, principal_dimension: int = 512) -> ViMModel:
    """Fit ViM using the official pseudo-origin, PCA residual, and alpha rule."""
    features = np.asarray(features, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if features.ndim != 2 or weight.ndim != 2 or bias.shape != (len(weight),):
        raise ValueError("Invalid ViM feature or linear-head shapes")
    if features.shape[1] != weight.shape[1]:
        raise ValueError("Feature and linear-head dimensions differ")
    if not 0 < principal_dimension < features.shape[1]:
        raise ValueError("ViM principal dimension must be in (0, feature_dim)")
    if not all(np.all(np.isfinite(value)) for value in (features, weight, bias)):
        raise ValueError("ViM inputs must be finite")

    origin = -np.linalg.pinv(weight) @ bias
    centered = features - origin
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    null_space = np.ascontiguousarray(eigenvectors[:, order[principal_dimension:]])
    residual = np.linalg.norm(centered @ null_space, axis=1)
    train_logits = features @ weight.T + bias
    mean_residual = float(residual.mean())
    alpha = float(train_logits.max(axis=1).mean() / mean_residual)
    if not np.isfinite(alpha) or alpha <= 0.0 or mean_residual <= 0.0:
        raise ValueError("ViM produced an invalid residual scale")
    return ViMModel(origin, null_space, alpha, principal_dimension)


def vim_score(model: ViMModel, features, logits):
    """Return ID score, energy, residual norm, and virtual OOD logit."""
    features = np.asarray(features, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    if features.ndim != 2 or logits.ndim != 2 or len(features) != len(logits):
        raise ValueError("ViM features and logits must be aligned matrices")
    if features.shape[1] != len(model.origin):
        raise ValueError("ViM model and feature dimensions differ")
    residual = np.linalg.norm((features - model.origin) @ model.null_space, axis=1)
    virtual_logit = model.alpha * residual
    energy = logsumexp(logits, axis=1)
    score = energy - virtual_logit
    return score, energy, residual, virtual_logit
