from __future__ import annotations

import numpy as np


def _finite_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty vector")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def fit_auxiliary_veto_threshold(
    anchor_margin,
    auxiliary_score,
    target_acceptance: float = 0.94,
) -> tuple[float, float]:
    """Fit an ID-only veto while leaving the anchor boundary unchanged.

    The returned threshold is selected only from samples accepted by the
    anchor. Among attainable thresholds, it gives Threshold-ID acceptance
    closest to ``target_acceptance``; ties prefer the less aggressive veto.
    """
    anchor = _finite_vector(anchor_margin, "anchor_margin")
    auxiliary = _finite_vector(auxiliary_score, "auxiliary_score")
    if anchor.shape != auxiliary.shape:
        raise ValueError("Anchor and auxiliary vectors must have identical shape")
    if not 0.0 < target_acceptance < 1.0:
        raise ValueError("target_acceptance must be in (0, 1)")
    anchored_auxiliary = auxiliary[anchor >= 0.0]
    if anchored_auxiliary.size == 0:
        raise ValueError("The anchor accepts no Threshold-ID samples")
    anchor_acceptance = anchored_auxiliary.size / len(anchor)
    if target_acceptance > anchor_acceptance:
        raise ValueError("target_acceptance cannot exceed anchor acceptance")

    candidates = np.unique(anchored_auxiliary)
    acceptances = np.asarray([
        np.mean((anchor >= 0.0) & (auxiliary >= threshold))
        for threshold in candidates
    ])
    distance = np.abs(acceptances - target_acceptance)
    best_distance = distance.min()
    best = np.flatnonzero(np.isclose(distance, best_distance, rtol=0.0, atol=1e-15))
    # candidates are ascending, so the first tie is the lower threshold and
    # therefore preserves the larger number of ID samples.
    index = int(best[0])
    return float(candidates[index]), float(acceptances[index])


def bounded_veto_margin(anchor_margin, auxiliary_score, veto_threshold: float) -> np.ndarray:
    """Conjunctive margin whose nonnegative set is a subset of the anchor."""
    anchor = _finite_vector(anchor_margin, "anchor_margin")
    auxiliary = _finite_vector(auxiliary_score, "auxiliary_score")
    if anchor.shape != auxiliary.shape:
        raise ValueError("Anchor and auxiliary vectors must have identical shape")
    if not np.isfinite(veto_threshold):
        raise ValueError("veto_threshold must be finite")
    return np.minimum(anchor, auxiliary - veto_threshold)


def one_sided_veto_margin(anchor_margin, auxiliary_score, veto_threshold: float) -> np.ndarray:
    """Preserve anchor ranking unless the auxiliary cue explicitly vetoes.

    This has exactly the same zero-threshold decisions as the bounded minimum,
    while positive auxiliary evidence cannot reorder Energy-accepted samples.
    """
    anchor = _finite_vector(anchor_margin, "anchor_margin")
    auxiliary = _finite_vector(auxiliary_score, "auxiliary_score")
    if anchor.shape != auxiliary.shape:
        raise ValueError("Anchor and auxiliary vectors must have identical shape")
    if not np.isfinite(veto_threshold):
        raise ValueError("veto_threshold must be finite")
    auxiliary_margin = auxiliary - veto_threshold
    return np.where(
        auxiliary_margin < 0.0,
        np.minimum(anchor, auxiliary_margin),
        anchor,
    )
