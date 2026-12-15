from __future__ import annotations

import numpy as np
import torch


def _finite_vector(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty vector")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def empirical_id_cdf(reference_id, values) -> np.ndarray:
    """Map an ID-like score to its empirical ID quantile.

    The reference must contain ID data only. A half-count correction keeps
    extrapolated scores strictly inside (0, 1), which is convenient for
    geometric fusion and avoids infinities in later diagnostics.
    """
    reference = np.sort(_finite_vector(reference_id, "reference_id"))
    query = _finite_vector(values, "values")
    ranks = np.searchsorted(reference, query, side="right")
    return (ranks.astype(np.float64) + 0.5) / (len(reference) + 1.0)


def ecdf_fusion(ovr_quantile, energy_quantile, alpha: float) -> np.ndarray:
    """Convex dual-evidence score; larger remains more ID-like."""
    ovr = _finite_vector(ovr_quantile, "ovr_quantile")
    energy = _finite_vector(energy_quantile, "energy_quantile")
    if ovr.shape != energy.shape:
        raise ValueError("OvR and Energy quantiles must have identical shape")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    return alpha * ovr + (1.0 - alpha) * energy

def conjunctive_fusion(first_quantile, second_quantile) -> np.ndarray:
    """Conservative ID evidence: the weaker calibrated cue is decisive."""
    first = _finite_vector(first_quantile, "first_quantile")
    second = _finite_vector(second_quantile, "second_quantile")
    if first.shape != second.shape:
        raise ValueError("Conjunctive evidence vectors must have identical shape")
    return np.minimum(first, second)


def global_conditional_fusion(global_score, conditional_score) -> np.ndarray:
    """Fixed equal-weight fusion of global and predicted-class ID evidence."""
    global_values = _finite_vector(global_score, "global_score")
    conditional_values = _finite_vector(conditional_score, "conditional_score")
    if global_values.shape != conditional_values.shape:
        raise ValueError("Global and conditional score vectors must match")
    return 0.5 * global_values + 0.5 * conditional_values


def predicted_class_id_cdf(
    reference_scores,
    reference_predictions,
    query_scores,
    query_predictions,
    classes: int,
    min_count: int = 20,
) -> tuple[np.ndarray, dict[int, int]]:
    """Map scores through the ID ECDF of their predicted known class."""
    reference = _finite_vector(reference_scores, "reference_scores")
    query = _finite_vector(query_scores, "query_scores")
    ref_pred = np.asarray(reference_predictions, dtype=np.int64)
    query_pred = np.asarray(query_predictions, dtype=np.int64)
    if len(ref_pred) != len(reference) or len(query_pred) != len(query):
        raise ValueError("Scores and predicted classes must have matching lengths")
    if classes < 2 or min_count < 1:
        raise ValueError("classes/min_count must be valid positive values")
    if np.any((ref_pred < 0) | (ref_pred >= classes)):
        raise ValueError("Reference prediction outside known class range")
    if np.any((query_pred < 0) | (query_pred >= classes)):
        raise ValueError("Query prediction outside known class range")
    mapped = np.empty_like(query)
    counts = {}
    for class_index in range(classes):
        class_reference = reference[ref_pred == class_index]
        counts[class_index] = int(len(class_reference))
        if len(class_reference) < min_count:
            raise ValueError(
                f"Class {class_index} has {len(class_reference)} < {min_count} references"
            )
        mask = query_pred == class_index
        if np.any(mask):
            mapped[mask] = empirical_id_cdf(class_reference, query[mask])
    return mapped, counts


def hierarchical_predicted_class_id_cdf(
    primary_scores,
    primary_predictions,
    fallback_scores,
    fallback_predictions,
    query_scores,
    query_predictions,
    classes: int,
    min_count: int = 20,
):
    """Use classwise primary ID ECDFs, with a pooled-ID classwise fallback."""
    primary = _finite_vector(primary_scores, "primary_scores")
    fallback = _finite_vector(fallback_scores, "fallback_scores")
    query = _finite_vector(query_scores, "query_scores")
    primary_pred = np.asarray(primary_predictions, dtype=np.int64)
    fallback_pred = np.asarray(fallback_predictions, dtype=np.int64)
    query_pred = np.asarray(query_predictions, dtype=np.int64)
    if len(primary_pred) != len(primary) or len(fallback_pred) != len(fallback):
        raise ValueError("Reference scores and predictions must match")
    if len(query_pred) != len(query):
        raise ValueError("Query scores and predictions must match")
    if classes < 2 or min_count < 1:
        raise ValueError("classes/min_count must be valid positive values")
    for values in (primary_pred, fallback_pred, query_pred):
        if np.any((values < 0) | (values >= classes)):
            raise ValueError("Prediction outside known class range")
    mapped = np.empty_like(query)
    metadata = {}
    for class_index in range(classes):
        primary_reference = primary[primary_pred == class_index]
        fallback_reference = fallback[fallback_pred == class_index]
        if len(primary_reference) >= min_count:
            class_reference = primary_reference
            source = "threshold_id"
        elif len(fallback_reference) >= min_count:
            class_reference = fallback_reference
            source = "pooled_id_fallback"
        else:
            raise ValueError(
                f"Class {class_index} has insufficient primary and fallback references"
            )
        metadata[class_index] = {
            "primary_count": int(len(primary_reference)),
            "used_count": int(len(class_reference)),
            "source": source,
        }
        mask = query_pred == class_index
        if np.any(mask):
            mapped[mask] = empirical_id_cdf(class_reference, query[mask])
    return mapped, metadata


def calibrated_boundary_margin(
    calibrated_scores, raw_scores, predictions, class_boundaries, raw_threshold
):
    """Return a single calibrated margin with exact raw-boundary tie breaking."""
    calibrated = _finite_vector(calibrated_scores, "calibrated_scores")
    raw = _finite_vector(raw_scores, "raw_scores")
    pred = np.asarray(predictions, dtype=np.int64)
    boundaries = _finite_vector(class_boundaries, "class_boundaries")
    if len(raw) != len(calibrated) or len(pred) != len(calibrated):
        raise ValueError("Calibrated, raw, and prediction vectors must match")
    if np.any((pred < 0) | (pred >= len(boundaries))):
        raise ValueError("Prediction outside class-boundary range")
    if not np.isfinite(raw_threshold):
        raise ValueError("raw_threshold must be finite")
    margin = calibrated - boundaries[pred]
    tied = margin == 0.0
    margin[tied & (raw < raw_threshold)] = np.nextafter(0.0, -1.0)
    margin[tied & (raw > raw_threshold)] = np.nextafter(0.0, 1.0)
    return margin


def energy_known_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Temperature-scaled log-sum-exp with the ID-like score orientation."""
    values = np.asarray(logits)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("logits must be a finite [N, K] matrix with K >= 2")
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    tensor = torch.as_tensor(values, dtype=torch.float64)
    return (
        temperature * torch.logsumexp(tensor / temperature, dim=1)
    ).numpy().astype(np.float64)


def metric_gate(candidate: dict, reference: dict, k1_tolerance: float = 0.005) -> dict:
    """Predeclared multi-metric gate for a development-fold fusion."""
    checks = {
        "macro_far_not_worse": candidate["macro_far"] <= reference["macro_far"],
        "macro_auroc_not_worse": (
            candidate["macro_auroc_id_positive"]
            >= reference["macro_auroc_id_positive"]
        ),
        "fpr95_not_worse": (
            candidate["standard_fpr95"] <= reference["standard_fpr95"]
        ),
        "k1_f1_within_tolerance": (
            candidate["macro_f1_k1"]
            >= reference["macro_f1_k1"] - k1_tolerance
        ),
    }
    return {"passed": bool(all(checks.values())), "checks": checks}


def entropy_expert_gate(
    candidate: dict,
    entropy: dict,
    expert: dict,
    far_gain: float = 0.01,
    endpoint_tolerance: float = 0.005,
) -> dict:
    """Frozen two-endpoint gate for OE Entropy--OvR fusion.

    The candidate must materially improve FAR over the entropy endpoint while
    preserving its other primary metrics.  It may trade at most 0.5 percentage
    points against the OvR expert endpoint on FAR and K+1 F1.
    """
    vs_entropy = {
        "macro_far_improves_1pp": (
            candidate["macro_far"] <= entropy["macro_far"] - far_gain
        ),
        "macro_auroc_not_worse": (
            candidate["macro_auroc_id_positive"]
            >= entropy["macro_auroc_id_positive"]
        ),
        "fpr95_not_worse": (
            candidate["standard_fpr95"] <= entropy["standard_fpr95"]
        ),
        "k1_f1_within_0p5pp": (
            candidate["macro_f1_k1"]
            >= entropy["macro_f1_k1"] - endpoint_tolerance
        ),
    }
    vs_expert = {
        "macro_far_within_0p5pp": (
            candidate["macro_far"] <= expert["macro_far"] + endpoint_tolerance
        ),
        "macro_auroc_not_worse": (
            candidate["macro_auroc_id_positive"]
            >= expert["macro_auroc_id_positive"]
        ),
        "fpr95_not_worse": (
            candidate["standard_fpr95"] <= expert["standard_fpr95"]
        ),
        "k1_f1_within_0p5pp": (
            candidate["macro_f1_k1"]
            >= expert["macro_f1_k1"] - endpoint_tolerance
        ),
    }
    return {
        "passed": bool(all(vs_entropy.values()) and all(vs_expert.values())),
        "vs_entropy": vs_entropy,
        "vs_expert": vs_expert,
    }


def four_metric_reference_gate(
    candidate: dict, reference: dict, tolerance: float = 0.005
) -> dict:
    """Require three wins and no material loss versus a historical reference."""
    signed_improvements = {
        "macro_far": reference["macro_far"] - candidate["macro_far"],
        "macro_auroc_id_positive": (
            candidate["macro_auroc_id_positive"]
            - reference["macro_auroc_id_positive"]
        ),
        "standard_fpr95": (
            reference["standard_fpr95"] - candidate["standard_fpr95"]
        ),
        "macro_f1_k1": candidate["macro_f1_k1"] - reference["macro_f1_k1"],
    }
    checks = {
        "at_least_three_strict_wins": (
            sum(value > 0.0 for value in signed_improvements.values()) >= 3
        ),
        "no_metric_loses_over_0p5pp": (
            min(signed_improvements.values()) >= -tolerance
        ),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "signed_improvements": signed_improvements,
    }

def material_improvement_gate(
    candidate: dict,
    reference: dict,
    far_gain: float = 0.01,
    k1_tolerance: float = 0.005,
) -> dict:
    """Require a material FAR gain while preserving three other primary metrics."""
    checks = {
        "macro_far_improves_1pp": (
            candidate["macro_far"] <= reference["macro_far"] - far_gain
        ),
        "macro_auroc_not_worse": (
            candidate["macro_auroc_id_positive"]
            >= reference["macro_auroc_id_positive"]
        ),
        "fpr95_not_worse": (
            candidate["standard_fpr95"] <= reference["standard_fpr95"]
        ),
        "k1_f1_within_0p5pp": (
            candidate["macro_f1_k1"]
            >= reference["macro_f1_k1"] - k1_tolerance
        ),
    }
    return {"passed": bool(all(checks.values())), "checks": checks}
