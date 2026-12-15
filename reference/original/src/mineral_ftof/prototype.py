from __future__ import annotations

import numpy as np


def _finite_matrix(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a non-empty finite matrix")
    return array


def l2_normalize(values, eps: float = 1e-12) -> np.ndarray:
    """Row-normalize a finite feature matrix."""
    array = _finite_matrix(values, "values")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= eps):
        raise ValueError("Feature matrix contains a near-zero row")
    return array / norms


def fit_cosine_prototypes(features, labels, classes: int) -> tuple[np.ndarray, dict[int, int]]:
    """Fit one unit-norm mean direction per known class using ID data only."""
    normalized = l2_normalize(features)
    target = np.asarray(labels, dtype=np.int64)
    if target.ndim != 1 or len(target) != len(normalized):
        raise ValueError("Features and labels must have identical length")
    if classes < 2 or np.any((target < 0) | (target >= classes)):
        raise ValueError("Labels/classes are invalid")
    prototypes = np.empty((classes, normalized.shape[1]), dtype=np.float64)
    counts = {}
    for class_index in range(classes):
        selected = normalized[target == class_index]
        counts[class_index] = int(len(selected))
        if not len(selected):
            raise ValueError(f"Class {class_index} has no prototype samples")
        mean = selected.mean(axis=0, keepdims=True)
        prototypes[class_index] = l2_normalize(mean)[0]
    return prototypes, counts


def predicted_prototype_cosine(features, predictions, prototypes) -> np.ndarray:
    """Cosine similarity to the prototype selected by the predicted known class."""
    normalized = l2_normalize(features)
    centers = _finite_matrix(prototypes, "prototypes")
    predicted = np.asarray(predictions, dtype=np.int64)
    if predicted.ndim != 1 or len(predicted) != len(normalized):
        raise ValueError("Features and predictions must have identical length")
    if centers.shape[1] != normalized.shape[1]:
        raise ValueError("Feature and prototype dimensions differ")
    if np.any((predicted < 0) | (predicted >= len(centers))):
        raise ValueError("Prediction outside prototype range")
    return np.einsum("nd,nd->n", normalized, centers[predicted])
