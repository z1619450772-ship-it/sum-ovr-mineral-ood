from __future__ import annotations

import numpy as np


class IDReferenceECDF:
    def __init__(self):
        self.sorted_scores: np.ndarray | None = None

    def fit(self, scores) -> "IDReferenceECDF":
        values = np.asarray(scores, dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Calibration scores must be non-empty and finite")
        self.sorted_scores = np.sort(values)
        return self

    def transform(self, scores) -> np.ndarray:
        if self.sorted_scores is None:
            raise RuntimeError("ECDF must be fitted first")
        values = np.asarray(scores, dtype=np.float64)
        ranks = np.searchsorted(self.sorted_scores, values, side="right")
        return (ranks + 0.5) / (self.sorted_scores.size + 1.0)


def id_threshold(scores, acceptance: float = 0.95) -> float:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Threshold scores must be non-empty and finite")
    return float(np.quantile(values, 1.0 - acceptance, method="linear"))


def fixed_fusion(teacher_percentile, ocl_percentile) -> np.ndarray:
    a = np.asarray(teacher_percentile, dtype=np.float64)
    b = np.asarray(ocl_percentile, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Expert arrays must have identical shape")
    return 0.5 * a + 0.5 * b

