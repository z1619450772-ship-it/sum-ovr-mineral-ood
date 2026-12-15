from __future__ import annotations

import hashlib

import numpy as np


def exponentiated_logits(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("logits must be a 2D array")
    return np.exp(np.clip(values, -80.0, 80.0))


def global_log_energy(logits: np.ndarray) -> np.ndarray:
    energy = exponentiated_logits(logits).sum(axis=1)
    return np.log(np.maximum(energy, np.finfo(np.float64).tiny))


def initial_outlier_distribution(
    aux_logits: np.ndarray,
    aux_labels=None,
    class_balanced: bool = False,
) -> np.ndarray:
    energy = exponentiated_logits(aux_logits)
    if not class_balanced:
        return energy.mean(axis=0)
    if aux_labels is None:
        raise ValueError("aux_labels are required for class-balanced initialization")
    labels = np.asarray(aux_labels).astype(str)
    if len(labels) != len(energy):
        raise ValueError("aux_labels and aux_logits must have identical length")
    class_means = [energy[labels == name].mean(axis=0) for name in sorted(set(labels))]
    return np.stack(class_means).mean(axis=0)


def calibrated_log_energy(logits: np.ndarray, outlier_distribution: np.ndarray) -> np.ndarray:
    energy = exponentiated_logits(logits)
    outlier_distribution = np.asarray(outlier_distribution, dtype=np.float64)
    if outlier_distribution.shape != (energy.shape[1],):
        raise ValueError("outlier distribution must have one value per ID class")
    calibrated = (energy / (1.0 + outlier_distribution)).sum(axis=1)
    return np.log(np.maximum(calibrated, np.finfo(np.float64).tiny))


def fit_energy_filter(train_id_logits: np.ndarray, alpha: float = 3.0) -> dict:
    raw = global_log_energy(train_id_logits)
    mean = float(raw.mean())
    std = float(raw.std(ddof=1))
    return {"mean": mean, "std": std, "alpha": float(alpha), "threshold": mean - alpha * std}


def stable_hash_order(paths, namespace: str) -> np.ndarray:
    keys = []
    for index, path in enumerate(paths):
        digest = hashlib.sha256(f"{namespace}\0{path}".encode("utf-8")).digest()
        keys.append((digest, index))
    return np.asarray([index for _, index in sorted(keys)], dtype=np.int64)


def doda_stream(
    logits: np.ndarray,
    initial_distribution: np.ndarray,
    energy_filter: dict,
    order=None,
) -> tuple[np.ndarray, dict]:
    """Official-style DODA: update Pout only with raw-energy-filtered samples.

    The predicted-OOD counter starts at zero, matching Eq. (4): the initial
    auxiliary distribution is a prior and subsequent accepted pseudo-OOD
    samples form an online mean. Scores are returned in original sample order.
    """
    values = np.asarray(logits, dtype=np.float64)
    energy = exponentiated_logits(values)
    raw_log_energy = np.log(np.maximum(energy.sum(axis=1), np.finfo(np.float64).tiny))
    if order is None:
        order = np.arange(len(values), dtype=np.int64)
    order = np.asarray(order, dtype=np.int64)
    if sorted(order.tolist()) != list(range(len(values))):
        raise ValueError("order must be a permutation of sample indices")
    state = np.asarray(initial_distribution, dtype=np.float64).copy()
    if state.shape != (values.shape[1],):
        raise ValueError("initial_distribution shape mismatch")
    scores = np.empty(len(values), dtype=np.float64)
    updates = np.zeros(len(values), dtype=bool)
    count = 0
    threshold = float(energy_filter["threshold"])
    for index in order:
        if raw_log_energy[index] < threshold:
            state = (count * state + energy[index]) / (count + 1)
            count += 1
            updates[index] = True
        calibrated = (energy[index] / (1.0 + state)).sum()
        scores[index] = np.log(max(calibrated, np.finfo(np.float64).tiny))
    return scores, {
        "updates": int(count),
        "update_fraction": float(count / max(len(values), 1)),
        "final_distribution": state.tolist(),
        "filter_threshold": threshold,
    }

