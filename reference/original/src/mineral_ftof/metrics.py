from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def standard_fpr95(id_scores, ood_scores) -> float:
    # Convert ID-like score into OOD-positive score.
    y = np.r_[np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)]
    score = -np.r_[id_scores, ood_scores]
    fpr, tpr, _ = roc_curve(y, score)
    valid = np.flatnonzero(tpr >= 0.95)
    return float(fpr[valid[0]]) if valid.size else 1.0


def oscr(id_scores, id_true, id_pred, ood_scores) -> float:
    id_scores = np.asarray(id_scores); ood_scores = np.asarray(ood_scores)
    correct = np.asarray(id_true) == np.asarray(id_pred)
    thresholds = np.r_[np.inf, np.unique(np.r_[id_scores, ood_scores])[::-1], -np.inf]
    ccr = np.array([np.mean(correct & (id_scores >= t)) for t in thresholds])
    fpr = np.array([np.mean(ood_scores >= t) for t in thresholds])
    order = np.argsort(fpr)
    return float(np.trapz(ccr[order], fpr[order]))


def evaluate_method(name, threshold_scores, id_scores, ood_scores, ood_labels,
                    id_true, id_pred, ood_pred, threshold, class_names, tail_classes):
    threshold_scores = np.asarray(threshold_scores, dtype=np.float64)
    id_scores = np.asarray(id_scores, dtype=np.float64)
    ood_scores = np.asarray(ood_scores, dtype=np.float64)
    ood_labels = np.asarray(ood_labels)
    id_true = np.asarray(id_true, dtype=int); id_pred = np.asarray(id_pred, dtype=int)
    ood_pred = np.asarray(ood_pred, dtype=int)
    if len(id_true) != len(id_scores) or len(id_pred) != len(id_scores):
        raise ValueError("ID labels, predictions, and scores must have identical length")
    if len(ood_labels) != len(ood_scores) or len(ood_pred) != len(ood_scores):
        raise ValueError("OOD labels, predictions, and scores must have identical length")
    if not len(threshold_scores) or not len(id_scores) or not len(ood_scores):
        raise ValueError("Threshold-ID, Test-ID, and OOD score arrays must be non-empty")
    if not all(np.isfinite(x).all() for x in (threshold_scores, id_scores, ood_scores)):
        raise ValueError("All confidence scores must be finite")
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    accepted_id = id_scores >= threshold
    accepted_ood = ood_scores >= threshold

    per_class_far = {label: float(np.mean(accepted_ood[ood_labels == label])) for label in sorted(set(ood_labels))}
    per_class_auroc = {
        label: float(roc_auc_score(
            np.r_[np.ones(len(id_scores)), np.zeros(np.sum(ood_labels == label))],
            np.r_[id_scores, ood_scores[ood_labels == label]],
        )) for label in sorted(set(ood_labels))
    }
    fars = np.array(list(per_class_far.values()), dtype=np.float64)
    aurocs = np.array(list(per_class_auroc.values()), dtype=np.float64)
    combination_far = [float(np.mean(c)) for c in itertools.combinations(fars.tolist(), min(4, len(fars)))]

    per_id_k1 = []
    for idx in range(len(class_names)):
        mask = id_true == idx
        if mask.any():
            per_id_k1.append(float(np.mean(accepted_id[mask] & (id_pred[mask] == idx))))
    tail_indices = [class_names.index(x) for x in tail_classes if x in class_names]
    tail_mask = np.isin(id_true, tail_indices)

    unknown = len(class_names)
    k1_true = np.r_[id_true, np.full(len(ood_scores), unknown)]
    k1_pred = np.r_[np.where(accepted_id, id_pred, unknown), np.where(accepted_ood, ood_pred, unknown)]
    binary_true = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    binary_score = np.r_[id_scores, ood_scores]

    return {
        "name": name,
        "threshold": float(threshold),
        "threshold_id_acceptance": float(np.mean(np.asarray(threshold_scores) >= threshold)),
        "macro_far": float(fars.mean()),
        "worst_class_far": float(fars.max()),
        "leave_easiest_ood_out_far": float((fars.sum() - fars.min()) / max(len(fars) - 1, 1)),
        "comb4_q95": float(np.quantile(combination_far, 0.95)),
        "macro_auroc_id_positive": float(aurocs.mean()),
        "micro_auroc_id_positive": float(roc_auc_score(binary_true, binary_score)),
        "standard_fpr95": standard_fpr95(id_scores, ood_scores),
        "aupr_in": float(average_precision_score(binary_true, binary_score)),
        "aupr_out": float(average_precision_score(1 - binary_true, -binary_score)),
        "id_accuracy": float(np.mean(id_pred == id_true)),
        "id_acceptance": float(accepted_id.mean()),
        "id_macro_k1": float(np.mean(per_id_k1)),
        "tail_acceptance": float(accepted_id[tail_mask].mean()) if tail_mask.any() else None,
        "macro_f1_k1": float(f1_score(k1_true, k1_pred, average="macro", zero_division=0)),
        "oscr": oscr(id_scores, id_true, id_pred, ood_scores),
        "per_class_far": per_class_far,
        "per_class_auroc": per_class_auroc,
    }

