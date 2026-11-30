"""Selected research implementations, source-identical bodies; see release/source_provenance.json."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

def oscr_v2(id_score, labels, prediction, ood_score):
    a, b = np.asarray(id_score), np.asarray(ood_score)
    if not len(a) or not len(b):
        raise ValueError("OSCR needs nonempty ID and OOD arrays")
    values, inv = np.unique(np.r_[a, b], return_inverse=True)
    correct = np.asarray(labels) == np.asarray(prediction)
    ni = np.bincount(inv[:len(a)], weights=correct, minlength=len(values))
    no = np.bincount(inv[len(a):], minlength=len(values))
    ccr = np.r_[0., np.cumsum(ni[::-1]) / len(a)]
    fpr = np.r_[0., np.cumsum(no[::-1]) / len(b)]
    return float(np.trapz(ccr, fpr))

def fpr_at_95(positive, negative):
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    fpr, tpr, _ = roc_curve(y, np.r_[positive, negative], drop_intermediate=False)
    return float(fpr[np.flatnonzero(tpr >= .95)[0]])

def evaluate(scores, predictions, arrays, classes, train_counts, threshold, ood_role):
    a = np.asarray(scores['test_id'], dtype=float)
    b = np.asarray(scores[ood_role], dtype=float)
    th = np.asarray(scores['threshold_id'], dtype=float)
    if not all(len(v) and np.isfinite(v).all() for v in (a, b, th)):
        raise ValueError('Empty or non-finite score array')
    if not np.isfinite(threshold):
        raise ValueError('Non-finite threshold')
    y = arrays['test_id']['labels'].astype(int)
    p = np.asarray(predictions['test_id'], dtype=int)
    op = np.asarray(predictions[ood_role], dtype=int)
    ol = arrays[ood_role]['names']
    if len(y) != len(a) or len(p) != len(a) or len(op) != len(b) or len(ol) != len(b):
        raise ValueError('Prediction/score/label length mismatch')
    k = len(classes)
    if np.any((p < 0) | (p >= k)) or np.any((op < 0) | (op >= k)):
        raise ValueError('Prediction outside ID class range')
    ai, ao = a >= threshold, b >= threshold
    per_ood = {}
    for name in sorted(set(ol)):
        mask = ol == name
        per_ood[str(name)] = {
            'n': int(mask.sum()), 'accepted': int(ao[mask].sum()),
            'far': float(ao[mask].mean()),
            'auroc': float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(mask.sum())],
                                         np.r_[a, b[mask]])),
        }
    ordered = sorted(range(k), key=lambda c: (train_counts[classes[c]], classes[c]))
    tail, middle, head = np.array_split(ordered, 3)
    groups = {'tail': set(tail), 'middle': set(middle), 'head': set(head)}
    per_id = {}
    for i, name in enumerate(classes):
        m = y == i
        if not m.any():
            raise ValueError(f'No Test-ID examples for {name}')
        per_id[name] = {
            'n': int(m.sum()), 'train_n': train_counts[name],
            'closed_recall': float((p[m] == y[m]).mean()),
            'acceptance': float(ai[m].mean()),
            'correct_and_accepted': float((ai[m] & (p[m] == y[m])).mean()),
            'group': next(g for g, ids in groups.items() if i in ids),
        }
    group_metrics = {
        g: {key: float(np.mean([per_id[classes[i]][key] for i in ids]))
            for key in ('closed_recall', 'acceptance', 'correct_and_accepted')}
        for g, ids in groups.items() if ids
    }
    return {
        'threshold': float(threshold), 'threshold_id_acceptance': float((th >= threshold).mean()),
        'id_acceptance': float(ai.mean()), 'id_accuracy': float((p == y).mean()),
        'id_macro_recall': float(np.mean([v['closed_recall'] for v in per_id.values()])),
        'id_macro_correct_accepted': float(np.mean([v['correct_and_accepted'] for v in per_id.values()])),
        'accepted_id_error': float((p[ai] != y[ai]).mean()) if ai.any() else None,
        'macro_far': float(np.mean([v['far'] for v in per_ood.values()])),
        'micro_far': float(ao.mean()), 'worst_class_far': max(v['far'] for v in per_ood.values()),
        'macro_auroc': float(np.mean([v['auroc'] for v in per_ood.values()])),
        'micro_auroc': float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])),
        'fpr_id_at_ood95': fpr_at_95(-b, -a),
        'far_ood_at_id95_roc': fpr_at_95(a, b),
        'macro_f1_k1': float(f1_score(np.r_[y, np.full(len(b), k)],
                            np.r_[np.where(ai, p, k), np.where(ao, op, k)],
                            labels=np.arange(k + 1), average='macro', zero_division=0)),
        'oscr_v2': oscr_v2(a, y, p, b), 'per_ood': per_ood, 'per_id': per_id,
        'id_groups_macro': group_metrics,
    }
