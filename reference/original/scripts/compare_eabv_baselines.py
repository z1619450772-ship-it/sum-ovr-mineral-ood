#!/usr/bin/env python
"""Build a cross-fold mean table for EABV and recorded baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "macro_far",
    "macro_auroc_id_positive",
    "standard_fpr95",
    "macro_f1_k1",
)
ID_METHODS = (
    "teacher_msp",
    "teacher_maxlogit",
    "teacher_negative_entropy",
    "teacher_energy",
    "teacher_react_energy",
    "ocl_single",
    "ovr_id_only_teacherpred",
)
EABV_METHODS = (
    "oe_hacm_recomputed",
    "predicted_class_knn50_percentile",
    "oe_hacm_predicted_class_knn_min",
    "rethresholded_three_branch_ablation",
    "energy_anchored_bounded_oe_hacm_knn_veto",
)


def _load(paths):
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-results", nargs=3, type=Path, required=True)
    parser.add_argument("--eabv-results", nargs=3, type=Path, required=True)
    args = parser.parse_args()
    id_payloads = _load(args.id_results)
    eabv_payloads = _load(args.eabv_results)
    id_by_fold = {payload["config"]["fold"]: payload for payload in id_payloads}
    eabv_by_fold = {payload["config"]["fold"]: payload for payload in eabv_payloads}
    if set(id_by_fold) != {"fold1", "fold2", "fold3"} or set(eabv_by_fold) != set(id_by_fold):
        raise RuntimeError("Both result groups must contain Fold1, Fold2, and Fold3")

    table = {}
    for method in ID_METHODS:
        rows = [id_by_fold[fold]["methods"][method] for fold in sorted(id_by_fold)]
        table[method] = {
            metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS
        }
    for method in EABV_METHODS:
        rows = [eabv_by_fold[fold]["methods"][method] for fold in sorted(eabv_by_fold)]
        table[method] = {
            metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS
        }
    print(json.dumps(table, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
