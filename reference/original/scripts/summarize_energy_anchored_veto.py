#!/usr/bin/env python
"""Summarize cross-fold EABV gains and sample-level veto explanations."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


METRICS = (
    "macro_far",
    "macro_auroc_id_positive",
    "standard_fpr95",
    "macro_f1_k1",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    fold_rows = []
    explanations = {}
    for result in args.results:
        payload = json.loads(result.read_text(encoding="utf-8"))
        fold = payload["config"]["fold"]
        baseline = payload["methods"]["id_energy_raw"]
        candidate = payload["methods"][payload["primary_method"]]
        fold_rows.append({
            "fold": fold,
            "baseline": {key: baseline[key] for key in METRICS},
            "candidate": {key: candidate[key] for key in METRICS},
            "candidate_minus_baseline": {
                key: candidate[key] - baseline[key] for key in METRICS
            },
            "threshold_id_acceptance": candidate["threshold_id_acceptance"],
            "ood_classes_strictly_lower_far": sum(
                candidate["per_class_far"][label] < baseline["per_class_far"][label]
                for label in baseline["per_class_far"]
            ),
            "ood_classes_total": len(baseline["per_class_far"]),
        })
        evidence = list(csv.DictReader(
            (result.parent / "energy_anchored_veto_evidence.csv").open(encoding="utf-8")
        ))
        role_stats = {}
        for role in ("test_id", "ood_test"):
            rows = [row for row in evidence if row["role"] == role]
            energy_accept = np.asarray([
                float(row["energy_anchor_margin"]) >= 0.0 for row in rows
            ])
            final_accept = np.asarray([row["accepted_as_id"] == "True" for row in rows])
            extra_veto = energy_accept & ~final_accept
            role_stats[role] = {
                "samples": len(rows),
                "energy_acceptance": float(energy_accept.mean()),
                "final_acceptance": float(final_accept.mean()),
                "extra_veto_rate": float(np.mean(extra_veto)),
                "auxiliary_limiting_counts": dict(Counter(
                    row["auxiliary_limiting_evidence"]
                    for row, vetoed in zip(rows, extra_veto)
                    if vetoed
                )),
            }
        explanations[fold] = role_stats

    means = {}
    for endpoint in ("baseline", "candidate"):
        means[endpoint] = {
            key: float(np.mean([row[endpoint][key] for row in fold_rows]))
            for key in METRICS
        }
    means["candidate_minus_baseline"] = {
        key: means["candidate"][key] - means["baseline"][key]
        for key in METRICS
    }
    print(json.dumps({
        "folds": fold_rows,
        "three_fold_means": means,
        "explanations": explanations,
    }, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
