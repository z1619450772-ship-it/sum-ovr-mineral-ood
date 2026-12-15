#!/usr/bin/env python
"""Read-only score screen from frozen EABV sample evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from mineral_ftof.metrics import standard_fpr95
from mineral_ftof.safeguard import one_sided_veto_margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    for result in args.results:
        payload = json.loads(result.read_text(encoding="utf-8"))
        candidate_name = payload["primary_method"]
        candidate = payload["methods"][candidate_name]
        evidence_path = result.parent / "energy_anchored_veto_evidence.csv"
        rows = list(csv.DictReader(evidence_path.open(encoding="utf-8")))
        threshold = float(payload["config"]["auxiliary_veto_threshold"])
        energy = np.asarray([float(row["energy_anchor_margin"]) for row in rows])
        auxiliary = np.asarray([float(row["auxiliary_joint_id_score"]) for row in rows])
        scores = one_sided_veto_margin(energy, auxiliary, threshold)
        roles = np.asarray([row["role"] for row in rows])
        labels = np.asarray([row["true_group"] for row in rows])
        saved_acceptance = np.asarray([row["accepted_as_id"] == "True" for row in rows])
        if not np.array_equal(scores >= 0.0, saved_acceptance):
            raise RuntimeError("One-sided score changed a frozen EABV decision")
        id_scores = scores[roles == "test_id"]
        ood_scores = scores[roles == "ood_test"]
        ood_labels = labels[roles == "ood_test"]
        per_class_auroc = [
            roc_auc_score(
                np.r_[np.ones(len(id_scores)), np.zeros(np.sum(ood_labels == label))],
                np.r_[id_scores, ood_scores[ood_labels == label]],
            )
            for label in sorted(set(ood_labels))
        ]
        print(json.dumps({
            "fold": payload["config"]["fold"],
            "macro_far": candidate["macro_far"],
            "macro_auroc_id_positive": float(np.mean(per_class_auroc)),
            "standard_fpr95": standard_fpr95(id_scores, ood_scores),
            "macro_f1_k1": candidate["macro_f1_k1"],
            "decision_equivalent_to_eabv": True,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
