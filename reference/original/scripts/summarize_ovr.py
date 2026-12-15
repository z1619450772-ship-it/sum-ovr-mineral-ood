#!/usr/bin/env python
"""Aggregate the locked OVR development runs without reading image data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = (
    "macro_far",
    "macro_auroc_id_positive",
    "macro_f1_k1",
    "standard_fpr95",
    "oscr",
    "tail_acceptance",
)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--candidate", default="ovr_hard_w0p2_teacherpred")
    parser.add_argument("--baseline", default="ocl_single")
    parser.add_argument("--output", type=Path,
                        default=project / "results" / "ovr_dev_summary.json")
    args = parser.parse_args()

    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.runs]
    folds = [item["config"]["fold"] for item in payloads]
    if len(folds) != len(set(folds)):
        raise ValueError("Every input must belong to a distinct fold")
    if any(item["config"].get("forbidden_test_ood") is not True for item in payloads):
        raise ValueError("All inputs must explicitly certify that Test_OOD was forbidden")

    output = {
        "evidence_level": "consumed-development frozen-feature three-fold summary",
        "candidate": args.candidate,
        "baseline": args.baseline,
        "folds": folds,
        "per_fold": {},
        "aggregate": {},
    }
    for fold, item in zip(folds, payloads):
        candidate = item["methods"][args.candidate]
        baseline = item["methods"][args.baseline]
        output["per_fold"][fold] = {
            metric: {
                "candidate": candidate[metric],
                "baseline": baseline[metric],
                "candidate_minus_baseline": candidate[metric] - baseline[metric],
            }
            for metric in METRICS
        }

    for metric in METRICS:
        candidate = np.asarray([
            item["methods"][args.candidate][metric] for item in payloads
        ], dtype=np.float64)
        baseline = np.asarray([
            item["methods"][args.baseline][metric] for item in payloads
        ], dtype=np.float64)
        delta = candidate - baseline
        output["aggregate"][metric] = {
            "candidate_mean": float(candidate.mean()),
            "candidate_std_population": float(candidate.std()),
            "baseline_mean": float(baseline.mean()),
            "baseline_std_population": float(baseline.std()),
            "paired_delta_mean": float(delta.mean()),
            "improved_folds": int(
                np.sum(delta < 0 if metric in {"macro_far", "standard_fpr95"} else delta > 0)
            ),
        }
    output["decision"] = {
        "far_gain_pp": -100 * output["aggregate"]["macro_far"]["paired_delta_mean"],
        "auroc_gain_pp": 100 * output["aggregate"]["macro_auroc_id_positive"][
            "paired_delta_mean"
        ],
        "k1_f1_gain_pp": 100 * output["aggregate"]["macro_f1_k1"]["paired_delta_mean"],
    }
    decision = output["decision"]
    decision["formal_lora_gate_passed"] = bool(
        decision["far_gain_pp"] >= 2.0
        and output["aggregate"]["macro_far"]["improved_folds"] >= 2
        and decision["auroc_gain_pp"] >= -0.5
        and decision["k1_f1_gain_pp"] >= -1.0
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["decision"], indent=2))
    print(f"result: {args.output}")


if __name__ == "__main__":
    main()
