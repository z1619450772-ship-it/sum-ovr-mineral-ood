#!/usr/bin/env python
"""Exploratory, no-training audit of ID-only and OE score complementarity.

This script deliberately calibrates the operating threshold on ``test_id``
because the saved evidence tables do not contain Threshold-ID rows.  Its
numbers are therefore *diagnostic only*: they may screen fixed fusion rules,
but they must never be reported as protocol-compliant results.  Any surviving
rule has to be rerun from checkpoints with Calibration-ID and Threshold-ID.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from mineral_ftof.data import read_manifest
from mineral_ftof.metrics import evaluate_method


def read_index(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {(row["role"], row["path"]): row for row in rows}
    if len(indexed) != len(rows):
        raise RuntimeError(f"Duplicate role/path rows in {path}")
    return indexed


def finite_column(rows, name: str) -> np.ndarray:
    values = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise RuntimeError(f"Invalid {name} values")
    return values


def score_rules(id_energy: np.ndarray, oe_entropy: np.ndarray):
    eps = np.finfo(np.float64).tiny
    yield "id_energy", id_energy
    yield "oe_entropy", oe_entropy
    yield "mean", 0.5 * (id_energy + oe_entropy)
    yield "geometric", np.sqrt(np.maximum(id_energy, eps) * np.maximum(oe_entropy, eps))
    yield "harmonic", 2.0 / (1.0 / np.maximum(id_energy, eps) + 1.0 / np.maximum(oe_entropy, eps))
    yield "minimum", np.minimum(id_energy, oe_entropy)
    yield "maximum", np.maximum(id_energy, oe_entropy)
    for weight in (0.25, 0.75):
        yield f"mean_id{weight:.2f}", weight * id_energy + (1.0 - weight) * oe_entropy
    mean = 0.5 * (id_energy + oe_entropy)
    disagreement = np.abs(id_energy - oe_entropy)
    for penalty in (0.10, 0.25, 0.50):
        yield f"consensus_l{penalty:.2f}", mean - penalty * disagreement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id-evidence", type=Path, required=True)
    parser.add_argument("--oe-evidence", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    id_rows = read_index(args.id_evidence)
    oe_rows = read_index(args.oe_evidence)
    if id_rows.keys() != oe_rows.keys():
        raise RuntimeError("Evidence tables do not contain identical samples")
    for key in id_rows:
        if id_rows[key]["true_group"] != oe_rows[key]["true_group"]:
            raise RuntimeError(f"Ground-truth mismatch at {key}")

    by_role: dict[str, list[tuple[dict[str, str], dict[str, str]]]] = {}
    for key in sorted(id_rows):
        by_role.setdefault(key[0], []).append((id_rows[key], oe_rows[key]))
    if set(by_role) != {"test_id", "ood_test"}:
        raise RuntimeError(f"Unexpected roles: {sorted(by_role)}")

    manifest_rows = read_manifest(args.manifest)
    classes = sorted({row["label"] for row in manifest_rows if row["role"] == "train_id"})
    class_to_idx = {name: index for index, name in enumerate(classes)}
    train_counts = {
        name: sum(row["role"] == "train_id" and row["label"] == name for row in manifest_rows)
        for name in classes
    }
    tail_classes = sorted(classes, key=lambda name: (train_counts[name], name))[
        : max(1, len(classes) // 3)
    ]

    role_arrays = {}
    for role, pairs in by_role.items():
        left = [pair[0] for pair in pairs]
        right = [pair[1] for pair in pairs]
        role_arrays[role] = {
            "energy": finite_column(left, "energy_id_quantile"),
            "entropy": finite_column(right, "entropy_id_quantile"),
            "names": np.asarray([row["true_group"] for row in left]),
            "true": np.asarray(
                [class_to_idx[row["true_group"]] for row in left], dtype=np.int64
            ) if role == "test_id" else None,
            "pred": np.asarray(
                [class_to_idx[row["teacher_class"]] for row in left], dtype=np.int64
            ),
        }

    id_candidates = dict(score_rules(role_arrays["test_id"]["energy"], role_arrays["test_id"]["entropy"]))
    ood_candidates = dict(score_rules(role_arrays["ood_test"]["energy"], role_arrays["ood_test"]["entropy"]))
    print("WARNING: exploratory threshold uses Test-ID; do not report these numbers.")
    for name in id_candidates:
        threshold = float(np.quantile(id_candidates[name], 0.05))
        metric = evaluate_method(
            name,
            id_candidates[name],
            id_candidates[name],
            ood_candidates[name],
            role_arrays["ood_test"]["names"],
            role_arrays["test_id"]["true"],
            role_arrays["test_id"]["pred"],
            role_arrays["ood_test"]["pred"],
            threshold,
            classes,
            tail_classes,
        )
        print(
            f"{name:18s} FAR={metric['macro_far']:.6f} "
            f"AUROC={metric['macro_auroc_id_positive']:.6f} "
            f"FPR95={metric['standard_fpr95']:.6f} "
            f"F1={metric['macro_f1_k1']:.6f} "
            f"IDacc={metric['id_accuracy']:.6f}"
        )


if __name__ == "__main__":
    main()
