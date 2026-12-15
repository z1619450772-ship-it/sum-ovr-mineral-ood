#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from mineral_ftof.manifest import (
    _partition_entries,
    _role,
    _unit_hash,
)
from mineral_ftof.protocol import FOLDS, ROLES, ROLE_CUTS


TRAIN_OOD_CLASSES = {
    "Apatite",
    "Barite",
    "Dolomite",
    "Molybdenite",
    "Muscovite",
    "Rutile",
    "Spinel",
    "Titanite",
    "Vesuvianite",
    "Zircon",
}

TEST_OOD_CLASSES = {
    "Adularia",
    "Aegirine",
    "Amber",
    "Biotite",
    "Boracite",
    "Calcite",
    "Celestine",
    "Goethite",
    "Gypsum",
    "Niccolite",
    "Scheelite",
    "Selenium",
    "Turquoise",
    "Whewellite",
    "Zeolite",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--namespace", type=str, default="ftof-v23-literature")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    id_root = data_root / "ID"
    aux_root = data_root / "Train_OOD"
    test_root = data_root / "Test_OOD"

    for required in (id_root, aux_root, test_root):
        if not required.is_dir():
            raise FileNotFoundError(f"Missing required data root: {required}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    global_hashes: dict[str, tuple[str, str, Path]] = {}
    id_entries, id_duplicate_audit = _partition_entries(id_root, "ID", global_hashes)
    aux_entries, aux_duplicate_audit = _partition_entries(aux_root, "Train_OOD", global_hashes)
    test_entries, test_duplicate_audit = _partition_entries(test_root, "Test_OOD", global_hashes)

    id_labels = {label for label, _, _ in id_entries}
    aux_labels = {label for label, _, _ in aux_entries}
    test_labels = {label for label, _, _ in test_entries}

    if aux_labels != TRAIN_OOD_CLASSES:
        raise RuntimeError(
            "Train_OOD classes do not match the frozen v23 selection: "
            f"expected {sorted(TRAIN_OOD_CLASSES)}, got {sorted(aux_labels)}"
        )
    if test_labels != TEST_OOD_CLASSES:
        raise RuntimeError(
            "Test_OOD classes do not match the frozen v23 selection: "
            f"expected {sorted(TEST_OOD_CLASSES)}, got {sorted(test_labels)}"
        )

    overlaps = {
        "id_train_ood": id_labels & aux_labels,
        "id_test_ood": id_labels & test_labels,
        "train_test_ood": aux_labels & test_labels,
    }
    if any(overlaps.values()):
        raise RuntimeError(
            "Species-level partition overlap detected. "
            "ID, Train_OOD, and Test_OOD must be disjoint. "
            f"overlaps={ {k: sorted(v) for k, v in overlaps.items()} }"
        )

    summary: dict[str, dict] = {}
    for fold, heldout in FOLDS.items():
        heldout_set = set(heldout)
        all_labels = sorted({label for label, _, _ in id_entries})
        kept = sorted(set(all_labels) - heldout_set)
        label_to_idx = {name: idx for idx, name in enumerate(kept)}
        rows: list[dict[str, str | int]] = []

        for label, path, group in id_entries:
            role = "ood_test" if label in heldout_set else _role(
                _unit_hash(f"{args.namespace}:{fold}", label, group)
            )
            rows.append({
                "fold": fold,
                "role": role,
                "label": label,
                "label_idx": label_to_idx.get(label, -1),
                "relative_path": path.relative_to(data_root).as_posix(),
                "source_group": group,
                "bytes": path.stat().st_size,
            })

        for label, path, group in aux_entries:
            rows.append({
                "fold": fold,
                "role": "train_aux",
                "label": label,
                "label_idx": -1,
                "relative_path": path.relative_to(data_root).as_posix(),
                "source_group": group,
                "bytes": path.stat().st_size,
            })

        manifest_path = output_dir / f"{fold}.csv"
        fields = ["fold", "role", "label", "label_idx", "relative_path", "source_group", "bytes"]
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            import csv

            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        counts = Counter(str(row["role"]) for row in rows)
        summary[fold] = {
            "manifest": manifest_path.name,
            "sha256": digest,
            "known_classes": kept,
            "heldout_classes": heldout,
            "counts": dict(sorted(counts.items())),
        }

    partition_counts = {
        "ID": Counter(label for label, _, _ in id_entries),
        "Train_OOD": Counter(label for label, _, _ in aux_entries),
        "Test_OOD": Counter(label for label, _, _ in test_entries),
    }
    lock = {
        "protocol": args.namespace,
        "data_root": str(data_root),
        "forbidden_score_root": str(test_root),
        "note": (
            "Literature-style species-disjoint partition. "
            "Test_OOD is forbidden and absent from all manifests."
        ),
        "disjoint_species_audit": {k: sorted(v) for k, v in overlaps.items()},
        "duplicate_audit": {
            "ID": id_duplicate_audit,
            "Train_OOD": aux_duplicate_audit,
            "Test_OOD": test_duplicate_audit,
        },
        "partition_class_counts": {
            part: {label: int(count) for label, count in sorted(counter.items())}
            for part, counter in partition_counts.items()
        },
        "folds": summary,
    }
    lock_path = output_dir / "manifest_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(lock, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

