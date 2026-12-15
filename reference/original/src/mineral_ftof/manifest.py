from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .protocol import FOLDS, IMAGE_EXTENSIONS, ROLES, ROLE_CUTS, canonical_label, source_group


def _images(class_dir: Path) -> list[Path]:
    return sorted(
        (p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _partition_entries(
    root: Path,
    partition: str,
    global_hashes: dict[str, tuple[str, str, Path]],
) -> tuple[list[tuple[str, Path, str]], dict[str, int]]:
    """Scan once and co-group byte-identical files before role hashing."""
    raw: list[tuple[str, Path, str, str]] = []
    by_content: dict[tuple[str, str], list[tuple[Path, str]]] = defaultdict(list)
    for class_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        label = canonical_label(class_dir.name)
        for path in _images(class_dir):
            content_hash = _file_sha256(path)
            previous = global_hashes.get(content_hash)
            if previous is not None and (previous[0], previous[1]) != (partition, label):
                raise RuntimeError(
                    "Byte-identical image occurs across partitions or labels: "
                    f"{previous[2]} ({previous[0]}/{previous[1]}) vs "
                    f"{path} ({partition}/{label})"
                )
            global_hashes.setdefault(content_hash, (partition, label, path))
            original_group = source_group(path)
            raw.append((label, path, content_hash, original_group))
            by_content[(label, content_hash)].append((path, original_group))

    canonical_groups: dict[Path, str] = {}
    duplicate_groups = 0
    reassigned_files = 0
    for items in by_content.values():
        canonical = min(group for _, group in items)
        for path, group in items:
            canonical_groups[path] = canonical
            reassigned_files += int(group != canonical)
        duplicate_groups += int(len(items) > 1)
    entries = [(label, path, canonical_groups[path]) for label, path, _, _ in raw]
    return entries, {
        "exact_duplicate_groups": duplicate_groups,
        "content_group_reassignments": reassigned_files,
    }


def _unit_hash(namespace: str, label: str, group: str) -> float:
    token = f"{namespace}\0{label}\0{group}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
    return value / float(2**64)


def _role(value: float) -> str:
    for role, cut in zip(ROLES, ROLE_CUTS):
        if value < cut:
            return role
    return ROLES[-1]


def verify_manifest_lock(manifest_path: Path, fold: str) -> dict:
    """Fail closed if a manifest differs from its audited lock file."""
    lock_path = manifest_path.parent / "manifest_lock.json"
    if not manifest_path.is_file() or not lock_path.is_file():
        raise FileNotFoundError("Manifest and manifest_lock.json are both required")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if fold not in lock.get("folds", {}):
        raise RuntimeError(f"Fold {fold} is absent from manifest lock")
    expected_name = lock["folds"][fold].get("manifest")
    expected_hash = lock["folds"][fold].get("sha256")
    actual_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_path.name != expected_name or actual_hash != expected_hash:
        raise RuntimeError(
            f"Manifest lock mismatch for {fold}: expected {expected_name}/{expected_hash}, "
            f"got {manifest_path.name}/{actual_hash}"
        )
    audit = lock.get("duplicate_audit", {})
    if not {"ID", "Train_OOD"}.issubset(audit):
        raise RuntimeError("Manifest lock lacks the exact-duplicate audit")
    if not str(lock.get("forbidden_score_root", "")).endswith("/Test_OOD"):
        raise RuntimeError("Manifest lock does not identify Test_OOD as forbidden")
    return lock


def build_manifests(data_root: Path, output_dir: Path, namespace: str = "ftof-pilot-v0.1") -> dict:
    data_root = data_root.resolve()
    id_root = data_root / "ID"
    aux_root = data_root / "Train_OOD"
    forbidden = data_root / "Test_OOD"
    if not id_root.is_dir() or not aux_root.is_dir():
        raise FileNotFoundError("data_root must contain ID and Train_OOD directories")
    if forbidden.resolve() in {id_root.resolve(), aux_root.resolve()}:
        raise RuntimeError("Test_OOD cannot be used as ID or Aux")

    output_dir.mkdir(parents=True, exist_ok=True)
    global_hashes: dict[str, tuple[str, str, Path]] = {}
    id_entries, id_duplicate_audit = _partition_entries(id_root, "ID", global_hashes)
    aux_entries, aux_duplicate_audit = _partition_entries(
        aux_root, "Train_OOD", global_hashes
    )
    all_labels = sorted({label for label, _, _ in id_entries})
    summary: dict[str, dict] = {}

    for fold, heldout in FOLDS.items():
        heldout_set = set(heldout)
        kept = sorted(set(all_labels) - heldout_set)
        label_to_idx = {name: idx for idx, name in enumerate(kept)}
        rows: list[dict[str, str | int]] = []

        for label, path, group in id_entries:
            role = "ood_test" if label in heldout_set else _role(
                _unit_hash(f"{namespace}:{fold}", label, group)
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

    lock = {
        "protocol": namespace,
        "data_root": str(data_root),
        "forbidden_score_root": str(forbidden),
        "note": "No Test_OOD image is included. Fold1-3 are consumed development folds.",
        "duplicate_audit": {
            "ID": id_duplicate_audit,
            "Train_OOD": aux_duplicate_audit,
        },
        "folds": summary,
    }
    lock_path = output_dir / "manifest_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    return lock

