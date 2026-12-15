import hashlib
import json
from pathlib import Path

import pytest

from mineral_ftof.manifest import _partition_entries, verify_manifest_lock


def make_file(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_exact_duplicates_with_different_names_share_canonical_group(tmp_path):
    root = tmp_path / "ID"
    first = root / "Quartz" / "100_0.jpg"
    second = root / "Quartz" / "900_1.jpg"
    third = root / "Quartz" / "901_0.jpg"
    make_file(first, b"same-image")
    make_file(second, b"same-image")
    make_file(third, b"different-image")

    entries, audit = _partition_entries(root, "ID", {})
    groups = {path.name: group for _, path, group in entries}
    assert groups["100_0.jpg"] == "100"
    assert groups["900_1.jpg"] == "100"
    assert groups["901_0.jpg"] == "901"
    assert audit == {"exact_duplicate_groups": 1, "content_group_reassignments": 1}


def test_exact_duplicate_across_labels_is_rejected(tmp_path):
    root = tmp_path / "ID"
    make_file(root / "Quartz" / "1_0.jpg", b"conflict")
    make_file(root / "Topaz" / "2_0.jpg", b"conflict")
    with pytest.raises(RuntimeError, match="across partitions or labels"):
        _partition_entries(root, "ID", {})


def test_exact_duplicate_across_id_and_aux_is_rejected(tmp_path):
    id_root = tmp_path / "ID"
    aux_root = tmp_path / "Train_OOD"
    make_file(id_root / "Quartz" / "1_0.jpg", b"conflict")
    make_file(aux_root / "Other" / "2_0.jpg", b"conflict")
    registry = {}
    _partition_entries(id_root, "ID", registry)
    with pytest.raises(RuntimeError, match="across partitions or labels"):
        _partition_entries(aux_root, "Train_OOD", registry)


def test_manifest_lock_verification_fails_closed_on_tampering(tmp_path):
    manifest = tmp_path / "fold1.csv"
    manifest.write_text("fold,role\nfold1,train_id\n", encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    lock = {
        "forbidden_score_root": "/data/Test_OOD",
        "duplicate_audit": {"ID": {}, "Train_OOD": {}},
        "folds": {"fold1": {"manifest": "fold1.csv", "sha256": digest}},
    }
    (tmp_path / "manifest_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    verified = verify_manifest_lock(manifest, "fold1")
    assert verified["folds"]["fold1"]["sha256"] == digest

    manifest.write_text("fold,role\nfold1,test_id\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="lock mismatch"):
        verify_manifest_lock(manifest, "fold1")


def test_manifest_lock_requires_duplicate_audit(tmp_path):
    manifest = tmp_path / "fold1.csv"
    manifest.write_text("x", encoding="utf-8")
    lock = {"forbidden_score_root": "/data/Test_OOD", "folds": {"fold1": {
        "manifest": "fold1.csv", "sha256": hashlib.sha256(b"x").hexdigest()}}}
    (tmp_path / "manifest_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(RuntimeError, match="duplicate audit"):
        verify_manifest_lock(manifest, "fold1")
