import numpy as np
import pytest

from mineral_ftof.abstention import auxiliary_group_ids, multi_abstention_score


def test_semantic_groups_are_stable_and_sorted():
    ids, names = auxiliary_group_ids(
        ["z", "a", "z"], ["s1", "s2", "s3"], "semantic"
    )
    assert names == ["a", "z"]
    np.testing.assert_array_equal(ids, [1, 0, 1])


def test_hash_group_keeps_source_variants_together():
    ids, names = auxiliary_group_ids(
        ["a", "a", "a"], ["same", "same", "other"], "hash",
        groups=3, namespace="test",
    )
    assert len(names) == 3
    assert ids[0] == ids[1]


def test_global_class_name_permutation_is_not_the_hash_control():
    labels = ["a"] * 20 + ["b"] * 20
    sources = [f"s{i}" for i in range(40)]
    semantic, _ = auxiliary_group_ids(labels, sources, "semantic")
    hashed, _ = auxiliary_group_ids(
        labels, sources, "hash", groups=2, namespace="test"
    )
    assert not np.array_equal(semantic, hashed)
    assert len(set(hashed[:20].tolist())) == 2


def test_multi_abstention_score_sums_all_rejection_mass():
    values = np.asarray([[0.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    score = multi_abstention_score(values, classes=2)
    probability = np.exp(values) / np.exp(values).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(score, 1.0 - probability[:, 2:].sum(axis=1), rtol=1e-6)


def test_multi_abstention_score_rejects_k_only_logits():
    with pytest.raises(ValueError):
        multi_abstention_score(np.zeros((2, 3)), classes=3)
