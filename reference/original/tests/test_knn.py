import numpy as np
import pytest

from mineral_ftof.knn import predicted_class_knn_cosine


def test_predicted_class_knn_returns_kth_score_and_global_nearest_index():
    memory = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]])
    labels = np.asarray([0, 0, 1, 1])
    query = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    score, nearest, counts = predicted_class_knn_cosine(
        query, np.asarray([0, 1]), memory, labels, 2, k=2, chunk_size=1
    )
    assert counts == {0: 2, 1: 2}
    np.testing.assert_array_equal(nearest, [0, 2])
    assert np.all(score < 1.0)
    assert np.all(score > 0.9)


def test_knn_is_restricted_to_teacher_predicted_class():
    memory = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    labels = np.asarray([0, 1])
    score, nearest, _ = predicted_class_knn_cosine(
        np.asarray([[1.0, 0.0]]), np.asarray([1]), memory, labels, 2, k=1
    )
    np.testing.assert_allclose(score, [0.0])
    np.testing.assert_array_equal(nearest, [1])


def test_knn_fails_when_a_class_has_fewer_than_k_memories():
    with pytest.raises(ValueError, match="k=2"):
        predicted_class_knn_cosine(
            np.eye(2), np.asarray([0, 1]), np.eye(2), np.asarray([0, 1]), 2, k=2
        )
