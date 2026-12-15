import numpy as np
import pytest

from mineral_ftof.prototype import (
    fit_cosine_prototypes,
    l2_normalize,
    predicted_prototype_cosine,
)


def test_cosine_prototype_prefers_matching_class_direction():
    features = np.asarray([[2.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 1.0]])
    labels = np.asarray([0, 0, 1, 1])
    prototypes, counts = fit_cosine_prototypes(features, labels, classes=2)
    scores = predicted_prototype_cosine(
        np.asarray([[1.0, 0.1], [0.1, 1.0]]), np.asarray([0, 1]), prototypes
    )
    assert counts == {0: 2, 1: 2}
    assert np.all(scores > 0.99)


def test_predicted_prototype_uses_prediction_not_nearest_class():
    prototypes = np.eye(2)
    score = predicted_prototype_cosine(
        np.asarray([[1.0, 0.0]]), np.asarray([1]), prototypes
    )
    np.testing.assert_allclose(score, [0.0])


def test_zero_feature_and_missing_class_fail_closed():
    with pytest.raises(ValueError):
        l2_normalize(np.asarray([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        fit_cosine_prototypes(np.asarray([[1.0, 0.0]]), np.asarray([0]), classes=2)
