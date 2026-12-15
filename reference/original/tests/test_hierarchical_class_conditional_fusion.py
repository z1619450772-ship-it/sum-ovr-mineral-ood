import numpy as np

from mineral_ftof.fusion import (
    calibrated_boundary_margin,
    hierarchical_predicted_class_id_cdf,
)


def test_hierarchical_uses_primary_when_sufficient_and_fallback_when_sparse():
    primary_scores = np.asarray([0.1, 0.2, 0.8])
    primary_pred = np.asarray([0, 0, 1])
    fallback_scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    fallback_pred = np.asarray([0, 0, 1, 1])
    mapped, metadata = hierarchical_predicted_class_id_cdf(
        primary_scores, primary_pred, fallback_scores, fallback_pred,
        np.asarray([0.15, 0.85]), np.asarray([0, 1]), classes=2, min_count=2,
    )
    np.testing.assert_allclose(mapped, mapped[0])
    assert metadata[0]["source"] == "threshold_id"
    assert metadata[1]["source"] == "pooled_id_fallback"


def test_hierarchical_fails_when_both_references_are_sparse():
    try:
        hierarchical_predicted_class_id_cdf(
            np.asarray([0.1, 0.8]), np.asarray([0, 1]),
            np.asarray([0.1, 0.8]), np.asarray([0, 1]),
            np.asarray([0.5]), np.asarray([1]), classes=2, min_count=2,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("hierarchical calibration must fail closed")


def test_calibrated_margin_preserves_raw_boundary_decisions():
    reference = np.asarray([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    predictions = np.asarray([0, 0, 0, 1, 1, 1])
    query = np.asarray([0.15, 0.21, 0.25, 0.75, 0.85])
    query_pred = np.asarray([0, 0, 0, 1, 1])
    mapped, _ = hierarchical_predicted_class_id_cdf(
        reference, predictions, reference, predictions,
        query, query_pred, classes=2, min_count=3,
    )
    raw_boundary = 0.22
    boundaries, _ = hierarchical_predicted_class_id_cdf(
        reference, predictions, reference, predictions,
        np.full(2, raw_boundary), np.arange(2), classes=2, min_count=3,
    )
    margin = calibrated_boundary_margin(
        mapped, query, query_pred, boundaries, raw_boundary
    )
    np.testing.assert_array_equal(margin >= 0.0, query >= raw_boundary)
