import numpy as np
import pytest

from mineral_ftof.safeguard import (
    bounded_veto_margin,
    fit_auxiliary_veto_threshold,
    one_sided_veto_margin,
)


def test_bounded_veto_is_subset_of_anchor_and_hits_target_without_ties():
    anchor = np.asarray([-0.2, 0.1, 0.2, 0.3, 0.4])
    auxiliary = np.asarray([0.9, 0.1, 0.2, 0.3, 0.4])
    threshold, acceptance = fit_auxiliary_veto_threshold(
        anchor, auxiliary, target_acceptance=0.6
    )
    margin = bounded_veto_margin(anchor, auxiliary, threshold)
    assert acceptance == 0.6
    np.testing.assert_array_equal(margin >= 0.0, np.asarray([False, False, True, True, True]))
    assert np.all((margin >= 0.0) <= (anchor >= 0.0))


def test_tied_target_prefers_less_aggressive_veto():
    anchor = np.ones(4)
    auxiliary = np.asarray([0.1, 0.1, 0.8, 0.8])
    threshold, acceptance = fit_auxiliary_veto_threshold(
        anchor, auxiliary, target_acceptance=0.75
    )
    assert threshold == 0.1
    assert acceptance == 1.0


def test_invalid_target_and_shape_fail_closed():
    with pytest.raises(ValueError):
        fit_auxiliary_veto_threshold([0.1], [0.2], target_acceptance=1.0)
    with pytest.raises(ValueError):
        bounded_veto_margin([0.1], [0.2, 0.3], 0.2)


def test_one_sided_veto_has_same_decisions_and_preserves_positive_aux_anchor():
    anchor = np.asarray([-0.2, 0.1, 0.3, 0.8])
    auxiliary = np.asarray([0.9, 0.2, 0.5, 0.1])
    threshold = 0.25
    bounded = bounded_veto_margin(anchor, auxiliary, threshold)
    one_sided = one_sided_veto_margin(anchor, auxiliary, threshold)
    np.testing.assert_array_equal(one_sided >= 0.0, bounded >= 0.0)
    np.testing.assert_allclose(one_sided[[0, 2]], anchor[[0, 2]])
