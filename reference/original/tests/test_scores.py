import numpy as np

from mineral_ftof.models import (
    fit_react_threshold,
    generalized_entropy_score,
    max_logit_score,
    msp_score,
    negative_entropy_score,
    react_features,
    teacher_score,
)


def test_classic_scores_rank_confident_known_logit_higher():
    values = np.asarray([
        [5.0, 0.0, -1.0],
        [1.0, 1.0, 1.0],
    ], dtype=np.float32)
    for scorer in (teacher_score, max_logit_score, msp_score, negative_entropy_score):
        score = scorer(values)
        assert score.shape == (2,)
        assert score[0] > score[1]


def test_shift_sensitivity_is_explicit():
    values = np.asarray([[2.0, 1.0], [12.0, 11.0]], dtype=np.float32)
    # MSP and entropy are shift invariant; Energy and MaxLogit are not.
    np.testing.assert_allclose(msp_score(values)[0], msp_score(values)[1])
    np.testing.assert_allclose(
        negative_entropy_score(values)[0], negative_entropy_score(values)[1]
    )
    assert teacher_score(values)[1] > teacher_score(values)[0]


def test_react_threshold_is_fit_on_calibration_features_and_clips_upper_tail():
    calibration = np.asarray([[0.0, 1.0], [2.0, 100.0]], dtype=np.float32)
    threshold = fit_react_threshold(calibration, quantile=0.75)
    transformed = react_features(
        np.asarray([[-5.0, 3.0], [200.0, 1.0]], dtype=np.float32), threshold
    )
    assert transformed.dtype == np.float32
    assert transformed.max() <= threshold
    assert transformed[0, 0] == -5.0
    assert threshold == np.quantile(calibration.astype(np.float64), 0.75)


def test_react_rejects_invalid_quantile():
    values = np.ones((2, 3), dtype=np.float32)
    for quantile in (0.0, 1.0):
        try:
            fit_react_threshold(values, quantile=quantile)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid ReAct quantile must fail closed")


def test_gen_ranks_peaked_logits_as_more_id_like():
    values = np.asarray([[12.0, -4.0, -4.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    scores = generalized_entropy_score(values, gamma=0.1)
    assert scores.shape == (2,)
    assert scores[0] > scores[1]


def test_gen_rejects_invalid_gamma():
    values = np.zeros((2, 3), dtype=np.float32)
    for gamma in (0.0, 1.0, float("nan")):
        try:
            generalized_entropy_score(values, gamma)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid GEN gamma must fail closed")
