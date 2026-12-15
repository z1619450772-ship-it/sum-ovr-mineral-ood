import numpy as np

from mineral_ftof.invariance import geometric_evidence, mean_view_logits, negative_view_js


def test_identical_views_have_zero_js_and_preserve_logits():
    logits = np.array([[2.0, 0.0], [0.5, 1.5]])
    views = np.stack((logits, logits), axis=1)
    np.testing.assert_allclose(mean_view_logits(views), logits)
    np.testing.assert_allclose(negative_view_js(views), np.zeros(2), atol=1e-12)


def test_disagreement_reduces_invariance_score():
    stable = np.array([[[3.0, 0.0], [3.0, 0.0]]])
    unstable = np.array([[[3.0, 0.0], [0.0, 3.0]]])
    assert negative_view_js(unstable)[0] < negative_view_js(stable)[0]


def test_geometric_evidence_is_symmetric_and_conjunctive():
    left = np.array([0.25, 0.81])
    right = np.array([0.81, 0.25])
    score = geometric_evidence(left, right)
    np.testing.assert_allclose(score, geometric_evidence(right, left))
    np.testing.assert_allclose(score, np.array([0.45, 0.45]))
