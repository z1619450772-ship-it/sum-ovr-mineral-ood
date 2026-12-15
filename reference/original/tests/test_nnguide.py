import numpy as np
import pytest

from mineral_ftof.nnguide import nnguide_score


def test_nnguide_matches_confidence_scaled_topk_equation():
    memory = np.asarray([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])
    memory_confidence = np.asarray([0.5, 1.0, 0.2])
    query = np.asarray([[1.0, 0.0]])
    score, guidance, nearest = nnguide_score(
        query, [0.4], memory, memory_confidence, k=2
    )
    # Weighted similarities are 0.5, 0.8, 0.0; mean top-2 is 0.65.
    np.testing.assert_allclose(guidance, [0.65], rtol=1e-6)
    np.testing.assert_allclose(score, [0.26], rtol=1e-6)
    np.testing.assert_array_equal(nearest, [1])


def test_nnguide_is_scale_invariant_in_features():
    result1 = nnguide_score([[2.0, 0.0]], [0.5], [[3.0, 0.0]], [0.8], k=1)
    result2 = nnguide_score([[1.0, 0.0]], [0.5], [[1.0, 0.0]], [0.8], k=1)
    for left, right in zip(result1, result2):
        np.testing.assert_allclose(left, right)


@pytest.mark.parametrize(
    "query_conf,memory_conf,k",
    [([-0.1], [0.5], 1), ([0.5], [float("nan")], 1), ([0.5], [0.5], 2)],
)
def test_nnguide_fails_closed_on_invalid_inputs(query_conf, memory_conf, k):
    with pytest.raises(ValueError):
        nnguide_score([[1.0, 0.0]], query_conf, [[1.0, 0.0]], memory_conf, k=k)
