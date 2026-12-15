import numpy as np

from mineral_ftof.fusion import global_conditional_fusion


def test_global_conditional_fusion_is_fixed_equal_weight():
    global_scores = np.asarray([0.1, 0.5, 0.9])
    conditional_scores = np.asarray([0.7, 0.5, 0.3])
    actual = global_conditional_fusion(global_scores, conditional_scores)
    np.testing.assert_allclose(actual, np.asarray([0.4, 0.5, 0.6]))


def test_global_conditional_fusion_rejects_shape_mismatch():
    try:
        global_conditional_fusion(np.asarray([0.1]), np.asarray([0.2, 0.3]))
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch must fail closed")
