import numpy as np

from mineral_ftof.fusion import conjunctive_fusion


def test_conjunctive_fusion_uses_weaker_id_evidence():
    entropy = np.asarray([0.9, 0.2, 0.6])
    expert = np.asarray([0.3, 0.8, 0.6])
    np.testing.assert_allclose(
        conjunctive_fusion(entropy, expert),
        np.asarray([0.3, 0.2, 0.6]),
    )


def test_conjunctive_fusion_fails_closed_on_shape_mismatch():
    try:
        conjunctive_fusion(np.asarray([0.1]), np.asarray([0.1, 0.2]))
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch must fail closed")
