import numpy as np
import pytest

from mineral_ftof.calibration import IDReferenceECDF, fixed_fusion, id_threshold


def test_ecdf_right_ties_and_boundaries():
    ecdf = IDReferenceECDF().fit([1.0, 2.0, 2.0, 4.0])
    got = ecdf.transform([0.0, 1.0, 2.0, 5.0])
    np.testing.assert_allclose(got, [(0 + .5)/5, (1 + .5)/5, (3 + .5)/5, (4 + .5)/5])


def test_threshold_and_fixed_fusion():
    assert id_threshold(np.arange(100), 0.95) == pytest.approx(4.95)
    np.testing.assert_allclose(fixed_fusion([0.2, 0.8], [0.6, 0.4]), [0.4, 0.6])


def test_fusion_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        fixed_fusion([0.1], [0.1, 0.2])

