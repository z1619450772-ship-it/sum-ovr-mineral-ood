import numpy as np

from mineral_ftof.fusion import ecdf_fusion, empirical_id_cdf


def test_preserved_exposure_fixed_weight_and_orientation():
    reference = np.array([0.0, 1.0, 2.0, 3.0])
    preserved = empirical_id_cdf(reference, np.array([-1.0, 4.0]))
    exposed = empirical_id_cdf(reference, np.array([4.0, -1.0]))
    fused = ecdf_fusion(preserved, exposed, 0.75)
    expected = 0.75 * preserved + 0.25 * exposed
    np.testing.assert_allclose(fused, expected)
    assert fused[1] > fused[0]

