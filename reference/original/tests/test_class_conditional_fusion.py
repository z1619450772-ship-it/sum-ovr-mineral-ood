import numpy as np

from mineral_ftof.fusion import predicted_class_id_cdf


def test_predicted_class_id_cdf_removes_class_offset():
    reference = np.asarray([0.1, 0.2, 0.8, 0.9])
    predictions = np.asarray([0, 0, 1, 1])
    mapped, counts = predicted_class_id_cdf(
        reference,
        predictions,
        np.asarray([0.15, 0.85]),
        np.asarray([0, 1]),
        classes=2,
        min_count=2,
    )
    np.testing.assert_allclose(mapped, mapped[0])
    assert counts == {0: 2, 1: 2}


def test_predicted_class_id_cdf_fails_on_sparse_class():
    try:
        predicted_class_id_cdf(
            np.asarray([0.1, 0.2, 0.9]),
            np.asarray([0, 0, 1]),
            np.asarray([0.5]),
            np.asarray([1]),
            classes=2,
            min_count=2,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("sparse class calibration must fail closed")
