import numpy as np
import pytest

from mineral_ftof.stacking import exposure_features, fit_exposure_gate


def test_exposure_feature_modes_and_disagreement():
    q_id = np.array([0.2, 0.8])
    q_oe = np.array([0.3, 0.5])
    assert exposure_features(q_id, q_oe, "id").shape == (2, 1)
    assert exposure_features(q_id, q_oe, "oe").shape == (2, 1)
    assert exposure_features(q_id, q_oe, "pair").shape == (2, 2)
    full = exposure_features(q_id, q_oe, "full")
    assert full.shape == (2, 3)
    assert np.allclose(full[:, 2], [0.1, 0.3])


def test_exposure_features_reject_mismatch_and_unbounded_values():
    with pytest.raises(ValueError):
        exposure_features([0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        exposure_features([1.1], [0.2])


def test_logistic_gate_learns_expected_id_direction():
    id_x = np.array([[0.8, 0.7, 0.1], [0.9, 0.8, 0.1], [0.7, 0.9, 0.2]])
    aux_x = np.array([[0.1, 0.2, 0.1], [0.2, 0.1, 0.1], [0.3, 0.2, 0.1]])
    model = fit_exposure_gate(id_x, aux_x)
    assert model.predict_proba(id_x)[:, 1].mean() > model.predict_proba(aux_x)[:, 1].mean()
    assert model.coef_[0, 0] > 0
    assert model.coef_[0, 1] > 0

