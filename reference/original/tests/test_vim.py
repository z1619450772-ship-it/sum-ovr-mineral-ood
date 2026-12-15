import numpy as np
import pytest

from mineral_ftof.vim import fit_vim, vim_score


def test_vim_score_is_energy_minus_scaled_residual():
    rng = np.random.default_rng(4)
    features = rng.normal(size=(40, 4))
    weight = rng.normal(size=(3, 4))
    bias = np.asarray([0.2, -0.1, 0.3])
    model = fit_vim(features, weight, bias, principal_dimension=2)
    query = rng.normal(size=(5, 4))
    logits = query @ weight.T + bias
    score, energy, residual, virtual = vim_score(model, query, logits)
    np.testing.assert_allclose(score, energy - virtual)
    np.testing.assert_allclose(virtual, model.alpha * residual)
    assert model.null_space.shape == (4, 2)


def test_vim_origin_cancels_linear_bias_when_representable():
    rng = np.random.default_rng(8)
    weight = rng.normal(size=(3, 5))
    bias = rng.normal(size=3)
    features = rng.normal(size=(50, 5))
    model = fit_vim(features, weight, bias, principal_dimension=3)
    np.testing.assert_allclose(weight @ model.origin + bias, 0.0, atol=1e-10)


@pytest.mark.parametrize("dimension", [0, 4, 5])
def test_vim_rejects_invalid_principal_dimension(dimension):
    with pytest.raises(ValueError):
        fit_vim(np.eye(4), np.eye(2, 4), np.ones(2), dimension)
