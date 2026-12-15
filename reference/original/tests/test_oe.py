import math

import pytest
import torch

from mineral_ftof.oe import (
    balanced_energy_regularization,
    free_energy,
    uniform_oe_loss,
    uniform_reference,
)


def test_uniform_logits_reach_oe_minimum_and_have_zero_gradient():
    logits = torch.zeros(4, 5, requires_grad=True)
    loss, entropy, max_probability = uniform_oe_loss(logits)
    loss.backward()
    assert float(loss) == pytest.approx(math.log(5))
    assert float(entropy) == pytest.approx(math.log(5))
    assert float(max_probability) == pytest.approx(0.2)
    assert torch.allclose(logits.grad, torch.zeros_like(logits))


def test_peaked_logits_have_larger_loss_lower_entropy_and_nonzero_gradient():
    uniform = torch.zeros(3, 4)
    peaked = torch.tensor([[8.0, 0.0, 0.0, 0.0]]).repeat(3, 1).requires_grad_()
    base_loss, base_entropy, _ = uniform_oe_loss(uniform)
    loss, entropy, max_probability = uniform_oe_loss(peaked)
    loss.backward()
    assert loss > base_loss
    assert entropy < base_entropy
    assert max_probability > 0.99
    assert peaked.grad.abs().sum() > 0


def test_uniform_reference():
    reference = uniform_reference(36)
    assert reference["loss_minimum"] == pytest.approx(math.log(36))
    assert reference["entropy_maximum"] == pytest.approx(math.log(36))
    assert reference["max_probability_minimum"] == pytest.approx(1 / 36)


@pytest.mark.parametrize("bad", [torch.zeros(3), torch.zeros(0, 4), torch.zeros(2, 1)])
def test_invalid_shapes_rejected(bad):
    with pytest.raises(ValueError):
        uniform_oe_loss(bad)


def test_free_energy_has_correct_shift_and_gradient():
    logits = torch.tensor([[2.0, 0.0, -1.0]], requires_grad=True)
    shifted = logits + 3.0
    assert torch.allclose(free_energy(shifted), free_energy(logits) - 3.0)
    free_energy(logits).sum().backward()
    assert torch.allclose(logits.grad, -torch.softmax(logits.detach(), dim=1))


def test_balanced_energy_gamma_zero_equals_canonical_energyoe():
    id_logits = torch.tensor([[4.0, 1.0], [3.0, 0.0]], requires_grad=True)
    aux_logits = torch.tensor([[1.0, 1.0], [0.5, 0.5]], requires_grad=True)
    prior = torch.tensor([0.9, 0.1])
    margin_in, margin_out = -3.0, -1.0
    loss, diagnostics = balanced_energy_regularization(
        id_logits, aux_logits, prior,
        margin_in=margin_in, margin_out=margin_out, gamma=0.0, alpha=0.0,
    )
    expected = (
        torch.relu(free_energy(id_logits) - margin_in).square().mean()
        + torch.relu(margin_out - free_energy(aux_logits)).square().mean()
    )
    assert torch.allclose(loss, expected)
    assert float(diagnostics["balance_mean"]) == pytest.approx(1.0)
    loss.backward()
    assert id_logits.grad is not None and aux_logits.grad is not None


def test_balancing_emphasizes_auxiliary_majority_projection():
    id_logits = torch.tensor([[5.0, 0.0]])
    aux_logits = torch.tensor([[4.0, 0.0], [0.0, 4.0]])
    prior = torch.tensor([0.9, 0.1])
    _, diagnostics = balanced_energy_regularization(
        id_logits, aux_logits, prior,
        margin_in=-4.0, margin_out=-1.0, gamma=1.0, alpha=0.5,
    )
    assert diagnostics["balance_max"] > 1.0
    assert diagnostics["balance_min"] < 1.0
