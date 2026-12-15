from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def uniform_oe_loss(logits: torch.Tensor):
    """Canonical raw-logit CE to a uniform target.

    Returns the differentiable loss and detached diagnostics. No evaluation
    temperature is used in this training loss.
    """
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("OE logits must have shape [N, K] with N>0 and K>=2")
    values = logits.float()
    if not torch.isfinite(values).all():
        raise ValueError("OE logits must be finite")
    log_prob = F.log_softmax(values, dim=1)
    loss = -log_prob.mean(dim=1).mean()
    with torch.no_grad():
        prob = log_prob.exp()
        entropy = -(prob * log_prob).sum(dim=1).mean()
        max_probability = prob.max(dim=1).values.mean()
    return loss, entropy, max_probability


def uniform_reference(classes: int) -> dict[str, float]:
    if classes < 2:
        raise ValueError("classes must be >=2")
    return {
        "loss_minimum": math.log(classes),
        "entropy_maximum": math.log(classes),
        "max_probability_minimum": 1.0 / classes,
    }


def free_energy(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Free energy E(x)=-T logsumexp(f(x)/T), one value per sample."""
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [N, K] with N>0 and K>=2")
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    values = logits.float()
    if not torch.isfinite(values).all():
        raise ValueError("logits must be finite")
    return -temperature * torch.logsumexp(values / temperature, dim=1)


def balanced_energy_regularization(
    id_logits: torch.Tensor,
    aux_logits: torch.Tensor,
    aux_prior: torch.Tensor,
    *,
    margin_in: float,
    margin_out: float,
    gamma: float = 0.0,
    alpha: float = 0.0,
    temperature: float = 1.0,
):
    """EnergyOE with prior-normalized balanced auxiliary regularization.

    With gamma=0 the generalized auxiliary prior is uniform, the relative
    balance factor is exactly one, and this reduces to the two-sided squared
    hinge loss of EnergyOE. For gamma>0, samples resembling frequently
    predicted auxiliary classes receive a larger weight and outward margin.
    Normalizing by the uniform value 1/K keeps the loss scale comparable when
    the number of known classes changes.
    """
    if id_logits.ndim != 2 or aux_logits.ndim != 2:
        raise ValueError("id_logits and aux_logits must be matrices")
    if id_logits.shape[1] != aux_logits.shape[1]:
        raise ValueError("ID and auxiliary logits must have the same K")
    if margin_out <= margin_in:
        raise ValueError("margin_out must be greater than margin_in")
    if alpha < 0 or not math.isfinite(alpha) or not math.isfinite(gamma):
        raise ValueError("alpha must be non-negative and alpha/gamma finite")
    prior = aux_prior.to(device=aux_logits.device, dtype=torch.float32)
    if prior.ndim != 1 or len(prior) != aux_logits.shape[1]:
        raise ValueError("aux_prior must have shape [K]")
    if not torch.isfinite(prior).all() or torch.any(prior <= 0):
        raise ValueError("aux_prior must be finite and strictly positive")
    generalized = prior.pow(gamma)
    generalized = generalized / generalized.sum()
    posterior = torch.softmax(aux_logits.float(), dim=1)
    z = (posterior * generalized.unsqueeze(0)).sum(dim=1)
    relative_balance = aux_logits.shape[1] * z

    id_energy = free_energy(id_logits, temperature)
    aux_energy = free_energy(aux_logits, temperature)
    adaptive_margin = margin_out + alpha * (relative_balance - 1.0)
    id_term = torch.relu(id_energy - margin_in).square().mean()
    aux_term = (
        torch.relu(adaptive_margin - aux_energy).square() * relative_balance
    ).mean()
    loss = id_term + aux_term
    diagnostics = {
        "id_energy": id_energy.detach().mean(),
        "aux_energy": aux_energy.detach().mean(),
        "id_penalty": id_term.detach(),
        "aux_penalty": aux_term.detach(),
        "balance_mean": relative_balance.detach().mean(),
        "balance_min": relative_balance.detach().min(),
        "balance_max": relative_balance.detach().max(),
    }
    return loss, diagnostics
