from __future__ import annotations

import torch
from torch.nn import functional as F

from .oe import uniform_oe_loss
from .ovr import ovr_aux_loss, ovr_id_loss


def joint_alignment_loss(
    teacher_id_logits: torch.Tensor,
    teacher_aux_logits: torch.Tensor,
    ovr_id_logits: torch.Tensor,
    ovr_aux_logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    *,
    ovr_id_weight: float,
    oe_weight: float,
    ovr_aux_weight: float,
):
    """Four-term shared-representation objective with auditable components."""
    for name, weight in {
        "ovr_id_weight": ovr_id_weight,
        "oe_weight": oe_weight,
        "ovr_aux_weight": ovr_aux_weight,
    }.items():
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    teacher_id = F.cross_entropy(
        teacher_id_logits.float(), labels, weight=class_weights
    )
    ovr_id = ovr_id_loss(ovr_id_logits.float(), labels, class_weights)
    oe, entropy, max_probability = uniform_oe_loss(teacher_aux_logits)
    ovr_aux = ovr_aux_loss(ovr_aux_logits.float(), "hard")
    total = (
        teacher_id
        + ovr_id_weight * ovr_id
        + oe_weight * oe
        + ovr_aux_weight * ovr_aux
    )
    components = {
        "teacher_id_loss": teacher_id.detach(),
        "ovr_id_loss": ovr_id.detach(),
        "oe_loss": oe.detach(),
        "ovr_aux_loss": ovr_aux.detach(),
        "aux_entropy": entropy,
        "aux_max_probability": max_probability,
    }
    return total, components
