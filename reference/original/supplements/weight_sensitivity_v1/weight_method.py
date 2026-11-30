"""Change only auxiliary weights; preserve historical numeric reductions."""
import torch
from torch.nn import functional as F
from weight_runtime import runtime


def loss_parts(z_id, labels, z_aux, weights, arm):
    if z_aux.ndim != 2 or z_aux.shape[1] != z_id.shape[1]:
        raise ValueError("Auxiliary logits must match the ID class count")
    rt = runtime()
    if arm.family == "ovr":
        li = rt.ovr_id_loss(z_id, labels, weights)
        spec = dict(weight=arm.absolute, beta=arm.uniform,
                    relative="uniform" if arm.uniform else "none")
        la, terms = rt.auxiliary_loss(z_aux, spec, .05)
        diag = {"absolute_raw": terms["absolute"], "uniform_raw": terms["relative"],
                "absolute_logit_gradient": terms["absolute_logit_gradient"],
                "uniform_logit_gradient": terms["relative_logit_gradient"]}
    elif arm.family == "oe":
        li = F.cross_entropy(z_id, labels, weight=weights)
        uniform = (torch.logsumexp(z_aux, dim=1) - z_aux.mean(dim=1)).mean()
        la = arm.uniform * uniform
        with torch.no_grad():
            grad = arm.uniform * (z_aux.softmax(1) - 1. / z_aux.shape[1])
        diag = {"absolute_raw": z_aux.new_zeros(()), "uniform_raw": uniform,
                "absolute_logit_gradient": z_aux.new_zeros(()),
                "uniform_logit_gradient": grad.norm(dim=1).mean()}
    else:
        raise ValueError("Unknown loss family")
    return li, la, diag


def check_history(history, expected, epochs):
    if len(history) != epochs or any(int(h["epoch"]) != i + 1 for i, h in enumerate(history)):
        raise RuntimeError("Invalid/resumed training history")
    if expected is not None:
        for row, ref in zip(history, expected):
            for key in ("id_order_sha256", "aux_order_sha256", "optimizer_steps"):
                if row[key] != ref[key]:
                    raise RuntimeError("Training stream differs from historical center: " + key)
