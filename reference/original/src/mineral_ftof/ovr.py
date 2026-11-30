from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .abstention import _balanced_aux_loader
from .models import LinearHead, _loader, sqrt_inverse_weights


class OVRHead(LinearHead):
    """K independent one-vs-rest known-class detectors."""


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1e-12)


def ovr_id_loss(logits: torch.Tensor, labels: torch.Tensor,
                class_weights: torch.Tensor) -> torch.Tensor:
    """Positive true-class loss plus the hardest non-true-class loss.

    The hard negative keeps the K-1 negative terms from overwhelming the single
    positive term; it is an OVANet-inspired adaptation, not an exact reproduction.
    """
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("OVR logits must have shape [N, K] with K >= 2")
    if labels.ndim != 1 or len(labels) != len(logits):
        raise ValueError("labels must be a length-N vector")
    true_logits = logits.gather(1, labels[:, None]).squeeze(1)
    rival_logits = logits.masked_fill(
        F.one_hot(labels, logits.shape[1]).bool(), -torch.inf
    ).max(dim=1).values
    per_sample = F.softplus(-true_logits) + F.softplus(rival_logits)
    return _weighted_mean(per_sample, class_weights[labels])


def ovr_aux_loss(logits: torch.Tensor, mode: str) -> torch.Tensor:
    """All-zero auxiliary loss, either over all heads or the hardest head."""
    if mode == "mean":
        return F.softplus(logits).mean()
    if mode == "hard":
        return F.softplus(logits.max(dim=1).values).mean()
    raise ValueError(f"Unknown auxiliary loss mode: {mode}")


def train_ovr_head(
    teacher,
    id_features,
    id_labels,
    aux_features,
    aux_sampling_group_ids,
    classes,
    device,
    *,
    aux_mode="hard",
    epochs=30,
    lr=1e-3,
    batch_size=256,
    aux_weight=0.2,
    seed=42,
):
    """Train a teacher-initialized linear OvR rejection head on frozen features."""
    if aux_mode not in {"none", "mean", "hard"}:
        raise ValueError("aux_mode must be one of: none, mean, hard")
    if classes < 2:
        raise ValueError("At least two ID classes are required")
    if len(id_features) != len(id_labels):
        raise ValueError("ID features and labels must have identical length")
    if aux_mode != "none" and len(aux_features) == 0:
        raise ValueError("Auxiliary features are required when aux_mode is enabled")

    torch.manual_seed(seed)
    model = OVRHead(id_features.shape[1], classes).to(device)
    with torch.no_grad():
        model.linear.weight.copy_(teacher.linear.weight)
        model.linear.bias.copy_(teacher.linear.bias)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    weights = sqrt_inverse_weights(np.asarray(id_labels), classes, device)
    id_loader = _loader(id_features, id_labels, batch_size, True, seed)
    aux_loader = None
    if aux_mode != "none":
        groups = np.asarray(aux_sampling_group_ids, dtype=np.int64)
        aux_loader = _balanced_aux_loader(
            aux_features,
            np.zeros(len(aux_features), dtype=np.int64),
            groups,
            batch_size,
            seed + 1,
        )

    history = []
    for _ in range(epochs):
        model.train()
        total = id_total = aux_total = 0.0
        steps = 0
        aux_iter = iter(aux_loader) if aux_loader is not None else None
        for x_id, y_id in id_loader:
            x_id, y_id = x_id.to(device), y_id.to(device)
            id_loss = ovr_id_loss(model(x_id), y_id, weights)
            if aux_iter is None:
                aux_loss = torch.zeros((), device=device)
            else:
                try:
                    x_aux, _ = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_loader)
                    x_aux, _ = next(aux_iter)
                aux_loss = ovr_aux_loss(model(x_aux.to(device)), aux_mode)
            loss = id_loss + aux_weight * aux_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            id_total += float(id_loss.detach())
            aux_total += float(aux_loss.detach())
            steps += 1
        history.append({
            "loss": total / max(steps, 1),
            "id_loss": id_total / max(steps, 1),
            "aux_loss": aux_total / max(steps, 1),
        })
    return model, history


@torch.no_grad()
def ovr_score(values: np.ndarray) -> np.ndarray:
    """Known-like score: strongest independent known-class probability."""
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected an [N, K] OVR logit matrix")
    return torch.sigmoid(torch.as_tensor(values, dtype=torch.float32)).max(
        dim=1
    ).values.numpy().astype(np.float64)


@torch.no_grad()
def teacher_aligned_ovr_score(
    values: np.ndarray, predictions: np.ndarray
) -> np.ndarray:
    """Known probability from the expert matching the teacher prediction."""
    logits = np.asarray(values)
    predicted = np.asarray(predictions, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("Expected an [N, K] OVR logit matrix")
    if predicted.ndim != 1 or len(predicted) != len(logits):
        raise ValueError("Teacher predictions must be a length-N vector")
    if np.any((predicted < 0) | (predicted >= logits.shape[1])):
        raise ValueError("Teacher prediction outside OVR class range")
    tensor = torch.as_tensor(logits, dtype=torch.float32)
    index = torch.as_tensor(predicted, dtype=torch.int64)
    return torch.sigmoid(tensor[torch.arange(len(tensor)), index]).numpy().astype(
        np.float64
    )

def train_binary_head(
    id_features,
    id_labels,
    aux_features,
    aux_sampling_group_ids,
    classes,
    device,
    *,
    epochs=30,
    lr=1e-3,
    batch_size=256,
    seed=42,
):
    """Global ID-vs-aux linear detector used as a capacity-matched control."""
    torch.manual_seed(seed)
    model = LinearHead(id_features.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    weights = sqrt_inverse_weights(np.asarray(id_labels), classes, device)
    id_loader = _loader(id_features, id_labels, batch_size, True, seed)
    aux_loader = _balanced_aux_loader(
        aux_features,
        np.zeros(len(aux_features), dtype=np.int64),
        np.asarray(aux_sampling_group_ids, dtype=np.int64),
        batch_size,
        seed + 1,
    )
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        steps = 0
        aux_iter = iter(aux_loader)
        for x_id, y_id in id_loader:
            try:
                x_aux, _ = next(aux_iter)
            except StopIteration:
                aux_iter = iter(aux_loader)
                x_aux, _ = next(aux_iter)
            x_id, y_id = x_id.to(device), y_id.to(device)
            x_aux = x_aux.to(device)
            id_per = F.softplus(-model(x_id).squeeze(1))
            id_loss = _weighted_mean(id_per, weights[y_id])
            aux_loss = F.softplus(model(x_aux).squeeze(1)).mean()
            loss = id_loss + aux_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        history.append(total / max(steps, 1))
    return model, history


@torch.no_grad()
def binary_score(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError("Expected an [N, 1] binary logit matrix")
    return torch.sigmoid(torch.as_tensor(values[:, 0], dtype=torch.float32)).numpy().astype(
        np.float64
    )
