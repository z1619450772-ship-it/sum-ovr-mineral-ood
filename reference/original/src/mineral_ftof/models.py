from __future__ import annotations

import copy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


class LinearHead(nn.Module):
    def __init__(self, feature_dim: int, outputs: int):
        super().__init__()
        self.linear = nn.Linear(feature_dim, outputs)

    def forward(self, x):
        return self.linear(x)


def sqrt_inverse_weights(labels: np.ndarray, classes: int, device: str) -> torch.Tensor:
    counts = np.bincount(labels, minlength=classes).astype(np.float64)
    weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _loader(features, labels, batch_size, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    ds = TensorDataset(torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_teacher(features, labels, classes, device, epochs=30, lr=1e-3, batch_size=256, seed=42):
    torch.manual_seed(seed)
    model = LinearHead(features.shape[1], classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    weights = sqrt_inverse_weights(labels, classes, device)
    loader = _loader(features, labels, batch_size, True, seed)
    history = []
    for _ in range(epochs):
        model.train(); total = 0.0; seen = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y, weight=weights)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss.detach()) * y.numel(); seen += y.numel()
        history.append(total / max(seen, 1))
    return model, history


def train_ocl(teacher, id_features, id_labels, aux_features, classes, device,
              epochs=30, lr=1e-3, batch_size=256, aux_weight=1.0, seed=42):
    torch.manual_seed(seed)
    model = LinearHead(id_features.shape[1], classes + 1).to(device)
    with torch.no_grad():
        model.linear.weight[:classes].copy_(teacher.linear.weight)
        model.linear.bias[:classes].copy_(teacher.linear.bias)
        nn.init.zeros_(model.linear.weight[classes:])
        nn.init.zeros_(model.linear.bias[classes:])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    id_weights = sqrt_inverse_weights(id_labels, classes, device)
    full_weights = torch.cat([id_weights, torch.ones(1, device=device)])
    id_loader = _loader(id_features, id_labels, batch_size, True, seed)
    aux_labels = np.full(len(aux_features), classes, dtype=np.int64)
    aux_loader = _loader(aux_features, aux_labels, batch_size, True, seed + 1)
    history = []
    for _ in range(epochs):
        model.train(); total = 0.0; steps = 0
        aux_iter = iter(aux_loader)
        for x_id, y_id in id_loader:
            try:
                x_aux, y_aux = next(aux_iter)
            except StopIteration:
                aux_iter = iter(aux_loader); x_aux, y_aux = next(aux_iter)
            x_id, y_id = x_id.to(device), y_id.to(device)
            x_aux, y_aux = x_aux.to(device), y_aux.to(device)
            id_loss = F.cross_entropy(model(x_id), y_id, weight=full_weights)
            aux_loss = F.cross_entropy(model(x_aux), y_aux)
            loss = id_loss + aux_weight * aux_loss


            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss.detach()); steps += 1
        history.append(total / max(steps, 1))
    return model, history


@torch.no_grad()
def logits(model, features, device, batch_size=1024) -> np.ndarray:
    model.eval(); chunks = []
    for start in range(0, len(features), batch_size):
        x = torch.tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
        chunks.append(model(x).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def teacher_score(values: np.ndarray) -> np.ndarray:
    return torch.logsumexp(torch.tensor(values, dtype=torch.float32), dim=1).numpy().astype(np.float64)

def max_logit_score(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected an [N, K] logit matrix")
    return np.asarray(values, dtype=np.float64).max(axis=1)


def msp_score(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected an [N, K] logit matrix")
    return torch.softmax(torch.as_tensor(values, dtype=torch.float32), dim=1).max(
        dim=1
    ).values.numpy().astype(np.float64)


def negative_entropy_score(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected an [N, K] logit matrix")
    log_p = torch.log_softmax(torch.as_tensor(values, dtype=torch.float32), dim=1)
    return (log_p.exp() * log_p).sum(dim=1).numpy().astype(np.float64)


def generalized_entropy_score(values: np.ndarray, gamma: float = 0.1) -> np.ndarray:
    """GEN score with the ID-like orientation (Liu et al., CVPR 2023)."""
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected an [N, K] logit matrix")
    if not np.isfinite(gamma) or not 0.0 < gamma < 1.0:
        raise ValueError("gamma must be finite and in (0, 1)")
    probabilities = torch.softmax(torch.as_tensor(values, dtype=torch.float32), dim=1)
    gen_ood = (
        probabilities.pow(gamma)
        * (1.0 - probabilities).clamp_min(0.0).pow(gamma)
    ).sum(dim=1)
    return (-gen_ood).numpy().astype(np.float64)


def fit_react_threshold(features: np.ndarray, quantile: float = 0.90) -> float:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("ReAct calibration features must be a finite [N, D] matrix")
    if not 0.0 < quantile < 1.0:
        raise ValueError("ReAct quantile must be strictly between zero and one")
    return float(np.quantile(values, quantile))


def react_features(features: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(features)
    if values.ndim != 2 or not np.isfinite(values).all() or not np.isfinite(threshold):
        raise ValueError("Invalid ReAct features or threshold")
    return np.minimum(values, threshold).astype(np.float32, copy=False)


def ocl_score(values: np.ndarray) -> np.ndarray:
    probabilities = torch.softmax(torch.tensor(values, dtype=torch.float32), dim=1)
    return (1.0 - probabilities[:, -1]).numpy().astype(np.float64)



def multi_abstention_score(values: np.ndarray, classes: int) -> np.ndarray:
    if values.ndim != 2 or not 0 < classes < values.shape[1]:
        raise ValueError("Expected K+M logits with K>0 and M>0")
    probabilities = torch.softmax(torch.tensor(values, dtype=torch.float32), dim=1)
    return (1.0 - probabilities[:, classes:].sum(dim=1)).numpy().astype(np.float64)
