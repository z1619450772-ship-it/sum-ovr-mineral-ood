from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .models import LinearHead, _loader, sqrt_inverse_weights


def auxiliary_group_ids(labels, source_groups, mode: str, groups: int = 10,
                        namespace: str = "msad-ocl-v1") -> tuple[np.ndarray, list[str]]:
    """Create auditable abstention targets without looking at evaluation OOD."""
    labels = np.asarray(labels).astype(str)
    source_groups = np.asarray(source_groups).astype(str)
    if len(labels) != len(source_groups):
        raise ValueError("labels and source_groups must have identical length")
    if mode == "single":
        return np.zeros(len(labels), dtype=np.int64), ["unknown"]
    if mode == "semantic":
        names = sorted(set(labels.tolist()))
        mapping = {name: idx for idx, name in enumerate(names)}
        return np.asarray([mapping[x] for x in labels], dtype=np.int64), names
    if mode == "hash":
        if groups < 2:
            raise ValueError("hash control requires at least two groups")
        values = []
        for label, source_group in zip(labels, source_groups):
            token = f"{namespace}\0{label}\0{source_group}".encode("utf-8")
            values.append(int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % groups)
        return np.asarray(values, dtype=np.int64), [f"hash_{i:02d}" for i in range(groups)]
    raise ValueError(f"Unknown abstention grouping mode: {mode}")


def _balanced_aux_loader(features, target_ids, sampling_group_ids, batch_size, seed):
    target_ids = np.asarray(target_ids, dtype=np.int64)
    sampling_group_ids = np.asarray(sampling_group_ids, dtype=np.int64)
    if len(target_ids) != len(sampling_group_ids):
        raise ValueError("target and sampling group ids must have identical length")
    counts = np.bincount(sampling_group_ids)
    if len(counts) == 0 or np.any(counts == 0):
        raise ValueError("Every sampling group must contain samples")
    sample_weights = 1.0 / counts[sampling_group_ids]
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(target_ids), replacement=True, generator=generator,
    )
    dataset = TensorDataset(
        torch.as_tensor(features, dtype=torch.float32),
        torch.as_tensor(target_ids, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)


def train_multi_abstention(teacher, id_features, id_labels, aux_features, aux_group_ids,
                           classes, abstention_classes, device, epochs=30, lr=1e-3,
                           batch_size=256, aux_weight=0.05, seed=42,
                           aux_sampling_group_ids=None):
    """Train K+M detector with a method-independent auxiliary sampler."""
    torch.manual_seed(seed)
    model = LinearHead(id_features.shape[1], classes + abstention_classes).to(device)
    with torch.no_grad():
        model.linear.weight[:classes].copy_(teacher.linear.weight)
        model.linear.bias[:classes].copy_(teacher.linear.bias)
        nn.init.zeros_(model.linear.weight[classes:])
        nn.init.zeros_(model.linear.bias[classes:])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    id_weights = sqrt_inverse_weights(id_labels, classes, device)
    full_weights = torch.cat([id_weights, torch.ones(abstention_classes, device=device)])
    id_loader = _loader(id_features, id_labels, batch_size, True, seed)
    sampling_ids = (
        np.asarray(aux_group_ids, dtype=np.int64)
        if aux_sampling_group_ids is None
        else np.asarray(aux_sampling_group_ids, dtype=np.int64)
    )
    aux_loader = _balanced_aux_loader(
        aux_features, aux_group_ids, sampling_ids, batch_size, seed + 1)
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
            x_aux, y_aux = x_aux.to(device), y_aux.to(device) + classes
            id_loss = F.cross_entropy(model(x_id), y_id, weight=full_weights)
            aux_loss = F.cross_entropy(model(x_aux), y_aux)
            loss = id_loss + aux_weight * aux_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss.detach()); steps += 1
        history.append(total / max(steps, 1))
    return model, history


def train_decoupled_classifier(detector, id_features, id_labels, classes, device,
                               epochs=5, lr=1e-3, batch_size=256, seed=42):
    """Refine an ID-only classifier while keeping the representation fixed."""
    torch.manual_seed(seed)
    model = LinearHead(id_features.shape[1], classes).to(device)
    with torch.no_grad():
        model.linear.weight.copy_(detector.linear.weight[:classes])
        model.linear.bias.copy_(detector.linear.bias[:classes])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    weights = sqrt_inverse_weights(id_labels, classes, device)
    loader = _loader(id_features, id_labels, batch_size, True, seed)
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


def multi_abstention_score(values: np.ndarray, classes: int) -> np.ndarray:
    if values.ndim != 2 or not 0 < classes < values.shape[1]:
        raise ValueError("Expected K+M logits with K>0 and M>0")
    probabilities = torch.softmax(torch.as_tensor(values, dtype=torch.float32), dim=1)
    return (1.0 - probabilities[:, classes:].sum(dim=1)).numpy().astype(np.float64)
