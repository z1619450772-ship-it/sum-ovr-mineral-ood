from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


class RNAAdapter(nn.Module):
    """Small BN adapter for applying RNA to frozen transformer features."""

    def __init__(self, input_dim: int, classes: int, feature_dim: int = 512,
                 projection_dim: int = 128):
        super().__init__()
        self.representation = nn.Sequential(
            nn.Linear(input_dim, feature_dim),
            nn.BatchNorm1d(feature_dim, affine=False),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(feature_dim, classes)
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim),
        )

    def forward_features(self, values):
        return self.representation(values)

    def forward_classifier(self, features):
        return self.classifier(features)

    def forward_projection(self, features):
        return self.projection(features)

    def forward(self, values):
        features = self.forward_features(values)
        return self.forward_classifier(features), features


def representation_norm_score(model: RNAAdapter, features: np.ndarray, device: str,
                              batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_scores = [], []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            values = torch.as_tensor(
                features[start:start + batch_size], dtype=torch.float32, device=device
            )
            logits, representation = model(values)
            all_logits.append(logits.cpu().numpy())
            all_scores.append(representation.norm(dim=1).cpu().numpy())
    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_scores, axis=0).astype(np.float64),
    )


def _id_loader(features, labels, batch_size, seed):
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(
        torch.as_tensor(features, dtype=torch.float32),
        torch.as_tensor(labels, dtype=torch.long),
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, generator=generator
    )


def _balanced_aux_loader(features, group_ids, batch_size, seed):
    group_ids = np.asarray(group_ids, dtype=np.int64)
    counts = np.bincount(group_ids)
    if len(counts) == 0 or np.any(counts == 0):
        raise ValueError("Every auxiliary group must contain samples")
    weights = 1.0 / counts[group_ids]
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=max(len(group_ids), batch_size),
        replacement=True,
        generator=generator,
    )
    dataset = TensorDataset(
        torch.as_tensor(features, dtype=torch.float32),
        torch.as_tensor(group_ids, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)


def train_rna_adapter(
    id_features: np.ndarray,
    id_labels: np.ndarray,
    aux_features: np.ndarray,
    aux_group_ids: np.ndarray,
    class_counts: np.ndarray,
    classes: int,
    device: str,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 256,
    rna_weight: float = 0.5,
    tau: float = 1.0,
    use_aux_bn: bool = True,
    seed: int = 42,
):
    """Train LA(+RNA) while auxiliary samples only enter shared BN statistics."""
    if len(class_counts) != classes or np.any(np.asarray(class_counts) <= 0):
        raise ValueError("class_counts must be positive with one entry per class")
    torch.manual_seed(seed)
    model = RNAAdapter(id_features.shape[1], classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    prior = np.asarray(class_counts, dtype=np.float64)
    prior = prior / prior.sum()
    log_prior = torch.as_tensor(np.log(prior), dtype=torch.float32, device=device)

    id_loader = _id_loader(id_features, id_labels, batch_size, seed)
    aux_loader = (
        _balanced_aux_loader(aux_features, aux_group_ids, batch_size, seed + 1)
        if use_aux_bn else None
    )
    history = []
    for _ in range(epochs):
        model.train()
        aux_iter = iter(aux_loader) if aux_loader is not None else None
        total = total_la = total_rna = 0.0
        steps = 0
        for id_values, labels in id_loader:
            id_values = id_values.to(device)
            labels = labels.to(device)
            if aux_iter is not None:
                try:
                    aux_values, _ = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_loader)
                    aux_values, _ = next(aux_iter)
                all_values = torch.cat([id_values, aux_values.to(device)], dim=0)
            else:
                all_values = id_values
            all_representations = model.forward_features(all_values)
            id_representations = all_representations[:len(labels)]
            id_logits = model.forward_classifier(id_representations)
            adjusted_logits = id_logits + tau * log_prior.unsqueeze(0)
            la_loss = F.cross_entropy(adjusted_logits, labels)
            projected = model.forward_projection(id_representations)
            rna_loss = -torch.log1p(projected.norm(dim=1)).mean()
            loss = la_loss + rna_weight * rna_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
            total_la += float(la_loss.detach())
            total_rna += float(rna_loss.detach())
            steps += 1
        scheduler.step()
        history.append({
            "loss": total / max(steps, 1),
            "la_loss": total_la / max(steps, 1),
            "rna_loss": total_rna / max(steps, 1),
            "lr": float(scheduler.get_last_lr()[0]),
        })
    return model, history

