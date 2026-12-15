"""Fixed head controls; no test-dependent selection or architecture change."""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from .abstention import _balanced_aux_loader
from .models import _loader, sqrt_inverse_weights
from .ovr import OVRHead, ovr_id_loss, ovr_aux_loss

# For K=36, mean_sum equals 0.2 * sum_j softplus(z_j).
# Scale sensitivity is NOT exact gradient matching.
HEAD_SPECS = (('none', 'none', 0.), ('mean_020', 'mean', .2),
              ('mean_100', 'mean', 1.), ('mean_sum', 'mean', 7.2),
              ('hard_020', 'hard', .2))


def train_head(teacher, id_features, id_labels, aux_features, groups, classes,
               device, *, mode, weight, seed, epochs=25, batch_size=256,
               progress=True, on_epoch=None):
    """Same optimizer/sampling/order as train_ovr_head, plus progress/loss audit."""
    if mode not in ('none', 'mean', 'hard') or epochs < 1 or weight < 0:
        raise ValueError('Invalid head configuration')
    if len(id_features) != len(id_labels) or not len(id_features):
        raise ValueError('Invalid ID arrays')
    if mode != 'none' and (not len(aux_features) or len(aux_features) != len(groups)):
        raise ValueError('Invalid auxiliary arrays')
    torch.manual_seed(seed)
    model = OVRHead(id_features.shape[1], classes).to(device)
    model.load_state_dict(teacher.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    weights = sqrt_inverse_weights(np.asarray(id_labels), classes, device)
    id_loader = _loader(id_features, id_labels, batch_size, True, seed)
    aux_loader = None if mode == 'none' else _balanced_aux_loader(
        aux_features, np.zeros(len(aux_features), dtype=np.int64),
        np.asarray(groups, dtype=np.int64), batch_size, seed + 1)
    history = []
    for epoch in range(epochs):
        model.train()
        sums = np.zeros(3, dtype=float)
        steps = 0
        aux_iter = iter(aux_loader) if aux_loader is not None else None
        batches = tqdm(id_loader, desc=f'{mode} w={weight:g} epoch {epoch+1}/{epochs}',
                       disable=not progress, mininterval=10, leave=True)
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            id_loss = ovr_id_loss(model(x), y, weights)
            if aux_iter is None:
                aux_loss = torch.zeros((), device=device)
            else:
                try:
                    xa, _ = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_loader)
                    xa, _ = next(aux_iter)
                aux_loss = ovr_aux_loss(model(xa.to(device)), mode)
            loss = id_loss + weight * aux_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite head loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sums += [float(loss.detach()), float(id_loss.detach()), float(aux_loss.detach())]
            steps += 1
        record = dict(zip(('loss', 'id_loss', 'aux_loss'), (sums / steps).tolist()))
        record['epoch'] = epoch + 1
        record['weighted_aux_loss'] = weight * record['aux_loss']
        history.append(record)
        if on_epoch is not None:
            on_epoch(history)
    return model, history


def decision_evidence(teacher_logits, expert_logits, threshold):
    """Decision trace, not a mineral-property or causal explanation."""
    t, z = np.asarray(teacher_logits), np.asarray(expert_logits)
    if t.ndim != 2 or z.shape != t.shape or z.shape[1] < 2:
        raise ValueError('Teacher/expert shape mismatch')
    if not np.isfinite(t).all() or not np.isfinite(z).all() or not np.isfinite(threshold):
        raise ValueError('Non-finite inference input')
    p = torch.sigmoid(torch.as_tensor(z, dtype=torch.float32)).numpy()
    order = np.argsort(-p, axis=1, kind='stable')
    index = np.arange(len(p))
    top, runner = order[:, 0], order[:, 1]
    score = p[index, top]
    teacher = t.argmax(axis=1)
    return {'teacher': teacher, 'expert': top, 'score': score,
            'runner_score': p[index, runner], 'accepted': score >= threshold,
            'teacher_expert_disagree': teacher != top,
            'prediction': np.where(score >= threshold, teacher, -1)}
