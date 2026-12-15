"""Uniform softmax-OE controls on existing frozen features, not end-to-end OE."""
from __future__ import annotations

import math
import time
import numpy as np
import torch
from torch.nn import functional as F

from mineral_ftof.abstention import _balanced_aux_loader, auxiliary_group_ids
from mineral_ftof.models import LinearHead, _loader, sqrt_inverse_weights, logits, msp_score
from mineral_ftof.fusion import energy_known_score
from mineral_ftof.ovr import ovr_score
from mineral_ftof.calibration import id_threshold
from mineral_ftof.sumovr_eval import load_linear

from common import (HEADS, PARENT, ROLES, load_torch, save_torch, load_npz, save_npz,
                    read_json, write_json, freeze_json, sha)


def uniform_loss(z):
    return (torch.logsumexp(z, dim=1) - z.mean(dim=1)).mean()


def fit_head(state, train, aux, groups, *, seed, weight, device, epochs=25, batch=256, callback=None):
    torch.manual_seed(seed)
    classes, dim = state['linear.weight'].shape
    head = LinearHead(dim, classes).to(device)
    head.load_state_dict(state, strict=True)
    before = {k: v.detach().cpu().clone() for k, v in state.items()}
    weights = sqrt_inverse_weights(train['labels'], classes, device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    il = _loader(train['features'], train['labels'], batch, True, seed)
    al = None if weight == 0 else _balanced_aux_loader(
        aux['features'], np.zeros(len(aux['features']), dtype=np.int64), groups, batch, seed+1)
    history = []
    start = time.monotonic()
    for epoch in range(epochs):
        head.train()
        it = iter(al) if al is not None else None
        totals = np.zeros(5)
        for step, (x, y) in enumerate(il, 1):
            x, y = x.to(device), y.to(device)
            ce = F.cross_entropy(head(x), y, weight=weights)
            ul = torch.zeros((), device=device)
            if it is not None:
                try:
                    a, _ = next(it)
                except StopIteration:
                    it = iter(al)
                    a, _ = next(it)
                ul = uniform_loss(head(a.to(device)))
            loss = ce + weight * ul
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite OE loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.sqrt(sum(p.grad.detach().square().sum() for p in head.parameters()))
            if not torch.isfinite(norm):
                raise RuntimeError('Non-finite OE gradient')
            optimizer.step()
            totals += [float(loss.detach()), float(ce.detach()), float(ul.detach()),
                       float(norm.detach()), float((head(x).argmax(1) == y).float().mean().detach())]
            if callback and (step == 1 or step % 100 == 0 or step == len(il)):
                callback(epoch+1, step, len(il), history, None)
        means = totals / len(il)
        record = dict(zip(('loss', 'id_ce', 'aux_ce', 'gradient_l2', 'train_batch_accuracy'), means.tolist()))
        record.update(epoch=epoch+1, steps=len(il), weighted_aux_loss=weight*means[2],
                      aux_kl_uniform=float(means[2]-math.log(classes)) if al is not None else None,
                      elapsed_seconds=time.monotonic()-start)
        history.append(record)
        if callback:
            callback(epoch+1, len(il), len(il), history, record)
    if any(not torch.equal(before[k], state[k].cpu()) for k in before):
        raise RuntimeError('Original Teacher was mutated')
    return {k: v.detach().cpu() for k, v in head.state_dict().items()}, history


def train_seed(inputs, root, token, seed, device, progress):
    out = root / f'seed{seed}'
    out.mkdir(exist_ok=True)
    train, aux = inputs.cache(seed, 'train_id'), inputs.cache(seed, 'train_aux')
    groups, _ = auxiliary_group_ids(aux['names'], [r['source_group'] for r in inputs.rows['train_aux']], 'semantic')
    state = inputs.checkpoints[seed]['teacher_head']
    for number, (name, weight) in enumerate(HEADS, 1):
        path = out / f'{name}.pt'
        if path.exists():
            ck = load_torch(path)
            if ck['token'] != token or ck['seed'] != seed or ck['name'] != name or ck['weight'] != weight or len(ck['history']) != 25:
                raise RuntimeError('Completed head mismatch')
            progress.update('oe_reuse', seed=seed, head=name)
            continue

        def callback(epoch, step, total, history, record):
            progress.update('oe_train', seed=seed, head=name, head_index=number, heads_per_seed=4,
                            epoch=epoch, epochs=25, batch=step, batches=total,
                            **({'loss': record['loss'], 'id_ce': record['id_ce']} if record else {}))
            if record:
                write_json(out / f'{name}_history.json', history)

        result, history = fit_head(state, train, aux, groups, seed=seed, weight=weight, device=device, callback=callback)
        if sum(r['steps'] for r in history) != 8875:
            raise RuntimeError('Unmatched head budget')
        save_torch(path, {'token': token, 'seed': seed, 'name': name, 'weight': weight,
                          'state': result, 'history': history, 'steps': 8875})
    del train, aux


def score_role(inputs, root, seed, role, device, frozen=None):
    arrays = inputs.cache(seed, role, frozen)
    features = arrays.pop('features')
    teacher = load_linear(inputs.checkpoints[seed]['teacher_head'], device)
    t = logits(teacher, features, device)
    values = {'teacher_prediction': t.argmax(1), 'energy': energy_known_score(t)}
    for name in ('sum_ovr', 'hard_020'):
        path = PARENT / f'seed{seed}' / f'head_{name}.pt'
        old = load_torch(path, inputs.input_hashes[str(path)])
        values[name] = ovr_score(logits(load_linear(old['state'], device), features, device))
    for name, _ in HEADS:
        model = load_torch(root / f'seed{seed}' / f'{name}.pt')
        z = logits(load_linear(model['state'], device), features, device)
        values[name + '_msp'] = msp_score(z)
        values[name + '_energy'] = energy_known_score(z)
        values[name + '_prediction'] = z.argmax(1)
        p = torch.softmax(torch.as_tensor(z), 1).numpy()
        values[name + '_entropy'] = -(p * np.log(np.maximum(p, 1e-30))).sum(1) / np.log(z.shape[1])
    if any(not np.isfinite(v).all() for v in values.values()):
        raise RuntimeError('Non-finite detection output')
    return arrays, values


def threshold_seed(inputs, root, token, seed, device, progress):
    out = root / f'seed{seed}'
    path = out / 'thresholds.json'
    if path.exists():
        value = read_json(path)
        if value['token'] != token:
            raise RuntimeError('Threshold protocol mismatch')
        for name, expected in value['models'].items():
            if sha(out / name) != expected:
                raise RuntimeError('Head changed after thresholding')
        load_npz(out / 'threshold_scores.npz', value['threshold_scores_sha256'])
        return
    progress.update('oe_threshold', seed=seed, role='threshold_id')
    arrays, values = score_role(inputs, root, seed, 'threshold_id', device)
    score_names = ['energy', 'sum_ovr', 'hard_020'] + [f'{n}_{s}' for n, _ in HEADS for s in ('msp', 'energy')]
    cuts = {n: id_threshold(values[n], .95) for n in score_names}
    old = read_json(PARENT / f'seed{seed}' / 'thresholds_before_test.json')['thresholds']
    for name in ('energy', 'sum_ovr', 'hard_020'):
        if not np.isclose(cuts[name], old[name], rtol=0, atol=1e-7):
            raise RuntimeError(f'Original threshold replay failed: {seed} {name}')
        cuts[name] = old[name]
    save_npz(out / 'threshold_scores.npz', {**arrays, **values})
    freeze_json(path, {'token': token, 'seed': seed, 'thresholds': cuts,
        'threshold_scores_sha256': sha(out / 'threshold_scores.npz'),
        'models': {f'{n}.pt': sha(out / f'{n}.pt') for n, _ in HEADS},
        'acceptance': {n: float((values[n] >= cuts[n]).mean()) for n in score_names}})
