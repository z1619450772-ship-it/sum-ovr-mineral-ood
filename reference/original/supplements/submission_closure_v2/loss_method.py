"""OvR 2x2 loss controls. Only two missing cells are trained by the runner."""
import math
import time
import numpy as np
import torch

from loss_inputs import HEAD_SEED, TEACHER_SEED, tensor_digest
from confirmation import paired_orders
from run_xmix import LinearHead, sqrt_inverse_weights, ovr_id_loss, auxiliary_loss
from common import digest, load_torch, save_torch, write_json

TRAIN_ARMS = ('equal_idonly', 'equal_uniform_only')
WEIGHTS = {
    'equal_idonly': (0., 0.),
    'equal_uniform_only': (0., .5),
    'equal_sum': (.2, 0.),
    'equal_uniform': (.2, .5),
}


def loss_parts(z_id, labels, z_aux, weights, arm):
    if arm not in WEIGHTS:
        raise ValueError('Unknown fixed loss arm: ' + arm)
    li = ovr_id_loss(z_id, labels, weights)
    absolute, uniform = WEIGHTS[arm]
    if absolute == uniform == 0:
        # No auxiliary graph or auxiliary input dependence for ID-only control.
        return li, z_id.new_zeros(())
    if z_aux is None or z_aux.ndim != 2 or z_aux.shape[1] != z_id.shape[1]:
        raise ValueError('Auxiliary logits required for exposure arm')
    spec = dict(name=arm, weight=absolute, relative='uniform' if uniform else 'none',
                beta=uniform, mining=False)
    la, _ = auxiliary_loss(z_aux, spec, .05)
    return li, la


def equal_view(array, banks, views):
    paths = [str(p) for p in array['paths']]
    if not paths:
        raise RuntimeError('Empty feature request')
    for role, bank in banks.items():
        if all(p in bank['lookup'] for p in paths):
            ix = np.array([bank['lookup'][p] for p in paths])
            features = views[role][ix]
            if features.shape != (len(paths), 768) or not np.isfinite(features).all():
                raise RuntimeError('Invalid equal feature view')
            return {**array, 'features': features}
    raise RuntimeError('Request outside allowlisted development features')


def train_head(arm, data, initial, out, token, fold, args, progress, job_index):
    if arm not in WEIGHTS:
        raise ValueError('Unknown loss arm')
    out.mkdir(parents=True, exist_ok=True)
    model = LinearHead(768, 36).to(args.device)
    model.load_state_dict(initial)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    uses_aux = any(WEIGHTS[arm])
    identity = dict(run_hash=token, fold=fold, arm=arm, teacher_seed=TEACHER_SEED,
                    head_seed=HEAD_SEED, initial_sha256=tensor_digest(initial),
                    batch_size=args.batch_size, auxiliary_exposure=uses_aux)
    history, first = [], 0
    if (out / 'latest.pt').exists():
        ck = load_torch(out / 'latest.pt')
        if any(ck.get(k) != v for k, v in identity.items()):
            raise RuntimeError('Resume provenance mismatch')
        model.load_state_dict(ck['state'])
        opt.load_state_dict(ck['optimizer'])
        history, first = ck['history'], ck['epoch']
        if first != len(history) or not 0 <= first <= args.epochs:
            raise RuntimeError('Invalid resume epoch')
        print(f'RESUME {fold} {arm}: {first}/{args.epochs}', flush=True)
    xi = torch.as_tensor(data['train_id']['features'], dtype=torch.float32, device=args.device)
    yi = torch.as_tensor(data['train_id']['labels'], dtype=torch.long, device=args.device)
    # ID-only must not transfer or forward any auxiliary features.
    xa = (torch.as_tensor(data['train_aux']['features'], dtype=torch.float32,
                          device=args.device) if uses_aux else None)
    weights = sqrt_inverse_weights(data['train_id']['labels'], 36, args.device)
    steps = math.ceil(len(xi) / args.batch_size)
    for epoch in range(first, args.epochs):
        began = tick = time.monotonic()
        ids, aux = paired_orders(len(xi), data['train_aux']['names'], epoch,
                                 args.batch_size, HEAD_SEED)
        model.train()
        sums = np.zeros(3)
        for step in range(steps):
            ix = torch.as_tensor(ids[step * args.batch_size:(step + 1) * args.batch_size],
                                 device=args.device)
            z_id = model(xi[ix])
            z_aux = None
            if uses_aux:
                ax = torch.as_tensor(aux[step * args.batch_size:(step + 1) * args.batch_size],
                                     device=args.device)
                z_aux = model(xa[ax])
            li, la = loss_parts(z_id, yi[ix], z_aux, weights, arm)
            loss = li + la
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Missing/nonfinite gradient')
            opt.step()
            sums += [float(loss.detach()), float(li.detach()), float(la.detach())]
            if time.monotonic() - tick >= 15:
                progress.update('head_batch', fold=fold, arm=arm, epoch=epoch + 1,
                                epochs=args.epochs, batch=step + 1, batches=steps)
                tick = time.monotonic()
        rec = dict(epoch=epoch + 1, loss=float(sums[0] / steps),
                   id_loss=float(sums[1] / steps), aux_loss=float(sums[2] / steps),
                   seconds=time.monotonic() - began, optimizer_steps=(epoch + 1) * steps,
                   id_order_sha256=digest(ids.tolist()), aux_order_sha256=digest(aux.tolist()),
                   auxiliary_exposure=uses_aux,
                   aux_order_purpose='training' if uses_aux else 'audit only; never forwarded')
        history.append(rec)
        save_torch(out / 'latest.pt', dict(**identity,
            state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            optimizer=opt.state_dict(), history=history, epoch=epoch + 1))
        write_json(out / 'history.json', history)
        complete = job_index * args.epochs + epoch + 1
        total = 3 * len(TRAIN_ARMS) * args.epochs
        eta = float(np.mean([r['seconds'] for r in history[-3:]])) * (total - complete)
        progress.update('head_epoch', fold=fold, arm=arm, completed_epochs=complete,
                        total_epochs=total, percent=round(100 * complete / total, 2),
                        training_eta_seconds=round(eta, 1), **rec)
    return model, history
