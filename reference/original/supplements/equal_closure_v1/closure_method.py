"""Fixed ablations and softmax OE controls, not a new method search."""
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from closure_inputs import HEAD_SEED, tensor_digest
from confirmation import paired_orders
from run_xmix import LinearHead, sqrt_inverse_weights, ovr_id_loss, auxiliary_loss, SPECS
from common import digest, load_torch, save_torch, write_json

TRAIN_ARMS = ('equal_sum', 'equal_constnorm_uniform', 'last_oe050', 'equal_oe050')
SPECS_BY_NAME = {s['name']:s for s in SPECS}


def loss_parts(z_id, labels, z_aux, weights, arm):
    if arm in ('last_uniform', 'equal_uniform', 'equal_constnorm_uniform', 'equal_sum'):
        li = ovr_id_loss(z_id, labels, weights)
        spec = SPECS_BY_NAME['sum' if arm == 'equal_sum' else 'sum_uniform']
        la, _ = auxiliary_loss(z_aux, spec, .05)
    elif arm in ('last_oe050', 'equal_oe050'):
        li = F.cross_entropy(z_id, labels, weight=weights)
        la = .5*(torch.logsumexp(z_aux, dim=1)-z_aux.mean(dim=1)).mean()
    else:
        raise ValueError('Unknown frozen arm: '+arm)
    return li, la


def constant_scale(train_id_last):
    """Train-ID ONLY; one constant shared by every training/evaluation role."""
    x = np.asarray(train_id_last)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid Train-ID last features')
    norm = np.linalg.norm(x, axis=1)
    if np.any(norm <= 0): raise ValueError('Zero Train-ID norm')
    return float(norm.astype(np.float64).mean())


def remove_sample_norm(equal, last, scale):
    """Constant-scale counterfactual; preserves layer agreement magnitude.

    Not final L2 normalization, and not a unit-scale ablation (which would
    confound sample-norm removal with a large change of optimizer input scale).
    """
    equal, last = np.asarray(equal), np.asarray(last)
    if (equal.shape != last.shape or equal.ndim != 2 or scale <= 0 or not np.isfinite(scale)
            or not np.isfinite(equal).all() or not np.isfinite(last).all()):
        raise ValueError('Invalid constant-scale view')
    norm = np.linalg.norm(last, axis=1)
    if np.any(norm <= 0): raise ValueError('Zero last norm')
    return (equal.astype(np.float64)*(scale/norm.astype(np.float64))[:,None]).astype(np.float32)


def view_for(arrays, banks, equal_views, arm, scale):
    if arm in ('last_uniform', 'last_oe050'): return arrays
    for role,b in banks.items():
        if str(arrays['paths'][0]) in b['lookup']:
            ix = np.array([b['lookup'][str(p)] for p in arrays['paths']])
            x = equal_views[role][ix]
            if arm == 'equal_constnorm_uniform': x = remove_sample_norm(x, arrays['features'], scale)
            elif arm not in ('equal_sum', 'equal_uniform', 'equal_oe050'): raise ValueError(arm)
            return {**arrays, 'features':x}
    raise RuntimeError('Feature request outside allowed development caches')


def known_scores(z, kind):
    z = torch.as_tensor(z)
    if z.ndim != 2 or not torch.isfinite(z).all(): raise ValueError('Invalid logits')
    if kind == 'ovr': s = z.sigmoid().max(1).values
    elif kind == 'msp': s = z.softmax(1).max(1).values
    elif kind == 'maxlogit': s = z.max(1).values
    elif kind == 'energy': s = torch.logsumexp(z,dim=1)  # -Energy, T=1, high=ID
    else: raise ValueError(kind)
    return s.detach().cpu().numpy().astype(float)


def train_head(arm, data, initial, out, token, fold, args, progress, job_index):
    """Same optimization/samples as locked parent; only specified loss changes."""
    out.mkdir(parents=True,exist_ok=True)
    model = LinearHead(768,36).to(args.device); model.load_state_dict(initial)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    identity = dict(run_hash=token,fold=fold,arm=arm,head_seed=HEAD_SEED,
        initial_sha256=tensor_digest(initial),batch_size=args.batch_size)
    history, first = [], 0
    if (out/'latest.pt').exists():
        ck = load_torch(out/'latest.pt')
        if any(ck.get(k)!=v for k,v in identity.items()): raise RuntimeError('Resume provenance mismatch')
        model.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer'])
        history, first = ck['history'],ck['epoch']
        if first!=len(history) or not 0<=first<=args.epochs: raise RuntimeError('Invalid resume epoch')
    xi = torch.as_tensor(data['train_id']['features'],dtype=torch.float32,device=args.device)
    yi = torch.as_tensor(data['train_id']['labels'],dtype=torch.long,device=args.device)
    xa = torch.as_tensor(data['train_aux']['features'],dtype=torch.float32,device=args.device)
    weights = sqrt_inverse_weights(data['train_id']['labels'],36,args.device)
    steps = math.ceil(len(xi)/args.batch_size)
    for epoch in range(first,args.epochs):
        began = tick = time.monotonic(); sums = np.zeros(3)
        ids,aux = paired_orders(len(xi),data['train_aux']['names'],epoch,args.batch_size,HEAD_SEED)
        model.train()
        for step in range(steps):
            ix = torch.as_tensor(ids[step*args.batch_size:(step+1)*args.batch_size],device=args.device)
            ax = torch.as_tensor(aux[step*args.batch_size:(step+1)*args.batch_size],device=args.device)
            li,la = loss_parts(model(xi[ix]),yi[ix],model(xa[ax]),weights,arm)
            loss = li+la
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Nonfinite/missing gradient')
            opt.step();sums += [float(loss.detach()),float(li.detach()),float(la.detach())]
            if time.monotonic()-tick>15:
                progress.update('head_batch',fold=fold,arm=arm,epoch=epoch+1,batch=step+1,batches=steps)
                tick = time.monotonic()
        rec = dict(epoch=epoch+1,loss=float(sums[0]/steps),id_loss=float(sums[1]/steps),
            aux_loss=float(sums[2]/steps),seconds=time.monotonic()-began,optimizer_steps=(epoch+1)*steps,
            id_order_sha256=digest(ids.tolist()),aux_order_sha256=digest(aux.tolist()))
        history.append(rec)
        save_torch(out/'latest.pt',dict(**identity,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=opt.state_dict(),history=history,epoch=epoch+1))
        write_json(out/'history.json',history)
        complete=job_index*args.epochs+epoch+1;total=3*len(TRAIN_ARMS)*args.epochs
        progress.update('head_epoch',fold=fold,arm=arm,completed_epochs=complete,total_epochs=total,
            percent=round(100*complete/total,2),training_eta_seconds=round(
                float(np.mean([r['seconds'] for r in history[-3:]]))*(total-complete),1),**rec)
    return model,history
