"""Identical ID and auxiliary batches, loss and optimizer settings in every cell."""
import time
import numpy as np
import torch
from matched_spec import HEAD_SEED, EVAL_ROLES, MAIN
from weight_method import loss_parts, check_history
from layers import feature

METRICS = ('macro_far','macro_far_at_id95_roc','macro_auroc','oscr_v2','id_acceptance',
           'tail_correct_accepted','tail_acceptance','fpr_id_at_ood95','macro_f1_k1','accepted_id_error')


def alpha_of(theta, weights, method):
    if theta is None:
        return weights[method].tolist()
    return theta.detach().double().softmax(0).cpu().tolist()


def fit(rt, folder, identity, initial, data, sources, weights, expected, args, job):
    method = identity['method']
    batch = args.batch_size
    model = rt.LinearHead(768,36).to(args.device)
    model.load_state_dict(initial)
    params = list(model.parameters())
    theta = None
    if method == 'learned':
        theta = torch.nn.Parameter(torch.zeros(12, device=args.device))
        params.append(theta)
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=.01)
    labels = data['train_id']['labels']
    target = torch.as_tensor(labels, dtype=torch.long, device=args.device)
    class_w = rt.sqrt_inverse_weights(labels,36,args.device)
    steps = (len(labels)+batch-1)//batch
    path = folder/'latest.pt'
    history = []
    if path.is_file():
        ck=rt.load_torch(path)
        if ck['identity']!=identity:
            raise RuntimeError('Checkpoint identity changed')
        model.load_state_dict(ck['state'])
        if theta is not None:
            with torch.no_grad():
                theta.copy_(ck['theta'])
        opt.load_state_dict(ck['optimizer'])
        history = ck['history']
        if not 1 <= len(history) <= args.epochs:
            raise RuntimeError('Bad epoch count')
        check_history(history,expected,len(history))
        print(f'[RESUME] {folder} epoch={len(history)}')
    if theta is not None and not history:
        for name in ('train_id','train_aux'):
            ix=slice(0,batch)
            x=feature(sources[name],method,ix,theta.double().softmax(0))
            torch.testing.assert_close(x,feature(sources[name],'equal12',ix),rtol=1e-6,atol=1e-6)
    tag=f"{identity['seed']} {identity['fold']} {method}"
    for epoch in range(len(history),args.epochs):
        start=time.monotonic()
        ids,aux=rt.paired_orders(len(labels),data['train_aux']['names'],epoch,batch,HEAD_SEED)
        entry=dict(epoch=epoch+1,id_order_sha256=rt.digest(ids.tolist()),
                   aux_order_sha256=rt.digest(aux.tolist()),optimizer_steps=(epoch+1)*steps)
        if expected is not None and any(expected[epoch][k]!=v for k,v in entry.items()):
            raise RuntimeError('Order does not match frozen reference')
        ids,aux=[torch.as_tensor(x,device=args.device) for x in (ids,aux)]
        losses=[]
        for k in range(steps):
            sl=slice(k*batch,(k+1)*batch)
            alpha=None if theta is None else theta.double().softmax(0)
            xi=feature(sources['train_id'],method,ids[sl],alpha)
            xa=feature(sources['train_aux'],method,aux[sl],alpha)
            li,la,_=loss_parts(model(xi),target[ids[sl]],model(xa),class_w,MAIN)
            loss=li+la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is None for p in params):
                raise RuntimeError('Disconnected gradient')
            if not torch.isfinite(torch.stack([loss.detach()]+[p.grad.norm() for p in params])).all():
                raise RuntimeError('Nonfinite loss or gradient')
            if theta is not None and not epoch and not k and theta.grad.norm().item()==0:
                raise RuntimeError('Layer logits did not receive gradient')
            opt.step()
            losses.append(loss.detach())
        entry.update(loss=float(torch.stack(losses).mean()),seconds=time.monotonic()-start,
                     alpha=alpha_of(theta,weights,method))
        history.append(entry)
        rt.save_torch(path,dict(identity=identity,state=model.state_dict(),optimizer=opt.state_dict(),
                                theta=None if theta is None else theta.detach().cpu(),history=history))
        rt.write_json(folder/'history.json',history)
        done=(job-1)*args.epochs+epoch+1
        total=args.jobs*args.epochs
        eta=np.mean([x['seconds'] for x in history[-5:]])*(total-done)/60
        print(f'[HEAD {job}/{args.jobs}] {tag} epoch={epoch+1}/{args.epochs} '
              f'heads={100*done/total:.1f}% loss={entry["loss"]:.5f} train-only ETA~{eta:.1f} min')
    check_history(history,expected,args.epochs)
    return model.eval(),history


@torch.inference_mode()
def assess(rt,model,method,alpha,sources,arrays,pred,inputs,device):
    scores={}
    for role in EVAL_ROLES:
        a=torch.tensor(alpha,dtype=torch.float64,device=device)
        zz=[model(feature(sources[role],method,slice(i,i+512),a)).cpu()
            for i in range(0,len(arrays[role]['paths']),512)]
        scores[role]=rt.known_scores(torch.cat(zz).numpy(),'ovr')
    m=rt.operating_metrics(scores,pred,arrays,inputs,.95)
    m['tail_acceptance']=m['id_groups_macro']['tail']['acceptance']
    m['tail_correct_accepted']=m['id_groups_macro']['tail']['correct_and_accepted']
    out={k:float(m[k]) for k in (*METRICS,'threshold')}
    if not np.isfinite(list(out.values())).all():
        raise RuntimeError('Nonfinite metric')
    return out
