"""Restore original AdamW moments and continue the same global epoch stream."""
from copy import deepcopy
import math
import time
import numpy as np
import torch
from budget_spec import HEAD_SEED, SOURCE_EPOCH, BY_NAME
from baseline_methods import BaselineHead, loss_parts as baseline_loss


def make_model(rt,method,initial,device):
    if method=='sum_ovr':
        return rt.LinearHead(initial['linear.weight'].shape[1],initial['linear.weight'].shape[0]).to(device)
    arm=BY_NAME[method]
    return BaselineHead(initial,arm.family,arm.hidden_binary).to(device)


def step_count(optimizer):
    values=[float(s['step']) for s in optimizer.state.values()]
    if not values or len(set(values))!=1:
        raise RuntimeError('AdamW parameters have missing or inconsistent step counters')
    return int(values[0])


def restore_optimizer(model,ck,device):
    model.load_state_dict(ck['state'],strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    # Torch may reuse CPU state tensors when no cast/device copy is required.
    # Clone the state so advancing the optimizer cannot mutate the source object.
    optimizer.load_state_dict(deepcopy(ck['optimizer']))
    for param in model.parameters():
        state=optimizer.state[param]
        if not {'step','exp_avg','exp_avg_sq'}<=set(state):
            raise RuntimeError('Cannot continue a reset or incomplete AdamW state')
        if (state['exp_avg'].shape!=param.shape or state['exp_avg_sq'].shape!=param.shape
                or state['exp_avg'].device!=param.device or state['exp_avg_sq'].device!=param.device):
            raise RuntimeError('Restored AdamW moments do not match parameter order/device')
    return optimizer


def loss_parts(rt,method,model,xi,yi,xa,weights,prior,margins):
    if method=='sum_ovr':
        from weight_method import loss_parts as original_main_loss
        from matched_spec import MAIN
        li,la,_=original_main_loss(model(xi),yi,model(xa),weights,MAIN)
        return li+la,dict(classification_loss=li,detection_loss=la,gamma_loss=li.new_zeros(()))
    loss,parts=baseline_loss(model,xi,yi,xa,weights,prior,BY_NAME[method],margins)
    return loss,dict(classification_loss=parts['classification'],
                     detection_loss=parts['detection'],gamma_loss=parts['gamma'])


def stream_for(rt,n,names,global_epoch,batch):
    """global_epoch=51 resumes RNG epoch index50; never reset the stream to0."""
    ids,aux=rt.paired_orders(n,names,global_epoch-1,batch,HEAD_SEED)
    return ids,aux,dict(id_order_sha256=rt.digest(ids.tolist()),aux_order_sha256=rt.digest(aux.tolist()))


def continue_head(rt,method,tensors,initial,source,folder,identity,cfg,device,progress,
                  job_index,total_jobs,on_budget,expected_streams=None):
    """on_budget gets the original epoch50 state, then all scheduled checkpoints.

    `source` is read-only. All newly saved checkpoints/history live under folder.
    Both branches restore AdamW rather than reinitializing it at epoch50.
    """
    model=make_model(rt,method,initial,device)
    folder.mkdir(parents=True,exist_ok=True)
    source_history=deepcopy(source['history'])
    history=deepcopy(source_history)
    optimizer=restore_optimizer(model,source,device)
    base_steps=step_count(optimizer)
    margins=source.get('margins')
    if source['epoch']!=SOURCE_EPOCH or len(history)!=SOURCE_EPOCH:
        raise RuntimeError('Continuation must begin at epoch50')
    # Replay/check source scores before an optimizer update or resume.
    on_budget(SOURCE_EPOCH,model,source)
    path=folder/'latest.pt'
    if path.exists():
        ck=rt.load_torch(path)
        if ck['identity']!=identity or ck.get('margins')!=margins:
            raise RuntimeError('Continuation resume identity/margins changed')
        history=ck['history']
        if (ck['epoch']!=len(history) or history[:SOURCE_EPOCH]!=source_history
                or not SOURCE_EPOCH < len(history)<=cfg['target_epoch']):
            raise RuntimeError('Resumed history does not extend original50 exactly')
        optimizer=restore_optimizer(model,ck,device)
        print(f"RESUME {method} global epoch {len(history)}/{cfg['target_epoch']} (not from scratch)",flush=True)
    xi,yi,xa,weights,prior,names=tensors
    steps=math.ceil(len(xi)/cfg['batch_size'])
    for row in history[SOURCE_EPOCH:]:
        epoch=int(row['epoch'])
        _,_,stream=stream_for(rt,len(xi),names,epoch,cfg['batch_size'])
        if (any(row[k]!=v for k,v in stream.items()) or
                row['optimizer_steps']!=base_steps+(epoch-SOURCE_EPOCH)*steps):
            raise RuntimeError('Resumed epoch data stream/step count changed')
        if expected_streams is not None and any(row[k]!=expected_streams[epoch][k] for k in stream):
            raise RuntimeError('Resumed method no longer matches main sample stream')
    if step_count(optimizer)!=base_steps+(len(history)-SOURCE_EPOCH)*steps:
        raise RuntimeError('AdamW step counter was reset or shifted')
    # A crash after a checkpoint save but before its evaluation is recoverable.
    for budget in cfg['budgets'][1:]:
        bp=folder/f'epoch_{budget:03d}.pt'
        if budget<=len(history):
            if not bp.exists():
                raise RuntimeError('Missing scheduled checkpoint after resumed epoch')
            bc=rt.load_torch(bp)
            if bc['identity']!=identity or bc['epoch']!=budget:
                raise RuntimeError('Scheduled checkpoint identity changed')
            bm=make_model(rt,method,initial,device);bm.load_state_dict(bc['state'])
            on_budget(budget,bm,bc);del bm
    for epoch in range(len(history)+1,cfg['target_epoch']+1):
        began=tick=time.monotonic()
        ids,aux,stream=stream_for(rt,len(xi),names,epoch,cfg['batch_size'])
        if expected_streams is not None and any(stream[k]!=expected_streams[epoch][k] for k in stream):
            raise RuntimeError('Data stream differs from the same-epoch main control')
        sums=np.zeros(4,np.float64);max_gradient=0.
        model.train()
        for batch in range(steps):
            ix=torch.as_tensor(ids[batch*cfg['batch_size']:(batch+1)*cfg['batch_size']],device=device)
            ax=torch.as_tensor(aux[batch*cfg['batch_size']:(batch+1)*cfg['batch_size']],device=device)
            loss,parts=loss_parts(rt,method,model,xi[ix],yi[ix],xa[ax],weights,prior,margins)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite continued loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Missing/nonfinite continued gradient')
            gn=torch.sqrt(sum(p.grad.detach().square().sum() for p in model.parameters()))
            max_gradient=max(max_gradient,float(gn));optimizer.step()
            sums += [float(v.detach()) for v in (loss,parts['classification_loss'],parts['detection_loss'],parts['gamma_loss'])]
            if time.monotonic()-tick>=15:
                progress.update('continued_batch',teacher_seed=identity['teacher_seed'],fold=identity['fold'],
                    method=method,job=job_index+1,total_continuations=total_jobs,
                    global_epoch=epoch,target_epoch=cfg['target_epoch'],batch=batch+1,batches=steps)
                tick=time.monotonic()
        optimizer_steps=base_steps+(epoch-SOURCE_EPOCH)*steps
        if step_count(optimizer)!=optimizer_steps:
            raise RuntimeError('Continued AdamW steps did not advance as expected')
        row=dict(epoch=epoch,seconds=time.monotonic()-began,**stream,
            optimizer_steps=optimizer_steps,max_parameter_gradient_norm=max_gradient,
            **dict(zip(('loss','classification_loss','detection_loss','gamma_loss'),(sums/steps).tolist())))
        history.append(row)
        ck=dict(identity=identity,source_identity=source['identity'],margins=margins,
            epoch=epoch,history=history,source_epoch=SOURCE_EPOCH,
            state={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict())
        # Save a scheduled checkpoint first: a crash must not leave latest ahead
        # of a scheduled checkpoint that cannot be reconstructed on resume.
        if epoch in cfg['budgets']:rt.save_torch(folder/f'epoch_{epoch:03d}.pt',ck)
        rt.save_torch(path,ck);rt.write_json(folder/'history.json',history)
        done=job_index*(cfg['target_epoch']-SOURCE_EPOCH)+epoch-SOURCE_EPOCH
        total=total_jobs*(cfg['target_epoch']-SOURCE_EPOCH)
        sec=float(np.mean([r['seconds'] for r in history[max(SOURCE_EPOCH,len(history)-5):]]))
        progress.update('continued_epoch',teacher_seed=identity['teacher_seed'],fold=identity['fold'],method=method,
            job=job_index+1,total_continuations=total_jobs,global_epoch=epoch,target_epoch=cfg['target_epoch'],
            completed_new_epochs=done,total_new_epochs=total,percent=round(100*done/total,2),
            training_eta_seconds=round(sec*(total-done),1),loss=row['loss'],detection_loss=row['detection_loss'])
        print(f"[CONTINUE {job_index+1}/{total_jobs}] seed={identity['teacher_seed']} {identity['fold']} {method} "
              f"epoch={epoch}/{cfg['target_epoch']} added={done}/{total} ETA~{sec*(total-done)/60:.1f}min",flush=True)
        if epoch in cfg['budgets']:on_budget(epoch,model,ck)
    if len(history)!=cfg['target_epoch'] or history[:SOURCE_EPOCH]!=source_history:
        raise RuntimeError('Incomplete continuation or modified source history')
    return history
