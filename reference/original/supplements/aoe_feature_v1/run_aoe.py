#!/usr/bin/env python
"""Paired five-epoch detection-head pilot; no backbone training or final testing."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'supplements/patt_fc_v1'))
from patt_inputs import PattInputs,safe_child
from patt_fc import ROLES
from run_patt import assess,identity_audit,verify_artifacts,FIELDS
from common import (sha,digest,read_json,write_json,freeze_json,save_torch,
                    load_torch,save_npz,Progress)
from run import logits,write_csv
from mineral_ftof.models import LinearHead,sqrt_inverse_weights
from mineral_ftof.ovr import ovr_id_loss
from mineral_ftof.submission_eval import paired_group_far_ci
from aoe_method import (ARMS,PRIMARY,EPOCHS,FEATURE_RELATIVE_RADIUS,feature_epsilon,
                        perturb,exposure_loss,epoch_streams,module_gate)

HERE=Path(__file__).resolve().parent
ROOT=PROJECT/'results/aoe_feature_dev_v1'


def state_digest(state):
    return digest({k:v.detach().cpu().tolist() for k,v in state.items()})


def train_head(arm,data,initial,out,token,fold,args,epsilon,progress):
    out.mkdir(parents=True,exist_ok=True)
    model=LinearHead(initial['linear.weight'].shape[1],initial['linear.weight'].shape[0]).to(args.device)
    model.load_state_dict(initial)
    initial_hash=state_digest(initial)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    history,examples,first=[],[],0
    if (out/'latest.pt').exists():
        ck=load_torch(out/'latest.pt')
        if (ck['run_hash']!=token or ck['arm']!=arm or ck['fold']!=fold
                or ck['initial_hash']!=initial_hash or ck['epsilon']!=epsilon):
            raise RuntimeError('Resume provenance mismatch')
        model.load_state_dict(ck['state']); opt.load_state_dict(ck['optimizer'])
        history,examples,first=ck['history'],ck['examples'],ck['epoch']
        if first!=len(history) or not 0<=first<=args.epochs: raise RuntimeError('Invalid resume epoch')
        print('RESUME',fold,arm,'extra epochs complete:',first,flush=True)
    xi=torch.as_tensor(data['train_id']['features'],device=args.device,dtype=torch.float32)
    yi=torch.as_tensor(data['train_id']['labels'],device=args.device,dtype=torch.long)
    xa=torch.as_tensor(data['train_aux']['features'],device=args.device,dtype=torch.float32)
    weights=sqrt_inverse_weights(data['train_id']['labels'],len(initial['linear.weight']),args.device)
    for epoch in range(first,args.epochs):
        began=time.monotonic()
        ids,aux=epoch_streams(data['train_id']['labels'],data['train_aux']['names'],epoch,3407,args.batch_size)
        steps=len(aux)//args.batch_size
        rng=torch.Generator(device=args.device).manual_seed(907031+epoch*100003)
        totals={k:0. for k in ('loss','id_loss','aux_loss','energy_drop','max_logit_gain',
                              'delta_l2','energy_non_increase_fraction')}
        last=time.monotonic()
        for step in range(steps):
            ix=torch.as_tensor(ids[step*args.batch_size:(step+1)*args.batch_size],device=args.device)
            ax_np=aux[step*args.batch_size:(step+1)*args.batch_size]
            ax=torch.as_tensor(ax_np,device=args.device)
            clean=xa[ax]
            modified,delta=perturb(clean,model.linear.weight,model.linear.bias,arm,epsilon,rng)
            zc=model(clean); zm=model(modified)
            li=ovr_id_loss(model(xi[ix]),yi[ix],weights)
            la=exposure_loss(zc,zm)
            loss=li+la
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            with torch.no_grad():
                energy_drop=torch.logsumexp(zm,1)-torch.logsumexp(zc,1)
                if arm=='uniform_aoe' and energy_drop.min() < -2e-5:
                    raise RuntimeError('Energy attack direction is inconsistent with affine convexity')
                if delta.abs().max() > epsilon+1e-6: raise RuntimeError('Perturbation exceeds budget')
                audit=dict(energy_drop=energy_drop.mean(),max_logit_gain=(zm.max(1).values-zc.max(1).values).mean(),
                           delta_l2=delta.norm(dim=1).mean(),energy_non_increase_fraction=(energy_drop>=-2e-5).float().mean())
                if step==0:
                    for j,a in enumerate(ax_np[:32]):
                        examples.append(dict(epoch=epoch+1,path=str(data['train_aux']['paths'][a]),
                            auxiliary_species=str(data['train_aux']['names'][a]),
                            clean_energy=float(-torch.logsumexp(zc[j],0)),modified_energy=float(-torch.logsumexp(zm[j],0)),
                            clean_max_logit=float(zc[j].max()),modified_max_logit=float(zm[j].max()),
                            delta_l2=float(delta[j].norm()),delta_linf=float(delta[j].abs().max())))
            opt.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Missing/nonfinite parameter gradient')
            opt.step()
            for k,v in dict(loss=loss,id_loss=li,aux_loss=la,**audit).items(): totals[k]+=float(v.detach())
            if time.monotonic()-last>=15:
                progress.update('train_batch',fold=fold,arm=arm,epoch=epoch+1,epochs=args.epochs,
                    batch=step+1,batches=steps)
                last=time.monotonic()
        record={k:v/steps for k,v in totals.items()}
        record.update(epoch=epoch+1,extra_optimizer_steps=(epoch+1)*steps,seconds=time.monotonic()-began,
            id_order_sha256=digest(ids.tolist()),aux_order_sha256=digest(aux.tolist()))
        history.append(record)
        save_torch(out/'latest.pt',dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=opt.state_dict(),history=history,examples=examples,epoch=epoch+1,
            arm=arm,fold=fold,run_hash=token,initial_hash=initial_hash,epsilon=epsilon))
        write_json(out/'history.json',history)
        write_csv(out/'training_perturbation_examples.csv',examples)
        completed=((int(fold[-1])-1)*3+ARMS.index(arm))*args.epochs+epoch+1
        progress.update('epoch_complete',fold=fold,arm=arm,epoch=epoch+1,epochs=args.epochs,
            completed_epochs=completed,total_epochs=6*args.epochs,percent=round(100*completed/(6*args.epochs),1),
            training_eta_seconds=round(np.mean([r['seconds'] for r in history[-3:]])*(6*args.epochs-completed),1),**{
                k:v for k,v in record.items() if k!='epoch'})
    if state_digest(initial)!=initial_hash: raise RuntimeError('Original detection head was modified')
    return model,history


def evaluate_head(model,arrays,rows,pack,inputs,out,args):
    z={r:logits(model,arrays[r]['features'],args.device) for r in ROLES}
    scores={r:torch.from_numpy(v).sigmoid().max(1).values.numpy().astype(float) for r,v in z.items()}
    predictions={r:pack[r+'_prediction'] for r in ROLES}
    m=assess(scores,predictions,arrays,rows,inputs)
    write_json(out/'metrics.json',m)
    write_json(out/'threshold.json',dict(value=m['threshold'],source='Calibration-ID/dev_threshold only',coverage=.95))
    save_npz(out/'dev_scores.npz',{r+'_'+k:v for r in ROLES for k,v in dict(
        logits=z[r],scores=scores[r],prediction=predictions[r],names=arrays[r]['names'],paths=arrays[r]['paths']).items()})
    evidence=[]
    for r in ROLES:
        for i,row in enumerate(rows[r]):
            evidence.append(dict(role=r,path=row['relative_path'],label=row['label'],bytes=row['bytes'],
                teacher=inputs.classes[int(predictions[r][i])],expert=inputs.classes[int(z[r][i].argmax())],
                score=float(scores[r][i]),threshold=m['threshold'],margin=float(scores[r][i]-m['threshold']),
                accepted=bool(scores[r][i]>=m['threshold'])))
    write_csv(out/'evidence.csv',evidence)
    return m,scores


def screen(inputs,args,out,token,progress):
    with progress.heartbeat('load_development_caches'):
        train,cal=inputs.arrays()
    # Scale is determined from full Train-ID, including in smoke; no development scoring enters.
    scale=feature_epsilon(train['train_id']['features'])
    freeze_json(out/'feature_scale.json',scale)
    table,results,gates={}, {}, {}
    counts=[]
    for num in range(2):
        fold=f'fold{num+1}'
        data,arrays,rows,packs=inputs.fold(num,train,cal,args.smoke)
        results[fold]={}; table[fold]=[]
        counts.append(dict(fold=fold,fit_id=len(data['train_id']['labels']),fit_aux=len(data['train_aux']['names']),
            heldout=inputs.base.heldout[num],**{r:len(a['names']) for r,a in arrays.items()}))
        for host in ('sum','sum_strong','sum_uniform'):
            p=packs[host]
            m=assess({r:p[r+'_scores'] for r in ROLES},{r:p[r+'_prediction'] for r in ROLES},arrays,rows,inputs)
            if not args.smoke:
                old=read_json(inputs.path(fold,host,'metrics.json'))
                for key in ('threshold','macro_far','macro_auroc','macro_f1_k1','id_accuracy'):
                    if abs(m[key]-old[key])>1e-12: raise RuntimeError('Original baseline replay failed')
            results[fold]['original_'+host]=m
            write_json(out/fold/('original_'+host)/'metrics.json',m)
        initial=inputs.heads[fold]['sum_uniform']
        write_json(out/fold/'identity_audit.json',identity_audit(arrays,packs['sum_uniform'],
            initial['linear.weight'].numpy(),initial['linear.bias'].numpy()))
        predicted={}
        histories=[]
        for arm in ARMS:
            folder=out/fold/arm
            model,history=train_head(arm,data,initial,folder,token,fold,args,scale['epsilon_linf'],progress)
            histories.append(history)
            with progress.heartbeat('evaluate_clean_development_inputs',fold=fold,arm=arm):
                m,scores=evaluate_head(model,arrays,rows,packs['sum_uniform'],inputs,folder,args)
            if m['id_accuracy']!=results[fold]['original_sum_uniform']['id_accuracy']:
                raise RuntimeError('Teacher predictions changed')
            results[fold][arm]=m
            predicted[arm]=scores['dev_ood']>=m['threshold']
            del model
        for e in range(args.epochs):
            for key in ('id_order_sha256','aux_order_sha256','extra_optimizer_steps'):
                if len({h[e][key] for h in histories})!=1: raise RuntimeError('Training arms are not paired')
        gates[fold]=module_gate(results[fold]['uniform_continue'],results[fold]['uniform_random'],
            results[fold]['original_sum_uniform'],results[fold]['original_sum'],results[fold]['uniform_aoe'],smoke=args.smoke)
        ci={}
        for ref in ('uniform_continue','uniform_random','original_sum_uniform'):
            ra=(packs['sum_uniform']['dev_ood_scores']>=results[fold][ref]['threshold']) if ref.startswith('original') else predicted[ref]
            ci[ref]=paired_group_far_ci(ra,predicted['uniform_aoe'],arrays['dev_ood']['names'],
                np.array([r['source_group'] for r in rows['dev_ood']]),repeats=100 if args.smoke else 1000,seed=2718)
        write_json(out/fold/'conditional_far_ci.json',ci)
        for name,m in results[fold].items():
            table[fold].append(dict(fold=fold,method=name,**{k:m[k] for k in FIELDS},
                                   tail_acceptance=m['id_groups_macro']['tail']['acceptance']))
    passed=all(g['passed'] for g in gates.values())
    decision=dict(primary=PRIMARY,smoke=args.smoke,passed_screen=passed,
        next_step='SMOKE_ONLY_NOT_EFFICACY_EVIDENCE' if args.smoke else
            'FREEZE_FOR_SECOND_SEED_CONFIRMATION' if passed else 'NO_PROMOTION_NO_AUTOMATIC_SWEEP',
        new_backbone_training=False,final_test_read=False,extra_head_epochs=args.epochs,
        caution='Five-epoch warm-start sensitivity pilot, not a convergence or blind-final claim.')
    write_json(out/'decision.json',decision); write_json(out/'gates.json',gates)
    write_json(out/'data_counts.json',counts)
    flat=[r for rows in table.values() for r in rows]
    write_csv(out/'summary.csv',flat)
    lines=['# Feature-AOE 五轮开发筛选','',
        '现有 sum_uniform 25 轮头起点；三个续训臂同初始化、同 5 轮预算和采样流。',
        'original_* 是不续训参照；uniform_continue 才是训练预算匹配的主对照。',
        '仅训练检测头；所有评价输入未经扰动，Teacher 保持原样。','',
        '|Fold|Method|macro FAR ↓|macro AUROC ↑|K+1 F1 ↑|ID 接受率|尾类接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in flat]
    lines += ['', '```json',json.dumps(decision,ensure_ascii=False,indent=2),'```','',
        '来源：Botschen et al., CVPR 2025 SAIAD Workshop AOE；这是特征空间适配，不是完整复现。',
        '2% 特征尺度及 50/50 曝光混合是本项目预定工程选择，不是论文给出的矿物最优参数。',
        '开发类别已经反复使用；条件 bootstrap 不包含训练 seed、选择过程或真实标本不确定性。',
        '五轮无改善只能否定当前小预算配方的晋级，不等于否定整个 AOE 文献。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def status():
    for name in ('LATEST_RUN.json','LATEST_SMOKE.json'):
        if not (ROOT/name).exists(): continue
        info=read_json(ROOT/name); print(name,json.dumps(info,ensure_ascii=False))
        out=safe_child(ROOT,Path(info['output']).name)
        for f in ('progress.json','decision.json','FAILED.json'):
            if (out/f).exists(): print(f,(out/f).read_text())
        if (out/'COMPLETE.json').exists():
            d=read_json(out/'COMPLETE.json'); print('COMPLETE',{k:v for k,v in d.items() if k!='artifacts'})
    if not ROOT.exists(): print('No Feature-AOE run yet.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke',action='store_true'); ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--status',action='store_true'); ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=ap.parse_args()
    if args.status: status(); return
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    print('PREFLIGHT: pinned heads, caches and code; no final-test access.',flush=True)
    inputs=PattInputs()
    args.epochs=1 if args.smoke else EPOCHS
    args.batch_size=32 if args.smoke else 256
    if args.check_only:
        print('PREFLIGHT OK. GPU available:',torch.cuda.is_available()); return
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; select --device cpu explicitly')
    sources=[*sorted(HERE.glob('*.py')),PROJECT/'scripts/run_aoe_feature_dev.sh',
             *sorted((PROJECT/'supplements/patt_fc_v1').glob('*.py'))]
    protocol=dict(version='aoe-feature-dev-v1',primary=PRIMARY,arms=list(ARMS),smoke=args.smoke,seed=3407,
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in sources},origins=inputs.origin_hashes,
        parent_source_hashes=inputs.protocol['source_hashes'],holdouts=inputs.base.heldout,
        base_head='sum_uniform at epoch 25; fresh identical AdamW for all continuation arms',
        extra_epochs=args.epochs,batch_size=args.batch_size,lr=1e-4,weight_decay=.01,
        attack='h_adv=h+eps*sign(softmax(Wh+b)@W); detached; one step',
        epsilon_rule='0.02*median(Train-ID L2 norm)/sqrt(feature_dimension)',
        relative_radius=FEATURE_RELATIVE_RADIUS,clean_exposure_fraction=.5,
        objective='L_ID + 0.5*L_uniform(clean aux) + 0.5*L_uniform(modified aux)',
        preserved_aux_coefficients=dict(sum_softplus=.2,uniform_ce=.5),
        threshold_role='Calibration-ID/dev_threshold ONLY; 95% acceptance',
        gate=dict(far_gain_vs_clean_and_original=.02,far_gain_vs_random=.01,
            auroc_drop_max=.005,f1_drop_max=.005,coverage_drop_max=.005,tail_drop_max=.005,
            accepted_id_error_rise_max=.005,matched_coverage_far_rise_max=.005,
            original_sum_tail_drop_max=.01,both_ood_classes_nonworse=True),
        allowed_roles=['train_id','train_aux','calibration_id'],forbidden_final_test=True,
        device=args.device,torch=str(torch.__version__),numpy=np.__version__,
        no_best_dev_checkpoint=True,bootstrap_repeats=100 if args.smoke else 1000,bootstrap_seed=2718,
        limitation='Repeated-development short warm-start pilot; not convergence, full AOE or independent confirmation.')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token=digest(protocol); out=ROOT/(('smoke_' if args.smoke else '')+token[:16])
        out.mkdir(parents=True,exist_ok=True); freeze_json(out/'protocol.json',protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out,read_json(out/'COMPLETE.json')); print('ALREADY COMPLETE:',out); return
        progress=Progress(out); began=time.monotonic()
        try:
            screen(inputs,args,out,token,progress)
            with progress.heartbeat('verify_readonly_sources'):
                for path,expected in inputs.origin_hashes.items():
                    if sha(path)!=expected: raise RuntimeError('Original input changed: '+path)
                for rel,expected in protocol['source_hashes'].items():
                    if sha(PROJECT/rel)!=expected: raise RuntimeError('Current source changed during run: '+rel)
            if (out/'FAILED.json').exists(): (out/'FAILED.json').rename(out/f'RECOVERED_FAILURE_{time.time_ns()}.json')
            artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                and p.name not in ('COMPLETE.json','progress.json','FAILED.json') and not p.name.endswith('.partial')}
            write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'development_pilot_complete',
                protocol_hash=token,seconds=time.monotonic()-began,extra_head_epochs=args.epochs,
                backbone_trained=False,final_test_read=False,artifacts=artifacts))
            progress.update('complete',status='complete',percent=100,output=str(out))
            print('RESULT:',out,flush=True)
        except Exception as e:
            write_json(out/'FAILED.json',dict(error=repr(e)))
            progress.update('failed',status='failed',error=repr(e)); raise


if __name__=='__main__': main()
