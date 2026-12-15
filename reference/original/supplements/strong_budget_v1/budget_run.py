#!/usr/bin/env python3
"""User-started paired continuation; never launches formal testing."""
from pathlib import Path
import argparse
import fcntl
import os
import shutil
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode=True
import numpy as np
import torch

from budget_spec import (PROJECT,HERE,ROOT,PARENT,PARENT_COMPLETE_SHA,METHODS,SOURCE_EPOCH,
    SEEDS,FOLDS,HEAD_SEED,EVAL_ROLES,METRICS,BY_NAME,configuration,scores_for,source_info,
    reference_runtime,collect_parent,validate_source,validate_matrix,assert_identity,
    sha,digest,read_json,inside)
from budget_train import continue_head
from baseline_methods import head_scores,class_prior
from baseline_run import write_csv,aggregate,metric_values


def get_scores(rt,method,model,equal_eval,prior,device):
    if method=='sum_ovr':
        return {r:{'ovr':rt.known_scores(rt.logits(model,a['features'],device),'ovr')}
                for r,a in equal_eval.items()}
    return {r:head_scores(model,a['features'],prior,BY_NAME[method],device)[0]
            for r,a in equal_eval.items()}


def source_scores(rt,info,method,arrays,predictions,references):
    from common import load_npz
    result={r:{} for r in EVAL_ROLES};metadata={}
    for score in scores_for(method):
        folder=info['score_folder']/score
        packed=load_npz(folder/'dev_scores.npz',references[str(folder/'dev_scores.npz')])
        metadata[score]=read_json(folder/'metrics.json')
        for role in EVAL_ROLES:
            lookup={str(p):i for i,p in enumerate(packed[role+'_paths'])}
            indices=np.array([lookup[str(p)] for p in arrays[role]['paths']])
            for k in ('paths','names','labels'):
                if not np.array_equal(packed[role+'_'+k][indices],arrays[role][k]):
                    raise RuntimeError('Source-score sample identity changed: '+role+'/'+k)
            if not np.array_equal(packed[role+'_prediction'][indices],predictions[role]):
                raise RuntimeError('Source and current common naming predictions differ')
            result[role][score]=packed[role+'_scores'][indices]
    return result,metadata


def fixed_cut_metrics(scores,predictions,arrays,inputs,cut):
    from mineral_ftof.submission_eval import evaluate
    # These aliases are purely in-memory evaluation API names, not test files.
    alias={'threshold_id':'dev_threshold','test_id':'dev_id','dev_ood':'dev_ood'}
    m=evaluate({a:scores[b] for a,b in alias.items()},
        {a:predictions[b] for a,b in alias.items()},
        {a:arrays[b] for a,b in alias.items()},inputs.classes,inputs.counts,cut,'dev_ood')
    return dict(fixed_epoch50_threshold=cut,macro_far=m['macro_far'],
        id_acceptance=m['id_acceptance'],tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
        tail_correct_accepted=m['id_groups_macro']['tail']['correct_and_accepted'],
        macro_f1_k1=m['macro_f1_k1'])


def evaluate_budget(rt,out,seed,fold,method,budget,values,predictions,arrays,rows,inputs,
                    records,risks,fixed_rows,cuts,old_metrics,full):
    for score in scores_for(method):
        scores={r:values[r][score] for r in EVAL_ROLES}
        metrics=rt.operating_metrics(scores,predictions,arrays,inputs,.95)
        tags=dict(teacher_seed=seed,fold=fold,method=method,score=score,budget=budget)
        metrics.update(**tags,scope='retrospective frozen-feature development budget check',
            threshold_source='own dev_threshold ID; no OOD fitting',formal_test_read=False)
        folder=out/f'seed{seed}'/fold/method/f'budget_{budget:03d}'/score
        if budget==SOURCE_EPOCH:
            cuts[score]=metrics['threshold']
            if full:
                keys=('threshold','macro_far','macro_auroc','fpr_id_at_ood95',
                      'macro_f1_k1','oscr_v2','id_acceptance','macro_far_at_id95_roc')
                delta={k:float(metrics[k])-float(old_metrics[score][k]) for k in keys}
                if any(abs(v)>1e-9 for v in delta.values()):
                    raise RuntimeError('Budget50 score replay differs from original: '+repr(delta))
                rt.write_json(folder/'replay_audit.json',dict(tolerance=1e-9,deltas=delta))
        rt.write_json(folder/'metrics.json',metrics)
        rt.write_json(folder/'threshold.json',dict(value=metrics['threshold'],target_coverage=.95,
            fit_role='dev_threshold ID only',quantile='linear',budget=budget))
        packed={}
        for role in EVAL_ROLES:
            s=np.asarray(scores[role])
            if s.shape!=(len(arrays[role]['paths']),) or not np.isfinite(s).all():
                raise RuntimeError('Invalid continued scores')
            packed.update({role+'_'+k:v for k,v in dict(scores=s,paths=arrays[role]['paths'],
                names=arrays[role]['names'],labels=arrays[role]['labels'],prediction=predictions[role],
                groups=np.array([q['source_group'] for q in rows[role]])).items()})
        rt.save_npz(folder/'dev_scores.npz',packed)
        records.append(dict(**tags,origin='immutable_epoch50_replay' if budget==50 else 'same_optimizer_continuation',
                            **metric_values(metrics)))
        for side in ('per_id','per_ood'):
            for name,item in metrics[side].items():risks.append(dict(**tags,side=side,label=name,**item))
        fixed_rows.append(dict(**tags,**fixed_cut_metrics(scores,predictions,arrays,inputs,cuts[score])))
        write_csv(out/'summary.csv',records)


def component_trends(seed,fold,method,history):
    result=[]
    for budget in (50,75,100):
        if len(history)<budget:continue
        h=history[:budget]
        for key,oldkey in (('classification_loss','id_loss'),('detection_loss','aux_loss'),('loss','loss')):
            a=float(np.mean([r.get(key,r.get(oldkey,0.)) for r in h[-10:-5]]))
            b=float(np.mean([r.get(key,r.get(oldkey,0.)) for r in h[-5:]]))
            result.append(dict(teacher_seed=seed,fold=fold,method=method,budget=budget,component=key,
                previous5=a,last5=b,relative_change_percent=100*(b/a-1) if a>1e-12 else '',
                interpretation='descriptive; not an automatic convergence or early-stop rule'))
    return result


def render(rt,out,records,risks,fixed_rows,trends,mode):
    validate_matrix(records,mode)
    write_csv(out/'method_summary.csv',aggregate(records,('budget','method','score')))
    write_csv(out/'by_teacher.csv',aggregate(records,('teacher_seed','budget','method','score')))
    write_csv(out/'per_class_results.csv',risks)
    write_csv(out/'fixed_epoch50_threshold.csv',fixed_rows)
    write_csv(out/'component_loss_trends.csv',trends)
    lookup={(r['teacher_seed'],r['fold'],r['method'],r['score'],r['budget']):r for r in records}
    within=[];contrasts=[];interactions=[]
    for r in records:
        s,f,m,k,b=(r[x] for x in ('teacher_seed','fold','method','score','budget'))
        a=lookup[(s,f,m,k,50)];main=lookup[(s,f,'sum_ovr','ovr',b)]
        within.append(dict(teacher_seed=s,fold=f,method=m,score=k,budget=b,
            **{q+'_minus_epoch50':r[q]-a[q] for q in METRICS}))
        contrasts.append(dict(teacher_seed=s,fold=f,method=m,score=k,budget=b,
            **{q+'_minus_same_budget_main':r[q]-main[q] for q in METRICS}))
        if b>50 and m!='sum_ovr':
            oldmain=lookup[(s,f,'sum_ovr','ovr',50)]
            interactions.append(dict(teacher_seed=s,fold=f,method=m,score=k,budget=b,
                definition='(baseline_budget-baseline50)-(main_budget-main50)',
                **{q+'_difference_of_changes':(r[q]-a[q])-(main[q]-oldmain[q]) for q in METRICS}))
    write_csv(out/'changes_vs_50.csv',within)
    write_csv(out/'paired_vs_same_budget_main.csv',contrasts)
    write_csv(out/'budget_interactions.csv',interactions)
    rt.write_json(out/'decision.json',dict(stage='paired_50_to_100_development_budget',mode=mode,
        automatically_promoted=False,best_epoch_selected=False,formal_test_read=False,
        next_step='Review all fixed budgets and strong baselines; freeze any added final comparison separately.',
        limits=['Variants chosen after observing the fifty-epoch development results.',
                'Frozen-feature adaptations; not end-to-end literature reproduction.',
                'Five folds share data; only two Teacher seeds, not ten independent datasets.',
                'A lower training loss does not prove converged or better unknown detection.']))
    lines=['# 强基线与主方法成组50→100轮预算检查','',
        f'模式：{mode}；计划：{configuration(mode)}。',
        '继承原50轮权重、AdamW一阶/二阶矩及步数，从全局第51轮样本流继续；原检查点和旧结果不覆盖。',
        '各预算只用dev_threshold-ID单独定95%目标阈值；另报固定50轮数值阈值回放诊断。',
        '没有重新训练DINO、没有正式数据评分，也不自动采用最佳轮数。','',
        '|预算|方法|分数|宏FAR↓|宏AUROC↑|ID误拒@OOD95↓|37类F1↑|ID接受|尾类正确接受|',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate(records,('budget','method','score')):
        vals=[100*r[k+'_mean'] for k in ('macro_far','macro_auroc','fpr_id_at_ood95',
              'macro_f1_k1','id_acceptance','tail_correct_accepted')]
        lines.append(f"|{r['budget']}|{r['method']}|{r['score']}|"+'|'.join(f'{v:.4f}%' for v in vals)+'|')
    lines += ['','## 判读','',
        '先看同预算、匹配评价ID95的宏FAR与AUROC，再看各组正确接受代价。不要把主方法50轮与基线100轮当唯一主比较。',
        '若100轮基线追平/超过，须保留并缩小主张；若优势仍在，可报告预算稳定性，但不能据此宣称全局最优或原论文端到端SOTA。',
        '75轮是预设趋势点，不是看结果后挑选的最佳epoch。三个预算全部保留。',
        '正式主表暂不改变；这些均为开发结果，五折共享ID与重叠辅助池，均值/SD仅描述。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def verify(out):
    import csv
    p,c=read_json(out/'protocol.json'),read_json(out/'COMPLETE.json')
    prefix='smoke_' if p['mode']=='smoke' else ''
    if out.name!=prefix+digest(p)[:16] or sha(out/'protocol.json')!=c['protocol_sha256']:
        raise RuntimeError('Continuation protocol identity changed')
    for obj in (p,c):
        if any(obj.get(k,False) for k in ('final_test_read','v24_read','backbone_trained','formal_threshold_fitted')):
            raise RuntimeError('Forbidden formal-data/backbone action')
    for rel,h in p['source_hashes'].items():
        if sha(inside(PROJECT,rel))!=h:raise RuntimeError('Continued source changed: '+rel)
    for path,h in p['reference_hashes'].items():
        if sha(path)!=h:raise RuntimeError('Immutable parent changed: '+path)
    for rel,h in c['artifacts'].items():
        if sha(inside(out,rel))!=h:raise RuntimeError('Continuation artifact changed: '+rel)
    with (out/'summary.csv').open() as f:validate_matrix(list(csv.DictReader(f)),p['mode'])
    cfg=configuration(p['mode'])
    if c['continuations']!=cfg['continuations'] or c['rows']!=cfg['rows']:
        raise RuntimeError('Continuation matrix counts differ')
    print('VERIFIED',out,'continuations=',c['continuations'],'rows=',c['rows'],flush=True)


def status():
    found=False
    for mode in ('full','smoke'):
        ptr=ROOT/('LATEST_RUN.json' if mode=='full' else 'LATEST_SMOKE.json')
        if not ptr.exists():continue
        found=True;out=inside(ROOT,Path(read_json(ptr)['output']).name)
        print('OUTPUT',mode,out,flush=True)
        if (out/'progress.json').exists():print((out/'progress.json').read_text(),flush=True)
        done=(out/'COMPLETE.json').exists();print('COMPLETE',done,flush=True)
        if not done and (out/'FAILED.json').exists():print((out/'FAILED.json').read_text(),flush=True)
    if not found:print('No continuation run yet; check/smoke do not mean full training started.',flush=True)


def run(args):
    if args.mode in ('status','verify'):
        if args.mode=='status':status();return
        ptr=ROOT/('LATEST_SMOKE.json' if args.verify_smoke else 'LATEST_RUN.json')
        verify(inside(ROOT,Path(read_json(ptr)['output']).name));return
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    rt,ms,prepare_extra,view,snapshot_sources=reference_runtime()
    import weight_method  # pin the actual historical main loss before freezing sources
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress=rt.Progress(ROOT/'preflight')
        with progress.heartbeat('verify_complete50_parent_and_AdamW_states'):
            inputs=rt.BaselineInputs();references,index,parent_protocol=collect_parent(rt,ms,inputs)
        if args.mode=='check':
            inputs.verify_unchanged()
            progress.update('checked',status='complete',planned=configuration('full'))
            print('CHECK OK: 50 continuations, 2500 NEW epochs, budgets50/75/100, 240 rows; final roles CLOSED',flush=True);return
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        if args.mode=='full' and not args.device.startswith('cuda'):raise RuntimeError('Use CUDA for full continuation')
        if shutil.disk_usage(PROJECT).free<2_000_000_000:raise RuntimeError('Need 2 GB free; no automatic cleanup')
        cfg=configuration(args.mode);sources=snapshot_sources(inputs,rt)
        sources.update(parent_protocol['source_hashes'])
        for path in (*HERE.glob('*.py'),HERE/'SPEC.md',HERE/'README.md',PROJECT/'scripts/run_strong_budget.sh'):
            sources[str(path.relative_to(PROJECT))]=sha(path)
        protocol=dict(version='strong-budget-continuation-v1',date='2026-11-29',mode=args.mode,
            configuration=cfg,methods=list(METHODS),source_epoch=50,parent=str(PARENT),
            parent_complete_sha256=PARENT_COMPLETE_SHA,head_seed=HEAD_SEED,lr=.001,weight_decay=.01,
            optimizer='restore original AdamW moments and counters; never reset or change LR',
            sample_stream='global epoch index50 begins epoch51, common ID/Aux orders per same fold',
            energy_margins='reuse source50 margins unchanged; never refit using updated logits',
            threshold='separate dev_threshold-ID recalibration at each registered budget',
            selection_history='five representative variants selected after inspecting 50-epoch development, not new blind confirmation',
            source_hashes=sources,reference_hashes=references,device=args.device,torch_version=str(torch.__version__),
            final_test_read=False,v24_read=False,backbone_trained=False,formal_threshold_fitted=False,
            automatically_selected=False)
        out=ROOT/(('smoke_' if args.mode=='smoke' else '')+digest(protocol)[:16]);out.mkdir(exist_ok=True)
        rt.freeze_json(out/'protocol.json',protocol)
        rt.write_json(ROOT/('LATEST_SMOKE.json' if args.mode=='smoke' else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():verify(out);return
        progress=rt.Progress(out);records=[];risks=[];fixed_rows=[];trends=[];jobs=0
        try:
            for seed in cfg['seeds']:
                with progress.heartbeat('load_existing_development_features',teacher_seed=seed):
                    parents,views,banks,audit=rt.load_development(inputs,seed,args.mode=='smoke',progress)
                rt.write_json(out/f'seed{seed}'/'cache_audit.json',audit)
                initial=inputs.by_seed[seed].base.ck['teacher_head'];teacher=rt.LinearTeacher(initial,'cpu')
                counts=np.array([inputs.counts[c] for c in inputs.classes],np.float64)
                prior=(counts/counts.sum()).astype(np.float32)
                if args.mode=='full' and not np.array_equal(prior,class_prior(parents['train_id']['labels'])):
                    raise RuntimeError('Train-ID prior changed')
                prior_tensor=torch.as_tensor(prior,device=args.device)
                for fold in cfg['folds']:
                    prepared=(rt.prepare_fold(inputs,seed,parents,banks,fold,args.mode=='smoke')
                        if fold in ('fold1','fold2','fold3') else prepare_extra(rt,inputs,seed,parents,banks,fold))
                    data,arrays,rows,audit=prepared;assert_identity(data,arrays,fold,args.mode=='full')
                    if args.mode=='full' and audit!=read_json(PARENT/f'seed{seed}'/fold/'data_audit.json'):
                        raise RuntimeError('Fifty-epoch and continuation fold data differ')
                    rt.write_json(out/f'seed{seed}'/fold/'data_audit.json',audit)
                    equal_train,equal_eval=view(rt,data,banks,views,'equal'),view(rt,arrays,banks,views,'equal')
                    predictions={r:rt.logits(teacher,arrays[r]['features'],'cpu').argmax(1) for r in EVAL_ROLES}
                    tensors=(torch.as_tensor(equal_train['train_id']['features'],device=args.device),
                        torch.as_tensor(equal_train['train_id']['labels'],dtype=torch.long,device=args.device),
                        torch.as_tensor(equal_train['train_aux']['features'],device=args.device),
                        rt.sqrt_inverse_weights(equal_train['train_id']['labels'],36,args.device),prior_tensor,
                        equal_train['train_aux']['names'])
                    expected_streams=None
                    for method in METHODS:
                        info=index[(seed,fold,method)]
                        source=rt.load_torch(info['checkpoint'],references[str(info['checkpoint'])])
                        validate_source(source,method,seed,fold,rt.tensor_digest(initial))
                        old_values,old_metrics=source_scores(rt,info,method,arrays,predictions,references)
                        target=out/f'seed{seed}'/fold/method;cuts={}
                        identity=dict(protocol_hash=digest(protocol),teacher_seed=seed,fold=fold,method=method,
                            source_checkpoint=str(info['checkpoint']),source_sha256=references[str(info['checkpoint'])],
                            source_epoch=50,target_epoch=cfg['target_epoch'],batch_size=cfg['batch_size'],head_seed=HEAD_SEED)
                        def on_budget(budget,model,checkpoint):
                            with progress.heartbeat('evaluate_registered_development_budget',teacher_seed=seed,
                                    fold=fold,method=method,budget=budget):
                                computed=get_scores(rt,method,model,equal_eval,prior_tensor,args.device)
                                values=computed
                                if budget==50:
                                    differences={r+'_'+k:float(np.max(np.abs(computed[r][k]-old_values[r][k])))
                                        for r in EVAL_ROLES for k in scores_for(method)}
                                    if any(d>1e-4 for d in differences.values()):
                                        raise RuntimeError('Source model forward does not match source score pack: '+repr(differences))
                                    rt.write_json(target/'source50_forward_audit.json',dict(
                                        maximum_absolute_deltas=differences,tolerance=1e-4,
                                        source_checkpoint_sha256=references[str(info['checkpoint'])]))
                                    values=old_values
                                evaluate_budget(rt,out,seed,fold,method,budget,values,predictions,arrays,rows,
                                    inputs,records,risks,fixed_rows,cuts,old_metrics,args.mode=='full')
                        history=continue_head(rt,method,tensors,initial,source,target,identity,cfg,args.device,
                            progress,jobs,cfg['continuations'],on_budget,expected_streams)
                        if method=='sum_ovr':
                            expected_streams={r['epoch']:r for r in history[50:]}
                        trends.extend(component_trends(seed,fold,method,history))
                        jobs+=1;del source,old_values,old_metrics,history
                    del tensors,data,arrays,equal_train,equal_eval
                del teacher,parents,views,banks
                if args.device.startswith('cuda'):torch.cuda.empty_cache()
            if jobs!=cfg['continuations']:raise RuntimeError('Incomplete continuation jobs')
            render(rt,out,records,risks,fixed_rows,trends,args.mode)
            with progress.heartbeat('verify_no_original_checkpoints_sources_or_results_changed'):
                inputs.verify_unchanged()
                for path,h in references.items():
                    if sha(path)!=h:raise RuntimeError('Immutable continuation input changed: '+path)
                for rel,h in sources.items():
                    if sha(inside(PROJECT,rel))!=h:raise RuntimeError('Continued source changed during run: '+rel)
            artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                and not p.name.endswith('.partial') and p.name not in ('progress.json','FAILED.json','COMPLETE.json')}
            progress.update('complete',status='complete',percent=100.,continuations=jobs,rows=len(records),final_test_read=False)
            rt.write_json(out/'COMPLETE.json',dict(status='paired_strong_budget_complete',mode=args.mode,
                protocol_sha256=sha(out/'protocol.json'),continuations=jobs,rows=len(records),artifacts=artifacts,
                final_test_read=False,v24_read=False,backbone_trained=False,formal_threshold_fitted=False))
            verify(out);print('COMPLETE: review paired50/75/100, no automatic formal testing',out,flush=True)
        except BaseException as exc:
            rt.write_json(out/'FAILED.json',dict(error=repr(exc),resumable=True,final_test_read=False));raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','smoke','full','status','verify'),nargs='?',default='check')
    p.add_argument('--device',choices=('cuda','cuda:0','cuda:1','cpu'),default='cuda')
    p.add_argument('--verify-smoke',action='store_true')
    run(p.parse_args())


if __name__=='__main__':main()
