#!/usr/bin/env python
"""Independent ID-only fine-tuning seed2027: fixed equal + sum_uniform route."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch

from seed_inputs import (SeedInputs, PROJECT, OLD_MIX, OLD_CONFIRM, TEACHER_SEED,
                         HEAD_SEED, tensor_digest, ALLOWED)
from compact_cache import extract,select_indices,image_inventory
from id_diagnostics import calibration_stability
from confirmation import train_head,operating_metrics,ARMS
from run_confirmation import prepare,feature_view,pair_outputs,LinearTeacher
from run_xmix import (Progress,read_json,write_json,freeze_json,save_npz,sha,digest,
    logits,write_csv,FIELDS,save_explanations,verify_artifacts,safe_child)
from common import load_torch
from inputs import subset
from evidence import summarize_evidence

HERE=Path(__file__).resolve().parent
ROOT=PROJECT/'results/equal_backbone_dev_v1'
ROLES=('dev_threshold','dev_id','dev_ood')
FOLDS=('fold1','fold2','fold3')


class HeadProgress:
    """Reuse locked training but correct its old four-pair progress denominator."""
    def __init__(self,progress,epochs): self.progress,self.epochs=progress,epochs
    def update(self,stage,**fields):
        if stage=='head_epoch':
            total=len(FOLDS)*len(ARMS)*self.epochs
            fields['total_epochs']=total
            fields['percent']=round(100*fields['completed_epochs']/total,2)
            fields['training_eta_seconds']=round(fields['seconds']*(total-fields['completed_epochs']),1)
        self.progress.update(stage,teacher_seed=TEACHER_SEED,**fields)


def metric_row(fold,arm,m,teacher_seed=TEACHER_SEED,origin='independent_finetuning_seed'):
    return dict(fold=fold,teacher_seed=teacher_seed,head_seed=HEAD_SEED,method=arm,origin=origin,
        **{k:m[k] for k in FIELDS},tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
        tail_correct_accepted=m['id_groups_macro']['tail']['correct_and_accepted'],
        id_macro_correct_accepted=m['id_macro_correct_accepted'])


def prior_summary():
    table=[]
    for fold in FOLDS:
        root=OLD_MIX/fold if fold!='fold3' else OLD_CONFIRM/fold/f'headseed{HEAD_SEED}'
        for arm in ARMS:
            table.append(metric_row(fold,arm,read_json(root/arm/'metrics.json'),3407,'previous_development_result'))
    return table


def decision_for(gates,smoke):
    complete=set(gates)==set(FOLDS)
    separation=complete and all(g['separation']['passed'] for g in gates.values())
    operation=complete and all(g['operating_point']['passed'] for g in gates.values())
    return dict(teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,smoke=smoke,all_folds_finished=complete,
        independent_backbone_gain_replicated=bool(separation and not smoke),
        new_seed_operating_checks_passed=bool(operation and not smoke),historical_gate_still_failed=True,
        final_method_confirmed=False,final_test_read=False,backbone_trained=False,automatic_full_training=False,
        next_step='SMOKE_ONLY' if smoke else 'IN_PROGRESS_NO_CONCLUSION' if not complete else
            'REVIEW_FROZEN_PAPER_PROTOCOL_AND_ABLATIONS' if separation and operation else
            'REVIEW_ID_RISK_NO_GATE_RELAXATION' if separation else 'HOLD_NO_AUTOMATIC_SEARCH',
        warning='Independent existing ID fine-tuning seed, SAME DINOv2 pretraining and reused development species/ID. Not a new dataset or blind final test.')


def report(out,table,gates,smoke):
    write_csv(out/'summary.csv',table)
    write_csv(out/'cross_backbone_summary.csv',prior_summary()+table)
    decision=decision_for(gates,smoke)
    write_json(out/'decision.json',decision); write_json(out/'gates.json',gates)
    lines=['# 等权多层 + sum_uniform：独立骨干/LoRA seed2027复核','',
        '与旧实验共享DINOv2预训练底座，但实际加载不同ID-only LoRA与Teacher参数。',
        '两臂从seed2027 Teacher初始化；头样本流固定3407，与旧seed3407同流对照。',
        '只提取开发图像并训练6个小头；没有骨干续训，没有读取最终测试。','',
        '|折|方法|macro FAR↓|macro AUROC↑|K+1 F1↑|ID接受率|尾类接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '```json',json.dumps(decision,ensure_ascii=False,indent=2),'```','',
        'id_calibration_stability.json：仅ID校准重采样；不修改阈值、不参与gate、不使用OOD。',
        'coverage_sensitivity.csv：预定90/92.5/95/97.5% ID校准曲线；不是选阈值的工具。',
        'layer_evidence.csv：预定小样本的精确逐层logit分解，非全量样本统计或矿物物性因果解释。',
        '历史未通过的gate保留；第二微调种子通过不等于抹去旧失败。',
        '25轮不是充分收敛保证；同数据多折和两个骨干结果不是独立新数据集的证据。',
        '主方法定稿仍需ID风险审阅、必要消融及最终同协议传统/领域方法比较。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def sparse_explanation(model,arrays,rows,expl,z,scores,metrics,pred,inputs,dest):
    sub,rr,zz,ss,pp={},{},{},{},{}
    for role,a in arrays.items():
        bank=expl['train_aux' if role=='dev_ood' else 'calibration_id']
        ix=np.array([i for i,p in enumerate(a['paths']) if str(p) in bank['lookup']],dtype=int)
        if not len(ix): raise RuntimeError('Missing predetermined explanation samples')
        sub[role]=subset(a,ix);rr[role]=[rows[role][int(i)] for i in ix]
        zz[role],ss[role],pp[role]=z[role][ix],scores[role][ix],pred[role][ix]
    save_explanations(model,sub,rr,expl,np.ones(12)/12,zz,ss,metrics,pp,inputs,dest)
    summarize_evidence(dest)
    write_json(dest/'explanation_sampling.json',dict(
        rule='Up to 8 paths per class and ID partition, or auxiliary species; fixed path SHA before predictions',
        counts={r:len(a['paths']) for r,a in sub.items()},full_population_statistics=False,
        warning='Signed expert logit decomposition only; cases are not causal mineral-property evidence.'))


def screen(inputs,parents,views,banks,expl,args,out,token,progress):
    initial=inputs.base.ck['teacher_head']; initial_hash=tensor_digest(initial)
    teacher=LinearTeacher(initial,args.device)
    table,gates=[],{}
    # prepare() expects full Calibration-ID partition; smoke arrays were already compacted.
    from types import SimpleNamespace
    path_fit={r['relative_path']:bool(v) for r,v in zip(inputs.base.rows['calibration_id'],inputs.base.cal_fit)}
    split_inputs=SimpleNamespace(base=SimpleNamespace(rows=inputs.base.rows,
        cal_fit=np.array([path_fit[str(p)] for p in parents['calibration_id']['paths']])))
    for j,fold in enumerate(FOLDS):
        folder=out/fold/f'headseed{HEAD_SEED}'
        data,arrays,rows,audit=prepare(split_inputs,parents,banks,inputs.heldouts[j],False)
        freeze_json(folder/'data_audit.json',dict(**audit,teacher_seed=TEACHER_SEED))
        pred={r:logits(teacher,a['features'],args.device).argmax(1) for r,a in arrays.items()}
        histories,packs,metrics=[],{},{}
        for k,arm in enumerate(ARMS):
            dest=folder/arm
            train_view={r:feature_view(a,banks,views,arm) for r,a in data.items()}
            eval_view={r:feature_view(a,banks,views,arm) for r,a in arrays.items()}
            model,history=train_head(arm,train_view,initial,dest,token,fold,HEAD_SEED,args,
                HeadProgress(progress,args.epochs),j*2+k)
            histories.append(history)
            with progress.heartbeat('evaluate_development_only',teacher_seed=TEACHER_SEED,fold=fold,arm=arm):
                z={r:logits(model,a['features'],args.device) for r,a in eval_view.items()}
                scores={r:torch.from_numpy(v).sigmoid().max(1).values.numpy().astype(float) for r,v in z.items()}
                m=operating_metrics(scores,pred,arrays,inputs,.95)
                m.update(teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,
                    evidence_level='Reused development protocol, independent existing ID-only LoRA/Teacher seed2027; NOT final test')
                write_json(dest/'metrics.json',m)
                p={r+'_'+key:v for r in ROLES for key,v in dict(scores=scores[r],logits=z[r],prediction=pred[r],
                    names=arrays[r]['names'],paths=arrays[r]['paths']).items()}
                save_npz(dest/'dev_scores.npz',p)
                if arm=='equal_uniform':
                    sparse_explanation(model,arrays,rows,expl,z,scores,m,pred,inputs,dest)
                packs[arm],metrics[arm]=p,m
                table.append(metric_row(fold,arm,m));write_csv(out/'summary.csv',table)
            del model,train_view,eval_view
        for a,b in zip(*histories):
            for key in ('optimizer_steps','id_order_sha256','aux_order_sha256'):
                if a[key]!=b[key]: raise RuntimeError('Paired streams or budgets differ')
        if metrics['last_uniform']['id_accuracy']!=metrics['equal_uniform']['id_accuracy']:
            raise RuntimeError('Teacher changed between arms')
        write_json(folder/'paired_budget_audit.json',dict(teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,
            initial_sha256=initial_hash,matched_streams=True,epochs=args.epochs,
            optimizer_steps=histories[0][-1]['optimizer_steps']))
        gates[fold]=pair_outputs(inputs,arrays,rows,packs,metrics,folder,100 if args.smoke else 1000)
        with progress.heartbeat('ID_only_calibration_diagnostics',fold=fold):
            a,b=packs['last_uniform'],packs['equal_uniform']
            tails=[i for i,c in enumerate(inputs.classes) if metrics['last_uniform']['per_id'][c]['group']=='tail']
            diag=calibration_stability(a['dev_threshold_scores'],b['dev_threshold_scores'],
                [r['source_group'] for r in rows['dev_threshold']],a['dev_id_scores'],b['dev_id_scores'],
                arrays['dev_id']['labels'],pred['dev_id'],tails,repeats=100 if args.smoke else 400)
            write_json(folder/'id_calibration_stability.json',diag)
        report(out,table,gates,args.smoke)
        progress.update('fold_complete',fold=fold,completed_folds=j+1,total_folds=len(FOLDS))
    if tensor_digest(initial)!=initial_hash: raise RuntimeError('Teacher state modified')


def status():
    for name in ('LATEST_SMOKE.json','LATEST_RUN.json'):
        if not (ROOT/name).exists(): continue
        info=read_json(ROOT/name);print(name,json.dumps(info,ensure_ascii=False))
        out=safe_child(ROOT,Path(info['output']).name)
        for rel in ('progress.json','FAILED.json','decision.json'):
            if (out/rel).exists(): print(rel,(out/rel).read_text())
        if (out/'COMPLETE.json').exists(): print('COMPLETE',out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group()
    for mode in ('status','check-only','smoke'):modes.add_argument('--'+mode,action='store_true')
    args=ap.parse_args()
    if args.status: status();return
    args.device='cuda';args.epochs=1 if args.smoke else 25;args.batch_size=32 if args.smoke else 256
    args.extract_batch=16 if args.smoke else 64;args.workers=0 if args.smoke else 2
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    print('PREFLIGHT: real seed2027 ID-only LoRA/Teacher; no final-test access.',flush=True)
    inputs=SeedInputs();selected=select_indices(inputs,args.smoke)
    inventory=image_inventory(inputs,selected)
    print('SEED AUDIT',json.dumps(inputs.seed_audit),flush=True)
    print('COUNTS',{r:len(ix) for r,ix in selected.items()},'HOLDOUTS',inputs.heldouts,flush=True)
    if args.check_only:
        import shutil
        print('CHECK OK; CUDA',torch.cuda.is_available(),'free GB',round(shutil.disk_usage(PROJECT).free/1e9,2),flush=True);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no automatic full CPU run')
    sources=[*sorted(HERE.glob('*.py')),PROJECT/'scripts/run_equal_backbone_confirm.sh',
             PROJECT/'scripts/run_env.sh',PROJECT/'scripts/run_pilot.py']
    protocol=dict(version='equal-backbone-dev-v1',smoke=args.smoke,teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,
        sources={str(p.relative_to(PROJECT)):sha(p) for p in sources},locked_ancestor_sources=inputs.locked_sources,
        origins=inputs.origin_hashes,seed_audit=inputs.seed_audit,image_inventory=inventory,
        folds=list(FOLDS),holdouts=inputs.heldouts,arms=list(ARMS),epochs=args.epochs,batch_size=args.batch_size,
        extract_batch=args.extract_batch,workers=args.workers,lr=.001,weight_decay=.01,
        torch_version=str(torch.__version__),numpy_version=np.__version__,
        primary_threshold='dev_threshold ID-only 95% empirical coverage, unchanged',
        compact_cache='Exact old equal mix; save 768D equal features and sparse 12-layer evidence only',
        evidence_selection='fixed SHA, <=8/class/ID-partition or aux species before predictions',
        ID_diagnostic='400 paired calibration-group bootstrap; fixed dev_id, no OOD, no threshold change',
        gate='Unchanged matched-pair guard_against; historical failures retained separately',
        final_test_read=False,backbone_trained=False,automatic_full_training=False,
        references=['DINOv2','LoRA','OVANet','OE','X-Mahalanobis NeurIPS 2025: inspiration, not full reproduction'])
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token=digest(protocol);out=ROOT/(('smoke_' if args.smoke else '')+token[:16]);out.mkdir(exist_ok=True)
        freeze_json(out/'protocol.json',protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out,read_json(out/'COMPLETE.json')); print('ALREADY COMPLETE',out);return
        progress=Progress(out);began=time.monotonic()
        try:
            with progress.heartbeat('load_seed2027_last_features_and_image_SHA_inventory'):
                ref={r:inputs.base.cache(r) for r in ('train_id','train_aux')}
                hashes=inputs.old_image_hashes()
            parents,views,banks,expl=extract(inputs,ref,selected,hashes,out,token,args,progress)
            screen(inputs,parents,views,banks,expl,args,out,token,progress)
            with progress.heartbeat('verify_input_and_source_integrity'):
                inputs.verify_unchanged()
                if image_inventory(inputs,selected)!=inventory:raise RuntimeError('Image metadata changed during run')
                for rel,expected in protocol['sources'].items():
                    if sha(PROJECT/rel)!=expected:raise RuntimeError('Source changed during run')
                if (out/'FAILED.json').exists():(out/'FAILED.json').rename(out/f'RESOLVED_FAILURE_{time.time_ns()}.json')
                files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('COMPLETE.json','progress.json','FAILED.json')
                    and not p.name.endswith('.partial')]
                write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'independent_seed_dev_complete',
                    seconds=time.monotonic()-began,teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,
                    final_test_read=False,backbone_trained=False,
                    artifacts={str(p.relative_to(out)):sha(p) for p in files}))
            progress.update('complete',status='complete',output=str(out),seconds=time.monotonic()-began)
        except BaseException as exc:
            write_json(out/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()))
            progress.update('failed',status='failed',error=str(exc));raise


if __name__=='__main__':main()
