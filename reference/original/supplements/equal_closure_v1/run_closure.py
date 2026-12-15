#!/usr/bin/env python
"""Cache-only minimal ablations + fair OE controls; final tests stay closed."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch

from closure_inputs import (ClosureInputs, load_development, PROJECT, PARENT,
    TEACHER_SEED, HEAD_SEED, tensor_digest)
from closure_method import TRAIN_ARMS, constant_scale, view_for, known_scores, train_head
from confirmation import operating_metrics, acceptance_diagnostics
from run_confirmation import prepare, LinearTeacher
from run_xmix import Progress, FIELDS, logits, write_csv, guard_against, verify_artifacts, safe_child
from common import read_json, write_json, freeze_json, sha, digest, load_npz, save_npz

HERE=Path(__file__).resolve().parent
ROOT=PROJECT/'results/equal_closure_dev_v1'
FOLDS=('fold1','fold2','fold3')
ROLES=('dev_threshold','dev_id','dev_ood')
CONTRASTS=(('multi_layer','last_uniform'),('uniform_term','equal_sum'),
           ('sample_norm_vs_constant_scale','equal_constnorm_uniform'))


def result_row(fold,name,m,origin,aux_used,classifier):
    return dict(fold=fold,teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,method=name,
        origin=origin,auxiliary_exposure=aux_used,classifier=classifier,
        **{k:m[k] for k in FIELDS},tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
        tail_correct_accepted=m['id_groups_macro']['tail']['correct_and_accepted'],
        id_macro_correct_accepted=m['id_macro_correct_accepted'])


def evaluate_method(name,z,pred,arrays,inputs,out,kind,origin,aux_used,classifier,fold):
    scores={r:known_scores(z[r],kind) for r in ROLES}
    m=operating_metrics(scores,pred,arrays,inputs,.95)
    m.update(teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,method=name,
        evidence_level='Reused development protocol, frozen seed2027; NOT final test',
        auxiliary_exposure=aux_used,classifier=classifier)
    write_json(out/'metrics.json',m)
    save_npz(out/'dev_scores.npz',{r+'_'+key:v for r in ROLES for key,v in dict(
        scores=scores[r],prediction=pred[r],paths=arrays[r]['paths'],names=arrays[r]['names']).items()})
    return m,scores,result_row(fold,name,m,origin,aux_used,classifier)


def reuse_parent(fold,arm,arrays,inputs,smoke):
    root=PARENT/fold/f'headseed{HEAD_SEED}'/arm
    p=load_npz(root/'dev_scores.npz')
    scores,pred={},{}
    for r in ROLES:
        lookup={str(v):i for i,v in enumerate(p[r+'_paths'])}
        ix=np.array([lookup[str(v)] for v in arrays[r]['paths']])
        if not np.array_equal(p[r+'_names'][ix],arrays[r]['names']): raise RuntimeError('Parent labels differ')
        scores[r],pred[r]=p[r+'_scores'][ix],p[r+'_prediction'][ix]
    m=operating_metrics(scores,pred,arrays,inputs,.95)
    if not smoke:
        old=read_json(root/'metrics.json')
        for k in (*FIELDS,'threshold','id_macro_correct_accepted'):
            if abs(m[k]-old[k])>1e-12: raise RuntimeError('Locked parent metric replay failed: '+k)
    m.update(teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,method=arm,
        evidence_level='Replayed development parent; NOT a new run or final test')
    return m,scores,pred


def decision_for(finished,smoke):
    return dict(all_folds_finished=set(finished)==set(FOLDS),smoke=smoke,
        purpose='Evidence completion, NOT candidate search or relaxed historical gates',
        historical_operating_gate_passed=False,final_method_confirmed=False,
        final_test_read=False,backbone_trained=False,automatic_full_training=False,
        next_step='SMOKE_ONLY' if smoke else 'REVIEW_ALL_ABLATIONS_AND_OE_NO_AUTOMATIC_PROMOTION'
            if set(finished)==set(FOLDS) else 'IN_PROGRESS_NO_CONCLUSION',
        remaining=['single-seed ablation evidence','current-protocol Mahalanobis/ViM/domain comparison',
                   'frozen final evaluation protocol and authorization',
                   'ID/tail tradeoff disclosure; no population coverage guarantee'])


def render(out,table,effects,finished,smoke):
    write_csv(out/'summary.csv',table);write_csv(out/'ablation_effects.csv',effects)
    write_json(out/'decision.json',decision_for(finished,smoke))
    lines=['# 等权多层 + sum_uniform：最小证据补充','',
        'SMOKE ONLY：旧完整模型子集与新1轮头不可作效果比较。' if smoke else
        '固定seed2027开发集；三折共享ID评价样本，不是三个独立数据集。',
        '完整候选已锁定；本轮不选新赢家、不改阈值、不打开最终测试。','',
        '|折|方法|分类器|macro FAR↓|macro AUROC↑|K+1 F1↑|ID接受率|尾类接受率|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['classifier']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '## 解释边界','',
        '- uniform消融只改0.5→0，sum系数保持0.2；不是sum_strong的0.4。',
        '- 范数消融替换为Train-ID均值，保留合理输入尺度；不是最终向量L2归一化，也不是单位尺度原样删除。',
        '- 消融结论是当前组合内的条件效果，未做完整因子交互实验。',
        '- OE使用CE+0.5均匀CE，同样本流、预算、类别权重和物种排除；属于冻结特征适配，不是端到端原论文复现。',
        '- OE同时报告固定Teacher与原生分类器；MSP为预定主要OE分数，Energy为补充，不按结果选分数。',
        '- ID-only MSP/MaxLogit/Energy未见辅助OOD，和OE方法分组解读；表中辅助信息字段不可省略。',
        '- 恒定范数控制使用已验证末层缓存，存在微小FP32回放差异；cache_audit记录稀疏检查误差。',
        '- 历史三折ID及尾类保护失败仍成立；不能靠新增对照弱或替换标准宣布无损。',
        '- 本轮没有矿物领域/ViM/Mahalanobis新结果，不声称完整基线闭环或最终超过大多数方法。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run_screen(inputs,parents,views,banks,args,out,token,progress):
    initial=inputs.base.ck['teacher_head'];before=tensor_digest(initial)
    teacher=LinearTeacher(initial,args.device)
    scale=constant_scale(parents['train_id']['features'])
    freeze_json(out/'constant_norm.json',dict(value=scale,fitted_role='train_id only',
        definition='mean L2 norm of cached original last-layer features',
        transformation='equal_feature / last_feature_norm * train_id_mean_norm',
        caveat='Controls sample-dependent norm at matched typical scale, not all possible norm formulations'))
    fit={r['relative_path']:bool(v) for r,v in zip(inputs.base.rows['calibration_id'],inputs.base.cal_fit)}
    split=SimpleNamespace(base=SimpleNamespace(rows=inputs.base.rows,
        cal_fit=np.array([fit[str(p)] for p in parents['calibration_id']['paths']])))
    table,effects,finished=[],[],[]
    for j,fold in enumerate(FOLDS):
        folder=out/fold
        data,arrays,rows,audit=prepare(split,parents,banks,inputs.heldouts[j],False)
        freeze_json(folder/'data_audit.json',audit)
        tz={r:logits(teacher,a['features'],args.device) for r,a in arrays.items()}
        pred={r:z.argmax(1) for r,z in tz.items()}
        metrics,all_scores={},{}
        for arm in ('last_uniform','equal_uniform'):
            m,s,oldpred=reuse_parent(fold,arm,arrays,inputs,args.smoke)
            for r in ROLES:
                if not np.array_equal(pred[r],oldpred[r]): raise RuntimeError('Teacher predictions did not replay')
            metrics[arm],all_scores[arm]=m,s
            write_json(folder/arm/'metrics.json',m)
            table.append(result_row(fold,arm,m,'reused_locked_parent',True,'frozen_teacher'))
        for kind in ('msp','maxlogit','energy'):
            name='id_'+kind
            m,s,row=evaluate_method(name,tz,pred,arrays,inputs,folder/name,kind,
                'posthoc_ID_only_teacher',False,'frozen_teacher',fold)
            metrics[name],all_scores[name]=m,s;table.append(row)
        histories={}
        for k,arm in enumerate(TRAIN_ARMS):
            d={r:view_for(a,banks,views,arm,scale) for r,a in data.items()}
            ev={r:view_for(a,banks,views,arm,scale) for r,a in arrays.items()}
            model,h=train_head(arm,d,initial,folder/arm,token,fold,args,progress,j*len(TRAIN_ARMS)+k)
            histories[arm]=h
            with progress.heartbeat('evaluate_development_only',fold=fold,arm=arm):
                z={r:logits(model,a['features'],args.device) for r,a in ev.items()}
                if 'oe050' in arm:
                    native={r:v.argmax(1) for r,v in z.items()}
                    jobs=[(arm+'_'+kind+suffix,kind,pr,cl) for kind in ('msp','energy')
                        for suffix,pr,cl in (('',pred,'frozen_teacher'),('_native',native,'native_OE'))]
                else: jobs=[(arm,'ovr',pred,'frozen_teacher')]
                for name,kind,pr,cl in jobs:
                    m,s,row=evaluate_method(name,z,pr,arrays,inputs,folder/name,kind,
                        'new_fixed_budget_head',True,cl,fold)
                    metrics[name],all_scores[name]=m,s;table.append(row)
            del model,d,ev
            render(out,table,effects,finished,args.smoke)
        reference=next(iter(histories.values()))
        compared={**histories}
        if not args.smoke:
            for arm in ('last_uniform','equal_uniform'):
                compared['parent_'+arm]=read_json(PARENT/fold/f'headseed{HEAD_SEED}'/arm/'history.json')
        for name,h in compared.items():
            if len(h)!=len(reference): raise RuntimeError('Unequal training duration')
            for a,b in zip(reference,h):
                for key in ('optimizer_steps','id_order_sha256','aux_order_sha256'):
                    if a[key]!=b[key]: raise RuntimeError('Paired budget/stream mismatch: '+name)
        write_json(folder/'paired_budget_audit.json',dict(matched_arms=list(compared),epochs=args.epochs,
            optimizer_steps=reference[-1]['optimizer_steps'],initial_sha256=before,all_streams_identical=True))
        (folder/'id_transitions').mkdir(parents=True,exist_ok=True)
        comparison={}
        candidate=metrics['equal_uniform']
        for label,base in CONTRASTS:
            a=metrics[base]
            effects.append(dict(fold=fold,contrast=label,reference=base,candidate='equal_uniform',
                **{key+'_delta_candidate_minus_reference':candidate[key]-a[key]
                   for key in (*FIELDS,'id_macro_correct_accepted')},
                tail_acceptance_delta=candidate['id_groups_macro']['tail']['acceptance']-a['id_groups_macro']['tail']['acceptance']))
        for name,m in metrics.items():
            if name=='equal_uniform': continue
            comparison[name]=guard_against(m,candidate,.02)
            if name.endswith('_native'): continue
            write_csv(folder/'id_transitions'/f'{name}_to_equal.csv',acceptance_diagnostics(
                all_scores[name],all_scores['equal_uniform'],pred,arrays,inputs.classes,(m,candidate)))
        write_json(folder/'candidate_vs_controls.json',dict(comparisons=comparison,
            note='Descriptive controls; NEVER overrides historical gate failure or selects a new method'))
        finished.append(fold);render(out,table,effects,finished,args.smoke)
        progress.update('fold_complete',fold=fold,completed_folds=len(finished),total_folds=3)
    if tensor_digest(initial)!=before: raise RuntimeError('Original Teacher mutated')


def status():
    for name in ('LATEST_SMOKE.json','LATEST_RUN.json'):
        if not (ROOT/name).exists(): continue
        p=read_json(ROOT/name);print(name,json.dumps(p,ensure_ascii=False))
        out=safe_child(ROOT,Path(p['output']).name)
        for rel in ('progress.json','FAILED.json','decision.json'):
            if (out/rel).exists():print(rel,(out/rel).read_text())
        if (out/'COMPLETE.json').exists(): print('COMPLETE',out)


def main():
    ap=argparse.ArgumentParser(description=__doc__);mode=ap.add_mutually_exclusive_group()
    for key in ('status','check-only','smoke'):mode.add_argument('--'+key,action='store_true')
    args=ap.parse_args()
    if args.status:status();return
    args.device='cuda';args.epochs=1 if args.smoke else 25;args.batch_size=32 if args.smoke else 256
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    print('PREFLIGHT: pinned complete seed2027 caches; no image extraction or final evaluation',flush=True)
    inputs=ClosureInputs()
    if args.check_only:
        print('CHECK OK',dict(cuda=torch.cuda.is_available(),free_GB=shutil.disk_usage(PROJECT).free/1e9,
            parent=str(PARENT),new_heads=12,backbone_training=False,final_test_read=False),flush=True);return
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no automatic full CPU run')
    if shutil.disk_usage(PROJECT).free<600_000_000:raise RuntimeError('Need 0.6 GB reserve; no history deleted')
    sources=[*sorted(HERE.glob('*.py')),PROJECT/'scripts/run_equal_closure.sh']
    protocol=dict(version='equal-closure-dev-v1',smoke=args.smoke,teacher_seed=TEACHER_SEED,head_seed=HEAD_SEED,
        sources={str(p.relative_to(PROJECT)):sha(p) for p in sources},ancestor_sources=inputs.locked_sources,
        origins=inputs.origin_hashes,parent=str(PARENT),folds=list(FOLDS),holdouts=inputs.heldouts,
        arms=list(TRAIN_ARMS),epochs=args.epochs,batch_size=args.batch_size,lr=.001,weight_decay=.01,
        torch_version=str(torch.__version__),numpy_version=np.__version__,
        norm_control='constant mean cached Train-ID last norm replaces per-sample last norm; no new image extraction',
        loss_control='equal_sum changes uniform beta .5 to 0 only; sum coefficient stays .2',
        OE='weighted ID CE + .5 uniform softmax CE, frozen last/equal features, matched streams, excluded heldout species',
        OE_primary='MSP fixed Teacher; native classification and Energy reported separately',
        threshold='dev_threshold ID-only .95; no OOD threshold fitting or coverage changes',
        parent_gate_failed=True,final_test_read=False,backbone_trained=False,automatic_full_training=False)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token=digest(protocol);out=ROOT/(('smoke_' if args.smoke else '')+token[:16]);out.mkdir(exist_ok=True)
        freeze_json(out/'protocol.json',protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out,read_json(out/'COMPLETE.json'));print('ALREADY COMPLETE',out);return
        progress=Progress(out);began=time.monotonic()
        try:
            with progress.heartbeat('load_locked_development_features'):
                parents,views,banks,audits=load_development(inputs,args.smoke,progress)
            write_json(out/'cache_audit.json',audits)
            run_screen(inputs,parents,views,banks,args,out,token,progress)
            with progress.heartbeat('verify_inputs_sources_and_artifacts'):
                inputs.verify_unchanged()
                for rel,h in protocol['sources'].items():
                    if sha(PROJECT/rel)!=h: raise RuntimeError('Source changed during run')
                if (out/'FAILED.json').exists():(out/'FAILED.json').rename(out/f'RESOLVED_FAILURE_{time.time_ns()}.json')
                files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('COMPLETE.json','progress.json','FAILED.json') and not p.name.endswith('.partial')]
                write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'development_closure_complete',
                    seconds=time.monotonic()-began,final_test_read=False,backbone_trained=False,
                    artifacts={str(p.relative_to(out)):sha(p) for p in files}))
            progress.update('complete',status='complete',output=str(out),seconds=time.monotonic()-began)
        except BaseException as exc:
            write_json(out/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()))
            progress.update('failed',status='failed',error=str(exc));raise


if __name__=='__main__': main()
