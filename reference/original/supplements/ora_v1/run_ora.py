#!/usr/bin/env python
"""Fixed ORA geometric complementarity screen; zero training and dev-only access."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import sklearn

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'supplements/patt_fc_v1'))
from patt_inputs import PattInputs, safe_child
from patt_fc import ROLES
from run_patt import assess, identity_audit, verify_artifacts, FIELDS
from common import sha, digest, read_json, write_json, freeze_json, save_npz, Progress
from run import write_csv
from mineral_ftof.submission_eval import paired_group_far_ci
from ora_method import PRIMARY, ARMS, geometry, fit_centers, fit_scale, standardized, module_gate

HERE = Path(__file__).resolve().parent
ROOT = PROJECT/'results/ora_dev_v1'
DOC = PROJECT/'docs/ORA_最小验证方案与自检_20260921.md'


def write_evidence(folder, arrays, rows, pack, geo, terms, scores, metrics, baseline, classes):
    evidence = []
    for role in ROLES:
        g = geo[role]
        for i, row in enumerate(rows[role]):
            before = bool(pack[role+'_scores'][i] >= baseline['threshold'])
            after = bool(scores[role][i] >= metrics['threshold'])
            if not np.isclose(terms[role]['confidence'][i]+terms[role]['angle'][i],scores[role][i],atol=1e-12,rtol=0):
                raise RuntimeError('Explanation does not reconstruct fused score')
            evidence.append(dict(role=role,path=row['relative_path'],label=row['label'],
                source_group=row['source_group'],bytes=row['bytes'],
                teacher=classes[int(pack[role+'_prediction'][i])],expert=classes[int(g['expert'][i])],
                max_angle_boundary_other_class=classes[int(g['witness'][i])],
                ora_angle_degrees=float(g['ora'][i]*180),
                max_angle_boundary_distance=float(g['witness_distance'][i]),
                nearest_boundary_distance=float(g['nearest_distance'][i]),
                distance_to_balanced_id_center=float(g['center_distance'][i]),
                raw_maxlogit=float(g['maxlogit'][i]),original_sigmoid_score=float(pack[role+'_scores'][i]),
                confidence_contribution=float(terms[role]['confidence'][i]),
                angle_contribution=float(terms[role]['angle'][i]),fused_score=float(scores[role][i]),
                threshold=metrics['threshold'],margin=float(scores[role][i]-metrics['threshold']),
                original_threshold=baseline['threshold'],original_accepted=before,accepted=after,
                transition=f'{int(before)}->{int(after)}'))
    write_csv(folder/'evidence.csv',evidence)


def screen(inputs,args,out,progress):
    with progress.heartbeat('load_development_caches'):
        train,cal = inputs.arrays()
    table,gates,counts = [],{},[]
    for number in range(2):
        fold = f'fold{number+1}'
        data,arrays,rows,packs = inputs.fold(number,train,cal,args.smoke)
        pack = packs['sum_uniform']
        pred = {r:pack[r+'_prediction'] for r in ROLES}
        result = {}
        for host in ('sum','sum_strong','sum_uniform'):
            m = assess({r:packs[host][r+'_scores'] for r in ROLES},pred,arrays,rows,inputs)
            if not args.smoke:
                old = read_json(inputs.path(fold,host,'metrics.json'))
                for key in ('threshold','macro_far','macro_auroc','macro_f1_k1','id_accuracy','id_acceptance'):
                    if abs(old[key]-m[key]) > 1e-12: raise RuntimeError('Parent replay failed: '+key)
            result[host] = m
            write_json(out/fold/host/'metrics.json',m)
        state = inputs.heads[fold]['sum_uniform']
        w,b = state['linear.weight'].numpy(),state['linear.bias'].numpy()
        write_json(out/fold/'identity_audit.json',identity_audit(arrays,pack,w,b))
        xi,yi = data['train_id']['features'],data['train_id']['labels']
        with progress.heartbeat('fit_train_id_centers_and_score_scales',fold=fold,n=len(xi)):
            centers = fit_centers(xi,yi,len(inputs.classes))
            fit = geometry(xi,w,b,centers['balanced'])
            scales = {s:fit_scale(fit[s],yi,len(inputs.classes)) for s in ('maxlogit','ora','fdbd')}
            save_npz(out/fold/'geometry_parameters.npz',dict(**centers,weight=w,bias=b))
            freeze_json(out/fold/'fusion_scales.json',scales)
            del fit
        geo,terms,scores = {},{},{name:{} for name in ARMS}
        for role in ROLES:
            with progress.heartbeat('score_frozen_features',fold=fold,role=role,n=len(arrays[role]['features'])):
                g = geometry(arrays[role]['features'],w,b,centers['balanced'])
                # Sample-mean fDBD is a separate reference; CB is the geometry-matched control.
                sample = geometry(arrays[role]['features'],w,b,centers['sample'])
                geo[role] = g
                terms[role] = dict(confidence=standardized(g['maxlogit'],scales['maxlogit']),
                                   angle=standardized(g['ora'],scales['ora']),
                                   distance=standardized(g['fdbd'],scales['fdbd']))
                scores['uniform_maxlogit'][role] = g['maxlogit']
                scores['ora'][role] = g['ora']
                scores['fdbd_sample'][role] = sample['fdbd']
                scores['fdbd_cb'][role] = g['fdbd']
                scores['uniform_fdbd_cb'][role] = terms[role]['confidence']+terms[role]['distance']
                scores[PRIMARY][role] = terms[role]['confidence']+terms[role]['angle']
        for n,name in enumerate(ARMS):
            folder = out/fold/name
            m = assess(scores[name],pred,arrays,rows,inputs)
            if m['id_accuracy'] != result['sum_uniform']['id_accuracy']:
                raise RuntimeError('Frozen Teacher changed')
            result[name] = m
            write_json(folder/'metrics.json',m)
            write_json(folder/'threshold.json',dict(value=m['threshold'],fit_role='Calibration-ID/dev_threshold only',target_coverage=.95))
            save_npz(folder/'dev_scores.npz',{r+'_'+key:value for r in ROLES for key,value in dict(
                scores=scores[name][r],prediction=pred[r],names=arrays[r]['names'],paths=arrays[r]['paths']).items()})
            progress.update('arm_complete',fold=fold,arm=name,macro_far=m['macro_far'],
                macro_auroc=m['macro_auroc'],completed=number*len(ARMS)+n+1,total=2*len(ARMS),
                percent=round(100*(number*len(ARMS)+n+1)/(2*len(ARMS)),1))
        write_evidence(out/fold/PRIMARY,arrays,rows,pack,geo,terms,scores[PRIMARY],result[PRIMARY],result['sum_uniform'],inputs.classes)
        gates[fold] = module_gate(result['sum_uniform'],result['uniform_maxlogit'],result['uniform_fdbd_cb'],
            result['ora'],result[PRIMARY],result['sum'],smoke=args.smoke)
        with progress.heartbeat('paired_conditional_bootstrap',fold=fold):
            ci = {}
            for ref in ('sum_uniform','uniform_fdbd_cb','ora'):
                ref_score = pack['dev_ood_scores'] if ref == 'sum_uniform' else scores[ref]['dev_ood']
                ci[ref] = paired_group_far_ci(ref_score>=result[ref]['threshold'],
                    scores[PRIMARY]['dev_ood']>=result[PRIMARY]['threshold'],arrays['dev_ood']['names'],
                    np.array([r['source_group'] for r in rows['dev_ood']]),
                    repeats=100 if args.smoke else 1000,seed=2718)
            write_json(out/fold/'conditional_far_ci.json',ci)
        for name,m in result.items():
            table.append(dict(fold=fold,method=name,**{k:m[k] for k in FIELDS},
                              tail_acceptance=m['id_groups_macro']['tail']['acceptance']))
        counts.append(dict(fold=fold,fit_id=len(xi),new_fit_aux=0,heldout=inputs.base.heldout[number],
                           **{r:len(a['names']) for r,a in arrays.items()}))
    passed = all(g['passed'] for g in gates.values())
    decision = dict(primary=PRIMARY,smoke=args.smoke,passed_screen=passed,training_epochs=0,
        final_test_read=False,teacher_unchanged=True,
        next_step='SMOKE_ONLY_NOT_EFFICACY_EVIDENCE' if args.smoke else
                  'FREEZE_FOR_NEW_SEED_CONFIRMATION' if passed else 'NO_PROMOTION_NO_AUTOMATIC_SWEEP',
        caveat='Repeated development screen, not blind confirmation; adding a recent citation is not a contribution.')
    write_json(out/'decision.json',decision); write_json(out/'gates.json',gates)
    write_json(out/'data_counts.json',counts); write_csv(out/'summary.csv',table)
    lines = ['# ORA 开发筛选（非正式训练、非最终测试）','',
        '固定 25 epoch sum_uniform 检测头；本轮 0 次优化更新。',
        'ORA 属于 NeurIPS 2025；标准化相加是本项目适配，不是作者原论文完整复现。',
        '统一保留 Teacher 分类；新统计只用 Train-ID，阈值只用 dev_threshold。','',
        '|Fold|Method|macro FAR ↓|macro AUROC ↑|K+1 F1 ↑|ID 接受率|尾类接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '```json',json.dumps(decision,ensure_ascii=False,indent=2),'```','',
        'uniform_maxlogit 是 sigmoid 改为原始 logit 的单调性/数值对照；旧结果不改写。',
        'fdbd_sample 是原 fDBD 公式；fdbd_cb 与 ORA 共用类均衡中心，隔离角度/距离差异。',
        '主候选必须优于原 uniform、距离融合和 ORA 单支，不能看完结果后改选主候选。',
        '证据中的 witness 是最大相对角边界，不是最近矿物、不是真实未知类边界。',
        '阈值重新校准，接受集没有相对原方法的子集保证。',
        '条件 bootstrap 不包含训练 seed、重复选模、矿物物种总体或真实标本不确定性。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def status():
    if not ROOT.exists(): print('尚未运行 ORA 验证。'); return
    for name in ('LATEST_RUN.json','LATEST_SMOKE.json'):
        if not (ROOT/name).exists(): continue
        info = read_json(ROOT/name); print(name,json.dumps(info,ensure_ascii=False))
        out = safe_child(ROOT,Path(info['output']).name)
        for f in ('progress.json','decision.json','FAILED.json'):
            if (out/f).exists(): print(f,(out/f).read_text())
        if (out/'COMPLETE.json').exists():
            d = read_json(out/'COMPLETE.json'); verify_artifacts(out,d)
            print('COMPLETE verified', {k:v for k,v in d.items() if k!='artifacts'})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('smoke','status','check-only'): ap.add_argument('--'+name,action='store_true')
    args = ap.parse_args()
    if args.status: status(); return
    torch.set_num_threads(4)
    print('PREFLIGHT: pinned inputs / code / heads, development roles only.',flush=True)
    inputs = PattInputs()
    if args.check_only: print('PREFLIGHT OK. CPU only, no optimizer.'); return
    sources = [*sorted(HERE.glob('*.py')),*sorted((PROJECT/'supplements/patt_fc_v1').glob('*.py')),
               PROJECT/'scripts/run_ora_dev.sh',DOC]
    protocol = dict(version='ora-dev-v1',primary=PRIMARY,arms=list(ARMS),smoke=args.smoke,
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in sources},origins=inputs.origin_hashes,
        parent_source_hashes=inputs.protocol['source_hashes'],seed=3407,
        origin='class-means mean of Train-ID (as ORA author code); no assumed nonnegative features',
        geometry='biased affine pairwise projection; max relative angle/pi; FP64; undefined geometry stops',
        fusion='Z_balanced_TrainID(maxlogit)+Z_balanced_TrainID(ORA); equal fixed coefficients',
        geometry_control='identical fusion replacing ORA by fDBD with same balanced center',
        gate=dict(far_gain_vs_uniform_and_logit=.02,far_gain_vs_distance_fusion=.01,far_gain_vs_ora=.01,
            guard_max_drop=.005,original_sum_tail_drop_max=.01,both_ood_classes_nonworse=True,
            guard_metrics=['macro_auroc','macro_f1_k1','id_acceptance','tail_acceptance',
                           'accepted_id_error','macro_far_at_id95_roc']),
        allowed_roles=['train_id','train_aux','calibration_id'],holdouts=inputs.base.heldout,
        thresholds='dev_threshold only, empirical 95% ID coverage; no population guarantee',
        training_epochs=0,final_test_access=False,automatic_sweep=False,
        bootstrap_repeats=100 if args.smoke else 1000,bootstrap_seed=2718,
        software=dict(torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__),
        evidence_level='reused development classes; Calibration-ID previously selected Teacher',
        reference='https://proceedings.neurips.cc/paper_files/paper/2025/hash/863d42e2c34d5f65b9ccec5b0ddc2827-Abstract-Conference.html')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token = digest(protocol); out = ROOT/(('smoke_' if args.smoke else '')+token[:16])
        out.mkdir(parents=True,exist_ok=True); freeze_json(out/'protocol.json',protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out,read_json(out/'COMPLETE.json')); print('ALREADY COMPLETE:',out); return
        began = time.monotonic(); progress = Progress(out)
        try:
            screen(inputs,args,out,progress)
            with progress.heartbeat('verify_frozen_sources_unchanged'):
                expected = dict(inputs.origin_hashes)
                expected.update({str(PROJECT/k):v for k,v in protocol['source_hashes'].items()})
                expected.update({str(PROJECT/k):v for k,v in inputs.protocol['source_hashes'].items()})
                for path,wanted in expected.items():
                    if sha(path)!=wanted: raise RuntimeError('Source changed during run: '+path)
            if (out/'FAILED.json').exists():
                os.replace(out/'FAILED.json',out/f'RECOVERED_FAILURE_{time.time_ns()}.json')
            artifacts = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                         and p.name not in ('progress.json','COMPLETE.json','FAILED.json') and not p.name.endswith('.partial')}
            write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'development_screen_complete',
                protocol_hash=token,seconds=time.monotonic()-began,training_epochs=0,final_test_read=False,artifacts=artifacts))
            progress.update('complete',status='complete',percent=100,output=str(out))
        except Exception as e:
            write_json(out/'FAILED.json',dict(error=repr(e)))
            progress.update('failed',status='failed',error=repr(e)); raise


if __name__ == '__main__': main()
