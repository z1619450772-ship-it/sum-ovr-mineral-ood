#!/usr/bin/env python
"""Frozen-head, development-only PATT-FC screen. No optimizer or image inference."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import sklearn
from sklearn.metrics import f1_score

from patt_inputs import PROJECT, PattInputs, safe_child
from patt_fc import HOSTS, PRIMARY, ROLES, fit_attention, known_score, linear_logits, promotion_gate
from common import sha, digest, read_json, write_json, freeze_json, save_npz, Progress
from run import write_csv, size_diagnostics, matched_size_far
from mineral_ftof.calibration import id_threshold
from mineral_ftof.submission_eval import evaluate, fpr_at_95, paired_group_far_ci

HERE = Path(__file__).resolve().parent
ROOT = PROJECT/'results/patt_fc_dev_v1'
FIELDS = ('macro_far','macro_auroc','macro_f1_k1','id_acceptance','accepted_id_error',
          'macro_far_at_id95_roc','far_ood_at_id95_roc','fpr_id_at_ood95','oscr_v2','id_accuracy')


def assess(scores, predictions, arrays, rows, inputs):
    cut = id_threshold(scores['dev_threshold'])
    # Only in-memory aliases for the existing evaluator; NO final-test files.
    alias = {'threshold_id':'dev_threshold','test_id':'dev_id','dev_ood':'dev_ood'}
    m = evaluate({a:scores[b] for a,b in alias.items()}, {a:predictions[b] for a,b in alias.items()},
                 {a:arrays[b] for a,b in alias.items()}, inputs.classes, inputs.counts, cut, 'dev_ood')
    m['macro_far_at_id95_roc'] = float(np.mean([fpr_at_95(scores['dev_id'],
        scores['dev_ood'][arrays['dev_ood']['names']==c]) for c in np.unique(arrays['dev_ood']['names'])]))
    ni, no = len(scores['dev_id']), len(scores['dev_ood'])
    m['binary_f1_ood_positive'] = float(f1_score(np.r_[np.zeros(ni),np.ones(no)],
        np.r_[scores['dev_id']<cut,scores['dev_ood']<cut], zero_division=0))
    m['size_proxy'] = {r:size_diagnostics(scores[r], rows[r], cut) for r in ROLES}
    m['size_poststrat'] = matched_size_far(rows['dev_id'],rows['dev_ood'],scores['dev_ood']>=cut)
    m['evidence_level'] = 'development only; Calibration-ID also selected the frozen Teacher'
    return m


def identity_audit(arrays, pack, w, b):
    audit = {}
    for r in ROLES:
        z = linear_logits(arrays[r]['features'],w,b)
        identity = linear_logits(arrays[r]['features'],w,b,np.ones(w.shape[1]))
        if not np.array_equal(z,identity):
            raise RuntimeError('Identity mask changed affine output')
        ld = float(np.max(np.abs(z-pack[r+'_logits'])))
        sd = float(np.max(np.abs(known_score(z)-pack[r+'_scores'])))
        # CPU FP64 recomputation versus old GPU FP32; parent scores remain the baseline.
        if ld > 2e-4 or sd > 3e-6:
            raise RuntimeError(f'Cached feature/head replay mismatch: {r}, {ld}, {sd}')
        audit[r] = dict(max_logit_error=ld,max_score_error=sd,identity_exact=True)
    return audit


def sample_evidence(arrays, rows, pack, scores, values, mask, w, b, base_cut, cut, classes):
    records = []
    for role in ROLES:
        for i,row in enumerate(rows[role]):
            z = values[role][i]
            expert = int(z.argmax())
            x = arrays[role]['features'][i].astype(float)
            contribution = x*(mask-1)*w[expert].astype(float)
            base_same_expert = float(x@w[expert].astype(float)+b[expert])
            if not np.isclose(contribution.sum(),z[expert]-base_same_expert,atol=1e-9,rtol=1e-9):
                raise RuntimeError('Channel explanation does not reconstruct the logit change')
            before = bool(pack[role+'_scores'][i]>=base_cut)
            after = bool(scores[role][i]>=cut)
            record = dict(role=role,path=row['relative_path'],label=row['label'],bytes=row['bytes'],
                teacher=classes[int(pack[role+'_prediction'][i])],
                base_expert=classes[int(pack[role+'_logits'][i].argmax())],fc_expert=classes[expert],
                base_score=float(pack[role+'_scores'][i]),fc_score=float(scores[role][i]),
                base_threshold=base_cut,fc_threshold=cut,
                base_margin=float(pack[role+'_scores'][i]-base_cut),fc_margin=float(scores[role][i]-cut),
                base_accepted=before,fc_accepted=after,transition=f'{int(before)}->{int(after)}',
                same_expert_base_logit=base_same_expert,same_expert_fc_logit=float(z[expert]),
                same_expert_logit_delta=float(contribution.sum()))
            top = np.argsort(-np.abs(contribution),kind='stable')[:3]
            for j,d in enumerate(top,1):
                record[f'top{j}_channel'] = int(d)
                record[f'top{j}_logit_delta'] = float(contribution[d])
            record['other_channels_logit_delta'] = float(contribution.sum()-contribution[top].sum())
            records.append(record)
    return records


def verify_artifacts(out,complete):
    for name,expected in complete['artifacts'].items():
        if sha(safe_child(out,name)) != expected:
            raise RuntimeError('Completed result changed: '+name)


def status():
    for pointer in ('LATEST_RUN.json','LATEST_SMOKE.json'):
        if not (ROOT/pointer).exists():
            continue
        info = read_json(ROOT/pointer)
        print(pointer,json.dumps(info,ensure_ascii=False,indent=2))
        out = safe_child(ROOT,Path(info['output']).name)
        for name in ('progress.json','FAILED.json','decision.json'):
            if (out/name).exists():
                print(name,(out/name).read_text())
        if (out/'COMPLETE.json').exists():
            d = read_json(out/'COMPLETE.json')
            print('COMPLETE',json.dumps({k:v for k,v in d.items() if k!='artifacts'},ensure_ascii=False))
    if not ROOT.exists():
        print('尚未运行 PATT-FC 开发验证。')


def run_screen(inputs,args,out,progress):
    with progress.heartbeat('load_allowlisted_train_and_calibration_caches'):
        train,cal = inputs.arrays()
    table, gates, artifact_rows = [], {}, []
    counts = np.array([inputs.counts[c] for c in inputs.classes])
    for number in range(2):
        fold = f'fold{number+1}'
        with progress.heartbeat('prepare_fold',fold=fold):
            data,arrays,rows,packs = inputs.fold(number,train,cal,args.smoke)
        baseline = {}
        for host in HOSTS:
            pack = packs[host]
            scores = {r:pack[r+'_scores'] for r in ROLES}
            pred = {r:pack[r+'_prediction'] for r in ROLES}
            baseline[host] = assess(scores,pred,arrays,rows,inputs)
            if not args.smoke:
                old = read_json(inputs.path(fold,host,'metrics.json'))
                for key in ('threshold','macro_far','macro_auroc','macro_f1_k1','id_accuracy','id_acceptance'):
                    if abs(old[key]-baseline[host][key]) > 1e-12:
                        raise RuntimeError('Baseline metrics do not exactly replay: '+key)
            folder = out/fold/host
            write_json(folder/'metrics.json',baseline[host])
            write_json(folder/'provenance.json',dict(source=str(inputs.path(fold,host,'dev_scores.npz')),
                numerical_policy='Use the unchanged parent FP32 scores and Teacher predictions.'))
            table.append(dict(fold=fold,method=host,**{k:baseline[host][k] for k in FIELDS},
                              tail_acceptance=baseline[host]['id_groups_macro']['tail']['acceptance']))
        gates[fold] = {}
        for h,host in enumerate(HOSTS):
            method = host+'_patt_fc'
            folder = out/fold/method
            folder.mkdir(parents=True,exist_ok=True)
            pack = packs[host]
            state = inputs.heads[fold][host]
            w,b = state['linear.weight'].numpy(),state['linear.bias'].numpy()
            with progress.heartbeat('fit_train_only_attention',fold=fold,method=method,
                completed_pairs=number*3+h,total_pairs=6):
                audit = identity_audit(arrays,pack,w,b)
                fitted = fit_attention(data['train_id']['features'],data['train_id']['labels'],
                    data['train_aux']['features'],data['train_aux']['names'],w,b,counts)
            mask = fitted['mask']
            save_npz(folder/'attention.npz',{k:fitted[k] for k in
                ('mask','raw','id_term','aux_term','aux_prediction','prior')})
            write_json(folder/'attention.json',dict(**fitted['stats'],degenerate=fitted['degenerate'],
                heldout_aux=inputs.base.heldout[number],fit_roles=['train_id','train_aux_excluding_holdouts']))
            write_json(folder/'identity_audit.json',audit)
            write_csv(folder/'channels.csv',[dict(channel=d,mask=float(mask[d]),
                id_term=float(fitted['id_term'][d]),aux_term=float(fitted['aux_term'][d]),
                contrast=float(fitted['raw'][d])) for d in range(len(mask))])
            with progress.heartbeat('evaluate_and_write_evidence',fold=fold,method=method):
                values = {r:linear_logits(arrays[r]['features'],w,b,mask) for r in ROLES}
                scores = {r:known_score(values[r]) for r in ROLES}
                pred = {r:pack[r+'_prediction'] for r in ROLES}
                metric = assess(scores,pred,arrays,rows,inputs)
                if metric['id_accuracy'] != baseline[host]['id_accuracy']:
                    raise RuntimeError('Teacher classification changed')
                write_json(folder/'metrics.json',metric)
                write_json(folder/'threshold.json',dict(value=metric['threshold'],coverage=.95,
                    fit_role='Calibration-ID/dev_threshold only; refit separately for each score'))
                packed = {f'{r}_{k}':v for r in ROLES for k,v in dict(scores=scores[r],logits=values[r],
                    prediction=pred[r],names=arrays[r]['names'],paths=arrays[r]['paths']).items()}
                save_npz(folder/'dev_scores.npz',packed)
                write_csv(folder/'evidence.csv',sample_evidence(arrays,rows,pack,scores,values,mask,w,b,
                    baseline[host]['threshold'],metric['threshold'],inputs.classes))
                ci = {}
                group = np.array([r['source_group'] for r in rows['dev_ood']])
                for ref in dict.fromkeys((host,'sum_uniform')):
                    ci[ref] = paired_group_far_ci(
                        packs[ref]['dev_ood_scores']>=baseline[ref]['threshold'],
                        scores['dev_ood']>=metric['threshold'],arrays['dev_ood']['names'],group,
                        repeats=100 if args.smoke else 1000,seed=2718)
                write_json(folder/'conditional_far_ci.json',ci)
            gate = promotion_gate(baseline[host],baseline['sum_uniform'],baseline['sum'],metric,fitted['degenerate'])
            gates[fold][host] = gate
            write_json(folder/'gate.json',gate)
            table.append(dict(fold=fold,method=method,**{k:metric[k] for k in FIELDS},
                              tail_acceptance=metric['id_groups_macro']['tail']['acceptance']))
            progress.update('pair_complete',fold=fold,method=method,completed_pairs=number*3+h+1,
                total_pairs=6,percent=round(100*(number*3+h+1)/6,1),
                macro_far=metric['macro_far'],macro_auroc=metric['macro_auroc'],passed_gate=gate['passed'])
            artifact_rows.append(dict(fold=fold,host=host,fit_id=len(data['train_id']['features']),
                fit_aux=len(data['train_aux']['features']),**{r:len(a['features']) for r,a in arrays.items()}))
    passed = {h:all(gates[f][h]['passed'] for f in gates) for h in HOSTS}
    decision = dict(primary=PRIMARY,smoke=args.smoke,full_development_confirmation=False,
        primary_passed_screen=bool(passed['sum_uniform'] and not args.smoke),
        two_fold_numerical_gates=passed,
        next_step=('SMOKE_ONLY_NOT_EFFICACY_EVIDENCE' if args.smoke else
                   'FREEZE_PRIMARY_FOR_NEW_SEED_CONFIRMATION' if passed['sum_uniform'] else
                   'SECONDARY_SIGNAL_REQUIRES_NEW_CONFIRMATION' if any(passed.values()) else
                   'NO_PROMOTION_RETURN_TO_SUM_UNIFORM_CONFIRMATION'),
        automatic_training=False,final_test_read=False,
        caution='Existing dev classes reused; not a blind confirmation, not a final-paper result.')
    write_csv(out/'summary.csv',table)
    write_json(out/'gates.json',gates)
    write_json(out/'data_counts.json',artifact_rows)
    write_json(out/'decision.json',decision)
    lines = ['# PATT-FC 开发筛选（非最终测试）','',
        '本轮不更新任何模型参数；仅拟合固定的 768 维通道缩放。',
        'PATT-FC-inspired adaptation，不是完整 PATT 复现。','',
        '|Fold|Method|macro FAR ↓|macro AUROC ↑|K+1 F1 ↑|ID 接受率|尾类接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '```json',json.dumps(decision,ensure_ascii=False,indent=2),'```','',
        '主候选固定为 sum_uniform_patt_fc；其他宿主是适配性消融，不事后挑选赢家。',
        '门槛是前瞻性实用筛选规则，不是显著性检验；旧实验的 gate 结论不变。',
        'FAR 使用开发校准阈值；macro_far_at_id95_roc 仅为 ROC 描述指标，不反向定阈值。',
        '条件 bootstrap 区间不包含训练随机性、选模或物种总体不确定性。',
        '通道归因能精确分解固定专家的 logit 变化，不等于矿物属性/因果解释。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--status',action='store_true')
    args = parser.parse_args()
    if args.status:
        status(); return
    torch.set_num_threads(4)
    print('PREFLIGHT: verifying pinned artifacts, frozen heads and development-only inputs.',flush=True)
    inputs = PattInputs()
    print('PREFLIGHT OK; 2 folds x 3 frozen heads; no optimizer, no GPU requirement.',flush=True)
    if args.check_only:
        return
    sources = [*sorted(HERE.glob('*.py')),PROJECT/'scripts/run_patt_fc_dev.sh']
    protocol = dict(version='patt-fc-dev-v1',primary=PRIMARY,hosts=list(HOSTS),smoke=args.smoke,
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in sources},
        origins=inputs.origin_hashes,parent_source_hashes=inputs.protocol['source_hashes'],
        teacher_seed=3407,fit='signed h*W_label / empirical full Train-ID prior',
        id_weighting='equal mass per ID class',aux_weighting='equal mass per training auxiliary species',
        pool_weighting='equal ID/aux mass; common factor cancels under min-max',
        aux_virtual_label='uncalibrated own OvR argmax logit including bias',
        scale=[0,2],constant_attention='identity fallback; no promotion',
        coverage=.95,threshold_role='dev_threshold ONLY',allowed_roles=['train_id','train_aux','calibration_id'],
        holdouts=inputs.base.heldout,bootstrap_repeats=100 if args.smoke else 1000,bootstrap_seed=2718,
        gate=dict(far_gain_vs_own_and_uniform=.02,auroc_drop_max=.005,f1_drop_max=.005,
            id_coverage_drop_max=.005,tail_drop_max=.005,accepted_error_rise_max=.005,
            matched_95_coverage_far_rise_max=.005,tail_drop_vs_sum_max=.01,both_ood_classes_nonworse=True),
        replay_tolerance=dict(logits=2e-4,scores=3e-6,metrics=1e-12),
        training_epochs=0,teacher_unchanged=True,final_test_access=False,
        software=dict(torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__),
        limitation='Repeated-development screen; ID calibration previously selected Teacher; not blind confirmation.')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token = digest(protocol)
        out = ROOT/(('smoke_' if args.smoke else '')+token[:16])
        out.mkdir(parents=True,exist_ok=True)
        freeze_json(out/'protocol.json',protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out,read_json(out/'COMPLETE.json'))
            print('ALREADY COMPLETE:',out); return
        progress = Progress(out)
        began = time.monotonic()
        try:
            run_screen(inputs,args,out,progress)
            with progress.heartbeat('verify_sources_unchanged'):
                for path,expected in inputs.origin_hashes.items():
                    if sha(path) != expected:
                        raise RuntimeError('Read-only source changed during execution: '+path)
            if (out/'FAILED.json').exists():
                os.replace(out/'FAILED.json',out/f'RECOVERED_FAILURE_{time.time_ns()}.json')
            artifacts = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                and p.name not in ('progress.json','COMPLETE.json','FAILED.json') and not p.name.endswith('.partial')}
            write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'development_screen_complete',
                protocol_hash=token,seconds=time.monotonic()-began,training_epochs=0,final_test_read=False,
                artifacts=artifacts))
            progress.update('complete',status='complete',output=str(out),percent=100)
            print('RESULT:',out,flush=True)
        except Exception as e:
            write_json(out/'FAILED.json',dict(error=repr(e),time_utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())))
            progress.update('failed',status='failed',error=repr(e))
            raise


if __name__ == '__main__':
    main()
