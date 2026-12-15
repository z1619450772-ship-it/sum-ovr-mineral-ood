#!/usr/bin/env python
"""Cache-only, paired small-head confirmation; no new modules or final tests."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from confirmation import (PROJECT, ARMS, COVERAGES, JOBS, third_holdout, train_head,
                          operating_metrics, acceptance_diagnostics, separation_gate)
from run_xmix import (PattInputs, safe_child, sha, digest, read_json, write_json, freeze_json,
    save_npz, load_torch, Progress, verify_artifacts, FIELDS, logits, write_csv,
    mix, save_explanations, paired_group_far_ci, guard_against)
from common import load_npz
from inputs import subset, smoke_indices

HERE = Path(__file__).resolve().parent
ROOT = PROJECT/'results/equal_confirm_v1'
PARENT = PROJECT/'results/xmix_dev_v1/5711d4190350fda3'
ROLES = ('dev_threshold', 'dev_id', 'dev_ood')


def parent_audit(inputs):
    protocol, complete = read_json(PARENT/'protocol.json'), read_json(PARENT/'COMPLETE.json')
    if (digest(protocol)[:16] != PARENT.name or protocol['smoke']
            or complete['status'] != 'dev_screen_complete' or complete['final_test_read']):
        raise RuntimeError('Not the pinned completed XMix development run')
    verify_artifacts(PARENT, complete)
    for rel, expected in protocol['source_hashes'].items():
        if sha(safe_child(PROJECT, rel)) != expected:
            raise RuntimeError('Locked XMix source changed: '+rel)
    if protocol['origins'] != inputs.origin_hashes:
        raise RuntimeError('Input ancestry mismatch')
    return dict(protocol_sha256=sha(PARENT/'protocol.json'),
        complete_sha256=sha(PARENT/'COMPLETE.json'), verified_artifacts=len(complete['artifacts']))


def load_banks(parents, smoke, inputs, progress):
    """Read immutable parent's CLS shards. No copies, image I/O or extraction."""
    banks = {}
    for role, a in parents.items():
        if role not in ('train_id', 'train_aux', 'calibration_id'):
            raise RuntimeError('Forbidden feature role')
        ix = np.arange(len(a['paths']))
        if smoke:
            if role == 'calibration_id':
                ix = np.sort(np.concatenate([np.flatnonzero(inputs.base.cal_fit==fit)[
                    smoke_indices(a['names'][inputs.base.cal_fit==fit], 2)] for fit in (True, False)]))
            else:
                ix = smoke_indices(a['names'], 4)
        unit = np.empty((len(ix),12,768), np.float32)
        norm = np.empty(len(ix), np.float32)
        image_hashes = np.empty(len(ix), dtype='<U64')
        for start in np.unique((ix//512)*512):
            path = PARENT/'cache'/role/f'{int(start):07d}.npz'
            q = load_npz(path)
            stop = min(start+512, len(a['paths']))
            if not np.array_equal(q['paths'],a['paths'][start:stop]):
                raise RuntimeError('CLS shard sample order mismatch')
            dest = np.flatnonzero((ix>=start) & (ix<stop)); src = ix[dest]-start
            unit[dest], norm[dest], image_hashes[dest] = q['unit'][src], q['norm'][src], q['image_sha256'][src]
        if (not np.isfinite(unit).all() or not np.isfinite(norm).all() or (norm<=0).any()
                or not np.allclose(np.linalg.norm(unit,axis=2),1.,atol=2e-6)):
            raise RuntimeError('Invalid cached layer features')
        banks[role] = dict(unit=unit, norm=norm, paths=a['paths'][ix], image_sha256=image_hashes,
            lookup={str(p):i for i,p in enumerate(a['paths'][ix])})
        progress.update('cache_loaded', role=role, images=len(ix), copied_cache=False)
    return banks


def prepare(inputs, parents, banks, heldout, smoke):
    aux = np.isin(parents['train_aux']['names'], heldout)
    data = dict(train_id=parents['train_id'], train_aux=subset(parents['train_aux'],~aux))
    arrays = dict(dev_threshold=subset(parents['calibration_id'],inputs.base.cal_fit),
        dev_id=subset(parents['calibration_id'],~inputs.base.cal_fit),
        dev_ood=subset(parents['train_aux'],aux))
    if smoke:
        data = {r:subset(a,smoke_indices(a['names'],4)) for r,a in data.items()}
        arrays = {r:subset(a,smoke_indices(a['names'],2)) for r,a in arrays.items()}
    if set(data['train_aux']['names']) & set(arrays['dev_ood']['names']):
        raise RuntimeError('Heldout species leaked into head fitting')
    lookup = {r['relative_path']:r for rr in inputs.base.rows.values() for r in rr}
    rows = {r:[lookup[str(p)] for p in a['paths']] for r,a in arrays.items()}
    if {r['source_group'] for r in rows['dev_threshold']} & {r['source_group'] for r in rows['dev_id']}:
        raise RuntimeError('ID threshold/evaluation group overlap')
    def hashes(a):
        for bank in banks.values():
            if str(a['paths'][0]) in bank['lookup']:
                return {str(bank['image_sha256'][bank['lookup'][str(p)]]) for p in a['paths']}
        raise RuntimeError('Sample not found in allowlisted cache')
    hd, ha, ht, hi, ho = [hashes(a) for a in (data['train_id'],data['train_aux'],
        arrays['dev_threshold'],arrays['dev_id'],arrays['dev_ood'])]
    if (hd|ha)&(ht|hi|ho) or ht&hi or ho&(ht|hi):
        raise RuntimeError('Byte-identical image overlap across fitting/evaluation roles')
    audit = dict(heldout_species=heldout, train_id=len(data['train_id']['paths']),
        train_aux=len(data['train_aux']['paths']), **{r:len(a['paths']) for r,a in arrays.items()},
        byte_identical_fit_eval_overlap=0, id_threshold_eval_group_overlap=0,
        source_group_warning='Filename-derived IDs are not certified specimen identities; cross-species numeric IDs may collide.')
    return data, arrays, rows, audit


def feature_view(a, banks, views, arm):
    if arm == 'last_uniform':
        return a
    for role, bank in banks.items():
        if str(a['paths'][0]) in bank['lookup']:
            ix = np.array([bank['lookup'][str(p)] for p in a['paths']])
            return {**a, 'features':views[role][ix]}
    raise RuntimeError('Feature view request not allowlisted')


def result_row(fold, seed, arm, m, origin):
    return dict(fold=fold, head_seed=seed, teacher_seed=3407, method=arm, origin=origin,
        **{k:m[k] for k in FIELDS}, tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
        tail_correct_accepted=m['id_groups_macro']['tail']['correct_and_accepted'],
        id_macro_correct_accepted=m['id_macro_correct_accepted'])


def pair_outputs(inputs, arrays, rows, packs, metrics, folder, repeats):
    folder.mkdir(parents=True, exist_ok=True)
    scores = [{r:packs[arm][r+'_scores'] for r in ROLES} for arm in ARMS]
    pred = {r:packs[ARMS[0]][r+'_prediction'] for r in ROLES}
    for r in ROLES:
        if not np.array_equal(pred[r],packs[ARMS[1]][r+'_prediction']):
            raise RuntimeError('Teacher changed between paired arms')
    a,b = [metrics[arm] for arm in ARMS]
    write_csv(folder/'per_id_transitions.csv',acceptance_diagnostics(*scores,pred,arrays,inputs.classes,(a,b)))
    group = np.array([r['source_group'] for r in rows['dev_ood']])
    ci = paired_group_far_ci(scores[0]['dev_ood']>=a['threshold'],scores[1]['dev_ood']>=b['threshold'],
        arrays['dev_ood']['names'],group,repeats=repeats,seed=2718)
    write_json(folder/'conditional_far_ci.json',ci)
    coverage_rows = []
    for arm,s in zip(ARMS,scores):
        for cov in COVERAGES:
            m = operating_metrics(s,pred,arrays,inputs,cov)
            coverage_rows.append(dict(method=arm,coverage_target=cov,threshold=m['threshold'],
                macro_far=m['macro_far'],macro_f1_k1=m['macro_f1_k1'],id_acceptance=m['id_acceptance'],
                tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
                tail_correct_accepted=m['id_groups_macro']['tail']['correct_and_accepted']))
    write_csv(folder/'coverage_sensitivity.csv',coverage_rows)
    gate = dict(operating_point=guard_against(a,b,.02), separation=separation_gate(a,b),
        thresholds_fit_on='dev_threshold ID only; coverage sensitivity is NOT used to pick a threshold',
        warning='No gate relaxation; old screen failed. New matched comparison does not erase it.')
    write_json(folder/'gate.json',gate)
    return gate


def old_audit(inputs, train, cal, out):
    table, gates = [], {}
    for number in range(2):
        fold = f'fold{number+1}'
        _,arrays,rows,_ = inputs.fold(number,train,cal,False)
        packs, metrics = {}, {}
        for arm in ARMS:
            p = load_npz(PARENT/fold/arm/'dev_scores.npz')
            for r in ROLES:
                for key in ('paths','names'):
                    if not np.array_equal(p[r+'_'+key],arrays[r][key]):
                        raise RuntimeError('Parent prediction alignment mismatch')
            scores = {r:p[r+'_scores'] for r in ROLES}
            pred = {r:p[r+'_prediction'] for r in ROLES}
            m = operating_metrics(scores,pred,arrays,inputs,.95)
            original = read_json(PARENT/fold/arm/'metrics.json')
            for k in FIELDS+('threshold',):
                if abs(m[k]-original[k])>1e-12:
                    raise RuntimeError('Original metrics did not replay: '+k)
            packs[arm], metrics[arm] = p,m
            table.append(result_row(fold,3407,arm,m,'historical_replay_not_new_confirmation'))
        gates[fold] = pair_outputs(inputs,arrays,rows,packs,metrics,out/fold,1000)
    write_csv(out/'summary.csv',table)
    write_json(out/'original_gate_unchanged.json',read_json(PARENT/'gates.json'))
    return table, gates


def render(out, table, gates, smoke, audit_only):
    checks = list(gates.values())
    separation = bool(checks) and all(g['separation']['passed'] for g in checks)
    deployment = bool(checks) and all(g['operating_point']['passed'] and
        g.get('historical_sum_tail_floor', {'passed':True})['passed'] for g in checks)
    all_pairs_finished = set(gates) == {f'{fold}/headseed{seed}' for fold,seed in JOBS}
    decision = dict(mode='audit' if audit_only else 'smoke' if smoke else 'head_confirmation',
        all_new_pairs_finished=all_pairs_finished,
        separation_replicated=bool(separation and all_pairs_finished and not smoke and not audit_only),
        all_new_operating_point_checks_passed=bool(deployment and all_pairs_finished and not smoke and not audit_only),
        historical_gate_still_failed=True, final_test_read=False, backbone_trained=False,
        automatic_full_training=False, final_method_confirmed=False,
        next_step='DIAGNOSTIC_ONLY' if smoke or audit_only else 'IN_PROGRESS_NO_CONCLUSION' if not all_pairs_finished else
            'REVIEW_ID_TAIL_COVERAGE_BEFORE_PROMOTION' if separation and not deployment else
            'REVIEW_FOR_INDEPENDENT_BACKBONE_CONFIRMATION' if separation else 'HOLD_NO_AUTOMATIC_SWEEP',
        limitation='Same Teacher/LoRA seed3407; two head sample-stream seeds. Fold3 is new to this module screen, not a new untouched dataset.')
    write_json(out/'decision.json',decision); write_json(out/'gates.json',gates)
    write_csv(out/'summary.csv',table)
    lines=['# 等权多层 + sum_uniform：固定路线复核','','仅开发集、冻结主干的小头验证；不等于正式论文最终测试。',
        'Seed 指头训练样本流，Teacher/LoRA 均仍为 seed3407。所有结果均保留，不选最优种子。','',
        '|Fold|头 seed|方法|macro FAR↓|macro AUROC↑|K+1 F1↑|ID 接受率|尾类接受率|尾类正确且接受|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['head_seed']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|{r['tail_correct_accepted']:.4f}|" for r in table]
    lines += ['', '```json',json.dumps(decision,ensure_ascii=False,indent=2),'```','',
        'coverage_sensitivity.csv：90/92.5/95/97.5% 的预定 ID 校准覆盖率；不是 OOD 调阈值。',
        'per_id_transitions.csv：分别统计新增误拒的正确 ID、拒绝的错误 ID、重新接受的正确/错误 ID。',
        'layer_evidence.csv：固定获胜专家的逐层 logit 精确分解，不是矿物属性或因果解释。',
        'conditional_far_ci.json：固定模型、阈值及物种的条件区间，不包含反复选模和骨干训练不确定性。',
        '原门槛失败不被本次复核改写；25 轮不是收敛保证；全量训练和最终测试均不自动启动。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def screen(inputs, parents, banks, pairs, args, out, token, progress):
    views = {role:mix(b['unit'],np.ones(12)/12,b['norm']) for role,b in banks.items()}
    initial = inputs.base.ck['teacher_head']
    initial_hash = digest({k:v.tolist() for k,v in initial.items()})
    teacher = LinearTeacher(initial,args.device)
    table, gates = [], {}
    for j,(fold,seed) in enumerate(JOBS):
        folder = out/fold/f'headseed{seed}'
        data,arrays,rows,audit = prepare(inputs,parents,banks,pairs[int(fold[-1])-1],args.smoke)
        freeze_json(folder/'data_audit.json',audit)
        pred = {r:logits(teacher,a['features'],args.device).argmax(1) for r,a in arrays.items()}
        histories,packs,metrics = [],{},{}
        for k,arm in enumerate(ARMS):
            dest=folder/arm
            d={r:feature_view(a,banks,views,arm) for r,a in data.items()}
            ev={r:feature_view(a,banks,views,arm) for r,a in arrays.items()}
            model,history=train_head(arm,d,initial,dest,token,fold,seed,args,progress,j*2+k)
            histories.append(history)
            with progress.heartbeat('evaluate_dev_only',fold=fold,head_seed=seed,arm=arm):
                z={r:logits(model,a['features'],args.device) for r,a in ev.items()}
                scores={r:torch.from_numpy(v).sigmoid().max(1).values.numpy().astype(float) for r,v in z.items()}
                m=operating_metrics(scores,pred,arrays,inputs,.95)
                write_json(dest/'metrics.json',m)
                p={r+'_'+key:v for r in ROLES for key,v in dict(scores=scores[r],logits=z[r],
                    prediction=pred[r],names=arrays[r]['names'],paths=arrays[r]['paths']).items()}
                save_npz(dest/'dev_scores.npz',p)
                if arm=='equal_uniform':
                    save_explanations(model,arrays,rows,banks,np.ones(12)/12,z,scores,m,pred,inputs,dest)
                    from evidence import summarize_evidence
                    summarize_evidence(dest)
                packs[arm],metrics[arm]=p,m
                table.append(result_row(fold,seed,arm,m,'new_head_confirmation'))
                write_csv(out/'summary.csv',table)
            del model,d,ev
        for a,b in zip(*histories):
            for key in ('optimizer_steps','id_order_sha256','aux_order_sha256'):
                if a[key]!=b[key]:
                    raise RuntimeError('Paired training budgets/streams differ')
        write_json(folder/'paired_budget_audit.json',dict(initial_teacher_sha256=initial_hash,
            matched_streams=True,epochs=args.epochs,steps=histories[0][-1]['optimizer_steps']))
        gates[f'{fold}/headseed{seed}']=pair_outputs(inputs,arrays,rows,packs,metrics,folder,100 if args.smoke else 1000)
        if fold in ('fold1','fold2'):
            floor=read_json(inputs.path(fold,'sum','metrics.json'))['id_groups_macro']['tail']['acceptance']-.01
            gates[f'{fold}/headseed{seed}']['historical_sum_tail_floor']=dict(floor=floor,
                passed=metrics['equal_uniform']['id_groups_macro']['tail']['acceptance']>=floor,
                note='Additional historical safeguard; not used to relax matched-pair conditions')
        render(out,table,gates,args.smoke,False)
        progress.update('pair_complete',fold=fold,head_seed=seed,completed_pairs=j+1,total_pairs=len(JOBS))
    if digest({k:v.tolist() for k,v in initial.items()})!=initial_hash:
        raise RuntimeError('Frozen Teacher was modified')


def LinearTeacher(initial,device):
    from mineral_ftof.models import LinearHead
    model=LinearHead(768,36).to(device); model.load_state_dict(initial); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model


def status():
    for name in ('LATEST_AUDIT.json','LATEST_SMOKE.json','LATEST_RUN.json'):
        if not (ROOT/name).exists(): continue
        info=read_json(ROOT/name); print(name,json.dumps(info,ensure_ascii=False))
        folder=safe_child(ROOT,Path(info['output']).name)
        for rel in ('progress.json','FAILED.json','decision.json'):
            if (folder/rel).exists(): print(rel,(folder/rel).read_text())
        if (folder/'COMPLETE.json').exists(): print('COMPLETE',folder)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group()
    for mode in ('status','check-only','audit-only','smoke'): modes.add_argument('--'+mode,action='store_true')
    ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=ap.parse_args()
    if args.status: status(); return
    args.epochs=1 if args.smoke else 25; args.batch_size=32 if args.smoke else 256
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    print('PREFLIGHT: immutable parent hashes; cached development roles only.',flush=True)
    inputs=PattInputs(); origin=parent_audit(inputs)
    train,cal=inputs.arrays(); parents={**train,'calibration_id':cal}
    pairs=inputs.base.heldout+[third_holdout(Counter(parents['train_aux']['names']),inputs.base.heldout)]
    print('PREFLIGHT OK:',origin,'holdouts:',pairs,'free GB:',round(shutil.disk_usage(PROJECT).free/1e9,2),flush=True)
    if args.check_only: return
    if not args.audit_only and args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU full run')
    if not args.audit_only and not args.smoke and args.device=='cpu':
        raise RuntimeError('CPU is only supported for smoke/audit')
    if shutil.disk_usage(PROJECT).free<500_000_000:
        raise RuntimeError('Need at least 500 MB free for small-head outputs; no files deleted')
    sources=[*sorted(HERE.glob('*.py')),PROJECT/'scripts/run_equal_confirm.sh',
        *[PROJECT/p for p in ('src/mineral_ftof/submission_eval.py','src/mineral_ftof/calibration.py',
            'src/mineral_ftof/ovr.py','src/mineral_ftof/models.py')]]
    protocol=dict(version='equal-confirm-v1',smoke=args.smoke,audit_only=args.audit_only,
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in sources},parent=origin,
        jobs=[list(j) for j in JOBS],heldouts=pairs,teacher_seed=3407,head_seeds=[3407,2027],
        arms=list(ARMS),epochs=args.epochs,batch_size=args.batch_size,lr=.001,weight_decay=.01,
        primary_coverage=.95,descriptive_coverages=list(COVERAGES),device=args.device,
        torch_version=str(torch.__version__),numpy_version=np.__version__,
        rule='frozen existing representation; 12 equally weighted normalized CLS times last norm; sum_uniform unchanged',
        primary_checks='same guard_against: FAR gain>=2pp, metrics/ID/tail drop<=0.5pp; no retroactive relaxation',
        separation_tag='descriptive only: matched FAR95 gain>=2pp, AUROC gain>=0.5pp, K1 drop<=0.5pp, each OOD nonworse',
        final_test_read=False,automatic_full_training=False,untouched_confirmation=False,
        scope='conditional head-stream and additional development-species confirmation, not independent backbone seeds')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        token=digest(protocol)
        prefix='audit_' if args.audit_only else 'smoke_' if args.smoke else ''
        out=ROOT/(prefix+token[:16]); out.mkdir(exist_ok=True); freeze_json(out/'protocol.json',protocol)
        pointer='LATEST_AUDIT.json' if args.audit_only else 'LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'
        write_json(ROOT/pointer,dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out,read_json(out/'COMPLETE.json')); print('ALREADY COMPLETE',out); return
        progress=Progress(out); began=time.monotonic()
        try:
            with progress.heartbeat('replay_old_metrics_and_ID_coverage_diagnostics'):
                table,gates=old_audit(inputs,train,cal,out/'historical_audit')
            if args.audit_only:
                render(out,table,gates,False,True)
            else:
                with progress.heartbeat('load_immutable_multilayer_cache'):
                    banks=load_banks(parents,args.smoke,inputs,progress)
                screen(inputs,parents,banks,pairs,args,out,token,progress)
            with progress.heartbeat('verify_immutable_inputs'):
                if parent_audit(inputs)!=origin: raise RuntimeError('Parent changed during confirmation')
                for path,expected in inputs.origin_hashes.items():
                    if sha(path)!=expected: raise RuntimeError('Original input changed: '+path)
                for rel,expected in protocol['source_hashes'].items():
                    if sha(PROJECT/rel)!=expected: raise RuntimeError('Confirmation source changed mid-run')
                if (out/'FAILED.json').exists():
                    (out/'FAILED.json').rename(out/f'RESOLVED_FAILURE_{time.time_ns()}.json')
                files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('COMPLETE.json','progress.json','FAILED.json')
                    and not p.name.endswith('.partial')]
                write_json(out/'COMPLETE.json',dict(status='audit_complete' if args.audit_only else
                    'smoke_complete' if args.smoke else 'head_confirmation_complete',seconds=time.monotonic()-began,
                    final_test_read=False,backbone_trained=False,
                    artifacts={str(p.relative_to(out)):sha(p) for p in files}))
            progress.update('complete',status='complete',output=str(out),seconds=time.monotonic()-began)
        except BaseException as exc:
            write_json(out/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()))
            progress.update('failed',status='failed',error=str(exc)); raise


if __name__=='__main__': main()
