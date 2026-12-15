#!/usr/bin/env python3
"""Fixed proposed 0.2/1.0 configuration: missing matched controls, not a search."""
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import fcntl
import os
import shutil
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
from matched_spec import (PROJECT, HERE, ROOT, ARMS, MAIN, SEEDS, FOLDS, STANDARD_FOLDS,
    HEAD_SEED, METRICS, EVAL_ROLES, BUDGET, configuration, reference, active_arms,
    validate_rows, guard_data, validate_checkpoint, id_stream_parity, center_parity, load_reference_pack,
    verify_parents, verify_output, sha, digest, read_json, inside)
from weight_runtime import runtime
from weight_runner import train_head, evaluate, aggregate, snapshot_sources
from weight_method import check_history
from closure_runner import prepare_extra, view, row, head_diagnostics, export_risk_and_curves


def pointer(mode):
    return ROOT / {'full': 'LATEST_RUN.json', 'smoke': 'LATEST_SMOKE.json', 'replay': 'LATEST_REPLAY.json'}[mode]


def latest(mode):
    return inside(ROOT, Path(read_json(pointer(mode))['output']).name)


def component_effects(rows):
    lookup = {(int(r['teacher_seed']), r['fold'], r['method'], r['score']): r for r in rows}
    contrasts = (
        ('uniform_given_absolute_equal', MAIN.name, 'equal_sum'),
        ('absolute_given_uniform_equal', MAIN.name, 'equal_uniform_only_uni100'),
        ('multilayer_given_complete', MAIN.name, 'last_complete_uni100'),
        ('multilayer_given_absolute', 'equal_sum', 'last_sum'),
        ('uniform_given_absolute_last', 'last_complete_uni100', 'last_sum'),
        ('complete_vs_IDonly', MAIN.name, 'equal_idonly'))
    effects, interactions = [], []
    for seed, fold in sorted({(int(r['teacher_seed']), r['fold']) for r in rows}):
        for name, candidate, ref in contrasts:
            a, b = lookup.get((seed, fold, candidate, 'ovr')), lookup.get((seed, fold, ref, 'ovr'))
            if a is not None and b is not None:
                effects.append(dict(teacher_seed=seed, fold=fold, contrast=name,
                    candidate=candidate, reference=ref, **{k+'_delta': a[k]-b[k] for k in METRICS}))
        parts = [lookup.get((seed, fold, n, 'ovr')) for n in
                 (MAIN.name, 'equal_sum', 'last_complete_uni100', 'last_sum')]
        if all(p is not None for p in parts):
            a, b, c, d = parts
            interactions.append(dict(teacher_seed=seed, fold=fold,
                definition='(equal_complete-equal_sum)-(last_complete-last_sum); descriptive only',
                **{k+'_difference_of_differences': (a[k]-b[k])-(c[k]-d[k]) for k in METRICS}))
    return effects, interactions


def write_union(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def render(rt, out, rows, mechanisms, risks, curves, mode):
    rt.write_csv(out/'summary.csv', rows)
    rt.write_csv(out/'summary_by_scope.csv', aggregate(rows, ('fold_scope', 'method', 'score')))
    rt.write_csv(out/'summary_by_teacher.csv', aggregate(rows, ('teacher_seed', 'fold_scope', 'method', 'score')))
    rt.write_csv(out/'all_folds_descriptive.csv', aggregate(rows, ('method', 'score')))
    effects, interactions = component_effects(rows)
    for name, records in (('ablation_effects.csv', effects), ('representation_loss_interaction.csv', interactions),
                          ('logit_mechanisms.csv', mechanisms), ('operating_curves.csv', curves)):
        if records:
            rt.write_csv(out/name, records)
    write_union(out/'per_class_risk.csv', risks)
    rt.write_json(out/'decision.json', dict(mode=mode, stage='proposed_weight_matched_ablation',
        proposed_absolute=.2, proposed_uniform=1., automatically_frozen=False,
        final_test_read=False, v24_read=False, backbone_trained=False,
        next_step='REVIEW_MATCHED_COMPONENTS_AND_ID_COSTS_THEN_FINAL_CONFIG_EXPLANATION_AND_DATA_AUDIT',
        limitations=['Weight and budget selected after development experiments, not a blind confirmation.',
            'Shared ID and overlapping auxiliary pools; cells are dependent.',
            'Extra-fold ID-only scores reuse a Train-ID-only model, not a new training repetition.',
            'Logit diagnostics are computational evidence, not geological causality.',
            'No final evaluation, automatic model selection or early stopping.']))
    lines = ['# 拟定0.2/1.0权重的五折匹配消融与OE对照', '', f'模式：{mode}；配置：{configuration(mode)}。',
        '全部为开发证据。主方法与可复用对照只回放，新增项统一50轮；技术smoke为2轮，不能作效果结论。', '',
        '|范围|方法|分数|FAR↓|AUROC↑|ID FPR@OOD95↓|K+1 F1↑|ID接受|尾类接受|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate(rows, ('fold_scope', 'method', 'score')):
        lines.append('|'+ '|'.join(str(r[k]) for k in ('fold_scope', 'method', 'score'))+'|'+
                     '|'.join(f"{100*r[k+'_mean']:.4f}%" for k in
                     ('macro_far', 'macro_auroc', 'fpr_id_at_ood95', 'macro_f1_k1', 'id_acceptance', 'tail_acceptance'))+'|')
    lines += ['', 'summary.csv按seed/fold列出；ablation_effects.csv是同参数组件差值。',
        '原三折和新增两折分表；五折均值仅描述，不是十个独立训练重复。',
        'ID-only额外fold沿用同Teacher/同Train-ID的原模型，不重新训练或声称未知评价类见过辅助监督。',
        '逐类风险/正确接受、预定工作点和logit行为全部保留；不能用总体均值隐藏尾类/最差类代价。',
        '不承诺所有消融获胜，不自动换权重或启动正式测试。人工地学案例、最终逐层贡献和数据/许可审核仍待完成。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def assert_role_alignment(arrays, predictions, packed, idonly_transfer=False):
    import numpy as np
    roles = ('dev_threshold', 'dev_id') if idonly_transfer else EVAL_ROLES
    for role in roles:
        # Legacy budget packs contain only paths/names/scores, not labels/predictions.
        for key in ('paths', 'names'):
            if not np.array_equal(arrays[role][key], packed[role+'_'+key]):
                raise RuntimeError('Reference changed '+role+'/'+key)
        if role+'_labels' in packed and not np.array_equal(arrays[role]['labels'], packed[role+'_labels']):
            raise RuntimeError('Reference labels changed')
        if role+'_prediction' in packed and not np.array_equal(predictions[role], packed[role+'_prediction']):
            raise RuntimeError('Reference Teacher predictions changed')


def run(args):
    import torch
    import numpy as np
    rt = runtime()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.device == 'cpu' and args.mode not in ('check', 'smoke'):
        raise RuntimeError('Full and strict replay require CUDA')
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = rt.Progress(ROOT/'preflight')
        with progress.heartbeat('verify_three_completed_development_parents_no_final_scoring'):
            references = verify_parents()
            inputs = rt.BaselineInputs(); references.update(inputs.origin_hashes)
        if args.mode == 'check':
            inputs.verify_unchanged()
            progress.update('checked', status='complete', planned=configuration('full'))
            print('CHECK OK: 28 new heads, 42 replay conditions, 80 scores; final roles CLOSED', flush=True); return
        if shutil.disk_usage(PROJECT).free < 1_500_000_000:
            raise RuntimeError('Need >=1.5 GB free; will not remove historical data')
        cfg = configuration(args.mode)
        args.epochs, args.batch_size = cfg['epochs'], cfg['batch_size']
        sources = snapshot_sources(inputs, rt)
        for path in (*HERE.glob('*.py'), HERE/'SPEC.md', PROJECT/'scripts/run_matched_ablation.sh'):
            sources[str(path.relative_to(PROJECT))] = sha(path)
        protocol = dict(version='matched-ablation-v1', date='2026-11-18', mode=args.mode, configuration=cfg,
            arms=[asdict(a) for a in ARMS], head_seed=HEAD_SEED, lr=.001, weight_decay=.01,
            representation='original FP32 last CLS versus locked equal-12 representation',
            stageA='historical 8-epoch Teacher/LoRA checkpoints, never re-trained here',
            threshold='own dev_threshold ID-only linear 5% score quantile',
            selection_history='proposed 0.2/1.0 selected after five-fold development weight studies',
            final_test_read=False, v24_read=False, backbone_trained=False, automatic_selection=False,
            source_hashes=sources, reference_hashes=references,
            torch_version=str(torch.__version__), numpy_version=np.__version__, device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None)
        prefix = '' if args.mode == 'full' else args.mode+'_'
        out = ROOT/(prefix+digest(protocol)[:16]); out.mkdir(exist_ok=True)
        rt.freeze_json(out/'protocol.json', protocol)
        rt.write_json(pointer(args.mode), dict(output=str(out), pid=os.getpid()))
        if (out/'COMPLETE.json').exists():
            verify_output(out); print('ALREADY COMPLETE AND VERIFIED',out,flush=True);return
        progress = rt.Progress(out)
        table, mechanisms, risks, curves, job = [], [], [], [], 0
        try:
            for seed in cfg['seeds']:
                with progress.heartbeat('load_locked_development_cache', teacher_seed=seed):
                    parents, views, banks, audit = rt.load_development(inputs, seed, args.mode=='smoke', progress)
                rt.write_json(out/f'seed{seed}_cache_audit.json', audit)
                initial = inputs.by_seed[seed].base.ck['teacher_head']; initial_hash = rt.tensor_digest(initial)
                teacher = rt.LinearTeacher(initial, args.device)
                for fold in cfg['folds']:
                    prepared = rt.prepare_fold(inputs, seed, parents, banks, fold, args.mode=='smoke') if fold in STANDARD_FOLDS else prepare_extra(rt, inputs, seed, parents, banks, fold)
                    data, arrays, evrows, audit = prepared; guard_data(data,arrays,fold)
                    folder = out/f'seed{seed}'/fold; rt.write_json(folder/'data_audit.json', audit)
                    pred = {r:rt.logits(teacher,arrays[r]['features'],args.device).argmax(1) for r in EVAL_ROLES}
                    equal_train, equal_eval = view(rt,data,banks,views,'equal'), view(rt,arrays,banks,views,'equal')
                    main_ref = reference(seed,fold,MAIN); anchor = rt.load_torch(main_ref['checkpoint'])
                    validate_checkpoint(anchor,main_ref,MAIN,seed,initial_hash)
                    if args.mode!='smoke' and read_json(main_ref['folder'].parent/'data_audit.json')!=audit:
                        raise RuntimeError('Main-reference fold data audit changed')
                    expected = None if args.mode=='smoke' else anchor['history']
                    for arm in active_arms(seed,fold,args.mode):
                        train, evaluation = (equal_train,equal_eval) if arm.route=='equal' else (data,arrays)
                        target = folder/arm.name; ref = reference(seed,fold,arm)
                        if ref is not None:
                            ck = rt.load_torch(ref['checkpoint']); validate_checkpoint(ck,ref,arm,seed,initial_hash)
                            if args.mode!='smoke':
                                if ref['idonly_transfer']: id_stream_parity(ck['history'],expected)
                                else: check_history(ck['history'],expected,50)
                            head = rt.LinearHead(768,36).to(args.device);head.load_state_dict(ck['state']);head.eval()
                            if args.mode!='smoke':
                                packed_reference=load_reference_pack(ref['packed'],references[str(ref['packed'])])
                                assert_role_alignment(arrays,pred,packed_reference,ref['idonly_transfer'])
                                del packed_reference
                            origin = 'technical_old_head_subset' if args.mode=='smoke' else 'ID_only_transfer_same_ID_training' if ref['idonly_transfer'] else 'strict_historical_checkpoint_replay'
                        else:
                            tensors=(torch.as_tensor(train['train_id']['features'],device=args.device),
                                torch.as_tensor(train['train_id']['labels'],dtype=torch.long,device=args.device),
                                torch.as_tensor(train['train_aux']['features'],device=args.device),
                                rt.sqrt_inverse_weights(train['train_id']['labels'],36,args.device),train['train_aux']['names'])
                            identity=dict(run_hash=digest(protocol),teacher_seed=seed,fold=fold,method=arm.name,
                                family=arm.family,feature_route=arm.route,absolute_weight=arm.absolute,uniform_weight=arm.uniform,
                                initial_sha256=initial_hash,head_seed=HEAD_SEED,batch_size=args.batch_size,epochs=args.epochs)
                            head,history=train_head(rt,arm,tensors,initial,target,identity,expected,args,progress,job,cfg['new_heads'])
                            job+=1
                            if expected is None: expected=history
                            del tensors
                            origin='technical_smoke_only' if args.mode=='smoke' else 'new_50epoch_matched_control'
                        with progress.heartbeat('evaluate_and_diagnose_development_only',teacher_seed=seed,fold=fold,method=arm.name):
                            ms=evaluate(rt,head,evaluation,arrays,evrows,pred,inputs,arm,target,seed,fold,origin)
                            diag,packed=head_diagnostics(rt,head,train,evaluation,arrays,seed,fold,arm,target)
                        mechanisms.extend(diag)
                        if ref is not None and args.mode!='smoke':
                            checks={}
                            for score,m in ms.items():
                                old=read_json(ref['metrics'][score])
                                if ref['idonly_transfer']:
                                    keys=('threshold','threshold_id_acceptance','id_acceptance','id_accuracy','id_macro_recall',
                                          'accepted_id_error','id_macro_correct_accepted')
                                    checks[score]={k:float(m[k])-float(old[k]) for k in keys}
                                    if any(abs(v)>1e-9 for v in checks[score].values()):
                                        raise RuntimeError('ID-only transfer changed ID operating point')
                                else: checks[score]=center_parity(m,old)
                            rt.write_json(target/'replay_audit.json',dict(checkpoint=str(ref['checkpoint']),
                                sha256=sha(ref['checkpoint']),source_fold=ref['source_fold'],idonly_transfer=ref['idonly_transfer'],
                                tolerance=1e-9,deltas=checks))
                            print('REPLAY PASS',seed,fold,arm.name,origin,flush=True)
                        for score,m in ms.items():
                            table.append(row(seed,fold,arm,score,m,origin,50 if ref is not None else args.epochs))
                            scores={r:packed[r+'_'+score+'_scores'] for r in EVAL_ROLES}
                            export_risk_and_curves(rt,m,scores,pred,arrays,inputs,
                                dict(teacher_seed=seed,fold=fold,method=arm.name,score=score),risks,curves)
                        rt.write_csv(out/'summary.csv',table);del head,packed
                    del data,arrays,equal_train,equal_eval,anchor
                del teacher,parents,views,banks
                if args.device=='cuda':torch.cuda.empty_cache()
            validate_rows(table,args.mode)
            if job!=cfg['new_heads']:raise RuntimeError('Incomplete new training matrix')
            render(rt,out,table,mechanisms,risks,curves,args.mode)
            with progress.heartbeat('verify_immutable_inputs_and_sources'):
                inputs.verify_unchanged()
                for path,h in references.items():
                    if sha(path)!=h:raise RuntimeError('Pinned input changed: '+path)
                for rel,h in sources.items():
                    if sha(inside(PROJECT,rel))!=h:raise RuntimeError('Frozen source changed: '+rel)
            artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                and not p.name.endswith('.partial') and p.name not in ('progress.json','FAILED.json','COMPLETE.json')}
            progress.update('complete',status='complete',percent=100.,new_heads=job,rows=len(table),final_test_read=False,v24_read=False)
            rt.write_json(out/'COMPLETE.json',dict(status='matched_ablation_complete',mode=args.mode,
                protocol_sha256=sha(out/'protocol.json'),new_heads=job,rows=len(table),artifacts=artifacts,
                final_test_read=False,v24_read=False,backbone_trained=False))
            verify_output(out);print('COMPLETE AND VERIFIED',out,flush=True)
        except BaseException as exc:
            rt.write_json(out/'FAILED.json',dict(error=repr(exc),resumable=True,final_test_read=False,v24_read=False,backbone_trained=False));raise


def main():
    p=argparse.ArgumentParser(description=__doc__);group=p.add_mutually_exclusive_group()
    for name in ('check-only','smoke','replay-only','status','verify'):group.add_argument('--'+name,action='store_true')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');args=p.parse_args()
    if args.status or args.verify:
        found=False
        for mode in ('full','replay','smoke'):
            if not pointer(mode).exists():continue
            found=True;out=latest(mode)
            if args.verify:verify_output(out);print('VERIFIED',mode,out,flush=True);return
            print(mode,out,flush=True)
            for name in ('progress.json','COMPLETE.json','FAILED.json'):
                if (out/name).exists():
                    r=read_json(out/name);print(name,{k:v for k,v in r.items() if k!='artifacts'},flush=True)
        if not found:
            print('No result yet; check alone is not training.',flush=True)
            if args.verify:raise RuntimeError('Nothing to verify')
        return
    args.mode='check' if args.check_only else 'smoke' if args.smoke else 'replay' if args.replay_only else 'full'
    run(args)


if __name__=='__main__':main()
