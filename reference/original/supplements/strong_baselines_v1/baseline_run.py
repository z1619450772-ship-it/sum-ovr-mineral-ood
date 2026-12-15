#!/usr/bin/env python3
"""Train strong, explicitly adapted baselines on development features only."""
import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.nn import functional as F

from baseline_spec import (PROJECT, HERE, ROOT, SEEDS, FOLDS, HEAD_SEED, ARMS,
    NECO_DIMS, EVAL_ROLES, METRICS, EXPECTED_PAIRS, configuration, sha, digest,
    read_json, inside, assert_identity, reference_runtime, collect_references,
    reference_location, serializable_arms, validate_matrix)
from baseline_methods import (BaselineHead, class_prior, energy_margin_fit, loss_parts,
    prior_adjustment, head_scores, fit_principal_space, neco_scores, fdbd_scores)


def write_csv(path, rows):
    import csv
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def metric_values(m):
    row = {k: float(m[k]) for k in METRICS if not k.startswith('tail_')}
    row.update(tail_acceptance=float(m['id_groups_macro']['tail']['acceptance']),
               tail_correct_accepted=float(m['id_groups_macro']['tail']['correct_and_accepted']))
    return row


def train_head(rt, arm, tensors, initial, folder, identity, expected, cfg, device,
               progress, job_index, total_jobs, margins):
    model = BaselineHead(initial, arm.family, arm.hidden_binary).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history = []
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'latest.pt'
    if path.exists():
        ck = rt.load_torch(path)
        if ck['identity'] != identity or ck['margins'] != margins:
            raise RuntimeError('Refuse changed resume identity/margins')
        model.load_state_dict(ck['state']); optimizer.load_state_dict(ck['optimizer'])
        history = ck['history']
        if ck['epoch'] != len(history) or len(history) > cfg['epochs']:
            raise RuntimeError('Invalid resume epoch')
        print(f"RESUME {arm.name}: epoch {len(history)}/{cfg['epochs']}", flush=True)
    xi, yi, xa, weights, prior, names = tensors
    steps = (len(xi) + cfg['batch_size'] - 1) // cfg['batch_size']
    # Validate every resumed epoch's stream, not only epochs newly trained.
    for epoch, record in enumerate(history):
        ids, aux = rt.paired_orders(len(xi), names, epoch, cfg['batch_size'], HEAD_SEED)
        stream = dict(id_order_sha256=rt.digest(ids.tolist()), aux_order_sha256=rt.digest(aux.tolist()),
                      optimizer_steps=(epoch+1)*steps)
        if record['epoch'] != epoch+1 or any(record[k] != v for k, v in stream.items()):
            raise RuntimeError('Resumed data stream changed')
        if expected is not None and any(record[k] != expected[epoch][k] for k in stream):
            raise RuntimeError('Resumed stream no longer matches main reference')
    for epoch in range(len(history), cfg['epochs']):
        began = tick = time.monotonic()
        ids, aux = rt.paired_orders(len(xi), names, epoch, cfg['batch_size'], HEAD_SEED)
        stream = dict(id_order_sha256=rt.digest(ids.tolist()), aux_order_sha256=rt.digest(aux.tolist()),
                      optimizer_steps=(epoch+1)*steps)
        if expected is not None and any(stream[k] != expected[epoch][k] for k in stream):
            raise RuntimeError('Training stream differs from fixed main reference')
        sums = np.zeros(4, np.float64); max_gradient = 0.
        model.train()
        for step in range(steps):
            ix = torch.as_tensor(ids[step*cfg['batch_size']:(step+1)*cfg['batch_size']], device=device)
            ax = torch.as_tensor(aux[step*cfg['batch_size']:(step+1)*cfg['batch_size']], device=device)
            loss, parts = loss_parts(model, xi[ix], yi[ix], xa[ax], weights, prior, arm, margins)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss in {arm.name}, epoch {epoch+1}, batch {step+1}')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Missing/nonfinite baseline gradients')
            grad = torch.sqrt(sum(p.grad.detach().square().sum() for p in model.parameters()))
            max_gradient = max(max_gradient, float(grad))
            optimizer.step()
            sums += [float(v.detach()) for v in (loss, parts['classification'], parts['detection'], parts['gamma'])]
            if time.monotonic() - tick >= 15:
                progress.update('training_batch', teacher_seed=identity['teacher_seed'], fold=identity['fold'],
                    method=arm.name, job=job_index+1, total_new_jobs=total_jobs, epoch=epoch+1,
                    epochs=cfg['epochs'], batch=step+1, batches=steps)
                tick = time.monotonic()
        record = dict(epoch=epoch+1, seconds=time.monotonic()-began, **stream,
                      max_parameter_gradient_norm=max_gradient,
                      **dict(zip(('loss', 'classification_loss', 'detection_loss', 'gamma_loss'),
                                 (sums/steps).tolist())))
        if not all(np.isfinite(record[k]) for k in ('loss', 'classification_loss', 'detection_loss', 'gamma_loss')):
            raise RuntimeError('Nonfinite epoch diagnostics')
        history.append(record)
        ck = dict(identity=identity, margins=margins, epoch=epoch+1, history=history,
                  state={k: v.detach().cpu() for k, v in model.state_dict().items()}, optimizer=optimizer.state_dict())
        rt.save_torch(path, ck); rt.write_json(folder/'history.json', history)
        seconds = float(np.mean([r['seconds'] for r in history[-5:]]))
        complete, total = job_index*cfg['epochs']+epoch+1, total_jobs*cfg['epochs']
        progress.update('training_epoch', teacher_seed=identity['teacher_seed'], fold=identity['fold'],
            method=arm.name, job=job_index+1, total_new_jobs=total_jobs, epoch=epoch+1, epochs=cfg['epochs'],
            completed_epochs=complete, total_epochs=total, percent=round(100*complete/total, 2),
            training_eta_seconds=round(seconds*(total-complete), 1), loss=record['loss'],
            classification_loss=record['classification_loss'], detection_loss=record['detection_loss'])
        print(f"[HEAD {job_index+1}/{total_jobs}] seed={identity['teacher_seed']} {identity['fold']} {arm.name} "
              f"epoch={epoch+1}/{cfg['epochs']} total={100*complete/total:.1f}% "
              f"train-ETA~{seconds*(total-complete)/60:.1f}min", flush=True)
    if len(history) != cfg['epochs']:
        raise RuntimeError('Incomplete training')
    model.eval()
    return model, history


def evaluate_scores(rt, out, seed, fold, method, family, variant, scores, predictions,
                    arrays, evrows, inputs, records, risks, native=None, origin='new_frozen_feature_adaptation'):
    folder = out/f'seed{seed}'/fold/method/variant
    m = rt.operating_metrics(scores, predictions, arrays, inputs, .95)
    m.update(evidence_level='retrospective development; not final or independent validation',
             teacher_seed=seed, fold=fold, method=method, score=variant,
             origin=origin, naming='common unchanged last-layer Teacher', threshold_fit='dev_threshold ID only')
    if native is not None:
        correct = native['dev_id'] == arrays['dev_id']['labels']
        m['detector_classifier_native_accuracy'] = float(correct.mean())
        m['detector_classifier_native_macro_accuracy'] = float(np.mean([
            correct[arrays['dev_id']['labels']==c].mean() for c in range(len(inputs.classes))]))
    rt.write_json(folder/'metrics.json', m)
    rt.write_json(folder/'threshold.json', dict(value=m['threshold'], fit_role='dev_threshold ID only',
        target_coverage=.95, method='linear 5% empirical quantile', selected_using_OOD=False))
    pack = {}
    for role in EVAL_ROLES:
        if (np.asarray(scores[role]).shape != (len(arrays[role]['paths']),)
                or not np.isfinite(scores[role]).all()):
            raise RuntimeError('Invalid score array')
        pack.update({role+'_'+k: v for k, v in dict(scores=scores[role], paths=arrays[role]['paths'],
            labels=arrays[role]['labels'], names=arrays[role]['names'], prediction=predictions[role],
            groups=np.array([r['source_group'] for r in evrows[role]])).items()})
    rt.save_npz(folder/'dev_scores.npz', pack)
    tags = dict(teacher_seed=seed, fold=fold, method=method, score=variant)
    record = dict(**tags, family=family, origin=origin, **metric_values(m))
    for key in ('detector_classifier_native_accuracy', 'detector_classifier_native_macro_accuracy'):
        if key in m:
            record[key] = m[key]
    records.append(record)
    for side in ('per_id', 'per_ood'):
        for label, item in m[side].items():
            risks.append(dict(**tags, side=side, label=label, **item))
    write_csv(out/'summary.csv', records)
    return m


def evaluate_reference(rt, ms, out, seed, fold, arrays, equal_eval, predictions, evrows,
                       inputs, initial, prior, records, risks, references, smoke):
    history = None
    for arm, method in ((ms.MAIN, 'sum_ovr_reference'), (ms.BY_NAME['equal_oe_uni100'], 'oe_reference')):
        folder, path = reference_location(ms, seed, fold, arm)
        ck = rt.load_torch(path, references[str(path)])
        identity = ck['identity']
        if (identity['teacher_seed'] != seed or identity['fold'] != fold or ck['epoch'] != 50
                or identity['epochs'] != 50 or identity['family'] != arm.family
                or identity.get('feature_route', 'equal') != 'equal' or identity['head_seed'] != HEAD_SEED
                or identity['initial_sha256'] != rt.tensor_digest(initial)):
            raise RuntimeError('Reference checkpoint provenance changed')
        if arm == ms.MAIN:
            history = ck['history']
        # Replay saved DEVELOPMENT scores, not a new CPU-vs-GPU GEMM with
        # artificially strict logit tolerances. Check sample identities explicitly.
        from common import load_npz
        packed = load_npz(folder/'dev_scores.npz', references[str(folder/'dev_scores.npz')])
        indices = {}
        for role in EVAL_ROLES:
            lookup = {str(p): i for i,p in enumerate(packed[role+'_paths'])}
            indices[role] = np.array([lookup[str(p)] for p in arrays[role]['paths']])
            ix = indices[role]
            for key in ('paths', 'names', 'labels'):
                if not np.array_equal(packed[role+'_'+key][ix], arrays[role][key]):
                    raise RuntimeError('Reference sample identity mismatch: '+role+'/'+key)
            if not np.array_equal(packed[role+'_prediction'][ix], predictions[role]):
                raise RuntimeError('Common Teacher predictions differ from pinned reference')
        values = {r: packed[r+'_logits'][indices[r]] for r in EVAL_ROLES}
        for score in arm.scores:
            scores = {r: packed[r+'_'+score+'_scores'][indices[r]] for r in EVAL_ROLES}
            m = evaluate_scores(rt, out, seed, fold, method, 'historical_control', score, scores,
                                predictions, arrays, evrows, inputs, records, risks,
                                origin='historical_development_head_replay')
            if not smoke:
                old = read_json(folder/score/'metrics.json')
                keys = ('threshold', 'macro_far', 'macro_auroc', 'fpr_id_at_ood95',
                        'macro_f1_k1', 'oscr_v2', 'id_acceptance')
                delta = {k: m[k]-old[k] for k in keys}
                if any(abs(v)>1e-9 for v in delta.values()):
                    raise RuntimeError('Reference replay differs: '+repr(delta))
                rt.write_json(out/f'seed{seed}'/fold/method/score/'replay_audit.json',
                              dict(source=str(path), tolerance=1e-9, deltas=delta))
        if arm.family == 'oe':
            scores = {r: (torch.logsumexp(torch.as_tensor(z),1) +
                          prior_adjustment(torch.as_tensor(z),prior)).numpy().astype(np.float64)
                      for r,z in values.items()}
            evaluate_scores(rt,out,seed,fold,method,'imood_posthoc_adaptation','energy_prior_norm',scores,
                            predictions,arrays,evrows,inputs,records,risks,origin='new_prior_normalization_of_old_OE_head')
        del packed, values
    return history


def aggregate(records, keys):
    result = []
    for group in sorted({tuple(r[k] for k in keys) for r in records}):
        selected = [r for r in records if tuple(r[k] for k in keys)==group]
        item = dict(zip(keys,group), n_seed_fold_cells=len(selected))
        for key in METRICS:
            values = np.array([r[key] for r in selected],np.float64)
            item[key+'_mean'] = float(values.mean())
            item[key+'_sample_sd'] = float(values.std(ddof=1)) if len(values)>1 else 0.
        result.append(item)
    return result


def render(rt, out, records, risks, convergence, mode):
    validate_matrix(records, mode)
    all_mean = aggregate(records, ('method','score','family'))
    write_csv(out/'method_summary.csv',all_mean)
    write_csv(out/'by_teacher.csv',aggregate(records,('teacher_seed','method','score','family')))
    write_csv(out/'per_class_results.csv',risks)
    write_csv(out/'convergence_diagnostics.csv',convergence)
    anchors = {(r['teacher_seed'],r['fold']):r for r in records if r['method']=='sum_ovr_reference'}
    pairs = []
    for row in records:
        ref = anchors[(row['teacher_seed'],row['fold'])]
        pairs.append(dict(teacher_seed=row['teacher_seed'],fold=row['fold'],method=row['method'],score=row['score'],
            **{k+'_minus_main':row[k]-ref[k] for k in METRICS}))
    write_csv(out/'paired_deltas_vs_main.csv',pairs)
    rt.write_json(out/'decision.json',dict(stage='strong_baselines_development_only',mode=mode,
        automatically_promoted=False,automatically_selected=False,final_test_read=False,
        next_step='Review all variants, optimization and ID costs; freeze any added baseline before a separate test authorization.',
        limits=['Frozen representations, not complete end-to-end paper reproduction.',
                'Five folds share ID data and overlapping auxiliary pools; only two Teacher training seeds.',
                'All development folds and old final tests have historical exposure; no claim of blind confirmation.',
                'Do not discard a baseline because it beats the proposed method.']))
    lines = ['# 强基线补充：冻结特征开发实验','',f'模式：{mode}；{configuration(mode)}。',
        '本批不重训DINO、不改变主方法、不拟合正式阈值、不读取正式测试分数或图片。',
        '所有新增方法是明确披露的冻结特征适配；不能称完整ImOOD/Energy端到端复现。',
        '全部参数组合保留，不自动按主方法胜负筛选。各方法独立使用dev_threshold-ID定95%接受目标。','',
        '|方法|分数|单元数|宏FAR↓|宏AUROC↑|ID误拒@OOD95↓|37类F1↑|OSCR↑|ID接受|尾类正确接受|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in all_mean:
        values = [100*r[k+'_mean'] for k in ('macro_far','macro_auroc','fpr_id_at_ood95','macro_f1_k1',
                  'oscr_v2','id_acceptance','tail_correct_accepted')]
        lines.append(f"|{r['method']}|{r['score']}|{r['n_seed_fold_cells']}|"+'|'.join(f'{v:.3f}%' for v in values)+'|')
    lines += ['', '## 判读与后续','',
        '1. Energy差距缩小时，应把贡献收敛到类别支持组织与多层表示，不把绝对监督当独有创新。',
        '2. BinDisc接近或超过主方法时，必须据实讨论36专家相对单检测器的必要性及代价。',
        '3. ImOOD改善尾类时，同时比较未知拒识与正确保留，不按单一FAR替代全部结论。',
        '4. NECO/fDBD是ID-only后处理；与辅助曝光方法分组，不把资源差异归给检测公式。',
        '5. method_summary/by_teacher是描述性统计，seed-fold不是十次独立训练。',
        '6. 收敛诊断只描述末段训练损失，不自动延长轮数，也不构成已收敛保证。',
        '7. 本结果不是正式主表，不自动加入论文；待检查实现、选择规则及范围后再固定追加基线。',
        '8. macro_far_at_id95_roc是离线匹配ID95的OOD误收；fpr_id_at_ood95是OOD检出95时ID误拒，不能混称。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def verify(out):
    p,c=read_json(out/'protocol.json'),read_json(out/'COMPLETE.json')
    prefix='smoke_' if p['mode']=='smoke' else ''
    if out.name!=prefix+digest(p)[:16] or sha(out/'protocol.json')!=c['protocol_sha256']:
        raise RuntimeError('Protocol identity changed')
    for value in (p,c):
        if any(value.get(k,False) for k in ('final_test_read','v24_read','backbone_trained','formal_threshold_fitted')):
            raise RuntimeError('Forbidden final-data action')
    for rel,h in p['source_hashes'].items():
        if sha(inside(PROJECT,rel))!=h:raise RuntimeError('Run source changed: '+rel)
    for name,h in p['reference_hashes'].items():
        if sha(name)!=h:raise RuntimeError('Development reference changed: '+name)
    for rel,h in c['artifacts'].items():
        if sha(inside(out,rel))!=h:raise RuntimeError('Output artifact changed: '+rel)
    import csv
    with (out/'summary.csv').open() as f:validate_matrix(list(csv.DictReader(f)),p['mode'])
    cfg=configuration(p['mode'])
    if c['new_heads']!=cfg['new_heads'] or c['rows']!=cfg['rows']:
        raise RuntimeError('Incomplete final counts')
    print('VERIFIED',out,'heads=',c['new_heads'],'rows=',c['rows'],flush=True)


def status():
    found=False
    for mode in ('full','smoke'):
        ptr=ROOT/('LATEST_RUN.json' if mode=='full' else 'LATEST_SMOKE.json')
        if not ptr.exists():continue
        found=True;out=inside(ROOT,Path(read_json(ptr)['output']).name)
        print('OUTPUT',mode,out,flush=True)
        if (out/'progress.json').exists():print((out/'progress.json').read_text(),flush=True)
        print('COMPLETE',(out/'COMPLETE.json').exists(),flush=True)
        if not (out/'COMPLETE.json').exists() and (out/'FAILED.json').exists():print((out/'FAILED.json').read_text(),flush=True)
    pre=ROOT/'preflight/progress.json'
    if pre.exists():print('PREFLIGHT',pre.read_text(),flush=True)
    if not found:print('尚无完整训练启动记录；check/smoke不代表正式性能。',flush=True)


def run(args):
    if args.mode in ('status','verify'):
        if args.mode=='status':status();return
        ptr=ROOT/('LATEST_SMOKE.json' if args.verify_smoke else 'LATEST_RUN.json')
        verify(inside(ROOT,Path(read_json(ptr)['output']).name));return
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    rt,ms,prepare_extra,view,snapshot_sources=reference_runtime()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress=rt.Progress(ROOT/'preflight')
        with progress.heartbeat('verify_existing_development_inputs_no_final_scores'):
            inputs=rt.BaselineInputs();references=collect_references(inputs,ms)
        if args.mode=='check':
            inputs.verify_unchanged()
            progress.update('checked',status='complete',planned=configuration('full'))
            print('CHECK OK: 100 new 50-epoch small heads; 260 score conditions; formal roles CLOSED',flush=True);return
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        if args.mode=='full' and not args.device.startswith('cuda'):raise RuntimeError('Use CUDA for full training')
        if shutil.disk_usage(PROJECT).free<2_000_000_000:raise RuntimeError('Need 2 GB free; will not clean user data')
        cfg=configuration(args.mode)
        sources=snapshot_sources(inputs,rt)
        for path in (*HERE.glob('*.py'),HERE/'SPEC.md',HERE/'README.md',PROJECT/'scripts/run_strong_baselines.sh'):
            sources[str(path.relative_to(PROJECT))]=sha(path)
        protocol=dict(version='strong-baselines-v1',date='2026-11-28',mode=args.mode,
            configuration=cfg,arms=serializable_arms(),head_seed=HEAD_SEED,lr=.001,weight_decay=.01,
            feature_route='locked equal12 for learned heads; original last CLS for Teacher posthoc',
            naming='common frozen Teacher; detector classifiers native accuracy separately reported',
            heldouts=[list(p) for p in EXPECTED_PAIRS],neco_dimensions=list(NECO_DIMS),
            stageA='existing 8-epoch Teacher checkpoints; no new backbone training',
            threshold='own dev_threshold ID 5% linear score quantile; no threshold optimization on OOD',
            energy_margins='Train-ID initial energy median +/- gap*(max(q90-q10,1))/2; gap=1,2',
            imood_scope='independent frozen-feature adaptation; no PASCL, no image augmentation, gamma initialized1',
            selection='all fixed variants reported; no automatic best method, epoch or formal evaluation',
            history='retrospective development; old final test has historical exposure, never opened by this runner',
            source_hashes=sources,reference_hashes=references,torch_version=str(torch.__version__),
            numpy_version=np.__version__,device=args.device,final_test_read=False,v24_read=False,
            backbone_trained=False,formal_threshold_fitted=False)
        out=ROOT/(('smoke_' if args.mode=='smoke' else '')+digest(protocol)[:16]);out.mkdir(exist_ok=True)
        rt.freeze_json(out/'protocol.json',protocol)
        rt.write_json(ROOT/('LATEST_SMOKE.json' if args.mode=='smoke' else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():verify(out);return
        progress=rt.Progress(out);records=[];risks=[];convergence=[];job=0
        try:
            for seed in cfg['seeds']:
                with progress.heartbeat('load_existing_development_cache',teacher_seed=seed):
                    parents,views,banks,audit=rt.load_development(inputs,seed,args.mode=='smoke',progress)
                rt.write_json(out/f'seed{seed}'/'cache_audit.json',audit)
                initial=inputs.by_seed[seed].base.ck['teacher_head']
                teacher=rt.LinearTeacher(initial,'cpu')
                # All posthoc fit statistics use Train-ID only; same fit reused over folds.
                fit_path=out/f'seed{seed}'/'posthoc_train_id_fit.npz'
                with progress.heartbeat('fit_Train_ID_only_posthoc',teacher_seed=seed):
                    if fit_path.exists():principal=rt.load_npz(fit_path)
                    else:
                        principal=fit_principal_space(parents['train_id']['features'],max(NECO_DIMS))
                        rt.save_npz(fit_path,principal)
                # Preserve true long-tail prior even in the balanced technical smoke subset.
                counts=np.array([inputs.counts[c] for c in inputs.classes],np.float64)
                prior=(counts/counts.sum()).astype(np.float32)
                if args.mode=='full' and not np.array_equal(prior,class_prior(parents['train_id']['labels'])):
                    raise RuntimeError('Manifest prior disagrees with Train-ID labels')
                prior_tensor=torch.as_tensor(prior,dtype=torch.float32,device=args.device)
                for fold in cfg['folds']:
                    prepared=(rt.prepare_fold(inputs,seed,parents,banks,fold,args.mode=='smoke')
                        if fold in ('fold1','fold2','fold3') else prepare_extra(rt,inputs,seed,parents,banks,fold))
                    data,arrays,evrows,audit=prepared;assert_identity(data,arrays,fold,args.mode=='full')
                    folder=out/f'seed{seed}'/fold;rt.write_json(folder/'data_audit.json',audit)
                    predictions={r:rt.logits(teacher,arrays[r]['features'],'cpu').argmax(1) for r in EVAL_ROLES}
                    equal_train,equal_eval=view(rt,data,banks,views,'equal'),view(rt,arrays,banks,views,'equal')
                    with progress.heartbeat('replay_current_main_and_OE_development_controls',teacher_seed=seed,fold=fold):
                        expected=evaluate_reference(rt,ms,out,seed,fold,arrays,equal_eval,predictions,evrows,
                            inputs,initial,torch.as_tensor(prior),records,risks,references,args.mode=='smoke')
                    # New ID-only posthoc references: no auxiliary sample used for fitting.
                    z={r:rt.logits(teacher,arrays[r]['features'],'cpu') for r in EVAL_ROLES}
                    w,b=initial['linear.weight'].numpy(),initial['linear.bias'].numpy()
                    with progress.heartbeat('score_ID_only_geometry_development',teacher_seed=seed,fold=fold):
                        scores={r:fdbd_scores(arrays[r]['features'],w,b,principal['mean']) for r in EVAL_ROLES}
                        evaluate_scores(rt,out,seed,fold,'teacher_fdbd','ID_only_posthoc','boundary_distance',scores,
                            predictions,arrays,evrows,inputs,records,risks,origin='new_ID_only_posthoc_development')
                        for dim in NECO_DIMS:
                            scores={r:neco_scores(arrays[r]['features'],z[r],principal,dim) for r in EVAL_ROLES}
                            evaluate_scores(rt,out,seed,fold,f'teacher_neco_d{dim}','ID_only_posthoc','neco_maxlogit',scores,
                                predictions,arrays,evrows,inputs,records,risks,origin='new_ID_only_posthoc_development')
                    del z
                    # Initial energy margins use only this training representation, no auxiliary or validation scores.
                    initial_train_z=rt.logits(teacher,equal_train['train_id']['features'],'cpu')
                    margins={g:energy_margin_fit(initial_train_z,g) for g in (1.,2.)}
                    rt.write_json(folder/'energy_margin_fit.json',{str(k):v for k,v in margins.items()})
                    rt.write_json(folder/'class_prior.json',dict(fit_role='Train-ID only',prior=prior.tolist(),
                        classes=inputs.classes,expected_training_aux_classes=8,heldout=list(EXPECTED_PAIRS[int(fold[-1])-1])))
                    tensors=(torch.as_tensor(equal_train['train_id']['features'],device=args.device),
                        torch.as_tensor(equal_train['train_id']['labels'],dtype=torch.long,device=args.device),
                        torch.as_tensor(equal_train['train_aux']['features'],device=args.device),
                        rt.sqrt_inverse_weights(equal_train['train_id']['labels'],36,args.device),
                        prior_tensor,equal_train['train_aux']['names'])
                    for arm in ARMS:
                        target=folder/arm.name
                        identity=dict(protocol_hash=digest(protocol),teacher_seed=seed,fold=fold,arm=asdict(arm),
                            head_seed=HEAD_SEED,batch_size=cfg['batch_size'],epochs=cfg['epochs'],
                            initial_sha256=rt.tensor_digest(initial),feature_route='equal12')
                        model,history=train_head(rt,arm,tensors,initial,target,identity,
                            None if args.mode=='smoke' else expected,cfg,args.device,progress,job,cfg['new_heads'],
                            margins[arm.gap] if arm.family=='energy' else None)
                        with progress.heartbeat('evaluate_new_head_development_only',teacher_seed=seed,fold=fold,method=arm.name):
                            scored={r:head_scores(model,equal_eval[r]['features'],prior_tensor,arm,args.device) for r in EVAL_ROLES}
                            native={r:v[1] for r,v in scored.items()}
                            for score in arm.scores:
                                evaluate_scores(rt,out,seed,fold,arm.name,arm.family,score,
                                    {r:v[0][score] for r,v in scored.items()},predictions,arrays,evrows,
                                    inputs,records,risks,native=native)
                        n=min(5,max(1,len(history)//2))
                        convergence.append(dict(teacher_seed=seed,fold=fold,method=arm.name,epochs=len(history),
                            trainable_parameters=sum(p.numel() for p in model.parameters()),
                            detection_parameters=(sum(p.numel() for p in model.detector.parameters())
                                if hasattr(model,'detector') else sum(p.numel() for p in model.linear.parameters())),
                            first_loss=history[0]['loss'],last_loss=history[-1]['loss'],
                            previous_window_loss=float(np.mean([r['loss'] for r in history[-2*n:-n]])),
                            last_window_loss=float(np.mean([r['loss'] for r in history[-n:]])),
                            max_gradient_norm=max(r['max_parameter_gradient_norm'] for r in history),
                            inference='descriptive training loss, not a convergence guarantee'))
                        job+=1;del model,scored,native
                    del tensors,data,arrays,equal_train,equal_eval,expected
                del teacher,parents,views,banks
                if args.device.startswith('cuda'):torch.cuda.empty_cache()
            if job!=cfg['new_heads']:raise RuntimeError('Incomplete training matrix')
            render(rt,out,records,risks,convergence,args.mode)
            with progress.heartbeat('verify_no_immutable_input_or_source_changes'):
                inputs.verify_unchanged()
                for path,h in references.items():
                    if sha(path)!=h:raise RuntimeError('Development input changed: '+path)
                for rel,h in sources.items():
                    if sha(inside(PROJECT,rel))!=h:raise RuntimeError('Source changed during run: '+rel)
            artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                and not p.name.endswith('.partial') and p.name not in ('progress.json','FAILED.json','COMPLETE.json')}
            progress.update('complete',status='complete',percent=100.,new_heads=job,rows=len(records),final_test_read=False)
            rt.write_json(out/'COMPLETE.json',dict(status='strong_baselines_development_complete',mode=args.mode,
                protocol_sha256=sha(out/'protocol.json'),new_heads=job,rows=len(records),artifacts=artifacts,
                final_test_read=False,v24_read=False,backbone_trained=False,formal_threshold_fitted=False))
            verify(out);print('COMPLETE; review REPORT.md before any separate final evaluation',out,flush=True)
        except BaseException as exc:
            rt.write_json(out/'FAILED.json',dict(error=repr(exc),resumable=True,final_test_read=False))
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','smoke','full','status','verify'),nargs='?',default='check')
    p.add_argument('--device',choices=('cuda','cuda:0','cuda:1','cpu'),default='cuda')
    p.add_argument('--verify-smoke',action='store_true')
    run(p.parse_args())


if __name__=='__main__':main()
