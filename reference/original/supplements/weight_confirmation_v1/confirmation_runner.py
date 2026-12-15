#!/usr/bin/env python3
"""Eight matched cached-feature heads; no final test or automatic selection."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import csv
import fcntl
import os
import shutil
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
from confirmation_spec import (PROJECT, HERE, ROOT, SEEDS, FOLDS, HEAD_SEED, METRICS,
    EVAL_ROLES, CENTER, CANDIDATES, ARMS, CLOSURE, WEIGHTS,
    configuration, center_files, validate_center, validate_rows, guard_data,
    verify_parents, verify_output, digest, sha, read_json, inside, center_parity)
from weight_runtime import runtime
from weight_runner import train_head, evaluate, aggregate, snapshot_sources
from closure_runner import prepare_extra, view, row, head_diagnostics, export_risk_and_curves


def pointer(mode):
    return ROOT / {'full': 'LATEST_RUN.json', 'smoke': 'LATEST_SMOKE.json',
                   'replay': 'LATEST_REPLAY.json'}[mode]


def latest(mode):
    return inside(ROOT, Path(read_json(pointer(mode))['output']).name)


def csv_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def comparisons(rows):
    lookup = {(int(r['teacher_seed']), r['fold'], r['method']): r for r in rows}
    result = []
    for r in rows:
        if r['method'] == CENTER.name:
            continue
        ref = lookup[(int(r['teacher_seed']), r['fold'], CENTER.name)]
        result.append(dict(teacher_seed=r['teacher_seed'], fold=r['fold'], method=r['method'],
                           reference=CENTER.name,
                           **{k + '_delta': float(r[k]) - float(ref[k]) for k in METRICS}))
    return result


def combined_rows(rows):
    allowed = {a.name for a in ARMS}
    original = [r for r in csv_rows(WEIGHTS / 'summary.csv') if r['method'] in allowed and r['score'] == 'ovr']
    if len(original) != 18:
        raise RuntimeError('Discovery weight matrix changed')
    keys = ('teacher_seed', 'head_seed', 'fold', 'method', 'score', 'absolute_weight', 'uniform_weight', *METRICS)
    return [dict(**{k: r[k] for k in keys},
                 scope='discovery_original_three' if i == 0 else 'additional_development_two')
            for i, source in enumerate((original, rows)) for r in source]


def render(rt, out, rows, mechanisms, risks, curves, mode):
    rt.write_csv(out / 'summary.csv', rows)
    for name, records in (('logit_mechanisms.csv', mechanisms), ('operating_curves.csv', curves)):
        if records:
            rt.write_csv(out / name, records)
    if risks:
        columns = list(dict.fromkeys(k for r in risks for k in r))
        with (out / 'per_class_risk.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader(); writer.writerows(risks)
    pairs = comparisons(rows)
    if pairs:
        rt.write_csv(out / 'paired_deltas.csv', pairs)
    rt.write_csv(out / 'weight_summary.csv', aggregate(rows, ('method', 'score')))
    rt.write_csv(out / 'teacher_summary.csv', aggregate(rows, ('teacher_seed', 'method', 'score')))
    if mode == 'full':
        combined = combined_rows(rows)
        rt.write_csv(out / 'all_folds_raw.csv', combined)
        rt.write_csv(out / 'summary_by_scope.csv', aggregate(combined, ('scope', 'method', 'score')))
        rt.write_csv(out / 'all_folds_descriptive.csv', aggregate(combined, ('method', 'score')))
    rt.write_json(out / 'decision.json', dict(stage='additional_development_weight_confirmation', mode=mode,
        automatically_promoted=False, final_test_read=False, v24_read=False, backbone_trained=False,
        next_step='MANUAL_REVIEW_DETECTION_ID_AND_TAIL_TRADEOFF_BEFORE_FREEZE',
        limitations=['Candidates selected after discovery weight sweep; not an untouched confirmation.',
            'Default fold4/5 results were already inspected before this protocol.',
            'Shared ID and overlapping auxiliary pools; cells are dependent.',
            'No automatic best-weight selection, no early stopping, no final-data access.']))
    lines = ['# 两个候选权重的扩展开发复核', '', f'模式：{mode}；配置：{configuration(mode)}。',
        '历史8轮Teacher，等权12层，阶段B固定50轮；技术smoke例外，不能作性能比较。',
        'fold4/5的默认结果已经读过，本批不是新盲测；两候选由原三fold权重扫描选出。', '',
        '|方法|FAR↓|AUROC↑|ID FPR@OOD95↓|K+1 F1↑|ID接受|尾类接受|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate(rows, ('method', 'score')):
        lines.append('|'+r['method']+'|'+ '|'.join(f"{100*r[k+'_mean']:.4f}%" for k in
            ('macro_far', 'macro_auroc', 'fpr_id_at_ood95', 'macro_f1_k1', 'id_acceptance', 'tail_acceptance'))+'|')
    lines += ['', '逐seed/fold：summary.csv；候选减原默认：paired_deltas.csv；逐类风险：per_class_risk.csv。',
        '固定工作点：operating_curves.csv；logit机制：logit_mechanisms.csv；历史中心回放须误差<=1e-9。',
        '完整模式分开汇总原三折发现结果和新增两折复核；五折平均仅描述，不是独立十次训练。',
        '手工审阅FAR、匹配ID95 FAR、AUROC/FPR以及ID/尾类正确接受代价；不自动取最优。',
        '即便平均改善也需公开失败fold和类别；负结果不触发新权重搜索。正式评价、数据/许可审核和最终案例仍另行安排。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args):
    import torch
    import numpy as np
    rt = runtime()  # Set up all original project imports before using historical helpers.
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.device == 'cpu' and args.mode not in ('check', 'smoke'):
        raise RuntimeError('Full training/strict full replay requires CUDA')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = rt.Progress(ROOT / 'preflight')
        with progress.heartbeat('verify_pinned_two_completed_development_batches'):
            references = verify_parents()
            inputs = rt.BaselineInputs()
            references.update(inputs.origin_hashes)
        if args.mode == 'check':
            inputs.verify_unchanged()
            progress.update('checked', status='complete', planned=configuration('full'),
                            final_test_read=False, v24_read=False)
            print('CHECK OK: 8 new heads + 4 center replays; historical 8-epoch Teachers; final roles CLOSED', flush=True)
            return
        if shutil.disk_usage(PROJECT).free < 1_000_000_000:
            raise RuntimeError('Need >=1 GB free; no historical data will be deleted')
        cfg = configuration(args.mode)
        args.epochs, args.batch_size = cfg['epochs'], cfg['batch_size']
        sources = snapshot_sources(inputs, rt)
        for path in (*HERE.glob('*.py'), HERE / 'SPEC.md', PROJECT / 'scripts/run_weight_confirmation.sh'):
            sources[str(path.relative_to(PROJECT))] = sha(path)
        protocol = dict(version='weight-confirmation-v1', date='2026-11-17', mode=args.mode,
            configuration=cfg, arms=[asdict(a) for a in ARMS], head_seed=HEAD_SEED,
            lora_budget='historical 8-epoch Teachers, not fresh Stage-A-budget models',
            lr=.001, weight_decay=.01, threshold='own dev_threshold ID-only linear .05 score quantile',
            candidate_selection='after original-three-fold weight sweep; default extra-fold scores already seen',
            automatic_promotion=False, final_test_read=False, v24_read=False, backbone_trained=False,
            source_hashes=sources, reference_hashes=references,
            torch_version=str(torch.__version__), numpy_version=np.__version__, device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None)
        prefix = '' if args.mode == 'full' else args.mode + '_'
        out = ROOT / (prefix + digest(protocol)[:16]); out.mkdir(exist_ok=True)
        rt.freeze_json(out / 'protocol.json', protocol)
        rt.write_json(pointer(args.mode), dict(output=str(out), pid=os.getpid()))
        if (out / 'COMPLETE.json').exists():
            verify_output(out); print('ALREADY COMPLETE AND VERIFIED', out, flush=True); return
        progress = rt.Progress(out)
        table, mechanisms, risks, curves, job = [], [], [], [], 0
        try:
            for seed in cfg['seeds']:
                with progress.heartbeat('load_existing_development_features', teacher_seed=seed):
                    parents, views, banks, audit = rt.load_development(inputs, seed, args.mode == 'smoke', progress)
                rt.write_json(out / f'seed{seed}_cache_audit.json', audit)
                initial = inputs.by_seed[seed].base.ck['teacher_head']
                initial_hash = rt.tensor_digest(initial)
                teacher = rt.LinearTeacher(initial, args.device)
                for fold in FOLDS:
                    data, arrays, rows, audit = prepare_extra(rt, inputs, seed, parents, banks, fold)
                    guard_data(data, arrays, fold)
                    folder = out / f'seed{seed}' / fold
                    rt.write_json(folder / 'data_audit.json', audit)
                    predictions = {r: rt.logits(teacher, arrays[r]['features'], args.device).argmax(1) for r in EVAL_ROLES}
                    training = view(rt, data, banks, views, 'equal')
                    evaluation = view(rt, arrays, banks, views, 'equal')
                    ckpath, old_metrics = center_files(seed, fold)
                    center = rt.load_torch(ckpath)
                    validate_center(center, seed, fold, initial_hash, digest(read_json(CLOSURE / 'protocol.json')))
                    if args.mode != 'smoke':
                        from common import load_npz
                        from p2_inputs import check_paired_roles
                        check_paired_roles(arrays, load_npz(ckpath.parent / 'dev_scores.npz'))
                        if read_json(ckpath.parent.parent / 'data_audit.json') != audit:
                            raise RuntimeError('Additional-fold data audit changed')
                    expected = None if args.mode == 'smoke' else center['history']
                    for arm in ((CENTER,) if args.mode == 'replay' else ARMS):
                        target = folder / arm.name
                        if arm.name == CENTER.name:
                            head = rt.LinearHead(768, 36).to(args.device)
                            head.load_state_dict(center['state']); head.eval()
                            origin = 'old_center_on_technical_subset' if args.mode == 'smoke' else 'strict_historical_center_replay'
                        else:
                            tensors = (torch.as_tensor(training['train_id']['features'], device=args.device),
                                torch.as_tensor(training['train_id']['labels'], dtype=torch.long, device=args.device),
                                torch.as_tensor(training['train_aux']['features'], device=args.device),
                                rt.sqrt_inverse_weights(training['train_id']['labels'], 36, args.device),
                                training['train_aux']['names'])
                            identity = dict(run_hash=digest(protocol), teacher_seed=seed, fold=fold,
                                method=arm.name, family='ovr', feature_route='equal', absolute_weight=arm.absolute,
                                uniform_weight=arm.uniform, initial_sha256=initial_hash, head_seed=HEAD_SEED,
                                batch_size=args.batch_size, epochs=args.epochs)
                            head, history = train_head(rt, arm, tensors, initial, target, identity,
                                expected, args, progress, job, cfg['new_heads'])
                            job += 1
                            if expected is None:
                                expected = history
                            del tensors
                            origin = 'technical_smoke_only' if args.mode == 'smoke' else 'new_matched_50epoch_weight_head'
                        with progress.heartbeat('evaluate_development_ID_and_heldout_auxiliary',
                                                teacher_seed=seed, fold=fold, method=arm.name):
                            ms = evaluate(rt, head, evaluation, arrays, rows, predictions, inputs,
                                          arm, target, seed, fold, origin)
                            diag, packed = head_diagnostics(rt, head, training, evaluation, arrays,
                                                           seed, fold, arm, target)
                        mechanisms.extend(diag)
                        m = ms['ovr']
                        if arm.name == CENTER.name and args.mode != 'smoke':
                            old = read_json(old_metrics)
                            deltas = center_parity(m, old)
                            rt.write_json(target / 'replay_audit.json', dict(checkpoint=str(ckpath),
                                sha256=sha(ckpath), tolerance=1e-9, deltas=deltas))
                            print('CENTER REPLAY PASS', seed, fold, flush=True)
                        table.append(row(seed, fold, arm, 'ovr', m, origin, 50 if arm.name == CENTER.name else args.epochs))
                        scores = {r: packed[r + '_ovr_scores'] for r in EVAL_ROLES}
                        export_risk_and_curves(rt, m, scores, predictions, arrays, inputs,
                            dict(teacher_seed=seed, fold=fold, method=arm.name, score='ovr'), risks, curves)
                        rt.write_csv(out / 'summary.csv', table)
                        del head, packed
                    del data, arrays, training, evaluation, center
                del teacher, parents, views, banks
                if args.device == 'cuda':
                    torch.cuda.empty_cache()
            validate_rows(table, args.mode)
            if job != cfg['new_heads']:
                raise RuntimeError('Incomplete new training matrix')
            render(rt, out, table, mechanisms, risks, curves, args.mode)
            with progress.heartbeat('verify_readonly_sources_and_parent_inputs'):
                inputs.verify_unchanged()
                for path, expected_hash in references.items():
                    if sha(path) != expected_hash:
                        raise RuntimeError('Pinned parent changed: ' + path)
                for rel, expected_hash in sources.items():
                    if sha(inside(PROJECT, rel)) != expected_hash:
                        raise RuntimeError('Frozen source changed: ' + rel)
            artifacts = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
                if p.is_file() and not p.name.endswith('.partial')
                and p.name not in ('progress.json', 'FAILED.json', 'COMPLETE.json')}
            progress.update('complete', status='complete', percent=100., new_heads=job,
                            rows=len(table), final_test_read=False, v24_read=False)
            rt.write_json(out / 'COMPLETE.json', dict(status='weight_confirmation_complete', mode=args.mode,
                protocol_sha256=sha(out / 'protocol.json'), rows=len(table), new_heads=job,
                final_test_read=False, v24_read=False, backbone_trained=False, artifacts=artifacts))
            verify_output(out)
            print('COMPLETE AND VERIFIED', out, flush=True)
        except BaseException as exc:
            rt.write_json(out / 'FAILED.json', dict(error=repr(exc), resumable=True,
                final_test_read=False, v24_read=False, backbone_trained=False)); raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    for name in ('check-only', 'smoke', 'replay-only', 'status', 'verify'):
        group.add_argument('--' + name, action='store_true')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = p.parse_args()
    if args.status or args.verify:
        found = False
        for mode in ('full', 'replay', 'smoke'):
            if not pointer(mode).exists():
                continue
            found = True; out = latest(mode)
            if args.verify:
                verify_output(out); print('VERIFIED', mode, out); return
            print(mode, out, flush=True)
            for name in ('progress.json', 'COMPLETE.json', 'FAILED.json'):
                if (out / name).exists():
                    record = read_json(out / name)
                    print(name, {k: v for k, v in record.items() if k != 'artifacts'}, flush=True)
        if not found:
            print('No full/smoke/replay run yet; preflight alone is not training.', flush=True)
            if args.verify:
                raise RuntimeError('No result to verify')
        return
    args.mode = 'check' if args.check_only else 'smoke' if args.smoke else 'replay' if args.replay_only else 'full'
    run(args)


if __name__ == '__main__':
    main()
