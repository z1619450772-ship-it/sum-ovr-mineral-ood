#!/usr/bin/env python3
"""Matched 8/16-epoch Stage A, followed only by four fixed development controls."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import fcntl
import json
import os
import shutil
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
from stagea_spec import (PROJECT, HERE, ROOT, ARMS, ROLES, HEAD_SEED, METRICS,
    EVAL_ROLES, setup, inside, digest, sha, read_json, guard_roles, verify_output)
from weight_runtime import runtime
from weight_runner import train_head, evaluate, aggregate, snapshot_sources
from stagea_train import build_models, train_teacher, CheckedImages, guard_rows
from stagea_cache import selected_rows, extract


def pointer(mode):
    return ROOT / ('LATEST_SMOKE.json' if mode == 'smoke' else 'LATEST_RUN.json')


def latest(mode):
    return inside(ROOT, Path(read_json(pointer(mode))['output']).name)


def image_inventory(rows):
    records = []
    for role in ROLES:
        guard_rows(rows[role], (role,))
        for r in rows[role]:
            st = (PROJECT.parent / 'dataset_v23' / r['relative_path']).stat()
            if st.st_size != r['bytes']:
                raise RuntimeError('Manifest image size changed: ' + r['relative_path'])
            records.append((role, r['relative_path'], st.st_size, st.st_mtime_ns))
    return digest(records)


def prepare_fold(inputs, parents, banks, fold):
    import numpy as np
    from p2_inputs import prepare
    base = inputs.by_seed[2027].base
    fit = {r['relative_path']: bool(v) for r, v in zip(base.rows['calibration_id'], base.cal_fit)}
    split = SimpleNamespace(base=SimpleNamespace(rows=base.rows,
        cal_fit=np.array([fit[str(p)] for p in parents['calibration_id']['paths']])))
    return prepare(split, parents, banks, inputs.heldouts[int(fold[-1]) - 1], False)


def paired_audit(records):
    from weight_method import check_history
    by_seed = {}
    for seed in sorted({r['seed'] for r in records}):
        a, b = [next(r for r in records if r['seed'] == seed and r['budget'] == budget) for budget in (8, 16)]
        if a['initialization'] != b['initialization']:
            raise RuntimeError('Budget arms did not share the same initializer')
        for left, right in zip(a['history'], b['history']):
            for key in ('id_order_sha256', 'augmentation_epoch_seed', 'attempted_steps'):
                if left[key] != right[key]:
                    raise RuntimeError('Budget arms did not share epoch data/augmentation seeds')
        by_seed[str(seed)] = dict(initialization_identical=True, shared_prefix_epochs=len(a['history']),
            data_orders_and_augmentation_seeds_identical=True,
            warning='Different cosine horizons intentionally use different LR after warmup; not the same optimization trajectory')
    return by_seed


def render(rt, out, teacher_rows, table, histories, mode):
    rt.write_csv(out / 'stageA_summary.csv', teacher_rows)
    rt.write_csv(out / 'stageB_summary.csv', table)
    rt.write_csv(out / 'summary_by_budget.csv', aggregate(table, ('stageA_budget', 'method', 'score')))
    rt.write_csv(out / 'summary_by_teacher.csv', aggregate(table, ('teacher_seed', 'stageA_budget', 'method', 'score')))
    lookup = {(r['teacher_seed'], r['fold'], r['method'], r['score'], r['stageA_budget']): r for r in table}
    deltas = []
    for r in table:
        if r['stageA_budget'] != 16:
            continue
        ref = lookup[(r['teacher_seed'], r['fold'], r['method'], r['score'], 8)]
        deltas.append(dict(teacher_seed=r['teacher_seed'], fold=r['fold'], method=r['method'], score=r['score'],
            **{k + '_delta_16_minus_8': r[k] - ref[k] for k in METRICS}))
    rt.write_csv(out / 'paired_budget_deltas.csv', deltas)
    rt.write_json(out / 'pairing_audit.json', paired_audit(histories))
    rt.write_json(out / 'decision.json', dict(mode=mode, next_step='MANUAL_REVIEW_STAGE_A_BUDGET_BEFORE_76_HEAD_BATCH',
        automatically_promoted=False, full_downstream_batch_launched=False,
        final_test_read=False, v24_read=False, base_weights_trained=False,
        caveats=['Paired fresh 8 and 16 epoch runs, not byte-identical replay of historical 8 epochs.',
            'Epoch-level reproducible loader replaces old persistent-worker augmentation streams.',
            'Budget includes the corresponding cosine LR horizon; not an isolated epoch-count-only effect.',
            'ID-selected calibration is reused in development; not a new blind validation.',
            'Shared-ID folds are dependent; ID improvement does not guarantee OOD improvement.']))
    lines = ['# 阶段A训练预算验证', '', f'模式：{mode}。历史8轮仅参考；主比较是本批配对的新8轮与新16轮。',
        '每个Teacher只按Calibration-ID宏准确率选检查点；阶段B统一50轮，未根据OOD挑epoch。', '',
        '|seed|预算标签|实际训练轮数|选中轮|ID验证macro accuracy|ID验证accuracy|',
        '|---:|---:|---:|---:|---:|---:|']
    for r in teacher_rows:
        lines.append(f"|{r['teacher_seed']}|{r['stageA_budget']}|{r['actual_epochs']}|{r['selected_epoch']}|{r['validation_macro_accuracy']:.4f}|{r['validation_accuracy']:.4f}|")
    lines += ['', '|A预算|方法|分数|FAR↓|AUROC↑|K+1 F1↑|ID接受|尾类接受|',
        '|---:|---|---|---:|---:|---:|---:|---:|']
    for r in aggregate(table, ('stageA_budget', 'method', 'score')):
        lines.append(f"|{r['stageA_budget']}|{r['method']}|{r['score']}|{r['macro_far_mean']:.4f}|{r['macro_auroc_mean']:.4f}|"
            f"{r['macro_f1_k1_mean']:.4f}|{r['id_acceptance_mean']:.4f}|{r['tail_acceptance_mean']:.4f}|")
    lines += ['', '根据paired_budget_deltas.csv逐seed/fold审阅，不只看平均或最佳seed。',
        '若16轮无稳定收益，可保留8轮；若只改善分类而损害拒识，报告权衡；若共同改善，再决定是否迁移下游协议。',
        '程序不自动选预算，不改旧模型、不启动76头，不进入正式评价。',
        'smoke中8/16只是条件标签，实际为2/3轮、2轮小头，不能作论文预算结论。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(args):
    import numpy as np
    import torch
    from dataclasses import asdict
    rt = runtime()  # Initializes the original project paths before any common imports.
    from common import load_npz
    from run_ovr_formal import training_transform
    from mineral_ftof.models import sqrt_inverse_weights
    from closure_runner import view
    if args.mode != 'check' and (args.device != 'cuda' or not torch.cuda.is_available()):
        raise RuntimeError('Real DINOv2 smoke/full runs require CUDA; test/check can use CPU')
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = rt.Progress(ROOT / 'preflight')
        with progress.heartbeat('preflight_stageA_budget_no_final_data'):
            inputs = rt.BaselineInputs()
            expected = inputs.by_seed[2027].old_image_hashes()
            rows, hashes = selected_rows(inputs, expected, args.mode == 'smoke')
            inventory = image_inventory(rows)
            references = dict(inputs.origin_hashes)
            references[str(PROJECT / 'weights/dinov2_vitb14_pretrain.pth')] = sha(PROJECT / 'weights/dinov2_vitb14_pretrain.pth')
        if args.mode == 'check':
            inputs.verify_unchanged()
            print('CHECK OK: paired Stage A 8/16 x two seeds; 4 Teachers + 48 heads; final roles CLOSED', flush=True)
            progress.update('checked', status='complete'); return
        cfg = setup(args.mode)
        args.teacher_batch, args.head_batch, args.head_epochs = cfg['teacher_batch'], cfg['head_batch'], cfg['head_epochs']
        args.teacher_jobs = len(cfg['seeds']) * len(cfg['budgets'])
        if shutil.disk_usage(PROJECT).free < (1_000_000_000 if args.mode == 'smoke' else 6_000_000_000):
            raise RuntimeError('Need >=6 GB free for full compact budget caches; no historical files will be deleted')
        sources = snapshot_sources(inputs, rt)
        paths = [*HERE.glob('*.py'), HERE / 'SPEC.md', PROJECT / 'scripts/run_stagea_budget.sh']
        paths += [PROJECT / p for p in ('scripts/run_pilot.py', 'scripts/run_ovr_formal.py',
            'src/mineral_ftof/lora.py', 'src/mineral_ftof/models.py', 'src/mineral_ftof/data.py')]
        sources.update({str(p.relative_to(PROJECT)): sha(p) for p in paths})
        protocol = dict(version='stagea-budget-v1', date='2026-11-16', mode=args.mode,
            configuration=cfg, head_seed=HEAD_SEED, arms=[asdict(a) for a in ARMS], workers=args.workers,
            extract_batch=args.extract_batch, image_inventory=inventory, source_hashes=sources,
            reference_hashes=references, stageA_lora_lr=2e-4, stageA_teacher_lr=.001,
            weight_decay=.01, stageA_warmup_epochs=1, stageA_clip=1.,
            checkpoint_selection='Calibration-ID macro accuracy only; earliest exact tie',
            paired_stream='epoch-seeded order and worker augmentation; no persistent workers',
            final_test_read=False, v24_read=False, base_weights_trained=False,
            lora_trained=True, teacher_trained=True, automatic_downstream_promotion=False,
            torch_version=str(torch.__version__), numpy_version=np.__version__,
            gpu=torch.cuda.get_device_name(0))
        # Freeze JSON-native lists/string keys, so a resumed protocol compares equal.
        protocol = json.loads(json.dumps(protocol, sort_keys=True))
        prefix = 'smoke_' if args.mode == 'smoke' else ''
        out = ROOT / (prefix + digest(protocol)[:16]); out.mkdir(exist_ok=True)
        rt.freeze_json(out / 'protocol.json', protocol)
        rt.write_json(pointer(args.mode), dict(output=str(out), pid=os.getpid()))
        if (out / 'COMPLETE.json').exists():
            verify_output(out); print('ALREADY COMPLETE AND VERIFIED', out, flush=True); return
        progress = rt.Progress(out)
        teacher_rows, table, histories, head_job = [], [], [], 0
        total_heads = args.teacher_jobs * len(cfg['folds']) * len(ARMS)
        args.teacher_job = 0
        try:
            for seed in cfg['seeds']:
                initializer = None
                for budget in cfg['budgets']:
                    args.teacher_job += 1
                    args.teacher_epochs = cfg['actual_epochs'][budget]
                    folder = out / f'seed{seed}/budget{budget}'
                    with progress.heartbeat('build_pretrained_DINO_and_paired_LoRA_initializer', teacher_seed=seed, budget=budget):
                        model, teacher_head, transform, initial = build_models(seed, args.device, len(inputs.classes))
                    if initializer is not None and initial != initializer:
                        raise RuntimeError('Fresh 8/16 initializers differ')
                    initializer = initial
                    identity = dict(protocol_hash=digest(protocol), teacher_seed=seed, budget=budget,
                        actual_epochs=args.teacher_epochs, initialization=initial, classes=inputs.classes)
                    teacher_path = folder / 'teacher_complete.pt'
                    if teacher_path.exists():
                        ck = rt.load_torch(teacher_path)
                        if ck['identity'] != identity:
                            raise RuntimeError('Completed Teacher identity changed')
                        from mineral_ftof.lora import load_trainable_state_dict
                        load_trainable_state_dict(model, ck['backbone_trainable']); teacher_head.load_state_dict(ck['teacher_head'])
                        print('REUSE completed NEW budget Teacher', seed, budget, flush=True)
                    else:
                        train_ds = CheckedImages(rows['train_id'], training_transform(), hashes['train_id'], ('train_id',))
                        val_ds = CheckedImages(rows['calibration_id'], transform, hashes['calibration_id'], ('calibration_id',))
                        weights = sqrt_inverse_weights(np.array([r['label_idx'] for r in inputs.by_seed[seed].base.rows['train_id']]),
                            len(inputs.classes), args.device)
                        ck = train_teacher(rt, model, teacher_head, train_ds, val_ds, weights,
                            len(inputs.classes), seed, budget, folder, identity, args, progress)
                        del train_ds, val_ds, weights
                    histories.append(dict(seed=seed, budget=budget, initialization=initial, history=ck['history']))
                    teacher_rows.append(dict(teacher_seed=seed, stageA_budget=budget,
                        actual_epochs=args.teacher_epochs, selected_epoch=ck['selected_epoch'],
                        validation_macro_accuracy=ck['validation']['macro_accuracy'],
                        validation_accuracy=ck['validation']['accuracy'], validation_loss=ck['validation']['loss']))
                    rt.write_csv(out / 'stageA_summary.csv', teacher_rows)
                    cache_identity = dict(protocol_hash=digest(protocol), teacher_seed=seed, budget=budget,
                        teacher_sha256=sha(teacher_path))
                    with progress.heartbeat('new_budget_feature_extraction', teacher_seed=seed, budget=budget):
                        parents, views, banks = extract(rt, model, transform, rows, hashes,
                            folder / 'cache', cache_identity, args, progress)
                    del model, teacher_head; torch.cuda.empty_cache()
                    teacher = rt.LinearTeacher(ck['teacher_head'], args.device)
                    for fold in cfg['folds']:
                        data, arrays, evrows, audit = prepare_fold(inputs, parents, banks, fold)
                        guard_roles(data, arrays); rt.write_json(folder / fold / 'data_audit.json', audit)
                        prediction = {r: rt.logits(teacher, arrays[r]['features'], args.device).argmax(1) for r in EVAL_ROLES}
                        equal_train, equal_eval = view(rt, data, banks, views, 'equal'), view(rt, arrays, banks, views, 'equal')
                        expected_history = None
                        for arm in ARMS:
                            training, evaluation = (equal_train, equal_eval) if arm.route == 'equal' else (data, arrays)
                            target = folder / fold / arm.name
                            tensors = (torch.as_tensor(training['train_id']['features'], device=args.device),
                                torch.as_tensor(training['train_id']['labels'], dtype=torch.long, device=args.device),
                                torch.as_tensor(training['train_aux']['features'], device=args.device),
                                rt.sqrt_inverse_weights(training['train_id']['labels'], len(inputs.classes), args.device),
                                training['train_aux']['names'])
                            head_identity = dict(run_hash=digest(protocol), teacher_seed=seed, fold=fold,
                                stageA_budget=budget, teacher_sha256=sha(teacher_path), method=arm.name,
                                family=arm.family, feature_route=arm.route, absolute_weight=arm.absolute,
                                uniform_weight=arm.uniform, head_seed=HEAD_SEED, batch_size=args.head_batch,
                                epochs=args.head_epochs, initial_sha256=rt.tensor_digest(ck['teacher_head']))
                            hargs = SimpleNamespace(device=args.device, epochs=args.head_epochs, batch_size=args.head_batch)
                            print(f'[StageB] Teacher budget={budget}, seed={seed}, {fold}, {arm.name}', flush=True)
                            head, history = train_head(rt, arm, tensors, ck['teacher_head'], target, head_identity,
                                expected_history, hargs, progress, head_job, total_heads)
                            head_job += 1
                            if expected_history is None:
                                expected_history = history
                            ms = evaluate(rt, head, evaluation, arrays, evrows, prediction, inputs,
                                arm, target, seed, fold, 'new_matched_stageA_budget_development')
                            for score, m in ms.items():
                                table.append(dict(teacher_seed=seed, head_seed=HEAD_SEED, stageA_budget=budget,
                                    stageA_selected_epoch=ck['selected_epoch'], fold=fold, method=arm.name,
                                    score=score, head_epochs=args.head_epochs,
                                    **{k: float(m[k]) for k in METRICS if k != 'tail_acceptance'},
                                    tail_acceptance=float(m['id_groups_macro']['tail']['acceptance'])))
                            rt.write_csv(out / 'stageB_summary.csv', table)
                            del head, tensors
                        del data, arrays, equal_train, equal_eval
                    del teacher, parents, views, banks, ck; torch.cuda.empty_cache()
            expected_rows = args.teacher_jobs * len(cfg['folds']) * sum(len(a.scores) for a in ARMS)
            if head_job != total_heads or len(table) != expected_rows:
                raise RuntimeError('Incomplete Stage-A budget matrix')
            render(rt, out, teacher_rows, table, histories, args.mode)
            historical = []
            for seed in cfg['seeds']:
                old = inputs.by_seed[seed].base.ck
                best = old['teacher_best_epoch']; h = old['teacher_history'][best - 1]
                historical.append(dict(teacher_seed=seed, recorded_epochs=8, selected_epoch=best,
                    validation_macro_accuracy=h['validation']['macro_accuracy'],
                    scope='historical 8 epochs; reference only, not the matched epoch/augmentation stream'))
            rt.write_csv(out / 'historical_stageA_reference.csv', historical)
            with progress.heartbeat('verify_stageA_budget_sources_and_inputs'):
                inputs.verify_unchanged()
                if image_inventory(rows) != inventory:
                    raise RuntimeError('Image inventory changed during budget experiment')
                for rel, expected_sha in sources.items():
                    if sha(inside(PROJECT, rel)) != expected_sha:
                        raise RuntimeError('Run source changed: ' + rel)
                for path, expected_sha in references.items():
                    if sha(path) != expected_sha:
                        raise RuntimeError('Reference changed: ' + path)
            artifacts = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
                if p.is_file() and not p.name.endswith('.partial')
                and p.name not in ('progress.json', 'COMPLETE.json', 'FAILED.json')}
            progress.update('complete', status='complete', teacher_models=args.teacher_jobs,
                head_models=head_job, rows=len(table), final_test_read=False, v24_read=False)
            rt.write_json(out / 'COMPLETE.json', dict(status='stagea_budget_complete', mode=args.mode,
                teacher_models=args.teacher_jobs, head_models=head_job, rows=len(table),
                protocol_sha256=sha(out / 'protocol.json'), artifacts=artifacts,
                final_test_read=False, v24_read=False, base_weights_trained=False,
                lora_trained=True, teacher_trained=True, automatic_downstream_promotion=False))
            verify_output(out); print('COMPLETE AND VERIFIED', out, flush=True)
        except BaseException as exc:
            rt.write_json(out / 'FAILED.json', dict(error=repr(exc), resumable=True,
                final_test_read=False, v24_read=False, base_weights_trained=False)); raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    for name in ('check-only', 'smoke', 'status', 'verify'):
        group.add_argument('--' + name, action='store_true')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--extract-batch', type=int, default=64)
    args = p.parse_args()
    if args.workers < 0 or args.extract_batch < 1:
        p.error('workers >=0 and extract-batch >=1 required')
    if args.status or args.verify:
        modes = [m for m in ('full', 'smoke') if pointer(m).exists()]
        if not modes:
            print('No Stage-A budget run yet.', flush=True); return
        if args.verify:
            out = latest(modes[0]); print('VERIFIED', out, verify_output(out)['mode'], flush=True); return
        for mode in modes:
            out = latest(mode); print(mode, out, flush=True)
            for name in ('progress.json', 'COMPLETE.json', 'FAILED.json'):
                if (out / name).exists():
                    print(name, {k: v for k, v in read_json(out / name).items() if k != 'artifacts'}, flush=True)
        return
    args.mode = 'check' if args.check_only else 'smoke' if args.smoke else 'full'
    run(args)


if __name__ == '__main__':
    main()
