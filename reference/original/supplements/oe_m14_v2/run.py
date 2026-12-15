#!/usr/bin/env python
"""Bounded, retrospective OE and revised mineral-domain comparisons; no backbone training."""
from __future__ import annotations

import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import scipy
import sklearn
from sklearn.metrics import f1_score
import torch
import torchvision

from mineral_ftof.submission_eval import evaluate, paired_group_far_ci
from common import (PROJECT, HERE, PARENT, SEEDS, HEADS, TEST_ROLES, ROLES, Inputs,
                    Progress, read_json, write_json, freeze_json, sha, digest,
                    load_npz, save_npz, row_arrays, require_frozen)
from oe import train_seed, threshold_seed, score_role
from domain import GRID, LAYER, Extractor, train_domain, threshold_domain, score_domain


def make_protocol(inputs, args):
    return {'version': 'oe-m14-supplement-v2', 'seeds': list(SEEDS),
        'evidence': 'retrospective supplementary comparison on previously observed v23/v24; NOT new blind testing',
        'parent_protocol_sha256': sha(PARENT / 'protocol.json'),
        'source_hashes': {str(p.relative_to(PROJECT)): sha(p) for p in sorted(HERE.glob('*.py'))},
        'locked_parent_sources': inputs.parent['source_hashes'],
        'manifest_hashes': inputs.parent['data_audit']['manifest_hashes'],
        'input_hashes': inputs.input_hashes, 'classes': inputs.classes,
        'train_counts': inputs.train_counts,
        'oe': {'heads': [list(x) for x in HEADS], 'epochs': 25, 'steps': 8875,
               'batch_size': 256, 'lr': .001, 'weight_decay': .01, 'optimizer': 'AdamW',
               'id_weight': 'sqrt inverse frequency', 'aux_sampling': 'class-balanced replacement',
               'head_selection': 'last epoch, no test selection', 'primary': 'oe_050_msp_fixed',
               'secondary': 'all other weights, Energy scores and native classifier',
               'teacher_and_backbone': 'frozen', 'init': 'copy corresponding Teacher'},
        'm14': {'layer': LAYER, 'aggregation': 'mean(abs(raw conv))', 'nu_gamma_grid': [list(x) for x in GRID],
                'formula': {'gamma': 2048., 'nu': .5, 'standardize': False},
                'dev_fit_n': 7200, 'final_fit_n': 17753, 'aux_dev_n': 2000,
                'selection': 'Calibration-ID vs Train-OOD macro AUROC; ties<=1e-12: lower nu then gamma',
                'native': 'decision_function>0', 'resnet_training_seeds': [2026],
                'adaptation': 'not exact author-code reproduction; kernel/nu/scaler/framework assumptions disclosed'},
        'threshold': 'per-score 95% empirical Threshold-ID coverage, actual acceptance reported',
        'test_access': 'all 8 heads and 2 SVMs plus all thresholds frozen before test arrays/images',
        'bootstrap': args.bootstrap, 'batch_size': args.batch_size, 'workers': args.workers,
        'versions': {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                     'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
        'threads': torch.get_num_threads(),
        'limitations': ['two previously trained DINO seeds, not new full-model repeats',
                       'single ResNet seed; cross-backbone/system comparison',
                       'known test-set exposure history; no guarantee of superiority',
                       'sigmoid not calibrated probability; case evidence is not causal attribution',
                       'formula version may be numerically degenerate; never sole domain control']}


def lock_all(root, token):
    files = [root / 'protocol.json', root / 'm14/selection.json']
    for seed in SEEDS:
        out = root / f'seed{seed}'
        files += [out / 'thresholds.json', out / 'threshold_scores.npz']
        files += [out / f'{name}.pt' for name, _ in HEADS]
    files += [root / 'm14' / name for name in ('m14_formula.npz', 'm14_dev.npz', 'thresholds.json', 'threshold_scores.npz')]
    gate = root / 'FROZEN_BEFORE_TEST.json'
    freeze_json(gate, {'state': 'all_models_and_thresholds_frozen', 'token': token,
                       'artifacts': {str(p.relative_to(root)): sha(p) for p in files}})
    require_frozen(gate)
    return gate


def metric_pack(scores, prediction, arrays, inputs, threshold, role):
    result = evaluate(scores, prediction, arrays, inputs.classes, inputs.train_counts, threshold, role)
    ai, ao = scores['test_id'] >= threshold, scores[role] >= threshold
    result['binary_f1_ood_positive'] = float(f1_score(
        np.r_[np.zeros(len(ai), dtype=int), np.ones(len(ao), dtype=int)],
        np.r_[~ai, ~ao].astype(int), zero_division=0))
    for group, values in result['id_groups_macro'].items():
        result[f'{group}_macro_acceptance'] = values['acceptance']
    return result


def result_complete(out, token):
    path = out / 'COMPLETE.json'
    if not path.exists():
        return False
    done = read_json(path)
    if done['token'] != token or done['metrics_sha256'] != sha(out / 'metrics.json'):
        raise RuntimeError('Supplement result completion hash mismatch')
    for name, expected in done['score_files'].items():
        if sha(out / name) != expected:
            raise RuntimeError('Supplement saved score changed')
    return True


def evaluate_seed(inputs, root, token, seed, device, progress, gate, bootstrap):
    require_frozen(gate)
    out = root / f'seed{seed}'
    if result_complete(out, token):
        progress.update('oe_evaluation_reuse', seed=seed)
        return
    th = read_json(out / 'thresholds.json')
    arrays, raw = {}, {}
    for role in ROLES:
        path = out / f'scores_{role}.npz'
        if role == 'threshold_id':
            values = load_npz(out / 'threshold_scores.npz', th['threshold_scores_sha256'])
        elif path.exists():
            values = load_npz(path)
        else:
            progress.update('oe_test_scoring', seed=seed, role=role)
            meta, values = score_role(inputs, root, seed, role, device, gate)
            values = {**meta, **values}
            save_npz(path, values)
        expected = row_arrays(inputs.rows[role])
        if any(not np.array_equal(values[k], v) for k, v in expected.items()):
            raise RuntimeError('Saved OE scores have wrong sample order')
        arrays[role] = expected
        raw[role] = values
    methods = {n: (n, 'teacher_prediction', 'fixed_teacher', t) for n, t in th['thresholds'].items()
               if n in ('energy', 'sum_ovr', 'hard_020')}
    for name, _ in HEADS:
        for score in ('msp', 'energy'):
            source = f'{name}_{score}'
            for classifier, pred in [('fixed', 'teacher_prediction'), ('native', name + '_prediction')]:
                methods[source + '_' + classifier] = (source, pred, classifier, th['thresholds'][source])
    metrics = {}
    for version in ('v23', 'v24'):
        role = 'ood_' + version
        metrics[version] = {}
        for i, (method, (score, pred, classifier, cut)) in enumerate(methods.items(), 1):
            progress.update('oe_metrics', seed=seed, dataset=version, method=method, index=i, methods=len(methods))
            values = metric_pack({r: raw[r][score] for r in ROLES},
                                 {r: raw[r][pred] for r in ROLES}, arrays, inputs, cut, role)
            values['classifier_source'] = classifier
            metrics[version][method] = values
    # Original results are opened only now, after the global test gate.
    old_home = PARENT / f'seed{seed}'
    if sha(old_home / 'metrics.json') != read_json(old_home / 'COMPLETE.json')['metrics_sha256']:
        raise RuntimeError('Original metrics checksum failed')
    old = read_json(old_home / 'metrics.json')['metrics']
    replay_error = 0.
    for version in ('v23', 'v24'):
        for method in ('energy', 'sum_ovr', 'hard_020'):
            for key in ('macro_far', 'macro_auroc', 'fpr_id_at_ood95', 'macro_f1_k1', 'oscr_v2'):
                replay_error = max(replay_error, abs(metrics[version][method][key] - old[version][method][key]))
    if replay_error > 1e-8:
        raise RuntimeError(f'Original result replay failed: {replay_error}')
    comparisons = {}
    for version in ('v23', 'v24'):
        role = 'ood_' + version
        with progress.heartbeat('paired_bootstrap', seed=seed, dataset=version, repeats=bootstrap):
            ci = paired_group_far_ci(raw[role]['oe_050_msp'] >= th['thresholds']['oe_050_msp'],
                raw[role]['sum_ovr'] >= th['thresholds']['sum_ovr'], arrays[role]['names'],
                np.array([r['source_group'] for r in inputs.rows[role]]), repeats=bootstrap)
        comparisons[version] = {'delta_macro_far_sum_minus_oe': -ci['delta_macro_far_reference_minus_candidate'],
                                'ci95': [-ci['ci95'][1], -ci['ci95'][0]],
                                'replicates': bootstrap, 'scope': ci['scope']}
    write_json(out / 'metrics.json', {'token': token, 'seed': seed, 'metrics': metrics,
                                     'primary_comparison': comparisons, 'original_replay_max_error': replay_error})
    freeze_json(out / 'COMPLETE.json', {'token': token, 'metrics_sha256': sha(out / 'metrics.json'),
        'score_files': {f'scores_{r}.npz': sha(out / f'scores_{r}.npz') for r in TEST_ROLES}})


def evaluate_domain(inputs, root, token, extractor, progress, gate):
    require_frozen(gate)
    out = root / 'm14'
    if result_complete(out, token):
        progress.update('m14_evaluation_reuse')
        return
    th = read_json(out / 'thresholds.json')
    arrays, raw = {}, {}
    for role in ROLES:
        path = out / f'scores_{role}.npz'
        if role == 'threshold_id':
            values = load_npz(out / 'threshold_scores.npz', th['threshold_scores_sha256'])
        elif path.exists():
            values = load_npz(path)
        else:
            data = extractor.get(role, inputs.rows[role], gate)
            scores = score_domain(data, root, progress)
            values = {**row_arrays(inputs.rows[role]), **scores, 'prediction': data['logits'].argmax(1)}
            save_npz(path, values)
            del data
        expected = row_arrays(inputs.rows[role])
        if any(not np.array_equal(values[k], v) for k, v in expected.items()):
            raise RuntimeError('Saved M14 scores have wrong sample order')
        arrays[role], raw[role] = expected, values
    methods = {n + '_protocol95': (n, t) for n, t in th['thresholds'].items()}
    # Positive-nextafter threshold implements the paper's strict >0 with evaluate's >= rule.
    methods.update({n + '_native0': (n, np.nextafter(0., np.inf)) for n in ('m14_formula', 'm14_dev')})
    metrics = {}
    for version in ('v23', 'v24'):
        role = 'ood_' + version
        metrics[version] = {}
        for name, (score, cut) in methods.items():
            progress.update('m14_metrics', dataset=version, method=name)
            m = metric_pack({r: raw[r][score] for r in ROLES}, {r: raw[r]['prediction'] for r in ROLES},
                            arrays, inputs, float(cut), role)
            m['classifier_source'] = 'resnet50_seed2026'
            m['detection_balanced_accuracy_micro'] = .5 * (m['id_acceptance'] + 1. - m['micro_far'])
            metrics[version][name] = m
    write_json(out / 'metrics.json', {'token': token, 'seed': 2026, 'metrics': metrics,
        'limitations': 'one ResNet seed; framework/scaler/nu/kernel interpretation adaptations; not exact original reproduction'})
    freeze_json(out / 'COMPLETE.json', {'token': token, 'metrics_sha256': sha(out / 'metrics.json'),
        'score_files': {f'scores_{r}.npz': sha(out / f'scores_{r}.npz') for r in TEST_ROLES}})


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, token):
    flat, per_class, results = [], [], []
    for family, folder in [('matched_dino', f'seed{s}') for s in SEEDS] + [('domain_resnet', 'm14')]:
        record = read_json(root / folder / 'metrics.json')
        results.append((family, record))
        for dataset, mm in record['metrics'].items():
            for method, m in mm.items():
                prefix = {'family': family, 'seed': record['seed'], 'dataset': dataset, 'method': method}
                flat.append({**prefix, **{k: v for k, v in m.items() if not isinstance(v, (list, dict))}})
                per_class.extend({**prefix, 'ood_class': c, **v} for c, v in m['per_ood'].items())
    write_csv(root / 'results_by_seed.csv', flat)
    write_csv(root / 'per_ood_class.csv', per_class)
    keys = ('macro_far', 'macro_auroc', 'fpr_id_at_ood95', 'macro_f1_k1', 'id_acceptance',
            'accepted_id_error', 'tail_macro_acceptance', 'oscr_v2', 'binary_f1_ood_positive')
    means = []
    group_keys = sorted(set((r['family'], r['dataset'], r['method']) for r in flat))
    for family, dataset, method in group_keys:
        rr = [r for r in flat if (r['family'], r['dataset'], r['method']) == (family, dataset, method)]
        out = {'family': family, 'dataset': dataset, 'method': method, 'n_training_seeds': len(rr)}
        for key in keys:
            values = [r[key] for r in rr if r[key] is not None]
            out[key + '_mean'] = float(np.mean(values)) if values else None
            out[key + '_sample_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        means.append(out)
    write_csv(root / 'comparison_summary.csv', means)
    write_json(root / 'aggregate.json', {'token': token, 'statistics': means,
        'paired_primary': {str(r['seed']): r['primary_comparison'] for fam, r in results if fam == 'matched_dino'}})
    lines = ['# OE/M14 补充对照结果', '',
        '回顾性补充；原主模型、数据和阈值未改。DINO为2个既有完整训练seed上的小头对照；ResNet仅1个seed。',
        'OE主对照预定为λ=0.5、MSP、固定Teacher。其他强度/分数和原生分类全部保留，不按测试择优。', '',
        '|组|集合|方法|训练seed数|macro FAR↓|macro AUROC↑|FPR ID@OOD95↓|K+1 F1↑|ID接受率|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    show = {'energy', 'hard_020', 'sum_ovr', 'ce_000_msp_fixed', 'oe_050_msp_fixed', 'oe_050_msp_native'}
    for r in means:
        if r['family'] == 'matched_dino' and r['method'] not in show:
            continue
        vals = '|'.join(f'{r[k+"_mean"]:.4f}' for k in ('macro_far', 'macro_auroc', 'fpr_id_at_ood95', 'macro_f1_k1', 'id_acceptance'))
        lines.append(f'|{r["family"]}|{r["dataset"]}|{r["method"]}|{r["n_training_seeds"]}|{vals}|')
    lines += ['', '## 同资源主要比较', '', 'ΔFAR = Sum − OE；负值为Sum更好。区间是固定模型/阈值的图像组抽样区间，不是训练随机性区间。']
    for fam, rec in results:
        if fam == 'matched_dino':
            for ds, ci in rec['primary_comparison'].items():
                lines.append(f'- seed{rec["seed"]} {ds}: ΔFAR={ci["delta_macro_far_sum_minus_oe"]:.4f}, CI95={ci["ci95"]}')
    lines += ['', '## 阅读边界', '',
        '- 两个seeds的mean±sample SD在comparison_summary.csv；ResNet单seed没有SD。',
        '- 领域对照包含公式解释版与开发选参适配版，不能只挑较弱者；同ResNet MSP/Energy同时报告。',
        '- 原文汇聚已修正为mean(abs(f))。第二层、ν、核宽度、标准化和框架映射的实现假设见protocol与方案。',
        '- 有效负结果同样保留。不能用一次差值或窄图像bootstrap区间证明普遍优越；高绝对FAR也不会因此消失。',
        '- 本轮不添加新数据或压缩增强训练，不解决来源许可、地学本体及真实标本独立性。']
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--dev-only', action='store_true', help='Train/freeze but do not evaluate Test roles')
    parser.add_argument('--allow-final-test-ood', action='store_true', help='Authorize documented frozen supplemental evaluation')
    parser.add_argument('--batch-size', type=int, default=128, help='ResNet feature batch, not head batch')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.bootstrap < 100:
        parser.error('Invalid numeric settings')
    if not args.preflight_only and not args.dev_only and not args.allow_final_test_ood:
        parser.error('Final supplementary evaluation requires --allow-final-test-ood (or use --dev-only)')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    print('PREFLIGHT: manifests, 31 locked sources, safe checkpoints, training cache checksums; no Test arrays', flush=True)
    inputs = Inputs()
    protocol = make_protocol(inputs, args)
    token = digest(protocol)
    print(f'PREFLIGHT_OK protocol={token[:16]} heads=8 ocsvm_dev_candidates=12 final_ocsvm=2 backbone_training=NONE', flush=True)
    if args.preflight_only:
        print('CHECK ONLY complete: no new training, no Test score/image access, no result directory created.', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for this bounded run')
    if shutil.disk_usage(PROJECT).free < 1024**3:
        raise RuntimeError('Less than 1 GiB free; stop before writing new feature caches')
    root = PROJECT / 'results/oe_m14_v2' / token[:16]
    root.mkdir(parents=True, exist_ok=True)
    with (root.parent / '.run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_json(root / 'protocol.json', protocol)
        write_json(root.parent / 'LATEST_RUN.json', {'root': str(root), 'token': token, 'pid': os.getpid()})
        print(f'OUTPUT_ROOT={root}', flush=True)
        progress = Progress(root)
        extractor = None
        try:
            if (root / 'COMPLETE.json').exists():
                done = read_json(root / 'COMPLETE.json')
                require_frozen(root / 'FROZEN_BEFORE_TEST.json')
                if done['token'] != token or any(sha(root / n) != s for n, s in done['artifacts'].items()):
                    raise RuntimeError('Final supplement integrity failure')
                for folder in ('seed3407', 'seed2027', 'm14'):
                    if not result_complete(root / folder, token):
                        raise RuntimeError('Missing component completion record')
                progress.update('complete', status='complete', message='Existing complete run verified; nothing rerun')
                return
            for seed in SEEDS:
                train_seed(inputs, root, token, seed, 'cuda', progress)
            extractor = Extractor(inputs, 'cuda', args.batch_size, args.workers, progress, root, token)
            train_domain(inputs, root, token, extractor, progress)
            for seed in SEEDS:
                threshold_seed(inputs, root, token, seed, 'cuda', progress)
            threshold_domain(inputs, root, token, extractor, progress)
            gate = lock_all(root, token)
            progress.update('all_models_and_thresholds_frozen', message='No Test arrays/images have been opened by this run yet')
            if args.dev_only:
                progress.update('dev_complete', status='dev_complete', message='Resume with identical settings plus --allow-final-test-ood')
                return
            freeze_json(root / 'TEST_ACCESS_RECORD.json', {'token': token,
                'purpose': 'documented retrospective supplementary comparison; no retuning',
                'freeze_sha256': sha(gate), 'historical_consumption_locks': 'preserved unchanged'})
            for seed in SEEDS:
                evaluate_seed(inputs, root, token, seed, 'cuda', progress, gate, args.bootstrap)
            evaluate_domain(inputs, root, token, extractor, progress, gate)
            summarize(root, token)
            artifacts = ('results_by_seed.csv', 'comparison_summary.csv', 'per_ood_class.csv', 'aggregate.json', 'REPORT.md',
                         'seed3407/COMPLETE.json', 'seed2027/COMPLETE.json', 'm14/COMPLETE.json')
            freeze_json(root / 'COMPLETE.json', {'status': 'complete', 'token': token,
                'artifacts': {n: sha(root / n) for n in artifacts}})
            progress.update('complete', status='complete', report=str(root / 'REPORT.md'))
        except BaseException as exc:
            progress.update('failed', status='failed', error=f'{type(exc).__name__}: {exc}',
                            note='Completed heads/candidates remain reusable. No old results are overwritten.')
            raise
        finally:
            if extractor is not None:
                extractor.close()


if __name__ == '__main__':
    main()
