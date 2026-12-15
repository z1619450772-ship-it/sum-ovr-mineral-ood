#!/usr/bin/env python
"""P2-A two-seed ID-only baselines and matched OE; final evaluation stays closed."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import scipy
import sklearn
import torch

from p2_inputs import (PROJECT, SEEDS, FOLDS, ROLES, HEAD_SEED, ALLOWED, P1, CLOSURE,
    BaselineInputs, load_development, prepare_fold, query_pool, fit_bank,
    control_source, old_oe_source, tensor_digest)
from posthoc import (knn_scores, fit_mahalanobis, mahalanobis_scores,
                     fit_virtual_logit, virtual_scores)
from p2_oe import TRAIN_ARMS, train_head
from loss_method import equal_view
from closure_method import known_scores
from run_confirmation import LinearTeacher
from confirmation import operating_metrics, acceptance_diagnostics
from run_xmix import Progress, FIELDS, logits, write_csv, verify_artifacts, safe_child
from common import sha, digest, read_json, write_json, freeze_json, load_npz, save_npz, load_torch
from mineral_ftof.submission_eval import paired_group_far_ci

HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/submission_baselines_dev_v1'
SPEC = PROJECT / 'specs/submission_closure_v2/P2A_BASELINES.md'
CLASSICS = ('id_msp', 'id_maxlogit', 'id_energy', 'id_knn50', 'id_mahalanobis_lw', 'id_vim512')
OE_METHODS = tuple(arm + '_' + kind + suffix for arm in TRAIN_ARMS
                   for kind in ('msp', 'energy') for suffix in ('', '_native'))
METHODS = CLASSICS + ('last_uniform', 'equal_uniform') + OE_METHODS
PRIMARY_REFERENCES = CLASSICS + ('last_uniform', 'last_oe050_msp', 'equal_oe050_msp')
METRIC_KEYS = (*FIELDS, 'micro_far', 'worst_class_far', 'tail_acceptance',
               'tail_correct_accepted', 'id_macro_correct_accepted')


def method_group(name):
    if name in CLASSICS:
        return 'ID-only posthoc/statistical; no auxiliary fitting'
    if name in ('last_uniform', 'equal_uniform'):
        return 'matched auxiliary exposure; OvR'
    if name in OE_METHODS:
        return 'matched auxiliary exposure; frozen-feature softmax OE'
    raise ValueError('Unknown fixed method')


def result_row(seed, fold, name, metrics, origin):
    return dict(teacher_seed=seed, head_seed=HEAD_SEED, fold=fold, method=name,
        comparison_group=method_group(name), auxiliary_exposure=name not in CLASSICS,
        classifier='native_OE' if name.endswith('_native') else 'frozen_teacher', origin=origin,
        **{k: metrics[k] for k in FIELDS}, micro_far=metrics['micro_far'],
        worst_class_far=metrics['worst_class_far'],
        tail_acceptance=metrics['id_groups_macro']['tail']['acceptance'],
        tail_correct_accepted=metrics['id_groups_macro']['tail']['correct_and_accepted'],
        id_macro_correct_accepted=metrics['id_macro_correct_accepted'])


def decision_for(finished, smoke):
    all_done = set(tuple(x) for x in finished) == {(s, f) for s in SEEDS for f in FOLDS}
    return dict(stage='P2-A two-seed development baselines', all_seed_folds_finished=all_done,
        smoke=smoke, new_heads=6, historical_operating_gate_passed=False,
        final_method_confirmed=False, final_test_read=False, backbone_trained=False,
        automatic_full_training=False, domain_baseline_complete=False,
        next_step='SMOKE_ONLY' if smoke else 'REVIEW_BASELINES_THEN_P2B_MINERAL_DOMAIN'
            if all_done else 'IN_PROGRESS_NO_CONCLUSION',
        limitations=['frozen-feature OE, not full end-to-end OE reproduction',
                     'two fine-tuning seeds share pretraining and development images',
                     'historical ID/tail safeguard failure retained',
                     'domain comparison and frozen final evaluation remain pending'])


def render(out, table, effects, finished, smoke):
    write_csv(out / 'summary.csv', table)
    write_csv(out / 'comparison_effects.csv', effects)
    write_json(out / 'decision.json', decision_for(finished, smoke))
    lines = ['# P2-A：两种子同协议经典/OE对照', '',
        'SMOKE ONLY：新1轮OE与旧25轮头不可作性能比较。' if smoke else
        '两个真实ID微调种子；同一预训练底座与开发图像，三fold共享ID。',
        '固定主候选equal_uniform，不选择新赢家；ID-only与辅助曝光分组解释。', '',
        '|seed|fold|方法|分类口径|macro FAR↓|AUROC↑|K+1 F1↑|ID接受率|尾类接受率|',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['teacher_seed']}|{r['fold']}|{r['method']}|{r['classifier']}|"
              f"{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|"
              f"{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '## 阅读边界', '',
        '- kNN为全Train-ID记忆库上的第50邻居负平方距离，不是预测类kNN。',
        '- Mahalanobis为原末层共享类内LedoitWolf协方差适配，无输入扰动/层组合。',
        '- ViM主空间维数固定512，用各seed原末层和实际Teacher的W、b；不搭配融合表示。',
        '- OE为加权ID CE + 0.5 uniform CE，每fold只见允许的8类辅助矿物；各25轮同初始化/样本流。',
        '- OE-MSP为预定主要分数，Energy补充；固定Teacher与原生分类均公开，不择优替换。',
        '- 阈值只由dev_threshold的ID经验95%覆盖拟合，无总体/逐类覆盖保证。',
        '- effects是equal_uniform−reference；条件FAR区间是reference−equal_uniform。',
        '- 方差按每fold/方法的两个微调seed计算，不将三fold当独立总体样本。',
        '- 本轮没有矿物领域新结果，不打开正式Threshold-ID/Test-ID/Test-OOD/v24，不改旧gate。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def paired_summary(table, effects):
    if len(table) != 96 or len(effects) != 90:
        raise RuntimeError('Incomplete P2-A matrix')
    summaries, deltas = [], []
    for fold in FOLDS:
        for name in METHODS:
            pair = [r for r in table if r['fold'] == fold and r['method'] == name]
            if len(pair) != 2 or {r['teacher_seed'] for r in pair} != set(SEEDS):
                raise RuntimeError('Missing/duplicated P2 seed cell')
            q = dict(fold=fold, method=name, n_finetuning_seeds=2,
                     comparison_group=method_group(name),
                     classifier=pair[0]['classifier'], head_seed=HEAD_SEED)
            for key in METRIC_KEYS:
                v = np.array([float(r[key]) for r in pair])
                if not np.isfinite(v).all():
                    raise RuntimeError('Invalid P2 joint metric')
                q[key + '_mean'], q[key + '_sample_sd'] = float(v.mean()), float(v.std(ddof=1))
            summaries.append(q)
        for reference in (m for m in METHODS if m != 'equal_uniform'):
            pair = [r for r in effects if r['fold'] == fold and r['reference'] == reference]
            if len(pair) != 2 or {r['teacher_seed'] for r in pair} != set(SEEDS):
                raise RuntimeError('Missing P2 paired contrast')
            q = dict(fold=fold, reference=reference, candidate='equal_uniform', n_finetuning_seeds=2)
            for key in METRIC_KEYS:
                v = np.array([float(r[key + '_delta_candidate_minus_reference']) for r in pair])
                q[key + '_delta_mean'], q[key + '_delta_sample_sd'] = float(v.mean()), float(v.std(ddof=1))
            deltas.append(q)
    return summaries, deltas


def save_evaluation(out, name, scores, pred, arrays, inputs, seed, fold, origin, z=None):
    m = operating_metrics(scores, pred, arrays, inputs, .95)
    m.update(method=name, teacher_seed=seed, head_seed=HEAD_SEED, comparison_group=method_group(name),
        auxiliary_exposure=name not in CLASSICS,
        classifier='native_OE' if name.endswith('_native') else 'frozen_teacher',
        evidence_level='P2-A fixed development protocol; NOT final evaluation')
    write_json(out / 'metrics.json', m)
    write_json(out / 'threshold.json', dict(value=m['threshold'], target_coverage=.95,
        fitted_role='dev_threshold ID only', population_guarantee=False))
    packed = {r + '_' + k: v for r in ROLES for k, v in
              dict(scores=scores[r], prediction=pred[r], paths=arrays[r]['paths'], names=arrays[r]['names']).items()}
    if z is not None:
        packed.update({r + '_logits': z[r] for r in ROLES})
    save_npz(out / 'dev_scores.npz', packed)
    return m, result_row(seed, fold, name, m, origin)


def packed_selection(packed, arrays, pred=None):
    scores, predictions = {}, {}
    for role in ROLES:
        paths = packed[role + '_paths']
        lookup = {str(p): i for i, p in enumerate(paths)}
        if len(lookup) != len(paths):
            raise RuntimeError('Duplicated packed evaluation paths')
        ix = np.array([lookup[str(p)] for p in arrays[role]['paths']])
        if not np.array_equal(packed[role + '_names'][ix], arrays[role]['names']):
            raise RuntimeError('Packed development labels differ')
        scores[role] = packed[role + '_scores'][ix]
        predictions[role] = packed[role + '_prediction'][ix]
        if pred is not None and not np.array_equal(predictions[role], pred[role]):
            raise RuntimeError('Packed Teacher predictions differ')
    return scores, predictions



def numeric_replay(current, stored, kind):
    """Keep probability tolerance absolute; raw logits need a scale-aware bound."""
    if kind not in ('msp', 'maxlogit', 'energy'):
        raise ValueError('Unknown replay score units')
    relative = 0. if kind == 'msp' else 1e-6
    worst = 0.
    for role in ROLES:
        a, b = np.asarray(current[role]), np.asarray(stored[role])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise RuntimeError('Invalid score replay arrays')
        error = np.abs(a - b)
        if np.any(error > 3e-6 + relative * np.abs(b)):
            raise RuntimeError('FP32 checkpoint score replay failed: ' + kind + '/' + role)
        worst = max(worst, float(error.max()))
    return dict(kind=kind, max_abs_score_error=worst, absolute_tolerance=3e-6,
                relative_tolerance=relative, source_scores_remain_primary=True)


def metric_replay(metrics, source):
    old = read_json(source / 'metrics.json')
    for key in (*FIELDS, 'threshold', 'id_macro_correct_accepted'):
        if abs(old[key] - metrics[key]) > 1e-12:
            raise RuntimeError('Locked development metric replay failed: ' + key)
    for group, values in metrics['id_groups_macro'].items():
        if any(abs(v - old['id_groups_macro'][group][k]) > 1e-12 for k, v in values.items()):
            raise RuntimeError('Locked ID-group metric replay failed')


def load_control(inputs, seed, fold, arm, arrays, predictions, smoke):
    source = control_source(seed, fold, arm)
    scores, _ = packed_selection(load_npz(source / 'dev_scores.npz'), arrays, predictions)
    m = operating_metrics(scores, predictions, arrays, inputs, .95)
    if not smoke:
        metric_replay(m, source)
    original = Path(read_json(source / 'provenance.json')['source'])
    history = read_json(original / 'history.json')
    if len(history) != 25 or history[-1]['optimizer_steps'] != 8875:
        raise RuntimeError('Wrong pinned OvR budget')
    return scores, history, source


def reuse_oe_head(inputs, fold, arm, device):
    source = old_oe_source(fold, arm)
    ck = load_torch(source / 'latest.pt')
    protocol = inputs.by_seed[2027].closure_protocol
    if (ck['epoch'] != 25 or ck['fold'] != fold or ck['arm'] != arm
            or ck['head_seed'] != HEAD_SEED or ck['run_hash'] != digest(protocol)
            or ck['initial_sha256'] != tensor_digest(inputs.by_seed[2027].base.ck['teacher_head'])):
        raise RuntimeError('Wrong pinned seed2027 OE checkpoint')
    return LinearTeacher(ck['state'], device), read_json(source / 'history.json'), source


def stats_scores(inputs, seed, parents, out, token, args, progress):
    """Fit once per seed; cache scores, not full raw feature banks."""
    folder = out / 'statistics' / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    bank = fit_bank(parents['train_id'], 'train_id')
    queries = query_pool(inputs, parents)
    identity = dict(run_hash=token, teacher_seed=seed, fitted_role='train_id only',
        fit_rows=len(bank['paths']), fit_paths_sha256=digest(bank['paths'].tolist()),
        query_paths={r: digest(a['paths'].tolist()) for r, a in queries.items()}, k=50, vim_dimension=512)
    if (folder / 'COMPLETE.json').exists():
        c = read_json(folder / 'COMPLETE.json')
        if c['identity'] != identity:
            raise RuntimeError('Statistical cache identity mismatch')
        verify_artifacts(folder, c)
        q = load_npz(folder / 'scores.npz')
        progress.update('reuse_statistical_scores', teacher_seed=seed, no_refit=True)
        return q
    state = inputs.by_seed[seed].base.ck['teacher_head']
    with progress.heartbeat('fit_Mahalanobis_Train_ID_only', teacher_seed=seed, rows=len(bank['paths'])):
        maha, maha_info = fit_mahalanobis(bank['features'], bank['labels'], 36)
    save_npz(folder / 'mahalanobis_fit.npz', maha)
    write_json(folder / 'mahalanobis_fit.json', maha_info)
    with progress.heartbeat('fit_ViM_Train_ID_only', teacher_seed=seed, rows=len(bank['paths']), dimension=512):
        vim, vim_info = fit_virtual_logit(bank['features'], state, dimension=512)
    save_npz(folder / 'vim_fit.npz', vim)
    write_json(folder / 'vim_fit.json', vim_info)
    packed, numerical_audit = {}, {}
    for role, a in queries.items():
        with progress.heartbeat('score_statistical_baselines', teacher_seed=seed, query_role=role, rows=len(a['paths'])):
            knn, kinfo = knn_scores(a['features'], bank['features'], 50, 256, args.device,
                                   progress, teacher_seed=seed, query_role=role)
            cpu_check, _ = knn_scores(a['features'][:8], bank['features'], 50, 8, 'cpu')
            numeric_gap = float(np.max(np.abs(cpu_check - knn[:len(cpu_check)])))
            if numeric_gap > 3e-6:
                raise RuntimeError('Exact-bank kNN CPU/GPU score check failed')
            kinfo['cpu_GPU_check_queries'] = len(cpu_check)
            kinfo['cpu_GPU_max_abs_score_error'] = numeric_gap
            ms = mahalanobis_scores(a['features'], maha)
            vs, vinfo = virtual_scores(a['features'], state, vim)
        packed.update({role + '_paths': a['paths'], role + '_names': a['names'],
                       role + '_id_knn50': knn, role + '_id_mahalanobis_lw': ms, role + '_id_vim512': vs})
        numerical_audit[role] = dict(knn=kinfo, vim=vinfo)
    save_npz(folder / 'scores.npz', packed)
    write_json(folder / 'numeric_audit.json', numerical_audit)
    files = [p for p in folder.iterdir() if p.is_file() and p.name != 'COMPLETE.json']
    write_json(folder / 'COMPLETE.json', dict(identity=identity, status='statistical_scores_complete',
        artifacts={p.name: sha(p) for p in files}))
    return packed


def select_stat_scores(packed, arrays, name):
    if name not in CLASSICS[3:]:
        raise ValueError('Not a fixed statistical method')
    scores = {}
    for role in ROLES:
        source = 'heldout_pool' if role == 'dev_ood' else 'calibration_id'
        paths = packed[source + '_paths']
        lookup = {str(p): i for i, p in enumerate(paths)}
        if len(lookup) != len(paths):
            raise RuntimeError('Duplicated statistical query paths')
        ix = np.array([lookup[str(p)] for p in arrays[role]['paths']])
        if not np.array_equal(packed[source + '_names'][ix], arrays[role]['names']):
            raise RuntimeError('Statistical query labels differ')
        scores[role] = packed[source + '_' + name][ix]
    return scores


def budget_audit(histories, smoke):
    expected = 1 if smoke else 25
    comparison = dict(histories)
    # seed2027 smoke reuses only old OE; compare no 1-vs-25 epoch streams.
    if smoke:
        comparison = {k: h for k, h in histories.items() if k.startswith('new_OE_')}
    if not comparison:
        return dict(smoke=True, old_25_epoch_budget_not_compared=True)
    ref = next(iter(comparison.values()))
    if len(ref) != expected:
        raise RuntimeError('Unexpected paired training duration')
    for name, h in comparison.items():
        if len(h) != len(ref):
            raise RuntimeError('Paired duration differs: ' + name)
        for a, b in zip(ref, h):
            if any(a[k] != b[k] for k in ('optimizer_steps', 'id_order_sha256', 'aux_order_sha256')):
                raise RuntimeError('Paired samples/steps differ: ' + name)
    return dict(matched_arms=list(comparison), epochs=expected,
                optimizer_steps=ref[-1]['optimizer_steps'], all_sample_streams_identical=True,
                smoke_old_25_epoch_budget_not_compared=smoke)


def run_seed(inputs, seed, args, out, token, table, effects, finished, progress):
    inp = inputs.by_seed[seed]
    initial = inp.base.ck['teacher_head']
    initial_hash = tensor_digest(initial)
    args.teacher_seed = seed
    teacher = LinearTeacher(initial, args.device)
    with progress.heartbeat('load_pinned_development_features', teacher_seed=seed):
        parents, views, banks, audit = load_development(inputs, seed, args.smoke, progress)
    write_json(out / f'seed{seed}' / 'cache_audit.json', audit)
    packed_stats = stats_scores(inputs, seed, parents, out, token, args, progress)
    for j, fold in enumerate(FOLDS):
        dest = out / f'seed{seed}' / fold
        data, arrays, rows, audit = prepare_fold(inputs, seed, parents, banks, fold, args.smoke)
        freeze_json(dest / 'data_audit.json', audit)
        tz = {r: logits(teacher, a['features'], args.device) for r, a in arrays.items()}
        pred = {r: z.argmax(1) for r, z in tz.items()}
        metrics, all_scores, histories = {}, {}, {}
        for name in CLASSICS:
            if name in CLASSICS[:3]:
                scores = {r: known_scores(tz[r], name[3:]) for r in ROLES}
                origin = 'recomputed_ID_only_Teacher'
                if seed == 2027:
                    source = CLOSURE / fold / name
                    old_scores, _ = packed_selection(load_npz(source / 'dev_scores.npz'), arrays, pred)
                    replay_audit = numeric_replay(scores, old_scores, name[3:])
                    write_json(dest / name / 'provenance.json',
                               dict(source=str(source), **replay_audit))
                    scores, origin = old_scores, 'replayed_locked_seed2027_posthoc'
            else:
                scores = select_stat_scores(packed_stats, arrays, name)
                origin = 'new_Train_ID_only_statistics'
            m, row = save_evaluation(dest / name, name, scores, pred, arrays, inputs, seed, fold, origin)
            if seed == 2027 and name in CLASSICS[:3] and not args.smoke:
                metric_replay(m, CLOSURE / fold / name)
            metrics[name], all_scores[name] = m, scores
            table.append(row)
        for arm in ('last_uniform', 'equal_uniform'):
            scores, history, source = load_control(inputs, seed, fold, arm, arrays, pred, args.smoke)
            m, row = save_evaluation(dest / arm, arm, scores, pred, arrays, inputs, seed, fold,
                                     'replayed_locked_P1')
            write_json(dest / arm / 'provenance.json', dict(source=str(source), scores_reused=True))
            metrics[arm], all_scores[arm], histories[arm] = m, scores, history
            table.append(row)
        for k, arm in enumerate(TRAIN_ARMS):
            ev = arrays if arm == 'last_oe050' else {r: equal_view(a, banks, views) for r, a in arrays.items()}
            if seed == 2027:
                model, history, source = reuse_oe_head(inputs, fold, arm, args.device)
                origin, tag = 'replayed_locked_seed2027_OE', 'OE_'
            else:
                d = data if arm == 'last_oe050' else {r: equal_view(a, banks, views) for r, a in data.items()}
                model, history = train_head(arm, d, initial, dest / arm, token, fold, args, progress,
                                             j * len(TRAIN_ARMS) + k)
                origin, tag = 'new_matched_seed3407_OE', 'new_OE_'
            histories[tag + arm] = history
            z = {r: logits(model, a['features'], args.device) for r, a in ev.items()}
            native = {r: a.argmax(1) for r, a in z.items()}
            for kind in ('msp', 'energy'):
                base_scores = {r: known_scores(z[r], kind) for r in ROLES}
                for suffix, pr in (('', pred), ('_native', native)):
                    name = arm + '_' + kind + suffix
                    scores = base_scores
                    if seed == 2027:
                        source = CLOSURE / fold / name
                        stored, stored_pr = packed_selection(load_npz(source / 'dev_scores.npz'), arrays, pr)
                        replay_audit = numeric_replay(base_scores, stored, kind)
                        scores, pr = stored, stored_pr
                        write_json(dest / name / 'provenance.json',
                                   dict(source=str(source), scores_reused=True, **replay_audit))
                    m, row = save_evaluation(dest / name, name, scores, pr, arrays, inputs, seed, fold, origin, z)
                    if seed == 2027 and not args.smoke:
                        metric_replay(m, source)
                    metrics[name], all_scores[name] = m, scores
                    table.append(row)
            del model
            render(out, table, effects, finished, args.smoke)
        write_json(dest / 'paired_budget_audit.json', budget_audit(histories, args.smoke))
        write_json(dest / 'initialization.json', dict(teacher_seed=seed, head_seed=HEAD_SEED,
            initial_sha256=initial_hash, original_Teacher_unchanged=True, classifier_inputs='original last CLS'))
        (dest / 'id_transitions').mkdir(parents=True, exist_ok=True)
        candidate = result_row(seed, fold, 'equal_uniform', metrics['equal_uniform'], '')
        for name in (m for m in METHODS if m != 'equal_uniform'):
            reference = result_row(seed, fold, name, metrics[name], '')
            effects.append(dict(teacher_seed=seed, head_seed=HEAD_SEED, fold=fold,
                reference=name, candidate='equal_uniform', comparison_group=method_group(name),
                classifier_comparison='system-level; different classifier' if name.endswith('_native') else 'same frozen Teacher',
                **{k + '_delta_candidate_minus_reference': candidate[k] - reference[k] for k in METRIC_KEYS}))
            if not name.endswith('_native'):
                write_csv(dest / 'id_transitions' / (name + '_to_equal_uniform.csv'), acceptance_diagnostics(
                    all_scores[name], all_scores['equal_uniform'], pred, arrays, inputs.classes,
                    (metrics[name], metrics['equal_uniform'])))
        ci = {}
        groups = np.array([r['source_group'] for r in rows['dev_ood']])
        with progress.heartbeat('conditional_FAR_comparisons', teacher_seed=seed, fold=fold):
            for name in PRIMARY_REFERENCES:
                ci[name] = paired_group_far_ci(
                    all_scores[name]['dev_ood'] >= metrics[name]['threshold'],
                    all_scores['equal_uniform']['dev_ood'] >= metrics['equal_uniform']['threshold'],
                    arrays['dev_ood']['names'], groups, repeats=100 if args.smoke else 2000, seed=2718)
        write_json(dest / 'conditional_far_ci.json', ci)
        finished.append((seed, fold))
        render(out, table, effects, finished, args.smoke)
        progress.update('seed_fold_complete', teacher_seed=seed, fold=fold,
                        completed_seed_folds=len(finished), total_seed_folds=6)
    if tensor_digest(initial) != initial_hash:
        raise RuntimeError('Frozen Teacher parameters mutated')


def preflight(inputs, device, progress):
    """Full development/control replay, no new optimizer or statistical fitting."""
    for seed in SEEDS:
        parents, views, banks, _ = load_development(inputs, seed, False, progress)
        teacher = LinearTeacher(inputs.by_seed[seed].base.ck['teacher_head'], device)
        fit_bank(parents['train_id'], 'train_id')
        for fold in FOLDS:
            _, arrays, _, audit = prepare_fold(inputs, seed, parents, banks, fold, False)
            tz = {r: logits(teacher, a['features'], device) for r, a in arrays.items()}
            pred = {r: z.argmax(1) for r, z in tz.items()}
            if seed == 2027:
                for kind in ('msp', 'maxlogit', 'energy'):
                    source = CLOSURE / fold / ('id_' + kind)
                    old_scores, _ = packed_selection(load_npz(source / 'dev_scores.npz'), arrays, pred)
                    numeric_replay({r: known_scores(tz[r], kind) for r in ROLES}, old_scores, kind)
                    metric_replay(operating_metrics(old_scores, pred, arrays, inputs, .95), source)
            histories = {}
            for arm in ('last_uniform', 'equal_uniform'):
                _, h, _ = load_control(inputs, seed, fold, arm, arrays, pred, False)
                histories[arm] = h
            if seed == 2027:
                for arm in TRAIN_ARMS:
                    model, history, _ = reuse_oe_head(inputs, fold, arm, device)
                    ev = arrays if arm == 'last_oe050' else {r: equal_view(a, banks, views) for r, a in arrays.items()}
                    z = {r: logits(model, a['features'], device) for r, a in ev.items()}
                    for kind in ('msp', 'energy'):
                        for suffix, pr in (('', pred), ('_native', {r: a.argmax(1) for r, a in z.items()})):
                            source = CLOSURE / fold / (arm + '_' + kind + suffix)
                            scores, _ = packed_selection(load_npz(source / 'dev_scores.npz'), arrays, pr)
                            numeric_replay({r: known_scores(z[r], kind) for r in ROLES}, scores, kind)
                            metric_replay(operating_metrics(scores, pr, arrays, inputs, .95), source)
                    histories['OE_' + arm] = history
                    del model
            budget_audit(histories, False)
            print('PREFLIGHT OK', seed, fold, json.dumps(audit), flush=True)
        del parents, views, banks, teacher
    inputs.verify_unchanged()


def verify_result(out):
    p = read_json(out / 'protocol.json')
    if out.name != ('smoke_' if p['smoke'] else '') + digest(p)[:16]:
        raise RuntimeError('P2 result/protocol identity differs')
    for rel, expected in {**p['ancestor_sources'], **p['sources']}.items():
        if sha(safe_child(PROJECT, rel)) != expected:
            raise RuntimeError('P2 source changed: ' + rel)
    verify_artifacts(out, read_json(out / 'COMPLETE.json'))
    print('VERIFIED', out, flush=True)


def status(verify=False):
    found = False
    for filename in ('LATEST_SMOKE.json', 'LATEST_RUN.json'):
        if not (ROOT / filename).exists():
            continue
        found = True
        p = read_json(ROOT / filename)
        out = safe_child(ROOT, Path(p['output']).name)
        print(filename, json.dumps(p), flush=True)
        for name in ('progress.json', 'FAILED.json', 'decision.json'):
            if (out / name).exists():
                print(name, (out / name).read_text(), flush=True)
        if (out / 'COMPLETE.json').exists():
            if verify:
                verify_result(out)
            else:
                c = read_json(out / 'COMPLETE.json')
                print('COMPLETE', c['status'], 'seconds=', round(c['seconds'], 2), flush=True)
        elif verify:
            raise RuntimeError('P2 run is incomplete')
    if not found:
        print('No P2-A run yet.', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    for name in ('status', 'verify', 'check-only', 'smoke'):
        mode.add_argument('--' + name, action='store_true')
    args = ap.parse_args()
    if args.status or args.verify:
        status(args.verify)
        return
    args.device = 'cuda'
    args.epochs, args.batch_size = (1, 32) if args.smoke else (25, 256)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('PREFLIGHT P2-A: two pinned ID-only Teachers, six missing OE heads, final tests CLOSED', flush=True)
    inputs = BaselineInputs()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU full experiment')
    if args.check_only:
        import tempfile
        with tempfile.TemporaryDirectory(prefix='p2a_check_', dir='/tmp') as tmp:
            preflight(inputs, args.device, Progress(Path(tmp)))
        print('CHECK OK: sources, two-seed samples, 25-epoch budgets, old OE scores/metrics', flush=True)
        return
    if shutil.disk_usage(PROJECT).free < 1_000_000_000:
        raise RuntimeError('Need 1GB free reserve; no old results will be deleted')
    files = [*sorted(HERE.glob('*.py')), SPEC, PROJECT / 'scripts/run_p2_baselines.sh',
             PROJECT / 'scripts/run_env.sh', PROJECT / 'src/mineral_ftof/vim.py',
             PROJECT / 'src/mineral_ftof/submission_eval.py', PROJECT / 'src/mineral_ftof/calibration.py']
    protocol = dict(version='submission-baselines-dev-v1', smoke=args.smoke,
        teacher_seeds=list(SEEDS), head_seed=HEAD_SEED, folds=list(FOLDS), holdouts=inputs.heldouts,
        sources={str(p.relative_to(PROJECT)): sha(p) for p in files},
        ancestor_sources=inputs.locked_sources, origins=inputs.origin_hashes, seed_audit=inputs.seed_audit,
        P1_parents={str(s): str(p) for s, p in P1.items()}, OE_parent=str(CLOSURE),
        methods=list(METHODS), primary_references=list(PRIMARY_REFERENCES), new_heads=6,
        epochs=args.epochs, batch_size=args.batch_size, lr=.001, weight_decay=.01, OE_lambda=.5,
        smoke_train_id_per_class=16 if args.smoke else None, k=50, kNN_bank='all selected Train-ID',
        replay_tolerance=dict(absolute=3e-6, raw_logit_relative=1e-6, probability_relative=0.),
        kNN_query_chunk=256, kNN_precision='FP32 distances, FP64 normalization then cast',
        Mahalanobis='raw last CLS; LedoitWolf shared within-class covariance, assume_centered=True',
        ViM='D512; actual corresponding last-layer Teacher W,b; float64 fitting/scoring',
        OE='weighted ID CE + .5 uniform CE; only eight non-heldout auxiliary species; frozen features',
        threshold='per method ID-only dev_threshold empirical .95; no guarantee',
        conditional_bootstrap=100 if args.smoke else 2000,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        deterministic=True, allow_tf32=False, final_test_read=False, backbone_trained=False,
        domain_baseline_complete=False, automatic_full_training=False)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        token = digest(protocol)
        out = ROOT / (('smoke_' if args.smoke else '') + token[:16])
        out.mkdir(exist_ok=True)
        freeze_json(out / 'protocol.json', protocol)
        write_json(ROOT / ('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),
                   dict(output=str(out), pid=os.getpid()))
        if (out / 'COMPLETE.json').exists():
            verify_result(out)
            print('ALREADY COMPLETE', out, flush=True)
            return
        began, progress = time.monotonic(), Progress(out)
        table, effects, finished = [], [], []
        try:
            for seed in SEEDS:
                run_seed(inputs, seed, args, out, token, table, effects, finished, progress)
            joint, delta = paired_summary(table, effects)
            if not args.smoke:
                write_csv(out / 'two_seed_summary.csv', joint)
                write_csv(out / 'two_seed_effect_summary.csv', delta)
                write_csv(out / 'main_comparison.csv', [r for r in table
                    if r['method'] in PRIMARY_REFERENCES or r['method'] == 'equal_uniform'])
            with progress.heartbeat('verify_locked_inputs_and_outputs'):
                inputs.verify_unchanged()
                for rel, expected in protocol['sources'].items():
                    if sha(PROJECT / rel) != expected:
                        raise RuntimeError('P2 source changed during execution')
                if (out / 'FAILED.json').exists():
                    (out / 'FAILED.json').rename(out / f'RESOLVED_FAILURE_{time.time_ns()}.json')
                files = [p for p in out.rglob('*') if p.is_file()
                    and p.name not in ('COMPLETE.json', 'progress.json', 'FAILED.json')
                    and not p.name.endswith('.partial')]
                # Include nested statistics COMPLETE files as locked artifacts.
                files += [p for p in (out / 'statistics').rglob('COMPLETE.json')]
                write_json(out / 'COMPLETE.json', dict(status='smoke_complete' if args.smoke else
                    'p2a_two_seed_development_complete', seconds=time.monotonic() - began,
                    new_heads=6, summary_rows=96, effect_rows=90, final_test_read=False,
                    backbone_trained=False, domain_baseline_complete=False,
                    artifacts={str(p.relative_to(out)): sha(p) for p in files}))
            progress.update('complete', status='complete', output=str(out), seconds=time.monotonic() - began)
            print('RESULT', out / 'REPORT.md', flush=True)
        except BaseException as exc:
            write_json(out / 'FAILED.json', dict(type=type(exc).__name__, message=str(exc), time=time.time()))
            progress.update('failed', status='failed', error=str(exc))
            raise


if __name__ == '__main__':
    main()
