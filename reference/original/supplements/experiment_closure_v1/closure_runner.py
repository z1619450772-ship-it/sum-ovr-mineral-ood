#!/usr/bin/env python3
"""50-epoch ablations, remaining auxiliary holdouts and normalized Maha-LW."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse
import fcntl
import os
import shutil
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
from closure_spec import (PROJECT, HERE, ROOT, SEEDS, HEAD_SEED, METRICS, EVAL_ROLES,
    COVERAGES, STANDARD_FOLDS, EXPECTED_PAIRS, REPLAYS, all_pairs, arms_json,
    matrix, planned, reference_files, verify_output, validate_rows, digest, sha, read_json,
    inside, guard_roles, metric_parity)
from weight_runtime import runtime, parent_audit
from weight_runner import train_head, evaluate, aggregate, snapshot_sources
from weight_method import check_history


def pointer(mode):
    return ROOT / {'full': 'LATEST_RUN.json', 'smoke': 'LATEST_SMOKE.json',
                   'replay': 'LATEST_REPLAY.json'}[mode]


def latest(mode):
    return inside(ROOT, Path(read_json(pointer(mode))['output']).name)


def prepare_extra(rt, inputs, seed, parents, banks, fold):
    import numpy as np
    from p2_inputs import prepare
    if fold not in ('fold4', 'fold5'):
        raise ValueError('Only the two predeclared additional folds are accepted')
    inp = inputs.by_seed[seed]
    fit = {r['relative_path']: bool(v) for r, v in
           zip(inp.base.rows['calibration_id'], inp.base.cal_fit)}
    split = SimpleNamespace(base=SimpleNamespace(rows=inp.base.rows,
        cal_fit=np.array([fit[str(p)] for p in parents['calibration_id']['paths']])))
    return prepare(split, parents, banks, list(EXPECTED_PAIRS[int(fold[-1]) - 1]), False)


def view(rt, arrays, banks, views, route):
    if route == 'last':
        return arrays  # Original FP32 last CLS, not reconstructed from a layer-count cache.
    if route != 'equal':
        raise ValueError('Unknown feature route')
    return {r: rt.equal_view(a, banks, views) for r, a in arrays.items()}


def reference_audit():
    hashes = parent_audit()
    for seed in SEEDS:
        for fold in STANDARD_FOLDS:
            for arm in REPLAYS:
                ck, metrics = reference_files(seed, fold, arm)
                for path in (ck, ck.with_suffix('.sha256'), ck.parent / 'history.json', *metrics.values()):
                    if not path.is_file():
                        raise RuntimeError('Missing frozen reference: ' + str(path))
                    hashes[str(path)] = sha(path)
    return hashes


def normalize_features(features):
    import numpy as np
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite feature matrix')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError('Zero-norm features are invalid')
    return np.ascontiguousarray(x / norm)  # FP64 for the statistical estimator and query.


def logit_statistics(values):
    import numpy as np
    from scipy.special import logsumexp
    z = np.asarray(values, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 36 or not len(z) or not np.isfinite(z).all():
        raise ValueError('Invalid expert logits')
    mean = z.mean(1)
    logp = z - logsumexp(z, axis=1, keepdims=True)
    p = np.exp(logp)
    features = dict(mean_logit=mean, max_logit=z.max(1), logit_std=z.std(1),
        max_minus_mean=z.max(1) - mean, softmax_entropy=-(p * logp).sum(1),
        kl_uniform_to_softmax=-logp.mean(1) - np.log(36.))
    return {key + suffix: float(fn(x)) for key, x in features.items()
            for suffix, fn in (('_mean', np.mean), ('_p05', lambda v: np.quantile(v, .05)),
                               ('_p50', np.median), ('_p95', lambda v: np.quantile(v, .95)))}


def row(seed, fold, arm, score, m, origin, epochs, route=None):
    return dict(teacher_seed=seed, head_seed=HEAD_SEED, fold=fold,
        fold_scope='historical_three' if fold in STANDARD_FOLDS else 'added_unknown_coverage',
        method=arm.name, family=arm.family, feature_route=route or arm.route,
        absolute_weight=arm.absolute, uniform_weight=arm.uniform, score=score,
        epochs=epochs, origin=origin,
        **{k: float(m[k]) for k in METRICS if k != 'tail_acceptance'},
        tail_acceptance=float(m['id_groups_macro']['tail']['acceptance']),
        tail_correct_accepted=float(m['id_groups_macro']['tail']['correct_and_accepted']),
        id_macro_correct_accepted=float(m['id_macro_correct_accepted']))


def export_risk_and_curves(rt, metrics, scores, predictions, arrays, inputs, tags,
                           risks, curves):
    for side in ('per_id', 'per_ood'):
        for label, item in metrics[side].items():
            risks.append(dict(**tags, side=side, label=label, **item))
    for coverage in COVERAGES:
        m = metrics if coverage == .95 else rt.operating_metrics(scores, predictions, arrays, inputs, coverage)
        curves.append(dict(**tags, target_calibration_coverage=coverage, threshold=m['threshold'],
            calibration_acceptance=m['threshold_id_acceptance'], id_acceptance=m['id_acceptance'],
            macro_far=m['macro_far'], macro_far_at_id95_roc=m['macro_far_at_id95_roc'],
            macro_f1_k1=m['macro_f1_k1'], tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
            tail_correct_accepted=m['id_groups_macro']['tail']['correct_and_accepted']))


def head_diagnostics(rt, model, training, evaluation, arrays, seed, fold, arm, folder):
    from common import load_npz
    import numpy as np
    packed = load_npz(folder / 'dev_scores.npz')
    records = []
    for role, a in {**training, **evaluation}.items():
        z = packed[role + '_logits'] if role in EVAL_ROLES else rt.logits(
            model, a['features'], next(model.parameters()).device)
        names = np.asarray(a['names'])
        for name in [None, *sorted(set(map(str, names)))]:
            mask = np.ones(len(z), dtype=bool) if name is None else names == name
            records.append(dict(teacher_seed=seed, fold=fold, method=arm.name,
                feature_route=arm.route, role=role, label='__all__' if name is None else name,
                n=int(mask.sum()), **logit_statistics(z[mask])))
    return records, packed


def fit_statistical(rt, parents, views, banks, seed, folder, protocol_hash, progress):
    from common import load_npz
    from posthoc import fit_mahalanobis, mahalanobis_scores
    result = {}
    for route in ('last', 'equal'):
        identity = dict(protocol_hash=protocol_hash, teacher_seed=seed, route=route,
            fit_role='train_id', normalization='per-vector L2 in float64 BEFORE fit and score',
            covariance='pooled within-class LedoitWolf; project adaptation of Maha++')
        dest = folder / route
        path = dest / 'normalized_mahalanobis_fit.npz'
        if path.exists():
            meta = read_json(dest / 'fit.json')
            if meta['identity'] != identity:
                raise RuntimeError('Statistical-fit resume identity changed')
            model = load_npz(path, meta['sha256'])
        else:
            train = view(rt, {'train_id': parents['train_id']}, banks, views, route)['train_id']
            with progress.heartbeat('fit_normalized_mahalanobis_Train_ID_only', teacher_seed=seed, route=route):
                model, meta = fit_mahalanobis(normalize_features(train['features']), train['labels'], 36)
            meta['adaptation'] = 'L2-normalized features + shared class-conditional LedoitWolf; no perturbation or layer ensemble'
            rt.save_npz(path, model)
            rt.write_json(dest / 'fit.json', dict(identity=identity, sha256=sha(path), fit=meta,
                reference='https://proceedings.mlr.press/v267/muller25a.html'))
        queries = view(rt, {r: parents[r] for r in ('calibration_id', 'train_aux')}, banks, views, route)
        output = {}
        for role, a in queries.items():
            with progress.heartbeat('score_normalized_mahalanobis_development_cache', teacher_seed=seed, route=route, role=role):
                values = mahalanobis_scores(normalize_features(a['features']), model)
            output.update(zip(map(str, a['paths']), map(float, values)))
        if len(output) != sum(len(a['paths']) for a in queries.values()):
            raise RuntimeError('Statistical query identities overlap')
        result[route] = output
    return result


def render(rt, out, rows, diagnostics, risks, curves, mode):
    rt.write_csv(out / 'summary.csv', rows)
    keys = ('fold_scope', 'method', 'score')
    rt.write_csv(out / 'summary_by_scope.csv', aggregate(rows, keys))
    rt.write_csv(out / 'summary_by_teacher.csv', aggregate(rows, ('teacher_seed', *keys)))
    if diagnostics:
        rt.write_csv(out / 'logit_mechanisms.csv', diagnostics)
    if risks:
        # Historical CSV helper fixes columns from row 1. Use an explicit union for ID/OOD fields.
        import csv
        columns = list(dict.fromkeys(k for r in risks for k in r))
        with (out / 'per_class_risk.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader(); writer.writerows(risks)
    if curves:
        rt.write_csv(out / 'operating_curves.csv', curves)
    lookup = {(r['teacher_seed'], r['fold'], r['method'], r['score']): r for r in rows}
    deltas = []
    for r in rows:
        ref = lookup.get((r['teacher_seed'], r['fold'], 'equal_uniform', 'ovr'))
        if ref is not None and r is not ref:
            deltas.append(dict(teacher_seed=r['teacher_seed'], fold=r['fold'], method=r['method'], score=r['score'],
                reference='equal_uniform', **{k + '_delta_candidate_minus_reference': r[k] - ref[k] for k in METRICS}))
    if deltas:
        rt.write_csv(out / 'paired_deltas.csv', deltas)
    effects, interactions = component_effects(rows)
    if effects:
        rt.write_csv(out / 'ablation_effects.csv', effects)
    if interactions:
        rt.write_csv(out / 'representation_loss_interaction.csv', interactions)
    common = {'equal_uniform', 'equal_sum', 'last_uniform', 'equal_oe050',
              'last_maha_pp_lw', 'equal_maha_pp_lw'}
    all_fold_rows = [r for r in rows if r['method'] in common]
    rt.write_csv(out / 'all_folds_descriptive.csv', aggregate(all_fold_rows, ('method', 'score')))
    rt.write_json(out / 'decision.json', dict(mode=mode, stage='development_experiment_closure',
        final_test_read=False, v24_read=False, backbone_trained=False, automatic_promotion=False,
        next_step='REVIEW_DEVELOPMENT_RESULTS_AND_DATA_AUDIT_NOT_AUTOMATIC_P4',
        limitations=['Shared ID and overlapping auxiliary training sets; cells are dependent.',
            'Added folds complete label coverage but are NOT a new untouched benchmark.',
            'Maha++-LW is a normalized covariance adaptation, not an end-to-end paper reproduction.',
            'Logit statistics explain computation, not geological causality.']))
    lines = ['# 50轮消融、辅助留出覆盖和归一化距离对照', '', f'模式：{mode}；本模式计划：{planned(mode)}。',
        '仅开发缓存；原Teacher给具体类别。历史三折和新增两折分别汇总，不把十个seed-fold单元当独立十次训练。', '',
        '|范围|方法|分数|单元|FAR↓|AUROC↑|K+1 F1↑|ID接受|尾类接受|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregate(rows, keys):
        lines.append(f"|{r['fold_scope']}|{r['method']}|{r['score']}|{r['n_seed_folds']}|{r['macro_far_mean']:.4f}|"
            f"{r['macro_auroc_mean']:.4f}|{r['macro_f1_k1_mean']:.4f}|{r['id_acceptance_mean']:.4f}|{r['tail_acceptance_mean']:.4f}|")
    lines += ['', '完整结果：summary.csv；分Teacher：summary_by_teacher.csv；逐类风险：per_class_risk.csv；',
        '预定覆盖工作点：operating_curves.csv；绝对/相对logit行为：logit_mechanisms.csv。',
        '组件配对差值：ablation_effects.csv；表示×损失描述性交互：representation_loss_interaction.csv。',
        'all_folds_descriptive.csv是不同留出模型的交叉折描述，不是独立新数据上的单模型结果。',
        '所有工作点均只由dev_threshold-ID拟合。未做早停、未选最佳权重或seed、未执行正式测试。',
        '已有25轮逐层贡献图不能直接改标题冒充最终50轮解释。标签本体、近重复、来源许可仍需单独审核。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def component_effects(rows):
    lookup = {(int(r['teacher_seed']), r['fold'], r['method'], r['score']): r for r in rows}
    contrasts = (
        ('uniform_given_absolute_equal', 'equal_uniform', 'equal_sum'),
        ('uniform_given_absolute_last', 'last_uniform', 'last_sum'),
        ('multilayer_given_absolute', 'equal_sum', 'last_sum'),
        ('multilayer_given_complete_loss', 'equal_uniform', 'last_uniform'),
        ('absolute_given_uniform_equal', 'equal_uniform', 'equal_uniform_only'),
        ('complete_vs_IDonly_equal', 'equal_uniform', 'equal_idonly'),
    )
    effects, interactions = [], []
    for seed, fold in sorted({(int(r['teacher_seed']), r['fold']) for r in rows}):
        for name, a, b in contrasts:
            left, right = lookup.get((seed, fold, a, 'ovr')), lookup.get((seed, fold, b, 'ovr'))
            if left is not None and right is not None:
                effects.append(dict(teacher_seed=seed, fold=fold, contrast=name, candidate=a, reference=b,
                    **{k + '_delta_candidate_minus_reference': left[k] - right[k] for k in METRICS}))
        names = ('equal_uniform', 'equal_sum', 'last_uniform', 'last_sum')
        parts = [lookup.get((seed, fold, name, 'ovr')) for name in names]
        if all(p is not None for p in parts):
            a, b, c, d = parts
            interactions.append(dict(teacher_seed=seed, fold=fold,
                definition='(equal_complete-equal_absolute)-(last_complete-last_absolute); descriptive, not a significance test',
                **{k + '_difference_of_differences': (a[k] - b[k]) - (c[k] - d[k]) for k in METRICS}))
    return effects, interactions


def run(args):
    import numpy as np
    import torch
    rt = runtime()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.device == 'cpu' and args.mode not in ('check', 'smoke'):
        raise RuntimeError('Strict historical replay and full training require CUDA')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = rt.Progress(ROOT / 'preflight')
        with progress.heartbeat('verify_pinned_development_inputs_no_final_scoring'):
            inputs = rt.BaselineInputs()
            references = reference_audit()
            references.update(inputs.origin_hashes)
            pairs = all_pairs(Counter(r['label'] for r in inputs.by_seed[2027].base.rows['train_aux']))
            if [list(p) for p in pairs[:3]] != inputs.heldouts:
                raise RuntimeError('Original three folds were changed')
        if args.mode == 'check':
            inputs.verify_unchanged()
            progress.update('checked', status='complete', planned=planned('full'))
            print('CHECK OK: 34 new heads; 24 historical replays; 4 normalized fits; final roles CLOSED', flush=True)
            return
        if shutil.disk_usage(PROJECT).free < 2_000_000_000:
            raise RuntimeError('Need >=2 GB free; will not delete historical artifacts')
        args.epochs, args.batch_size = (2, 32) if args.mode == 'smoke' else (50, 256)
        seeds, folds, arms = matrix(args.mode)
        sources = snapshot_sources(inputs, rt)
        source_paths = [*HERE.glob('*.py'), HERE / 'SPEC.md', PROJECT / 'scripts/run_experiment_closure.sh']
        sources.update({str(p.relative_to(PROJECT)): sha(p) for p in source_paths})
        protocol = dict(version='experiment-closure-v1', date='2026-11-16', mode=args.mode,
            seeds=list(seeds), folds=list(folds), all_holdouts=[list(p) for p in pairs],
            arms=arms_json(args.mode), epochs=args.epochs, head_seed=HEAD_SEED,
            batch_size=args.batch_size, lr=.001, weight_decay=.01, planned=planned(args.mode),
            threshold='dev_threshold ID-only linear .05 score quantile', coverages=list(COVERAGES),
            source_hashes=sources, reference_hashes=references,
            final_test_read=False, v24_read=False, backbone_trained=False,
            torch_version=str(torch.__version__), numpy_version=np.__version__, device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else None)
        prefix = '' if args.mode == 'full' else args.mode + '_'
        out = ROOT / (prefix + digest(protocol)[:16])
        out.mkdir(exist_ok=True)
        rt.freeze_json(out / 'protocol.json', protocol)
        rt.write_json(pointer(args.mode), dict(output=str(out), pid=os.getpid()))
        if (out / 'COMPLETE.json').exists():
            verify_output(out); print('ALREADY COMPLETE AND VERIFIED', out, flush=True); return
        progress = rt.Progress(out)
        table, mechanisms, risks, curves, job = [], [], [], [], 0
        total_jobs = planned(args.mode)['new_heads']
        try:
            for seed in seeds:
                with progress.heartbeat('load_development_caches', teacher_seed=seed):
                    parents, views, banks, audit = rt.load_development(inputs, seed, args.mode == 'smoke', progress)
                rt.write_json(out / f'seed{seed}_cache_audit.json', audit)
                initial = inputs.by_seed[seed].base.ck['teacher_head']
                teacher = rt.LinearTeacher(initial, args.device)
                stat = {} if args.mode == 'replay' else fit_statistical(rt, parents, views, banks, seed,
                    out / f'statistics/seed{seed}', digest(protocol), progress)
                for fold in folds:
                    prepared = rt.prepare_fold(inputs, seed, parents, banks, fold, args.mode == 'smoke') if fold in STANDARD_FOLDS else prepare_extra(rt, inputs, seed, parents, banks, fold)
                    data, arrays, rows, audit = prepared
                    guard_roles(data, arrays)
                    if len(set(data['train_aux']['names'])) != 8 or len(set(arrays['dev_ood']['names'])) != 2:
                        raise RuntimeError('Expected eight auxiliary training labels and two heldout labels')
                    folder = out / f'seed{seed}' / fold
                    rt.write_json(folder / 'data_audit.json', audit)
                    predictions = {r: rt.logits(teacher, arrays[r]['features'], args.device).argmax(1) for r in EVAL_ROLES}
                    equal_data, equal_eval = view(rt, data, banks, views, 'equal'), view(rt, arrays, banks, views, 'equal')
                    center_history = None
                    for arm in arms[fold]:
                        training, evaluation = (equal_data, equal_eval) if arm.route == 'equal' else (data, arrays)
                        target = folder / arm.name
                        origin = 'technical_smoke_only' if args.mode == 'smoke' else 'new_50epoch_development_head'
                        if arm.replay:
                            checkpoint, old_metrics = reference_files(seed, fold, arm)
                            ck = rt.load_torch(checkpoint)
                            if any(ck.get(k) != v for k, v in dict(teacher_seed=seed, head_seed=HEAD_SEED,
                                    fold=fold, arm=arm.replay, batch_size=256, epoch=50).items()):
                                raise RuntimeError('Historical checkpoint identity mismatch')
                            if ck.get('initial_sha256', rt.tensor_digest(initial)) != rt.tensor_digest(initial):
                                raise RuntimeError('Historical Teacher initialization mismatch')
                            check_history(ck['history'], center_history, 50)
                            if center_history is None:
                                center_history = ck['history']
                            model = rt.LinearHead(768, 36).to(args.device)
                            model.load_state_dict(ck['state']); model.eval()
                            origin = 'strict_historical_checkpoint_replay'
                        else:
                            tensors = (torch.as_tensor(training['train_id']['features'], device=args.device),
                                torch.as_tensor(training['train_id']['labels'], dtype=torch.long, device=args.device),
                                torch.as_tensor(training['train_aux']['features'], device=args.device),
                                rt.sqrt_inverse_weights(training['train_id']['labels'], 36, args.device), training['train_aux']['names'])
                            identity = dict(run_hash=digest(protocol), teacher_seed=seed, fold=fold,
                                method=arm.name, family=arm.family, feature_route=arm.route,
                                absolute_weight=arm.absolute, uniform_weight=arm.uniform,
                                initial_sha256=rt.tensor_digest(initial), head_seed=HEAD_SEED,
                                batch_size=args.batch_size, epochs=args.epochs)
                            model, history = train_head(rt, arm, tensors, initial, target, identity,
                                center_history, args, progress, job, total_jobs)
                            job += 1
                            if center_history is None:
                                center_history = history
                            del tensors
                        with progress.heartbeat('evaluate_head_development_only', teacher_seed=seed, fold=fold, method=arm.name):
                            ms = evaluate(rt, model, evaluation, arrays, rows, predictions, inputs,
                                          arm, target, seed, fold, origin)
                            diag, packed = head_diagnostics(rt, model, training, evaluation, arrays, seed, fold, arm, target)
                        mechanisms.extend(diag)
                        if arm.replay:
                            checks = {s: metric_parity(ms[s], read_json(old_metrics[s])) for s in arm.scores}
                            rt.write_json(target / 'replay_audit.json', dict(checkpoint=str(checkpoint),
                                sha256=sha(checkpoint), maximum_metric_tolerance=1e-9, deltas=checks))
                            print('REPLAY PASS', seed, fold, arm.name, flush=True)
                        for score, m in ms.items():
                            table.append(row(seed, fold, arm, score, m, origin, args.epochs))
                            scores = {r: packed[r + '_' + score + '_scores'] for r in EVAL_ROLES}
                            export_risk_and_curves(rt, m, scores, predictions, arrays, inputs,
                                dict(teacher_seed=seed, fold=fold, method=arm.name, score=score), risks, curves)
                        rt.write_csv(out / 'summary.csv', table)
                        del model, packed
                    for route, values in stat.items():
                        scores = {r: np.array([values[str(p)] for p in arrays[r]['paths']]) for r in EVAL_ROLES}
                        m = rt.operating_metrics(scores, predictions, arrays, inputs, .95)
                        from closure_spec import Arm
                        arm = Arm(route + '_maha_pp_lw', 'statistical', 0., 0., route=route)
                        dest = folder / arm.name
                        rt.write_json(dest / 'metrics.json', m)
                        rt.save_npz(dest / 'dev_scores.npz', {
                            r + '_' + k: v for r in EVAL_ROLES for k, v in dict(scores=scores[r],
                                prediction=predictions[r], labels=arrays[r]['labels'], names=arrays[r]['names'],
                                paths=arrays[r]['paths'], groups=np.array([x['source_group'] for x in rows[r]])).items()})
                        table.append(row(seed, fold, arm, 'negative_distance', m, 'Train_ID_only_normalized_covariance_fit', 0))
                        export_risk_and_curves(rt, m, scores, predictions, arrays, inputs,
                            dict(teacher_seed=seed, fold=fold, method=arm.name, score='negative_distance'), risks, curves)
                    rt.write_csv(out / 'summary.csv', table)
                    del data, arrays, equal_data, equal_eval
                    if args.device == 'cuda':
                        torch.cuda.empty_cache()
                del teacher, parents, views, banks, stat
                with progress.heartbeat('verify_immutable_ancestors', teacher_seed=seed):
                    inputs.verify_unchanged()
            if job != total_jobs or len(table) != planned(args.mode)['total_rows']:
                raise RuntimeError('Incomplete experiment matrix')
            validate_rows(table, args.mode)
            render(rt, out, table, mechanisms, risks, curves, args.mode)
            for path, expected in references.items():
                if sha(path) != expected:
                    raise RuntimeError('Read-only reference changed: ' + path)
            for rel, expected in sources.items():
                if sha(inside(PROJECT, rel)) != expected:
                    raise RuntimeError('Frozen source changed while running: ' + rel)
            with progress.heartbeat('hash_completed_outputs'):
                artifacts = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
                    if p.is_file() and not p.name.endswith('.partial')
                    and p.name not in ('progress.json', 'COMPLETE.json', 'FAILED.json')}
            progress.update('complete', status='complete', percent=100., new_heads=job,
                rows=len(table), final_test_read=False, v24_read=False)
            rt.write_json(out / 'COMPLETE.json', dict(status='experiment_closure_complete', mode=args.mode,
                protocol_sha256=sha(out / 'protocol.json'), rows=len(table), new_heads=job,
                final_test_read=False, v24_read=False, backbone_trained=False,
                artifacts=artifacts, volatile_exclusions=['progress.json', 'FAILED.json']))
            verify_output(out)
            print('COMPLETE AND VERIFIED', out, flush=True)
        except BaseException as exc:
            rt.write_json(out / 'FAILED.json', dict(error=repr(exc), resumable=True,
                final_test_read=False, v24_read=False, backbone_trained=False))
            raise


def status():
    for mode in ('full', 'smoke', 'replay'):
        if not pointer(mode).exists():
            continue
        out = latest(mode)
        print(mode, out, flush=True)
        for name in ('progress.json', 'FAILED.json', 'COMPLETE.json'):
            if (out / name).exists():
                value = read_json(out / name)
                print(name, {k: v for k, v in value.items() if k != 'artifacts'}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    for name in ('check-only', 'smoke', 'replay-only', 'status', 'verify'):
        group.add_argument('--' + name, action='store_true')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = p.parse_args()
    if args.status:
        status(); return
    if args.verify:
        mode = next((m for m in ('full', 'replay', 'smoke') if pointer(m).exists()), None)
        if mode is None:
            raise RuntimeError('No result to verify')
        print('VERIFIED', latest(mode), verify_output(latest(mode))['mode'], flush=True); return
    args.mode = 'check' if args.check_only else 'smoke' if args.smoke else 'replay' if args.replay_only else 'full'
    run(args)


if __name__ == '__main__':
    main()
