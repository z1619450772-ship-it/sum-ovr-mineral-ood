#!/usr/bin/env python
"""P1 second LoRA seed3407: nine missing heads plus two-seed summaries."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from second_inputs import (SecondInputs, load_development, PROJECT, FOLDS, ROLES,
                           TEACHER_SEED, HEAD_SEED, tensor_digest, MIX_PARENT,
                           CONFIRM_PARENT, FIRST_STAGE, control_source)
from second_method import TRAIN_ARMS, WEIGHTS, equal_view, train_head
from run_loss import diagnose, save_evaluation
from closure_method import known_scores
from confirmation import operating_metrics, acceptance_diagnostics
from run_confirmation import prepare, LinearTeacher
from run_xmix import Progress, FIELDS, logits, write_csv, verify_artifacts, safe_child
from common import read_json, write_json, freeze_json, sha, digest, load_npz, save_npz, load_torch
from mineral_ftof.submission_eval import paired_group_far_ci

HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/submission_loss_seed3407_dev_v1'
SPEC = PROJECT / 'specs/submission_closure_v2/P1_LOSS_SEED3407.md'
METHODS = ('equal_idonly', 'equal_uniform_only', 'equal_sum', 'equal_uniform', 'last_uniform')
CONTRASTS = (
    ('absolute_given_uniform', 'equal_uniform_only', 'equal_uniform'),
    ('uniform_given_absolute', 'equal_sum', 'equal_uniform'),
    ('exposure_vs_idonly', 'equal_idonly', 'equal_uniform'),
    ('absolute_without_uniform', 'equal_idonly', 'equal_sum'),
    ('uniform_without_absolute', 'equal_idonly', 'equal_uniform_only'),
    ('multi_layer', 'last_uniform', 'equal_uniform'),
)


def result_row(fold, name, metrics, origin):
    exposure = name != 'equal_idonly'
    abs_weight, uni_weight = WEIGHTS.get(name, WEIGHTS['equal_uniform'])
    return dict(fold=fold, teacher_seed=TEACHER_SEED, head_seed=HEAD_SEED,
                method=name, origin=origin, auxiliary_exposure=exposure,
                absolute_weight=abs_weight, uniform_weight=uni_weight,
                classifier='frozen_teacher', **{k: metrics[k] for k in FIELDS},
                micro_far=metrics['micro_far'], worst_class_far=metrics['worst_class_far'],
                tail_acceptance=metrics['id_groups_macro']['tail']['acceptance'],
                tail_correct_accepted=metrics['id_groups_macro']['tail']['correct_and_accepted'],
                id_macro_correct_accepted=metrics['id_macro_correct_accepted'])


def decision_for(finished, smoke):
    done = set(finished) == set(FOLDS)
    return dict(all_folds_finished=done, smoke=smoke, stage='P1 second LoRA seed; joint development evidence',
                teacher_seed=TEACHER_SEED, new_heads=9,
                historical_operating_gate_passed=False, final_method_confirmed=False,
                final_test_read=False, backbone_trained=False, automatic_full_training=False,
                next_step='SMOKE_ONLY' if smoke else
                    'REVIEW_TWO_SEED_ABLATIONS_AND_PREPARE_BASELINES' if done else
                    'IN_PROGRESS_NO_CONCLUSION',
                remaining=['current-protocol feature/domain baselines',
                           'frozen final evaluation', 'ID/tail tradeoff and data provenance disclosure'])


def render(out, table, effects, interactions, finished, smoke):
    write_csv(out / 'summary.csv', table)
    write_csv(out / 'ablation_effects.csv', effects)
    write_csv(out / 'loss_interactions.csv', interactions)
    write_json(out / 'decision.json', decision_for(finished, smoke))
    lines = ['# P1：等权表示上的2×2辅助损失消融', '',
             'SMOKE ONLY：新1轮头与旧25轮头只作技术检查，禁止性能比较。' if smoke else
             '固定Teacher/LoRA seed3407，头样本流3407；三折共享ID样本，属于开发证据。',
             '训练9个缺失头；equal_uniform/last_uniform按fold从seed3407的锁定开发父运行回放。', '',
             '|折|方法|辅助曝光|macro FAR↓|macro AUROC↑|K+1 F1↑|ID接受率|尾类接受率|',
             '|---|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['auxiliary_exposure']}|{r['macro_far']:.4f}|"
              f"{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|"
              f"{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '## 阅读说明', '',
              '- equal_uniform_only保留OvR ID损失，只去绝对负项；不是softmax-CE OE。',
              '- equal_idonly不转移或前向辅助特征；辅助索引只作样本流审计。',
              '- 消融差值为candidate−reference；FAR负值表示candidate更好。',
              '- conditional_far_ci.json采用reference−candidate，正值表示candidate更好；键名标注方向。',
              '- loss_interactions是f11−f10−f01+f00的描述性非加性，不是因果协同或显著性证明。',
              '- 逐方法在dev_threshold拟合自己的95%经验阈值；ROC ID95仅作描述。',
              '- logit诊断、饱和比例和分歧用于解释；不会自动换分数、调参数或选新方法。',
              '- 旧部署保护失败继续保留；本轮不读取正式Threshold-ID/Test-ID/Test-OOD/v24。',
              '- 完整结束后导出两个微调种子的配对汇总；仍需同协议传统/领域比较和最终评价。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')



def aggregate_two_seed(first_rows, second_rows, first_effects, second_effects):
    """Paired seed summaries, never pool folds as independent samples."""
    rows = [{**r, 'teacher_seed': int(r['teacher_seed']), 'head_seed': int(r['head_seed'])}
            for r in first_rows + second_rows]
    keys = [(f, m) for f in FOLDS for m in METHODS]
    summaries = []
    metric_keys = (*FIELDS, 'micro_far', 'worst_class_far', 'tail_acceptance',
                   'tail_correct_accepted', 'id_macro_correct_accepted')
    for fold, method in keys:
        pair = [r for r in rows if r['fold'] == fold and r['method'] == method]
        if (len(pair) != 2 or {r['teacher_seed'] for r in pair} != {2027, 3407}
                or {r['head_seed'] for r in pair} != {HEAD_SEED}):
            raise RuntimeError('Missing or mislabeled two-seed cell')
        q = dict(fold=fold, method=method, n_finetuning_seeds=2,
                 teacher_seeds='2027,3407', head_seed=HEAD_SEED)
        for key in metric_keys:
            v = np.array([float(r[key]) for r in pair])
            if not np.isfinite(v).all():
                raise RuntimeError('Invalid joint metric')
            q[key + '_mean'], q[key + '_sample_sd'] = float(v.mean()), float(v.std(ddof=1))
        summaries.append(q)
    if len(rows) != 30:
        raise RuntimeError('Unexpected two-seed matrix size')
    effects = [dict(teacher_seed=seed, head_seed=HEAD_SEED, **r)
               for seed, rr in ((2027, first_effects), (3407, second_effects)) for r in rr]
    effect_keys = [k for k in first_effects[0] if k not in ('fold', 'contrast', 'reference', 'candidate')]
    effect_summaries = []
    for fold in FOLDS:
        for label, reference, candidate in CONTRASTS:
            pair = [r for r in effects if r['fold'] == fold and r['contrast'] == label]
            if (len(pair) != 2 or {r['teacher_seed'] for r in pair} != {2027, 3407}
                    or any(r['reference'] != reference or r['candidate'] != candidate for r in pair)):
                raise RuntimeError('Two-seed contrast mapping differs')
            q = dict(fold=fold, contrast=label, reference=reference, candidate=candidate,
                     n_finetuning_seeds=2)
            for key in effect_keys:
                v = np.array([float(r[key]) for r in pair])
                if not np.isfinite(v).all():
                    raise RuntimeError('Invalid joint contrast')
                q[key + '_mean'], q[key + '_sample_sd'] = float(v.mean()), float(v.std(ddof=1))
            effect_summaries.append(q)
    flags = {}
    for label, _, _ in CONTRASTS:
        rr = [r for r in effects if r['contrast'] == label]
        if len(rr) != 6:
            raise RuntimeError('Incomplete fold/seed comparisons')
        flags[label] = dict(n_fold_seed_pairs=6,
            far_improves_all=all(float(r['macro_far_delta_candidate_minus_reference']) < 0 for r in rr),
            auroc_improves_all=all(float(r['macro_auroc_delta_candidate_minus_reference']) > 0 for r in rr),
            f1_improves_all=all(float(r['macro_f1_k1_delta_candidate_minus_reference']) > 0 for r in rr),
            matched_ID95_far_improves_all=all(
                float(r['macro_far_at_id95_roc_delta_candidate_minus_reference']) < 0 for r in rr))
    decision = dict(two_seed_matrix_complete=True, descriptive_contrasts=flags,
                    historical_operating_gate_passed=False, final_method_confirmed=False,
                    final_test_read=False,
                    scope='Two ID fine-tuning seeds, same DINOv2 pretraining; same reused development images.',
                    warning='Direction flags are descriptive, not significance tests or deployment promotion.')
    return rows, summaries, effects, effect_summaries, decision



def check_paired_roles(current, previous):
    """Check dev sample identity, not predictions, across fine-tuning seeds."""
    for role in ROLES:
        for key in ('paths', 'names'):
            if not np.array_equal(current[role][key], previous[role + '_' + key]):
                raise RuntimeError('Cross-seed development samples differ')


def write_two_seed_outputs(out, inputs):
    import csv
    first = FIRST_STAGE
    # The source tables are protected by the first-stage COMPLETE manifest.
    first_rows = list(csv.DictReader((first / 'summary.csv').open(encoding='utf-8')))
    first_effects = list(csv.DictReader((first / 'ablation_effects.csv').open(encoding='utf-8')))
    second_rows = list(csv.DictReader((out / 'summary.csv').open(encoding='utf-8')))
    second_effects = list(csv.DictReader((out / 'ablation_effects.csv').open(encoding='utf-8')))
    for fold in FOLDS:
        if read_json(out / fold / 'data_audit.json') != read_json(first / fold / 'data_audit.json'):
            raise RuntimeError('Development sample audit differs across LoRA seeds')
        for method in METHODS:
            a = load_npz(first / fold / method / 'dev_scores.npz')
            b = load_npz(out / fold / method / 'dev_scores.npz')
            check_paired_roles(
                {r: {k: b[r + '_' + k] for k in ('paths', 'names')} for r in ROLES}, a)
    raw, summaries, effects, delta, decision = aggregate_two_seed(
        first_rows, second_rows, first_effects, second_effects)
    for name, rr in (('two_seed_raw.csv', raw), ('two_seed_summary.csv', summaries),
                     ('two_seed_ablation_effects.csv', effects), ('two_seed_effect_summary.csv', delta)):
        write_csv(out / name, rr)
    write_json(out / 'two_seed_confirmation.json', decision)
    with (out / 'REPORT.md').open('a', encoding='utf-8') as f:
        f.write('\n## 两个微调种子的联合输出\n\n'
                'two_seed_summary.csv为各fold/方法的两种子均值与sample SD；'
                'two_seed_effect_summary.csv为先在种子内配对、再汇总的差值。'
                '三fold共享ID，不跨fold当独立数据合并。'
                '方向一致标记只描述结果，不能取代旧部署gate或宣布最终主方法确认。\n')


def replay(fold, arm, arrays, inputs, predictions, smoke):
    source = control_source(fold, arm)
    packed = load_npz(source / 'dev_scores.npz')
    scores = {}
    for role in ROLES:
        paths = packed[role + '_paths']
        lookup = {str(p): i for i, p in enumerate(paths)}
        if len(lookup) != len(paths):
            raise RuntimeError('Duplicated parent score path')
        ix = np.array([lookup[str(p)] for p in arrays[role]['paths']])
        if (not np.array_equal(packed[role + '_names'][ix], arrays[role]['names'])
                or not np.array_equal(packed[role + '_prediction'][ix], predictions[role])):
            raise RuntimeError('Parent class/Teacher replay mismatch')
        scores[role] = packed[role + '_scores'][ix]
    metrics = operating_metrics(scores, predictions, arrays, inputs, .95)
    if not smoke:
        old = read_json(source / 'metrics.json')
        for key in (*FIELDS, 'threshold', 'micro_far', 'worst_class_far', 'id_macro_correct_accepted'):
            if abs(metrics[key] - old[key]) > 1e-12:
                raise RuntimeError('Locked metric replay failed: ' + key)
        for group, values in metrics['id_groups_macro'].items():
            if any(abs(v - old['id_groups_macro'][group][k]) > 1e-12 for k, v in values.items()):
                raise RuntimeError('Group metric replay failed')
    ck = load_torch(source / 'latest.pt')
    parent = MIX_PARENT if fold != 'fold3' else CONFIRM_PARENT
    expected = digest(inputs.protocols[str(parent)])
    if (ck['epoch'] != 25 or ck['arm'] != arm or ck.get('head_seed', HEAD_SEED) != HEAD_SEED
            or ck['run_hash'] != expected or ck['fold'] != fold):
        raise RuntimeError('Expected pinned seed3407 25-epoch parent head')
    model = LinearTeacher(ck['state'], 'cuda')
    return metrics, scores, model, read_json(source / 'history.json'), str(source)



def run_screen(inputs, parents, views, banks, args, out, token, progress):
    initial = inputs.base.ck['teacher_head']
    original_hash = tensor_digest(initial)
    teacher = LinearTeacher(initial, args.device)
    fit = {r['relative_path']: bool(v) for r, v in
           zip(inputs.base.rows['calibration_id'], inputs.base.cal_fit)}
    split = SimpleNamespace(base=SimpleNamespace(rows=inputs.base.rows,
        cal_fit=np.array([fit[str(p)] for p in parents['calibration_id']['paths']])))
    table, effects, interactions, finished = [], [], [], []
    for j, fold in enumerate(FOLDS):
        folder = out / fold
        data, arrays, rows, audit = prepare(split, parents, banks, inputs.heldouts[j], False)
        freeze_json(folder / 'data_audit.json', audit)
        equal_data = {r: equal_view(a, banks, views) for r, a in data.items()}
        equal_eval = {r: equal_view(a, banks, views) for r, a in arrays.items()}
        predictions = {r: logits(teacher, a['features'], args.device).argmax(1)
                       for r, a in arrays.items()}
        metrics, scores, histories = {}, {}, {}
        for k, arm in enumerate(METHODS):
            dest = folder / arm
            origin = 'new_fixed_budget_head' if arm in TRAIN_ARMS else 'replayed_locked_development'
            if arm in TRAIN_ARMS:
                model, history = train_head(arm, equal_data, initial, dest, token, fold,
                                            args, progress, j * len(TRAIN_ARMS) + TRAIN_ARMS.index(arm))
                evaluation = equal_eval
                values = {r: logits(model, a['features'], args.device) for r, a in evaluation.items()}
                ss = {r: known_scores(z, 'ovr') for r, z in values.items()}
                m = operating_metrics(ss, predictions, arrays, inputs, .95)
            else:
                m, ss, model, history, source = replay(fold, arm, arrays, inputs, predictions, args.smoke)
                evaluation = arrays if arm == 'last_uniform' else equal_eval
                values = {r: logits(model, a['features'], args.device) for r, a in evaluation.items()}
                error = max(float(np.max(np.abs(known_scores(values[r], 'ovr') - ss[r]))) for r in ROLES)
                if error > 3e-6:
                    raise RuntimeError('Parent checkpoint score did not replay')
                write_json(dest / 'provenance.json', dict(source=source, scores_reused=True,
                           max_fp32_score_replay_error=error, parent_epochs=25))
            m.update(teacher_seed=TEACHER_SEED, head_seed=HEAD_SEED, method=arm,
                     auxiliary_exposure=arm != 'equal_idonly', classifier='frozen_teacher',
                     evidence_level='P1 second LoRA seed3407; reused development; NOT final evaluation')
            save_evaluation(dest, m, ss, predictions, arrays, values)
            auxiliary_features = (data['train_aux']['features'] if arm == 'last_uniform'
                                  else equal_data['train_aux']['features'])
            aux_z = logits(model, auxiliary_features, args.device)
            # Post-training diagnostics are not exposure for the ID-only model.
            write_json(dest / 'logit_diagnostics.json', dict(
                scope='Post-training descriptive distributions; never used for training/selection',
                train_aux=diagnose(aux_z),
                **{r: diagnose(values[r], predictions[r], m['threshold']) for r in ROLES}))
            metrics[arm], scores[arm], histories[arm] = m, ss, history
            table.append(result_row(fold, arm, m, origin))
            del model, aux_z, values
            render(out, table, effects, interactions, finished, args.smoke)
        reference = histories['equal_idonly']
        comparison_histories = {name: h for name, h in histories.items()
                                if not args.smoke or name in TRAIN_ARMS}
        for name, h in comparison_histories.items():
            if len(h) != len(reference):
                raise RuntimeError('Training duration mismatch: ' + name)
            for a, b in zip(reference, h):
                for key in ('optimizer_steps', 'id_order_sha256', 'aux_order_sha256'):
                    if a[key] != b[key]:
                        raise RuntimeError('Paired sample/budget mismatch: ' + name)
        write_json(folder / 'paired_budget_audit.json', dict(matched_arms=list(comparison_histories),
                   epochs=args.epochs, optimizer_steps=reference[-1]['optimizer_steps'],
                   initial_sha256=original_hash, all_id_streams_identical=True,
                   all_audit_aux_streams_identical=True,
                   idonly_auxiliary_stream_is_audit_only=True, idonly_auxiliary_training_forward=False,
                   smoke_parent_budget_not_compared=args.smoke))
        (folder / 'id_transitions').mkdir(parents=True, exist_ok=True)
        ci = {}
        groups = np.array([r['source_group'] for r in rows['dev_ood']])
        with progress.heartbeat('paired_effects_and_conditional_far_ci', fold=fold):
            for label, base, candidate in CONTRASTS:
                a, b = metrics[base], metrics[candidate]
                effects.append(dict(fold=fold, contrast=label, reference=base, candidate=candidate,
                    **{key + '_delta_candidate_minus_reference': b[key] - a[key]
                       for key in (*FIELDS, 'id_macro_correct_accepted')},
                    tail_acceptance_delta=b['id_groups_macro']['tail']['acceptance'] -
                                          a['id_groups_macro']['tail']['acceptance']))
                write_csv(folder / 'id_transitions' / (label + '.csv'), acceptance_diagnostics(
                    scores[base], scores[candidate], predictions, arrays, inputs.classes, (a, b)))
                ci[label] = paired_group_far_ci(scores[base]['dev_ood'] >= a['threshold'],
                    scores[candidate]['dev_ood'] >= b['threshold'], arrays['dev_ood']['names'], groups,
                    repeats=100 if args.smoke else 2000, seed=2718)
            write_json(folder / 'conditional_far_ci.json', ci)
        interactions.append(dict(fold=fold, formula='f11-f10-f01+f00; descriptive only',
            **{key: metrics['equal_uniform'][key] - metrics['equal_sum'][key] -
                    metrics['equal_uniform_only'][key] + metrics['equal_idonly'][key]
               for key in (*FIELDS, 'id_macro_correct_accepted')}))
        finished.append(fold)
        render(out, table, effects, interactions, finished, args.smoke)
        progress.update('fold_complete', fold=fold, completed_folds=len(finished), total_folds=3)
    if tensor_digest(initial) != original_hash:
        raise RuntimeError('Frozen Teacher mutated')
    if len(table) != 15 or len(effects) != 18 or len(interactions) != 3:
        raise RuntimeError('Incomplete ablation matrix')


def verify_result(out):
    protocol = read_json(out / 'protocol.json')
    if out.name != ('smoke_' if protocol['smoke'] else '') + digest(protocol)[:16]:
        raise RuntimeError('Result/protocol identity mismatch')
    for rel, expected in {**protocol['ancestor_sources'], **protocol['sources']}.items():
        if sha(safe_child(PROJECT, rel)) != expected:
            raise RuntimeError('Source changed: ' + rel)
    verify_artifacts(out, read_json(out / 'COMPLETE.json'))
    print('VERIFIED', out, flush=True)


def preflight_replay(inputs, device):
    """Validate full development roles and all three parent controls; no training."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix='p1_preflight_', dir='/tmp') as tmp:
        progress = Progress(Path(tmp))
        with progress.heartbeat('preflight_full_development_cache_replay'):
            parents, views, banks, _ = load_development(inputs, False, progress)
        fit = {r['relative_path']: bool(v) for r, v in
               zip(inputs.base.rows['calibration_id'], inputs.base.cal_fit)}
        split = SimpleNamespace(base=SimpleNamespace(rows=inputs.base.rows,
            cal_fit=np.array([fit[str(p)] for p in parents['calibration_id']['paths']])))
        teacher = LinearTeacher(inputs.base.ck['teacher_head'], device)
        for j, fold in enumerate(FOLDS):
            _, arrays, _, audit = prepare(split, parents, banks, inputs.heldouts[j], False)
            if audit != read_json(FIRST_STAGE / fold / 'data_audit.json'):
                raise RuntimeError('Development sample audit differs across LoRA seeds')
            check_paired_roles(arrays, load_npz(
                FIRST_STAGE / fold / 'equal_uniform/dev_scores.npz'))
            predictions = {r: logits(teacher, a['features'], device).argmax(1)
                           for r, a in arrays.items()}
            histories = []
            for arm in ('last_uniform', 'equal_uniform'):
                _, scores, model, history, _ = replay(fold, arm, arrays, inputs, predictions, False)
                ev = arrays if arm == 'last_uniform' else {
                    r: equal_view(a, banks, views) for r, a in arrays.items()}
                error = max(float(np.max(np.abs(known_scores(
                    logits(model, a['features'], device), 'ovr') - scores[r])))
                    for r, a in ev.items())
                if error > 3e-6:
                    raise RuntimeError('Full parent score replay failed')
                if len(history) != 25 or history[-1]['optimizer_steps'] != 8875:
                    raise RuntimeError('Unexpected parent training budget')
                histories.append(history)
                del model
            for h in histories[1:]:
                for a, b in zip(histories[0], h):
                    if any(a[k] != b[k] for k in
                           ('optimizer_steps', 'id_order_sha256', 'aux_order_sha256')):
                        raise RuntimeError('Full parent training streams differ')
            print('PREFLIGHT FOLD OK', fold, json.dumps(audit, ensure_ascii=False), flush=True)


def status(verify=False):
    found = False
    for name in ('LATEST_SMOKE.json', 'LATEST_RUN.json'):
        if not (ROOT / name).exists():
            continue
        found = True
        p = read_json(ROOT / name)
        out = safe_child(ROOT, Path(p['output']).name)
        print(name, json.dumps(p, ensure_ascii=False), flush=True)
        for rel in ('progress.json', 'FAILED.json', 'decision.json'):
            if (out / rel).exists():
                print(rel, (out / rel).read_text(), flush=True)
        if (out / 'COMPLETE.json').exists():
            if verify:
                verify_result(out)
            else:
                c = read_json(out / 'COMPLETE.json')
                print('COMPLETE', c['status'], 'seconds=', round(c['seconds'], 2), flush=True)
        elif verify:
            raise RuntimeError('Cannot verify incomplete run: ' + str(out))
    if not found:
        print('No P1 seed3407 loss run yet.', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    for flag in ('status', 'verify', 'check-only', 'smoke'):
        mode.add_argument('--' + flag, action='store_true')
    args = ap.parse_args()
    if args.status or args.verify:
        status(args.verify)
        return
    args.device = 'cuda'
    args.epochs, args.batch_size = (1, 32) if args.smoke else (25, 256)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('PREFLIGHT: P1 seed3407, nine small heads, seed3407 development caches only', flush=True)
    inputs = SecondInputs()
    if args.check_only:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for numeric full development preflight')
        preflight_replay(inputs, args.device)
        inputs.verify_unchanged()
        print('CHECK OK', dict(cuda=torch.cuda.is_available(), free_GB=shutil.disk_usage(PROJECT).free / 1e9,
              teacher_seed=TEACHER_SEED, head_seed=HEAD_SEED, new_heads=9,
              final_test_read=False, backbone_training=False), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU training')
    if shutil.disk_usage(PROJECT).free < 600_000_000:
        raise RuntimeError('Need 0.6GB reserve')
    files = [*sorted(HERE.glob('*.py')), SPEC, PROJECT / 'scripts/run_p1_loss_seed3407.sh']
    protocol = dict(version='submission-loss-seed3407-dev-v1', smoke=args.smoke,
        teacher_seed=TEACHER_SEED, head_seed=HEAD_SEED,
        sources={str(p.relative_to(PROJECT)): sha(p) for p in files},
        ancestor_sources=inputs.locked_sources, origins=inputs.origin_hashes,
        first_seed_parent=str(FIRST_STAGE), feature_parent=str(MIX_PARENT),
        confirmation_parent=str(CONFIRM_PARENT), seed_audit=inputs.seed_audit, folds=list(FOLDS),
        holdouts=inputs.heldouts, train_arms=list(TRAIN_ARMS), matrix=list(METHODS),
        loss_weights={k: list(v) for k, v in WEIGHTS.items()},
        epochs=args.epochs, batch_size=args.batch_size, lr=.001, weight_decay=.01,
        conditional_far_bootstrap_repeats=100 if args.smoke else 2000,
        threshold='ID-only dev_threshold empirical coverage .95; frozen per method',
        ID_only_auxiliary_forward=False, torch_version=str(torch.__version__), numpy_version=np.__version__,
        deterministic_algorithms=True, allow_tf32=False,
        final_test_read=False, backbone_trained=False, automatic_full_training=False)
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
        progress = Progress(out)
        began = time.monotonic()
        try:
            with progress.heartbeat('load_pinned_development_features'):
                parents, views, banks, audits = load_development(inputs, args.smoke, progress)
            write_json(out / 'cache_audit.json', audits)
            run_screen(inputs, parents, views, banks, args, out, token, progress)
            if not args.smoke:
                write_two_seed_outputs(out, inputs)
            with progress.heartbeat('verify_inputs_sources_and_outputs'):
                inputs.verify_unchanged()
                for rel, expected in protocol['sources'].items():
                    if sha(PROJECT / rel) != expected:
                        raise RuntimeError('Source changed during run: ' + rel)
                if (out / 'FAILED.json').exists():
                    (out / 'FAILED.json').rename(out / f'RESOLVED_FAILURE_{time.time_ns()}.json')
                artifacts = [p for p in out.rglob('*') if p.is_file()
                    and p.name not in ('COMPLETE.json', 'progress.json', 'FAILED.json')
                    and not p.name.endswith('.partial')]
                write_json(out / 'COMPLETE.json', dict(
                    status='smoke_complete' if args.smoke else 'p1_second_seed_development_complete',
                    seconds=time.monotonic() - began, summary_rows=15, effect_rows=18,
                    new_heads=9, final_test_read=False, backbone_trained=False,
                    artifacts={str(p.relative_to(out)): sha(p) for p in artifacts}))
            progress.update('complete', status='complete', output=str(out), seconds=time.monotonic() - began)
            print('RESULT', out / 'REPORT.md', flush=True)
        except BaseException as exc:
            write_json(out / 'FAILED.json', dict(type=type(exc).__name__, message=str(exc), time=time.time()))
            progress.update('failed', status='failed', error=str(exc))
            raise


if __name__ == '__main__':
    main()
