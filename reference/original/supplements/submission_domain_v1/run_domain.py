#!/usr/bin/env python
"""P2-B mineral-domain system comparison on the locked development cohorts."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import time
import numpy as np
import scipy
import sklearn
import torch
import torchvision

from m14_inputs import DomainInputs, PROJECT, P2A, RESNET_SHA, FOLDS, SEEDS, ROLES, LAYER
from m14_cache import load_features
from m14_fit import GRID, select_nested, literal_model, score_diagnostics
from domain import rbf_decision
from closure_method import known_scores
from confirmation import operating_metrics
from run_p2 import packed_selection, metric_replay
from run_xmix import Progress, FIELDS, write_csv, verify_artifacts, safe_child
from common import sha, digest, read_json, write_json, freeze_json, load_npz, save_npz
from mineral_ftof.submission_eval import evaluate, fpr_at_95, paired_group_far_ci

HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/submission_domain_dev_v1'
SPEC = PROJECT / 'specs/submission_closure_v2/P2B_MINERAL_DOMAIN.md'
METHODS = ('resnet_msp', 'resnet_energy', 'm14_nested', 'm14_literal')
KEYS = (*FIELDS, 'micro_far', 'worst_class_far', 'tail_acceptance', 'id_macro_correct_accepted')


def native_metrics(scores, pred, arrays, inputs):
    # evaluate uses >=. The next positive FP64 number implements strict >0,
    # including the important case of many exactly-zero decision scores.
    alias = dict(threshold_id='dev_threshold', test_id='dev_id', dev_ood='dev_ood')
    m = evaluate({a: scores[b] for a, b in alias.items()},
        {a: pred[b] for a, b in alias.items()}, {a: arrays[b] for a, b in alias.items()},
        inputs.classes, inputs.counts, np.nextafter(0., np.inf), 'dev_ood')
    m['macro_far_at_id95_roc'] = float(np.mean([fpr_at_95(scores['dev_id'],
        scores['dev_ood'][arrays['dev_ood']['names'] == c]) for c in np.unique(arrays['dev_ood']['names'])]))
    m.update(declared_threshold=0., acceptance_rule='decision_function > 0',
             target_calibration_coverage=None)
    return m


def result_row(method, seed, fold, m, native=False):
    return dict(method=method, backbone='DINOv2-B/14' if method == 'equal_uniform' else 'ResNet50',
        backbone_seed=seed, fold=fold, operating_point='native_strict_0' if native else 'ID95_calibrated',
        auxiliary_usage='OvR training' if method == 'equal_uniform' else
            'nested hyperparameter selection only' if method == 'm14_nested' else 'none',
        **{k: m[k] for k in FIELDS}, micro_far=m['micro_far'], worst_class_far=m['worst_class_far'],
        tail_acceptance=m['id_groups_macro']['tail']['acceptance'],
        id_macro_correct_accepted=m['id_macro_correct_accepted'])


def evaluate_and_save(folder, method, seed, fold, scores, pred, arrays, inputs):
    m = operating_metrics(scores, pred, arrays, inputs, .95)
    m.update(evidence_level='P2-B development system comparison; NOT final evaluation',
             method=method, backbone_seed=seed, classifier='native ResNet' if seed == 2026 else 'frozen DINO Teacher')
    write_json(folder / 'metrics.json', m)
    write_json(folder / 'threshold.json', dict(value=m['threshold'], fitted_role='dev_threshold ID only',
        target_coverage=.95, population_guarantee=False, acceptance_rule='score >= threshold'))
    save_npz(folder / 'dev_scores.npz', {r + '_' + k: v for r in ROLES for k, v in dict(
        scores=scores[r], prediction=pred[r], paths=arrays[r]['paths'], names=arrays[r]['names']).items()})
    write_json(folder / 'score_diagnostics.json', {r: score_diagnostics(scores[r], m['threshold']) for r in ROLES})
    return m, result_row(method, seed, fold, m)


def cohort_audit(inputs, bank, aux, arrays, rows):
    get = lambda rr: {r['relative_path'] for r in rr}
    groups = {r: {x['source_group'] for x in rows[r]} for r in ROLES}
    if groups['dev_threshold'] & groups['dev_id']:
        raise RuntimeError('Development calibration/evaluation filename groups overlap')
    hashes = dict(train_bank={inputs.expected_hashes['train_id'][str(p)] for p in bank['paths']},
        selection_aux={inputs.expected_hashes['train_aux'][str(p)] for p in aux['paths']})
    for role in ROLES:
        source = 'train_aux' if role == 'dev_ood' else 'calibration_id'
        hashes[role] = {inputs.expected_hashes[source][str(p)] for p in arrays[role]['paths']}
    overlaps = {}
    for fit in ('train_bank', 'selection_aux', 'dev_threshold'):
        for evaluation in ('dev_id', 'dev_ood'):
            overlaps[fit + '__' + evaluation] = len(hashes[fit] & hashes[evaluation])
    if any(overlaps.values()):
        raise RuntimeError('Development fit/evaluation byte duplication')
    return dict(counts={r: len(a['paths']) for r, a in arrays.items()},
        paths_sha256={r: digest(a['paths'].tolist()) for r, a in arrays.items()},
        selection_auxiliary_rows=len(aux['paths']), selection_auxiliary_species=sorted(set(aux['names'])),
        heldout_species=sorted(set(arrays['dev_ood']['names'])), byte_overlaps=overlaps,
        calibration_evaluation_filename_group_overlap=0,
        note='Filename groups do not certify independent physical specimens.')


def render(out, table, native, effects, finished, smoke):
    write_csv(out / 'summary.csv', table)
    write_csv(out / 'native_workpoints.csv', native)
    write_csv(out / 'comparison_effects.csv', effects)
    write_json(out / 'decision.json', dict(stage='P2-B mineral-domain development comparison',
        smoke=smoke, finished_folds=finished, domain_development_complete=len(finished) == 3 and not smoke,
        final_method_confirmed=False, historical_operating_gate_passed=False,
        final_test_read=False, backbone_trained=False, automatic_full_training=False,
        next_step='SMOKE_ONLY' if smoke else 'REVIEW_DOMAIN_RESULTS_THEN_P3_AND_P4_FREEZE'))
    lines = ['# P2-B 矿物领域同协议开发对照', '',
        '技术smoke：抽样数据仅验证流程，不用于性能结论。' if smoke else
        '固定开发三折；ResNet一个训练种子，主候选两个微调种子。三折共享ID，不作为独立总体重复。', '',
        '|方法|seed|fold|macro FAR↓|AUROC↑|K+1 F1↑|ID接受率|尾类接受率|',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['method']}|{r['backbone_seed']}|{r['fold']}|{r['macro_far']:.4f}|"
              f"{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|"
              for r in table]
    lines += ['', '主比较使用m14_nested；m14_literal为字面公式假设附表，所有结果保留。',
        'm14_nested只用内层Train-ID与本折允许的8类辅助矿物选参；选定后整个7200 bank重拟合。',
        'StandardScaler后的scale和1/d通常等价，4个名义配置不能声称4个独立带宽。',
        '原生OCSVM零阈值另见native_workpoints.csv；零接受时accepted_id_error为null，不能解释为零错误。',
        '同ResNet的MSP/Energy控制与原生ResNet分类均公开；跨骨干的差值不能归因为单一模块。',
        'ResNet N=1，不输出±0；DINO两个seed逐fold报告mean/sample SD，不能当新增独立训练。',
        'bootstrap是固定模型/阈值/类别下的图像分组抽样不确定性，不是训练随机性。',
        'Ji等原文使用Keras/TensorFlow；本轮PyTorch适配不等于作者代码完整复现。',
        '负结果、并列/常数分数、数值退化及旧ID/尾类保护失败均保留。正式评价尚待冻结。']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_experiment(inputs, args, out, token, progress):
    features = load_features(inputs, out, token, args, progress)
    bank = features['train_bank']
    write_json(out / 'nested_ID_split.json', inputs.split_audit)
    formula, meta = literal_model(bank, out / 'literal_fit', token, progress)
    write_json(out / 'literal_fit/diagnostics.json', meta)
    table, native, effects, finished = [], [], [], []
    for fold in FOLDS:
        dest = out / fold
        aux, arrays, rows = inputs.fold_roles(fold, features)
        freeze_json(dest / 'cohort_audit.json', cohort_audit(inputs, bank, aux, arrays, rows))
        model, fit, selection = select_nested(inputs, fold, bank, aux, dest / 'nested_fit', token, progress)
        pred = {r: a['logits'].argmax(1) for r, a in arrays.items()}
        metrics, scores_all, domain_rows = {}, {}, {}
        for name in METHODS:
            progress.update('evaluate_domain', fold=fold, method=name)
            if name.startswith('resnet_'):
                scores = {r: known_scores(a['logits'], name[7:]) for r, a in arrays.items()}
            else:
                svm = model if name == 'm14_nested' else formula
                scores = {r: rbf_decision(svm, a['features'], progress=progress,
                    description=f'{fold}_{name}_{r}') for r, a in arrays.items()}
            m, row = evaluate_and_save(dest / name, name, 2026, fold, scores, pred, arrays, inputs)
            table.append(row)
            metrics[name], scores_all[name], domain_rows[name] = m, scores, row
            if name.startswith('m14_'):
                nm = native_metrics(scores, pred, arrays, inputs)
                write_json(dest / name / 'native_metrics.json', nm)
                native.append(result_row(name, 2026, fold, nm, True))
        for seed in SEEDS:
            source = P2A / f'seed{seed}' / fold / 'equal_uniform'
            scores, predictions = packed_selection(load_npz(source / 'dev_scores.npz'), arrays)
            folder = dest / f'dino_seed{seed}'
            m, row = evaluate_and_save(folder, 'equal_uniform', seed, fold, scores, predictions, arrays, inputs)
            if not args.smoke:
                metric_replay(m, source)
            write_json(folder / 'provenance.json', dict(source=str(source), source_scores_reused=True,
                same_evaluation_paths=True, score_sha256=sha(source / 'dev_scores.npz')))
            table.append(row)
            ci = {}
            with progress.heartbeat('conditional_FAR_comparisons', fold=fold, dino_seed=seed):
                for name in METHODS:
                    ref = domain_rows[name]
                    effects.append(dict(fold=fold, candidate='equal_uniform', candidate_seed=seed,
                        reference=name, reference_seed=2026, comparison='cross-backbone system-level',
                        **{k + '_delta_candidate_minus_reference':
                           None if row[k] is None or ref[k] is None else row[k] - ref[k] for k in KEYS}))
                    ci[name] = paired_group_far_ci(
                        scores_all[name]['dev_ood'] >= metrics[name]['threshold'],
                        scores['dev_ood'] >= m['threshold'], arrays['dev_ood']['names'],
                        np.array([r['source_group'] for r in rows['dev_ood']]),
                        repeats=100 if args.smoke else 2000, seed=2718)
            write_json(folder / 'conditional_far_ci.json', ci)
        finished.append(fold)
        render(out, table, native, effects, finished, args.smoke)
        progress.update('fold_complete', fold=fold, completed_folds=len(finished), total_folds=3)
    if (len(table), len(native), len(effects)) != (18, 6, 24):
        raise RuntimeError('Incomplete fixed domain matrix')
    if not args.smoke:
        write_csv(out / 'main_comparison.csv', [r for r in table if r['method'] != 'm14_literal'])
        means = []
        for fold in FOLDS:
            pair = [r for r in table if r['fold'] == fold and r['method'] == 'equal_uniform']
            q = dict(method='equal_uniform', fold=fold, n_finetuning_seeds=2)
            for key in KEYS:
                values = np.array([r[key] for r in pair], dtype=float)
                q[key + '_mean'], q[key + '_sample_sd'] = float(values.mean()), float(values.std(ddof=1))
            means.append(q)
        write_csv(out / 'dino_two_seed_summary.csv', means)


def verify_result(out):
    p = read_json(out / 'protocol.json')
    if out.name != ('smoke_' if p['smoke'] else '') + digest(p)[:16]:
        raise RuntimeError('P2-B protocol identity differs')
    for rel, expected in {**p['ancestor_sources'], **p['sources']}.items():
        if sha(safe_child(PROJECT, rel)) != expected:
            raise RuntimeError('Locked P2-B source changed: ' + rel)
    for path, expected in p['origins'].items():
        if sha(Path(path)) != expected:
            raise RuntimeError('Pinned origin changed: ' + path)
    c = read_json(out / 'COMPLETE.json')
    verify_artifacts(out, c)
    print('VERIFIED', out, 'artifacts=', len(c['artifacts']), flush=True)


def status(verify=False):
    found = False
    for filename in ('LATEST_SMOKE.json', 'LATEST_RUN.json'):
        if not (ROOT / filename).exists():
            continue
        found = True
        q = read_json(ROOT / filename)
        out = safe_child(ROOT, Path(q['output']).name)
        print(filename, q, flush=True)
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
            raise RuntimeError('P2-B run incomplete')
    if not found:
        print('No P2-B experiment yet.', flush=True)
    if (ROOT / 'preflight/progress.json').exists():
        print('preflight', (ROOT / 'preflight/progress.json').read_text(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    for name in ('status', 'verify', 'smoke', 'check-only'):
        mode.add_argument('--' + name, action='store_true')
    args = ap.parse_args()
    if args.status or args.verify:
        status(args.verify)
        return
    args.device, args.extract_batch, args.workers = 'cuda', 128, 4
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True  # Match the pinned legacy ResNet cache.
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if shutil.disk_usage(PROJECT).free < 1_000_000_000:
        raise RuntimeError('Need 1GB free reserve; no automatic cleanup')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = Progress(ROOT / 'preflight')
        with preflight.heartbeat('verify_pinned_development_inputs'):
            inputs = DomainInputs(args.smoke)
        if args.check_only:
            load_features(inputs, ROOT / 'preflight', 'check-only', args, preflight, probe_only=True)
            preflight.update('check_complete', status='complete', final_test_read=False)
            print('CHECK OK: pinned inputs and batch128 mean-abs/logit replay', flush=True)
            return
        files = [*sorted(HERE.glob('*.py')), SPEC, PROJECT / 'scripts/run_p2_domain.sh']
        protocol = dict(version='submission-domain-dev-v1', smoke=args.smoke,
            sources={str(p.relative_to(PROJECT)): sha(p) for p in files},
            ancestor_sources=inputs.locked_sources, origins=inputs.origin_hashes,
            resnet_sha256=RESNET_SHA, resnet_seed=2026, dino_seeds=list(SEEDS),
            P2A_parent=str(P2A), folds=list(FOLDS), holdouts=inputs.heldouts,
            row_hashes={r: digest(rr) for r, rr in inputs.rows.items()}, nested_ID_split=inputs.split_audit,
            methods=list(METHODS), grid=[list(x) for x in GRID], primary_domain='m14_nested',
            literal=dict(nu=.5, gamma=2048., standardize=False, nu_is_assumption=True),
            layer=LAYER, aggregation='mean(abs(raw_conv_output))', convolution_count=49,
            extraction=dict(batch=128, workers=4, resize=232, crop=224,
                recipe='ResNet50_Weights.IMAGENET1K_V2.transforms()', cuDNN_TF32=True,
                matmul_TF32=False, deterministic_cuDNN=True, probe_padding_only=True),
            threshold='dev_threshold ID95; native OCSVM strict >0 separately',
            selection='inner Train-ID validation vs allowed eight Aux species macro AUROC; grid-order tie<=1e-12',
            neural_training=False, final_test_read=False, automatic_full_training=False,
            new_aux_inventory=inputs.new_aux_inventory,
            versions=dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))
        token = digest(protocol)
        out = ROOT / (('smoke_' if args.smoke else '') + token[:16])
        out.mkdir(exist_ok=True)
        freeze_json(out / 'protocol.json', protocol)
        write_json(ROOT / ('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),
                   dict(output=str(out), pid=os.getpid()))
        preflight.update('preflight_complete', status='complete', output=str(out))
        if (out / 'COMPLETE.json').exists():
            verify_result(out)
            return
        began, progress = time.monotonic(), Progress(out)
        try:
            run_experiment(inputs, args, out, token, progress)
            with progress.heartbeat('verify_all_sources_and_outputs'):
                inputs.verify_unchanged()
                for rel, expected in protocol['sources'].items():
                    if sha(PROJECT / rel) != expected:
                        raise RuntimeError('P2-B source changed during run')
                if (out / 'FAILED.json').exists():
                    (out / 'FAILED.json').rename(out / f'RESOLVED_FAILURE_{time.time_ns()}.json')
                artifacts = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()
                    and p.name not in ('COMPLETE.json', 'progress.json') and not p.name.endswith('.partial')}
                write_json(out / 'COMPLETE.json', dict(status='smoke_complete' if args.smoke else
                    'p2b_mineral_domain_development_complete', seconds=time.monotonic() - began,
                    summary_rows=18, native_rows=6, comparison_rows=24,
                    backbone_trained=False, final_test_read=False, artifacts=artifacts))
            progress.update('complete', status='complete', output=str(out), seconds=time.monotonic() - began)
            print('RESULT', out / 'REPORT.md', flush=True)
        except BaseException as exc:
            write_json(out / 'FAILED.json', dict(type=type(exc).__name__, message=str(exc), time=time.time()))
            progress.update('failed', status='failed', error=str(exc))
            raise


if __name__ == '__main__':
    main()
