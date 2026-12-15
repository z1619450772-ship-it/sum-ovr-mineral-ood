#!/usr/bin/env python
"""Two-fold X-Maha-inspired feature-module screen; never opens final test data."""
from __future__ import annotations
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROOT = PROJECT/'results/xmix_dev_v1'
sys.path.insert(0, str(PROJECT/'supplements/patt_fc_v1'))
from patt_inputs import PattInputs, safe_child
from patt_fc import ROLES, guard_against, promotion_gate
from run_patt import assess, verify_artifacts, FIELDS
from common import (sha, digest, read_json, write_json, freeze_json, save_npz,
                    save_torch, load_torch, Progress)
from run import logits, write_csv
from method import SPECS, auxiliary_loss, sampling_probabilities
from mineral_ftof.models import LinearHead, sqrt_inverse_weights
from mineral_ftof.ovr import ovr_id_loss
from mineral_ftof.submission_eval import paired_group_far_ci
from xmix_method import (ARMS, PRIMARY, layer_weights, mix, contributions,
                         fit_maha, maha_score)
from xmix_cache import selection, image_inventory, extract_banks, locate


def paired_orders(n, names, epoch, batch):
    steps = math.ceil(n/batch)
    ids = np.random.default_rng(3407 + 100003*epoch).permutation(n)
    aux = np.random.default_rng(3408 + 100003*epoch).choice(len(names),
        steps*batch, replace=True, p=sampling_probabilities(names))
    return ids, aux


def train_head(arm, data, initial, out, token, fold, args, progress):
    out.mkdir(parents=True, exist_ok=True)
    model = LinearHead(768, 36).to(args.device)
    model.load_state_dict(initial)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history, first = [], 0
    if (out/'latest.pt').exists():
        ck = load_torch(out/'latest.pt')
        if ck['run_hash'] != token or ck['fold'] != fold or ck['arm'] != arm:
            raise RuntimeError('Resume checkpoint provenance mismatch')
        model.load_state_dict(ck['state']); opt.load_state_dict(ck['optimizer'])
        history, first = ck['history'], ck['epoch']
        if first != len(history) or not 0 <= first <= args.epochs:
            raise RuntimeError('Invalid resume epoch')
        print('RESUME', fold, arm, first, '/', args.epochs, flush=True)
    xi = torch.as_tensor(data['train_id']['features'], dtype=torch.float32, device=args.device)
    yi = torch.as_tensor(data['train_id']['labels'], dtype=torch.long, device=args.device)
    xa = torch.as_tensor(data['train_aux']['features'], dtype=torch.float32, device=args.device)
    weights = sqrt_inverse_weights(data['train_id']['labels'], 36, args.device)
    spec = next(s for s in SPECS if s['name'] == 'sum_uniform')
    steps = math.ceil(len(xi)/args.batch_size)
    for epoch in range(first, args.epochs):
        began = last = time.monotonic()
        ids, aux = paired_orders(len(xi), data['train_aux']['names'], epoch, args.batch_size)
        sums = np.zeros(3)
        model.train()
        for step in range(steps):
            ix = torch.as_tensor(ids[step*args.batch_size:(step+1)*args.batch_size], device=args.device)
            ax = torch.as_tensor(aux[step*args.batch_size:(step+1)*args.batch_size], device=args.device)
            li = ovr_id_loss(model(xi[ix]), yi[ix], weights)
            la, _ = auxiliary_loss(model(xa[ax]), spec, .05)
            loss = li + la
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite head loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Missing/nonfinite gradient')
            opt.step()
            sums += [float(loss.detach()), float(li.detach()), float(la.detach())]
            if time.monotonic()-last >= 15:
                progress.update('head_train_batch', fold=fold, arm=arm, epoch=epoch+1,
                    epochs=args.epochs, batch=step+1, batches=steps,
                    epoch_eta_seconds=round((time.monotonic()-began)/(step+1)*(steps-step-1), 1))
                last = time.monotonic()
        record = dict(epoch=epoch+1, loss=float(sums[0]/steps), id_loss=float(sums[1]/steps),
            aux_loss=float(sums[2]/steps), seconds=time.monotonic()-began,
            optimizer_steps=(epoch+1)*steps, id_order_sha256=digest(ids.tolist()),
            aux_order_sha256=digest(aux.tolist()))
        history.append(record)
        save_torch(out/'latest.pt', dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=opt.state_dict(), history=history, epoch=epoch+1, arm=arm, fold=fold, run_hash=token))
        write_json(out/'history.json', history)
        completed = ((int(fold[-1])-1)*3 + ARMS.index(arm))*args.epochs + epoch+1
        progress.update('head_epoch_complete', fold=fold, arm=arm,
            completed_epochs=completed, total_epochs=6*args.epochs,
            percent=round(100*completed/(6*args.epochs), 2),
            training_eta_seconds=round(np.mean([r['seconds'] for r in history[-3:]])*(6*args.epochs-completed), 1),
            **record)
    return model, history


def replace_features(array, banks, views, kind):
    if kind == 'last_uniform':
        return array  # Unmodified parent FP32: exact original baseline input.
    role, ix = locate(banks, array)
    return {**array, 'features':views[role][kind][ix]}


def save_evaluation(scores, predictions, arrays, rows, inputs, out, values=None):
    m = assess(scores, predictions, arrays, rows, inputs)
    write_json(out/'metrics.json', m)
    write_json(out/'threshold.json', dict(value=m['threshold'], coverage=.95,
        source='Calibration-ID/dev_threshold ONLY; per-method recalibration'))
    packed = {r+'_'+k:v for r in ROLES for k,v in dict(scores=scores[r],
        prediction=predictions[r], names=arrays[r]['names'], paths=arrays[r]['paths']).items()}
    if values is not None:
        packed.update({r+'_logits':v for r,v in values.items()})
    save_npz(out/'dev_scores.npz', packed)
    return m


def save_explanations(model, arrays, rows, banks, alpha, values, scores, m, predictions,
                      inputs, out):
    w = model.linear.weight.detach().cpu().numpy()
    b = model.linear.bias.detach().cpu().numpy()
    evidence = []
    max_error = 0.
    for role in ROLES:
        bank_role, indices = locate(banks, arrays[role])
        bank = banks[bank_role]
        for start in range(0, len(indices), 512):
            ix = indices[start:start+512]
            z = values[role][start:start+512]
            expert = z.argmax(axis=1)
            terms, reconstructed = contributions(bank['unit'][ix], bank['norm'][ix], alpha, w, b, expert)
            error = np.abs(reconstructed-z.max(axis=1))
            if not np.allclose(reconstructed, z.max(axis=1), atol=3e-4, rtol=3e-5):
                raise RuntimeError('Layer contributions do not reconstruct expert logit')
            max_error = max(max_error, float(error.max()))
            for j in range(len(ix)):
                i = start+j
                r = rows[role][i]
                record = dict(role=role, path=r['relative_path'], label=r['label'],
                    teacher=inputs.classes[int(predictions[role][i])],
                    expert=inputs.classes[int(expert[j])], last_feature_norm=float(bank['norm'][ix[j]]),
                    score=float(scores[role][i]), threshold=m['threshold'],
                    accepted=bool(scores[role][i]>=m['threshold']),
                    bias=float(b[expert[j]]), max_logit=float(z[j].max()),
                    reconstructed_logit=float(reconstructed[j]), reconstruction_error=float(error[j]))
                record.update({f'layer{l+1:02d}_logit_contribution':float(terms[j,l]) for l in range(12)})
                evidence.append(record)
    write_csv(out/'layer_evidence.csv', evidence)
    write_json(out/'explanation_audit.json', dict(rows=len(evidence), max_abs_error=max_error,
        interpretation='Fixed-expert signed logit decomposition; NOT causal or mineral-property attribution'))


def screen(inputs, parents, banks, args, out, token, progress):
    with progress.heartbeat('fit_Train_ID_layer_weights'):
        alpha, variance = layer_weights(banks['train_id']['unit'])
    freeze_json(out/'layer_weights.json', dict(weights=alpha.tolist(), variance=variance.tolist(),
        fit_role='Train-ID only, natural class frequencies', layers=list(range(1,13)),
        smoke=args.smoke, normalization='shared final LayerNorm, then per-layer L2',
        ovr_adaptation='weighted unit CLS times each sample last-layer norm; Teacher unchanged'))
    write_csv(out/'layer_weights.csv', [dict(layer=l+1, variance=float(variance[l]),
        xmix_weight=float(alpha[l]), equal_weight=1/12) for l in range(12)])
    views = {}
    with progress.heartbeat('build_fixed_feature_views'):
        for role, bank in banks.items():
            views[role] = dict(
                equal_uniform=mix(bank['unit'], np.ones(12)/12, bank['norm']),
                xmix_uniform=mix(bank['unit'], alpha, bank['norm']),
                maha_last=bank['unit'][:, -1].copy(),
                xmaha=mix(bank['unit'], alpha))
    # Distance parameters fit only Train-ID; same backbone and same fit samples.
    iy = parents['train_id']['labels'][np.array([int(np.flatnonzero(parents['train_id']['paths']==p)[0])
        for p in banks['train_id']['paths']])] if args.smoke else parents['train_id']['labels']
    fitted = {}
    for name in ('maha_last', 'xmaha'):
        with progress.heartbeat('fit_shared_covariance', method=name):
            fitted[name] = fit_maha(views['train_id'][name], iy, 36)
            save_npz(out/(name+'_fit.npz'), fitted[name])
    results, gates, table, counts = {}, {}, [], []
    initial = inputs.base.ck['teacher_head']
    initial_digest = digest({k:v.tolist() for k,v in initial.items()})
    for num in range(2):
        fold = f'fold{num+1}'
        data, arrays, rows, packs = inputs.fold(num,
            {r:parents[r] for r in ('train_id','train_aux')}, parents['calibration_id'], args.smoke)
        predictions = {r:packs['sum_uniform'][r+'_prediction'] for r in ROLES}
        counts.append(dict(fold=fold, train_id=len(data['train_id']['paths']),
            train_aux=len(data['train_aux']['paths']), excluded_species=inputs.base.heldout[num],
            **{r:len(a['paths']) for r,a in arrays.items()}))
        results[fold], accepts = {}, {}
        for host in ('sum', 'sum_strong', 'sum_uniform'):
            p = packs[host]
            scores = {r:p[r+'_scores'] for r in ROLES}
            m = save_evaluation(scores, predictions, arrays, rows, inputs, out/fold/('original_'+host))
            if not args.smoke:
                old = read_json(inputs.path(fold, host, 'metrics.json'))
                for key in ('threshold','macro_far','macro_auroc','macro_f1_k1','id_accuracy'):
                    if abs(m[key]-old[key]) > 1e-12:
                        raise RuntimeError('Original metric replay failed')
            results[fold]['original_'+host] = m
            accepts['original_'+host] = scores['dev_ood'] >= m['threshold']
        histories = []
        for arm in ARMS:
            folder = out/fold/arm
            train_view = {r:replace_features(a, banks, views, arm) for r,a in data.items()}
            eval_view = {r:replace_features(a, banks, views, arm) for r,a in arrays.items()}
            model, history = train_head(arm, train_view, initial, folder, token, fold, args, progress)
            histories.append(history)
            with progress.heartbeat('evaluate_development_only', fold=fold, arm=arm):
                z = {r:logits(model, a['features'], args.device) for r,a in eval_view.items()}
                scores = {r:torch.from_numpy(v).sigmoid().max(1).values.numpy().astype(float) for r,v in z.items()}
                m = save_evaluation(scores, predictions, arrays, rows, inputs, folder, z)
                if arm != 'last_uniform':
                    save_explanations(model, arrays, rows, banks,
                        alpha if arm == PRIMARY else np.ones(12)/12, z, scores, m, predictions, inputs, folder)
            results[fold][arm] = m
            accepts[arm] = scores['dev_ood'] >= m['threshold']
            del model, train_view, eval_view
            progress.update('arm_complete', fold=fold, arm=arm, macro_far=m['macro_far'],
                macro_auroc=m['macro_auroc'], tail_acceptance=m['id_groups_macro']['tail']['acceptance'])
        for e in range(args.epochs):
            for key in ('optimizer_steps', 'id_order_sha256', 'aux_order_sha256'):
                if len({h[e][key] for h in histories}) != 1:
                    raise RuntimeError('Training budgets or sample streams differ')
        write_json(out/fold/'paired_budget_audit.json', dict(epochs=args.epochs,
            optimizer_steps=histories[0][-1]['optimizer_steps'], streams_identical=True,
            initial_teacher_head_sha256=initial_digest))
        for name in ('maha_last','xmaha'):
            with progress.heartbeat('evaluate_distance_control', fold=fold, method=name):
                a = {r:replace_features(v, banks, views, name) for r,v in arrays.items()}
                scores = {r:maha_score(v['features'], fitted[name]) for r,v in a.items()}
                results[fold][name] = save_evaluation(scores, predictions, arrays, rows, inputs, out/fold/name)
        ref = results[fold]
        if any(m['id_accuracy'] != ref['original_sum_uniform']['id_accuracy'] for m in ref.values()):
            raise RuntimeError('Teacher classification was changed')
        write_json(out/fold/'last_control_replay.json', dict(
            metric_deltas={k:ref['last_uniform'][k]-ref['original_sum_uniform'][k]
                for k in ('macro_far','macro_auroc','macro_f1_k1','id_acceptance')},
            note='Fresh matched-budget control, not continuation. Original reference retained.'))
        practical = promotion_gate(ref['last_uniform'], ref['original_sum_uniform'], ref['original_sum'], ref[PRIMARY])
        specificity = guard_against(ref['equal_uniform'], ref[PRIMARY], .005)
        equal_gate = promotion_gate(ref['last_uniform'], ref['original_sum_uniform'], ref['original_sum'], ref['equal_uniform'])
        gates[fold] = dict(passed=bool(practical['passed'] and specificity['passed'] and not args.smoke),
            practical_gain=practical, weight_specificity=specificity, equal_mix_secondary=equal_gate)
        group = np.array([r['source_group'] for r in rows['dev_ood']])
        ci = {name:paired_group_far_ci(accepts[name], accepts[PRIMARY], arrays['dev_ood']['names'],
            group, repeats=100 if args.smoke else 1000, seed=2718)
            for name in ('last_uniform','equal_uniform','original_sum_uniform')}
        write_json(out/fold/'conditional_far_ci.json', ci)
        table.extend(dict(fold=fold, method=name, **{k:m[k] for k in FIELDS},
            tail_acceptance=m['id_groups_macro']['tail']['acceptance']) for name,m in ref.items())
        write_csv(out/'summary.csv', table)
    if digest({k:v.tolist() for k,v in initial.items()}) != initial_digest:
        raise RuntimeError('Teacher weights modified')
    passed = all(v['passed'] for v in gates.values())
    secondary = all(v['equal_mix_secondary']['passed'] for v in gates.values()) and not args.smoke
    decision = dict(primary=PRIMARY, passed_screen=passed, smoke=args.smoke,
        next_step='SMOKE_ONLY_NOT_EFFICACY_EVIDENCE' if args.smoke else
            'FREEZE_FOR_SECOND_SEED_CONFIRMATION' if passed else
            'EQUAL_MIX_SIGNAL_ONLY_REQUIRES_CONFIRMATION' if secondary else 'NO_PROMOTION_NO_AUTOMATIC_SWEEP',
        final_test_read=False, backbone_trained=False, automatic_full_training=False,
        warning='Repeated development species and Teacher-selected calibration ID: not blind confirmation.')
    write_json(out/'gates.json', gates); write_json(out/'decision.json', decision)
    write_json(out/'data_counts.json', counts)
    lines = ['# X-Maha-inspired 多层 SUM-OvR 开发验证', '',
        '仅冻结表示上的小头训练；非最终主表、非 DINOv2 全量训练。',
        '三训练臂同 Teacher 初始化、同样本流、同预算。单层使用原始 FP32 缓存。',
        '多层 OvR 恢复每张图最后层模长；距离对照使用单位特征、相同 1e-4 相对 ridge。',
        '这是跨主干/检测器适配，不是 X-Maha 全训练流程复现。', '',
        '|Fold|Method|macro FAR ↓|macro AUROC ↑|K+1 F1 ↑|ID 接受率|尾类接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|{r['tail_acceptance']:.4f}|" for r in table]
    lines += ['', '```json', json.dumps(decision, ensure_ascii=False, indent=2), '```', '',
        '若等权与加权接近，只支持多层信息，不支持文献权重是有效创新。',
        '条件 bootstrap 不覆盖 seed、重复选模或物种总体不确定性。',
        '逐层贡献解释的是专家 logit，不是矿物属性的因果解释。',
        '25 个头训练 epoch 不是收敛保证；history.json 保存完整损失轨迹。',
        '参考：https://github.com/SEUML/X-Maha （NeurIPS 2025）。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def status():
    for name in ('LATEST_RUN.json', 'LATEST_SMOKE.json'):
        if not (ROOT/name).exists():
            continue
        pointer = read_json(ROOT/name)
        print(name, json.dumps(pointer, ensure_ascii=False))
        out = safe_child(ROOT, Path(pointer['output']).name)
        for f in ('progress.json','FAILED.json','decision.json'):
            if (out/f).exists():
                print(f, (out/f).read_text())
        if (out/'COMPLETE.json').exists():
            print('COMPLETE', {k:v for k,v in read_json(out/'COMPLETE.json').items() if k != 'artifacts'})
    if not ROOT.exists():
        print('尚未启动 XMix 验证。')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    args = ap.parse_args()
    if args.status:
        status(); return
    args.epochs = 1 if args.smoke else 25
    args.batch_size = 32 if args.smoke else 256
    args.extract_batch = 16 if args.smoke else 64
    args.workers = 0 if args.smoke else 2
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('PREFLIGHT: parent hashes, dev-only roles; no final-test feature access.', flush=True)
    inputs = PattInputs()
    train, cal = inputs.arrays()
    parents = {**train, 'calibration_id':cal}
    selected = selection(inputs, parents, args.smoke)
    inv = image_inventory(inputs, selected)
    if args.check_only:
        import shutil
        free = shutil.disk_usage(PROJECT).free/1e9
        print('PREFLIGHT OK; CUDA:', torch.cuda.is_available(), 'free GB:', round(free, 2),
            'selected images:', {r:len(v) for r,v in selected.items()}, flush=True)
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU full run')
    if args.device == 'cpu' and not args.smoke:
        raise RuntimeError('Full image extraction requires CUDA; CPU is for smoke only')
    sources = [*sorted(HERE.glob('*.py')), PROJECT/'scripts/run_xmix_dev.sh',
        PROJECT/'scripts/run_env.sh', PROJECT/'scripts/run_pilot.py',
        *sorted((PROJECT/'supplements/patt_fc_v1').glob('*.py')),
        PROJECT/'supplements/oe_m14_v2/common.py']
    protocol = dict(version='xmix-dev-v1', seed=3407, smoke=args.smoke, primary=PRIMARY,
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in sources}, origins=inputs.origin_hashes,
        parent_sources=inputs.protocol['source_hashes'], image_inventory=inv, device=args.device,
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        arms=list(ARMS), epochs=args.epochs, batch_size=args.batch_size, lr=.001, weight_decay=.01,
        extract_batch=args.extract_batch, layers=list(range(1,13)), cache_dtype='float32',
        feature_rule='shared final LN -> per-layer unit CLS; natural Train-ID variance weights',
        ovr_rule='restore original last CLS norm; original Teacher init; original sum_uniform loss',
        distance_rule='unit CLS; tied Train-ID covariance; relative diagonal ridge=1e-4',
        holdouts=inputs.base.heldout, fit_roles=['train_id','train_aux_excluding_heldout'],
        threshold_role='Calibration-ID/dev_threshold', final_test_read=False,
        gates=dict(far_gain_vs_last_and_original=.02, weighting_gain_vs_equal=.005,
            metric_drop_tolerance=.005, original_sum_tail_floor_drop=.01,
            both_heldout_classes_nonworse=True, smoke_cannot_pass=True),
        reference='https://github.com/SEUML/X-Maha',
        scope='Development hypothesis screen; no whole-backbone update, test access or automatic follow-up')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        token = digest(protocol)
        out = ROOT/(('smoke_' if args.smoke else '') + token[:16])
        out.mkdir(exist_ok=True); freeze_json(out/'protocol.json', protocol)
        write_json(ROOT/('LATEST_SMOKE.json' if args.smoke else 'LATEST_RUN.json'),
            dict(output=str(out), pid=os.getpid(), smoke=args.smoke))
        if (out/'COMPLETE.json').exists():
            verify_artifacts(out, read_json(out/'COMPLETE.json'))
            print('ALREADY COMPLETE:', out, flush=True); return
        progress = Progress(out); began = time.monotonic()
        try:
            banks = extract_banks(inputs, parents, selected, out, token, args, progress)
            screen(inputs, parents, banks, args, out, token, progress)
            with progress.heartbeat('verify_original_inputs_and_outputs'):
                if image_inventory(inputs, selected) != inv:
                    raise RuntimeError('Image inventory changed during run')
                for p, expected in inputs.origin_hashes.items():
                    if sha(p) != expected:
                        raise RuntimeError('Parent artifact modified: '+p)
                if (out/'FAILED.json').exists():
                    (out/'FAILED.json').rename(out/f'RESOLVED_FAILURE_{time.time_ns()}.json')
                files = [p for p in out.rglob('*') if p.is_file() and p.name not in
                    ('COMPLETE.json','progress.json','FAILED.json') and not p.name.endswith('.partial')]
                complete = dict(status='smoke_complete' if args.smoke else 'dev_screen_complete',
                    seconds=time.monotonic()-began, final_test_read=False, backbone_trained=False,
                    artifacts={str(p.relative_to(out)):sha(p) for p in files})
                write_json(out/'COMPLETE.json', complete)
            progress.update('complete', status='complete', output=str(out), seconds=time.monotonic()-began)
        except BaseException as exc:
            write_json(out/'FAILED.json', dict(type=type(exc).__name__, message=str(exc), time=time.time()))
            progress.update('failed', status='failed', error=str(exc)); raise


if __name__ == '__main__':
    main()
