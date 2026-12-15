#!/usr/bin/env python
"""Bounded dev-only screen. Never trains the backbone or reads final test data."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from inputs import PROJECT, Inputs, subset, smoke_indices
from common import (sha, digest, read_json, write_json, freeze_json, save_torch,
                    load_torch, save_npz, Progress)
from method import SPECS, auxiliary_loss, sampling_probabilities, passed_gate
from mineral_ftof.models import LinearHead, sqrt_inverse_weights
from mineral_ftof.ovr import ovr_id_loss
from mineral_ftof.calibration import id_threshold
from mineral_ftof.submission_eval import evaluate, paired_group_far_ci

HERE = Path(__file__).resolve().parent
ROOT = PROJECT / 'results/sumovr_boundary_dev_v1'
PRIMARY = 'sum_mvol'


@torch.inference_mode()
def logits(model, features, device, chunk=2048):
    model.eval()
    return np.concatenate([model(torch.as_tensor(features[i:i+chunk], dtype=torch.float32,
        device=device)).cpu().numpy() for i in range(0, len(features), chunk)])


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.partial')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def size_diagnostics(score, rows, cut):
    """Descriptive within-role correlation; NOT causal deconfounding."""
    b = np.log1p([r['bytes'] for r in rows])
    corr = float(np.corrcoef(score, b)[0, 1]) if np.std(score) > 1e-12 and np.std(b) > 1e-12 else None
    out = {'pearson_score_log_bytes': corr, 'n': len(rows), 'by_class': {}}
    for c in sorted({r['label'] for r in rows}):
        m = np.array([r['label'] == c for r in rows])
        out['by_class'][c] = dict(n=int(m.sum()), mean_log_bytes=float(b[m].mean()),
                                 far_or_acceptance=float((score[m] >= cut).mean()))
    return out


def matched_size_far(id_rows, out_rows, accepted):
    """Five-bin classwise post-stratification; missing support is explicit."""
    ib = np.log1p([r['bytes'] for r in id_rows])
    ob = np.log1p([r['bytes'] for r in out_rows])
    edges = np.unique(np.quantile(ib, [.2, .4, .6, .8]))
    ni = np.bincount(np.searchsorted(edges, ib), minlength=len(edges)+1)
    target = ni / ni.sum()
    bins = np.searchsorted(edges, ob)
    names = np.array([r['label'] for r in out_rows])
    result = {}
    for c in np.unique(names):
        m = names == c
        n = np.bincount(bins[m], minlength=len(target))
        a = np.bincount(bins[m], weights=accepted[m], minlength=len(target))
        support = n > 0
        mass = float(target[support].sum())
        value = float(np.sum(target[support] * a[support] / n[support]) / mass)
        weights = target[bins[m]] / (n[bins[m]] / m.sum())
        result[str(c)] = dict(common_support_far=value, id_support_mass=mass,
                             full_target_far=value if support.all() else None,
                             effective_sample_size=float(weights.sum()**2 / (weights**2).sum()),
                             counts=n.tolist())
    full = [v['full_target_far'] for v in result.values()]
    return dict(per_class=result, macro_full_target_far=float(np.mean(full)) if all(v is not None for v in full) else None,
                limitation='Controls log file-size proxy only; not a causal or specimen-level guarantee.')


def train(spec, data, ck, out, token, fold, args, progress):
    out.mkdir(parents=True, exist_ok=True)
    model = LinearHead(768, len(ck['classes'])).to(args.device)
    model.load_state_dict(ck['teacher_head'])
    teacher_hash = digest({k: v.tolist() for k, v in ck['teacher_head'].items()})
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    latest = out / 'latest.pt'
    history, first = [], 0
    if latest.exists():
        saved = load_torch(latest)
        if saved['run_hash'] != token or saved['spec'] != spec or saved['fold'] != fold:
            raise RuntimeError('Resume provenance mismatch')
        model.load_state_dict(saved['state']); opt.load_state_dict(saved['optimizer'])
        history, first = saved['history'], saved['epoch']
        if first != len(history) or not 0 <= first <= args.epochs:
            raise RuntimeError('Invalid resume epoch')
        print(f'RESUME {fold}/{spec["name"]} after epoch {first}', flush=True)
    xi = torch.as_tensor(data['train_id']['features'], device=args.device)
    yi = torch.as_tensor(data['train_id']['labels'], dtype=torch.long, device=args.device)
    xa = torch.as_tensor(data['train_aux']['features'], device=args.device)
    weights = sqrt_inverse_weights(data['train_id']['labels'], len(ck['classes']), args.device)
    steps = math.ceil(len(xi) / args.batch_size)
    for epoch in range(first, args.epochs):
        start = time.monotonic()
        # Separate, epoch-indexed RNGs: exact paired ID order across every arm.
        id_order = np.random.default_rng(args.seed + 100003 * epoch).permutation(len(xi))
        hard_scores = None
        if spec['mining'] and epoch >= 2:
            hard_scores = logits(model, data['train_aux']['features'], args.device).max(1)
        probs = sampling_probabilities(data['train_aux']['names'], hard_scores)
        aux_order = np.random.default_rng(args.seed + 1 + 100003 * epoch).choice(
            len(xa), size=steps * args.batch_size, replace=True, p=probs)
        sums = Counter(); last_log = time.monotonic()
        model.train()
        for step in range(steps):
            ix = torch.as_tensor(id_order[step*args.batch_size:(step+1)*args.batch_size], device=args.device)
            ax = torch.as_tensor(aux_order[step*args.batch_size:(step+1)*args.batch_size], device=args.device)
            li = ovr_id_loss(model(xi[ix]), yi[ix], weights)
            la, audit = auxiliary_loss(model(xa[ax]), spec, args.epsilon)
            loss = li + la
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError('Missing/nonfinite gradient')
            grad_norm = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
            opt.step()
            for key, value in dict(loss=loss, id_loss=li, aux_loss=la, **audit).items():
                sums[key] += float(value.detach())
            sums['parameter_gradient_norm'] += grad_norm
            if time.monotonic() - last_log >= 15:
                progress.update('train', fold=fold, head=spec['name'], epoch=epoch+1,
                                epochs=args.epochs, batch=step+1, batches=steps,
                                epoch_eta_seconds=round((time.monotonic()-start)/(step+1)*(steps-step-1), 1))
                last_log = time.monotonic()
        record = {k: float(v / steps) for k, v in sums.items()}
        record.update(epoch=epoch+1, optimizer_steps=(epoch+1)*steps,
                      aux_draws=steps*args.batch_size, mining_active=hard_scores is not None,
                      seconds=time.monotonic()-start,
                      id_order_sha256=digest(id_order.tolist()),
                      aux_order_sha256=digest(aux_order.tolist()))
        history.append(record)
        save_torch(latest, dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=opt.state_dict(), epoch=epoch+1, history=history,
            run_hash=token, spec=spec, fold=fold))
        write_json(out / 'history.json', history)
        completed = ((int(fold[4:])-1)*len(SPECS) + [s['name'] for s in SPECS].index(spec['name'])) * args.epochs + epoch+1
        total = 2 * len(SPECS) * args.epochs
        progress.update('epoch_complete', fold=fold, head=spec['name'],
            overall_epochs_completed=completed, overall_epochs_total=total,
            overall_percent=round(100*completed/total,2),
            training_eta_seconds=round(float(np.mean([r['seconds'] for r in history[-3:]]))*(total-completed),1), **record)
    if teacher_hash != digest({k:v.tolist() for k,v in ck['teacher_head'].items()}):
        raise RuntimeError('Classification head was modified')
    return model


def assess(model, teacher, arrays, rows, inputs, out, args):
    values = {r: logits(model, arrays[r]['features'], args.device) for r in arrays}
    pred = {r: logits(teacher, arrays[r]['features'], args.device).argmax(1) for r in arrays}
    scores = {r: torch.from_numpy(z).sigmoid().max(1).values.numpy().astype(float) for r,z in values.items()}
    cut = id_threshold(scores['dev_threshold'])
    write_json(out / 'threshold.json', dict(value=cut, source='Calibration-ID/dev_threshold ONLY', coverage=.95))
    # Reuse the locked metric implementation with in-memory role aliases only.
    # No file named test_id/ood_v23/ood_v24 is opened by this code.
    alias = {'threshold_id':'dev_threshold', 'test_id':'dev_id', 'dev_ood':'dev_ood'}
    metric = evaluate({a:scores[b] for a,b in alias.items()}, {a:pred[b] for a,b in alias.items()},
        {a:arrays[b] for a,b in alias.items()}, inputs.classes, inputs.counts, cut, 'dev_ood')
    metric['evidence_level'] = 'development only; ID calibration also selected the frozen teacher'
    ni, no = len(scores['dev_id']), len(scores['dev_ood'])
    metric['binary_f1_ood_positive'] = float(f1_score(np.r_[np.zeros(ni),np.ones(no)],
        np.r_[scores['dev_id'] < cut,scores['dev_ood'] < cut], zero_division=0))
    metric['size_proxy'] = {r:size_diagnostics(scores[r], rows[r], cut) for r in arrays}
    metric['size_poststrat'] = matched_size_far(rows['dev_id'], rows['dev_ood'], scores['dev_ood'] >= cut)
    records, packed = [], {}
    for role,z in values.items():
        p = torch.from_numpy(z).softmax(1).numpy()
        packed.update({role+'_scores':scores[role], role+'_logits':z, role+'_prediction':pred[role],
                       role+'_names':arrays[role]['names'], role+'_paths':arrays[role]['paths']})
        for i,r in enumerate(rows[role]):
            records.append(dict(role=role, path=r['relative_path'], label=r['label'], bytes=r['bytes'],
                teacher=inputs.classes[int(pred[role][i])], expert=inputs.classes[int(z[i].argmax())],
                score=float(scores[role][i]), threshold=cut, margin=float(scores[role][i]-cut),
                accepted=bool(scores[role][i]>=cut), max_logit=float(z[i].max()),
                softmax_peak=float(p[i].max()), clipped_target_mass=float(np.minimum(p[i], args.epsilon).sum())))
    save_npz(out / 'dev_scores.npz', packed)
    write_csv(out / 'evidence.csv', records)
    write_json(out / 'metrics.json', metric)
    return metric, scores['dev_ood'] >= cut


def summarize(results, out, smoke):
    gates, rows = {}, []
    for fold, methods in results.items():
        gates[fold] = {name:passed_gate(methods['sum'], m) for name,m in methods.items() if name != 'sum'}
        for name,m in methods.items():
            rows.append(dict(fold=fold, method=name, **{k:m[k] for k in ('macro_far','micro_far',
                'macro_auroc','fpr_id_at_ood95','far_ood_at_id95_roc','macro_f1_k1','oscr_v2',
                'id_acceptance','id_accuracy','accepted_id_error')},
                tail_acceptance=m['id_groups_macro']['tail']['acceptance']))
    qualified = [s['name'] for s in SPECS[1:] if all(g[s['name']]['passed'] for g in gates.values())]
    attribution = all(results[f][PRIMARY]['macro_far'] < min(results[f]['sum_strong']['macro_far'],
                      results[f]['sum_uniform']['macro_far']) for f in results)
    decision = dict(status='SMOKE_ONLY' if smoke else 'DEV_SCREEN_COMPLETE',
        primary=PRIMARY, primary_passed=(not smoke and PRIMARY in qualified),
        primary_beats_strength_and_uniform_controls=attribution,
        qualified_methods=[] if smoke else qualified, gates=gates,
        automatic_full_training=False, final_test_read=False,
        next_action='Inspect all folds, ID coverage, size-proxy diagnostics and loss gradients; second seed only after review. No deployment/paper efficacy claim from smoke.')
    write_json(out / 'decision.json', decision); write_csv(out / 'summary.csv', rows)
    lines = ['# Sum-OvR development screen', '', json.dumps(decision, ensure_ascii=False, indent=2), '',
        '| Fold | Method | macro FAR | macro AUROC | K+1 F1 | ID acceptance |',
        '|---|---|---:|---:|---:|---:|']
    lines += [f"|{r['fold']}|{r['method']}|{r['macro_far']:.4f}|{r['macro_auroc']:.4f}|{r['macro_f1_k1']:.4f}|{r['id_acceptance']:.4f}|" for r in rows]
    lines += ['', 'Development only. Held-out Train-OOD classes are not final Test-OOD.',
              'Calibration-ID already selected the teacher, so dev-ID is not independent confirmation.',
              'Original Sum-OvR full-aux results must not be compared numerically to this held-out-aux screen.',
              'Clipped targets are detached and NOT renormalized. Sum+MVOL is an adaptation, not full MVOL.',
              'No claim of convergence or improvement is inferred from successful completion.']
    (out / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-only', action='store_true'); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--status', action='store_true'); ap.add_argument('--seed', type=int, default=3407, choices=(3407,2027))
    ap.add_argument('--device', default='cuda', choices=('cuda','cpu')); ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    if args.status:
        if not (ROOT / 'LATEST_RUN.json').exists():
            print('No development training has been launched.'); return
        latest = read_json(ROOT / 'LATEST_RUN.json'); print(json.dumps(latest, ensure_ascii=False, indent=2))
        for name in ('progress.json','COMPLETE.json','FAILED.json','decision.json'):
            path = Path(latest['output']) / name
            if path.exists(): print(name, path.read_text())
        return
    torch.set_num_threads(4)
    print('PREFLIGHT: source/manifest/teacher/train-cache hashes; no final test data', flush=True)
    inputs = Inputs(args.seed)
    args.epochs, args.batch_size, args.epsilon = (1 if args.smoke else 25), 256, 2./36
    protocol = dict(version='sumovr-boundary-dev-v1', primary=PRIMARY, seed=args.seed,
        smoke=args.smoke, specs=list(SPECS), epochs=args.epochs, batch_size=args.batch_size,
        epsilon=args.epsilon, epsilon_note='Project scaling 2/K; NOT a mineral-validated MVOL default.',
        optimizer=dict(name='AdamW',lr=.001,weight_decay=.01), coverage=.95,
        aux_holdouts=inputs.heldout, inputs=inputs.hashes, calibration_inventory=inputs.cal_inventory,
        calibration_fit_paths_sha256=digest([r['relative_path'] for i,r in enumerate(inputs.rows['calibration_id']) if inputs.cal_fit[i]]),
        source_hashes={str(p.relative_to(PROJECT)):sha(p) for p in
            [*sorted(HERE.glob('*.py')), PROJECT/'supplements/oe_m14_v2/common.py',
             PROJECT/'scripts/run_sumovr_boundary_dev.sh']},
        budgets='2 folds x 5 heads, full Train-ID cached features; no backbone training',
        mining=dict(warmup_epochs=2,random_fraction=.5,within_class_rank_band=[.5,.95]),
        gate=dict(far_improvement=.03,auroc_tolerance=.005,f1_tolerance=.005,
                  id_coverage_tolerance=.005,tail_tolerance=.01,both_heldout_classes_improve=True),
        device=args.device, torch_version=str(torch.__version__), numpy_version=np.__version__,
        allowed_roles=['train_id','train_aux','calibration_id'], forbidden_test_access=True,
        scope='hypothesis screen, not final training or blind test; calibration ID already used for teacher selection')
    print('Held-out pairs:', inputs.heldout, 'Calibration split:', int(inputs.cal_fit.sum()), int((~inputs.cal_fit).sum()), flush=True)
    if args.check_only:
        print('PREFLIGHT OK. No model training, feature extraction or test access.'); return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU fallback')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        token = digest(protocol); out = ROOT / (('smoke_' if args.smoke else '') + token[:16])
        out.mkdir(parents=True, exist_ok=True); freeze_json(out/'protocol.json', protocol)
        if (out/'COMPLETE.json').exists():
            done = read_json(out/'COMPLETE.json')
            for file, expected in done['artifacts'].items():
                if sha(out/file) != expected: raise RuntimeError('Completed output changed')
            print('ALREADY COMPLETE:', out); return
        write_json(ROOT/'LATEST_RUN.json', dict(output=str(out), pid=os.getpid(), smoke=args.smoke))
        progress = Progress(out); began=time.monotonic()
        try:
            with progress.heartbeat('load_train_caches'):
                training={r:inputs.cache(r) for r in ('train_id','train_aux')}
            cal_rows=inputs.rows['calibration_id']
            if args.smoke:
                for role in training:
                    ix=smoke_indices(training[role]['names']); training[role]=subset(training[role],ix)
                    inputs.rows[role]=[inputs.rows[role][i] for i in ix]
                # Keep both dev-ID subroles represented in the smoke path.
                ix=[]
                for fit in (True,False):
                    eligible=np.flatnonzero(inputs.cal_fit == fit)
                    sub=smoke_indices(np.array([cal_rows[i]['label'] for i in eligible]),2)
                    ix.extend(eligible[sub].tolist())
                ix=np.array(sorted(ix)); cal_rows=[cal_rows[i] for i in ix]; cal_fit=inputs.cal_fit[ix]
            else:
                cal_fit=inputs.cal_fit
            sys.path.insert(0,str(PROJECT/'scripts'))
            from run_submission_minimal import frozen_features
            # The historical extractor supports CUDA only; no original cache writes.
            if args.device != 'cuda':
                raise RuntimeError('Real-image feature extraction requires --device cuda; unit tests support CPU')
            extract_args=argparse.Namespace(batch_size=64,workers=args.workers)
            with progress.heartbeat('extract_calibration_id_only', images=len(cal_rows)):
                cal=frozen_features('dev_only',inputs.ck,{'calibration_id':cal_rows},
                    {'calibration_id':PROJECT.parent/'dataset_v23'},out,extract_args)['calibration_id']
            teacher=LinearHead(768,36).to(args.device); teacher.load_state_dict(inputs.ck['teacher_head']); teacher.eval()
            results={}
            row_by_path={r['relative_path']:r for role in ('train_id','train_aux') for r in inputs.rows[role]}
            for fold_number,heldout in enumerate(inputs.heldout,1):
                fold=f'fold{fold_number}'; mask=np.isin(training['train_aux']['names'],heldout)
                if not mask.any() or mask.all(): raise RuntimeError('Invalid held-out split')
                data=dict(train_id=training['train_id'],train_aux=subset(training['train_aux'],~mask))
                arrays=dict(dev_threshold=subset(cal,cal_fit),dev_id=subset(cal,~cal_fit),dev_ood=subset(training['train_aux'],mask))
                rows=dict(dev_threshold=[r for i,r in enumerate(cal_rows) if cal_fit[i]],
                          dev_id=[r for i,r in enumerate(cal_rows) if not cal_fit[i]],
                          dev_ood=[row_by_path[p] for p in arrays['dev_ood']['paths']])
                split_rows=[dict(dev_role=role,path=r['relative_path'],label=r['label']) for role,rr in rows.items() for r in rr]
                split_rows += [dict(dev_role=role,path=p,label=str(n)) for role,a in data.items() for p,n in zip(a['paths'],a['names'])]
                (out/fold).mkdir(exist_ok=True); write_csv(out/fold/'split_manifest.csv',split_rows)
                results[fold]={}; accept={}
                for spec in SPECS:
                    dest=out/fold/spec['name']
                    model=train(spec,data,inputs.ck,dest,token,fold,args,progress)
                    progress.update('evaluate_development_only',fold=fold,head=spec['name'])
                    m,a=assess(model,teacher,arrays,rows,inputs,dest,args)
                    results[fold][spec['name']]=m; accept[spec['name']]=a
                    del model
                intervals={name:paired_group_far_ci(accept['sum'],a,arrays['dev_ood']['names'],
                    np.array([r['source_group'] for r in rows['dev_ood']]),repeats=100 if args.smoke else 1000)
                    for name,a in accept.items() if name!='sum'}
                write_json(out/fold/'paired_far_intervals.json',intervals)
            summarize(results,out,args.smoke)
            if (out/'FAILED.json').exists():
                (out/'FAILED.json').rename(out/f'RESOLVED_FAILURE_{time.time_ns()}.json')
            files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('COMPLETE.json','progress.json','FAILED.json') and not p.name.endswith('.partial')]
            write_json(out/'COMPLETE.json',dict(status='smoke_complete' if args.smoke else 'dev_screen_complete',
                seconds=time.monotonic()-began,final_test_read=False,backbone_trained=False,
                artifacts={str(p.relative_to(out)):sha(p) for p in files}))
            progress.update('complete',status='complete',output=str(out),seconds=time.monotonic()-began)
            print('COMPLETE; inspect REPORT.md and decision.json:',out,flush=True)
        except BaseException as exc:
            write_json(out/'FAILED.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()))
            progress.update('failed',status='failed',error=str(exc)); raise


if __name__=='__main__':
    main()
