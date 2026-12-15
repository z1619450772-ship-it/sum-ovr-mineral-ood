"""Fixed equal-mix confirmation helpers; no image or final-test access."""
from __future__ import annotations
import hashlib
import math
import time
from pathlib import Path
import sys
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'supplements/xmix_v1'))
from run_xmix import (LinearHead, sqrt_inverse_weights, SPECS, auxiliary_loss,
                      ovr_id_loss, sampling_probabilities, digest, load_torch,
                      save_torch, write_json)
from mineral_ftof.calibration import id_threshold
from mineral_ftof.submission_eval import evaluate, fpr_at_95

ARMS = ('last_uniform', 'equal_uniform')
COVERAGES = (.90, .925, .95, .975)
JOBS = (('fold1', 2027), ('fold2', 2027), ('fold3', 3407), ('fold3', 2027))


def third_holdout(counts, old):
    """Extend the ORIGINAL metadata-only ordering; do not search OOD scores."""
    if len(counts) != 10 or min(counts.values()) < 1:
        raise ValueError('Expected ten auxiliary species')
    ordered = sorted(counts, key=lambda n: (counts[n], n))
    key = lambda n: hashlib.sha256(('sumovr-boundary-v1:aux:'+n).encode()).digest()
    small, large = sorted(ordered[:5], key=key), sorted(ordered[5:], key=key)
    pairs = [sorted((small[i], large[i])) for i in range(3)]
    if pairs[:2] != old or set(pairs[2]) & set(sum(old, [])):
        raise RuntimeError('Metadata holdout ordering changed')
    return pairs[2]


def paired_orders(n, names, epoch, batch, seed):
    steps = math.ceil(n/batch)
    ids = np.random.default_rng(seed + 100003*epoch).permutation(n)
    aux = np.random.default_rng(seed+1 + 100003*epoch).choice(
        len(names), steps*batch, replace=True, p=sampling_probabilities(names))
    return ids, aux


def train_head(arm, data, initial, out, token, fold, seed, args, progress, job_index):
    out.mkdir(parents=True, exist_ok=True)
    model = LinearHead(768, 36).to(args.device)
    model.load_state_dict(initial)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    history, first = [], 0
    identity = dict(run_hash=token, fold=fold, arm=arm, head_seed=seed)
    if (out/'latest.pt').exists():
        ck = load_torch(out/'latest.pt')
        if any(ck[k] != v for k,v in identity.items()):
            raise RuntimeError('Resume provenance mismatch')
        model.load_state_dict(ck['state']); opt.load_state_dict(ck['optimizer'])
        history, first = ck['history'], ck['epoch']
        if first != len(history) or not 0 <= first <= args.epochs:
            raise RuntimeError('Invalid resume epoch')
    xi = torch.as_tensor(data['train_id']['features'], dtype=torch.float32, device=args.device)
    yi = torch.as_tensor(data['train_id']['labels'], dtype=torch.long, device=args.device)
    xa = torch.as_tensor(data['train_aux']['features'], dtype=torch.float32, device=args.device)
    weights = sqrt_inverse_weights(data['train_id']['labels'], 36, args.device)
    spec = next(s for s in SPECS if s['name'] == 'sum_uniform')
    steps = math.ceil(len(xi)/args.batch_size)
    for epoch in range(first, args.epochs):
        began = tick = time.monotonic()
        ids, aux = paired_orders(len(xi), data['train_aux']['names'], epoch, args.batch_size, seed)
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
            if time.monotonic()-tick > 15:
                progress.update('head_batch', fold=fold, head_seed=seed, arm=arm,
                    epoch=epoch+1, batch=step+1, batches=steps)
                tick = time.monotonic()
        record = dict(epoch=epoch+1, loss=float(sums[0]/steps), id_loss=float(sums[1]/steps),
            aux_loss=float(sums[2]/steps), seconds=time.monotonic()-began,
            optimizer_steps=(epoch+1)*steps, id_order_sha256=digest(ids.tolist()),
            aux_order_sha256=digest(aux.tolist()))
        history.append(record)
        save_torch(out/'latest.pt', dict(**identity, state={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=opt.state_dict(), history=history, epoch=epoch+1))
        write_json(out/'history.json', history)
        complete = job_index*args.epochs + epoch+1
        total = len(JOBS)*len(ARMS)*args.epochs
        progress.update('head_epoch', fold=fold, head_seed=seed, arm=arm,
            completed_epochs=complete, total_epochs=total, percent=round(100*complete/total, 2),
            training_eta_seconds=round(float(np.mean([r['seconds'] for r in history[-3:]]))*(total-complete), 1),
            **record)
    return model, history


def operating_metrics(scores, predictions, arrays, inputs, coverage):
    """Fit ONLY on dev_threshold. dev_id ROC is descriptive, never a fit input."""
    cut = id_threshold(scores['dev_threshold'], coverage)
    alias = {'threshold_id':'dev_threshold', 'test_id':'dev_id', 'dev_ood':'dev_ood'}
    m = evaluate({a:scores[b] for a,b in alias.items()}, {a:predictions[b] for a,b in alias.items()},
        {a:arrays[b] for a,b in alias.items()}, inputs.classes, inputs.counts, cut, 'dev_ood')
    m['macro_far_at_id95_roc'] = float(np.mean([fpr_at_95(scores['dev_id'],
        scores['dev_ood'][arrays['dev_ood']['names']==c]) for c in np.unique(arrays['dev_ood']['names'])]))
    m['target_calibration_coverage'] = coverage
    m['evidence_level'] = 'development; same frozen Teacher seed3407; head-stream replication only'
    return m


def acceptance_diagnostics(reference, candidate, pred, arrays, classes, metrics):
    a = reference['dev_id'] >= metrics[0]['threshold']
    b = candidate['dev_id'] >= metrics[1]['threshold']
    correct = pred['dev_id'] == arrays['dev_id']['labels']
    out = []
    for i, name in enumerate(classes):
        ix = arrays['dev_id']['labels'] == i
        before, after, good = a[ix], b[ix], correct[ix]
        out.append(dict(label=name, n=int(ix.sum()), group=metrics[0]['per_id'][name]['group'],
            base_acceptance=float(before.mean()), equal_acceptance=float(after.mean()),
            base_correct_accepted=float((before & good).mean()), equal_correct_accepted=float((after & good).mean()),
            newly_rejected_correct=int((before & ~after & good).sum()),
            newly_rejected_wrong=int((before & ~after & ~good).sum()),
            newly_accepted_correct=int((~before & after & good).sum()),
            newly_accepted_wrong=int((~before & after & ~good).sum())))
    return out


def separation_gate(a, b):
    """Evidence tag only, NEVER overrides the stricter old deployment gate."""
    checks = dict(matched_id95_far_gain=b['macro_far_at_id95_roc'] <= a['macro_far_at_id95_roc']-.02,
        auroc_gain=b['macro_auroc'] >= a['macro_auroc']+.005,
        k1_nonworse=b['macro_f1_k1'] >= a['macro_f1_k1']-.005,
        every_species_nonworse=all(b['per_ood'][c]['far'] <= a['per_ood'][c]['far'] for c in a['per_ood']))
    return dict(passed=all(checks.values()), checks=checks,
        note='Representation evidence only; not a relaxation or replacement of deployment safeguards')
