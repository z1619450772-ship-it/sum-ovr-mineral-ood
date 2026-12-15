"""Nested Train-ID/Auxiliary-only selection; calibration and heldout OOD absent."""
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

from domain import fit_model, rbf_decision, macro_auc
from common import (load_npz, save_npz, read_json, freeze_json, write_json, digest, sha)
from m14_inputs import allowed_rows

GRID = ((.1, '1/d'), (.1, 'scale'), (.5, '1/d'), (.5, 'scale'))


def effective_gamma(x, policy, standardize):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError('Invalid OCSVM fitting features')
    transformed = StandardScaler().fit_transform(a) if standardize else a
    if policy == '1/d':
        value = 1. / a.shape[1]
    elif policy == 'scale':
        var = float(transformed.var())
        value = 1. / (a.shape[1] * var) if var > 0 else 1.
    else:
        raise ValueError('Unknown fixed gamma policy')
    return float(value)


def choose(records):
    valid = [r for r in records if r.get('status') == 'valid' and np.isfinite(r['macro_auroc'])]
    if not valid:
        raise RuntimeError('No valid nested OCSVM candidate')
    best = max(r['macro_auroc'] for r in valid)
    return min((r for r in valid if best - r['macro_auroc'] <= 1e-12), key=lambda r: r['grid_index'])


def selection_scope(inputs, fold, bank, aux):
    allowed_rows('train_bank', inputs.bank_rows)
    if bank['features'].shape != (len(inputs.bank_rows), 64):
        raise RuntimeError('OCSVM bank does not match Train-ID rows')
    if not np.array_equal(bank['paths'], np.array([r['relative_path'] for r in inputs.bank_rows])):
        raise RuntimeError('OCSVM bank order differs')
    held = set(inputs.heldouts[int(fold[-1]) - 1])
    if (set(aux['names']) & held or len(set(aux['names'])) != 8
            or any(not str(p).startswith('Train_OOD/') for p in aux['paths'])):
        raise RuntimeError('Selection uses heldout OOD or wrong auxiliary scope')
    if inputs.inner_fit.shape != (len(bank['features']),) or not inputs.inner_fit.any() or inputs.inner_fit.all():
        raise RuntimeError('Invalid nested Train-ID split')


def cached_fit(path, identity, features, nu, gamma, standardize, progress, description):
    if path.exists():
        model = load_npz(path)
        info = read_json(path.with_suffix('.json'))
        if info['identity'] != identity or info['model_sha256'] != sha(path):
            raise RuntimeError('OCSVM checkpoint identity changed')
        return model, info['fit']
    model, meta = fit_model(features, nu, gamma, standardize, progress, description)
    save_npz(path, model)
    freeze_json(path.with_suffix('.json'), dict(identity=identity, fit=meta, model_sha256=sha(path)))
    return model, meta


def select_nested(inputs, fold, bank, aux, out, token, progress):
    selection_scope(inputs, fold, bank, aux)
    fit, val = bank['features'][inputs.inner_fit], bank['features'][~inputs.inner_fit]
    records = []
    for index, (nu, policy) in enumerate(GRID, 1):
        folder = out / 'candidates' / f'{index:02d}'
        identity = dict(run_hash=token, fold=fold, grid_index=index, nu=nu,
            gamma_policy=policy, standardize=True, fit_role='inner Train-ID only',
            fit_rows=len(fit), validation_rows=len(val), auxiliary_rows=len(aux['paths']),
            auxiliary_species=sorted(set(aux['names'])),
            validation_paths_sha256=digest(bank['paths'][~inputs.inner_fit].tolist()),
            auxiliary_paths_sha256=digest(aux['paths'].tolist()))
        gamma = effective_gamma(fit, policy, True)
        progress.update('OCSVM_candidate', fold=fold, candidate=index, candidates=4,
                        nu=nu, gamma_policy=policy, effective_gamma=gamma)
        model, meta = cached_fit(folder / 'model.npz', identity, fit, nu, gamma, True,
                                 progress, f'{fold}_inner_fit_{index}')
        if (folder / 'evaluation.json').exists():
            record = read_json(folder / 'evaluation.json')
            if record['identity'] != identity:
                raise RuntimeError('Nested evaluation identity changed')
            saved = load_npz(folder / 'selection_scores.npz')
            if (not np.array_equal(saved['ID_paths'], bank['paths'][~inputs.inner_fit])
                    or not np.array_equal(saved['Aux_paths'], aux['paths'])):
                raise RuntimeError('Nested scoring sample identity differs')
        else:
            a = rbf_decision(model, val, progress=progress, description=f'{fold}_inner_ID_{index}')
            b = rbf_decision(model, aux['features'], progress=progress, description=f'{fold}_inner_Aux_{index}')
            save_npz(folder / 'selection_scores.npz', dict(ID_scores=a, ID_paths=bank['paths'][~inputs.inner_fit],
                Aux_scores=b, Aux_paths=aux['paths'], Aux_names=aux['names']))
            record = dict(identity=identity, grid_index=index, nu=nu, gamma_policy=policy,
                effective_gamma=gamma, status='valid', macro_auroc=macro_auc(a, b, aux['names']), fit=meta)
            freeze_json(folder / 'evaluation.json', record)
        records.append(record)
    selected = choose(records)
    unique = len({round(r['effective_gamma'], 14) for r in records})
    selection = dict(run_hash=token, fold=fold, records=records, selected=selected,
        selection_rule='maximum allowed-Aux vs inner-validation-ID macro AUROC; ties<=1e-12: fixed grid order',
        roles_used=['inner Train-ID fitting', 'inner Train-ID validation', 'eight allowed Train-Aux species'],
        roles_not_used=['dev_threshold', 'dev_id', 'heldout dev_ood'],
        actual_unique_gamma_count_rounded14=unique,
        gamma_warning='After StandardScaler, scale and 1/d are usually numerically equivalent; four nominal configs are not four distinct bandwidths.')
    freeze_json(out / 'selection.json', selection)
    policy, nu = selected['gamma_policy'], selected['nu']
    # Recompute the chosen gamma POLICY after refitting the scaler on the full bank.
    gamma = effective_gamma(bank['features'], policy, True)
    identity = dict(run_hash=token, fold=fold, name='m14_nested', selected_grid_index=selected['grid_index'],
        nu=nu, gamma_policy=policy, effective_gamma=gamma, standardize=True, fit_role='full Train-ID bank only',
        fit_rows=len(bank['paths']), fit_paths_sha256=digest(bank['paths'].tolist()))
    model, meta = cached_fit(out / 'model.npz', identity, bank['features'], nu, gamma, True,
                            progress, f'{fold}_refit_full_ID_bank')
    return model, meta, selection


def literal_model(bank, out, token, progress):
    identity = dict(run_hash=token, name='m14_literal', nu=.5, gamma=2048.,
        standardize=False, fit_role='full Train-ID bank only', fit_rows=len(bank['paths']),
        fit_paths_sha256=digest(bank['paths'].tolist()),
        caveat='Literal sigma=1/64 conversion; nu=.5 is an implementation assumption, not supplied by the paper')
    return cached_fit(out / 'model.npz', identity, bank['features'], .5, 2048., False,
                      progress, 'literal_kernel_fit_Train_ID_only')


def score_diagnostics(scores, threshold):
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Invalid scalar detector scores')
    return dict(n=len(a), unique_scores=int(len(np.unique(a))), minimum=float(a.min()), maximum=float(a.max()),
        native_strict_positive_acceptance=float((a > 0).mean()),
        calibrated_acceptance=float((a >= threshold).mean()),
        threshold_tie_fraction=float((a == threshold).mean()), constant_scores=bool(a.max() == a.min()))
