"""Pinned, read-only inputs from the completed two-fold development screen."""
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
BOUNDARY = PROJECT / 'supplements/sumovr_boundary_v1'
sys.path.insert(0, str(BOUNDARY))
from inputs import Inputs as BoundaryInputs, subset, smoke_indices
from common import sha, digest, read_json, load_torch, load_npz, validate_cache
from patt_fc import HOSTS, ROLES

SOURCE = PROJECT / 'results/sumovr_boundary_dev_v1/5232a55c344e3bcc'


def safe_child(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if p == root or root not in p.parents:
        raise ValueError('Artifact path escapes its pinned run')
    return p


def validate_pack(pack, arrays):
    for role in ROLES:
        for key in ('paths', 'names'):
            if not np.array_equal(pack[f'{role}_{key}'], arrays[role][key]):
                raise RuntimeError(f'Saved predictions have wrong sample order: {role}/{key}')
        n = len(arrays[role]['paths'])
        if pack[f'{role}_logits'].shape != (n, 36) or pack[f'{role}_scores'].shape != (n,):
            raise RuntimeError('Saved logits/scores have wrong shape')
        pred = pack[f'{role}_prediction']
        if pred.shape != (n,) or not np.issubdtype(pred.dtype, np.integer) or np.any((pred < 0) | (pred >= 36)):
            raise RuntimeError('Invalid Teacher prediction')
        if not np.isfinite(pack[f'{role}_logits']).all() or not np.isfinite(pack[f'{role}_scores']).all():
            raise RuntimeError('Nonfinite parent output')


class PattInputs:
    def __init__(self):
        self.source = SOURCE
        self.protocol = read_json(SOURCE/'protocol.json')
        self.complete = read_json(SOURCE/'COMPLETE.json')
        if (digest(self.protocol)[:16] != SOURCE.name or self.protocol['smoke']
                or self.protocol['seed'] != 3407 or self.protocol['epochs'] != 25
                or self.complete['status'] != 'dev_screen_complete'
                or self.complete['final_test_read'] or self.complete['backbone_trained']):
            raise RuntimeError('Not the pinned completed development screen')
        self.origin_hashes = {}
        for rel, expected in self.complete['artifacts'].items():
            p = safe_child(SOURCE, rel)
            if sha(p) != expected:
                raise RuntimeError(f'Parent artifact changed: {rel}')
            self.origin_hashes[str(p)] = expected
        for rel, expected in self.protocol['source_hashes'].items():
            if sha(safe_child(PROJECT, rel)) != expected:
                raise RuntimeError(f'Parent source changed: {rel}')
        self.base = BoundaryInputs(3407)
        if (self.base.hashes != self.protocol['inputs']
                or self.base.heldout != self.protocol['aux_holdouts']
                or self.base.cal_inventory != self.protocol['calibration_inventory']):
            raise RuntimeError('Current inputs differ from the pinned screen')
        self.classes, self.counts = self.base.classes, self.base.counts
        self.origin_hashes.update(self.base.hashes)
        self.origin_hashes.update({str(SOURCE/p):sha(SOURCE/p) for p in ('protocol.json','COMPLETE.json')})
        self.heads = {}
        for fold in ('fold1','fold2'):
            self.heads[fold] = {}
            for host in HOSTS:
                saved = load_torch(self.path(fold, host, 'latest.pt'))
                if (saved['run_hash'] != digest(self.protocol) or saved['fold'] != fold
                        or saved['epoch'] != 25 or saved['spec']['name'] != host):
                    raise RuntimeError('Checkpoint provenance mismatch')
                state = saved['state']
                if set(state) != {'linear.weight','linear.bias'} or state['linear.weight'].shape != (36,768) or state['linear.bias'].shape != (36,):
                    raise RuntimeError('Only the pinned affine OvR architecture is supported')
                self.heads[fold][host] = state

    def path(self, fold, host, name):
        if fold not in ('fold1','fold2') or host not in HOSTS or name not in ('latest.pt','dev_scores.npz','metrics.json'):
            raise ValueError('Parent access is not allowlisted')
        return self.source / fold / host / name

    def arrays(self):
        train = {r:self.base.cache(r) for r in ('train_id','train_aux')}
        p = self.source/'cache/dev_only/calibration_id.npz'
        cal = validate_cache(load_npz(p, self.origin_hashes[str(p)]), self.base.rows['calibration_id'], 768)
        return train, cal

    def fold(self, number, train, cal, smoke):
        fold = f'fold{number+1}'
        heldout = self.base.heldout[number]
        aux_mask = np.isin(train['train_aux']['names'], heldout)
        data = dict(train_id=train['train_id'], train_aux=subset(train['train_aux'],~aux_mask))
        arrays = dict(dev_threshold=subset(cal,self.base.cal_fit), dev_id=subset(cal,~self.base.cal_fit),
                      dev_ood=subset(train['train_aux'],aux_mask))
        if set(data['train_aux']['names']) & set(arrays['dev_ood']['names']):
            raise RuntimeError('Auxiliary holdout leaked')
        packs = {h:load_npz(self.path(fold,h,'dev_scores.npz')) for h in HOSTS}
        for h,pack in packs.items():
            validate_pack(pack, arrays)
            for role in ROLES:
                if not np.array_equal(pack[role+'_prediction'],packs['sum'][role+'_prediction']):
                    raise RuntimeError('Teacher predictions differ across hosts')
        if smoke:
            data = {r:subset(a,smoke_indices(a['names'],4)) for r,a in data.items()}
            indices = {r:smoke_indices(a['names'],2) for r,a in arrays.items()}
            arrays = {r:subset(a,indices[r]) for r,a in arrays.items()}
            packs = {h:{key:v[indices[next(r for r in ROLES if key.startswith(r+'_'))]]
                         for key,v in pack.items()} for h,pack in packs.items()}
        lookup = {r['relative_path']:r for role in self.base.rows for r in self.base.rows[role]}
        rows = {r:[lookup[p] for p in a['paths']] for r,a in arrays.items()}
        return data, arrays, rows, packs
