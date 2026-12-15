"""Metadata-only preflight and explicitly gated, read-only formal cache access."""
from pathlib import Path
import csv
import re
import numpy as np
from append_spec import (FINAL,FINAL_COMPLETE_SHA,ORIGINAL_ACCESS,MANIFEST,MANIFEST_SHA,
    ROLES,ROLE_COUNTS,STRICT_COUNTS,MAIN,SEEDS,sha,digest,read_json,inside)


def read_csv(path):
    with Path(path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def require_hash(value):
    if not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:
        raise RuntimeError('A verified lock SHA-256 is required')


class AccessGate:
    def __init__(self,explicit=False,technical=False):
        self.explicit=explicit;self.technical=technical
        self.model_hash=None;self.threshold_hash=None;self.consumption_hash=None

    def seal_models(self,h):require_hash(h);self.model_hash=h

    def seal_thresholds(self,h):
        if self.model_hash is None:raise RuntimeError('Models must be sealed before thresholds')
        require_hash(h);self.threshold_hash=h

    def seal_test_access(self,h):
        if self.model_hash is None or self.threshold_hash is None:
            raise RuntimeError('Models and all thresholds must precede the test access record')
        require_hash(h);self.consumption_hash=h

    def require_formal_role(self,role):
        if role not in ROLES:raise RuntimeError('Forbidden formal role')
        if self.technical or not self.explicit:raise RuntimeError('Explicit final-append flag required; smoke cannot read formal caches')
        if self.model_hash is None:raise RuntimeError('All models must be locked before formal calibration')
        if role!='threshold_id' and (self.threshold_hash is None or self.consumption_hash is None):
            raise RuntimeError('All thresholds and an append consumption record must precede test data')


class FormalArchive:
    def __init__(self):
        # Never open a formal NPZ or image in this constructor.
        if sha(FINAL/'COMPLETE.json')!=FINAL_COMPLETE_SHA or sha(MANIFEST)!=MANIFEST_SHA:
            raise RuntimeError('Pinned formal archive/manifest changed')
        self.complete=read_json(FINAL/'COMPLETE.json');self.protocol=read_json(FINAL/'protocol.json')
        if (self.complete['state']!='frozen_evaluation_complete' or self.complete['mode']!='full'
                or self.complete['rows']!=114 or digest(self.protocol)[:16]!=FINAL.name
                or sha(FINAL/'protocol.json')!=self.complete['protocol_sha256']):
            raise RuntimeError('Need the original complete 114-row formal archive')
        self.original_access=read_json(ORIGINAL_ACCESS)
        if (self.original_access['protocol']!=digest(self.protocol)
                or self.original_access['output']!=str(FINAL)
                or self.original_access['thresholds_sha256']!=self.complete['thresholds_sha256']):
            raise RuntimeError('Original formal consumption record changed')
        self.references={str(FINAL/'COMPLETE.json'):FINAL_COMPLETE_SHA,str(MANIFEST):MANIFEST_SHA,
            str(FINAL/'protocol.json'):sha(FINAL/'protocol.json'),str(ORIGINAL_ACCESS):sha(ORIGINAL_ACCESS)}
        rr=read_csv(MANIFEST)
        for r in rr:r['label_idx']=int(r['label_idx']);r['bytes']=int(r['bytes'])
        self.rows={role:[r for r in rr if r['role']==role] for role in ROLES}
        for role in ROLES:
            if len(self.rows[role])!=ROLE_COUNTS[role] or digest(self.rows[role])!=self.protocol['cohort_rows'][role]:
                raise RuntimeError('Formal row count/order changed: '+role)
        membership=FINAL/'cohort_membership.csv'
        if sha(membership)!=self.complete['artifacts']['cohort_membership.csv']:
            raise RuntimeError('Frozen quality cohort changed')
        self.references[str(membership)]=sha(membership)
        lookup={r['path']:r for r in read_csv(membership)}
        if len(lookup)!=sum(ROLE_COUNTS.values()):raise RuntimeError('Invalid quality membership inventory')
        self.masks={}
        for role in ROLES:
            entries=[lookup[r['relative_path']] for r in self.rows[role]]
            if any(e['role']!=role or e['strict_retained'] not in ('True','False') for e in entries):
                raise RuntimeError('Invalid quality role/mask')
            mask=np.array([e['strict_retained']=='True' for e in entries])
            if int(mask.sum())!=STRICT_COUNTS[role] or digest(mask.tolist())!=self.protocol['strict_masks'][role]:
                raise RuntimeError('Strict cohort differs from original')
            if {r['label'] for r in self.rows[role]}!={r['label'] for r,m in zip(self.rows[role],mask) if m}:
                raise RuntimeError('Strict quality filter removes a label')
            self.masks[role]=mask
        # Existence-only check: feature content is not opened before permission.
        for seed in SEEDS:
            for role in ROLES:
                for start in range(0,ROLE_COUNTS[role],512):
                    stem=f'seed{seed}/features/{role}/{start:07d}'
                    for ext in ('.npz','.json'):
                        rel=stem+ext
                        if rel not in self.complete['artifacts'] or not (FINAL/rel).is_file():
                            raise RuntimeError('Frozen feature missing; no image re-extraction fallback: '+rel)
        self.by_path={r['relative_path']:r for r in rr}

    def arrays(self,role):
        return dict(paths=np.array([r['relative_path'] for r in self.rows[role]]),
            names=np.array([r['label'] for r in self.rows[role]]),
            labels=np.array([r['label_idx'] for r in self.rows[role]]))

    def read_artifact(self,rel,gate,role):
        gate.require_formal_role(role)  # Must precede any read or hash of formal NPZ bytes.
        path=inside(FINAL,rel);expected=self.complete['artifacts'].get(rel)
        if not expected or sha(path)!=expected:raise RuntimeError('Unpinned/changed formal artifact: '+rel)
        self.references[str(path)]=expected
        return path,expected

    def features(self,seed,role,gate,progress):
        gate.require_formal_role(role)
        from common import load_npz
        parts=[]
        for start in range(0,len(self.rows[role]),512):
            rr=self.rows[role][start:start+512]
            stem=f'seed{seed}/features/{role}/{start:07d}'
            marker,_=self.read_artifact(stem+'.json',gate,role);desc=read_json(marker)
            wanted=dict(protocol=digest(self.protocol),seed=seed,role=role,start=start,rows=digest(rr))
            if desc['identity']!=wanted:raise RuntimeError('Cached feature provenance mismatch')
            path,h=self.read_artifact(stem+'.npz',gate,role)
            if desc['sha256']!=h:raise RuntimeError('Feature marker SHA differs')
            q=load_npz(path,h)
            if (set(q)!={'last','equal','paths'} or q['paths'].tolist()!=[r['relative_path'] for r in rr]
                    or any(q[k].shape!=(len(rr),768) or q[k].dtype!=np.float32 or not np.isfinite(q[k]).all()
                           for k in ('last','equal'))):
                raise RuntimeError('Invalid frozen feature shard')
            parts.append(q)
        progress.update('reuse_frozen_formal_features',teacher_seed=seed,role=role,rows=len(self.rows[role]),
                        new_image_forward=False,new_feature_copy=False)
        return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def old_scores(self,seed,role,gate):
        from common import load_npz
        path,h=self.read_artifact(f'seed{seed}/scores/{role}.npz',gate,role)
        q=load_npz(path,h)
        for k,v in self.arrays(role).items():
            if not np.array_equal(q[k],v):raise RuntimeError('Original score identities differ')
        if q['prediction'].shape!=(len(self.rows[role]),):raise RuntimeError('Invalid old naming predictions')
        return q

    def old_thresholds(self,gate):
        path,_=self.read_artifact('THRESHOLDS_LOCK.json',gate,'threshold_id')
        if sha(path)!=self.complete['thresholds_sha256']:raise RuntimeError('Old threshold lock changed')
        return read_json(path)['thresholds']

    def old_metric_rows(self,gate):
        path,_=self.read_artifact('per_seed_metrics.csv',gate,'ood_test')
        return read_csv(path)

    def verify_read_artifacts(self):
        for path,h in self.references.items():
            if sha(path)!=h:raise RuntimeError('Read-only formal archive changed: '+path)


def technical_queries(inputs,parents,banks,views,seed,rt):
    """Development-only aliases. OOD analogue is exposed Aux, not a benchmark."""
    fit={r['relative_path']:bool(v) for r,v in zip(inputs.by_seed[seed].base.rows['calibration_id'],
                                                inputs.by_seed[seed].base.cal_fit)}
    cal=parents['calibration_id'];mask=np.array([fit[str(p)] for p in cal['paths']])
    subset=lambda a,ix:{k:v[ix] for k,v in a.items()}
    data=dict(threshold_id=subset(cal,mask),test_id=subset(cal,~mask),ood_test=parents['train_aux'])
    metadata={r['relative_path']:r for role in ('calibration_id','train_aux')
              for r in inputs.by_seed[seed].base.rows[role]}
    rows={role:[metadata[str(p)] for p in q['paths']] for role,q in data.items()}
    equal={r:rt.equal_view(q,banks,views)['features'] for r,q in data.items()}
    arrays={r:{k:q[k] for k in ('paths','names','labels')} for r,q in data.items()}
    return arrays,rows,equal
