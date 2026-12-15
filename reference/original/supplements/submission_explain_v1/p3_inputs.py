"""Pinned P1/P2 development predictions and sparse computational explanations."""
import csv
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'supplements/submission_baselines_v1'))
from p2_inputs import BaselineInputs, P1, SEEDS, FOLDS, ROLES
from run_p2 import packed_selection, metric_replay
from confirmation import operating_metrics
from closure_method import known_scores
from run_xmix import Progress, FIELDS, write_csv as legacy_write_csv, safe_child, verify_artifacts
from common import sha,digest,read_json,write_json,freeze_json,load_npz,row_arrays

P2A = PROJECT/'results/submission_baselines_dev_v1/a1d9ff6c95e5145c'
P2B = PROJECT/'results/submission_domain_dev_v1/f501cdf18e745c60'
REFERENCES = ('last_uniform','equal_sum','equal_oe050_msp')


def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    legacy_write_csv(path,rows)


def resolve_case_path(data_root,row,pinned_directories):
    prefix='ID' if row['role']=='calibration_id' else 'Train_OOD' if row['role']=='train_aux' else None
    relative=Path(row['relative_path'])
    if (prefix is None or relative.is_absolute() or len(relative.parts)!=3
            or relative.parts[:2]!=(prefix,row['label']) or '..' in relative.parts):
        raise ValueError('Case image role/path mismatch')
    directory=str(Path(*relative.parts[:2]))
    root=Path(pinned_directories[directory])
    if (data_root/directory).resolve()!=root:
        raise RuntimeError('Pinned case directory symlink changed')
    path=(data_root/relative).resolve(strict=True)
    try:path.relative_to(root)
    except ValueError as exc:raise RuntimeError('Image symlink escapes pinned mineral directory') from exc
    return path


class ExplainInputs:
    def __init__(self):
        self.base = BaselineInputs()
        self.classes,self.counts,self.heldouts = self.base.classes,self.base.counts,self.base.heldouts
        self.locked_sources = dict(self.base.locked_sources)
        self.origins = dict(self.base.origin_hashes)
        self.completes = {}
        for root,status in ((P2A,'p2a_two_seed_development_complete'),(P2B,'p2b_mineral_domain_development_complete')):
            p,c = read_json(root/'protocol.json'),read_json(root/'COMPLETE.json')
            if digest(p)[:16]!=root.name or p['smoke'] or c['status']!=status or c['final_test_read']:
                raise RuntimeError('Wrong completed development parent')
            verify_artifacts(root,c)
            self.completes[root]=c
            for rel,expected in {**p['ancestor_sources'],**p['sources']}.items():
                if sha(safe_child(PROJECT,rel))!=expected:
                    raise RuntimeError('P3 ancestor changed: '+rel)
                self.locked_sources[rel]=expected
            for name in ('protocol.json','COMPLETE.json'):
                self.origins[str(root/name)]=sha(root/name)
        self.rows = self.base.by_seed[2027].base.rows
        self.cal_fit = self.base.by_seed[2027].base.cal_fit
        self.lookup = {r['relative_path']:r for role in ('calibration_id','train_aux') for r in self.rows[role]}
        data_root=PROJECT.parent/'dataset_v23'
        self.case_directory_roots={str(Path(*Path(p).parts[:2])):str((data_root/Path(*Path(p).parts[:2])).resolve()) for p in self.lookup}
        self.evidence_sources = {}
        for seed in SEEDS:
            for fold in FOLDS:
                home = P1[seed]/fold/'equal_uniform'
                source = Path(read_json(home/'provenance.json')['source'])
                safe_child(PROJECT,str(source.relative_to(PROJECT)))
                path=source/'layer_evidence.csv'
                if not path.exists():
                    raise RuntimeError('Missing pinned layer evidence')
                self.evidence_sources[(seed,fold)] = source
                self.origins[str(path)] = sha(path)
        self.image_hashes = None
        # Collect history provenance before the export protocol is frozen.
        self.histories = {(s,f,a):self.history(s,f,a) for s in SEEDS for f in FOLDS
            for a in ('equal_idonly','equal_uniform_only','equal_sum','equal_uniform','last_uniform','equal_oe050','last_oe050')}

    def cohort(self,fold):
        if fold not in FOLDS:
            raise ValueError('Forbidden development fold')
        held=set(self.heldouts[FOLDS.index(fold)])
        records=dict(dev_threshold=[r for r,f in zip(self.rows['calibration_id'],self.cal_fit) if f],
            dev_id=[r for r,f in zip(self.rows['calibration_id'],self.cal_fit) if not f],
            dev_ood=[r for r in self.rows['train_aux'] if r['label'] in held])
        if any(r['role']!='calibration_id' for key in ('dev_id','dev_threshold') for r in records[key]):
            raise RuntimeError('Formal ID role used for P3')
        if any(r['role']!='train_aux' for r in records['dev_ood']):
            raise RuntimeError('Formal OOD role used for P3')
        return {role:row_arrays(rr) for role,rr in records.items()},records

    def method(self,seed,fold,name,arrays):
        if seed not in SEEDS or fold not in FOLDS:
            raise ValueError('Unexpected seed/fold')
        if name in ('equal_uniform','last_uniform','equal_sum','equal_idonly','equal_uniform_only'):
            folder=P1[seed]/fold/name
        elif name in ('equal_oe050_msp','last_oe050_msp','id_msp','id_maxlogit','id_energy','id_knn50','id_mahalanobis_lw','id_vim512'):
            folder=P2A/f'seed{seed}'/fold/name
        else:
            raise ValueError('Method outside fixed P3 allowlist')
        packed=load_npz(folder/'dev_scores.npz')
        scores,pred=packed_selection(packed,arrays)
        m=operating_metrics(scores,pred,arrays,self,.95)
        metric_replay(m,folder)
        values={}
        if name=='equal_uniform':
            for role in ROLES:
                lookup={str(p):i for i,p in enumerate(packed[role+'_paths'])}
                ix=np.array([lookup[str(p)] for p in arrays[role]['paths']])
                z=packed[role+'_logits'][ix]
                if z.shape!=(len(ix),36) or not np.isfinite(z).all():
                    raise RuntimeError('Invalid frozen OvR logits')
                if np.max(np.abs(known_scores(z,'ovr')-scores[role]))>3e-6:
                    raise RuntimeError('Frozen OvR logit/score mismatch')
                values[role]=z
        return dict(scores=scores,pred=pred,metrics=m,logits=values,source=folder)

    def expected_image_sha(self,row):
        if row['role'] not in ('calibration_id','train_aux') or row['relative_path'] not in self.lookup:
            raise ValueError('Case image outside development allowlist')
        if self.image_hashes is None:
            hashes=self.base.by_seed[2027].old_image_hashes()
            self.image_hashes={r['relative_path']:str(h) for role in ('calibration_id','train_aux')
                for r,h in zip(self.rows[role],hashes[role])}
        return self.image_hashes[row['relative_path']]

    def history(self,seed,fold,name):
        if name in ('equal_oe050','last_oe050'):
            home=P2A/f'seed{seed}'/fold/name if seed==3407 else \
                PROJECT/'results/equal_closure_dev_v1/a7c6def472e6bf7e'/fold/name
        elif name in ('equal_uniform','last_uniform','equal_sum','equal_idonly','equal_uniform_only'):
            home=P1[seed]/fold/name
            if not (home/'history.json').exists():
                home=Path(read_json(home/'provenance.json')['source'])
        else:
            raise ValueError('History outside fixed matrix')
        path=home/'history.json'
        self.origins[str(path)]=sha(path)
        return read_json(path),str(path)

    def verify_unchanged(self):
        self.base.verify_unchanged()
        for root,c in self.completes.items():
            verify_artifacts(root,c)
        for path,h in self.origins.items():
            if sha(Path(path))!=h:
                raise RuntimeError('Pinned P3 input changed: '+path)
        for rel,h in self.locked_sources.items():
            if sha(PROJECT/rel)!=h:
                raise RuntimeError('P3 ancestor changed: '+rel)
        for relative,expected in self.case_directory_roots.items():
            if str((PROJECT.parent/'dataset_v23'/relative).resolve())!=expected:
                raise RuntimeError('Pinned development directory changed: '+relative)
