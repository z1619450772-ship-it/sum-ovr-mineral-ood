"""Pinned training artifacts and metadata; check never reads formal image bytes."""
from pathlib import Path
import hashlib
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'supplements/final_heads_v1'))
import final_heads as fh
from weight_runtime import runtime
sys.path.insert(0,str(PROJECT/'supplements/submission_domain_v1'))
from m14_inputs import DomainInputs,RESNET,RESNET_SHA,LAYER
from m14_fit import effective_gamma,choose
from m14_cache import layer_mapping
from domain import fit_model,rbf_decision,macro_auc,mean_abs
from posthoc import fit_mahalanobis,mahalanobis_scores,knn_scores,fit_virtual_logit,virtual_scores
from xmix_cache import load_backbone
from xmix_method import LayerCapture,mix
from mineral_ftof.lora import inject_dinov2_qv_lora,load_trainable_state_dict
from policy import ROLES,HEADS,quality_reasons,quality_masks,validate_index
from align import sha,read_json,digest,inside,read_csv,write_json,write_csv

ROOT=PROJECT/'results/final_evaluation_v1'
HEAD_ROOT=PROJECT/'results/final_heads_train_v1/b9c9cc98d89ed815'
HEAD_SHA='9fc3e9c6a25153ef89b99768d8e7599c985f2620c239c6c542de63785c0a3ff0'
AUDIT=PROJECT/'results/automatic_data_audit_v1/fc84aba40c16846d'
AUDIT_SHA='d5ce1459fa933d1a4a46026a7e17a16954b4961c4cecf63ccf0050ff3d3e68d6'
DOMAIN_ROOT=PROJECT/'results/submission_domain_dev_v1/f501cdf18e745c60'
MANIFEST=PROJECT/'manifests/v23_final/fold1.csv'
MANIFEST_SHA='58e264d7ea28f50a5f76eaaef9af42ffb7086b106530ae919480afedb36aa59d'
DATA=PROJECT.parent/'dataset_v23'


def normalized_rows():
    if sha(MANIFEST)!=MANIFEST_SHA:raise RuntimeError('Manifest changed')
    rr=read_csv(MANIFEST)
    for r in rr:r['label_idx']=int(r['label_idx']);r['bytes']=int(r['bytes'])
    return rr


def declared_sources(inputs,domain):
    paths=set(HERE.glob('*.py'))|{HERE/'SPEC.md',PROJECT/'scripts/run_final_evaluation.sh',PROJECT/'scripts/run_pilot.py'}
    for mod in list(sys.modules.values()):
        name=getattr(mod,'__file__',None)
        if name and str(name).endswith('.py') and Path(name).resolve().is_relative_to(PROJECT):paths.add(Path(name).resolve())
    return {**inputs.locked_sources,**domain.locked_sources,**{str(p.relative_to(PROJECT)):sha(p) for p in paths}}


class Context:
    def __init__(self,mode):
        self.mode=mode;self.rt=runtime()
        if sha(HEAD_ROOT/'COMPLETE.json')!=HEAD_SHA or sha(AUDIT/'COMPLETE.json')!=AUDIT_SHA:raise RuntimeError('Pinned final heads/data audit changed')
        fh.verify(HEAD_ROOT)
        self.audit_complete=read_json(AUDIT/'COMPLETE.json')
        for rel,h in self.audit_complete['artifacts'].items():
            if sha(inside(AUDIT,rel))!=h:raise RuntimeError('Data audit changed')
        self.allrows=normalized_rows();self.by_path={r['relative_path']:r for r in self.allrows}
        self.image_records=read_csv(AUDIT/'image_fingerprints.csv')
        fh.check_audit_summary(read_json(AUDIT/'SUMMARY.json'),self.image_records)
        self.hashes={r['path']:r['image_sha256'] for r in self.image_records}
        if set(self.hashes)!=set(self.by_path):raise RuntimeError('Incomplete whole-v23 byte SHA inventory')
        self.expected_stats=read_json(AUDIT/'IMAGE_STAT_INVENTORY.json')
        self.pinned=read_json(AUDIT/'protocol.json')['pinned_directories']
        self.reasons=quality_reasons(self.image_records,read_csv(AUDIT/'phash_radius4_candidates.csv'))
        self.bad_paths={r['path'] for r in self.image_records if r['status']!='ok'}
        if self.bad_paths!={'Test_OOD/Goethite/2121.jpg'}:raise RuntimeError('Unexpected decode-error set')
        self.domain=DomainInputs(False);self.inputs=self.domain.baselines
        self.classes,self.counts=self.inputs.classes,self.inputs.counts
        self.index=read_json(HEAD_ROOT/'MODEL_INDEX.json');validate_index(self.index)
        self.heads={(r['teacher_seed'],r['method']):r for r in self.index}
        self.origins={**self.inputs.origin_hashes,**self.domain.origin_hashes}
        for root,names in [(HEAD_ROOT,('protocol.json','COMPLETE.json','MODEL_INDEX.json')),
                           (AUDIT,('protocol.json','COMPLETE.json','image_fingerprints.csv','phash_radius4_candidates.csv','IMAGE_STAT_INVENTORY.json')),
                           (DOMAIN_ROOT,('protocol.json','COMPLETE.json'))]:
            for name in names:self.origins[str(root/name)]=sha(root/name)
        self.domain_complete=read_json(DOMAIN_ROOT/'COMPLETE.json')
        for rel,h in self.domain_complete['artifacts'].items():
            if sha(inside(DOMAIN_ROOT,rel))!=h:raise RuntimeError('Locked domain development artifacts changed')
        for r in self.index:
            path=Path(r['checkpoint']);self.origins[str(path)]=sha(path)
            ck=self.rt.load_torch(path)
            if ck['epoch']!=50 or len(ck['history'])!=50:raise RuntimeError('Final head not epoch50')
            if r['method']=='equal_idonly':
                ref=fh.spec.reference(r['teacher_seed'],'fold1',fh.IDONLY)
                fh.spec.validate_checkpoint(ck,ref,fh.IDONLY,r['teacher_seed'],self.rt.tensor_digest(self.inputs.by_seed[r['teacher_seed']].base.ck['teacher_head']))
            else:
                ident=ck['identity']
                expected=dict(teacher_seed=r['teacher_seed'],fold='all_aux10',method=r['method'],feature_route=r['route'],epochs=50,head_seed=3407,batch_size=256)
                if any(ident.get(k)!=v for k,v in expected.items()):raise RuntimeError('Wrong all-Aux final head identity')
        if mode=='full':self.rows={role:[r for r in self.allrows if r['role']==role] for role in ROLES}
        else:
            cal=self.inputs.by_seed[2027].base.rows['calibration_id'];fit=self.inputs.by_seed[2027].base.cal_fit
            def select(rr):
                chosen=[]
                for name in sorted({r['label'] for r in rr}):
                    eligible=[r for r in rr if r['label']==name and r['relative_path'] not in self.reasons]
                    key=lambda r:hashlib.sha256(('final-eval-technical-v1:'+r['relative_path']).encode()).digest()
                    if len(eligible)<2:raise RuntimeError('Insufficient clean technical cases')
                    chosen.extend(sorted(eligible,key=key)[:2])
                wanted={r['relative_path'] for r in chosen};return [r for r in rr if r['relative_path'] in wanted]
            self.rows=dict(threshold_id=select([r for r,f in zip(cal,fit) if f]),test_id=select([r for r,f in zip(cal,fit) if not f]),
                           ood_test=select(self.inputs.by_seed[2027].base.rows['train_aux']))
        self.masks=quality_masks(self.rows,self.reasons)
        self.sources=declared_sources(self.inputs,self.domain)
        self.verify_metadata()

    def verify_metadata(self):
        for key,path in self.pinned.items():
            if str((DATA/key).resolve())!=path:raise RuntimeError('Pinned mineral directory changed')
        for role,rr in self.rows.items():
            for r in rr:
                s=(DATA/r['relative_path']).stat()
                if [s.st_size,s.st_mtime_ns]!=self.expected_stats[r['relative_path']]:raise RuntimeError('Formal/development image stat differs from audit')
        for path,h in self.origins.items():
            if sha(path)!=h:raise RuntimeError('Pinned input changed: '+path)

    def verify_unchanged(self):
        self.verify_metadata();self.inputs.verify_unchanged();self.domain.verify_unchanged()
        for rel,h in self.sources.items():
            if sha(PROJECT/rel)!=h:raise RuntimeError('Evaluation helper changed')

    def arrays(self,role):
        rr=self.rows[role]
        return dict(paths=np.array([r['relative_path'] for r in rr]),names=np.array([r['label'] for r in rr]),labels=np.array([r['label_idx'] for r in rr]))

    def domain_aux(self):
        pieces=[]
        for start in range(0,len(self.domain.rows['train_aux']),512):
            path=DOMAIN_ROOT/'cache/train_aux'/f'{start:07d}.npz';rel=str(path.relative_to(DOMAIN_ROOT))
            if self.domain_complete['artifacts'].get(rel)!=sha(path):raise RuntimeError('Unpinned domain Aux features')
            q=self.rt.load_npz(path) if hasattr(self.rt,'load_npz') else None
            if q is None:
                from common import load_npz
                q=load_npz(path)
            pieces.append(q)
        aux={k:np.concatenate([q[k] for q in pieces]) for k in pieces[0]}
        if len(aux['paths'])!=21489 or len(set(aux['names']))!=10:raise RuntimeError('Domain selection needs all ten Aux labels')
        if not np.array_equal(aux['paths'],[r['relative_path'] for r in self.domain.rows['train_aux']]):raise RuntimeError('Domain Aux order mismatch')
        return aux
