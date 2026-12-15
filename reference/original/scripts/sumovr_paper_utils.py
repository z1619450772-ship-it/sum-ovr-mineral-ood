"""Deterministic, label-preserving diagnostic protocol; no fitting or threshold tuning."""
from __future__ import annotations
import hashlib
import io
from collections import defaultdict

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CONDITIONS = ('clean','jpeg80','jpeg50','brightness080','brightness120','crop090','stress_blur3_lowres32')
METHODS = ('energy','hard_020','sum_ovr')
ROLES = ('test_id','ood_v23','ood_v24')


def stable_key(value):
    return hashlib.sha256(('sumovr-paper-v1\0'+value).encode()).hexdigest()


def select_rows(rows,cap=50):
    """At most one file per (label, filename-derived group), then cap per label.

    No scores/predictions; this is NOT verified specimen independence.
    """
    if cap<1: raise ValueError('cap must be positive')
    grouped=defaultdict(list)
    for r in rows: grouped[r['label']].append(r)
    result=[]
    for label,rr in sorted(grouped.items()):
        used=set(); chosen=[]
        for r in sorted(rr,key=lambda r:stable_key(r['relative_path'])):
            group=r.get('source_group')
            if not group: raise ValueError('Missing source_group')
            if group in used: continue
            used.add(group); chosen.append(dict(r))
            if len(chosen)==cap: break
        result.extend(chosen)
    return result


def perturb(image,condition):
    image=image.convert('RGB')
    if condition=='clean': return image.copy()
    if condition in ('jpeg80','jpeg50'):
        stream=io.BytesIO(); image.save(stream,format='JPEG',quality=int(condition[4:]),subsampling=2)
        stream.seek(0)
        with Image.open(stream) as decoded: return decoded.convert('RGB').copy()
    if condition in ('brightness080','brightness120'):
        return ImageEnhance.Brightness(image).enhance(.8 if condition=='brightness080' else 1.2)
    if condition=='crop090':
        w,h=image.size; nw,nh=max(1,round(.9*w)),max(1,round(.9*h))
        left,top=(w-nw)//2,(h-nh)//2
        return image.crop((left,top,left+nw,top+nh))
    if condition=='stress_blur3_lowres32':
        # Severe acquisition stress, not a newly assigned semantic OOD label.
        return image.resize((224,224),Image.Resampling.BICUBIC).filter(
            ImageFilter.GaussianBlur(radius=3)).resize((32,32),Image.Resampling.BILINEAR).resize(
            (224,224),Image.Resampling.BILINEAR)
    raise ValueError('Unknown condition: '+condition)


class DiagnosticDataset:
    def __init__(self,records,roots,transform,condition):
        self.records,self.roots,self.transform,self.condition=records,roots,transform,condition
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        with Image.open(self.roots[r['eval_role']]/r['relative_path']) as image:
            x=self.transform(perturb(image,self.condition))
        return x,index


def cases_from_evidence(evidence,per_category=4):
    """Retrospective outcome-stratified cases, NOT a representative performance sample."""
    predicates={
        'id_correct_accepted':lambda r:r['role']=='test_id' and r['accepted'] and r['prediction']==r['true_label'],
        'id_wrong_accepted':lambda r:r['role']=='test_id' and r['accepted'] and r['prediction']!=r['true_label'],
        'id_rejected':lambda r:r['role']=='test_id' and not r['accepted'],
        'ood_rejected':lambda r:r['role']!='test_id' and not r['accepted'],
        'ood_accepted':lambda r:r['role']!='test_id' and r['accepted'],
        'accepted_disagreement':lambda r:r['accepted'] and r['teacher_expert_disagree'],
    }
    result=[]; used=set()
    for category,fn in predicates.items():
        candidates=sorted((r for r in evidence if fn(r)),key=lambda r:stable_key(r['role']+'/'+r['path']))
        labels=set(); n=0
        for r in candidates:
            key=(r['role'],r['path'])
            if key in used or r['true_label'] in labels: continue
            result.append({'category':category,**r}); used.add(key); labels.add(r['true_label']); n+=1
            if n>=per_category: break
    return result


def disagreement_stats(evidence):
    result={}
    for name,flag in [('accepted_agree',False),('accepted_disagree',True)]:
        rows=[r for r in evidence if r['role']=='test_id' and r['accepted'] and r['teacher_expert_disagree']==flag]
        n=len(rows); errors=sum(r['prediction']!=r['true_label'] for r in rows)
        result[name]={'n':n,'errors':errors,'error_rate':errors/n if n else None}
    return result


def clean_replay(raw,prediction,reference_scores,reference_prediction,thresholds,tolerance=5e-5):
    """Numerical score tolerance PLUS exact decisions/predictions; never repair thresholds."""
    audit={}
    for role in ROLES:
        audit[role]={'prediction_equal':bool(np.array_equal(prediction[role],reference_prediction[role]))}
        for name in METHODS:
            a,b=np.asarray(raw[role][name]),np.asarray(reference_scores[role][name])
            diff=float(np.max(np.abs(a-b)))
            same=bool(np.array_equal(a>=thresholds[name],b>=thresholds[name]))
            audit[role][name]={'max_abs_diff':diff,'decisions_equal':same}
            if not np.isfinite(diff) or diff>tolerance or not same:
                raise RuntimeError(f'Clean replay failed: {role}/{name}: {audit[role][name]}')
        if not audit[role]['prediction_equal']: raise RuntimeError('Clean teacher prediction mismatch')
    return audit
