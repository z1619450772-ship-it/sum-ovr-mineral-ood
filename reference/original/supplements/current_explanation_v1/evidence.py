"""Frozen case selection and exact layer-cache decomposition; no network forward."""
from pathlib import Path
import hashlib
import io
import math
import numpy as np
from PIL import Image

GROUPS = ('ID_correct_accepted','ID_correct_rejected','ID_wrong_accepted',
          'ID_wrong_rejected','OOD_rejected','OOD_accepted')
LAYERS = tuple(f'layer{i:02d}_logit_contribution' for i in range(1,13))


def outcome(role, correct, accepted):
    if role=='dev_id':return 'ID_'+('correct_' if correct else 'wrong_')+('accepted' if accepted else 'rejected')
    if role=='dev_ood':return 'OOD_accepted' if accepted else 'OOD_rejected'
    raise ValueError('Case is not an evaluation role')


def choose_cases(rows, maximum=3):
    if maximum<1:raise ValueError('Positive case budget required')
    selected=[]
    for group in GROUPS:
        eligible=sorted((r for r in rows if r['outcome_group']==group),
            key=lambda r:hashlib.sha256(('equal-confirm-case-v1:'+r['path']).encode()).digest())
        first,rest,seen=[],[],set()
        for r in eligible:
            if r['label'] in seen:rest.append(r)
            else:first.append(r);seen.add(r['label'])
        selected.extend((first+rest)[:maximum])
    return selected


def wilson(successes,n):
    if not 0<=successes<=n or n<=0:raise ValueError('Invalid binomial counts')
    z=1.959963984540054;p=successes/n;d=1+z*z/n
    center=(p+z*z/(2*n))/d;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,center-radius),min(1.,center+radius)


def contributions(unit,norm,weight,bias,expert):
    u=np.asarray(unit,dtype=np.float64);r=np.asarray(norm,dtype=np.float64)
    w=np.asarray(weight,dtype=np.float64);b=np.asarray(bias,dtype=np.float64);c=np.asarray(expert,dtype=int)
    if u.ndim!=3 or u.shape[1:]!=(12,768) or r.shape!=(len(u),) or c.shape!=(len(u),):
        raise ValueError('Invalid layer shape')
    if w.shape!=(36,768) or b.shape!=(36,) or np.any((c<0)|(c>=36)) or np.any(r<=0):
        raise ValueError('Invalid head or norm')
    if not all(np.isfinite(v).all() for v in (u,r,w,b)):raise ValueError('Nonfinite layer evidence')
    terms=np.einsum('nld,nd->nl',u,w[c])*(r[:,None]/12.)
    return terms,terms.sum(1)+b[c]


def resolve_case_path(data_root,row,pinned):
    prefix={'calibration_id':'ID','train_aux':'Train_OOD'}.get(row['role'])
    rel=Path(row['relative_path'])
    if prefix is None or rel.is_absolute() or len(rel.parts)!=3 or '..' in rel.parts or rel.parts[:2]!=(prefix,row['label']):
        raise ValueError('Forbidden case image role/path')
    directory=str(Path(*rel.parts[:2]));base=Path(pinned[directory])
    if (data_root/directory).resolve()!=base:raise RuntimeError('Pinned mineral directory changed')
    image=(data_root/rel).resolve(strict=True)
    if not image.is_relative_to(base):raise RuntimeError('Image link escapes pinned mineral directory')
    return image


def checked_image(data_root,row,pinned,expected_sha):
    path=resolve_case_path(data_root,row,pinned);raw=path.read_bytes()
    if len(raw)!=int(row['bytes']) or hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise RuntimeError('Case bytes changed: '+row['relative_path'])
    with Image.open(io.BytesIO(raw)) as im:im.verify()
    with Image.open(io.BytesIO(raw)) as im:
        im.load();size=im.size
    return raw,size


def dhash(raw):
    """Case-only candidate screening; a match is not a confirmed duplicate."""
    with Image.open(io.BytesIO(raw)) as im:
        a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    value=0
    for bit in (a[:,1:]>a[:,:-1]).ravel():value=(value<<1)|int(bit)
    return value


def population(seed,fold,pack,metrics,classes):
    out=[];cut=float(metrics['threshold'])
    for role in ('dev_id','dev_ood'):
        z=pack[role+'_logits'];order=np.argsort(-z,axis=1,kind='stable')[:,:2]
        if z.shape!=(len(pack[role+'_paths']),36) or not np.isfinite(z).all():raise RuntimeError('Invalid frozen logits')
        for i,path in enumerate(pack[role+'_paths']):
            score=float(pack[role+'_ovr_scores'][i]);pred=int(pack[role+'_prediction'][i])
            accepted=score>=cut;correct=pred==int(pack[role+'_labels'][i]) if role=='dev_id' else None
            expert,second=map(int,order[i])
            out.append(dict(teacher_seed=seed,fold=fold,role=role,path=str(path),label=str(pack[role+'_names'][i]),
                teacher=classes[pred],expert=classes[expert],expert_index=expert,second_expert=classes[second],
                teacher_expert_agree=pred==expert,teacher_correct=correct,score=score,threshold=cut,
                score_margin=score-cut,max_logit=float(z[i,expert]),top2_logit_gap=float(z[i,expert]-z[i,second]),
                accepted=accepted,final_output=classes[pred] if accepted else 'unknown',
                outcome_group=outcome(role,correct,accepted)))
    return out
