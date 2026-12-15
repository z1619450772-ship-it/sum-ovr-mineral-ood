"""Stream new-seed images into compact equal features; no 12-layer full cache."""
from __future__ import annotations
import hashlib
import shutil
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from seed_inputs import ALLOWED, TEACHER_SEED
from inputs import smoke_indices
from common import row_arrays, digest, load_npz, save_npz, read_json, freeze_json, write_json
from xmix_cache import CheckedImages, load_backbone, image_inventory
from xmix_method import LayerCapture, mix

SHARD=512
EVIDENCE_PER_CLASS=8


def select_indices(inputs,smoke):
    selected={}
    for role in ALLOWED:
        names=np.array([r['label'] for r in inputs.base.rows[role]])
        if not smoke: selected[role]=np.arange(len(names)); continue
        if role=='calibration_id':
            selected[role]=np.sort(np.concatenate([np.flatnonzero(inputs.base.cal_fit==p)[
                smoke_indices(names[inputs.base.cal_fit==p],2)] for p in (False,True)]))
        else: selected[role]=smoke_indices(names,4)
    return selected


def evidence_indices(rows,role):
    if role=='train_id': return np.empty(0,dtype=int)
    if role not in ALLOWED: raise ValueError('Forbidden evidence role')
    bins={}
    for i,r in enumerate(rows):
        part=(int(hashlib.sha256(('sumovr-boundary-v1:cal:'+r['source_group']).encode()).hexdigest(),16)%2==0
              if role=='calibration_id' else False)
        bins.setdefault((r['label'],part),[]).append(i)
    key=lambda i:hashlib.sha256(('equal-backbone-evidence-v1:'+rows[i]['relative_path']).encode()).digest()
    return np.array(sorted(i for ix in bins.values() for i in sorted(ix,key=key)[:EVIDENCE_PER_CLASS]),dtype=int)


def compact_equal(unit,norm):
    if unit.ndim!=3 or unit.shape[1:]!=(12,768): raise ValueError('Expected N x 12 x 768')
    return mix(unit,np.ones(12)/12,norm)


def validate_shard(q,rows,expected_hashes,role):
    n=len(rows)
    if role not in ALLOWED: raise ValueError('Forbidden compact cache role')
    if not np.array_equal(q['paths'],np.array([r['relative_path'] for r in rows])):
        raise RuntimeError('Compact cache order mismatch')
    if not np.array_equal(q['image_sha256'],expected_hashes):
        raise RuntimeError('Image bytes differ from pinned development inventory')
    if q['equal'].shape!=(n,768) or not np.isfinite(q['equal']).all():
        raise RuntimeError('Invalid equal features')
    if q['last'].shape!=((n,768) if role=='calibration_id' else (0,768)) or not np.isfinite(q['last']).all():
        raise RuntimeError('Invalid last features')
    ei=q['evidence_indices']
    if (ei.ndim!=1 or not np.issubdtype(ei.dtype,np.integer) or len(np.unique(ei))!=len(ei)
            or np.any((ei<0)|(ei>=n)) or q['unit'].shape!=(len(ei),12,768)
            or q['norm'].shape!=(len(ei),) or not np.isfinite(q['unit']).all()
            or not np.isfinite(q['norm']).all() or np.any(q['norm']<=0)):
        raise RuntimeError('Invalid sparse evidence')
    if len(ei):
        if not np.allclose(np.linalg.norm(q['unit'],axis=2),1.,atol=2e-6):
            raise RuntimeError('Nonunit layer evidence')
        if not np.array_equal(compact_equal(q['unit'],q['norm']),q['equal'][ei]):
            raise RuntimeError('Sparse evidence does not reconstruct compact representation')


def extract(inputs,reference,selected,expected_hashes,out,token,args,progress):
    root=out/'cache'; root.mkdir(exist_ok=True)
    n=sum(len(x) for x in selected.values())
    # Compact features + Unicode IDs/hashes + sparse evidence + reports + reserve.
    required=n*(768*4+2500)+len(selected['calibration_id'])*768*4+150_000_000+600_000_000
    if shutil.disk_usage(out).free<required:
        raise RuntimeError(f'Need about {required/1e9:.2f} GB free; no old files will be deleted')
    parents,views,banks,expl={}, {}, {}, {}
    model=capture=None; done=actual=0; began=time.monotonic()
    try:
        for role,indices in selected.items():
            rows=[inputs.base.rows[role][int(i)] for i in indices]
            chosen=set(evidence_indices(rows,role).tolist())
            pieces=[]
            for start in range(0,len(rows),SHARD):
                stop=min(start+SHARD,len(rows)); rr=rows[start:stop]
                path=root/role/f'{start:07d}.npz'
                ei=np.array([i-start for i in range(start,stop) if i in chosen],dtype=np.int64)
                desc=dict(run_hash=token,teacher_seed=TEACHER_SEED,role=role,start=start,stop=stop,
                    rows_sha256=digest(rr),evidence_indices=ei.tolist(),dtype='float32')
                if path.exists():
                    if read_json(path.with_suffix('.json'))!=desc: raise RuntimeError('Wrong seed/protocol cache')
                    q=load_npz(path)
                else:
                    if capture is None:
                        with progress.heartbeat('load_ID_only_Teacher_LoRA_seed2027'):
                            model,transform=load_backbone(inputs,args.device)
                            capture=LayerCapture(model)
                    ds=CheckedImages(rr,transform)
                    dl=DataLoader(ds,batch_size=args.extract_batch,shuffle=False,num_workers=args.workers,
                        pin_memory=args.device=='cuda')
                    fs,es,hh,eu,en=[],[],[],[],[]
                    offset=0
                    for images,hs in dl:
                        f,u,norm=capture(images.to(args.device,non_blocking=True))
                        f,u,norm=f.cpu().numpy(),u.cpu().numpy(),norm.cpu().numpy()
                        es.append(compact_equal(u,norm)); fs.append(f); hh.extend(hs)
                        local=ei[(ei>=offset)&(ei<offset+len(f))]-offset
                        if len(local): eu.append(u[local]); en.append(norm[local])
                        offset+=len(f)
                    last=np.concatenate(fs)
                    error=0.
                    if role!='calibration_id':
                        ref=reference[role]['features'][indices[start:stop]]
                        error=float(np.max(np.abs(last-ref)))
                        if not np.allclose(last,ref,atol=3e-4,rtol=3e-4):
                            raise RuntimeError(f'Seed2027 original last-layer cache replay failed: {role}, {error}')
                    q=dict(equal=np.concatenate(es),last=last if role=='calibration_id' else np.empty((0,768),np.float32),
                        paths=np.array([r['relative_path'] for r in rr]),image_sha256=np.asarray(hh),
                        evidence_indices=ei,unit=np.concatenate(eu) if eu else np.empty((0,12,768),np.float32),
                        norm=np.concatenate(en) if en else np.empty(0,np.float32),last_replay_max_abs=np.asarray(error))
                    validate_shard(q,rr,expected_hashes[role][indices[start:stop]],role)
                    freeze_json(path.with_suffix('.json'),desc); save_npz(path,q); actual+=len(rr)
                validate_shard(q,rr,expected_hashes[role][indices[start:stop]],role)
                if not np.array_equal(q['evidence_indices'],ei): raise RuntimeError('Evidence selection changed')
                pieces.append(q); done+=len(rr)
                rate=actual/max(time.monotonic()-began,1e-9)
                progress.update('compact_feature_shard',teacher_seed=TEACHER_SEED,role=role,
                    images_done=done,images_total=n,percent=round(100*done/n,2),
                    images_per_second=round(rate,2),eta_seconds=round((n-done)/rate,1) if rate else None)
            paths=np.concatenate([p['paths'] for p in pieces])
            last=(np.concatenate([p['last'] for p in pieces]) if role=='calibration_id'
                  else reference[role]['features'][indices])
            parents[role]={**row_arrays(rows),'features':last}
            views[role]=np.concatenate([p['equal'] for p in pieces])
            banks[role]=dict(paths=paths,image_sha256=np.concatenate([p['image_sha256'] for p in pieces]),
                lookup={str(p):i for i,p in enumerate(paths)})
            if role!='train_id':
                ep=np.concatenate([p['paths'][p['evidence_indices']] for p in pieces])
                expl[role]=dict(paths=ep,unit=np.concatenate([p['unit'] for p in pieces]),
                    norm=np.concatenate([p['norm'] for p in pieces]),lookup={str(p):i for i,p in enumerate(ep)})
            write_json(out/f'{role}_cache_audit.json',dict(teacher_seed=TEACHER_SEED,rows=len(rows),
                last_replay_max_abs=max(float(p['last_replay_max_abs']) for p in pieces),
                path_order_sha256=digest([str(p) for p in paths]),
                evidence_rows=sum(len(p['evidence_indices']) for p in pieces),
                note='Shards have their own content SHA; path digest is only an ordering audit.'))
        return parents,views,banks,expl
    finally:
        if capture is not None: capture.close()
        del capture,model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
