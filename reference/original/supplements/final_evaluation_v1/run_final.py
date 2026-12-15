#!/usr/bin/env python3
"""Two-stage threshold lock and final evaluation; never train a neural model."""
from pathlib import Path
import argparse
import fcntl
import os
import shutil
import sys
import numpy as np
import torch
import PIL
import scipy
import sklearn
import timm
import torchvision
from context import Context,PROJECT,ROOT,MANIFEST,MANIFEST_SHA,read_json,write_json,write_csv,sha,digest,inside
from features import extract
from scoring import DinoScores,DomainScores
from report import summarize
from policy import ROLES,SCENARIOS,DINO_METHODS,DOMAIN,validate_rows
from common import freeze_json,save_npz,load_npz,Progress
from mineral_ftof.calibration import id_threshold

SEEDS=(2027,3407,2026)
LOCK=ROOT/'FORMAL_CONSUMPTION_LOCK.json'


def pointer(mode):return ROOT/('LATEST_SMOKE.json' if mode=='smoke' else 'LATEST_RUN.json')


def keys(seed):return DOMAIN if seed==2026 else DINO_METHODS


def verify_paths(root,files):
    for path,h in files.items():
        if sha(inside(root,path))!=h:raise RuntimeError('Changed locked file: '+path)


def score_role(ctx,out,token,seed,role,scorer,progress,threshold_lock=None):
    if role not in ROLES or (role!='threshold_id' and threshold_lock is None):raise RuntimeError('Threshold lock required before test scores')
    folder=out/f'seed{seed}'/'scores';p=folder/(role+'.npz');marker=p.with_suffix('.json');arrays=ctx.arrays(role)
    identity=dict(protocol=token,teacher_seed=seed,role=role,paths_sha256=digest(arrays['paths'].tolist()),
                  threshold_lock_sha256=threshold_lock)
    if marker.exists():
        d=read_json(marker)
        if d['identity']!=identity:raise RuntimeError('Score pack identity changed')
        q=load_npz(p,d['sha256'])
    else:
        feat=extract(ctx,out,token,seed,role,progress,authorized=threshold_lock is not None)
        q={**arrays,**scorer.score(feat,role)}
        save_npz(p,q);freeze_json(marker,dict(identity=identity,sha256=sha(p)))
    for k,v in arrays.items():
        if not np.array_equal(q[k],v):raise RuntimeError('Score array identity changed')
    n=len(arrays['paths'])
    if any(q[k].shape!=(n,) or not np.isfinite(q[k]).all() for k in (*keys(seed),'prediction')):
        raise RuntimeError('Non-finite/incomplete score array')
    if q['prediction'].dtype.kind not in 'iu' or np.any((q['prediction']<0)|(q['prediction']>=36)):
        raise RuntimeError('Bad prediction index')
    if seed!=2026 and (q['main_logits'].shape!=(n,36) or not np.isfinite(q['main_logits']).all()):
        raise RuntimeError('Incomplete main-expert evidence')
    return q


def cuts_for(q,mask,methods):
    return {k:dict(original_ID95=id_threshold(q[k],.95),strict_ID95=id_threshold(q[k][mask],.95)) for k in methods}


def access_record(path,record):
    """Never replace another protocol's consumption record."""
    if path.exists() and read_json(path)!=record:raise RuntimeError('Formal test already consumed by a different execution identity')
    freeze_json(path,record)


def quality(ctx,out):
    rows=[];counts={}
    for role in ROLES:
        rr=ctx.rows[role];n=len(rr);ret=int(ctx.masks[role].sum());counts[role]=dict(original=n,strict=ret,excluded=n-ret)
        for r,keep in zip(rr,ctx.masks[role]):
            p=r['relative_path'];rows.append(dict(role=role,label=r['label'],path=p,strict_retained=bool(keep),reason=ctx.reasons.get(p,'')))
    freeze_json(out/'QUALITY_COUNTS.json',counts)
    # Redundant with the frozen protocol's mask hashes; convenient audit CSV.
    write_csv(out/'cohort_membership.csv',rows)
    return counts


def run_complete(ctx,out,protocol,status):
    mode=ctx.mode;token=digest(protocol);progress=Progress(out);counts=quality(ctx,out);lockfile=out/'THRESHOLDS_LOCK.json'
    if lockfile.exists():
        existing=read_json(lockfile)
        if existing['protocol']!=token:raise RuntimeError('Threshold protocol differs')
        verify_paths(out,existing['fit_and_threshold_artifacts'])
    if mode=='full' and LOCK.exists():
        if not lockfile.exists():raise RuntimeError('Consumed run lost locked thresholds; refusing to continue')
        access_record(LOCK,dict(protocol=token,output=str(out),thresholds_sha256=sha(lockfile)))
    # Fit/restore and threshold all three systems BEFORE entering the test loop.
    engines={};results={};cuts={}
    for seed in SEEDS:
        cls=DomainScores if seed==2026 else DinoScores
        engines[seed]=cls(ctx,out,token,progress) if seed==2026 else cls(ctx,out,token,seed,progress)
        q=score_role(ctx,out,token,seed,'threshold_id',engines[seed],progress)
        results[seed]={'threshold_id':q};cuts[str(seed)]=cuts_for(q,ctx.masks['threshold_id'],keys(seed))
    frozen={str(p.relative_to(out)):sha(p) for seed in SEEDS for p in (out/f'seed{seed}').rglob('*')
            if p.is_file() and not p.name.endswith('.partial') and
            ('fits' in p.relative_to(out).parts or ('scores' in p.relative_to(out).parts and p.stem=='threshold_id'))}
    freeze_json(lockfile,dict(protocol=token,source='Threshold-ID only' if mode=='full' else 'dev Threshold-ID analogue only',
        thresholds=cuts,fit_and_threshold_artifacts=frozen,cohort_counts=counts))
    verify_paths(out,frozen);threshold_hash=sha(lockfile)
    if mode=='full':access_record(LOCK,dict(protocol=token,output=str(out),thresholds_sha256=threshold_hash))
    status['test_access_started']=mode=='full';status['thresholds_sha256']=threshold_hash
    progress.update('all_thresholds_locked',thresholds_sha256=threshold_hash,scope=mode)
    for seed in SEEDS:
        for role in ('test_id','ood_test'):
            results[seed][role]=score_role(ctx,out,token,seed,role,engines[seed],progress,threshold_hash)
        del engines[seed]
    summarize(ctx,out,results,cuts,progress)
    ctx.verify_unchanged();verify_paths(out,frozen)
    if sha(lockfile)!=threshold_hash:raise RuntimeError('Threshold lock changed during evaluation')
    progress.update('complete',status='complete',rows=114,final_test_scored=mode=='full')
    artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
               and p.name not in ('COMPLETE.json','FAILED.json','progress.json') and not p.name.endswith('.partial')}
    freeze_json(out/'COMPLETE.json',dict(state='frozen_evaluation_complete',mode=mode,protocol_sha256=sha(out/'protocol.json'),
        thresholds_sha256=threshold_hash,final_test_scored=mode=='full',v24_read=False,neural_training=False,rows=114,artifacts=artifacts))


def verify(out):
    p,c=read_json(out/'protocol.json'),read_json(out/'COMPLETE.json');token=digest(p);mode=p['mode']
    if (out.name!=('smoke_' if mode=='smoke' else '')+token[:16] or sha(out/'protocol.json')!=c['protocol_sha256']
        or c['mode']!=mode or c['final_test_scored']!=(mode=='full') or c['v24_read'] or c['neural_training'] or c['rows']!=114):
        raise RuntimeError('Completion identity mismatch')
    if mode=='full' and read_json(LOCK)!=dict(protocol=token,output=str(out),thresholds_sha256=c['thresholds_sha256']):
        raise RuntimeError('Consumption lock changed')
    verify_paths(PROJECT,p['sources'])
    for path,h in p['origins'].items():
        if sha(path)!=h:raise RuntimeError('Changed source artifact')
    verify_paths(out,c['artifacts'])
    from context import read_csv
    validate_rows(read_csv(out/'per_seed_metrics.csv'))
    print('VERIFIED',mode,out,flush=True)


def set_runtime():
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.manual_seed(3407);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def main(args):
    if args.command in ('status','verify','verify-smoke'):
        pt=pointer('smoke' if args.command=='verify-smoke' else 'full')
        if not pt.exists():
            if args.command=='status':print('尚未启动正式评价。');return
            raise RuntimeError('No completed run pointer')
        out=inside(ROOT,Path(read_json(pt)['output']).name)
        if args.command!='status':verify(out);return
        print('OUTPUT',out)
        for name in ('progress.json','FAILED.json'):
            if (out/name).exists() and (name!='FAILED.json' or not (out/'COMPLETE.json').exists()):print(name,(out/name).read_text())
        print('COMPLETE',(out/'COMPLETE.json').exists(),'FORMAL ACCESS LOCK',LOCK.exists());return
    mode='smoke' if args.command=='smoke' else 'full'
    if args.command=='full' and not args.allow_final_test_ood:raise RuntimeError('Use explicit --allow-final-test-ood for formal evaluation')
    print('Checking pinned model, data audit and code; no test image bytes read in preflight.',flush=True)
    ctx=Context(mode)
    counts={r:(len(ctx.rows[r]),int(ctx.masks[r].sum())) for r in ROLES}
    if mode=='full' and tuple(v[0] for v in counts.values())!=(5609,11492,32579):raise RuntimeError('Unexpected formal cohort counts')
    print('Cohorts (original, strict)',counts,flush=True)
    if args.command=='check':
        print('CHECK OK; no new image forwards/scoring; formal lock exists:',LOCK.exists(),flush=True);return
    set_runtime()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=dict(version='final-evaluation-v1',mode=mode,seeds=list(SEEDS),manifest_sha256=MANIFEST_SHA,
            cohort_rows={r:digest(ctx.rows[r]) for r in ROLES},strict_masks={r:digest(ctx.masks[r].tolist()) for r in ROLES},
            scenarios=list(SCENARIOS),dino_methods=list(DINO_METHODS),domain_methods=list(DOMAIN),
            sources=ctx.sources,origins={**ctx.origins,str(MANIFEST):MANIFEST_SHA},
            gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,torch=str(torch.__version__),numpy=np.__version__,
            pillow=PIL.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,timm=timm.__version__,torchvision=torchvision.__version__,
            v24_read=False,neural_training=False,batch_dino=64,batch_resnet=128,threshold_target=.95)
        token=digest(p);out=ROOT/(('smoke_' if mode=='smoke' else '')+token[:16])
        if mode=='full' and LOCK.exists():
            lock=read_json(LOCK)
            if lock['protocol']!=token or lock['output']!=str(out):raise RuntimeError('Another protocol already consumed formal evaluation')
        if (out/'COMPLETE.json').exists():verify(out);return
        if shutil.disk_usage(ROOT).free<3_000_000_000:raise RuntimeError('Need 3GB free; no old files are removed')
        out.mkdir(exist_ok=True);freeze_json(out/'protocol.json',p)
        state=dict(test_access_started=mode=='full' and LOCK.exists(),mode=mode)
        write_json(pointer(mode),dict(output=str(out),pid=os.getpid()))
        try:
            run_complete(ctx,out,p,state);verify(out)
            print('COMPLETE',mode,out,flush=True)
        except BaseException as exc:
            write_json(out/'FAILED.json',dict(error=repr(exc),**state));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('check','smoke','full','status','verify','verify-smoke'))
    parser.add_argument('--allow-final-test-ood',action='store_true');main(parser.parse_args())
