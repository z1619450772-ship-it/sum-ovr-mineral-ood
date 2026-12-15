#!/usr/bin/env python3
"""Train matched strong heads; explicitly authorized retrospective final append."""
import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import numpy as np
import torch
from append_spec import (PROJECT,HERE,TRAIN_ROOT,EVAL_ROOT,WORK_ROOT,FINAL,FINAL_COMPLETE_SHA,
    ORIGINAL_ACCESS,APPEND_ACCESS,ARMS,MAIN,ROLES,SCENARIOS,configuration,method_name,
    collect_development,load_main_sources,sha,digest,read_json,inside,reference_runtime)
from append_data import FormalArchive,AccessGate,technical_queries,read_csv
from append_train import train_all,verify_train,check_hashes,artifacts
from append_report import summarize_new,write_reports
from baseline_methods import BaselineHead,head_scores
from mineral_ftof.calibration import id_threshold


def access_record(rt,path,record):
    if path.exists() and read_json(path)!=record:
        raise RuntimeError('Another supplemental protocol has consumed this append slot; never remove its lock')
    rt.freeze_json(path,record)


def cuts_for(q,mask):
    if np.asarray(mask).dtype!=bool or len(mask)!=len(q['paths']) or not np.any(mask):
        raise RuntimeError('Invalid calibration mask')
    return {method_name(a.name,k):dict(original_ID95=id_threshold(q[method_name(a.name,k)],.95),
        strict_ID95=id_threshold(q[method_name(a.name,k)][mask],.95)) for a in ARMS for k in a.scores}


def score_models(rt,initial,index,seed,x,prior,device):
    result={}
    for arm in ARMS:
        rr=[r for r in index if r['teacher_seed']==seed and r['method']==arm.name]
        if len(rr)!=1:raise RuntimeError('Missing locked head')
        row=rr[0];ck=rt.load_torch(Path(row['checkpoint']),row['sha256'])
        if (ck['identity']!=row['training_identity'] or ck['epoch']!=row['epochs']
                or ck['margins']!=row['margins']):raise RuntimeError('Wrong frozen scoring model')
        model=BaselineHead(initial,arm.family,arm.hidden_binary).to(device)
        model.load_state_dict(ck['state']);model.eval()
        values,_=head_scores(model,x,prior,arm,device)
        result.update({method_name(arm.name,k):v for k,v in values.items()})
        del model
    return result


def check_pack(q,arrays):
    for k,v in arrays.items():
        if not np.array_equal(q[k],v):raise RuntimeError('New score sample identity changed: '+k)
    n=len(arrays['paths']);names=[method_name(a.name,k) for a in ARMS for k in a.scores]
    if any(q[k].shape!=(n,) or not np.isfinite(q[k]).all() for k in (*names,'prediction')):
        raise RuntimeError('Incomplete/nonfinite new score pack')
    p=q['prediction']
    if p.dtype.kind not in 'iu' or np.any((p<0)|(p>=36)):raise RuntimeError('Invalid common Teacher names')


def score_role(rt,out,token,model_hash,threshold_hash,seed,role,inputs,index,archive,gate,
               device,progress,technical=None):
    if technical is None:gate.require_formal_role(role)
    elif not gate.technical:raise RuntimeError('Technical data cannot masquerade as formal')
    arrays=archive.arrays(role) if technical is None else technical['arrays'][role]
    identity=dict(protocol=token,model_lock_sha256=model_hash,seed=seed,role=role,
        paths_sha256=digest(arrays['paths'].tolist()),threshold_lock_sha256=threshold_hash)
    path=out/f'seed{seed}'/'scores'/(role+'.npz');marker=path.with_suffix('.json')
    from common import load_npz
    if marker.exists():
        desc=read_json(marker)
        if desc['identity']!=identity:raise RuntimeError('Refuse changed scoring resume')
        if technical is None:
            expected={rel for rel in archive.complete['artifacts'] if
                rel.startswith(f'seed{seed}/features/{role}/') and rel.endswith(('.json','.npz'))}
            expected.add(f'seed{seed}/scores/{role}.npz')
            if set(desc.get('original_artifacts',{}))!=expected:
                raise RuntimeError('Missing original-source provenance in resumed scores')
            for rel,h in desc['original_artifacts'].items():
                _,actual=archive.read_artifact(rel,gate,role)
                if actual!=h:raise RuntimeError('Resumed original-source SHA changed')
        q=load_npz(path,desc['sha256'])
    else:
        with progress.heartbeat('score_locked_new_heads',teacher_seed=seed,role=role):
            initial=inputs.by_seed[seed].base.ck['teacher_head']
            if technical is None:
                features=archive.features(seed,role,gate,progress)
                old=archive.old_scores(seed,role,gate)
                x=features['equal'];prediction=old['prediction'];original=old[MAIN]
            else:
                x=technical['equal'][role];prediction=technical['predictions'][role];original=None
            counts=np.array([inputs.counts[c] for c in inputs.classes],np.float64)
            prior=torch.as_tensor((counts/counts.sum()).astype(np.float32),device=device)
            q=dict(**arrays,prediction=prediction,
                **score_models(rt,initial,index,seed,x,prior,device))
            if original is not None:q['original_main_scores']=original
            check_pack(q,arrays)
            rt.save_npz(path,q)
            original_artifacts={}
            if technical is None:
                original_artifacts={rel:h for rel,h in archive.complete['artifacts'].items() if
                    (rel.startswith(f'seed{seed}/features/{role}/') and rel.endswith(('.json','.npz')))
                    or rel==f'seed{seed}/scores/{role}.npz'}
            rt.freeze_json(marker,dict(identity=identity,sha256=sha(path),original_artifacts=original_artifacts))
    check_pack(q,arrays)
    if technical is None and (q.get('original_main_scores',np.array([])).shape!=(len(arrays['paths']),)
                             or not np.isfinite(q['original_main_scores']).all()):
        raise RuntimeError('Missing original main comparison scores')
    return q


def verify_eval(out):
    p,c=read_json(out/'protocol.json'),read_json(out/'COMPLETE.json')
    smoke=p['technical_smoke'];cfg=configuration(smoke)
    prefix='smoke_' if smoke else ''
    if (out.name!=prefix+digest(p)[:16] or c['status']!='strong_final_append_complete'
            or c['protocol_sha256']!=sha(out/'protocol.json')
            or c['new_rows']!=cfg['new_score_rows'] or c['combined_rows']!=cfg['combined_rows']
            or c['formal_test_scored']==smoke or c['backbone_trained'] or c['new_image_forward']):
        raise RuntimeError('Appended completion/protocol differs')
    check_hashes(p['source_hashes'],p['reference_hashes'])
    for rel,h in c['artifacts'].items():
        if sha(inside(out,rel))!=h:raise RuntimeError('Appended artifact changed: '+rel)
    if sha(out/'THRESHOLDS_LOCK.json')!=c['thresholds_sha256']:raise RuntimeError('Threshold lock changed')
    for path,h in read_json(out/'READ_ONLY_FORMAL_ARTIFACTS.json').items():
        if sha(path)!=h:raise RuntimeError('Original frozen input changed: '+path)
    from append_spec import validate_new_rows
    validate_new_rows(read_csv(out/'new_per_seed_metrics.csv'),smoke)
    if len(read_csv(out/'combined_per_seed_metrics.csv'))!=cfg['combined_rows']:
        raise RuntimeError('Joined table incomplete')
    if not smoke and read_json(APPEND_ACCESS)!=read_json(out/'APPEND_AUTHORIZATION.json'):
        raise RuntimeError('Supplemental consumption record differs')
    print('VERIFIED APPEND',out,'new rows=',cfg['new_score_rows'],'joined=',cfg['combined_rows'],flush=True)


def evaluate_all(rt,inputs,archive,train_out,index,refs,sources,smoke,device,explicit):
    verify_train(train_out)
    model_hash=sha(train_out/'MODEL_LOCK.json');cfg=configuration(smoke)
    protocol=dict(version='strong-final-append-v1',technical_smoke=smoke,configuration=cfg,
        train_output=str(train_out),model_lock_sha256=model_hash,
        original_archive=str(FINAL),original_complete_sha256=FINAL_COMPLETE_SHA,
        arms=[asdict(a) for a in ARMS],scenarios=list(SCENARIOS),
        naming='reuse original frozen Teacher predictions, not new baseline classifier predictions',
        thresholds='separate per detector, Threshold-ID linear fifth percentile only; seal all before tests',
        original_rows='unchanged114 frozen score-condition rows, copied without recomputing old models',
        new_rows=cfg['new_score_rows'],historical_test_exposure=True,
        interpretation='retrospective supplemental comparison, not first blind evaluation',
        source_hashes=sources,reference_hashes=refs,device=device,backbone_trained=False,new_image_forward=False)
    token=digest(protocol);out=EVAL_ROOT/(('smoke_' if smoke else '')+token[:16])
    if not smoke and not explicit:raise RuntimeError('Use --allow-final-append after reviewing the registered comparison')
    if not smoke and APPEND_ACCESS.exists() and read_json(APPEND_ACCESS)['protocol']!=token:
        raise RuntimeError('A different append protocol is already locked; do not remove its consumption lock')
    if not smoke and APPEND_ACCESS.exists() and not (out/'THRESHOLDS_LOCK.json').exists():
        raise RuntimeError('Consumed append lost its original threshold lock; refuse reconstruction after test access')
    out.mkdir(parents=True,exist_ok=True);rt.freeze_json(out/'protocol.json',protocol)
    rt.write_json(EVAL_ROOT/('LATEST_SMOKE.json' if smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
    if (out/'COMPLETE.json').exists():verify_eval(out);return out
    progress=rt.Progress(out);gate=AccessGate(explicit=explicit,technical=smoke)
    gate.seal_models(model_hash);results={};cuts={};technical={}
    arrays=rows=masks=None
    try:
        for seed in cfg['seeds']:
            if smoke:
                with progress.heartbeat('load_development_only_technical_queries',teacher_seed=seed):
                    parents,views,banks,_=rt.load_development(inputs,seed,True,progress)
                aa,rr,eq=technical_queries(inputs,parents,banks,views,seed,rt)
                teacher=rt.LinearTeacher(inputs.by_seed[seed].base.ck['teacher_head'],'cpu')
                # Keep the normal last-layer naming; no new naming head is substituted.
                lookup={str(p):i for r in ('calibration_id','train_aux') for i,p in enumerate(parents[r]['paths'])}
                source={r:parents['train_aux'] if r=='ood_test' else parents['calibration_id'] for r in ROLES}
                prediction={r:rt.logits(teacher,np.stack([source[r]['features'][lookup[str(p)]]
                    for p in aa[r]['paths']]),'cpu').argmax(1) for r in ROLES}
                technical[seed]=dict(arrays=aa,equal=eq,predictions=prediction)
                arrays,rows,masks=aa,rr,{r:np.ones(len(rr[r]),bool) for r in ROLES}
                del parents,views,banks,teacher
            else:arrays,rows,masks=({r:archive.arrays(r) for r in ROLES},archive.rows,archive.masks)
            q=score_role(rt,out,token,model_hash,None,seed,'threshold_id',inputs,index,archive,gate,
                device,progress,technical.get(seed))
            results[seed]={'threshold_id':q};cuts[str(seed)]=cuts_for(q,masks['threshold_id'])
        fit_hashes={str(p.relative_to(out)):sha(p) for seed in cfg['seeds']
            for p in (out/f'seed{seed}'/'scores').glob('threshold_id.*') if p.is_file()}
        rt.freeze_json(out/'THRESHOLDS_LOCK.json',dict(protocol=token,model_lock_sha256=model_hash,
            target_ID_coverage=.95,fit_role='development analogue only' if smoke else 'Threshold-ID only',
            thresholds=cuts,fit_artifacts=fit_hashes))
        threshold_hash=sha(out/'THRESHOLDS_LOCK.json');gate.seal_thresholds(threshold_hash)
        auth=dict(protocol=token,output=str(out),model_lock_sha256=model_hash,
            thresholds_sha256=threshold_hash,original_complete_sha256=FINAL_COMPLETE_SHA,
            technical_smoke_only=smoke,historical_test_exposure=True)
        if not smoke:access_record(rt,APPEND_ACCESS,auth)
        rt.freeze_json(out/'APPEND_AUTHORIZATION.json',auth)
        gate.seal_test_access(sha(out/'APPEND_AUTHORIZATION.json'))
        progress.update('all_models_and_thresholds_locked_before_test_scores',thresholds_sha256=threshold_hash,
            formal_test_authorized=not smoke,models=cfg['new_heads'])
        for seed in cfg['seeds']:
            for role in ('test_id','ood_test'):
                results[seed][role]=score_role(rt,out,token,model_hash,threshold_hash,seed,role,inputs,index,
                    archive,gate,device,progress,technical.get(seed))
        with progress.heartbeat('summarize_complete_registered_comparison'):
            oldcuts=None if smoke else archive.old_thresholds(gate)
            records=summarize_new(rt,out,results,cuts,arrays,rows,masks,inputs.classes,inputs.counts,
                smoke,oldcuts=oldcuts,progress=progress)
            old=[] if smoke else archive.old_metric_rows(gate)
            write_reports(rt,out,records,old,smoke)
        with progress.heartbeat('verify_original_archive_and_sources_unchanged'):
            archive.verify_read_artifacts();check_hashes(sources,refs)
        rt.write_json(out/'READ_ONLY_FORMAL_ARTIFACTS.json',archive.references)
        rt.write_json(out/'COMPLETE.json',dict(status='strong_final_append_complete',
            protocol_sha256=sha(out/'protocol.json'),thresholds_sha256=threshold_hash,
            new_rows=len(records),combined_rows=cfg['combined_rows'],formal_test_scored=not smoke,
            backbone_trained=False,new_image_forward=False,artifacts=artifacts(out)))
        progress.update('complete',status='complete',percent=100.,new_rows=len(records),joined_rows=cfg['combined_rows'])
        verify_eval(out);return out
    except BaseException as exc:
        rt.write_json(out/'FAILED.json',dict(error=repr(exc),resumable=True,formal_test_access_recorded=APPEND_ACCESS.exists()));raise


def latest(root,smoke=False):
    ptr=root/('LATEST_SMOKE.json' if smoke else 'LATEST_RUN.json')
    if not ptr.exists():raise RuntimeError('No completed/started run pointer: '+str(ptr))
    return inside(root,Path(read_json(ptr)['output']).name)


def status():
    for name,root in (('training',TRAIN_ROOT),('append',EVAL_ROOT)):
        for smoke in (False,True):
            ptr=root/('LATEST_SMOKE.json' if smoke else 'LATEST_RUN.json')
            if not ptr.exists():continue
            out=latest(root,smoke);print(name,'smoke' if smoke else 'full',out,flush=True)
            if (out/'progress.json').exists():print((out/'progress.json').read_text(),flush=True)
            print('COMPLETE',(out/'COMPLETE.json').exists(),flush=True)
            if (out/'FAILED.json').exists() and not (out/'COMPLETE.json').exists():
                print((out/'FAILED.json').read_text(),flush=True)


def run(args):
    if args.mode=='status':status();return
    if args.mode=='verify':
        (verify_train if args.train_only else verify_eval)(latest(TRAIN_ROOT if args.train_only else EVAL_ROOT,args.verify_smoke));return
    if args.mode in ('full','append') and not args.allow_final_append:
        raise RuntimeError('Explicit --allow-final-append required for any final scoring')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    rt,ms,prepare_extra,view,snapshot_sources=reference_runtime()
    # Import the locked reference loss before snapshotting the source closure.
    import weight_method
    WORK_ROOT.mkdir(parents=True,exist_ok=True)
    with (WORK_ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress=rt.Progress(WORK_ROOT/'preflight')
        with progress.heartbeat('verify_development_and_formal_metadata_only'):
            inputs=rt.BaselineInputs();refs,parent_sources=collect_development(inputs)
            archive=FormalArchive();main_sources,main_refs=load_main_sources(rt,inputs,archive)
            refs.update(main_refs);refs.update(archive.references)
        if args.mode=='check':
            inputs.verify_unchanged();archive.verify_read_artifacts()
            progress.update('checked',status='complete',planned=configuration(),formal_score_content_read=False)
            print('CHECK OK: 8 heads x50; 42 added rows; 156 joined; existing formal NPZ bytes not read',flush=True);return
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        if args.mode!='smoke' and not args.device.startswith('cuda'):raise RuntimeError('Use CUDA for full head training/scoring')
        if shutil.disk_usage(PROJECT).free<2_000_000_000:raise RuntimeError('Need 2 GB free; no automatic cleanup')
        sources=snapshot_sources(inputs,rt);sources.update(parent_sources)
        for p in (*HERE.glob('*.py'),HERE/'SPEC.md',HERE/'README.md',PROJECT/'scripts/run_strong_final.sh'):
            sources[str(p.relative_to(PROJECT))]=sha(p)
        smoke=args.mode=='smoke'
        if args.mode=='append':
            train_out=latest(TRAIN_ROOT);index=verify_train(train_out)
            p=read_json(train_out/'protocol.json')
            if p['source_hashes']!=sources or p['reference_hashes']!=refs or p['device']!=args.device:
                raise RuntimeError('Append must use the same frozen sources, references and device as training')
        else:train_out,index=train_all(rt,inputs,main_sources,dict(refs),sources,smoke,args.device)
        if args.mode=='train':
            print('TRAIN COMPLETE; formal calibration/testing not started.',train_out,flush=True);return
        result=evaluate_all(rt,inputs,archive,train_out,index,dict(refs),sources,smoke,args.device,args.allow_final_append)
        print('TECHNICAL SMOKE ONLY' if smoke else 'SUPPLEMENTAL COMPARISON COMPLETE',result,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','train','full','append','smoke','status','verify'))
    p.add_argument('--allow-final-append',action='store_true')
    p.add_argument('--device',choices=('cuda','cuda:0','cuda:1','cpu'),default='cuda')
    p.add_argument('--verify-smoke',action='store_true');p.add_argument('--train-only',action='store_true')
    run(p.parse_args())


if __name__=='__main__':main()
