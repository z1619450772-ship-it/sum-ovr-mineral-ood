#!/usr/bin/env python3
"""Train-only final-configuration heads on all ten Aux classes; no final scoring."""
from pathlib import Path
from dataclasses import asdict
import argparse
import fcntl
import os
import sys
import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
ROOT=PROJECT/'results/final_heads_train_v1'
sys.path.insert(0,str(PROJECT/'supplements/matched_ablation_v1'))
import matched_spec as spec
from weight_runtime import runtime
from weight_runner import train_head
from weight_method import check_history
sys.path.insert(0,str(PROJECT/'paper/tools/alignment_v1'))
import align as a

ARMS=tuple(x for x in spec.ARMS if x.name!='equal_idonly')
IDONLY=spec.BY_NAME['equal_idonly']
AUDIT_ROOT=PROJECT/'results/automatic_data_audit_v1'


def check_audit_summary(s,records):
    if (s['images_expected']!=167637 or s['images_audited']!=167637
            or s['historical_cache_compared']!=117957 or s['historical_cache_mismatches']):
        raise RuntimeError('Full data scan/cache comparison is incomplete or changed; not a human-review request')
    dev=[r for r in records if r['role'] in ('train_id','train_aux','calibration_id')]
    if len(dev)!=117957 or any(r['status']!='ok' or str(r.get('matches_historical_cache'))!='True' for r in dev):
        raise RuntimeError('Training/development images failed integrity/cache consistency')
    for key in ('exact_bytes','exact_RGB_pixels'):
        if s[key]['cross_role_pairs'] or s[key]['cross_label_pairs']:raise RuntimeError('Confirmed cross-role/label duplicates require data-impact handling first')
    return dict(training_and_development_integrity_passed=True,whole_protocol_strict_decode_passed=s['automatic_integrity_passed'],
        formal_image_errors=[r['path'] for r in records if r['status']!='ok'],
        phash_cross_role_candidates=s['phash_radius4_candidates']['cross_role_pairs'],
        final_evaluation_requires_original_and_strict_quality_sensitivity=True)


def audit_dependency():
    pointer=AUDIT_ROOT/'LATEST_RUN.json'
    if not pointer.exists():raise RuntimeError('Run automatic data audit first; manual review is not required')
    out=Path(a.read_json(pointer)['output'])
    if not out.resolve().is_relative_to(AUDIT_ROOT.resolve()):raise RuntimeError('Unsafe audit output')
    p,c=a.read_json(out/'protocol.json'),a.read_json(out/'COMPLETE.json')
    if p['mode']!='full' or c['mode']!='full' or out.name!=a.digest(p)[:16]:raise RuntimeError('Full audit required, not smoke')
    for rel,h in c['artifacts'].items():
        if a.sha(a.inside(out,rel))!=h:raise RuntimeError('Data audit artifact changed')
    if a.sha(out/'protocol.json')!=c['protocol_sha256']:raise RuntimeError('Data audit protocol changed')
    s=a.read_json(out/'SUMMARY.json');quality=check_audit_summary(s,a.read_csv(out/'image_fingerprints.csv'))
    sensitivity_root=PROJECT/'results/automatic_sensitivity_dev_v1'
    sensitivity=Path(a.read_json(sensitivity_root/'LATEST_RUN.json')['output'])
    if not sensitivity.resolve().is_relative_to(sensitivity_root.resolve()):raise RuntimeError('Unsafe sensitivity output')
    sp,sc=a.read_json(sensitivity/'protocol.json'),a.read_json(sensitivity/'COMPLETE.json')
    if (sensitivity.name!=a.digest(sp)[:16] or sc['rows']!=240 or sc['formal_performance_read']
            or a.sha(sensitivity/'protocol.json')!=sc['protocol_sha256']):raise RuntimeError('Need completed development-only data sensitivity')
    if sp['origins'].get(str(out/'COMPLETE.json'))!=a.sha(out/'COMPLETE.json'):raise RuntimeError('Sensitivity used a different audit')
    for rel,h in sc['artifacts'].items():
        if a.sha(a.inside(sensitivity,rel))!=h:raise RuntimeError('Sensitivity artifact changed')
    origins={str(out/name):a.sha(out/name) for name in ('protocol.json','COMPLETE.json','SUMMARY.json')}
    origins.update({str(sensitivity/name):a.sha(sensitivity/name) for name in ('protocol.json','COMPLETE.json','summary.csv')})
    return origins,quality


def guard_training(data):
    if set(data)!= {'train_id','train_aux'}:raise RuntimeError('Only training roles are permitted')
    for role,prefix,nlabels in (('train_id','ID/',36),('train_aux','Train_OOD/',10)):
        q=data[role]
        if (q['features'].shape!=(len(q['paths']),768) or q['features'].dtype!=np.float32
                or not np.isfinite(q['features']).all() or len(set(q['names']))!=nlabels
                or any(not str(p).startswith(prefix) for p in q['paths'])):raise RuntimeError('Invalid full-Aux training matrix')
    if set(data['train_id']['names'])&set(data['train_aux']['names']):raise RuntimeError('Class-name overlap')


def snapshot_sources(inputs):
    paths=set(HERE.glob('*.py'))|{HERE/'SPEC.md',PROJECT/'scripts/run_final_heads.sh'}
    for mod in list(sys.modules.values()):
        name=getattr(mod,'__file__',None)
        if name and str(name).endswith('.py') and Path(name).resolve().is_relative_to(PROJECT):paths.add(Path(name).resolve())
    return {**inputs.locked_sources,**{str(p.relative_to(PROJECT)):a.sha(p) for p in paths}}


def verify(out):
    p,c=a.read_json(out/'protocol.json'),a.read_json(out/'COMPLETE.json')
    expected=('smoke_' if p['mode']=='smoke' else '')+a.digest(p)[:16]
    if out.name!=expected or a.sha(out/'protocol.json')!=c['protocol_sha256']:raise RuntimeError('Training protocol differs')
    for record in (p,c):
        if any(record.get(k,False) for k in ('final_test_scored','formal_threshold_fitted','backbone_trained','formal_model_forward')):
            raise RuntimeError('Forbidden final scoring/backbone action')
    for rel,h in p['sources'].items():
        if a.sha(a.inside(PROJECT,rel))!=h:raise RuntimeError('Training source changed')
    for path,h in p['origins'].items():
        if a.sha(path)!=h:raise RuntimeError('Training origin changed')
    for rel,h in c['artifacts'].items():
        if a.sha(a.inside(out,rel))!=h:raise RuntimeError('Trained artifact changed')
    print('VERIFIED TRAIN-ONLY',out,flush=True)


def run(args):
    if args.mode in ('status','verify'):
        pointer=ROOT/'LATEST_RUN.json'
        if not pointer.exists():print('No full training run yet.');return
        out=Path(a.read_json(pointer)['output'])
        if args.mode=='verify':verify(out)
        else:
            print('OUTPUT',out)
            for name in ('progress.json','FAILED.json'):
                if (out/name).exists():print(name,(out/name).read_text())
            print('COMPLETE',(out/'COMPLETE.json').exists())
        return
    import torch
    rt=runtime();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    audit,quality=({},dict(technical_smoke_only=True)) if args.mode=='smoke' else audit_dependency()
    inputs=rt.BaselineInputs()
    if args.mode=='check':
        inputs.verify_unchanged();print('CHECK OK: train-only; 12 new heads / 2 ID-only transfers; no final scoring',flush=True)
        print('DATA QUALITY BOUNDARY',quality,flush=True);return
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if args.mode=='full' and args.device!='cuda':raise RuntimeError('Use CUDA for full head training')
    args.epochs,args.batch_size=(2,32) if args.mode=='smoke' else (50,256)
    seeds=(2027,) if args.mode=='smoke' else (2027,3407);total=len(seeds)*len(ARMS)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        origins={**inputs.origin_hashes,**audit}
        for seed in seeds:
            ref=spec.reference(seed,'fold1',IDONLY)
            for path in (ref['checkpoint'],ref['checkpoint'].with_suffix('.sha256')):origins[str(path)]=a.sha(path)
        protocol=dict(version='final-heads-train-only-v1',mode=args.mode,seeds=list(seeds),head_seed=3407,
            training_roles=['train_id','train_aux'],full_configuration_train_ID=90770,full_configuration_train_Aux=21489,aux_classes=10,
            epochs=args.epochs,batch_ID=args.batch_size,batch_Aux=args.batch_size,lr=.001,weight_decay=.01,
            new_arms=[asdict(x) for x in ARMS],new_heads=total,idonly_reference='same-seed historical50; no Aux exposure',
            sources=snapshot_sources(inputs),origins=origins,final_test_scored=False,formal_threshold_fitted=False,
            backbone_trained=False,formal_model_forward=False,manual_review_required=False,
            historical_final_image_data_audit_read=True,data_quality_status=quality,
            torch_version=str(torch.__version__),device=args.device)
        out=ROOT/(('smoke_' if args.mode=='smoke' else '')+a.digest(protocol)[:16]);out.mkdir(exist_ok=True)
        rt.freeze_json(out/'protocol.json',protocol)
        a.write_json(ROOT/('LATEST_SMOKE.json' if args.mode=='smoke' else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
        if (out/'COMPLETE.json').exists():verify(out);return
        progress=rt.Progress(out);models=[];job=0
        try:
            for seed in seeds:
                with progress.heartbeat('reuse_training_features_only',teacher_seed=seed):
                    parents,views,banks,cache_audit=rt.load_development(inputs,seed,args.mode=='smoke',progress)
                data={r:parents[r] for r in ('train_id','train_aux')};guard_training(data)
                if args.mode=='full' and (len(data['train_id']['paths'])!=90770 or len(data['train_aux']['paths'])!=21489):raise RuntimeError('Full training counts changed')
                a.write_json(out/f'seed{seed}'/'cache_audit.json',cache_audit)
                equal={r:rt.equal_view(q,banks,views) for r,q in data.items()}
                initial=inputs.by_seed[seed].base.ck['teacher_head'];center=None
                for arm in ARMS:
                    selected=equal if arm.route=='equal' else data
                    tensors=(torch.as_tensor(selected['train_id']['features'],device=args.device),
                        torch.as_tensor(selected['train_id']['labels'],device=args.device,dtype=torch.long),
                        torch.as_tensor(selected['train_aux']['features'],device=args.device),
                        rt.sqrt_inverse_weights(selected['train_id']['labels'],36,args.device),selected['train_aux']['names'])
                    identity=dict(run_hash=a.digest(protocol),teacher_seed=seed,fold='all_aux10',method=arm.name,
                        family=arm.family,absolute_weight=arm.absolute,uniform_weight=arm.uniform,
                        feature_route=arm.route,initial_sha256=rt.tensor_digest(initial),head_seed=3407,
                        batch_size=args.batch_size,epochs=args.epochs)
                    folder=out/f'seed{seed}'/arm.name
                    model,history=train_head(rt,arm,tensors,initial,folder,identity,center,args,progress,job,total)
                    if center is None:center=history
                    models.append(dict(teacher_seed=seed,method=arm.name,route=arm.route,origin='new_all_aux10_head',
                        checkpoint=str(folder/f'epoch_{args.epochs:02d}.pt'),epochs=args.epochs))
                    job+=1;del tensors,model
                if args.mode=='full':
                    ref=spec.reference(seed,'fold1',IDONLY);ck=rt.load_torch(ref['checkpoint'])
                    spec.validate_checkpoint(ck,ref,IDONLY,seed,rt.tensor_digest(initial));spec.id_stream_parity(ck['history'],center)
                    models.append(dict(teacher_seed=seed,method='equal_idonly',route='equal',origin='existing_ID_only_no_aux_exposure',
                        checkpoint=str(ref['checkpoint']),checkpoint_sha256=a.sha(ref['checkpoint']),epochs=50))
                del data,equal,parents,views,banks;inputs.verify_unchanged()
            if job!=total:raise RuntimeError('Incomplete training matrix')
            a.write_json(out/'MODEL_INDEX.json',models)
            for path,h in origins.items():
                if a.sha(path)!=h:raise RuntimeError('Training origin changed')
            for rel,h in protocol['sources'].items():
                if a.sha(PROJECT/rel)!=h:raise RuntimeError('Source changed during training')
            progress.update('complete',status='complete',new_heads=job,final_test_scored=False)
            artifacts={str(p.relative_to(out)):a.sha(p) for p in sorted(out.rglob('*')) if p.is_file()
                and p.name not in ('COMPLETE.json','FAILED.json','progress.json') and not p.name.endswith('.partial')}
            a.write_json(out/'COMPLETE.json',dict(status='all_aux10_train_only_complete',mode=args.mode,
                protocol_sha256=a.sha(out/'protocol.json'),new_heads=job,models=len(models),final_test_scored=False,
                formal_threshold_fitted=False,backbone_trained=False,formal_model_forward=False,artifacts=artifacts))
            verify(out);print('TRAIN-ONLY COMPLETE; final feature extraction/threshold/scoring is a separate locked stage',out,flush=True)
        except BaseException as exc:a.write_json(out/'FAILED.json',dict(error=repr(exc),final_test_scored=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('check','smoke','full','status','verify'),nargs='?',default='check')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');run(p.parse_args())
