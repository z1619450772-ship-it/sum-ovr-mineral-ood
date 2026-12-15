#!/usr/bin/env python
"""Fixed Sum-OvR: export discovery seed and independently train confirmation seeds."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from mineral_ftof.abstention import auxiliary_group_ids
from mineral_ftof.data import ManifestImageDataset, read_manifest, deterministic_limit
from mineral_ftof.hardovr_confirmation import train_head, decision_evidence
from mineral_ftof.lora import inject_dinov2_qv_lora, trainable_state_dict
from mineral_ftof.manifest import _file_sha256
from mineral_ftof.models import LinearHead, sqrt_inverse_weights
from mineral_ftof.submission_eval import evaluate, paired_group_far_ci
from mineral_ftof.sumovr_eval import PRIMARY, HEAD_SPECS, fit_scorers, score_features, fit_thresholds
from run_hardovr_controls import prepare as audit_data, load_cache, atomic_torch_save
from run_submission_minimal import PROJECT, frozen_features, json_write, npz_write
from run_pilot import make_extractor
from run_ovr_formal import training_transform
from sumovr_training import train_id_lora_progress

DISCOVERY = PROJECT/'results/hardovr_controls_v1/c1013dcfaf6cb67a'
OLD_CACHE = PROJECT/'results/submission_minimal_v1/93afce5ad149a0f2/cache/id'
ROLES = ('threshold_id','test_id','ood_v23','ood_v24')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def save_checked(path, value):
    atomic_torch_save(path,value)
    path.with_suffix('.sha256').write_text(_file_sha256(path)+'\n')


def load_checked(path):
    if _file_sha256(path) != path.with_suffix('.sha256').read_text().strip():
        raise RuntimeError(f'Checkpoint checksum mismatch: {path}')
    return torch.load(path,map_location='cpu',weights_only=True)


def prepare(args):
    audit,ck,training,eval_rows = audit_data(args)
    done = json.loads((DISCOVERY/'COMPLETE.json').read_text())
    source_protocol = json.loads((DISCOVERY/'protocol.json').read_text())
    if done['status']!='complete' or done['metrics_sha256']!=_file_sha256(DISCOVERY/'metrics.json'):
        raise RuntimeError('Discovery run incomplete or modified')
    for key in ('manifest_hashes','checkpoint_hashes','base_weight_sha256'):
        if source_protocol[key] != audit[key]:
            raise RuntimeError('Discovery provenance changed')
    frozen = json.loads((DISCOVERY/'thresholds_before_test.json').read_text())
    if frozen['protocol_hash'] != digest(source_protocol):
        raise RuntimeError('Discovery threshold provenance mismatch')
    for name in ('none','mean_020','hard_020','mean_sum'):
        key = 'seed2026_'+name
        if _file_sha256(DISCOVERY/f'{key}.pt') != frozen['heads'][key]:
            raise RuntimeError('Discovery head changed')
    cfg = ck['config']
    expected = {'teacher_epochs':8,'head_epochs':25,'batch_size':64,'lora_lr':.0002,
                'head_lr':.001,'warmup_epochs':1,'no_amp':False,'lora_rank':16,
                'lora_alpha':16.,'lora_dropout':.05,'max_train_per_class':0,'max_aux_per_class':0}
    if any(cfg[k]!=v for k,v in expected.items()):
        raise RuntimeError('Unexpected original teacher settings; refusing unmatched confirmation')
    scripts = ['run_sumovr_confirmation.py','sumovr_training.py','run_ovr_formal.py',
               'run_pilot.py','run_hardovr_controls.py','run_submission_minimal.py']
    protocol = {'version':'sumovr-confirmation-v1','primary':'sum_ovr',
        'discovery_seed':2026,'planned_confirmation_seeds':[3407,2027],
        'head_specs':[list(s) for s in HEAD_SPECS], 'teacher_settings':expected,
        'head_settings':{'epochs':25,'lr':.001,'batch_size':256,'weight_decay':.01},
        'coverage':.95,'memory_cap_per_id_class':1000,'knn_k':50,'vim_dimension':512,
        'evidence':'architecture selected retrospectively; new seeds test training stability, NOT unseen-test generalization',
        'teacher_selection':'Calibration-ID macro accuracy only',
        'head_selection':'fixed epoch25, no selection by test',
        'threshold_selection':'Threshold-ID only, all thresholds saved before test scoring',
        'feature_batch_size':args.batch_size,'workers':args.workers,'bootstrap':args.bootstrap,
        'discovery_metrics_sha256':done['metrics_sha256'],
        'discovery_protocol_sha256':_file_sha256(DISCOVERY/'protocol.json'),
        'data_audit':{k:audit[k] for k in ('manifest_hashes','checkpoint_hashes','base_weight_sha256',
            'source_cache_sha256','training_size_mtime_inventory_sha256','evaluation_size_mtime_inventory_sha256',
            'training_counts','classes','train_counts_full')},
        'source_hashes':{**audit['implementation_hashes'],
            **{f'scripts/{s}':_file_sha256(PROJECT/'scripts'/s) for s in scripts}},
        'torch_version':str(torch.__version__),'numpy_version':np.__version__,
        'limitations':['no automatic domain-baseline repair or robustness tests',
          'last-layer shrinkage Mahalanobis without perturbation; capped Train-ID bank',
          'auxiliary exposure used by head, not an OOD-free method',
          'raw sigmoid is not calibrated mineral probability',
          'sum reduction/stronger supervision is not claimed as novel theory']}
    print('SUM-OVR PREFLIGHT OK; new full training seeds requested:',args.seeds,flush=True)
    return protocol,ck,training,eval_rows


def train_seed(seed,out,protocol,parent,training,args,device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    token = digest(protocol)
    teacher_path = out/'teacher_complete.pt'
    if teacher_path.exists():
        ck = load_checked(teacher_path)
        if ck['protocol_hash']!=token or ck['config']['seed']!=seed:
            raise RuntimeError('Teacher provenance mismatch')
        print('REUSE completed 8-epoch teacher',flush=True)
    else:
        backbone,transform = make_extractor('dinov2_vitb14',device)
        cfg = dict(protocol['teacher_settings'])
        cfg.update({'seed':seed,'oe_epochs':0,
            'manifest_sha256':protocol['data_audit']['manifest_hashes']['v23'],
            'dinov2_weight_sha256':protocol['data_audit']['base_weight_sha256']})
        inject_dinov2_qv_lora(backbone,last_blocks=4,rank=16,alpha=16.,dropout=.05)
        teacher = LinearHead(768,len(parent['classes'])).to(device)
        all_rows = read_manifest(PROJECT/'manifests/v23_final/fold1.csv')
        calibration = [r for r in all_rows if r['role']=='calibration_id']
        weights = sqrt_inverse_weights(np.array([r['label_idx'] for r in training['train_id']]),len(parent['classes']),device)
        print(f'TRAIN full ID-LoRA seed={seed}: 8 epochs; ONLY Train-ID + Calibration-ID',flush=True)
        history,best = train_id_lora_progress(backbone,teacher,
            ManifestImageDataset(PROJECT.parent/'dataset_v23',training['train_id'],training_transform()),
            ManifestImageDataset(PROJECT.parent/'dataset_v23',calibration,transform),
            weights,len(parent['classes']),device,out,epochs=8,lora_lr=.0002,head_lr=.001,
            batch_size=64,workers=args.workers,warmup_epochs=1,amp=True,seed=seed)
        ck = {'config':cfg,'classes':parent['classes'],'protocol_hash':token,
              'backbone_trainable':trainable_state_dict(backbone),
              'teacher_head':{k:v.detach().cpu().clone() for k,v in teacher.state_dict().items()},
              'teacher_best_epoch':best,'teacher_history':history}
        save_checked(teacher_path,ck)
        del backbone,teacher; torch.cuda.empty_cache()
    arrays = frozen_features('train_full',ck,training,
        {r:PROJECT.parent/'dataset_v23' for r in training},out,args)
    groups,_ = auxiliary_group_ids(arrays['train_aux']['names'],
        [r['source_group'] for r in training['train_aux']],'semantic')
    teacher = LinearHead(768,len(ck['classes'])).to(device); teacher.load_state_dict(ck['teacher_head'])
    heads = {}
    for i,(name,mode,weight) in enumerate(HEAD_SPECS):
        path = out/f'head_{name}.pt'
        print(f'HEAD {i+1}/{len(HEAD_SPECS)} seed={seed}: {name}',flush=True)
        if path.exists():
            value = load_checked(path)
            if value['protocol_hash']!=token or value['seed']!=seed or value['name']!=name or len(value['history'])!=25:
                raise RuntimeError('Head provenance mismatch')
        else:
            def progress(history):
                json_write(out/f'{name}_history.json',history)
                print(json.dumps({'seed':seed,'head':name,**history[-1]}),flush=True)
            head,history = train_head(teacher,arrays['train_id']['features'],arrays['train_id']['labels'],
                arrays['train_aux']['features'],groups,len(ck['classes']),device,
                mode=mode,weight=weight,seed=seed,on_epoch=progress)
            value = {'state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                     'protocol_hash':token,'seed':seed,'name':name,'history':history}
            save_checked(path,value)
        heads[name] = value['state']
    selected = deterministic_limit(training['train_id'],1000,'energy-safeguarded-knn-v1:fold1:train-id')
    lookup = {r['relative_path']:i for i,r in enumerate(training['train_id'])}
    indices = np.array([lookup[r['relative_path']] for r in selected])
    memory = {k:v[indices] for k,v in arrays['train_id'].items()}
    return ck,heads,memory


def discovery_models(parent,eval_rows):
    heads = {}
    for name,_,_ in HEAD_SPECS:
        source_name = 'mean_sum' if name==PRIMARY else name
        heads[name] = load_checked(DISCOVERY/f'seed2026_{source_name}.pt')['state']
    memory = load_cache(OLD_CACHE/'train_id.npz',eval_rows['train_id'])
    return parent,heads,memory


def evaluate_seed(seed,out,protocol,ck,heads,memory,rows,args,device):
    def get(role):
        if seed==2026:
            return load_cache(OLD_CACHE/f'{role}.npz',rows[role])
        return frozen_features('eval',ck,{role:rows[role]},
            {role:PROJECT.parent/('dataset_v24' if role=='ood_v24' else 'dataset_v23')},out,args)[role]
    print('FIT frozen Train-ID statistical baselines',flush=True)
    fit = fit_scorers(ck['teacher_head'],heads,memory['features'],memory['labels'],device)
    arrays = {'threshold_id':get('threshold_id')}
    raw,prediction,teacher_values,expert_values = {},{},{},{}
    s,p,t,z = score_features(fit,arrays['threshold_id']['features'])
    cuts = fit_thresholds(s)
    raw['threshold_id'],prediction['threshold_id']=s,p
    package = {'version':'sumovr-inference-v1','method':PRIMARY,'seed':seed,
        'protocol_hash':digest(protocol),'classes':ck['classes'],
        'config':{k:ck['config'][k] for k in ('lora_rank','lora_alpha','lora_dropout')},
        'base_weight_sha256':protocol['data_audit']['base_weight_sha256'],
        'backbone_trainable':ck['backbone_trainable'],'teacher_head':ck['teacher_head'],
        'expert_head':heads[PRIMARY],'threshold':float(cuts[PRIMARY])}
    save_checked(out/'sumovr.pt',package)
    json_write(out/'thresholds_before_test.json',{'protocol_hash':digest(protocol),'thresholds':cuts,
        'model_sha256':_file_sha256(out/'sumovr.pt'),'head_state_hash_scope':'main head in packaged model'})
    for role in ROLES[1:]:
        print(f'EVALUATE seed={seed} {role}',flush=True)
        arrays[role] = get(role)
        s,p,t,z = score_features(fit,arrays[role]['features'])
        raw[role],prediction[role],teacher_values[role],expert_values[role] = s,p,t,z
    methods = {n:{r:raw[r][n] for r in ROLES} for n in cuts}
    metrics,comparisons,flat = {},{},[]
    for version in ('v23','v24'):
        role = 'ood_'+version
        metrics[version],comparisons[version] = {},{}
        for name,scores in methods.items():
            m = evaluate(scores,prediction,arrays,ck['classes'],protocol['data_audit']['train_counts_full'],cuts[name],role)
            metrics[version][name] = m
            flat.append({'dataset':version,'method':name,**{k:v for k,v in m.items() if isinstance(v,(int,float)) or v is None}})
        for ref in ('energy','none','mean_020','hard_020'):
            ci = paired_group_far_ci(methods[ref][role]>=cuts[ref],methods[PRIMARY][role]>=cuts[PRIMARY],
                arrays[role]['names'],np.array([r['source_group'] for r in rows[role]]),repeats=args.bootstrap)
            comparisons[version][PRIMARY+' vs '+ref] = ci
    result = {'seed':seed,'phase':'discovery-selected' if seed==2026 else 'training-seed-confirmation',
              'protocol_hash':digest(protocol),'metrics':metrics,'comparisons':comparisons,
              'fit_metadata':{'memory_n':len(memory['features']),'mahalanobis_shrinkage':fit['shrinkage'],
                              'vim_alpha':fit['vim'].alpha}}
    json_write(out/'metrics.json',result)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    with (out/'evidence.csv').open('w',newline='') as f:
        fields=['role','path','true_label','teacher','expert','score','runner_score','accepted',
                'teacher_expert_disagree','prediction','threshold']
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for role in ROLES[1:]:
            e=decision_evidence(teacher_values[role],expert_values[role],cuts[PRIMARY])
            for i,row in enumerate(rows[role]):
                values={k:v[i].item() for k,v in e.items()}
                for k in ('teacher','expert','prediction'):
                    values[k]=ck['classes'][values[k]] if values[k]>=0 else 'unknown'
                w.writerow({'role':role,'path':row['relative_path'],'true_label':row['label'],
                            'threshold':cuts[PRIMARY],**values})
    npz_write(out/'scores.npz',{**{f'{n}__{r}':v for n,s in methods.items() for r,v in s.items()},
        **{f'prediction__{r}':v for r,v in prediction.items()},
        **{f'paths__{r}':a['paths'] for r,a in arrays.items()}})
    if seed==2026:
        old=json.loads((DISCOVERY/'metrics.json').read_text())['metrics']
        for version in ('v23','v24'):
            for key in ('macro_far','macro_auroc','macro_f1_k1','id_acceptance'):
                if abs(metrics[version][PRIMARY][key]-old[version]['seed2026_mean_sum_max'][key])>1e-8:
                    raise RuntimeError('Discovery main-method replay mismatch')
    lines=['# Sum-OvR seed '+str(seed),'',result['phase'],
        '主方法 sum_ovr；sum_aligned 仅为固定次要消融。不根据结果更换主方法。','',
        '|数据|方法|macro FAR↓|macro AUROC↑|FPR ID@OOD95↓|K+1 F1↑|ID接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in flat:
        lines.append('|'+r['dataset']+'|'+r['method']+'|'+'|'.join(f'{r[k]:.4f}' for k in
            ('macro_far','macro_auroc','fpr_id_at_ood95','macro_f1_k1','id_acceptance'))+'|')
    lines+=['','所有新 seed 重新训练 ID-LoRA 与检测头。已观察测试集上的训练稳定性确认不是新增独立测试集。',
            '领域基线公平复现、扰动测试、数据许可与地学标签说明仍未由本脚本解决。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def aggregate(root):
    completed=[]
    for seed in (2026,3407,2027):
        out=root/f'seed{seed}'
        if (out/'COMPLETE.json').exists():
            done=json.loads((out/'COMPLETE.json').read_text())
            if done['metrics_sha256']!=_file_sha256(out/'metrics.json'):
                raise RuntimeError('Aggregate input checksum mismatch')
            completed.append(json.loads((out/'metrics.json').read_text()))
    stats={}
    keys=('macro_far','macro_auroc','fpr_id_at_ood95','macro_f1_k1','id_acceptance','oscr_v2')
    for phase,rs in [('confirmation_only',[r for r in completed if r['seed']!=2026]),
                     ('discovery_plus_confirmation_descriptive',completed)]:
        stats[phase]={}
        for version in ('v23','v24'):
            stats[phase][version]={}
            if not rs: continue
            for name in rs[0]['metrics'][version]:
                stats[phase][version][name]={k:{'n':len(rs),
                    'mean':float(np.mean([r['metrics'][version][name][k] for r in rs])),
                    'sample_sd':float(np.std([r['metrics'][version][name][k] for r in rs],ddof=1)) if len(rs)>1 else None}
                    for k in keys}
    json_write(root/'aggregate.json',{'completed_seeds':[r['seed'] for r in completed],
        'confirmation_complete':{3407,2027}.issubset({r['seed'] for r in completed}),'statistics':stats})
    print('AGGREGATE completed seeds:',[r['seed'] for r in completed],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',choices=(3407,2027),default=[3407])
    p.add_argument('--export-only',action='store_true',help='Only export/evaluate the already trained discovery model')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--batch-size',type=int,default=128,help='Feature batch only; teacher batch fixed64')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--output-root',type=Path,default=PROJECT/'results/sumovr_confirmation_v1')
    args=p.parse_args()
    if args.batch_size<1 or args.workers<0 or args.bootstrap<100 or len(set(args.seeds))!=len(args.seeds):
        p.error('Invalid execution settings')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    protocol,parent,training,rows=prepare(args)
    if args.preflight_only:
        print('CHECK ONLY: no training or image inference.'); return
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    root=args.output_root.resolve()/digest(protocol)[:16]; root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'protocol.json').exists() and json.loads((root/'protocol.json').read_text())!=protocol:
            raise RuntimeError('Protocol collision')
        json_write(root/'protocol.json',protocol)
        print(f'OUTPUT_ROOT={root}',flush=True)
        for seed in [2026]+([] if args.export_only else args.seeds):
            out=root/f'seed{seed}'; out.mkdir(exist_ok=True)
            if (out/'COMPLETE.json').exists():
                d=json.loads((out/'COMPLETE.json').read_text())
                if d['metrics_sha256']!=_file_sha256(out/'metrics.json') or d['model_sha256']!=_file_sha256(out/'sumovr.pt'):
                    raise RuntimeError('Completed result changed')
                print(f'REUSE COMPLETE seed={seed}',flush=True); continue
            if shutil.disk_usage(root).free<2*1024**3: raise RuntimeError('Need 2 GiB free; no automatic deletion')
            start=time.time()
            try:
                ck,heads,memory=discovery_models(parent,rows) if seed==2026 else train_seed(seed,out,protocol,parent,training,args,'cuda')
                evaluate_seed(seed,out,protocol,ck,heads,memory,rows,args,'cuda')
                json_write(out/'COMPLETE.json',{'status':'complete','seed':seed,'elapsed_seconds':time.time()-start,
                    'metrics_sha256':_file_sha256(out/'metrics.json'),'model_sha256':_file_sha256(out/'sumovr.pt')})
                print(f'COMPLETE seed={seed}: {out}/REPORT.md',flush=True)
                del ck,heads,memory; torch.cuda.empty_cache()
            except Exception as exc:
                json_write(out/'FAILURE.json',{'type':type(exc).__name__,'message':str(exc)})
                raise
        aggregate(root)
        print('REQUESTED JOBS COMPLETE; see aggregate.json. No unrequested seeds started.',flush=True)


if __name__=='__main__': main()
