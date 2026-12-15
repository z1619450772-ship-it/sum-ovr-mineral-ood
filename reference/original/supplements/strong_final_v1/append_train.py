"""All-Aux10 head fitting; no formal image, feature or score access."""
from dataclasses import asdict
from pathlib import Path
import os
import numpy as np
import torch
from append_spec import (PROJECT,TRAIN_ROOT,ARMS,HEAD_SEED,configuration,guard_train,
                         sha,digest,read_json,inside)
from baseline_methods import class_prior,energy_margin_fit
from baseline_run import train_head


def check_hashes(sources,references):
    for rel,h in sources.items():
        if sha(inside(PROJECT,rel))!=h:raise RuntimeError('Frozen source changed: '+rel)
    for path,h in references.items():
        if sha(path)!=h:raise RuntimeError('Read-only input changed: '+path)


def artifacts(out):
    return {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()
        and p.name not in ('COMPLETE.json','progress.json','FAILED.json') and not p.name.endswith('.partial')}


def verify_train(out):
    p,c=read_json(out/'protocol.json'),read_json(out/'COMPLETE.json')
    cfg=configuration(p['technical_smoke'])
    prefix='smoke_' if p['technical_smoke'] else ''
    if (out.name!=prefix+digest(p)[:16] or c['status']!='strong_final_training_complete'
            or c['protocol_sha256']!=sha(out/'protocol.json') or c['heads']!=cfg['new_heads']
            or c['formal_data_read'] or c['backbone_trained']):
        raise RuntimeError('Training completion/protocol differs')
    check_hashes(p['source_hashes'],p['reference_hashes'])
    for rel,h in c['artifacts'].items():
        if sha(inside(out,rel))!=h:raise RuntimeError('Trained head artifact changed: '+rel)
    lock=read_json(out/'MODEL_LOCK.json');index=read_json(out/'MODEL_INDEX.json')
    wanted={(s,a.name) for s in cfg['seeds'] for a in ARMS}
    if (len(index)!=cfg['new_heads'] or {(r['teacher_seed'],r['method']) for r in index}!=wanted
            or lock['protocol']!=digest(p) or lock['models']!=index
            or sha(out/'MODEL_LOCK.json')!=c['model_lock_sha256']):
        raise RuntimeError('Incomplete frozen model matrix')
    print('VERIFIED TRAIN',out,'heads=',len(index),'formal data CLOSED',flush=True)
    return index


def train_all(rt,inputs,main_sources,refs,sources,smoke,device):
    cfg=configuration(smoke)
    protocol=dict(version='strong-final-training-v1',technical_smoke=smoke,
        configuration=cfg,arms=[asdict(a) for a in ARMS],head_seed=HEAD_SEED,
        feature='equal12 frozen features',optimizer='AdamW',lr=.001,weight_decay=.01,
        initialization='same original ID-only Teacher classifier; new zero binary outputs',
        epoch_selection='fixed 50 after paired development50/75/100, never formal-selected',
        training_roles=['train_id','train_aux'],training_aux_classes=10,
        sample_stream='same full-Aux10 ID/Aux orders as original main at all50 epochs',
        formal_data_read=False,backbone_trained=False,device=device,
        torch_version=str(torch.__version__),numpy_version=np.__version__,
        source_hashes=sources,reference_hashes=refs)
    out=TRAIN_ROOT/(('smoke_' if smoke else '')+digest(protocol)[:16]);out.mkdir(parents=True,exist_ok=True)
    rt.freeze_json(out/'protocol.json',protocol)
    rt.write_json(TRAIN_ROOT/('LATEST_SMOKE.json' if smoke else 'LATEST_RUN.json'),dict(output=str(out),pid=os.getpid()))
    if (out/'COMPLETE.json').exists():return out,verify_train(out)
    progress=rt.Progress(out);index=[];job=0
    try:
        for seed in cfg['seeds']:
            with progress.heartbeat('load_development_training_cache',teacher_seed=seed):
                parents,views,banks,audit=rt.load_development(inputs,seed,smoke,progress)
            data={r:rt.equal_view(parents[r],banks,views) for r in ('train_id','train_aux')}
            guard_train(data,not smoke)
            initial=inputs.by_seed[seed].base.ck['teacher_head']
            counts=np.array([inputs.counts[c] for c in inputs.classes],np.float64)
            prior=(counts/counts.sum()).astype(np.float32)
            if not smoke and not np.array_equal(prior,class_prior(data['train_id']['labels'])):
                raise RuntimeError('Full Train-ID prior differs')
            teacher=rt.LinearTeacher(initial,'cpu')
            margins=energy_margin_fit(rt.logits(teacher,data['train_id']['features'],'cpu'),2.)
            rt.write_json(out/f'seed{seed}'/'training_audit.json',dict(cache=audit,
                train_id_n=len(data['train_id']['paths']),train_aux_n=len(data['train_aux']['paths']),
                aux_classes=sorted(set(data['train_aux']['names'].tolist())),prior=prior.tolist(),margins=margins,
                id_paths_sha256=digest(data['train_id']['paths'].tolist()),
                aux_paths_sha256=digest(data['train_aux']['paths'].tolist()),technical_smoke_only=smoke))
            tensors=(torch.as_tensor(data['train_id']['features'],device=device),
                torch.as_tensor(data['train_id']['labels'],dtype=torch.long,device=device),
                torch.as_tensor(data['train_aux']['features'],device=device),
                rt.sqrt_inverse_weights(data['train_id']['labels'],36,device),
                torch.as_tensor(prior,device=device),data['train_aux']['names'])
            for arm in ARMS:
                identity=dict(protocol=digest(protocol),teacher_seed=seed,fold='all_aux10',
                    method=arm.name,arm=asdict(arm),epochs=cfg['epochs'],batch_size=cfg['batch_size'],
                    head_seed=HEAD_SEED,initial_sha256=rt.tensor_digest(initial))
                folder=out/f'seed{seed}'/arm.name
                model,history=train_head(rt,arm,tensors,initial,folder,identity,
                    None if smoke else main_sources[seed]['history'],cfg,device,progress,job,cfg['new_heads'],margins)
                path=folder/'latest.pt'
                index.append(dict(teacher_seed=seed,method=arm.name,arm=asdict(arm),
                    checkpoint=str(path),sha256=sha(path),epochs=len(history),
                    training_identity=identity,margins=margins))
                job+=1;del model,history
            del tensors,data,parents,views,banks,teacher
            if device.startswith('cuda'):torch.cuda.empty_cache()
        if job!=cfg['new_heads']:raise RuntimeError('Incomplete training jobs')
        rt.freeze_json(out/'MODEL_INDEX.json',index)
        rt.freeze_json(out/'MODEL_LOCK.json',dict(protocol=digest(protocol),models=index,
            all_models_complete=True,formal_data_read=False,backbone_trained=False))
        with progress.heartbeat('verify_read_only_training_inputs'):
            inputs.verify_unchanged();check_hashes(sources,refs)
        rt.write_json(out/'COMPLETE.json',dict(status='strong_final_training_complete',heads=job,
            protocol_sha256=sha(out/'protocol.json'),model_lock_sha256=sha(out/'MODEL_LOCK.json'),
            formal_data_read=False,backbone_trained=False,artifacts=artifacts(out)))
        progress.update('training_complete',status='complete',heads=job,percent=100.,formal_data_read=False)
        verify_train(out)
        return out,index
    except BaseException as exc:
        rt.write_json(out/'FAILED.json',dict(error=repr(exc),resumable=True,formal_data_read=False));raise
