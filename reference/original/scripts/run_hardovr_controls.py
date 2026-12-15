#!/usr/bin/env python
"""Retrospective, frozen-backbone Hard-OvR scale controls. Never trains a backbone."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from mineral_ftof.abstention import auxiliary_group_ids
from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import read_manifest
from mineral_ftof.hardovr_confirmation import HEAD_SPECS, train_head, decision_evidence
from mineral_ftof.manifest import _file_sha256
from mineral_ftof.models import LinearHead, logits, msp_score, max_logit_score
from mineral_ftof.ovr import ovr_score, teacher_aligned_ovr_score
from mineral_ftof.fusion import energy_known_score
from mineral_ftof.submission_eval import evaluate, paired_group_far_ci
from run_submission_minimal import (PROJECT, preflight, frozen_features, json_write,
                                    npz_write)

SOURCE = PROJECT/'results/submission_minimal_v1/93afce5ad149a0f2'
EVAL_ROLES = ('threshold_id', 'test_id', 'ood_v23', 'ood_v24')


def load_cache(path, rows):
    side = path.with_suffix('.sha256')
    if not path.is_file() or not side.is_file() or _file_sha256(path) != side.read_text().strip():
        raise RuntimeError(f'Missing/corrupt source cache: {path}')
    with np.load(path, allow_pickle=False) as f:
        a = {k:f[k] for k in f.files}
    if a['paths'].tolist() != [r['relative_path'] for r in rows]:
        raise RuntimeError('Source cache path/order mismatch')
    if a['labels'].tolist() != [r['label_idx'] for r in rows] or a['names'].tolist() != [r['label'] for r in rows]:
        raise RuntimeError('Source cache labels mismatch')
    if a['features'].shape != (len(rows), 768) or not np.isfinite(a['features']).all():
        raise RuntimeError('Invalid source features')
    return a


def atomic_torch_save(path, value):
    tmp = path.with_name(path.name+'.partial')
    torch.save(value, tmp)
    os.replace(tmp, path)


def prepare(args):
    parent, checkpoints, eval_rows, roots, _ = preflight(args)
    completed = json.loads((SOURCE/'COMPLETE.json').read_text())
    if completed['status'] != 'complete' or completed['metrics_sha256'] != _file_sha256(SOURCE/'metrics.json'):
        raise RuntimeError('Parent supplement not complete/intact')
    source_protocol = json.loads((SOURCE/'protocol.json').read_text())
    for key in ('checkpoint_hashes', 'manifest_hashes', 'base_weight_sha256'):
        if source_protocol[key] != parent[key]:
            raise RuntimeError(f'Source provenance mismatch: {key}')
    all_rows = read_manifest(PROJECT/'manifests/v23_final/fold1.csv')
    training = {r:[x for x in all_rows if x['role']==r] for r in ('train_id','train_aux')}
    inventory = hashlib.sha256()
    for role, rows in training.items():
        if not rows:
            raise RuntimeError('Empty training role')
        prefix = 'ID/' if role == 'train_id' else 'Train_OOD/'
        for r in rows:
            if not r['relative_path'].startswith(prefix):
                raise RuntimeError('Forbidden training path')
            stat = (PROJECT.parent/'dataset_v23'/r['relative_path']).stat()
            if stat.st_size != r['bytes']:
                raise RuntimeError('Training image size mismatch')
            inventory.update(f'{r["relative_path"]}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    if set(r['label'] for r in training['train_aux']) & set(parent['classes']):
        raise RuntimeError('Auxiliary/ID label overlap')
    source_hashes = {}
    for role in EVAL_ROLES:
        p = SOURCE/'cache/id'/f'{role}.npz'
        expected = p.with_suffix('.sha256').read_text().strip()
        if _file_sha256(p) != expected:
            raise RuntimeError(f'Source cache checksum failed: {role}')
        source_hashes[role] = expected
    protocol = {
        'version':'hardovr-scale-controls-v1', 'backbone_seed':2026,
        'head_seeds':args.seeds, 'head_epochs':25, 'head_lr':.001,
        'head_batch_size':256, 'head_weight_decay':.01,
        'head_specs':[list(v) for v in HEAD_SPECS],
        'primary':'hard_020_max', 'secondary':'hard_020_aligned',
        'score':'float32 sigmoid; max expert; accept >= ID-only threshold',
        'threshold':'95% empirical coverage on Threshold-ID, frozen before Test cache loading',
        'selection':'all five heads saved at epoch25 BEFORE any test scoring; report all',
        'evidence_level':'retrospective scale sensitivity; optional head-seed stability on ONE frozen backbone',
        'no_backbone_training':True, 'no_test_ood_training':True,
        'classes':parent['classes'], 'train_counts_full':parent['train_counts_full'],
        'manifest_hashes':parent['manifest_hashes'],
        'checkpoint_hashes':parent['checkpoint_hashes'],
        'base_weight_sha256':parent['base_weight_sha256'],
        'source_metrics_sha256':completed['metrics_sha256'],
        'source_cache_sha256':source_hashes,
        'training_counts':{r:len(v) for r,v in training.items()},
        'training_size_mtime_inventory_sha256':inventory.hexdigest(),
        'evaluation_size_mtime_inventory_sha256':parent['image_size_mtime_inventory_sha256'],
        'implementation_hashes':parent['implementation_hashes'],
        'runner_sha256':_file_sha256(Path(__file__)),
        'torch_version':str(torch.__version__), 'numpy_version':np.__version__,
        'feature_batch_size':args.batch_size, 'workers':args.workers,
        'bootstrap':args.bootstrap,
        'limitations':['not independent unseen-test confirmation',
          'not complete backbone multi-seed replication',
          'mean strength sweep is not exact gradient matching',
          'sigmoid scores are not calibrated class probabilities',
          'filename-group bootstrap is not verified specimen bootstrap',
          'no repaired domain baseline, no new robustness experiment',
          'no guaranteed publication, deployment safety, or universal superiority'],
    }
    print('CONTROL PREFLIGHT OK:',protocol['training_counts'],flush=True)
    return protocol, checkpoints['id'], training, eval_rows


def load_head(path, teacher, protocol_hash, seed, name, mode, weight, device='cuda'):
    value = torch.load(path, map_location='cpu', weights_only=True)
    if value['protocol_hash'] != protocol_hash or value['seed'] != seed or value['name'] != name:
        raise RuntimeError('Head provenance mismatch')
    if value['mode'] != mode or value['weight'] != weight or len(value['history']) != 25:
        raise RuntimeError('Incomplete/incompatible head')
    h = LinearHead(teacher.linear.in_features, teacher.linear.out_features).to(device)
    h.load_state_dict(value['state'], strict=True)
    if any(not torch.isfinite(p).all() for p in h.parameters()):
        raise RuntimeError('Non-finite head checkpoint')
    return h


def run(output, protocol, ck, training_rows, eval_rows, args, device='cuda'):
    protocol_hash = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    training = frozen_features('id_fulltrain', ck, training_rows,
        {r:PROJECT.parent/'dataset_v23' for r in training_rows}, output, args)
    threshold_arrays = load_cache(SOURCE/'cache/id/threshold_id.npz',eval_rows['threshold_id'])
    teacher = LinearHead(768,len(ck['classes'])).to(device)
    teacher.load_state_dict(ck['teacher_head'])
    teacher.eval()
    tp = logits(teacher,threshold_arrays['features'],device).argmax(axis=1)
    groups,_ = auxiliary_group_ids(training['train_aux']['names'],
        [r['source_group'] for r in training_rows['train_aux']], 'semantic')
    cuts, trained = {}, {}
    total = len(args.seeds)*len(HEAD_SPECS)
    for seed in args.seeds:
        for name, mode, weight in HEAD_SPECS:
            key = f'seed{seed}_{name}'
            path = output/f'{key}.pt'
            side = path.with_suffix('.sha256')
            print(f'HEAD {len(trained)+1}/{total}: {key}',flush=True)
            if path.exists() and side.exists():
                if _file_sha256(path) != side.read_text().strip():
                    raise RuntimeError('Saved head checksum mismatch')
                head = load_head(path,teacher,protocol_hash,seed,name,mode,weight,device)
                print('REUSE completed head',flush=True)
            else:
                def progress(history):
                    json_write(output/f'{key}_history.json',history)
                    print(json.dumps({'head':key,**history[-1]}),flush=True)
                head,history = train_head(teacher,training['train_id']['features'],
                    training['train_id']['labels'],training['train_aux']['features'],
                    groups,len(ck['classes']),device,mode=mode,weight=weight,seed=seed,
                    on_epoch=progress)
                atomic_torch_save(path,{'state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                    'protocol_hash':protocol_hash,'seed':seed,'name':name,
                    'mode':mode,'weight':weight,'history':history})
                side.write_text(_file_sha256(path)+'\n')
            z = logits(head,threshold_arrays['features'],device)
            cuts[key+'_max'] = id_threshold(ovr_score(z),.95)
            if name == 'hard_020':
                cuts[key+'_aligned'] = id_threshold(teacher_aligned_ovr_score(z,tp),.95)
            trained[key] = head
    # No test cache arrays have been loaded in training. Freeze ALL heads/thresholds first.
    json_write(output/'thresholds_before_test.json',{'protocol_hash':protocol_hash,
        'thresholds':cuts,'heads':{k:_file_sha256(output/f'{k}.pt') for k in trained}})
    del training
    arrays = {r:load_cache(SOURCE/'cache/id'/f'{r}.npz',eval_rows[r]) for r in EVAL_ROLES}
    teacher_z = {r:logits(teacher,arrays[r]['features'],device) for r in EVAL_ROLES}
    prediction = {r:z.argmax(axis=1) for r,z in teacher_z.items()}
    methods = {}
    for name,fn in [('energy',energy_known_score),('msp',msp_score),('maxlogit',max_logit_score)]:
        s = {r:fn(z) for r,z in teacher_z.items()}
        methods['id_'+name] = (s,id_threshold(s['threshold_id'],.95))
    all_experts = {}
    for key, head in trained.items():
        z = {r:logits(head,arrays[r]['features'],device) for r in EVAL_ROLES}
        methods[key+'_max'] = ({r:ovr_score(v) for r,v in z.items()}, cuts[key+'_max'])
        if key.endswith('hard_020'):
            all_experts[key] = z
            methods[key+'_aligned'] = ({r:teacher_aligned_ovr_score(v,prediction[r]) for r,v in z.items()},cuts[key+'_aligned'])
    metrics, summary, comparisons = {}, [], {}
    for version in ('v23','v24'):
        role = 'ood_'+version
        metrics[version], comparisons[version] = {}, {}
        for name,(score,cut) in methods.items():
            m = evaluate(score,prediction,arrays,ck['classes'],protocol['train_counts_full'],cut,role)
            metrics[version][name] = m
            summary.append({'dataset':version,'method':name,**{k:v for k,v in m.items()
                           if isinstance(v,(float,int)) or v is None}})
        for seed in args.seeds:
            candidate = f'seed{seed}_hard_020_max'
            for ref in ['id_energy',*[f'seed{seed}_{n}_max' for n,_,_ in HEAD_SPECS if n!='hard_020']]:
                rs,rt = methods[ref]; cs,ct = methods[candidate]
                ci = paired_group_far_ci(rs[role]>=rt,cs[role]>=ct,arrays[role]['names'],
                    np.array([r['source_group'] for r in eval_rows[role]]),repeats=args.bootstrap)
                ci['delta_auroc'] = metrics[version][candidate]['macro_auroc']-metrics[version][ref]['macro_auroc']
                ci['delta_id_acceptance'] = metrics[version][candidate]['id_acceptance']-metrics[version][ref]['id_acceptance']
                comparisons[version][candidate+' vs '+ref] = ci
    json_write(output/'metrics.json',{'protocol':protocol,'metrics':metrics,'comparisons':comparisons})
    with (output/'summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    with (output/'evidence.csv').open('w',newline='') as f:
        fields = ['seed','role','path','true_label','teacher','expert','score','runner_score',
                  'accepted','teacher_expert_disagree','prediction','threshold']
        w = csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for key,z in all_experts.items():
            cut = cuts[key+'_max']
            for role in ('test_id','ood_v23','ood_v24'):
                evidence = decision_evidence(teacher_z[role],z[role],cut)
                for i,row in enumerate(eval_rows[role]):
                    values = {k:v[i].item() for k,v in evidence.items()}
                    for field in ('teacher','expert','prediction'):
                        values[field] = ck['classes'][values[field]] if values[field]>=0 else 'unknown'
                    w.writerow({'seed':key,'role':role,'path':row['relative_path'],
                        'true_label':row['label'],'threshold':cut,**values})
    npz_write(output/'scores.npz',{**{f'{n}__{r}':v for n,(s,_) in methods.items() for r,v in s.items()},
        **{f'prediction__{r}':p for r,p in prediction.items()},
        **{f'paths__{r}':a['paths'] for r,a in arrays.items()}})
    lines = ['# Hard-OvR 小头机制验证','',
        '这是已观察 v23/v24 上的回顾性消融；固定 backbone seed2026。不是新测试集或完整模型多 seed。',
        '主方法事先固定为 hard_020_max。所有设置完整报告，不根据测试集选权重、epoch 或 seed。',
        'mean_sum 等于 0.2×36 类负损失之和；强度对照不是精确梯度匹配。','',
        '|数据|方法|macro FAR↓|macro AUROC↑|FPR(ID@OOD95)↓|K+1 F1↑|ID 接受率|',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in summary:
        lines.append('|'+row['dataset']+'|'+row['method']+'|'+ '|'.join(
            f'{row[k]:.4f}' for k in ('macro_far','macro_auroc','fpr_id_at_ood95','macro_f1_k1','id_acceptance'))+'|')
    lines += ['', '## 如何得出结论','',
        '- 同 seed 比较 hard 与 none/mean：控制骨干、初始化、数据、更新步数。',
        '- 若增强 mean 后追平 hard，只能写曝光/负监督有效，不能断言收益来自困难负选择。',
        '- 若 hard 在固定强度对照下仍更好，支持本范围内的选择机制；不能排除所有强度或梯度尺度解释。',
        '- 同时报 ID 覆盖率、尾类接受率、误接受 ID 分类错误，不能仅靠收紧阈值宣布改善。',
        '- CI 是固定模型/阈值下的描述区间，非多重检验校正，也不代表训练方差。',
        '- evidence.csv 给的是决策依据，不是颜色/晶形/解理等地学因果解释。',
        '- 完整模型独立 seed、领域基线公平复现、图像许可/标签语义说明仍是投稿前事项。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=[2026],help='HEAD seeds only; backbone always seed2026')
    p.add_argument('--batch-size',type=int,default=128,help='feature extraction batch size')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--output-root',type=Path,default=PROJECT/'results/hardovr_controls_v1')
    args = p.parse_args()
    if args.batch_size<1 or args.workers<0 or args.bootstrap<100 or len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=2**32 for s in args.seeds):
        p.error('Invalid batch/workers/bootstrap/seeds')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.manual_seed(2026); np.random.seed(2026)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    protocol,ck,training,rows = prepare(args)
    if args.preflight_only:
        print('CHECK ONLY: no training/inference/test scoring.',flush=True); return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    token = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_root.resolve()/token
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text()) != protocol:
            raise RuntimeError('Protocol collision')
        json_write(output/'protocol.json',protocol)
        if (output/'COMPLETE.json').exists():
            done = json.loads((output/'COMPLETE.json').read_text())
            if done['metrics_sha256'] != _file_sha256(output/'metrics.json'):
                raise RuntimeError('Completed metrics modified')
            print(f'Already complete: {output}/REPORT.md',flush=True); return
        if shutil.disk_usage(output).free < 2*1024**3:
            raise RuntimeError('Need at least 2 GiB free; no automatic deletion')
        print(f'OUTPUT={output}\nGPU={torch.cuda.get_device_name(0)}',flush=True)
        start = time.time()
        try:
            run(output,protocol,ck,training,rows,args)
            json_write(output/'COMPLETE.json',{'status':'complete','elapsed_seconds':time.time()-start,
                       'metrics_sha256':_file_sha256(output/'metrics.json')})
            print(f'COMPLETE: {output}/REPORT.md',flush=True)
        except Exception as exc:
            json_write(output/'FAILURE.json',{'type':type(exc).__name__,'message':str(exc)})
            raise


if __name__ == '__main__':
    main()
