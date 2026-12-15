#!/usr/bin/env python
"""Zero-training retrospective supplement on already observed v23/v24 data."""
from __future__ import annotations

import argparse
from collections import Counter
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

from mineral_ftof.calibration import id_threshold
from mineral_ftof.data import ManifestImageDataset, deterministic_limit, read_manifest
from mineral_ftof.fusion import empirical_id_cdf, energy_known_score, calibrated_boundary_margin
from mineral_ftof.knn import predicted_class_knn_cosine
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256, verify_manifest_lock
from mineral_ftof.models import LinearHead, logits, max_logit_score, msp_score
from mineral_ftof.ovr import teacher_aligned_ovr_score, ovr_score
from mineral_ftof.submission_eval import (evaluate, hacm_scores, hierarchical_maps, veto_scores,
    global_knn, fit_mahalanobis, mahalanobis_score, paired_group_far_ci)
from mineral_ftof.vim import fit_vim, vim_score
from run_pilot import extract, make_extractor

PROJECT = Path(__file__).resolve().parents[1]
ROLES = ('calibration_id', 'threshold_id', 'test_id', 'ood_v23', 'ood_v24')
HEADS = {'none': 'ovr_id_only_head', 'mean': 'ovr_mean_head', 'hard': 'ovr_head'}
COMPARISONS = [('oe_energy','oe_ovr_hard_aligned'),
    ('oe_ovr_none_aligned','oe_ovr_hard_aligned'),
    ('oe_ovr_mean_aligned','oe_ovr_hard_aligned'),
    ('oe_ovr_hard_max','oe_ovr_hard_aligned'),
    ('oe_ovr_hard_aligned','oe_hacm'),
    ('id_energy_94','eabv_94'), ('energy_hacm_94','eabv_94')]


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def npz_write(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('wb') as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)


def unique_file(pattern):
    matches = sorted(PROJECT.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly one artifact matching {pattern}, got {matches}')
    return matches[0]


def preflight(args):
    manifests = {v: PROJECT/'manifests'/d/'fold1.csv'
                 for v, d in [('v23','v23_final'), ('v24','v24')]}
    verify_manifest_lock(manifests['v23'], 'fold1')
    # Prospective v24 has a different lock schema, verified separately.
    v24_lock_path = manifests['v24'].parent/'manifest_lock.json'
    v24_lock = json.loads(v24_lock_path.read_text())
    if (v24_lock.get('protocol') != 'ftof-v24-prospective'
            or v24_lock['folds']['fold1']['manifest'] != manifests['v24'].name
            or v24_lock['folds']['fold1']['sha256'] != _file_sha256(manifests['v24'])
            or v24_lock['base_manifest_sha256'] != _file_sha256(manifests['v23'])
            or not {'ID','Train_OOD','Test_OOD','V24_OOD'}.issubset(v24_lock.get('duplicate_audit_sha256_partitions',{}))):
        raise RuntimeError('v24 lock/hash/parent/audit mismatch')
    full = {v: read_manifest(p) for v,p in manifests.items()}
    nonood = lambda rr: [r for r in rr if r['role'] != 'ood_test']
    if nonood(full['v23']) != nonood(full['v24']):
        raise RuntimeError('v24 non-OOD rows differ from v23')
    canonical = json.dumps([{key:str(val) for key,val in row.items()}
                            for row in nonood(full['v24'])],sort_keys=True).encode()
    if hashlib.sha256(canonical).hexdigest() != v24_lock['base_non_ood_rows_sha256']:
        raise RuntimeError('v24 non-OOD canonical hash mismatch')
    for version,rr in full.items():
        prefix = 'Test_OOD/' if version=='v23' else 'V24_OOD/'
        if any((r['role']=='ood_test') != r['relative_path'].startswith(prefix) for r in rr):
            raise RuntimeError('OOD path/role placement mismatch')
    classes = sorted({r['label'] for r in full['v23'] if r['role']=='train_id'})
    counts = Counter(r['label'] for r in full['v23'] if r['role']=='train_id')
    if len(classes) != 36:
        raise RuntimeError('Expected frozen 36-class protocol')
    historical = {'v23': unique_file('results/final_holdout/eabv/*/metrics.json'),
                  'v24': unique_file('results/v24_prospective/*/metrics.json')}
    old = {v: json.loads(p.read_text()) for v,p in historical.items()}
    if _file_sha256(v24_lock_path) != old['v24']['config']['v24_manifest_lock_sha256']:
        raise RuntimeError('v24 lock differs from historical result')
    paths = {k: unique_file(f'results/final_holdout/{k}/*/model.pt') for k in ('id','oe')}
    ck = {k: torch.load(p,map_location='cpu',weights_only=True) for k,p in paths.items()}
    weight_sha = _file_sha256(PROJECT/'weights/dinov2_vitb14_pretrain.pth')
    hashes = {k:_file_sha256(p) for k,p in paths.items()}
    for kind,c in ck.items():
        cfg = c['config']
        if c['classes'] != classes or cfg['manifest_sha256'] != _file_sha256(manifests['v23']):
            raise RuntimeError(f'{kind}: class order/manifest mismatch')
        if cfg['dinov2_weight_sha256'] != weight_sha:
            raise RuntimeError('DINOv2 base weights changed')
        if cfg['seed'] != 2026 or cfg['oe_epochs'] != (0 if kind=='id' else 3):
            raise RuntimeError('Wrong frozen checkpoint seed/OE lineage')
        if hashes[kind] != old['v23']['config'][f'{kind}_checkpoint_sha256']:
            raise RuntimeError('Checkpoint hash differs from historical result')
        if hashes[kind] != old['v24']['config'][f'{kind}_checkpoint_sha256']:
            raise RuntimeError('Checkpoint hash differs from v24 result')
        for key in ('teacher_head',*HEADS.values()):
            if key not in c or tuple(c[key]['linear.weight'].shape) != (36,768):
                raise RuntimeError(f'Missing/incompatible {key} in {kind}')
    if ck['oe']['config']['resume_teacher_sha256'] != hashes['id']:
        raise RuntimeError('OE parent checksum mismatch')
    rows = {r:[x for x in full['v23'] if x['role']==r]
            for r in ('train_id','calibration_id','threshold_id','test_id')}
    rows['train_id'] = deterministic_limit(rows['train_id'],1000,
                                          'energy-safeguarded-knn-v1:fold1:train-id')
    rows['ood_v23'] = [r for r in full['v23'] if r['role']=='ood_test']
    rows['ood_v24'] = [r for r in full['v24'] if r['role']=='ood_test']
    roots = {r:PROJECT.parent/('dataset_v24' if r=='ood_v24' else 'dataset_v23') for r in rows}
    inventory = hashlib.sha256()
    for role,rr in rows.items():
        if not rr:
            raise RuntimeError(f'Empty role {role}')
        for r in rr:
            is_ood = role.startswith('ood_')
            if (r['label_idx']==-1) != is_ood:
                raise RuntimeError('Role/label-index mismatch')
            if not is_ood and classes[r['label_idx']] != r['label']:
                raise RuntimeError('Class mapping mismatch')
            p = roots[role]/r['relative_path']
            stat = p.stat()
            if stat.st_size != r['bytes']:
                raise RuntimeError(f'Image size changed: {p}')
            inventory.update(f'{role}:{r["relative_path"]}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    sources = [Path(__file__),PROJECT/'scripts/run_pilot.py',*sorted((PROJECT/'src/mineral_ftof').glob('*.py'))]
    protocol = {
        'version':'submission-minimal-v1', 'evidence_level':'retrospective supplement; frozen seed2026 only',
        'training':False, 'classes':classes, 'train_counts_full':dict(counts),
        'manifest_hashes':{k:_file_sha256(p) for k,p in manifests.items()},
        'checkpoint_hashes':hashes, 'base_weight_sha256':weight_sha,
        'historical_result_hashes':{v:_file_sha256(p) for v,p in historical.items()},
        'implementation_hashes':{str(p.relative_to(PROJECT)):_file_sha256(p) for p in sources},
        'image_size_mtime_inventory_sha256':inventory.hexdigest(),
        'integrity_scope':'manifest/checkpoint hashes and image size/mtime; not a new full content/near-duplicate audit',
        'role_counts':{r:len(rr) for r,rr in rows.items()},
        'memory':'same deterministic cap1000/class Train-ID bank for all distance/statistical methods',
        'knn_k':50, 'vim_dimension':512, 'mahalanobis':'last-layer pooled LedoitWolf; no perturbation',
        'threshold':'95% Threshold-ID target unless _94 suffix or historical HACM zero margin',
        'bootstrap_repeats':args.bootstrap, 'feature_batch_size':args.batch_size,
        'torch_version':str(torch.__version__), 'numpy_version':np.__version__,
        'selection_rule':'no test-set tuning; all fixed methods retained',
        'planned_comparisons':[list(pair) for pair in COMPARISONS],
        'limitations':['no new seeds or training-step-matched OE control','no domain baseline repair',
            'no new unseen data','no perturbation or deployment latency study',
            'FAR CI is conditional/descriptive, not AUROC/F1 CI or training uncertainty',
            'distance/statistical baselines use a disclosed capped Train-ID bank'],
    }
    print('PREFLIGHT OK:',protocol['role_counts'],flush=True)
    return protocol,ck,rows,roots,old


def frozen_features(kind, checkpoint, rows, roots, output, args):
    cache = output/'cache'/kind
    cache.mkdir(parents=True,exist_ok=True)
    model = transform = None
    arrays = {}
    for role,rr in rows.items():
        path, sidecar = cache/f'{role}.npz', cache/f'{role}.sha256'
        if path.is_file() and sidecar.is_file():
            if _file_sha256(path) != sidecar.read_text().strip():
                raise RuntimeError(f'Corrupted feature cache: {path}')
            with np.load(path,allow_pickle=False) as d:
                value = {key:d[key] for key in d.files}
            print(f'CACHE {kind}/{role}',flush=True)
        else:
            if model is None:
                model,transform = make_extractor('dinov2_vitb14','cuda')
                cfg = checkpoint['config']
                selected = inject_dinov2_qv_lora(model,last_blocks=4,rank=int(cfg['lora_rank']),
                    alpha=float(cfg['lora_alpha']),dropout=float(cfg['lora_dropout']))
                if selected != [8,9,10,11]:
                    raise RuntimeError('Unexpected LoRA blocks')
                load_trainable_state_dict(model,checkpoint['backbone_trainable'])
                model.eval()
            print(f'EXTRACT {kind}/{role}: {len(rr)} images',flush=True)
            value = extract(model,ManifestImageDataset(roots[role],rr,transform),
                            'cuda',args.batch_size,args.workers)
            npz_write(path,value)
            sidecar.write_text(_file_sha256(path)+'\n')
        if value['paths'].tolist() != [r['relative_path'] for r in rr]:
            raise RuntimeError('Cache path/order mismatch')
        if value['labels'].tolist() != [r['label_idx'] for r in rr] or value['names'].tolist() != [r['label'] for r in rr]:
            raise RuntimeError('Cache label mismatch')
        if value['features'].shape != (len(rr),768) or not np.isfinite(value['features']).all():
            raise RuntimeError('Invalid cached feature matrix')
        arrays[role] = value
    del model
    torch.cuda.empty_cache()
    return arrays


def head_logits(state, arrays, device):
    k,d = state['linear.weight'].shape
    head = LinearHead(d,k).to(device)
    head.load_state_dict(state,strict=True)
    result = {r:logits(head,arrays[r]['features'],device) for r in ROLES}
    del head
    return result


def add_method(methods, name, scores, predictions, *, threshold=None, coverage=.95, description=''):
    if name in methods:
        raise RuntimeError('Duplicate method name')
    cut = id_threshold(scores['threshold_id'],coverage) if threshold is None else float(threshold)
    methods[name] = {'scores':scores,'prediction':predictions,'threshold':cut,'description':description}


def build_methods(arrays_by_kind, checkpoints, device='cuda'):
    methods,predictions,metadata,aligned = {},{},{},{}
    k = len(checkpoints['oe']['classes'])
    for kind in ('id','oe'):
        arr,ck = arrays_by_kind[kind],checkpoints[kind]
        teacher = head_logits(ck['teacher_head'],arr,device)
        pred = {r:teacher[r].argmax(axis=1) for r in ROLES}
        predictions[kind] = pred
        for score_name,fn in [('msp',msp_score),('maxlogit',max_logit_score),('energy',energy_known_score)]:
            s = {r:fn(teacher[r]) for r in ROLES}
            add_method(methods,f'{kind}_{score_name}',s,pred,description=f'{kind} Teacher score; target95')
            if score_name=='energy':
                add_method(methods,f'{kind}_energy_94',s,pred,coverage=.94)
        for mode,key in HEADS.items():
            values = head_logits(ck[key],arr,device)
            s = {r:teacher_aligned_ovr_score(values[r],pred[r]) for r in ROLES}
            add_method(methods,f'{kind}_ovr_{mode}_aligned',s,pred,
                       description=f'{kind} representation; auxiliary head mode={mode}; Teacher-aligned')
            if mode=='hard':
                aligned[kind] = s
                add_method(methods,f'{kind}_ovr_hard_max',{r:ovr_score(values[r]) for r in ROLES},pred)
        memory = arr['train_id']['features']
        print(f'SCORE {kind}: global kNN / Mahalanobis / ViM',flush=True)
        knn = {r:global_knn(arr[r]['features'],memory,k=50,device=device) for r in ROLES}
        add_method(methods,f'{kind}_global_knn50',knn,pred,description='global normalized kNN; cap1000/class bank')
        means,precision,shrinkage = fit_mahalanobis(memory,arr['train_id']['labels'],k)
        mah = {r:mahalanobis_score(arr[r]['features'],means,precision) for r in ROLES}
        add_method(methods,f'{kind}_mahalanobis',mah,pred,description='last layer LedoitWolf, no input perturbation')
        vm = fit_vim(memory,ck['teacher_head']['linear.weight'].numpy(),
                     ck['teacher_head']['linear.bias'].numpy(),principal_dimension=min(512,memory.shape[1]-1))
        vs = {r:vim_score(vm,arr[r]['features'],teacher[r])[0] for r in ROLES}
        add_method(methods,f'{kind}_vim512',vs,pred)
        metadata[kind] = {'mahalanobis_shrinkage':shrinkage,'vim_alpha':vm.alpha,
                          'memory_n':len(memory),'memory_class_counts':dict(Counter(arr['train_id']['names'].tolist()))}
    raw,pred,arr = aligned['oe'],predictions['oe'],arrays_by_kind['oe']
    add_method(methods,'oe_ovr_hard_aligned_94',raw,pred,coverage=.94)
    add_method(methods,'oe_ovr_global_ecdf',
               {r:empirical_id_cdf(raw['calibration_id'],raw[r]) for r in ROLES},pred)
    hacm,hm = hacm_scores(raw,pred,k)
    add_method(methods,'oe_hacm',hacm,pred,threshold=0.)
    knn,nearest = {},{}
    for r in ROLES:
        knn[r],nearest[r],_ = predicted_class_knn_cosine(arr[r]['features'],pred[r],
            arr['train_id']['features'],arr['train_id']['labels'],k,k=50,chunk_size=1024,device=device)
    kq,_,_,km = hierarchical_maps(knn,pred,k)
    hq = {r:empirical_id_cdf(hacm['calibration_id'],hacm[r]) for r in ROLES}
    joint = {r:np.minimum(hq[r],kq[r]) for r in ROLES}
    energy = methods['id_energy']['scores']
    cut = methods['id_energy']['threshold']
    eq = {r:empirical_id_cdf(energy['calibration_id'],energy[r]) for r in ROLES}
    eq_cut = float(empirical_id_cdf(energy['calibration_id'],np.array([cut]))[0])
    anchor = {r:calibrated_boundary_margin(eq[r],energy[r],np.zeros(len(energy[r]),dtype=int),
                                         np.array([eq_cut]),cut) for r in ROLES}
    if any(not np.array_equal(anchor[r]>=0,energy[r]>=cut) for r in ROLES):
        raise RuntimeError('Energy calibration changed anchor decisions')
    for name,aux in [('energy_hacm_94',hq),('energy_knn_94',kq),('eabv_94',joint)]:
        scores,info = veto_scores(anchor,aux,.94)
        add_method(methods,name,scores,predictions['id'],threshold=0.)
        metadata[name] = info
    metadata.update({'hacm_reference':hm,'knn_reference':km,
                     'energy_raw_threshold':cut,'energy_calibrated_boundary':eq_cut})
    evidence = {'raw':raw,'hacm':hacm,'hq':hq,'knn':knn,'kq':kq,'nearest':nearest,'anchor':anchor}
    return methods,predictions,metadata,evidence


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def report(output, protocol, methods, predictions, metadata, evidence, arrays, rows, old):
    output.mkdir(parents=True,exist_ok=True)
    result = {'protocol':protocol,'fit_metadata':metadata,'datasets':{},'comparisons':{},
              'methods':{n:{key:m[key] for key in ('threshold','description')} for n,m in methods.items()}}
    table,perclass,idclass,evidence_rows = [],[],[],[]
    for v in ('v23','v24'):
        ood = f'ood_{v}'
        result['datasets'][v] = {}
        for name,method in methods.items():
            print(f'METRICS {v}/{name}',flush=True)
            m = evaluate(method['scores'],method['prediction'],arrays,protocol['classes'],
                         protocol['train_counts_full'],method['threshold'],ood)
            controlled = evaluate(method['scores'],predictions['id'],arrays,protocol['classes'],
                         protocol['train_counts_full'],method['threshold'],ood)
            m['common_id_teacher_f1'] = controlled['macro_f1_k1']
            m['common_id_teacher_oscr_v2'] = controlled['oscr_v2']
            result['datasets'][v][name] = m
            table.append({'dataset':v,'method':name,**{key:val for key,val in m.items() if not isinstance(val,dict)}})
            for label,val in m['per_ood'].items():
                perclass.append({'dataset':v,'method':name,'label':label,**val})
            if v=='v23':
                for label,val in m['per_id'].items():
                    idclass.append({'method':name,'label':label,**val})
        result['comparisons'][v] = {}
        for baseline,candidate in COMPARISONS:
            b,c = methods[baseline],methods[candidate]
            ci = paired_group_far_ci(b['scores'][ood]>=b['threshold'],c['scores'][ood]>=c['threshold'],
                arrays[ood]['names'],[r['source_group'] for r in rows[ood]],repeats=protocol['bootstrap_repeats'])
            bm,cm = result['datasets'][v][baseline],result['datasets'][v][candidate]
            ci.update({'delta_auroc_candidate_minus_reference':cm['macro_auroc']-bm['macro_auroc'],
                'delta_id_coverage_candidate_minus_reference':cm['id_acceptance']-bm['id_acceptance'],
                'delta_common_teacher_f1':cm['common_id_teacher_f1']-bm['common_id_teacher_f1']})
            result['comparisons'][v][f'{candidate} vs {baseline}'] = ci
    replay = {}
    mapping = {'id_energy':'id_energy_raw','oe_hacm':'oe_hacm_recomputed',
               'eabv_94':'energy_anchored_bounded_oe_hacm_knn_veto'}
    for v in ('v23','v24'):
        replay[v] = {}
        for newname,oldname in mapping.items():
            new,was = result['datasets'][v][newname],old[v]['methods'][oldname]
            replay[v][newname] = {key:new[key]-was[oldkey] for key,oldkey in
                [('macro_far','macro_far'),('macro_auroc','macro_auroc_id_positive'),
                 ('fpr_id_at_ood95','standard_fpr95'),('id_acceptance','id_acceptance')]}
    replay['threshold_delta'] = metadata['energy_raw_threshold']-old['v23']['config']['energy_raw_threshold']
    replay['aux_threshold_delta'] = metadata['eabv_94']['auxiliary_threshold']-old['v23']['config']['auxiliary_veto_threshold']
    replay['passed_tolerance_5e_4'] = (all(abs(x)<=5e-4 for v in ('v23','v24') for m in replay[v].values() for x in m.values())
        and abs(replay['threshold_delta'])<=5e-4 and abs(replay['aux_threshold_delta'])<=5e-4)
    result['historical_replay'] = replay
    for role in ('test_id','ood_v23','ood_v24'):
        for i,row in enumerate(rows[role]):
            accepted = bool(methods['eabv_94']['scores'][role][i]>=0)
            limiting = 'hacm' if evidence['hq'][role][i]<=evidence['kq'][role][i] else 'knn'
            cause = 'accepted' if accepted else ('energy_anchor' if evidence['anchor'][role][i]<0 else limiting)
            evidence_rows.append({'role':role,'path':row['relative_path'],'true_label':row['label'],
                'id_prediction':protocol['classes'][int(predictions['id'][role][i])],
                'oe_prediction':protocol['classes'][int(predictions['oe'][role][i])],
                'oe_aligned_raw':float(evidence['raw'][role][i]),'hacm_margin':float(evidence['hacm'][role][i]),
                'knn50_cosine':float(evidence['knn'][role][i]),'energy_raw':float(methods['id_energy']['scores'][role][i]),
                'eabv_margin':float(methods['eabv_94']['scores'][role][i]),'accepted':accepted,'rejection_attribution':cause,
                'nearest_train_path':arrays['train_id']['paths'][int(evidence['nearest'][role][i])]})
    write_csv(output/'summary.csv',table); write_csv(output/'per_ood_class.csv',perclass)
    write_csv(output/'per_id_class.csv',idclass); write_csv(output/'evidence.csv',evidence_rows)
    json_write(output/'metrics.json',result)
    for role in ROLES:
        npz_write(output/f'scores_{role}.npz',{'paths':arrays[role]['paths'],'labels':arrays[role]['labels'],
            'names':arrays[role]['names'],'source_groups':np.asarray([r['source_group'] for r in rows[role]]),
            'id_prediction':predictions['id'][role],'oe_prediction':predictions['oe'][role],
            **{name:m['scores'][role] for name,m in methods.items()}})
    # Fixed hash selection covers successes AND failures without selecting attractive examples.
    cases = []
    def case_category(r):
        if r['role'] != 'test_id':
            return 'ood_accepted' if r['accepted'] else 'ood_rejected'
        if not r['accepted']:
            return 'id_rejected'
        return 'id_correct_accepted' if r['id_prediction']==r['true_label'] else 'id_wrong_accepted'
    for category in ('id_correct_accepted','id_wrong_accepted','id_rejected','ood_rejected','ood_accepted'):
        pool = [r for r in evidence_rows if case_category(r)==category]
        seen = set()
        for row in sorted(pool,key=lambda r:hashlib.sha256((r['role']+r['path']).encode()).hexdigest()):
            if row['true_label'] in seen:
                continue
            cases.append({'category':category,**row}); seen.add(row['true_label'])
            if len(seen)==3:
                break
    write_csv(output/'case_candidates.csv',cases)
    lines = ['# 精简补充实验报告','',
        '历史测试集上的补充分析：seed2026、冻结模型、没有新训练；不是新增独立确认。','',
        'FAR 区间为固定模型、固定阈值的配对描述区间；不替代多 seed 方差或多重检验。','',
        f'历史重放容差检查：{replay["passed_tolerance_5e_4"]}。OSCR 用修正版，不要求等于旧积分。','']
    for v in ('v23','v24'):
        lines += [f'## {v}','','|候选 vs 对照|FAR下降 pp [95% CI]|AUROC变化 pp|ID接受率变化 pp|',
                  '|---|---:|---:|---:|']
        for name,info in result['comparisons'][v].items():
            lo,hi = info['ci95']
            lines.append(f'|{name}|{100*info["delta_macro_far_reference_minus_candidate"]:.2f} [{100*lo:.2f}, {100*hi:.2f}]|{100*info["delta_auroc_candidate_minus_reference"]:.2f}|{100*info["delta_id_coverage_candidate_minus_reference"]:.2f}|')
        core = result['comparisons'][v]['oe_ovr_hard_aligned vs oe_energy']
        veto = result['comparisons'][v]['eabv_94 vs id_energy_94']
        lines += ['',('原始对齐 OvR 的 FAR 点估计优于同 OE Energy；仍需结合覆盖率、区间和其他指标。'
            if core['delta_macro_far_reference_minus_candidate']>0 else
            '原始对齐 OvR 未降低同 OE Energy 的 FAR；不能宣称检测头在该工作点独立有效。'),
            ('EABV 对 Energy-94% 有 FAR 点估计改善；检查实际 ID 覆盖差异。'
            if veto['delta_macro_far_reference_minus_candidate']>0 else
            'EABV 未优于 Energy-94% 的 FAR；收缩额外融合的精度主张。'),'']
    lines += ['## 尚未完成的投稿证据','',*[f'- {x}' for x in protocol['limitations']],
        '- 数据来源许可、标签本体、近重复人工审查仍需作者完成。',
        '- 不给无独立收益的组件冠以有效创新；保留负结果，不在这些测试集上继续调参。',
        f'- 共 {len(methods)} 个设置，包含内部消融，不是这么多个独立经典方法。',
        '- case_candidates.csv 的 ID 接受不代表分类正确，请结合真值/预测审阅。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if not replay['passed_tolerance_5e_4']:
        raise RuntimeError('Historical replay outside tolerance; diagnostic files saved. Audit before paper use.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--output-root',type=Path,default=PROJECT/'results/submission_minimal_v1')
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--bootstrap',type=int,default=2000)
    args = parser.parse_args()
    if args.batch_size<1 or args.workers<0 or args.bootstrap<100:
        parser.error('Invalid batch/workers/bootstrap')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.manual_seed(2026); np.random.seed(2026)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    protocol,ck,rows,roots,old = preflight(args)
    if args.preflight_only:
        print('Preflight only: no feature extraction or new final-set evaluation.',flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; run on the AutoDL server')
    token = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_root.resolve()/token
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This exact supplement is already running')
        config = output/'protocol.json'
        if config.exists() and json.loads(config.read_text()) != protocol:
            raise RuntimeError('Output protocol conflict')
        json_write(config,protocol)  # Freeze BEFORE new feature extraction.
        if (output/'COMPLETE.json').exists():
            completed = json.loads((output/'COMPLETE.json').read_text())
            if completed['metrics_sha256'] != _file_sha256(output/'metrics.json'):
                raise RuntimeError('Completed metrics file was changed')
            print(f'Already completed: {output}/REPORT.md',flush=True)
            return
        if shutil.disk_usage(output).free < 3*1024**3:
            raise RuntimeError('At least 3 GiB free disk required')
        print(f'OUTPUT={output}\nGPU={torch.cuda.get_device_name(0)}',flush=True)
        start = time.time()
        try:
            arrays = {kind:frozen_features(kind,ck[kind],rows,roots,output,args) for kind in ('id','oe')}
            methods,pred,meta,evidence = build_methods(arrays,ck)
            report(output,protocol,methods,pred,meta,evidence,arrays['oe'],rows,old)
            json_write(output/'COMPLETE.json',{'status':'complete','elapsed_seconds':time.time()-start,
                       'metrics_sha256':_file_sha256(output/'metrics.json'),'methods':len(methods)})
            print(f'COMPLETE: {output}/REPORT.md',flush=True)
        except Exception as exc:
            json_write(output/'FAILURE.json',{'type':type(exc).__name__,'message':str(exc),'elapsed_seconds':time.time()-start})
            raise


if __name__=='__main__':
    main()
