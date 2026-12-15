#!/usr/bin/env python
"""Zero-training, fixed-threshold robustness and case-study supplement for seed3407."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mineral_ftof.data import read_manifest
from mineral_ftof.fusion import energy_known_score
from mineral_ftof.hardovr_confirmation import decision_evidence
from mineral_ftof.lora import inject_dinov2_qv_lora,load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256
from mineral_ftof.ovr import ovr_score
from mineral_ftof.submission_eval import evaluate
from mineral_ftof.sumovr_eval import load_linear
from run_pilot import make_extractor
from run_submission_minimal import PROJECT,json_write,npz_write
from run_sumovr_confirmation import load_checked,digest
from sumovr_paper_utils import (CONDITIONS,METHODS,ROLES,select_rows,DiagnosticDataset,
                               cases_from_evidence,disagreement_stats,clean_replay)

SOURCE=PROJECT/'results/sumovr_confirmation_v1/cf0a90d8312a2f76'


def write_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def preflight(args):
    p=SOURCE/'seed3407'
    parent=json.loads((SOURCE/'protocol.json').read_text())
    token=digest(parent)
    done=json.loads((p/'COMPLETE.json').read_text())
    if done['status']!='complete' or done['metrics_sha256']!=_file_sha256(p/'metrics.json') or done['model_sha256']!=_file_sha256(p/'sumovr.pt'):
        raise RuntimeError('Parent confirmation incomplete or corrupted')
    model=load_checked(p/'sumovr.pt'); hard=load_checked(p/'head_hard_020.pt')
    if model['method']!='sum_ovr' or model['seed']!=3407 or model['protocol_hash']!=token or hard['protocol_hash']!=token or hard['name']!='hard_020' or hard['seed']!=3407:
        raise RuntimeError('Model/head provenance mismatch')
    thresholds=json.loads((p/'thresholds_before_test.json').read_text())
    if thresholds['protocol_hash']!=token or thresholds['model_sha256']!=done['model_sha256']:
        raise RuntimeError('Frozen thresholds changed')
    cuts={n:float(thresholds['thresholds'][n]) for n in METHODS}
    if model['threshold']!=cuts['sum_ovr']: raise RuntimeError('Main threshold mismatch')
    if _file_sha256(PROJECT/'weights/dinov2_vitb14_pretrain.pth')!=model['base_weight_sha256']:
        raise RuntimeError('Base weights changed')
    all_rows={}
    for version,directory in [('v23','v23_final'),('v24','v24')]:
        path=PROJECT/'manifests'/directory/'fold1.csv'
        if _file_sha256(path)!=parent['data_audit']['manifest_hashes'][version]:
            raise RuntimeError('Manifest checksum changed')
        all_rows[version]=read_manifest(path)
    full={'test_id':[r for r in all_rows['v23'] if r['role']=='test_id'],
          'ood_v23':[r for r in all_rows['v23'] if r['role']=='ood_test'],
          'ood_v24':[r for r in all_rows['v24'] if r['role']=='ood_test']}
    rows={role:select_rows(rr,50) for role,rr in full.items()}
    roots={r:PROJECT.parent/('dataset_v24' if r=='ood_v24' else 'dataset_v23') for r in ROLES}
    records=[{**r,'eval_role':role} for role in ROLES for r in rows[role]]
    inventory=hashlib.sha256()
    for r in records:
        image=roots[r['eval_role']]/r['relative_path']; st=image.stat()
        if st.st_size!=r['bytes']: raise RuntimeError('Image size changed')
        inventory.update(f'{r["eval_role"]}:{r["relative_path"]}:{st.st_size}:{st.st_mtime_ns}\n'.encode())
        if r['eval_role']=='test_id' and model['classes'][r['label_idx']]!=r['label']:
            raise RuntimeError('ID class map mismatch')
    with np.load(p/'scores.npz',allow_pickle=False) as z:
        reference_scores={}; reference_prediction={}
        for role in ROLES:
            paths=z['paths__'+role].tolist()
            if paths!=[r['relative_path'] for r in full[role]]: raise RuntimeError('Parent score path mismatch')
            lookup={path:i for i,path in enumerate(paths)}
            indices=np.array([lookup[r['relative_path']] for r in rows[role]])
            reference_scores[role]={n:z[f'{n}__{role}'][indices] for n in METHODS}
            reference_prediction[role]=z['prediction__'+role][indices]
        threshold_scores={n:z[f'{n}__threshold_id'].copy() for n in METHODS}
    # Check thresholds against the locked metric table, not a new quantile fit.
    metrics=json.loads((p/'metrics.json').read_text())
    for n in METHODS:
        if metrics['metrics']['v23'][n]['threshold']!=cuts[n]: raise RuntimeError('Metrics/threshold mismatch')
    sources=[Path(__file__),PROJECT/'scripts/sumovr_paper_utils.py',PROJECT/'scripts/run_pilot.py',
             PROJECT/'src/mineral_ftof/submission_eval.py',PROJECT/'src/mineral_ftof/hardovr_confirmation.py']
    protocol={'version':'sumovr-paper-completion-v1','seed':3407,'training':False,
        'source_protocol_hash':token,'source_metrics_sha256':done['metrics_sha256'],
        'model_sha256':done['model_sha256'],'hard_head_sha256':_file_sha256(p/'head_hard_020.pt'),
        'parent_scores_sha256':_file_sha256(p/'scores.npz'),'base_weight_sha256':model['base_weight_sha256'],
        'manifest_hashes':parent['data_audit']['manifest_hashes'],'classes':model['classes'],
        'train_counts_full':parent['data_audit']['train_counts_full'],'thresholds':cuts,
        'selection':'label-wise cap50; one per filename-derived group; SHA256 path order; no score filtering',
        'subset_sha256':digest(records),'role_counts':{r:len(v) for r,v in rows.items()},
        'class_counts':{r:dict(Counter(x['label'] for x in rr)) for r,rr in rows.items()},
        'image_size_mtime_sha256':inventory.hexdigest(),'conditions':list(CONDITIONS),
        'condition_details':{'jpeg':'raw RGB image, Pillow quality80/50, subsampling2',
            'brightness':'raw RGB factors0.8/1.2','crop':'raw center crop, retain0.9 width and height',
            'stress':'resize224 bicubic; Gaussian radius3; resize32 bilinear; resize224 bilinear'},
        'role_discipline':'original semantic labels retained for all conditions; no threshold recalibration',
        'methods':list(METHODS),'case_selection':'clean subset, up to4 per outcome category, distinct labels, path hash order',
        'batch_size':args.batch_size,'workers':args.workers,'torch_version':str(torch.__version__),
        'pillow_version':Image.__version__,
        'implementation_hashes':{str(x.relative_to(PROJECT)):_file_sha256(x) for x in sources},
        'limitations':['single prespecified confirmation model, not multi-seed robustness',
          'custom severities, not full ImageNet-C','source_group is not verified specimen ID',
          'no domain-baseline repair; no new external unseen images',
          'case observations are retrospective, not causal or human-validated explanation',
          'crop or severe degradation may remove diagnostic information']}
    print('PAPER PREFLIGHT OK',protocol['role_counts'],'conditions=',len(CONDITIONS),'thresholds=',cuts,flush=True)
    return protocol,model,hard['state'],rows,roots,reference_scores,reference_prediction,threshold_scores


@torch.inference_mode()
def infer_condition(backbone,transform,heads,rows,roots,condition,args,device):
    records=[{**r,'eval_role':role} for role in ROLES for r in rows[role]]
    ds=DiagnosticDataset(records,roots,transform,condition)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,
                      pin_memory=device=='cuda')
    chunks={n:[] for n in ('teacher','hard_020','sum_ovr')}; order=[]
    backbone.eval()
    for h in heads.values(): h.eval()
    for images,indices in tqdm(loader,desc=condition,mininterval=10):
        features=backbone(images.to(device,non_blocking=True)).float()
        for n,h in heads.items(): chunks[n].append(h(features).cpu().numpy())
        order.extend(indices.tolist())
    if order!=list(range(len(records))): raise RuntimeError('Inference order changed')
    arrays={n:np.concatenate(v) for n,v in chunks.items()}
    raw,pred,teacher,expert={},{},{},{}
    start=0
    for role in ROLES:
        stop=start+len(rows[role]); t=arrays['teacher'][start:stop]; z=arrays['sum_ovr'][start:stop]
        raw[role]={'energy':energy_known_score(t),'hard_020':ovr_score(arrays['hard_020'][start:stop]),'sum_ovr':ovr_score(z)}
        pred[role]=t.argmax(axis=1); teacher[role]=t; expert[role]=z; start=stop
    return raw,pred,teacher,expert


def evidence_rows(teacher,expert,rows,classes,threshold):
    result=[]
    for role in ROLES:
        e=decision_evidence(teacher[role],expert[role],threshold)
        for i,r in enumerate(rows[role]):
            v={k:a[i].item() for k,a in e.items()}
            for k in ('teacher','expert','prediction'): v[k]=classes[v[k]] if v[k]>=0 else 'unknown'
            result.append({'role':role,'path':r['relative_path'],'true_label':r['label'],'threshold':threshold,**v})
    return result


def write_casebook(out,evidence,roots):
    cases=cases_from_evidence(evidence)
    dest=out/'cases'; dest.mkdir(exist_ok=True)
    lines=['<!doctype html><meta charset="utf-8"><title>Sum-OvR cases</title>',
        '<h1>固定规则选择的回顾性案例</h1><p>真实图片缩略图；不是模型归因热图。地学描述尚待人工填写。</p>']
    annotated=[]
    for i,r in enumerate(cases):
        filename=f'{i+1:02d}.jpg'
        with Image.open(roots[r['role']]/r['path']) as image:
            image=image.convert('RGB'); image.thumbnail((360,270)); image.save(dest/filename,quality=90)
        info={**r,'thumbnail':'cases/'+filename,'geological_cues':'','background_or_watermark':'',
              'human_review':'','reviewer':'','review_date':''}; annotated.append(info)
        lines += [f'<h2>{i+1}. {html.escape(r["category"])}</h2>',f'<img src="cases/{filename}" alt="case {i+1}">',
                  '<pre>'+html.escape(json.dumps(r,ensure_ascii=False,indent=2))+'</pre>']
    write_csv(out/'case_review_template.csv',annotated)
    (out/'CASEBOOK.html').write_text('\n'.join(lines),encoding='utf-8')


def report_condition(condition,raw,pred,rows,threshold_scores,protocol):
    arrays={r:{'labels':np.array([x['label_idx'] for x in rr]),'names':np.array([x['label'] for x in rr])} for r,rr in rows.items()}
    result={}
    for version in ('v23','v24'):
        result[version]={}
        for name in METHODS:
            scores={r:raw[r][name] for r in ROLES}; scores['threshold_id']=threshold_scores[name]
            result[version][name]=evaluate(scores,pred,arrays,protocol['classes'],protocol['train_counts_full'],
                protocol['thresholds'][name],'ood_'+version)
    return result


def finish_report(out,protocol,results,disagreement):
    json_write(out/'metrics.json',{'protocol':protocol,'conditions':results,'disagreement':disagreement})
    flat=[]
    keys=('macro_far','macro_auroc','fpr_id_at_ood95','far_ood_at_id95_roc','macro_f1_k1','id_accuracy','id_acceptance','accepted_id_error','oscr_v2')
    for condition in CONDITIONS:
        for version in ('v23','v24'):
            for name in METHODS:
                m=results[condition][version][name]; c=results['clean'][version][name]
                flat.append({'condition':condition,'dataset':version,'method':name,
                    **{k:m[k] for k in keys},'tail_acceptance':m['id_groups_macro']['tail']['acceptance'],
                    'tail_correct_accepted':m['id_groups_macro']['tail']['correct_and_accepted'],
                    **{f'delta_vs_clean_{k}':m[k]-c[k] for k in ('macro_far','macro_auroc','id_acceptance','id_accuracy')}})
    write_csv(out/'summary.csv',flat)
    lines=['# 固定阈值鲁棒性与解释补充','',
        '零训练；固定seed3407。所有条件均回放原Threshold-ID阈值，无重新校准。',
        'clean与扰动使用同一元数据抽样子集；不能拿子集绝对数值直接与全量表相比。',
        '严重退化保留原语义标签，单列压力测试，不作为新增语义OOD。','',
        '|条件|数据|方法|FAR↓|AUROC↑|ID接受率|相对clean FAR变化pp|相对clean ID接受率变化pp|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in flat:
        lines.append(f'|{r["condition"]}|{r["dataset"]}|{r["method"]}|{r["macro_far"]:.4f}|{r["macro_auroc"]:.4f}|{r["id_acceptance"]:.4f}|{100*r["delta_vs_clean_macro_far"]:+.2f}|{100*r["delta_vs_clean_id_acceptance"]:+.2f}|')
    lines += ['','## 解释与写作纪律','',
        '- FAR降低但ID接受率大跌不能视为鲁棒性改善；同时看AUROC、分类和尾类。',
        '- CASEBOOK.html与case_review_template.csv为固定规则选例；人工解释字段空白，不伪造地学判断。',
        '- 分歧组错误率是描述关联，不是因果或解释质量盲评。',
        '- 本脚本不根据结果改阈值、选增强或淘汰条件。负结果应完整保留。',
        '- 领域方法公平复现、数据许可、近重复与标签本体审查仍需完成。',
        '- 完整训练seed2027状态请看确认任务aggregate.json；本报告不是其替代。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--guard-confirmation-reuse',action='store_true',help='Check old confirmation protocol would be reused; no training')
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output-root',type=Path,default=PROJECT/'results/sumovr_paper_completion_v1')
    args=p.parse_args()
    if args.batch_size<1 or args.workers<0: p.error('Invalid batch/workers')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    protocol,model,hard,rows,roots,ref,rpred,th_scores=preflight(args)
    if args.guard_confirmation_reuse:
        from types import SimpleNamespace
        from run_sumovr_confirmation import prepare as confirmation_prepare
        locked=json.loads((SOURCE/'protocol.json').read_text())
        actual,*_=confirmation_prepare(SimpleNamespace(seeds=[3407,2027],batch_size=128,workers=4,bootstrap=2000))
        if digest(actual)!=digest(locked):
            raise RuntimeError('Confirmation protocol changed; refuse unintended retraining of completed seeds')
        print('CONFIRMATION REUSE GUARD OK: seed2026/3407 will be reused.',flush=True)
    if args.preflight_only: print('CHECK ONLY: no inference or training.'); return
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for bounded inference time')
    out=args.output_root.resolve()/digest(protocol)[:16]; out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol:
            raise RuntimeError('Protocol conflict')
        json_write(out/'protocol.json',protocol)
        if (out/'COMPLETE.json').exists():
            d=json.loads((out/'COMPLETE.json').read_text())
            if d['metrics_sha256']!=_file_sha256(out/'metrics.json'): raise RuntimeError('Completed metrics modified')
            print(f'Already COMPLETE: {out}/REPORT.md'); return
        write_csv(out/'selected_manifest.csv',[{**r,'eval_role':role} for role in ROLES for r in rows[role]])
        print(f'PAPER_OUTPUT={out}',flush=True); start=time.time()
        try:
            backbone,transform=make_extractor('dinov2_vitb14','cuda'); cfg=model['config']
            inject_dinov2_qv_lora(backbone,last_blocks=4,rank=cfg['lora_rank'],alpha=cfg['lora_alpha'],dropout=cfg['lora_dropout'])
            load_trainable_state_dict(backbone,model['backbone_trainable'])
            heads={'teacher':load_linear(model['teacher_head'],'cuda'),'sum_ovr':load_linear(model['expert_head'],'cuda'),
                   'hard_020':load_linear(hard,'cuda')}
            results={}; disagreements={}
            for i,condition in enumerate(CONDITIONS):
                print(f'CONDITION {i+1}/{len(CONDITIONS)}: {condition}',flush=True)
                raw,pred,t,z=infer_condition(backbone,transform,heads,rows,roots,condition,args,'cuda')
                if condition=='clean':
                    audit=clean_replay(raw,pred,ref,rpred,protocol['thresholds'])
                    json_write(out/'clean_replay.json',audit)
                evidence=evidence_rows(t,z,rows,protocol['classes'],protocol['thresholds']['sum_ovr'])
                write_csv(out/f'evidence_{condition}.csv',evidence)
                disagreements[condition]=disagreement_stats(evidence)
                if condition=='clean': write_casebook(out,evidence,roots)
                results[condition]=report_condition(condition,raw,pred,rows,th_scores,protocol)
                npz_write(out/f'scores_{condition}.npz',{**{f'{n}__{r}':v for r,s in raw.items() for n,v in s.items()},
                    **{f'prediction__{r}':v for r,v in pred.items()},
                    **{f'paths__{r}':np.array([x['relative_path'] for x in rr]) for r,rr in rows.items()}})
                json_write(out/'progress.json',{'finished_condition':condition,'completed':i+1,'total':len(CONDITIONS),'elapsed_seconds':time.time()-start})
            finish_report(out,protocol,results,disagreements)
            json_write(out/'COMPLETE.json',{'status':'complete','elapsed_seconds':time.time()-start,
                'metrics_sha256':_file_sha256(out/'metrics.json'),'conditions':len(CONDITIONS)})
            print(f'COMPLETE PAPER SUPPLEMENT: {out}/REPORT.md',flush=True)
        except Exception as exc:
            json_write(out/'FAILURE.json',{'type':type(exc).__name__,'message':str(exc)}); raise


if __name__=='__main__': main()
