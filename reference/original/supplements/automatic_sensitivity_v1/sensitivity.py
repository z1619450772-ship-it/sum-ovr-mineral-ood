#!/usr/bin/env python3
"""Fixed development-only exclusions from automatic pHash candidates."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import fcntl
import statistics
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/'paper/tools/alignment_v1'))
import align as a
ROOT=PROJECT/'results/automatic_sensitivity_dev_v1'
AUDIT=PROJECT/'results/automatic_data_audit_v1/fc84aba40c16846d'
MATCHED=a.PARENTS['matched'][0]
from mineral_ftof.calibration import id_threshold
from mineral_ftof.submission_eval import evaluate,fpr_at_95


def adjacency(pairs):
    graph=defaultdict(set)
    for r in pairs:graph[r['path_a']].add(r['path_b']);graph[r['path_b']].add(r['path_a'])
    return graph


def exclusions(arrays,by_path,graph):
    names=set(map(str,arrays['dev_ood']['names']))
    training={p for p,r in by_path.items() if r['role']=='train_id' or (r['role']=='train_aux' and r['label'] not in names)}
    threshold=set(map(str,arrays['dev_threshold']['paths']));evaluation={str(p) for role in ('dev_id','dev_ood') for p in arrays[role]['paths']}
    out={}
    for role in a.ROLES:
        other=training|(evaluation if role=='dev_threshold' else threshold)
        out[role]=np.array([bool(graph.get(str(p),set())&other) for p in arrays[role]['paths']])
    return out


def metrics(arrays,scores,pred,classes,counts,cut):
    alias=dict(threshold_id='dev_threshold',test_id='dev_id',dev_ood='dev_ood')
    value=evaluate({k:scores[v] for k,v in alias.items()},{k:pred[v] for k,v in alias.items()},
        {k:arrays[v] for k,v in alias.items()},classes,counts,cut,'dev_ood')
    value['macro_far_at_id95_roc']=float(np.mean([fpr_at_95(scores['dev_id'],scores['dev_ood'][arrays['dev_ood']['names']==n]) for n in np.unique(arrays['dev_ood']['names'])]))
    return value


def summary(rows):
    result=[]
    for scenario in ('original','fixed_original_threshold','ID_only_recalibration'):
        for scope,folds in [('original_three',('fold1','fold2','fold3')),('additional_two',('fold4','fold5')),('all_five',tuple(f'fold{i}' for i in range(1,6)))]:
            keys=sorted({(r['method'],r['score']) for r in rows})
            for method,score in keys:
                rr=[r for r in rows if r['scenario']==scenario and r['fold'] in folds and (r['method'],r['score'])==(method,score)]
                row=dict(scenario=scenario,scope=scope,method=method,score=score,teacher_seeds=2,dependent_cells=len(rr))
                for key in a.METRICS:
                    means=[statistics.mean(r[key] for r in rr if r['teacher_seed']==seed) for seed in (2027,3407)]
                    row[key]=statistics.mean(means);row[key+'_two_teacher_sample_sd']=statistics.stdev(means)
                result.append(row)
    return result


def verify(out):
    p,c=a.read_json(out/'protocol.json'),a.read_json(out/'COMPLETE.json')
    if out.name!=a.digest(p)[:16] or a.sha(out/'protocol.json')!=c['protocol_sha256']:raise RuntimeError('Protocol changed')
    for rel,h in p['sources'].items():
        if a.sha(a.inside(PROJECT,rel))!=h:raise RuntimeError('Source changed')
    for path,h in p['origins'].items():
        if a.sha(path)!=h:raise RuntimeError('Origin changed')
    for rel,h in c['artifacts'].items():
        if a.sha(a.inside(out,rel))!=h:raise RuntimeError('Artifact changed')
    print('VERIFIED',out,flush=True)


def run(check=False):
    if check:verify(Path(a.read_json(ROOT/'LATEST_RUN.json')['output']));return
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _,complete=a.verify_parent('matched');ac=a.read_json(AUDIT/'COMPLETE.json');ap=a.read_json(AUDIT/'protocol.json')
        if ap['mode']!='full' or AUDIT.name!=a.digest(ap)[:16] or ac['status']!='automatic_data_audit_computed':raise RuntimeError('Need full computed audit')
        for rel,h in ac['artifacts'].items():
            if a.sha(a.inside(AUDIT,rel))!=h:raise RuntimeError('Audit changed')
        origins={str(p):a.sha(p) for p in (AUDIT/'COMPLETE.json',AUDIT/'phash_radius4_candidates.csv',MATCHED/'COMPLETE.json')}
        files=[*HERE.glob('*.py'),HERE/'SPEC.md',PROJECT/'scripts/run_automatic_sensitivity.sh',PROJECT/'paper/tools/alignment_v1/align.py',
               PROJECT/'src/mineral_ftof/submission_eval.py',PROJECT/'src/mineral_ftof/calibration.py']
        protocol=dict(version='automatic-development-sensitivity-v1',sources={str(p.relative_to(PROJECT)):a.sha(p) for p in files},
            origins=origins,formal_performance_read=False,model_forward=False,neural_training=False,
            exclusion='all pHash<=4 candidate links between train/threshold/eval fitting roles; same masks all methods',
            scenarios=['original','fixed_original_threshold','ID_only_recalibration'])
        out=ROOT/a.digest(protocol)[:16];out.mkdir(exist_ok=True)
        if (out/'COMPLETE.json').exists():verify(out);return
        a.write_json(out/'protocol.json',protocol)
        try:
            classes,counts,by_path=a.manifest_context();graph=adjacency(a.read_csv(AUDIT/'phash_radius4_candidates.csv'))
            rows=[];coverage=[];excluded=[]
            for seed in (2027,3407):
                for fold in (f'fold{i}' for i in range(1,6)):
                    anchor=a.load_pack(MATCHED,MATCHED/f'seed{seed}'/fold/a.MAIN/'dev_scores.npz',complete)
                    arrays,_,_=a.pack_arrays(anchor,by_path,'ovr_scores');masks=exclusions(arrays,by_path,graph)
                    filtered={r:{k:v[~masks[r]] for k,v in arrays[r].items()} for r in a.ROLES}
                    if set(filtered['dev_id']['names'])!=set(classes) or set(filtered['dev_ood']['names'])!=set(arrays['dev_ood']['names']):raise RuntimeError('Exclusions eliminated a class')
                    for role in a.ROLES:
                        coverage.append(dict(teacher_seed=seed,fold=fold,role=role,n=len(masks[role]),excluded=int(masks[role].sum()),retained=int((~masks[role]).sum())))
                        excluded.extend(dict(teacher_seed=seed,fold=fold,role=role,path=str(p),label=by_path[str(p)]['label']) for p in arrays[role]['paths'][masks[role]])
                    for folder in sorted((MATCHED/f'seed{seed}'/fold).iterdir()):
                        if not (folder/'dev_scores.npz').exists():continue
                        q=a.load_pack(MATCHED,folder/'dev_scores.npz',complete)
                        score_names=('msp','energy') if folder.name=='equal_oe_uni100' else ('ovr',)
                        for score in score_names:
                            _,scores,pred=a.pack_arrays(q,by_path,score+'_scores',anchor)
                            old=a.read_json(folder/score/'metrics.json');cut=float(old['threshold'])
                            _,deltas=a.replay_metrics(arrays,scores,pred,classes,counts,old)
                            rows.append(dict(teacher_seed=seed,fold=fold,method=folder.name,score=score,scenario='original',threshold=cut,**a.flatten(old)))
                            ss={r:scores[r][~masks[r]] for r in a.ROLES};pp={r:pred[r][~masks[r]] for r in a.ROLES}
                            for scenario,t in [('fixed_original_threshold',cut),('ID_only_recalibration',id_threshold(ss['dev_threshold'],.95))]:
                                value=metrics(filtered,ss,pp,classes,counts,t)
                                rows.append(dict(teacher_seed=seed,fold=fold,method=folder.name,score=score,scenario=scenario,threshold=t,**a.flatten(value)))
                    print('SENSITIVITY COMPLETE',seed,fold,flush=True)
            if len(rows)!=240:raise RuntimeError('Expected all80 scores x3 scenarios')
            agg=summary(rows);a.write_csv(out/'all_metrics.csv',rows);a.write_csv(out/'summary.csv',agg)
            a.write_csv(out/'cohort_coverage.csv',coverage);a.write_csv(out/'excluded_development_paths.csv',excluded)
            lines=['# 自动近重复候选排除：开发敏感性','',
                '固定pHash<=4候选，保守排除与训练/阈值-评价交叠的路径。同折全部模型使用相同排除集合；不人工挑候选，不正式评分，不替换原始主表。',
                '', '|范围|情形|主方法FAR|主方法AUROC|主方法K+1 F1|仅sum FAR|末层完整FAR|OE-MSP FAR|',
                '|---|---|---:|---:|---:|---:|---:|---:|']
            for scope in ('original_three','additional_two','all_five'):
                for scenario in protocol['scenarios']:
                    lookup={(r['method'],r['score']):r for r in agg if r['scope']==scope and r['scenario']==scenario}
                    main=lookup[a.MAIN,'ovr']
                    lines.append(f"|{scope}|{scenario}|{100*main['macro_far']:.4f}%|{100*main['macro_auroc']:.4f}%|{100*main['macro_f1_k1']:.4f}%|{100*lookup['equal_sum','ovr']['macro_far']:.4f}%|{100*lookup['last_complete_uni100','ovr']['macro_far']:.4f}%|{100*lookup['equal_oe_uni100','msp']['macro_far']:.4f}%|")
            lines+=['','这是机器候选排除的稳健性证据，不证明候选全是重复、不证明全语料已无泄漏，不是独立盲测。若排除后优势保持，可限定说主要开发优势不依赖这些已检出的候选；若下降则保留并分析，不换规则重挑结果。',
                    '原三折与新增两折分开；均值/SD按两个Teacher的各折均值计算。全部fold已经用于开发，不把240行当240次独立训练。']
            (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
            for rel,h in protocol['sources'].items():
                if a.sha(PROJECT/rel)!=h:raise RuntimeError('Source changed')
            artifacts={str(p.relative_to(out)):a.sha(p) for p in out.iterdir() if p.is_file() and p.name not in ('COMPLETE.json','FAILED.json')}
            a.write_json(out/'COMPLETE.json',dict(status='automatic_development_sensitivity_computed',protocol_sha256=a.sha(out/'protocol.json'),
                rows=len(rows),formal_performance_read=False,neural_training=False,model_forward=False,artifacts=artifacts))
            a.write_json(ROOT/'LATEST_RUN.json',dict(output=str(out)));verify(out)
        except BaseException as exc:a.write_json(out/'FAILED.json',dict(error=repr(exc)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true');run(p.parse_args().verify)
