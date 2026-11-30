#!/usr/bin/env python3
"""Recompute the 156 locked conditions from included scores, never refit a model."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from sumovr.metrics import evaluate,fpr_at_95

ROOT=Path(__file__).resolve().parents[1]


def csv_read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def replay():
    records=csv_read(ROOT/'results/metrics/combined_per_seed_metrics.csv')
    with gzip.open(ROOT/'data/manifests/v23.csv.gz','rt',encoding='utf-8',newline='') as f:
        manifest=list(csv.DictReader(f))
    classes=json.loads((ROOT/'configs/classes.json').read_text())
    counts={c:sum(r['role']=='train_id' and r['label']==c for r in manifest) for c in classes}
    member={r['path']:r for r in csv_read(ROOT/'data/audit/cohort_membership.csv')}
    rows={r:[x for x in manifest if x['role']==r] for r in ('threshold_id','test_id','ood_test')}
    masks={r:np.array([member[x['relative_path']]['strict_retained']=='True' for x in rows[r]]) for r in rows}
    nchecks=0;computed=[]
    for seed in ('2027','3407','2026'):
        packs={}
        for family in ('original','append') if seed!='2026' else ('original',):
            packs[family]={}
            for role in rows:
                with np.load(ROOT/f'results/scores/{family}/seed{seed}/{role}.npz',allow_pickle=False) as data:
                    q={k:data[k] for k in data.files}
                if q['paths'].tolist()!=[r['relative_path'] for r in rows[role]]:raise ValueError('Sample order differs')
                if q['names'].tolist()!=[r['label'] for r in rows[role]]:raise ValueError('Sample names differ')
                packs[family][role]=q
        selected=[r for r in records if r['teacher_seed']==seed]
        for row in selected:
            method=row['method'];family='append' if method.startswith('strong_') else 'original'
            key=method.removesuffix('_native');queries=packs[family]
            keep={r:np.ones(len(rows[r]),bool) for r in rows} if row['scenario']=='original' else masks
            arrays={r:{k:queries[r][k][keep[r]] for k in ('paths','names','labels')} for r in rows}
            prediction={r:queries[r]['prediction'][keep[r]] for r in rows}
            scores={r:queries[r][key][keep[r]] for r in rows};cut=float(row['threshold'])
            if not method.endswith('_native'):
                fit=queries['threshold_id'][key]
                if row['scenario']=='strict_ID_recalibrated':fit=fit[masks['threshold_id']]
                if abs(float(np.quantile(fit,1.-.95,method='linear'))-cut)>1e-9:
                    raise ValueError('Saved threshold does not match the registered ID calibration')
            m=evaluate(scores,prediction,arrays,classes,counts,cut,'ood_test')
            m['tail_acceptance']=m['id_groups_macro']['tail']['acceptance']
            m['tail_correct_accepted']=m['id_groups_macro']['tail']['correct_and_accepted']
            m['macro_far_at_id95_roc']=float(np.mean([fpr_at_95(scores['test_id'],
                scores['ood_test'][arrays['ood_test']['names']==name]) for name in np.unique(arrays['ood_test']['names'])]))
            for k,raw in row.items():
                if k not in m or isinstance(m[k],dict):continue
                want=None if raw=='' else float(raw);actual=m[k]
                if (want is None)!=(actual is None) or (want is not None and abs(want-actual)>1e-9):
                    raise ValueError(f'Metric differs: seed={seed}, {method}, {row["scenario"]}, {k}: {actual} vs {want}')
                nchecks+=1
            computed.append(dict(teacher_seed=int(seed),method=method,scenario=row['scenario'],
                                 **{k:v for k,v in m.items() if not isinstance(v,dict)}))
            print(f'[{len(computed)}/156] {seed} {row["scenario"]} {method}',flush=True)
    if len(computed)!=156:raise ValueError('Incomplete evaluation matrix')
    summary=csv_read(ROOT/'results/metrics/combined_summary.csv');summary_checks=0
    for row in summary:
        rr=[r for r in computed if (r['method'],r['scenario'])==(row['method'],row['scenario'])]
        for col in [k.removesuffix('_mean') for k in row if k.endswith('_mean')]:
            vals=[r[col] for r in rr]
            avg=None if any(v is None for v in vals) else statistics.mean(vals)
            sd=statistics.stdev(vals) if avg is not None and len(vals)>1 else None
            for suffix,val in (('_mean',avg),('_sd',sd)):
                saved=None if row[col+suffix]=='' else float(row[col+suffix])
                if (saved is None)!=(val is None) or (val is not None and abs(saved-val)>1e-9):
                    raise ValueError('Aggregate mismatch: '+col+suffix)
                summary_checks+=1
    return dict(status='passed',conditions=len(computed),metric_checks=nchecks,
        aggregate_checks=summary_checks,models_loaded=False,images_opened=False,thresholds_changed=False,
        interpretation='replay of already-consumed scores; not new independent validation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);args=p.parse_args()
    result=replay()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
