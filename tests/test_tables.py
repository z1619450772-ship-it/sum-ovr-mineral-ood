import csv
import gzip
import json
from pathlib import Path
import statistics
ROOT=Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT/'results/metrics'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def test_all156_conditions_and87_aggregates():
    raw=read('combined_per_seed_metrics.csv');summary=read('combined_summary.csv')
    assert len(raw)==156 and len(summary)==87
    assert len({(r['teacher_seed'],r['method'],r['scenario']) for r in raw})==156
    for row in summary:
        rr=[r for r in raw if (r['method'],r['scenario'])==(row['method'],row['scenario'])]
        for key in [k.removesuffix('_mean') for k in row if k.endswith('_mean')]:
            vv=[None if r[key]=='' else float(r[key]) for r in rr]
            avg=None if any(v is None for v in vv) else statistics.mean(vv)
            sd=statistics.stdev(vv) if avg is not None and len(vv)>1 else None
            for suffix,want in (('_mean',avg),('_sd',sd)):
                saved=None if row[key+suffix]=='' else float(row[key+suffix])
                assert (saved is None)==(want is None)
                assert saved is None or abs(saved-want)<1e-12


def test_original114_preserved():
    original=read('original_per_seed_metrics.csv');joint=read('combined_per_seed_metrics.csv')
    assert len(original)==114
    for a,b in zip(original,joint[:114]):
        for k,v in a.items():assert v==b[k] or (v!='' and float(v)==float(b[k]))


def test_frozen_method_and_dataset():
    config=json.loads((ROOT/'configs/method.json').read_text())
    assert config['stageB']['uniform_weight']==1. and config['stageB']['absolute_weight']==.2
    assert config['stageB']['epochs']==50 and config['historical_test_access']
    with gzip.open(ROOT/'data/manifests/v23.csv.gz','rt',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==167637
    assert len({r['relative_path'] for r in rows})==len(rows)
