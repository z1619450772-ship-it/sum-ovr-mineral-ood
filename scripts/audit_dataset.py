#!/usr/bin/env python3
"""Verify a local image tree against the published split/hash metadata."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXPECTED={'train_id':90770,'calibration_id':5698,'threshold_id':5609,'test_id':11492,'train_aux':21489,'ood_test':32579}


def audit(data_root=None):
    with gzip.open(ROOT/'data/manifests/v23.csv.gz','rt',encoding='utf-8',newline='') as f:r=list(csv.DictReader(f))
    if dict(Counter(x['role'] for x in r))!=EXPECTED:raise ValueError('Role counts differ')
    pp=[x['relative_path'] for x in r]
    if len(set(pp))!=len(pp):raise ValueError('Duplicated manifest paths')
    pools={role:{x['label'] for x in r if x['role']==role} for role in EXPECTED}
    if len(pools['train_id'])!=36 or len(pools['train_aux'])!=10 or len(pools['ood_test'])!=15:raise ValueError('Label counts differ')
    if any(pools[a]&pools[b] for a,b in (('train_id','train_aux'),('train_id','ood_test'),('train_aux','ood_test'))):
        raise ValueError('Catalog labels overlap')
    for x in r:
        p=Path(x['relative_path'])
        if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe data path')
    result=dict(status='passed',rows=len(r),role_counts=EXPECTED,images_checked=False,
        note='Path/label isolation does not prove mineral-species or specimen independence')
    if data_root is not None:
        with gzip.open(ROOT/'data/manifests/image_sha256.csv.gz','rt',encoding='utf-8',newline='') as f:
            hashes={x['relative_path']:x['image_sha256'] for x in csv.DictReader(f)}
        for i,relative in enumerate(pp,1):
            path=(data_root/relative).resolve()
            if not path.is_relative_to(data_root.resolve()):raise ValueError('Image symlink escapes data root')
            with path.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
            if h!=hashes[relative]:raise ValueError('Image SHA differs: '+relative)
            if i%5000==0:print(f'{i}/{len(pp)} image hashes verified',flush=True)
        result['images_checked']=True
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.data_root),ensure_ascii=False,indent=2))
