"""Pinned second ID-only LoRA/Teacher. Never construct the old PattInputs."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'supplements/equal_confirm_v1'))
from confirmation import third_holdout
from run_xmix import safe_child, verify_artifacts
from inputs import Inputs as BoundaryInputs
from common import sha, read_json, digest, load_torch

OLD_MIX = PROJECT/'results/xmix_dev_v1/5711d4190350fda3'
OLD_CONFIRM = PROJECT/'results/equal_confirm_v1/646e498878248f56'
ALLOWED = ('train_id','train_aux','calibration_id')
TEACHER_SEED = 2027
HEAD_SEED = 3407


def tensor_digest(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        x=value.detach().cpu().contiguous().numpy()
        h.update(key.encode()); h.update(str(x.dtype).encode())
        h.update(str(x.shape).encode()); h.update(x.tobytes())
    return h.hexdigest()


def assert_distinct_teachers(current, old):
    if current['config']['seed']!=2027 or old['config']['seed']!=3407:
        raise RuntimeError('Expected independent fine-tuning seeds 2027 and 3407')
    if current['config']['oe_epochs']!=0 or old['config']['oe_epochs']!=0:
        raise RuntimeError('Only ID-only Teachers may initialize held-out-species experiments')
    if current['classes']!=old['classes']:
        raise RuntimeError('ID class mapping differs between seeds')
    values={name:{'new':tensor_digest(current[name]),'old':tensor_digest(old[name])}
        for name in ('backbone_trainable','teacher_head')}
    if any(v['new']==v['old'] for v in values.values()):
        raise RuntimeError('Independent seed did not actually change LoRA/Teacher parameters')
    return values


class SeedInputs:
    def __init__(self):
        from collections import Counter
        self.base=BoundaryInputs(TEACHER_SEED)
        self.classes,self.counts=self.base.classes,self.base.counts
        self.origin_hashes=dict(self.base.hashes)
        self.locked_sources={}
        for parent in (OLD_MIX,OLD_CONFIRM):
            protocol=read_json(parent/'protocol.json'); complete=read_json(parent/'COMPLETE.json')
            if digest(protocol)[:16]!=parent.name or protocol.get('smoke',False) or complete['final_test_read']:
                raise RuntimeError('Not a pinned completed development parent')
            verify_artifacts(parent,complete)
            for rel,expected in protocol['source_hashes'].items():
                if sha(safe_child(PROJECT,rel))!=expected:
                    raise RuntimeError('Locked ancestor code changed: '+rel)
                self.locked_sources[rel]=expected
            for name in ('protocol.json','COMPLETE.json'):
                self.origin_hashes[str(parent/name)]=sha(parent/name)
        old_path=self.base.home.parent/'seed3407/teacher_complete.pt'
        old=load_torch(old_path)
        self.seed_audit=assert_distinct_teachers(self.base.ck,old)
        self.origin_hashes[str(old_path)]=sha(old_path)
        self.heldouts=self.base.heldout+[third_holdout(Counter(
            r['label'] for r in self.base.rows['train_aux']),self.base.heldout)]

    def old_image_hashes(self):
        """Only image IDs/hashes, NEVER old-seed features or test-role arrays."""
        hashes={}
        for role in ALLOWED:
            rows=self.base.rows[role]
            paths=[]; hh=[]
            for start in range(0,len(rows),512):
                with np.load(OLD_MIX/'cache'/role/f'{start:07d}.npz',allow_pickle=False) as z:
                    paths.extend(z['paths'].tolist()); hh.extend(z['image_sha256'].tolist())
            if paths!=[r['relative_path'] for r in rows] or any(len(h)!=64 for h in hh):
                raise RuntimeError('Pinned image inventory mismatch')
            hashes[role]=np.asarray(hh)
        return hashes

    def verify_unchanged(self):
        for path,expected in self.origin_hashes.items():
            if sha(path)!=expected: raise RuntimeError('Origin modified: '+path)
        for rel,expected in self.locked_sources.items():
            if sha(PROJECT/rel)!=expected: raise RuntimeError('Ancestor source modified: '+rel)
