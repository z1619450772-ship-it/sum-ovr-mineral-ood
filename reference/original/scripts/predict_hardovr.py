#!/usr/bin/env python
"""Single-image inference using a completed fixed Hard-OvR control run."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from mineral_ftof.hardovr_confirmation import decision_evidence
from mineral_ftof.lora import inject_dinov2_qv_lora, load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256
from mineral_ftof.models import LinearHead
from run_pilot import make_extractor
from run_submission_minimal import PROJECT, unique_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026,help='Head seed, not backbone seed')
    args = p.parse_args()
    out = args.run_dir
    done = json.loads((out/'COMPLETE.json').read_text())
    if done['status'] != 'complete' or done['metrics_sha256'] != _file_sha256(out/'metrics.json'):
        raise RuntimeError('Run incomplete or metrics changed')
    protocol = json.loads((out/'protocol.json').read_text())
    token = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    frozen = json.loads((out/'thresholds_before_test.json').read_text())
    key = f'seed{args.seed}_hard_020'
    if frozen['protocol_hash'] != token or _file_sha256(out/f'{key}.pt') != frozen['heads'][key]:
        raise RuntimeError('Head/threshold provenance mismatch')
    path = unique_file('results/final_holdout/id/*/model.pt')
    if _file_sha256(path) != protocol['checkpoint_hashes']['id']:
        raise RuntimeError('Parent representation changed')
    if _file_sha256(PROJECT/'weights/dinov2_vitb14_pretrain.pth') != protocol['base_weight_sha256']:
        raise RuntimeError('DINOv2 base weights changed')
    ck = torch.load(path,map_location='cpu',weights_only=True)
    h = torch.load(out/f'{key}.pt',map_location='cpu',weights_only=True)
    if h['protocol_hash'] != token or ck['classes'] != protocol['classes']:
        raise RuntimeError('Model metadata mismatch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backbone,transform = make_extractor('dinov2_vitb14',device)
    cfg = ck['config']
    inject_dinov2_qv_lora(backbone,last_blocks=4,rank=int(cfg['lora_rank']),
                        alpha=float(cfg['lora_alpha']),dropout=float(cfg['lora_dropout']))
    load_trainable_state_dict(backbone,ck['backbone_trainable'])
    teacher,expert = [LinearHead(768,len(ck['classes'])).to(device) for _ in range(2)]
    teacher.load_state_dict(ck['teacher_head']); expert.load_state_dict(h['state'])
    backbone.eval(); teacher.eval(); expert.eval()
    with Image.open(args.image) as image:
        x = transform(image.convert('RGB')).unsqueeze(0).to(device)
    threshold = frozen['thresholds'][key+'_max']
    with torch.inference_mode():
        f = backbone(x)
        e = decision_evidence(teacher(f).cpu().numpy(),expert(f).cpu().numpy(),threshold)
    value = {k:v[0].item() for k,v in e.items()}
    for name in ('teacher','expert','prediction'):
        value[name] = ck['classes'][value[name]] if value[name]>=0 else 'unknown'
    print(json.dumps({'image':str(args.image),'decision':'ID' if value['accepted'] else 'OOD',
        'threshold':threshold,'score_is_calibrated_probability':False,**value},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
