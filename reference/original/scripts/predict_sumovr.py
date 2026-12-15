#!/usr/bin/env python
"""Single-image ID category / unknown inference; fixed Sum-OvR, never Hard-OvR."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from mineral_ftof.hardovr_confirmation import decision_evidence
from mineral_ftof.lora import inject_dinov2_qv_lora,load_trainable_state_dict
from mineral_ftof.manifest import _file_sha256
from mineral_ftof.sumovr_eval import load_linear,PRIMARY
from run_pilot import make_extractor
from run_submission_minimal import PROJECT


def predict(package,image_path,device):
    if package['version']!='sumovr-inference-v1' or package['method']!=PRIMARY:
        raise ValueError('Not a Sum-OvR inference package')
    if _file_sha256(PROJECT/'weights/dinov2_vitb14_pretrain.pth')!=package['base_weight_sha256']:
        raise RuntimeError('DINOv2 base weight mismatch')
    torch.backends.cuda.matmul.allow_tf32=False
    model,transform=make_extractor('dinov2_vitb14',device)
    cfg=package['config']
    inject_dinov2_qv_lora(model,last_blocks=4,rank=cfg['lora_rank'],
                        alpha=cfg['lora_alpha'],dropout=cfg['lora_dropout'])
    load_trainable_state_dict(model,package['backbone_trainable']); model.eval()
    teacher=load_linear(package['teacher_head'],device)
    expert=load_linear(package['expert_head'],device)
    with Image.open(image_path) as im:
        x=transform(im.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        features=model(x)
        evidence=decision_evidence(teacher(features).cpu().numpy(),expert(features).cpu().numpy(),package['threshold'])
    result={k:v[0].item() for k,v in evidence.items()}
    for field in ('teacher','expert','prediction'):
        result[field]=package['classes'][result[field]] if result[field]>=0 else 'unknown'
    return {'method':PRIMARY,'seed':package['seed'],'image':str(image_path),
            'decision':'ID' if result['accepted'] else 'OOD','threshold':package['threshold'],
            'score_is_calibrated_probability':False,**result}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True,help='seed*/sumovr.pt')
    p.add_argument('--image',type=Path,required=True)
    args=p.parse_args()
    if _file_sha256(args.model)!=args.model.with_suffix('.sha256').read_text().strip():
        raise RuntimeError('Model checksum mismatch')
    package=torch.load(args.model,map_location='cpu',weights_only=True)
    print(json.dumps(predict(package,args.image,'cuda' if torch.cuda.is_available() else 'cpu'),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
