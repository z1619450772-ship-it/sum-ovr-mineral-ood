#!/usr/bin/env python3
"""Infer on one caller-provided image; benchmark data are never opened implicitly."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from PIL import Image
import torch
from sumovr.backbone import build_backbone
from sumovr.features import LayerCapture,mix
from sumovr.lora import inject_dinov2_qv_lora,load_trainable_state_dict
from sumovr.method import LinearHead,decision


def load(adapter,weights,device):
    a=torch.load(adapter,map_location='cpu',weights_only=True)
    if (a['schema']!='sumovr-adapter-v1' or a['absolute_weight']!=.2 or a['uniform_weight']!=1.
            or a['layers']!=12 or len(a['classes'])!=36):raise ValueError('Not the frozen main model')
    with Path(weights).open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    if h!=a['pretrained_sha256']:raise ValueError('Pretrained weight SHA differs')
    model,tx=build_backbone(weights,device)
    inject_dinov2_qv_lora(model,last_blocks=4,rank=16,alpha=16.,dropout=.05)
    load_trainable_state_dict(model,a['backbone_trainable']);model.eval().requires_grad_(False)
    heads=[]
    for key in ('teacher_head','detector_head'):
        m=LinearHead().to(device);m.load_state_dict(a[key],strict=True);heads.append(m.eval().requires_grad_(False))
    return a,model,tx,*heads


@torch.inference_mode()
def predict(adapter,model,tx,teacher,detector,image,device):
    capture=LayerCapture(model)
    try:last,unit,norm=capture(tx(image.convert('RGB')).unsqueeze(0).to(device))
    finally:capture.close()
    x=mix(unit.cpu().numpy(),np.ones(12)/12,norm.cpu().numpy())
    result=decision(teacher(last),detector(torch.as_tensor(x,device=device)),adapter['threshold'])
    candidate=adapter['classes'][int(result['prediction'].item())];accepted=bool(result['accepted'].item())
    return dict(output=candidate if accepted else 'unknown',naming_candidate=candidate,
        highest_support_expert=adapter['classes'][int(result['expert'].item())],
        support=float(result['known_support'].item()),threshold=adapter['threshold'],accepted=accepted,
        calibrated_probability=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter',type=Path,required=True);p.add_argument('--backbone-weights',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--image',type=Path);group.add_argument('--synthetic',action='store_true')
    p.add_argument('--device',default='cpu',choices=('cpu','cuda'));args=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    values=load(args.adapter,args.backbone_weights,args.device)
    if args.synthetic:image=Image.fromarray(np.random.default_rng(9423).integers(0,256,(240,288,3),dtype=np.uint8))
    else:
        with Image.open(args.image) as source:image=source.convert('RGB')
    print(json.dumps(dict(synthetic_input=args.synthetic,**predict(*values,image,args.device)),ensure_ascii=False,indent=2))
