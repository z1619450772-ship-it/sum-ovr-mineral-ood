#!/usr/bin/env python3
"""Extract stage-B inputs for the two training roles only; requires local photos."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from predict import load
from sumovr.features import LayerCapture,mix


class Images(Dataset):
    def __init__(self,root,rows,transform):self.root,self.rows,self.transform=root,rows,transform
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];path=(self.root/row['relative_path']).resolve()
        if not path.is_relative_to(self.root.resolve()):raise ValueError('Image escapes the supplied root')
        with Image.open(path) as image:x=self.transform(image.convert('RGB'))
        return x,index


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--backbone-weights',type=Path,required=True);p.add_argument('--role',choices=('train_id','train_aux'),required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.output.exists():raise FileExistsError('Do not overwrite an existing cache')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    with gzip.open(Path(__file__).resolve().parents[1]/'data/manifests/v23.csv.gz','rt',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['role']==a.role]
    _,model,tx,_,_=load(a.adapter,a.backbone_weights,a.device)
    capture=LayerCapture(model);features=np.empty((len(rows),768),np.float32)
    loader=DataLoader(Images(a.data_root,rows,tx),batch_size=a.batch_size,shuffle=False,num_workers=a.workers)
    try:
        for image,index in loader:
            _,unit,norm=capture(image.to(a.device));ix=index.numpy()
            features[ix]=mix(unit.cpu().numpy(),np.ones(12)/12,norm.cpu().numpy())
            print(f'{int(ix[-1])+1}/{len(rows)} {a.role}',flush=True)
    finally:capture.close()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('wb') as f:
        np.savez_compressed(f,features=features,role=np.array(a.role),labels=np.array([int(r['label_idx']) for r in rows]),
            paths=np.array([r['relative_path'] for r in rows]),names=np.array([r['label'] for r in rows]))
    print(json.dumps(dict(output=str(a.output),rows=len(rows),formal_images_read=False)))


if __name__=='__main__':main()
