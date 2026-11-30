#!/usr/bin/env python3
"""Retrain only the stage-B head on user-prepared, role-tagged frozen features."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from sumovr.method import LinearHead,class_weights,id_loss,auxiliary_loss,paired_orders


def load(path,role):
    with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    if str(d.get('role',''))!=role:raise ValueError('Require explicit train_id/train_aux role tag; no evaluation roles may train')
    n=len(d['features'])
    if (d['features'].shape!=(n,768) or d['features'].dtype!=np.float32 or not np.isfinite(d['features']).all()
            or d['names'].shape!=(n,) or d['paths'].shape!=(n,) or len(set(d['paths']))!=n):
        raise ValueError('Invalid feature cache')
    if role=='train_id' and (d['labels'].shape!=(n,) or set(d['labels'])!=set(range(36))):
        raise ValueError('Require all36 ID labels')
    if n==0:raise ValueError('Empty training pool')
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-id',type=Path,required=True);p.add_argument('--train-aux',type=Path,required=True)
    p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--epochs',type=int,default=50)
    a=p.parse_args()
    if a.epochs<1:raise ValueError('epochs must be positive')
    if a.output.exists():raise FileExistsError('Use a new output directory; do not overwrite published adapters')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    data={r:load(path,r) for r,path in (('train_id',a.train_id),('train_aux',a.train_aux))}
    if set(data['train_id']['names'])&set(data['train_aux']['names']):raise ValueError('Aux/ID overlap')
    import gzip,csv
    with gzip.open(Path(__file__).resolve().parents[1]/'data/manifests/v23.csv.gz','rt',newline='') as f:rows=list(csv.DictReader(f))
    for role,q in data.items():
        wanted=[r for r in rows if r['role']==role]
        if (q['paths'].tolist()!=[r['relative_path'] for r in wanted]
                or q['names'].tolist()!=[r['label'] for r in wanted]
                or q['labels'].tolist()!=[int(r['label_idx']) for r in wanted]):
            raise ValueError('Training cache differs from the published training role/order')
    adapter=torch.load(a.adapter,map_location='cpu',weights_only=True)
    model=LinearHead().to(a.device);model.load_state_dict(adapter['teacher_head'])
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    xi=torch.as_tensor(data['train_id']['features'],device=a.device);yi=torch.as_tensor(data['train_id']['labels'],dtype=torch.long,device=a.device)
    xa=torch.as_tensor(data['train_aux']['features'],device=a.device);w=class_weights(data['train_id']['labels'],36,a.device)
    steps=(len(xi)+255)//256;history=[];a.output.mkdir(parents=True)
    for epoch in range(a.epochs):
        ids,aux=paired_orders(len(xi),data['train_aux']['names'],epoch);total=0.
        for step in range(steps):
            ix=torch.as_tensor(ids[step*256:(step+1)*256],device=a.device)
            ax=torch.as_tensor(aux[step*256:(step+1)*256],device=a.device)
            loss=id_loss(model(xi[ix]),yi[ix],w)+auxiliary_loss(model(xa[ax]))[0]
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=float(loss.detach())
        h=dict(epoch=epoch+1,loss=total/steps,optimizer_steps=(epoch+1)*steps,
            id_order_sha256=hashlib.sha256(json.dumps(ids.tolist(),sort_keys=True).encode()).hexdigest(),
            aux_order_sha256=hashlib.sha256(json.dumps(aux.tolist(),sort_keys=True).encode()).hexdigest())
        history.append(h);print(json.dumps(h),flush=True)
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},history=history,
        epochs=a.epochs,stageA_retrained=False,formal_evaluation_run=False),a.output/'head.pt')
    (a.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    print('Stage B complete; no threshold fit or formal evaluation automatically started.',flush=True)


if __name__=='__main__':main()
