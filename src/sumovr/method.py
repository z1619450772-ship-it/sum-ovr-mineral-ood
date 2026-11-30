"""Candidate naming and category support are separate decisions."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LinearHead(nn.Module):
    def __init__(self, feature_dim=768, outputs=36):
        super().__init__(); self.linear=nn.Linear(feature_dim,outputs)
    def forward(self,x):return self.linear(x)


def class_weights(labels,classes,device='cpu'):
    n=np.bincount(np.asarray(labels),minlength=classes).astype(np.float64)
    if len(n)!=classes or np.any(n<=0):raise ValueError('Every ID class must occur')
    w=1/np.sqrt(n);w/=w.mean()
    return torch.tensor(w,dtype=torch.float32,device=device)


def id_loss(z,labels,weights):
    if z.ndim!=2 or z.shape[1]<2 or labels.shape!=(len(z),):raise ValueError('Invalid ID batch')
    positive=z.gather(1,labels[:,None]).squeeze(1)
    negative=z.masked_fill(F.one_hot(labels,z.shape[1]).bool(),-torch.inf).max(1).values
    loss=F.softplus(-positive)+F.softplus(negative);w=weights[labels]
    return (loss*w).sum()/w.sum().clamp_min(1e-12)


def auxiliary_loss(z,absolute_weight=.2,uniform_weight=1.):
    if z.ndim!=2 or not len(z) or z.shape[1]<2:raise ValueError('Invalid Aux batch')
    absolute=F.softplus(z).sum(1).mean()
    # Preserve the research implementation's explicit uniform-target reduction.
    target=torch.full_like(z,1./z.shape[1])
    uniform=-(target*F.log_softmax(z,dim=1)).sum(1).mean()
    return absolute_weight*absolute+uniform_weight*uniform,dict(absolute=absolute,uniform=uniform)


def paired_orders(n,names,epoch,batch=256,seed=3407):
    names=np.asarray(names)
    if n<1 or names.ndim!=1 or not len(names) or batch<1 or epoch<0:raise ValueError('Invalid sample stream')
    groups=np.unique(names);p=np.zeros(len(names),np.float64)
    for name in groups:
        ix=np.flatnonzero(names==name);p[ix]=1./(len(groups)*len(ix))
    p/=p.sum()
    ids=np.random.default_rng(seed+100003*epoch).permutation(n)
    aux=np.random.default_rng(seed+1+100003*epoch).choice(len(names),math.ceil(n/batch)*batch,replace=True,p=p)
    return ids,aux


def id_threshold(scores,acceptance=.95):
    x=np.asarray(scores,dtype=np.float64).reshape(-1)
    if not len(x) or not np.isfinite(x).all() or not 0<acceptance<1:raise ValueError('Invalid ID calibration')
    return float(np.quantile(x,1.-acceptance,method='linear'))


def decision(teacher_logits,expert_logits,threshold):
    if teacher_logits.shape!=expert_logits.shape or teacher_logits.ndim!=2:raise ValueError('Head shapes differ')
    if not math.isfinite(threshold):raise ValueError('Invalid threshold')
    support=expert_logits.sigmoid().max(1).values
    return dict(prediction=teacher_logits.argmax(1),expert=expert_logits.argmax(1),
                known_support=support,accepted=support>=threshold)
