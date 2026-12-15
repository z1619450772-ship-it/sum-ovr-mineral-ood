"""Fixed baselines; fitting sees training roles and nothing from final queries."""
from pathlib import Path
import numpy as np
import torch
from context import (fit_mahalanobis,mahalanobis_scores,knn_scores,fit_virtual_logit,
                     virtual_scores,fit_model,rbf_decision,macro_auc,choose)
from common import load_npz,save_npz,sha,read_json,freeze_json
from policy import DINO_METHODS,HEADS,DOMAIN


def fit_cached(path,identity,fit):
    marker=path.with_suffix('.json')
    if marker.exists():
        desc=read_json(marker)
        if desc['identity']!=identity:raise RuntimeError('Statistical fit identity changed')
        return load_npz(path,desc['sha256']),desc['details']
    model,details=fit();save_npz(path,model)
    freeze_json(marker,dict(identity=identity,details=details,sha256=sha(path)))
    return model,details


class DinoScores:
    def __init__(self,ctx,out,token,seed,progress):
        self.ctx=ctx;self.seed=seed;self.progress=progress;rt=ctx.rt
        with progress.heartbeat('load_train_ID_banks',teacher_seed=seed):
            parents,views,_,_=rt.load_development(ctx.inputs,seed,ctx.mode=='smoke',progress)
        train=parents['train_id'];y=train['labels'];n=len(y)
        if (set(y)!=set(range(36)) or any(ctx.by_path[str(p)]['role']!='train_id' for p in train['paths'])
                or (ctx.mode=='full' and n!=90770) or n<=512):raise RuntimeError('Invalid Train-ID fitting bank')
        self.bank={'last':train['features'],'equal':views['train_id']}
        for x in self.bank.values():
            if x.shape!=(n,768) or x.dtype!=np.float32 or not np.isfinite(x).all():raise RuntimeError('Invalid Train-ID representation')
        self.state=ctx.inputs.by_seed[seed].base.ck['teacher_head']
        self.teacher=rt.LinearTeacher(self.state,'cuda');self.models={}
        for arm,route in HEADS.items():
            ck=rt.load_torch(Path(ctx.heads[seed,arm]['checkpoint']))
            model=rt.LinearHead(768,36).to('cuda');model.load_state_dict(ck['state']);model.eval().requires_grad_(False)
            self.models[arm]=model
        identity=dict(protocol=token,seed=seed,fit_role='train_id',n=n)
        folder=out/f'seed{seed}'/'fits';self.maha={}
        for route,x in self.bank.items():
            with progress.heartbeat('fit_Train_ID_Mahalanobis',teacher_seed=seed,route=route):
                self.maha[route],_=fit_cached(folder/f'maha_{route}.npz',{**identity,'route':route},lambda:fit_mahalanobis(x,y,36))
        with progress.heartbeat('fit_Train_ID_ViM',teacher_seed=seed):
            self.vim,_=fit_cached(folder/'vim.npz',identity,lambda:fit_virtual_logit(self.bank['last'],self.state,512))

    def score(self,features,role):
        rt=self.ctx.rt;z=rt.logits(self.teacher,features['last'],'cuda');scores={}
        for method,kind in [('id_msp','msp'),('id_maxlogit','maxlogit'),('id_energy','energy')]:
            scores[method]=rt.known_scores(z,kind)
        for route,prefix in [('last','id'),('equal','equal')]:
            scores[prefix+'_knn50'],_=knn_scores(features[route],self.bank[route],50,128,'cuda',self.progress,route=route,role=role,teacher_seed=self.seed)
            scores[prefix+'_mahalanobis_lw']=mahalanobis_scores(features[route],self.maha[route])
        scores['id_vim512'],_=virtual_scores(features['last'],self.state,self.vim)
        for arm,model in self.models.items():
            zz=rt.logits(model,features[HEADS[arm]],'cuda')
            if arm=='equal_oe_uni100':
                for kind in ('msp','energy'):scores[arm+'_'+kind]=rt.known_scores(zz,kind)
            else:scores[arm]=rt.known_scores(zz,'ovr')
            if arm=='equal_complete_uni100':main_logits=zz
        if set(scores)!=set(DINO_METHODS):raise RuntimeError('Wrong DINO score matrix')
        return dict(**scores,prediction=z.argmax(1),main_logits=main_logits)


class DomainScores:
    def __init__(self,ctx,out,token,progress):
        self.rt=ctx.rt;self.progress=progress;folder=out/'seed2026'/'fits'
        bank=ctx.domain.inherited('train_bank');aux=ctx.domain_aux();fit=ctx.domain.inner_fit
        if len(bank['paths'])!=7200 or fit.sum()!=5756 or len(aux['paths'])!=21489:
            raise RuntimeError('Domain training roles/counts changed')
        if ctx.mode=='smoke':
            def ix(names,n):return np.concatenate([np.flatnonzero(names==l)[:n] for l in np.unique(names)])
            subset=ix(bank['names'],16);fit=fit[subset];x=bank['features'][subset]
            j=ix(aux['names'],8);xa,names=aux['features'][j],aux['names'][j]
        else:x,xa,names=bank['features'],aux['features'],aux['names']
        gamma=1/64;records=[]
        for index,nu in enumerate((.1,.5),1):
            model,details=fit_cached(folder/f'inner_{index}.npz',dict(protocol=token,nu=nu,gamma=gamma,fit='inner_train_id'),
                lambda:fit_model(x[fit],nu,gamma,True,progress,'OCSVM_inner_Train_ID'))
            si=rbf_decision(model,x[~fit]);so=rbf_decision(model,xa,progress=progress,description='OCSVM_select_Train_Aux')
            records.append(dict(grid_index=index,nu=nu,gamma=gamma,fit=details,status='valid',macro_auroc=macro_auc(si,so,names)))
        best=choose(records);nu=best['nu']
        freeze_json(folder/'selection.json',dict(protocol=token,records=records,selected=best,
            fit_role='inner Train-ID',selection_roles=['inner validation Train-ID','Train-Aux'],
            inner_fit=int(fit.sum()),inner_validation=int((~fit).sum()),auxiliary_rows=len(xa)))
        self.nested,_=fit_cached(folder/'nested.npz',dict(protocol=token,nu=nu,gamma=gamma,fit='Train-ID bank'),
            lambda:fit_model(x,nu,gamma,True,progress,'OCSVM_full_Train_ID'))
        self.literal,_=fit_cached(folder/'literal.npz',dict(protocol=token,nu=.5,gamma=2048.,fit='Train-ID bank'),
            lambda:fit_model(x,.5,2048.,False,progress,'OCSVM_literal_Train_ID'))

    def score(self,features,role):
        z=features['logits'];x=features['shallow'];progress=self.progress
        result=dict(resnet_msp=self.rt.known_scores(z,'msp'),resnet_energy=self.rt.known_scores(z,'energy'),
            m14_nested=rbf_decision(self.nested,x,progress=progress,description='OCSVM_nested_'+role),
            m14_literal=rbf_decision(self.literal,x,progress=progress,description='OCSVM_literal_'+role))
        if set(result)!=set(DOMAIN):raise RuntimeError('Wrong domain score matrix')
        return dict(**result,prediction=z.argmax(1))
