import ast
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from sumovr.method import LinearHead,id_loss,auxiliary_loss,paired_orders,decision,id_threshold
from sumovr.features import mix,contributions
ROOT=Path(__file__).resolve().parents[1]


def reference_functions(relative,names):
    source=(ROOT/'reference/original'/relative).read_text()
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
    ns={'np':np,'torch':torch,'F':F}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<research reference>','exec'),ns)
    return ns


def test_id_loss_value_and_gradient_matches_original():
    ns=reference_functions('src/mineral_ftof/ovr.py',('_weighted_mean','ovr_id_loss'))
    torch.manual_seed(1);a=torch.randn(12,36,requires_grad=True);b=a.detach().clone().requires_grad_()
    y=torch.arange(12);w=torch.linspace(.5,2,36)
    x=id_loss(a,y,w);z=ns['ovr_id_loss'](b,y,w)
    assert torch.equal(x,z);x.backward();z.backward();assert torch.equal(a.grad,b.grad)


def test_aux_loss_and_gradient_matches_original():
    ns=reference_functions('supplements/sumovr_boundary_v1/method.py',('relative_loss','auxiliary_loss'))
    torch.manual_seed(2);a=torch.randn(13,36,requires_grad=True);b=a.detach().clone().requires_grad_()
    x,_=auxiliary_loss(a);z,_=ns['auxiliary_loss'](b,dict(weight=.2,beta=1.,relative='uniform'),.05)
    assert torch.equal(x,z);x.backward();z.backward();assert torch.equal(a.grad,b.grad)


def test_uniform_is_shift_invariant_absolute_is_not():
    z=torch.zeros(2,36)
    a,da=auxiliary_loss(z);b,db=auxiliary_loss(z+4)
    assert torch.allclose(da['uniform'],db['uniform'])
    assert db['absolute']>da['absolute'] and b>a


def test_absolute_uses_class_sum_not_mean():
    z=torch.zeros(2,36);_,d=auxiliary_loss(z)
    assert torch.allclose(d['absolute'],36*F.softplus(torch.tensor(0.)))


def test_equal_mix_and_layer_sum_reconstruction():
    rng=np.random.default_rng(3);h=rng.normal(size=(8,12,768));unit=h/np.linalg.norm(h,axis=2,keepdims=True)
    norm=np.linalg.norm(h[:,-1],axis=1);alpha=np.ones(12)/12
    fused=mix(unit,alpha,norm);w=rng.normal(size=(36,768));bias=rng.normal(size=36);expert=np.arange(8)
    terms,score=contributions(unit,norm,alpha,w,bias,expert)
    assert np.max(np.abs(score-(fused*w[expert]).sum(1)-bias[expert]))<1e-5
    assert np.allclose(terms.sum(1)+bias[expert],score)


def test_last_layer_norm_restores_original_last_feature():
    rng=np.random.default_rng(4);h=rng.normal(size=(3,1,768));norm=np.linalg.norm(h[:,0],axis=1)
    assert np.allclose(mix(h/norm[:,None,None],[1.],norm),h[:,0],atol=1e-6)


def test_candidate_is_not_replaced_by_support_expert():
    result=decision(torch.tensor([[8.,0.,0.]]),torch.tensor([[0.,9.,0.]]),.5)
    assert result['prediction'].item()==0 and result['expert'].item()==1 and result['accepted'].item()


def test_equal_threshold_is_accepted():
    r=decision(torch.zeros(1,2),torch.zeros(1,2),.5);assert r['accepted'].item()


def test_ID_quantile_only():
    assert id_threshold([0.,1.,2.])==pytest.approx(.1)


def test_sampler_stream_matches_research_formula():
    names=np.array(['a','a','a','b']);ids,aux=paired_orders(20,names,2,8,3407)
    ns=reference_functions('supplements/sumovr_boundary_v1/method.py',('sampling_probabilities',))
    assert np.array_equal(ids,np.random.default_rng(3407+100003*2).permutation(20))
    expected=np.random.default_rng(3408+100003*2).choice(4,24,replace=True,p=ns['sampling_probabilities'](names))
    assert np.array_equal(aux,expected)


@pytest.mark.parametrize('seed',[2027,3407])
def test_adapter_is_small_and_consistent(seed):
    d=torch.load(ROOT/f'checkpoints/adapters/seed{seed}.pt',map_location='cpu',weights_only=True)
    assert d['schema']=='sumovr-adapter-v1' and d['teacher_seed']==seed and len(d['classes'])==36
    assert sum(t.numel() for t in d['backbone_trainable'].values())==196608
    assert d['teacher_head']['linear.weight'].shape==(36,768)
    assert d['detector_head']['linear.weight'].shape==(36,768)
    assert not any(k in d for k in ('optimizer','history','config'))
    cuts=__import__('json').loads((ROOT/'configs/frozen_thresholds.json').read_text())
    assert d['threshold']==cuts['original'][str(seed)]['equal_complete_uni100']['original_ID95']
