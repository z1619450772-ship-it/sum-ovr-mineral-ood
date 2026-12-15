"""Small deterministic numerical, provenance and statistical-boundary tests."""
from pathlib import Path
from types import SimpleNamespace
import inspect
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from closure_method import (loss_parts, constant_scale, remove_sample_norm,
    known_scores, train_head, view_for, TRAIN_ARMS)
from closure_inputs import tensor_digest
from confirmation import train_head as parent_train
from run_closure import decision_for, render, result_row
from run_xmix import LinearHead, sqrt_inverse_weights
from common import read_json, load_torch


class Quiet:
    def __init__(self,interrupt=False):self.interrupt=interrupt
    def update(self,stage,**fields):
        if self.interrupt and stage=='head_epoch' and fields['epoch']==1:
            raise RuntimeError('TEST_INTERRUPT')


class ClosureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        rng=np.random.default_rng(7)
        self.data=dict(train_id=dict(features=rng.normal(size=(72,768)).astype('float32'),labels=np.arange(72)%36),
            train_aux=dict(features=rng.normal(size=(40,768)).astype('float32'),names=np.array(['a']*12+['b']*28)))
        self.initial={k:v.detach().clone() for k,v in LinearHead(768,36).state_dict().items()}
        self.args=SimpleNamespace(device='cpu',epochs=2,batch_size=32)

    def test_uniform_training_bitwise_matches_locked_parent(self):
        with tempfile.TemporaryDirectory(prefix='closure_replay_',dir='/tmp') as tmp:
            p=Path(tmp);before=tensor_digest(self.initial)
            a,h=parent_train('equal_uniform',self.data,self.initial,p/'old','token','fold1',3407,self.args,Quiet(),0)
            b,g=train_head('equal_uniform',self.data,self.initial,p/'new','token','fold1',self.args,Quiet(),0)
            for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]),k)
            for x,y in zip(h,g):
                for k in ('loss','id_loss','aux_loss','optimizer_steps','id_order_sha256','aux_order_sha256'):
                    self.assertEqual(x[k],y[k],k)
            self.assertEqual(before,tensor_digest(self.initial))

    def test_resume_exact_and_wrong_identity_rejected(self):
        with tempfile.TemporaryDirectory(prefix='closure_resume_',dir='/tmp') as tmp:
            p=Path(tmp)
            a,_=train_head('equal_sum',self.data,self.initial,p/'full','t','fold2',self.args,Quiet(),0)
            with self.assertRaisesRegex(RuntimeError,'TEST_INTERRUPT'):
                train_head('equal_sum',self.data,self.initial,p/'resume','t','fold2',self.args,Quiet(True),0)
            self.assertEqual(load_torch(p/'resume/latest.pt')['epoch'],1)
            with self.assertRaisesRegex(RuntimeError,'provenance'):
                train_head('equal_sum',self.data,self.initial,p/'resume','wrong','fold2',self.args,Quiet(),0)
            b,_=train_head('equal_sum',self.data,self.initial,p/'resume','t','fold2',self.args,Quiet(),0)
            for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]))

    def test_oe_loss_and_gradient_are_weighted_ce_plus_uniform(self):
        zi=torch.randn(8,36,requires_grad=True);za=torch.randn(9,36,requires_grad=True)
        y=torch.arange(8);w=torch.linspace(.3,2.,36)
        li,la=loss_parts(zi,y,za,w,'last_oe050')
        expected=F.cross_entropy(zi,y,weight=w)-.5*F.log_softmax(za,dim=1).mean()
        self.assertTrue(torch.allclose(li+la,expected,atol=1e-6))
        a=torch.autograd.grad(li+la,(zi,za),retain_graph=True)
        b=torch.autograd.grad(expected,(zi,za))
        for x,z in zip(a,b):self.assertTrue(torch.allclose(x,z,atol=1e-7))

    def test_remove_uniform_does_not_change_absolute_coefficient(self):
        zi=torch.randn(8,36);za=torch.randn(9,36);y=torch.arange(8);w=torch.ones(36)
        a,b=loss_parts(zi,y,za,w,'equal_sum');c,d=loss_parts(zi,y,za,w,'equal_uniform')
        self.assertTrue(torch.equal(a,c))
        self.assertTrue(torch.allclose(b,.2*F.softplus(za).sum(1).mean()))
        self.assertTrue(torch.allclose(d-b,-.5*F.log_softmax(za,dim=1).mean(),atol=1e-6))

    def test_constant_scale_fits_only_train_and_preserves_direction(self):
        last=np.array([[3.,4.],[0.,10.]],dtype=np.float32)
        equal=np.array([[1.5,2.],[0.,5.]],dtype=np.float32)
        s=constant_scale(last);self.assertEqual(s,7.5)
        q=remove_sample_norm(equal,last,s)
        np.testing.assert_allclose(q,[[2.25,3.],[0.,3.75]])
        # Layer-agreement length .5 stays .5*constant; not a final L2 operation.
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),[3.75,3.75])
        self.assertEqual(list(inspect.signature(constant_scale).parameters),['train_id_last'])
        with self.assertRaises(ValueError):remove_sample_norm(equal,np.zeros_like(last),s)

    def test_energy_sign_msp_shift_invariance_and_large_logits(self):
        z=np.array([[1.,2.,3.],[-1000.,1000.,0.]],np.float32)
        np.testing.assert_allclose(known_scores(z+4,'energy'),known_scores(z,'energy')+4,atol=1e-4)
        np.testing.assert_allclose(known_scores(z+4,'msp'),known_scores(z,'msp'),atol=1e-7)
        np.testing.assert_array_equal(known_scores(z,'maxlogit'),[3.,1000.])
        for kind in ('ovr','msp','energy','maxlogit'):self.assertTrue(np.isfinite(known_scores(z,kind)).all())

    def test_unknown_feature_or_loss_arm_rejected(self):
        with self.assertRaises(RuntimeError):view_for({'paths':['outside'],'features':np.ones((1,2))},{},{},'equal_sum',1.)
        with self.assertRaises(ValueError):loss_parts(torch.ones(1,36),torch.zeros(1,dtype=torch.long),torch.ones(1,36),torch.ones(36),'sweep')

    def test_all_four_new_heads_have_same_budget_and_stream(self):
        with tempfile.TemporaryDirectory(prefix='closure_pairs_',dir='/tmp') as tmp:
            histories=[]
            for arm in TRAIN_ARMS:
                _,h=train_head(arm,self.data,self.initial,Path(tmp)/arm,'t','fold1',self.args,Quiet(),0)
                histories.append(h)
            for h in histories[1:]:
                for a,b in zip(histories[0],h):
                    for key in ('id_order_sha256','aux_order_sha256','optimizer_steps'):self.assertEqual(a[key],b[key])

    def test_report_never_promotes_or_erases_failure(self):
        for smoke in (False,True):
            for folds in ([],['fold1'],['fold1','fold2','fold3']):
                d=decision_for(folds,smoke)
                self.assertFalse(d['final_method_confirmed']);self.assertFalse(d['historical_operating_gate_passed'])
                self.assertFalse(d['final_test_read']);self.assertEqual(d['all_folds_finished'],len(folds)==3)
        with tempfile.TemporaryDirectory(prefix='closure_report_',dir='/tmp') as tmp:
            render(Path(tmp),[],[],[],True)
            self.assertEqual(read_json(Path(tmp)/'decision.json')['next_step'],'SMOKE_ONLY')


if __name__=='__main__':unittest.main()
