import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'supplements/patt_fc_v1'))
from patt_fc import guard_against
from aoe_method import (ARMS,energy_direction,perturb,feature_epsilon,
                         uniform_auxiliary_loss,exposure_loss,epoch_streams,module_gate)
from run_aoe import train_head,state_digest
from mineral_ftof.models import LinearHead
from common import read_json,load_torch


class Quiet:
    def update(self,*args,**kw): pass


def m(far=.5):
    return dict(macro_far=far,macro_auroc=.9,macro_f1_k1=.6,id_acceptance=.94,
        accepted_id_error=.1,macro_far_at_id95_roc=.5,
        id_groups_macro={'tail':{'acceptance':.94}},per_ood={'a':{'far':far},'b':{'far':far}})


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        g=torch.Generator().manual_seed(7)
        self.x=torch.randn(7,8,generator=g,dtype=torch.float64)
        self.w=torch.randn(3,8,generator=g,dtype=torch.float64)
        self.b=torch.randn(3,generator=g,dtype=torch.float64)

    def test_analytical_energy_gradient(self):
        x=self.x.clone().requires_grad_()
        z=x@self.w.T+self.b
        grad=torch.autograd.grad(torch.logsumexp(z,1).sum(),x)[0]
        torch.testing.assert_close(energy_direction(x,self.w,self.b),grad,atol=1e-12,rtol=1e-12)

    def test_attack_lowers_energy(self):
        a,d=perturb(self.x,self.w,self.b,'uniform_aoe',.1)
        before=torch.logsumexp(self.x@self.w.T+self.b,1)
        after=torch.logsumexp(a@self.w.T+self.b,1)
        self.assertTrue(bool((after>=before-1e-12).all()))
        self.assertLessEqual(float(d.abs().max()),.1)

    def test_no_generator_gradient_or_mutation(self):
        x=self.x.clone().requires_grad_(); w=self.w.clone().requires_grad_()
        a,d=perturb(x,w,self.b,'uniform_aoe',.1)
        self.assertFalse(a.requires_grad); self.assertFalse(d.requires_grad)
        self.assertIsNone(w.grad); self.assertIsNone(x.grad)
        torch.testing.assert_close(x,self.x,atol=0,rtol=0)
        torch.testing.assert_close(w,self.w,atol=0,rtol=0)

    def test_zero_radius_all_arms_identity(self):
        for arm in ARMS:
            a,d=perturb(self.x,self.w,self.b,arm,0)
            torch.testing.assert_close(a,self.x,atol=0,rtol=0)
            self.assertEqual(float(d.abs().sum()),0.)

    def test_random_norm_and_reproducibility(self):
        g1=torch.Generator().manual_seed(8); g2=torch.Generator().manual_seed(8)
        a,da=perturb(self.x,self.w,self.b,'uniform_random',.1,g1)
        b,db=perturb(self.x,self.w,self.b,'uniform_random',.1,g2)
        _,adv=perturb(self.x,self.w,self.b,'uniform_aoe',.1)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(da.norm(dim=1),adv.norm(dim=1),atol=1e-12,rtol=0)
        self.assertEqual(float(da.abs().max()),float(adv.abs().max()))

    def test_zero_weight_gradient_identity(self):
        a,d=perturb(self.x,torch.zeros_like(self.w),self.b,'uniform_aoe',.1)
        torch.testing.assert_close(a,self.x,atol=0,rtol=0)

    def test_uniform_loss_matches_original(self):
        from method import auxiliary_loss,SPECS
        z=torch.randn(5,36,dtype=torch.float64,requires_grad=True)
        expected,_=auxiliary_loss(z,SPECS[2],2/36)
        actual=uniform_auxiliary_loss(z)
        torch.testing.assert_close(expected,actual,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(expected,z,retain_graph=True)[0],
                                   torch.autograd.grad(actual,z)[0],atol=1e-12,rtol=1e-12)

    def test_mixture_preserves_exposure_strength(self):
        z=torch.randn(5,36,dtype=torch.float64,requires_grad=True)
        a=exposure_loss(z,z); b=uniform_auxiliary_loss(z)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(torch.autograd.grad(a,z,retain_graph=True)[0],
                                   torch.autograd.grad(b,z)[0],atol=1e-12,rtol=1e-12)

    def test_radius_and_invalid_data(self):
        scale=feature_epsilon(np.full((3,8),2.))
        self.assertAlmostEqual(scale['epsilon_linf'],.04)
        for x in (np.zeros((3,8)),np.full((3,8),np.nan),np.array([])):
            with self.assertRaises(ValueError): feature_epsilon(x)

    def test_invalid_perturbation(self):
        for arm,eps in [('bad',.1),('uniform_aoe',-.1),('uniform_aoe',float('nan'))]:
            with self.assertRaises(ValueError): perturb(self.x,self.w,self.b,arm,eps)
        with self.assertRaises(ValueError): perturb(self.x,self.w,self.b,'uniform_random',.1)

    def test_stream_pairing_and_equal_species_probability(self):
        y=np.arange(2000); names=np.array(['a']*2+['b']*8)
        a,b=epoch_streams(y,names,0,7,32); c,d=epoch_streams(y,names,0,7,32)
        np.testing.assert_array_equal(a,c); np.testing.assert_array_equal(b,d)
        self.assertLess(abs(float((names[b]=='a').mean())-.5),.04)
        self.assertFalse(np.array_equal(a,epoch_streams(y,names,1,7,32)[0]))

    def test_gate_controls_and_smoke(self):
        self.assertTrue(module_gate(m(),m(.45),m(),m(),m(.4))['passed'])
        self.assertFalse(module_gate(m(),m(.405),m(),m(),m(.4))['passed'])
        self.assertFalse(module_gate(m(),m(.45),m(.3),m(),m(.4))['passed'])
        self.assertFalse(module_gate(m(),m(.45),m(),m(),m(.4),smoke=True)['passed'])

    def test_tail_and_coverage_guard(self):
        for key in ('id','tail','error'):
            c=m(.4)
            if key=='id': c['id_acceptance']=.9
            if key=='tail': c['id_groups_macro']['tail']['acceptance']=.9
            if key=='error': c['accepted_id_error']=None
            self.assertFalse(module_gate(m(),m(),m(),m(),c)['passed'])

    def test_training_resume_and_shared_initialization(self):
        r=np.random.default_rng(4)
        data=dict(train_id=dict(features=r.normal(size=(18,8)).astype('float32'),labels=np.tile(np.arange(3),6)),
            train_aux=dict(features=r.normal(size=(15,8)).astype('float32'),names=np.array(['a']*7+['b']*8),
                           paths=np.array([str(i) for i in range(15)])))
        head=LinearHead(8,3)
        initial={k:v.detach().clone() for k,v in head.state_dict().items()}
        before=state_digest(initial)
        args=SimpleNamespace(device='cpu',epochs=3,batch_size=8)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            full,h=train_head('uniform_aoe',data,initial,root/'full','x','fold1',args,.01,Quiet())
            short=copy.copy(args); short.epochs=1
            train_head('uniform_aoe',data,initial,root/'resume','x','fold1',short,.01,Quiet())
            resumed,hr=train_head('uniform_aoe',data,initial,root/'resume','x','fold1',args,.01,Quiet())
            for k,v in full.state_dict().items(): torch.testing.assert_close(v,resumed.state_dict()[k],atol=0,rtol=0)
            _,hc=train_head('uniform_continue',data,initial,root/'clean','x','fold1',args,.01,Quiet())
            _,hn=train_head('uniform_random',data,initial,root/'random','x','fold1',args,.01,Quiet())
            for e in range(3):
                for key in ('id_order_sha256','aux_order_sha256','extra_optimizer_steps'):
                    self.assertEqual(h[e][key],hc[e][key]); self.assertEqual(h[e][key],hn[e][key])
            load_torch(root/'full/latest.pt')
        self.assertEqual(before,state_digest(initial))


if __name__=='__main__': unittest.main()
