from __future__ import annotations
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

from method import (SPECS, relative_loss, auxiliary_loss, sampling_probabilities,
                    fold_labels, calibration_partition, passed_gate)
from inputs import Inputs
from run import train, logits, matched_size_far
from common import read_json, load_torch
from mineral_ftof.models import LinearHead
from mineral_ftof.ovr import ovr_aux_loss


class SilentProgress:
    def update(self,*args,**kwargs): pass


class Tests(unittest.TestCase):
    def test_sum_equivalence(self):
        z=torch.randn(8,36,requires_grad=True)
        actual,_=auxiliary_loss(z,SPECS[0],2/36)
        expected=7.2*ovr_aux_loss(z,'mean')
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,z,retain_graph=True)[0],torch.autograd.grad(expected,z)[0])

    def test_mvol_gradient_detached_not_normalized(self):
        z=torch.tensor([[3.,.5,-1.],[.3,.6,-2.]],dtype=torch.float64,requires_grad=True)
        loss,target,gradient=relative_loss(z,'clipped',.2)
        self.assertFalse(target.requires_grad)
        self.assertTrue(bool((target.sum(1)<1).all()))
        torch.testing.assert_close(torch.autograd.grad(loss,z)[0],gradient/len(z))

    def test_relative_shift_invariance_and_common_gradient(self):
        z=torch.randn(7,36,dtype=torch.float64)
        a,_,g=relative_loss(z,'clipped',2/36)
        b,_,_=relative_loss(z+17,'clipped',2/36)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(g.sum(1),torch.zeros(7,dtype=torch.float64),atol=1e-12,rtol=0)

    def test_uniform_limit(self):
        z=torch.randn(3,36)
        a,_,_=relative_loss(z,'uniform',2/36)
        torch.testing.assert_close(a,(torch.logsumexp(z,1)-z.mean(1)).mean())

    def test_no_relative_gradient_when_nothing_clipped(self):
        _,_,g=relative_loss(torch.zeros(4,36),'clipped',2/36)
        torch.testing.assert_close(g,torch.zeros_like(g))

    def test_sampler_balances_classes_and_retains_all(self):
        names=np.array(['a']*20+['b']*7)
        for scores in (None,np.arange(len(names)),np.ones(len(names))):
            p=sampling_probabilities(names,scores)
            self.assertAlmostEqual(p[names=='a'].sum(),.5)
            self.assertAlmostEqual(p[names=='b'].sum(),.5)
            self.assertTrue((p>0).all())
        np.testing.assert_allclose(sampling_probabilities(names),sampling_probabilities(names,np.ones(len(names))))

    def test_sampler_reproducibility(self):
        p=sampling_probabilities(['a']*9+['b']*5)
        a=np.random.default_rng(7).choice(14,100,p=p)
        b=np.random.default_rng(7).choice(14,100,p=p)
        np.testing.assert_array_equal(a,b)

    def test_folds_disjoint_and_metadata_only(self):
        c={str(i):i+10 for i in range(10)}
        f=fold_labels(c)
        self.assertFalse(set(f[0]) & set(f[1]))
        self.assertEqual(f,fold_labels(dict(reversed(list(c.items())))))
        for pair in f:
            self.assertEqual(sum(int(v)<5 for v in pair),1)

    def test_calibration_groups_not_split(self):
        rows=[dict(label=str(i%2),source_group=str(i//2)) for i in range(60)]
        fit=calibration_partition(rows)
        for i in range(0,len(rows),2): self.assertEqual(fit[i],fit[i+1])

    def test_parent_test_cache_access_denied(self):
        obj=Inputs.__new__(Inputs); obj.home=Path('/does-not-exist')
        for role in ('threshold_id','test_id','ood_v23','ood_v24','calibration_id','../test_id'):
            with self.assertRaises(ValueError): obj.cache_path(role)

    def test_gate_cannot_win_by_rejecting_id(self):
        r=dict(macro_far=.6,macro_auroc=.8,macro_f1_k1=.5,id_acceptance=.95,
               id_groups_macro={'tail':{'acceptance':.93}},per_ood={'a':{'far':.6},'b':{'far':.6}})
        c=copy.deepcopy(r); c['macro_far']=.5;c['per_ood']={'a':{'far':.5},'b':{'far':.5}}
        self.assertTrue(passed_gate(r,c)['passed'])
        c['id_acceptance']=.9
        self.assertFalse(passed_gate(r,c)['passed'])
        c['id_acceptance']=.95;c['per_ood']['b']['far']=.61
        self.assertFalse(passed_gate(r,c)['passed'])

    def test_poststrat_not_pooled_and_support(self):
        ids=[dict(bytes=i) for i in range(1,101)]
        outs=[dict(bytes=i,label='x') for i in range(1,101)]
        accept=np.array([i<=20 for i in range(1,101)])
        v=matched_size_far(ids,outs,accept)
        self.assertAlmostEqual(v['macro_full_target_far'],.2)
        v=matched_size_far(ids,outs[:10],accept[:10])
        self.assertIsNone(v['macro_full_target_far'])
        self.assertLess(v['per_class']['x']['id_support_mass'],1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): sampling_probabilities([])
        with self.assertRaises(ValueError): sampling_probabilities(['a'],[np.nan])
        with self.assertRaises(ValueError): relative_loss(torch.ones(2,3),'bogus',.2)
        with self.assertRaises(ValueError): fold_labels({'a':1})

    def test_training_resume_and_uniform_stream_pairing(self):
        from argparse import Namespace
        rng=np.random.default_rng(8)
        features=rng.normal(size=(18,768)).astype('float32')
        auxiliary=rng.normal(size=(15,768)).astype('float32')
        data=dict(train_id=dict(features=features,labels=np.tile(np.arange(3),6)),
                  train_aux=dict(features=auxiliary,names=np.array(['a']*7+['b']*8)))
        teacher=LinearHead(768,3)
        state={k:v.detach().clone() for k,v in teacher.state_dict().items()}
        ck=dict(classes=['a','b','c'],teacher_head=state)
        args=Namespace(device='cpu',seed=3,epochs=3,batch_size=8,epsilon=2/3)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            full=train(SPECS[3],data,ck,root/'full','token','fold1',args,SilentProgress())
            shorter=copy.copy(args);shorter.epochs=1
            train(SPECS[3],data,ck,root/'resume','token','fold1',shorter,SilentProgress())
            resumed=train(SPECS[3],data,ck,root/'resume','token','fold1',args,SilentProgress())
            for key,v in full.state_dict().items(): torch.testing.assert_close(v,resumed.state_dict()[key],atol=0,rtol=0)
            baseline=train(SPECS[0],data,ck,root/'base','token','fold1',args,SilentProgress())
            a=read_json(root/'full/history.json');b=read_json(root/'base/history.json')
            for x,y in zip(a,b):
                self.assertEqual(x['id_order_sha256'],y['id_order_sha256'])
                self.assertEqual(x['aux_order_sha256'],y['aux_order_sha256'])
            self.assertEqual(a[-1]['optimizer_steps'],9)
            load_torch(root/'full/latest.pt')  # weights_only=True round trip
            for key,v in state.items():torch.testing.assert_close(v,ck['teacher_head'][key],atol=0,rtol=0)
            self.assertTrue(np.isfinite(logits(baseline,features,'cpu')).all())
            train(SPECS[4],data,ck,root/'mining','token','fold1',args,SilentProgress())
            hm=read_json(root/'mining/history.json')
            self.assertFalse(hm[0]['mining_active'])
            self.assertFalse(hm[1]['mining_active'])
            self.assertTrue(hm[2]['mining_active'])
            self.assertEqual(hm[2]['id_order_sha256'],b[2]['id_order_sha256'])


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
