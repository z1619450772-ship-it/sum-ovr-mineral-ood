"""Regression tests for cache-only confirmation and fixed ID thresholds."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from confirmation import (paired_orders, third_holdout, train_head, operating_metrics,
                          acceptance_diagnostics, separation_gate, ARMS)
from run_xmix import train_head as old_train, paired_orders as old_orders
from mineral_ftof.models import LinearHead
from common import load_torch
from xmix_method import mix, contributions


class Quiet:
    def __init__(self, interrupt=False): self.interrupt=interrupt
    def update(self,stage,**fields):
        if self.interrupt and stage=='head_epoch' and fields['epoch']==1:
            raise RuntimeError('TEST_INTERRUPT_AFTER_CHECKPOINT')


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(9)
        rng=np.random.default_rng(9)
        self.data=dict(train_id=dict(features=rng.normal(size=(72,768)).astype('float32'),labels=np.arange(72)%36),
            train_aux=dict(features=rng.normal(size=(40,768)).astype('float32'),names=np.array(['a']*10+['b']*30)))
        self.initial={k:v.detach().clone() for k,v in LinearHead(768,36).state_dict().items()}
        self.args=SimpleNamespace(device='cpu',epochs=2,batch_size=32)

    def test_original_seed_orders_exact(self):
        for epoch in range(3):
            a=old_orders(72,self.data['train_aux']['names'],epoch,32)
            b=paired_orders(72,self.data['train_aux']['names'],epoch,32,3407)
            for x,y in zip(a,b): np.testing.assert_array_equal(x,y)

    def test_new_seed_changes_stream_but_is_reproducible(self):
        a=paired_orders(72,self.data['train_aux']['names'],0,32,2027)
        b=paired_orders(72,self.data['train_aux']['names'],0,32,3407)
        c=paired_orders(72,self.data['train_aux']['names'],0,32,2027)
        self.assertFalse(np.array_equal(a[0],b[0]))
        for x,y in zip(a,c): np.testing.assert_array_equal(x,y)

    def test_original_training_bitwise_replay(self):
        with tempfile.TemporaryDirectory(prefix='equal_replay_',dir='/tmp') as tmp:
            p=Path(tmp)
            a,h1=old_train('last_uniform',self.data,self.initial,p/'old','token','fold1',self.args,Quiet())
            b,h2=train_head('last_uniform',self.data,self.initial,p/'new','token','fold1',3407,self.args,Quiet(),0)
            for k,v in a.state_dict().items(): self.assertTrue(torch.equal(v,b.state_dict()[k]),k)
            for x,y in zip(h1,h2):
                for k in ('loss','id_loss','aux_loss','optimizer_steps','id_order_sha256','aux_order_sha256'):
                    self.assertEqual(x[k],y[k],k)

    def test_checkpoint_resume_and_seed_guard(self):
        with tempfile.TemporaryDirectory(prefix='equal_resume_',dir='/tmp') as tmp:
            p=Path(tmp)
            a,_=train_head('equal_uniform',self.data,self.initial,p/'full','token','fold3',2027,self.args,Quiet(),0)
            with self.assertRaisesRegex(RuntimeError,'TEST_INTERRUPT'):
                train_head('equal_uniform',self.data,self.initial,p/'resume','token','fold3',2027,self.args,Quiet(True),0)
            ck=load_torch(p/'resume/latest.pt'); self.assertEqual(ck['epoch'],1)
            self.assertIs(type(ck['history'][0]['loss']),float)
            with self.assertRaisesRegex(RuntimeError,'provenance'):
                train_head('equal_uniform',self.data,self.initial,p/'resume','token','fold3',3407,self.args,Quiet(),0)
            b,_=train_head('equal_uniform',self.data,self.initial,p/'resume','token','fold3',2027,self.args,Quiet(),0)
            for k,v in a.state_dict().items(): self.assertTrue(torch.equal(v,b.state_dict()[k]))

    def test_fixed_metadata_holdout(self):
        counts=dict(Apatite=687,Barite=9321,Dolomite=1308,Molybdenite=625,Muscovite=787,
                    Rutile=2022,Spinel=791,Titanite=2367,Vesuvianite=1835,Zircon=1746)
        self.assertEqual(third_holdout(counts,[['Barite','Molybdenite'],['Dolomite','Vesuvianite']]),['Apatite','Zircon'])
        with self.assertRaises(RuntimeError): third_holdout(counts,[['wrong'],['pair']])

    def test_threshold_independent_of_OOD_and_eval_ID(self):
        inputs=SimpleNamespace(classes=['a','b','c'],counts=dict(a=3,b=4,c=5))
        arrays=dict(dev_threshold={},dev_id=dict(labels=np.array([0,1,2,0,1,2])),dev_ood=dict(names=np.array(['o']*4)))
        pred=dict(dev_threshold=np.zeros(6,dtype=int),dev_id=np.array([0,1,2,0,1,2]),dev_ood=np.zeros(4,dtype=int))
        scores=dict(dev_threshold=np.array([.3,.4,.5,.6,.7,.8]),dev_id=np.linspace(.4,.9,6),dev_ood=np.array([.1,.2,.3,.4]))
        a=operating_metrics(scores,pred,arrays,inputs,.95)
        b=operating_metrics({**scores,'dev_ood':np.ones(4)*.99,'dev_id':np.linspace(.05,.2,6)},pred,arrays,inputs,.95)
        self.assertEqual(a['threshold'],b['threshold'])
        self.assertAlmostEqual(a['threshold'],.325)

    def test_equal_logit_decomposition(self):
        rng=np.random.default_rng(12); x=rng.normal(size=(4,12,768)); x/=np.linalg.norm(x,axis=2,keepdims=True)
        r=np.arange(1,5); w=rng.normal(size=(36,768)); b=rng.normal(size=36); ex=np.array([0,2,4,8])
        feat=mix(x,np.ones(12)/12,r)
        terms,recon=contributions(x,r,np.ones(12)/12,w,b,ex)
        np.testing.assert_allclose(recon,(feat*w[ex]).sum(1)+b[ex],atol=1e-5)
        np.testing.assert_allclose(recon,terms.sum(1)+b[ex],atol=1e-12)

    def test_separation_tag_does_not_claim_coverage(self):
        a=dict(macro_far_at_id95_roc=.5,macro_auroc=.8,macro_f1_k1=.6,per_ood={'o':{'far':.5}})
        b=dict(macro_far_at_id95_roc=.4,macro_auroc=.9,macro_f1_k1=.7,per_ood={'o':{'far':.4}})
        self.assertTrue(separation_gate(a,b)['passed'])
        self.assertIn('not a relaxation',separation_gate(a,b)['note'])


if __name__=='__main__': unittest.main()
