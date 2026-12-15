"""Continuation/optimizer/stream tests on synthetic data; no final data."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch

from budget_spec import (METHODS,configuration,scores_for,validate_matrix,validate_source,
                         reference_runtime,BY_NAME)
from budget_train import make_model,loss_parts,restore_optimizer,continue_head,step_count,stream_for
from budget_run import component_trends


class NullProgress:
    def __init__(self,interrupt_at=None):self.interrupt_at=interrupt_at
    def update(self,stage,**fields):
        if stage=='continued_epoch' and fields['global_epoch']==self.interrupt_at:
            raise InterruptedError('synthetic checkpoint interruption')


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt,*_=reference_runtime()
        torch.set_num_threads(2)

    def fixture(self,method):
        torch.manual_seed(87)
        initial={'linear.weight':torch.randn(3,8)*.1,'linear.bias':torch.zeros(3)}
        xi,xa=torch.randn(6,8),torch.randn(7,8)
        y=torch.tensor([0,1,2,0,1,0]);names=np.array(['a','b','a','a','b','a','b'])
        weights=torch.tensor([.8,1.,1.2]);prior=torch.tensor([.5,.3,.2])
        tensors=(xi,y,xa,weights,prior,names)
        model=make_model(self.rt,method,initial,'cpu')
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        margins={'m_in':-2.,'m_out':0.} if method.startswith('energy') else None
        history=[]
        for epoch in range(1,51):
            ids,aux,stream=stream_for(self.rt,len(xi),names,epoch,6)
            opt.zero_grad(set_to_none=True)
            loss,parts=loss_parts(self.rt,method,model,xi[ids],y[ids],xa[aux],weights,prior,margins)
            loss.backward();opt.step()
            history.append(dict(epoch=epoch,seconds=0.,optimizer_steps=epoch,loss=float(loss.detach()),**stream))
        source=dict(identity={'teacher_seed':2027,'fold':'fold1'},epoch=50,history=history,
            state={k:v.detach().clone() for k,v in model.state_dict().items()},
            optimizer=deepcopy(opt.state_dict()))
        if margins is not None:source['margins']=margins
        return initial,tensors,source,model,opt

    def direct_step(self,method,model,opt,tensors,margins,epoch):
        xi,y,xa,weights,prior,names=tensors
        ids,aux,_=stream_for(self.rt,len(xi),names,epoch,6)
        opt.zero_grad(set_to_none=True)
        loss,_=loss_parts(self.rt,method,model,xi[ids],y[ids],xa[aux],weights,prior,margins)
        loss.backward();opt.step()

    def test_all_five_restore50_matches_uninterrupted53_exactly(self):
        for method in METHODS:
            with self.subTest(method=method):
                initial,tensors,source,direct,opt=self.fixture(method)
                original=deepcopy(source)
                for epoch in (51,52,53):self.direct_step(method,direct,opt,tensors,source.get('margins'),epoch)
                with tempfile.TemporaryDirectory() as temp:
                    folder=Path(temp)/'job';events=[]
                    cfg=dict(batch_size=6,budgets=[50,52,53],target_epoch=53)
                    identity=dict(teacher_seed=2027,fold='fold1',method=method)
                    h=continue_head(self.rt,method,tensors,initial,source,folder,identity,cfg,'cpu',
                        NullProgress(),0,1,lambda budget,model,ck:events.append(budget))
                    ck=self.rt.load_torch(folder/'latest.pt')
                    self.assertEqual(events,[50,52,53]);self.assertEqual(len(h),53)
                    self.assertEqual(h[:50],original['history'])
                    for key,value in direct.state_dict().items():torch.testing.assert_close(value,ck['state'][key],atol=0,rtol=0)
                    self.assertEqual([float(s['step']) for s in ck['optimizer']['state'].values()],
                                     [53.]*len(ck['optimizer']['state']))
                    for key,value in source['state'].items():torch.testing.assert_close(value,original['state'][key],atol=0,rtol=0)
                    for key,state in source['optimizer']['state'].items():
                        for name,value in state.items():
                            torch.testing.assert_close(value,original['optimizer']['state'][key][name],atol=0,rtol=0)

    def test_interruption_after_latest_save_then_resume(self):
        for method in ('sum_ovr','imood_logit_adjust_l050'):
            initial,tensors,source,direct,opt=self.fixture(method)
            for epoch in (51,52,53):self.direct_step(method,direct,opt,tensors,source.get('margins'),epoch)
            cfg=dict(batch_size=6,budgets=[50,52,53],target_epoch=53)
            ident=dict(teacher_seed=2027,fold='fold1',method=method)
            with tempfile.TemporaryDirectory() as temp:
                f=Path(temp)/'job'
                with self.assertRaises(InterruptedError):
                    continue_head(self.rt,method,tensors,initial,source,f,ident,cfg,'cpu',NullProgress(51),0,1,lambda *a:None)
                events=[]
                continue_head(self.rt,method,tensors,initial,source,f,ident,cfg,'cpu',NullProgress(),0,1,
                              lambda budget,*_:events.append(budget))
                ck=self.rt.load_torch(f/'latest.pt')
                self.assertEqual(events,[50,52,53])
                for key,value in direct.state_dict().items():torch.testing.assert_close(value,ck['state'][key],atol=0,rtol=0)

    def test_interruption_after_scheduled_evaluation_recovers_checkpoint(self):
        method='bindisc_mlp36';initial,tensors,source,direct,opt=self.fixture(method)
        for epoch in (51,52,53):self.direct_step(method,direct,opt,tensors,None,epoch)
        cfg=dict(batch_size=6,budgets=[50,52,53],target_epoch=53)
        ident=dict(teacher_seed=2027,fold='fold1',method=method)
        with tempfile.TemporaryDirectory() as temp:
            def fail(budget,*_):
                if budget==52:raise InterruptedError('evaluation interrupted after checkpoint52 saved')
            f=Path(temp)/'job'
            with self.assertRaises(InterruptedError):
                continue_head(self.rt,method,tensors,initial,source,f,ident,cfg,'cpu',NullProgress(),0,1,fail)
            events=[]
            continue_head(self.rt,method,tensors,initial,source,f,ident,cfg,'cpu',NullProgress(),0,1,
                          lambda budget,*_:events.append(budget))
            ck=self.rt.load_torch(f/'latest.pt');self.assertEqual(events,[50,52,53])
            for key,value in direct.state_dict().items():torch.testing.assert_close(value,ck['state'][key],atol=0,rtol=0)

    def test_identity_mismatch_refuses_resume(self):
        method='bindisc_bce';initial,tensors,source,*_=self.fixture(method)
        cfg=dict(batch_size=6,budgets=[50,51],target_epoch=51)
        ident=dict(teacher_seed=2027,fold='fold1',method=method)
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'job'
            continue_head(self.rt,method,tensors,initial,source,f,ident,cfg,'cpu',NullProgress(),0,1,lambda *a:None)
            with self.assertRaises(RuntimeError):
                continue_head(self.rt,method,tensors,initial,source,f,{**ident,'fold':'fold2'},cfg,'cpu',NullProgress(),0,1,lambda *a:None)

    def test_reset_optimizer_refused(self):
        method='bindisc_bce';initial,_,source,*_=self.fixture(method)
        m=make_model(self.rt,method,initial,'cpu')
        source['optimizer']['state']={}
        with self.assertRaises(RuntimeError):restore_optimizer(m,source,'cpu')

    def test_shifted_expected_sample_stream_refused(self):
        method='bindisc_bce';initial,tensors,source,*_=self.fixture(method)
        cfg=dict(batch_size=6,budgets=[50,51],target_epoch=51)
        ident=dict(teacher_seed=2027,fold='fold1',method=method)
        fake={51:dict(id_order_sha256='wrong',aux_order_sha256='wrong')}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeError):
                continue_head(self.rt,method,tensors,initial,source,Path(temp),ident,cfg,'cpu',NullProgress(),0,1,lambda *a:None,fake)

    def test_epoch51_uses_global_stream50_not_zero(self):
        names=np.array(['a','b']*10)
        ids,aux,_=stream_for(self.rt,20,names,51,8)
        reference=self.rt.paired_orders(20,names,50,8,3407)
        np.testing.assert_array_equal(ids,reference[0]);np.testing.assert_array_equal(aux,reference[1])
        old=self.rt.paired_orders(20,names,0,8,3407)
        self.assertFalse(np.array_equal(ids,old[0]))


class MatrixTests(unittest.TestCase):
    def test_fixed_matrix_and_scope(self):
        c=configuration('full')
        self.assertEqual(c['continuations'],50);self.assertEqual(c['new_training_epochs'],2500)
        self.assertEqual(c['rows'],240);self.assertEqual(c['budgets'],[50,75,100])
        self.assertEqual(configuration('smoke')['rows'],48)
        self.assertEqual(sum(len(scores_for(m)) for m in METHODS),8)
        self.assertNotIn('imood_logit_adjust_l100',METHODS)

    def test_missing_duplicate_or_extra_budget_rejected(self):
        with self.assertRaises(RuntimeError):validate_matrix([],'full')
        rows=[dict(teacher_seed=s,fold=f,method=m,score=k,budget=b)
              for s in (2027,3407) for f in [f'fold{i}' for i in range(1,6)]
              for m in METHODS for k in scores_for(m) for b in (50,75,100)]
        validate_matrix(rows,'full')
        with self.assertRaises(RuntimeError):validate_matrix(rows+[rows[0]],'full')
        rows[0]['budget']=60
        with self.assertRaises(RuntimeError):validate_matrix(rows,'full')

    def test_component_trends_support_legacy_main_history(self):
        h=[dict(epoch=i,id_loss=1/i,aux_loss=2/i,loss=3/i) for i in range(1,51)]
        rows=component_trends(2027,'fold1','sum_ovr',h)
        self.assertEqual(len(rows),3)
        self.assertTrue(all(r['relative_change_percent']<0 for r in rows))

    def test_no_formal_evaluation_command(self):
        source=(Path(__file__).parent/'budget_run.py').read_text()
        self.assertNotIn('--allow-final-test',source)
        self.assertNotIn('final_evaluation_v1/',source)


if __name__=='__main__':unittest.main()
