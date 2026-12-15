"""Synthetic tests: matrix, reference routes, math, pairing and exports."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import copy
import io
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F

from matched_spec import (ARMS, MAIN, BY_NAME, METRICS, BUDGET, SEEDS, FOLDS, EXPECTED_PAIRS,
    configuration, reference, active_arms, validate_rows, guard_data, validate_checkpoint,
    id_stream_parity, load_reference_pack, digest, sha, verify_output, inside)
from matched_runner import component_effects, render, assert_role_alignment
from weight_runtime import runtime
from weight_runner import train_head
from weight_method import loss_parts


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.rt=runtime()

    def rows(self,mode):
        cfg=configuration(mode)
        return [dict(teacher_seed=s,head_seed=3407,fold=f,
            fold_scope='historical_three' if f in ('fold1','fold2','fold3') else 'added_unknown_coverage',
            method=a.name,score=k,**{m:.5 for m in METRICS})
            for s in cfg['seeds'] for f in cfg['folds'] for a in active_arms(s,f,mode) for k in a.scores]

    def test_fixed_matrix(self):
        for mode,counts in [('full',(28,42,80)),('replay',(0,42,48)),('smoke',(6,8,16))]:
            cfg=configuration(mode)
            self.assertEqual(tuple(cfg[k] for k in ('new_heads','replay_conditions','rows')),counts)
            validate_rows(self.rows(mode),mode)
        with self.assertRaises(ValueError):configuration('test')

    def test_missing_duplicate_and_forbidden_cells(self):
        rows=self.rows('full')
        for bad in (rows[:-1],rows+rows[:1],[{**rows[0],'fold':'test_ood'},*rows[1:]]):
            with self.assertRaises(RuntimeError):validate_rows(bad,'full')

    def test_exact_missing_training_set(self):
        self.assertIsNone(reference(2027,'fold1',BY_NAME['equal_uniform_only_uni100']))
        self.assertIsNone(reference(2027,'fold5',BY_NAME['last_sum']))
        self.assertIsNone(reference(2027,'fold5',BY_NAME['equal_oe_uni100']))
        self.assertIsNotNone(reference(2027,'fold1',BY_NAME['equal_oe_uni100']))
        self.assertEqual(sum(reference(s,f,a) is None for s in SEEDS for f in FOLDS for a in ARMS),28)

    def test_legacy_score_path_and_idonly_transfer(self):
        for fold in FOLDS:
            ref=reference(2027,fold,BY_NAME['equal_idonly'])
            self.assertEqual(ref['source_fold'],'fold1' if fold in ('fold4','fold5') else fold)
            self.assertEqual(ref['idonly_transfer'],fold in ('fold4','fold5'))
            self.assertIn('epoch_50/dev_scores.npz',str(ref['packed']))
        self.assertEqual(reference(2027,'fold4',MAIN)['source_fold'],'fold4')
        with self.assertRaises(ValueError):reference(2027,'fold6',MAIN)

    def test_all_losses_and_gradients(self):
        g=torch.Generator().manual_seed(878)
        zi=torch.randn(11,36,generator=g,dtype=torch.float64,requires_grad=True)
        za=torch.randn(9,36,generator=g,dtype=torch.float64,requires_grad=True)
        y=torch.arange(11);w=torch.linspace(.5,2.,36,dtype=torch.float64)
        for arm in ARMS:
            li,la,_=loss_parts(zi,y,za,w,arm)
            expected=arm.absolute*F.softplus(za).sum(1).mean()+arm.uniform*(torch.logsumexp(za,1)-za.mean(1)).mean()
            torch.testing.assert_close(la,expected,atol=1e-12,rtol=1e-12)
            grad=torch.autograd.grad(la,za,retain_graph=True)[0]
            analytic=(arm.absolute*za.sigmoid()+arm.uniform*(za.softmax(1)-1/36))/len(za)
            torch.testing.assert_close(grad,analytic,atol=1e-12,rtol=1e-12)
            expected_id=F.cross_entropy(zi,y,weight=w) if arm.family=='oe' else self.rt.ovr_id_loss(zi,y,w)
            torch.testing.assert_close(li,expected_id)

    def test_idonly_aux_gradient_is_zero(self):
        zi=torch.randn(6,36,requires_grad=True);za=torch.randn(5,36,requires_grad=True)
        _,la,_=loss_parts(zi,torch.arange(6),za,torch.ones(36),BY_NAME['equal_idonly'])
        grad=torch.autograd.grad(la,za,allow_unused=True)[0] if la.requires_grad else None
        self.assertTrue(grad is None or torch.count_nonzero(grad)==0)

    def test_data_roles_and_full_label_coverage(self):
        for fold in FOLDS:
            data=dict(train_id=dict(names=[f'id{i}' for i in range(36)]),train_aux=dict(names=[f'aux{i}' for i in range(8)]))
            ev=dict(dev_threshold={},dev_id={},dev_ood=dict(names=EXPECTED_PAIRS[int(fold[-1])-1]))
            guard_data(data,ev,fold)
            with self.assertRaises(RuntimeError):guard_data(data,{**ev,'test_id':{}},fold)
            with self.assertRaises(RuntimeError):guard_data(data,{**ev,'dev_ood':data['train_aux']},fold)

    def test_idonly_stream_checks_id_but_not_unused_aux(self):
        h=[dict(epoch=i,id_order_sha256=str(i),aux_order_sha256='a',optimizer_steps=i*5) for i in range(1,51)]
        b=[{**r,'aux_order_sha256':'different_unused_aux'} for r in h]
        id_stream_parity(h,b)
        b[0]['id_order_sha256']='bad'
        with self.assertRaises(RuntimeError):id_stream_parity(h,b)

    def test_legacy_and_modern_role_alignment(self):
        roles=('dev_threshold','dev_id','dev_ood')
        arrays={r:dict(paths=np.array([r+'/a']),names=np.array(['a']),labels=np.array([0])) for r in roles}
        pred={r:np.array([0]) for r in roles}
        old={r+'_'+k:a[k] for r,a in arrays.items() for k in ('paths','names')}
        assert_role_alignment(arrays,pred,old)
        modern={**old,**{r+'_labels':a['labels'] for r,a in arrays.items()},**{r+'_prediction':p for r,p in pred.items()}}
        assert_role_alignment(arrays,pred,modern)
        bad={**old,'dev_ood_paths':np.array(['different_ood/a'])}
        assert_role_alignment(arrays,pred,bad,True)
        with self.assertRaises(RuntimeError):assert_role_alignment(arrays,pred,bad)

    def test_legacy_npz_without_sidecar_uses_pinned_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'legacy.npz'
            np.savez_compressed(p,paths=np.array(['a']),scores=np.array([.5]))
            expected=sha(p)
            packed=load_reference_pack(p,expected)
            self.assertEqual(packed['paths'][0],'a')
            self.assertFalse(p.with_suffix('.sha256').exists())
            with self.assertRaises(RuntimeError):load_reference_pack(p,'0'*64)
            np.savez_compressed(p,paths=np.array(['changed']),scores=np.array([.2]))
            with self.assertRaises(RuntimeError):load_reference_pack(p,expected)

    def test_checkpoint_identity_route_and_weight(self):
        ref=reference(2027,'fold4',MAIN)
        ident=dict(run_hash='parent',teacher_seed=2027,head_seed=3407,fold='fold4',batch_size=256,
            method=ref['source_method'],family='ovr',absolute_weight=.2,uniform_weight=1.,epochs=50,
            initial_sha256='init',feature_route='equal')
        ck=dict(identity=ident,epoch=50,history=[dict(epoch=i) for i in range(1,51)])
        with patch('matched_spec.read_json',return_value={}),patch('matched_spec.digest',return_value='parent'):
            validate_checkpoint(ck,ref,MAIN,2027,'init')
            bad=copy.deepcopy(ck);bad['identity']['uniform_weight']=.5
            with self.assertRaises(RuntimeError):validate_checkpoint(bad,ref,MAIN,2027,'init')
            bad=copy.deepcopy(ck);bad['identity']['feature_route']='last'
            with self.assertRaises(RuntimeError):validate_checkpoint(bad,ref,MAIN,2027,'init')

    def test_paired_components_and_interaction(self):
        values={MAIN.name:.1,'equal_sum':.3,'equal_uniform_only_uni100':.7,'equal_idonly':.8,
                'last_complete_uni100':.4,'last_sum':.5}
        rows=[dict(teacher_seed=2027,fold='fold1',method=m,score='ovr',**{k:v for k in METRICS}) for m,v in values.items()]
        eff,inter=component_effects(rows)
        self.assertEqual(len(eff),6)
        self.assertAlmostEqual(inter[0]['macro_far_difference_of_differences'],-.1)

    def test_resume_is_exact_for_new_last_head(self):
        torch.manual_seed(917);g=torch.Generator().manual_seed(812)
        initial=self.rt.LinearHead(768,36).state_dict()
        tensors=(torch.randn(40,768,generator=g),torch.arange(40)%36,
                 torch.randn(20,768,generator=g),torch.ones(36),np.array(['a']*10+['b']*10))
        args=SimpleNamespace(device='cpu',epochs=3,batch_size=16)
        identity=dict(run_hash='synthetic',teacher_seed=2027,fold='fold4',route='last')
        class Progress:
            def update(self,*a,**k):pass
        class Interrupted(Progress):
            def update(self,stage,**k):
                if stage=='training_epoch' and k['epoch']==1:raise KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            p=Path(tmp);arm=BY_NAME['last_complete_uni100']
            full,h=train_head(self.rt,arm,tensors,initial,p/'full',identity,None,args,Progress(),0,1)
            with self.assertRaises(KeyboardInterrupt):train_head(self.rt,arm,tensors,initial,p/'resume',identity,h,args,Interrupted(),0,1)
            got,hh=train_head(self.rt,arm,tensors,initial,p/'resume',identity,h,args,Progress(),0,1)
            self.assertEqual(len(hh),3)
            self.assertTrue(all(torch.equal(full.state_dict()[k],got.state_dict()[k]) for k in full.state_dict()))

    def test_full_and_replay_render(self):
        for mode in ('full','replay'):
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp);render(self.rt,p,self.rows(mode),[],[],[],mode)
                self.assertTrue((p/'summary_by_scope.csv').exists())
                self.assertTrue((p/'REPORT.md').exists())
                self.assertEqual((p/'representation_loss_interaction.csv').exists(),mode=='full')

    def test_artifact_lock_excludes_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol=dict(mode='smoke',source_hashes={},reference_hashes={},final_test_read=False,v24_read=False,backbone_trained=False)
            p=Path(tmp)/('smoke_'+digest(protocol)[:16]);p.mkdir()
            self.rt.write_json(p/'protocol.json',protocol);self.rt.write_csv(p/'summary.csv',self.rows('smoke'))
            self.rt.write_json(p/'COMPLETE.json',dict(new_heads=6,rows=16,protocol_sha256=sha(p/'protocol.json'),artifacts={'summary.csv':sha(p/'summary.csv')}))
            verify_output(p);self.rt.write_json(p/'progress.json',dict(status='display'));verify_output(p)
            self.rt.write_csv(p/'summary.csv',self.rows('smoke')[:-1])
            with self.assertRaises(RuntimeError):verify_output(p)

    def test_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in ('../escape','/tmp/escape'):
                with self.assertRaises(ValueError):inside(tmp,s)


if __name__=='__main__':unittest.main()
