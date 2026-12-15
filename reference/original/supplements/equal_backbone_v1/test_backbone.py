from pathlib import Path
from types import SimpleNamespace
import inspect
import tempfile
import unittest
import numpy as np
import torch
from seed_inputs import assert_distinct_teachers,tensor_digest
from compact_cache import compact_equal,evidence_indices,validate_shard,select_indices
from id_diagnostics import calibration_stability
from run_backbone import decision_for,HeadProgress
from xmix_method import mix
from common import save_npz,load_npz


class BackboneTests(unittest.TestCase):
    def test_real_seed_change_is_required(self):
        def ck(seed,v,oe=0):
            return dict(config=dict(seed=seed,oe_epochs=oe),classes=['a'],
                backbone_trainable={'w':torch.tensor([v])},teacher_head={'w':torch.tensor([v+1])})
        a,b=ck(2027,2.),ck(3407,1.)
        audit=assert_distinct_teachers(a,b)
        self.assertNotEqual(audit['backbone_trainable']['new'],audit['backbone_trainable']['old'])
        with self.assertRaises(RuntimeError):assert_distinct_teachers(ck(2027,1.),b)
        with self.assertRaises(RuntimeError):assert_distinct_teachers(ck(2027,2.,oe=1),b)
        with self.assertRaises(RuntimeError):assert_distinct_teachers(ck(3407,2.),b)

    def test_tensor_digest_is_order_stable_and_sensitive(self):
        a={'x':torch.ones(2),'y':torch.zeros(1)}
        self.assertEqual(tensor_digest(a),tensor_digest(dict(reversed(list(a.items())))))
        self.assertNotEqual(tensor_digest(a),tensor_digest({**a,'y':torch.ones(1)}))

    def test_streamed_equal_matches_existing_full_cache_rule_exactly(self):
        rng=np.random.default_rng(16)
        u=rng.normal(size=(39,12,768)).astype(np.float32)
        u/=np.linalg.norm(u,axis=2,keepdims=True)
        norm=rng.uniform(1,30,size=39).astype(np.float32)
        whole=mix(u,np.ones(12)/12,norm)
        compact=np.concatenate([compact_equal(u[i:i+7],norm[i:i+7]) for i in range(0,len(u),7)])
        np.testing.assert_array_equal(whole,compact)

    def test_sparse_selection_uses_paths_not_scores(self):
        rows=[dict(label=c,source_group=str(i),relative_path=f'Train_OOD/{c}/{i}.jpg') for c in ('a','b') for i in range(20)]
        a={rows[i]['relative_path'] for i in evidence_indices(rows,'train_aux')}
        rev=rows[::-1];b={rev[i]['relative_path'] for i in evidence_indices(rev,'train_aux')}
        self.assertEqual(a,b);self.assertEqual(len(a),16)
        with self.assertRaises(ValueError):evidence_indices(rows,'test_id')

    def test_compact_shard_roundtrip_and_byte_hash_guard(self):
        rng=np.random.default_rng(17);u=rng.normal(size=(2,12,768)).astype(np.float32)
        u/=np.linalg.norm(u,axis=2,keepdims=True);norm=np.array([4.,5.],dtype=np.float32)
        rows=[dict(relative_path=f'ID/a/{i}.jpg') for i in range(2)]
        hashes=np.array(['a'*64,'b'*64])
        q=dict(equal=compact_equal(u,norm),last=np.empty((0,768),np.float32),
            paths=np.array([r['relative_path'] for r in rows]),image_sha256=hashes,
            evidence_indices=np.array([0,1]),unit=u,norm=norm)
        with tempfile.TemporaryDirectory(prefix='compact_seed_test_',dir='/tmp') as tmp:
            p=Path(tmp)/'q.npz';save_npz(p,q);loaded=load_npz(p)
            validate_shard(loaded,rows,hashes,'train_id')
            with self.assertRaises(RuntimeError):validate_shard(loaded,rows,hashes[::-1],'train_id')
            bad={**loaded,'equal':loaded['equal']+1}
            with self.assertRaises(RuntimeError):validate_shard(bad,rows,hashes,'train_id')
            with self.assertRaises(ValueError):validate_shard(loaded,rows,hashes,'test_id')

    def test_calibration_bootstrap_identity_and_shift_invariance(self):
        fit=np.linspace(.1,.9,30);ev=np.linspace(.12,.95,24);labels=np.arange(24)%3
        groups=np.array([str(i//2) for i in range(30)])
        got=calibration_stability(fit,fit+3,groups,ev,ev+3,labels,labels,[0],repeats=100)
        for key in ('id_acceptance_delta','tail_macro_acceptance_delta','id_micro_correct_accepted_delta'):
            self.assertEqual(got['statistics'][key]['observed'],0.)
            self.assertEqual(got['statistics'][key]['descriptive_interval95'],[0.,0.])
        self.assertFalse(got['ood_used']);self.assertFalse(got['threshold_modified'])
        self.assertNotIn('ood',str(inspect.signature(calibration_stability)))
        again=calibration_stability(fit,fit+3,groups,ev,ev+3,labels,labels,[0],repeats=100)
        self.assertEqual(got,again)

    def test_bootstrap_missing_tail_rejected(self):
        with self.assertRaises(ValueError):
            calibration_stability(np.ones(3),np.ones(3),np.arange(3),np.ones(3),np.ones(3),
                np.zeros(3),np.zeros(3),[1],repeats=100)

    def test_partial_smoke_and_coverage_failure_never_promote(self):
        gate=dict(separation={'passed':True},operating_point={'passed':True})
        self.assertFalse(decision_for({'fold1':gate},False)['independent_backbone_gain_replicated'])
        all_gates={f'fold{i}':dict(**gate) for i in range(1,4)}
        self.assertFalse(decision_for(all_gates,True)['independent_backbone_gain_replicated'])
        all_gates['fold3']['operating_point']={'passed':False}
        d=decision_for(all_gates,False)
        self.assertTrue(d['independent_backbone_gain_replicated'])
        self.assertFalse(d['new_seed_operating_checks_passed']);self.assertFalse(d['final_method_confirmed'])
        self.assertTrue(d['historical_gate_still_failed'])

    def test_progress_uses_six_heads_not_old_eight(self):
        class Sink:
            def update(self,stage,**fields):self.fields=fields
        sink=Sink();p=HeadProgress(sink,25)
        p.update('head_epoch',completed_epochs=150,total_epochs=200,percent=75.,seconds=2.)
        self.assertEqual(sink.fields['total_epochs'],150)
        self.assertEqual(sink.fields['percent'],100.)
        self.assertEqual(sink.fields['training_eta_seconds'],0.)
        self.assertEqual(sink.fields['teacher_seed'],2027)


if __name__=='__main__':unittest.main()
