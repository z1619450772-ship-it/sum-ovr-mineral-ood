"""Synthetic checks: no formal score/feature contents are read by these tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from append_spec import (ARMS,METHODS,METRICS,SCENARIOS,configuration,method_name,guard_train,validate_new_rows)
from append_data import AccessGate,FormalArchive,require_hash
from append_report import aggregate,normalized_old_rows,wilson
from run_append import access_record,cuts_for,check_pack


class FakeRT:
    @staticmethod
    def freeze_json(path,value):
        if Path(path).exists() and json.loads(Path(path).read_text())!=value:raise RuntimeError('changed')
        Path(path).write_text(json.dumps(value))


def sealed(explicit=True,technical=False,test=True):
    g=AccessGate(explicit=explicit,technical=technical);g.seal_models('a'*64)
    if test:g.seal_thresholds('b'*64);g.seal_test_access('c'*64)
    return g


def rows(smoke=False):
    return [dict(teacher_seed=s,method=method_name(a.name,k),scenario=q)
        for s in configuration(smoke)['seeds'] for a in ARMS for k in a.scores for q in SCENARIOS]


def training_data():
    result={}
    for role,n,prefix in (('train_id',36,'ID/'),('train_aux',10,'Train_OOD/')):
        result[role]=dict(features=np.zeros((n,768),np.float32),
            names=np.array([role+str(i) for i in range(n)]),labels=np.arange(n),
            paths=np.array([prefix+str(i)+'/x.jpg' for i in range(n)]))
    return result


class GateTests(unittest.TestCase):
    def test_no_flag(self):
        with self.assertRaises(RuntimeError):sealed(False).require_formal_role('threshold_id')
    def test_smoke_forbids_every_formal_role(self):
        for role in ('threshold_id','test_id','ood_test'):
            with self.assertRaises(RuntimeError):sealed(True,True).require_formal_role(role)
    def test_model_before_threshold(self):
        with self.assertRaises(RuntimeError):AccessGate(True).seal_thresholds('b'*64)
    def test_model_before_calibration(self):
        with self.assertRaises(RuntimeError):AccessGate(True).require_formal_role('threshold_id')
    def test_no_test_before_threshold(self):
        with self.assertRaises(RuntimeError):sealed(test=False).require_formal_role('ood_test')
    def test_no_test_before_consumption(self):
        g=sealed(test=False);g.seal_thresholds('b'*64)
        with self.assertRaises(RuntimeError):g.require_formal_role('test_id')
    def test_consumption_after_threshold(self):
        with self.assertRaises(RuntimeError):sealed(test=False).seal_test_access('c'*64)
    def test_valid_sequence(self):
        for role in ('threshold_id','test_id','ood_test'):sealed().require_formal_role(role)
    def test_role_allowlist(self):
        with self.assertRaises(RuntimeError):sealed().require_formal_role('ood_v24')
    def test_hash_reject(self):
        for h in ('','ready','A'*64,'1'*63,None):
            with self.assertRaises(RuntimeError):require_hash(h)
    def test_gate_before_any_formal_hash_io(self):
        archive=object.__new__(FormalArchive)
        with patch('append_data.sha',side_effect=AssertionError('must not read')):
            with self.assertRaises(RuntimeError):archive.read_artifact('any.npz',AccessGate(),'ood_test')
    def test_record_resume_and_changed_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'access.json';access_record(FakeRT,p,{'identity':1})
            access_record(FakeRT,p,{'identity':1})
            with self.assertRaises(RuntimeError):access_record(FakeRT,p,{'identity':2})
            self.assertEqual(json.loads(p.read_text()),{'identity':1})


class MatrixTests(unittest.TestCase):
    def test_fixed_counts(self):
        c=configuration();self.assertEqual((c['new_heads'],c['new_score_rows'],c['combined_rows']),(8,42,156))
    def test_smoke_counts(self):
        c=configuration(True);self.assertEqual((c['new_heads'],c['epochs'],c['combined_rows']),(4,2,21))
    def test_full_matrix(self):validate_new_rows(rows())
    def test_smoke_matrix(self):validate_new_rows(rows(True),True)
    def test_missing_condition(self):
        with self.assertRaises(RuntimeError):validate_new_rows(rows()[:-1])
    def test_duplicate_condition(self):
        r=rows();r[-1]=r[0]
        with self.assertRaises(RuntimeError):validate_new_rows(r)
    def test_bad_score(self):
        with self.assertRaises(ValueError):method_name(METHODS[0],'msp')
    def test_seven_unique_scores(self):
        self.assertEqual(len({method_name(a.name,k) for a in ARMS for k in a.scores}),7)
    def test_no_37_class_softmax_arm(self):
        self.assertEqual({a.family for a in ARMS},{'energy','binary','imood'})
        self.assertEqual([a.coefficient for a in ARMS],[.5,.5,.1,.5])


class DataTests(unittest.TestCase):
    def test_development_only_synthetic_train(self):guard_train(training_data(),False)
    def test_full_counts_not_synthetic(self):
        with self.assertRaises(RuntimeError):guard_train(training_data())
    def test_no_formal_training_role(self):
        a=training_data();a['test_id']=a['train_id']
        with self.assertRaises(RuntimeError):guard_train(a,False)
    def test_wrong_dtype(self):
        a=training_data();a['train_id']['features']=a['train_id']['features'].astype(np.float64)
        with self.assertRaises(RuntimeError):guard_train(a,False)
    def test_nonfinite(self):
        a=training_data();a['train_id']['features'][0,0]=np.nan
        with self.assertRaises(RuntimeError):guard_train(a,False)
    def test_aux_eight_not_allowed_here(self):
        a=training_data();a['train_aux']={k:v[:8] for k,v in a['train_aux'].items()}
        with self.assertRaises(RuntimeError):guard_train(a,False)
    def test_aux_ID_overlap(self):
        a=training_data();a['train_aux']['names'][0]='train_id0'
        with self.assertRaises(RuntimeError):guard_train(a,False)
    def test_wrong_path_role(self):
        a=training_data();a['train_aux']['paths'][0]='Test_OOD/x.jpg'
        with self.assertRaises(RuntimeError):guard_train(a,False)
    def test_threshold_uses_ID_scores_only(self):
        q={'paths':np.array(['ID/a','ID/b','ID/c'])}
        q.update({method_name(a.name,k):np.array([0.,1.,2.]) for a in ARMS for k in a.scores})
        c=cuts_for(q,np.array([True,False,True]))
        for v in c.values():self.assertAlmostEqual(v['original_ID95'],.1)
    def test_pack_bad_prediction(self):
        a=dict(paths=np.array(['p']),names=np.array(['a']),labels=np.array([0]))
        q=dict(**a,prediction=np.array([36]),**{method_name(a.name,k):np.array([.1]) for a in ARMS for k in a.scores})
        with self.assertRaises(RuntimeError):check_pack(q,a)


class StatisticsTests(unittest.TestCase):
    def test_wilson_edge(self):
        lo,hi=wilson(0,20);self.assertAlmostEqual(lo,0);self.assertGreater(hi,0)
    def test_wilson_small_samples_wider(self):
        a=wilson(5,10);b=wilson(50,100);self.assertGreater(a[1]-a[0],b[1]-b[0])
    def test_missing_metric_preserved(self):
        q=dict(teacher_seed='2026',method='domain',scenario='original',**{k:'' for k in METRICS})
        r=normalized_old_rows([q]);self.assertIsNone(r[0]['accepted_id_error'])
        self.assertIsNone(aggregate(r)[0]['macro_far_mean'])
    def test_two_seed_sd(self):
        rr=[dict(teacher_seed=s,method='a',scenario='original',comparison_group='g',**{k:v for k in METRICS})
            for s,v in ((2027,.1),(3407,.3))]
        a=aggregate(rr)[0];self.assertAlmostEqual(a['macro_far_mean'],.2)
        self.assertAlmostEqual(a['macro_far_sd'],np.sqrt(.02));self.assertEqual(a['teacher_seeds'],2)
    def test_duplicated_seed_not_independent(self):
        r=dict(teacher_seed=2027,method='a',scenario='original',comparison_group='g',**{k:.1 for k in METRICS})
        with self.assertRaises(RuntimeError):aggregate([r,r])


if __name__=='__main__':unittest.main()
