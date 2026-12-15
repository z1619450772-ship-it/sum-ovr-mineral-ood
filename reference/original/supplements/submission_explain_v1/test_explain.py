"""Independent metric/tie/cluster checks for research statistics and case rules."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import run_explain  # Import the real orchestration/plotting path before handoff.
from sklearn.metrics import roc_auc_score,f1_score
from analysis import (wilson,outcome,choose_cases,weighted_auc,FixedMetrics,
                      group_partitions,paired_bootstrap,convergence)


class ExplainTests(unittest.TestCase):
    def test_new_export_directory(self):
        with tempfile.TemporaryDirectory(prefix='p3_export_test_') as tmp:
            path=Path(tmp)/'tables'/'risk.csv'
            run_explain.write_csv(path,[dict(n=1,error=None)])
            self.assertEqual(run_explain.read_csv(path),[dict(n='1',error='')])

    def test_pinned_dataset_symlink_and_escape(self):
        from p3_inputs import resolve_case_path
        with tempfile.TemporaryDirectory(prefix='p3_symlink_test_') as tmp:
            root=Path(tmp);images=root/'images';images.mkdir()
            (images/'a.jpg').write_bytes(b'fixture')
            ds=root/'dataset';(ds/'ID').mkdir(parents=True)
            (ds/'ID'/'a').symlink_to(images,target_is_directory=True)
            row=dict(role='calibration_id',label='a',relative_path='ID/a/a.jpg')
            dirs={'ID/a':str(images)}
            self.assertEqual(resolve_case_path(ds,row,dirs),images/'a.jpg')
            (root/'outside.jpg').write_bytes(b'fixture2')
            (images/'escape.jpg').symlink_to(root/'outside.jpg')
            with self.assertRaises(RuntimeError):resolve_case_path(ds,{**row,'relative_path':'ID/a/escape.jpg'},dirs)
            with self.assertRaises(ValueError):resolve_case_path(ds,{**row,'role':'test_id'},dirs)

    def test_wilson_boundaries(self):
        lo,hi=wilson(0,10);self.assertAlmostEqual(lo,0.);self.assertGreater(hi,0)
        lo,hi=wilson(10,10);self.assertLess(lo,1.);self.assertAlmostEqual(hi,1.)
        with self.assertRaises(ValueError):wilson(2,1)

    def test_weighted_auc_exact_ties(self):
        s=np.array([0,1,1,2,2,3],float);y=np.array([0,1,0,1,0,1]);w=np.array([1,2,0,3,2,1],float)
        self.assertAlmostEqual(weighted_auc(s,y,w),roc_auc_score(y,s,sample_weight=w),places=14)
        self.assertEqual(weighted_auc(np.zeros(6),y,w),.5)

    def fixture(self):
        scores=dict(dev_id=np.array([0,1,1,2,2,3],float),dev_ood=np.array([0,1,2,2],float))
        pred=dict(dev_id=np.array([0,1,0,0,2,2]),dev_ood=np.array([0,1,1,2]))
        labels=np.array([0,1,2,0,1,2]);names=np.array(['u','u','v','v'])
        return scores,pred,labels,names

    def test_weighted_task_metrics(self):
        scores,pred,y,names=self.fixture();cut=1.5
        metric=FixedMetrics(scores,pred,y,names,cut,3)
        w=np.array([1,2,1,3,2,1,2,1,1,3],float)
        got=metric.evaluate(w)
        yy=np.r_[y,np.full(4,3)];pp=np.where(np.r_[scores['dev_id'],scores['dev_ood']]>=cut,np.r_[pred['dev_id'],pred['dev_ood']],3)
        self.assertAlmostEqual(got[2],f1_score(yy,pp,labels=np.arange(4),average='macro',sample_weight=w,zero_division=0))
        expected_auc=np.mean([roc_auc_score(np.r_[np.ones(6),np.zeros((names==c).sum())],
            np.r_[scores['dev_id'],scores['dev_ood'][names==c]],sample_weight=np.r_[w[:6],w[6:][names==c]]) for c in ('u','v')])
        self.assertAlmostEqual(got[1],expected_auc)
        with self.assertRaises(ValueError):metric.evaluate(-w)

    def test_group_units_not_images(self):
        p=group_partitions(np.array(['a','a','a']),np.array(['u','u']),np.array(['x','x','y']),np.array(['x','x']))
        self.assertEqual(p[0][2],2);self.assertEqual(p[1][2],1)
        self.assertEqual(p[0][1][0],p[0][1][1])
        self.assertEqual(p[1][0][0],3)

    def test_case_order_diversity_and_no_fill(self):
        rows=[dict(outcome_group='OOD_accepted',label='a' if i<8 else 'b',path=f'Train_OOD/{i}.jpg') for i in range(10)]
        a=choose_cases(rows,3);b=choose_cases(rows[::-1],3)
        self.assertEqual(a,b);self.assertEqual(len(a),3);self.assertEqual(len({r['label'] for r in a[:2]}),2)
        self.assertEqual(choose_cases([],3),[])

    def test_calibration_excluded_from_case_groups(self):
        with self.assertRaises(ValueError):outcome('dev_threshold',True,True)
        self.assertEqual(outcome('dev_id',True,False),'ID_correct_rejected')
        self.assertEqual(outcome('dev_ood',None,True),'OOD_accepted')

    def test_paired_identical_detector_zero_interval(self):
        scores,pred,y,names=self.fixture()
        fixed=FixedMetrics(scores,pred,y,names,1.5,3).evaluate(np.ones(10))
        item=dict(scores=scores,pred=pred,metrics=dict(threshold=1.5,macro_far=fixed[0],macro_auroc=fixed[1],macro_f1_k1=fixed[2]))
        arrays=dict(dev_id=dict(labels=y,names=np.array(['a','b','c','a','b','c']),paths=np.array([str(i) for i in range(6)])),dev_ood=dict(names=names,paths=np.array([str(i) for i in range(4)])))
        rows=dict(dev_id=[dict(source_group=str(i)) for i in range(6)],dev_ood=[dict(source_group=str(i)) for i in range(4)])
        ci=paired_bootstrap(dict(equal_uniform=item,reference=item),arrays,rows,['a','b','c'],100,1)
        self.assertTrue(all(r['delta_candidate_minus_reference']==r['ci95_lower']==r['ci95_upper']==0 for r in ci))

    def test_convergence_is_diagnostic_not_guarantee(self):
        h=[dict(epoch=i,optimizer_steps=i*355,loss=30-i,id_loss=10-i*.2,aux_loss=20-i*.8) for i in range(1,26)]
        c=convergence(h)
        self.assertGreater(c['id_loss_relative_drop_percent'],0)
        self.assertFalse(c['fully_converged_claim'])


if __name__=='__main__':unittest.main()
