"""Synthetic correctness checks; never access a data cache or final test set."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np

from patt_fc import (balanced_masses,fit_attention,known_score,linear_logits,
                     promotion_gate,scale_attention)
from patt_inputs import PattInputs,safe_child,validate_pack
from run_patt import sample_evidence


def metric(far=.5):
    return dict(macro_far=far,macro_auroc=.9,macro_f1_k1=.6,id_acceptance=.94,
        accepted_id_error=.12,macro_far_at_id95_roc=.5,
        id_groups_macro={'tail':{'acceptance':.94}},per_ood={'a':{'far':far},'b':{'far':far}})


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.xi=np.array([[1.,-2.,3.],[-2.,1.,2.],[3.,1.,-1.]])
        self.y=np.array([0,0,1])
        self.xa=np.array([[1.,-3.,2.],[-1.,2.,-1.],[2.,1.,1.]])
        self.g=np.array(['a','b','b'])
        self.w=np.array([[1.,2.,-1.],[-2.,1.,3.]])
        self.b=np.array([10.,-2.])
        self.count=np.array([80.,20.])

    def fit(self,**kw):
        d=dict(id_features=self.xi,id_labels=self.y,aux_features=self.xa,aux_groups=self.g,
               weight=self.w,bias=self.b,prior_counts=self.count)
        d.update(kw)
        return fit_attention(**d)

    def test_manual_signed_attribution_and_bias(self):
        f=self.fit()
        pred=(self.xa@self.w.T+self.b).argmax(1)
        p=self.count/self.count.sum()
        im=np.array([.25,.25,.5]); am=np.array([.5,.25,.25])
        a=sum(self.xi[i]*self.w[y]*im[i]/p[y] for i,y in enumerate(self.y))
        b=sum(self.xa[i]*self.w[y]*am[i]/p[y] for i,y in enumerate(pred))
        np.testing.assert_allclose(f['raw'],a-b)
        np.testing.assert_array_equal(f['aux_prediction'],pred)
        self.assertTrue(np.any(pred!=(self.xa@self.w.T).argmax(1)))

    def test_balanced_mass(self):
        mass=balanced_masses(self.g)
        self.assertAlmostEqual(mass.sum(),1.)
        self.assertAlmostEqual(mass[self.g=='a'].sum(),.5)
        self.assertAlmostEqual(mass[self.g=='b'].sum(),.5)

    def test_exact_minmax(self):
        m,d=scale_attention(np.array([-3.,0.,3.]))
        np.testing.assert_array_equal(m,[0.,1.,2.]); self.assertFalse(d)

    def test_constant_identity_fallback(self):
        m,d=scale_attention(np.full(3,5.))
        np.testing.assert_array_equal(m,np.ones(3)); self.assertTrue(d)

    def test_chunk_and_permutation_invariance(self):
        a=self.fit(chunk=1)
        b=self.fit(id_features=self.xi[::-1],id_labels=self.y[::-1],
                   aux_features=self.xa[::-1],aux_groups=self.g[::-1],chunk=5)
        for key in ('raw','mask','id_term','aux_term'):
            np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-12)

    def test_balancing_duplicate_group_invariance(self):
        ix=np.array([0,0,1,2])
        a=self.fit(); b=self.fit(aux_features=self.xa[ix],aux_groups=self.g[ix])
        np.testing.assert_allclose(a['raw'],b['raw'])

    def test_no_mutation(self):
        orig=[a.copy() for a in (self.xi,self.xa,self.w,self.b)]
        self.fit()
        for a,b in zip(orig,(self.xi,self.xa,self.w,self.b)):
            np.testing.assert_array_equal(a,b)

    def test_identity_affine(self):
        np.testing.assert_array_equal(linear_logits(self.xi,self.w,self.b),
                                      linear_logits(self.xi,self.w,self.b,np.ones(3)))
        np.testing.assert_allclose(linear_logits(self.xi,self.w,self.b),self.xi@self.w.T+self.b)

    def test_sigmoid_max_order(self):
        s=known_score(np.array([[-2.,-1.],[-1.,0.],[1.,2.]]))
        self.assertTrue(np.all(np.diff(s)>0)); self.assertTrue(np.all((s>0)&(s<1)))

    def test_invalid_fit_inputs(self):
        for kw in (dict(prior_counts=[0,1]),dict(id_labels=np.array([0,0,0])),
                   dict(id_labels=self.y.astype(float)),dict(aux_features=np.ones((3,4))),
                   dict(chunk=0),dict(prior_counts=[np.nan,1])):
            with self.subTest(kw=kw),self.assertRaises(ValueError): self.fit(**kw)

    def test_invalid_masks(self):
        for m in ([0,0,3],[0,np.nan,1],[1,2]):
            with self.subTest(m=m),self.assertRaises(ValueError): linear_logits(self.xi,self.w,self.b,m)

    def test_nonfinite_rejected(self):
        x=self.xi.copy(); x[0,0]=np.nan
        with self.assertRaises(ValueError): self.fit(id_features=x)
        with self.assertRaises(ValueError): scale_attention([1,np.inf])

    def test_channel_explanation(self):
        from patt_fc import ROLES
        mask=np.array([.1,1.,2.])
        val=linear_logits(self.xi,self.w,self.b,mask)
        arrays={r:{'features':self.xi} for r in ROLES}
        rows={r:[dict(relative_path=str(i),label='c',bytes=1) for i in range(3)] for r in ROLES}
        z=linear_logits(self.xi,self.w,self.b)
        pack={f'{r}_{k}':v for r in ROLES for k,v in
              dict(logits=z,scores=known_score(z),prediction=np.zeros(3,dtype=int)).items()}
        evidence=sample_evidence(arrays,rows,pack,{r:known_score(val) for r in ROLES},
            {r:val for r in ROLES},mask,self.w,self.b,.5,.5,['a','b'])
        for e in evidence:
            self.assertEqual(e['teacher'],'a')
            self.assertAlmostEqual(e['same_expert_logit_delta'],
                                   e['same_expert_fc_logit']-e['same_expert_base_logit'])


class GateTests(unittest.TestCase):
    def test_positive_and_degenerate(self):
        self.assertTrue(promotion_gate(metric(),metric(.45),metric(),metric(.4))['passed'])
        self.assertFalse(promotion_gate(metric(),metric(.45),metric(),metric(.4),True)['passed'])

    def test_must_beat_uniform(self):
        self.assertFalse(promotion_gate(metric(),metric(.35),metric(),metric(.4))['passed'])

    def test_id_coverage_gain_not_penalized(self):
        c=metric(.4); c['id_acceptance']=.96
        self.assertTrue(promotion_gate(metric(),metric(),metric(),c)['passed'])
        c['id_acceptance']=.92
        self.assertFalse(promotion_gate(metric(),metric(),metric(),c)['passed'])

    def test_tail_and_accepted_error_guard(self):
        for key in ('tail','error','matched','one_ood'):
            c=metric(.4)
            if key=='tail': c['id_groups_macro']['tail']['acceptance']=.93
            if key=='error': c['accepted_id_error']=.13
            if key=='matched': c['macro_far_at_id95_roc']=.51
            if key=='one_ood': c['per_ood']['b']['far']=.6
            with self.subTest(key=key): self.assertFalse(promotion_gate(metric(),metric(),metric(),c)['passed'])

    def test_undefined_or_nonfinite_metric_fails_closed(self):
        for value in (None,np.nan,np.inf):
            c=metric(.4); c['accepted_id_error']=value
            with self.subTest(value=value):
                self.assertFalse(promotion_gate(metric(),metric(),metric(),c)['passed'])

    def test_sum_tail_floor(self):
        s=metric(); s['id_groups_macro']['tail']['acceptance']=.96
        self.assertFalse(promotion_gate(metric(),metric(),s,metric(.4))['passed'])


class BoundaryTests(unittest.TestCase):
    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in ('..','../secret','/etc/passwd','.'):
                with self.subTest(rel=rel),self.assertRaises(ValueError): safe_child(Path(d),rel)
            self.assertEqual(safe_child(d,'fold1/metrics.json'),Path(d)/'fold1/metrics.json')

    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'escape').symlink_to('/etc')
            with self.assertRaises(ValueError): safe_child(d,'escape/passwd')

    def test_parent_access_allowlist(self):
        obj=PattInputs.__new__(PattInputs); obj.source=Path('/tmp/patt-test-not-created')
        for args in [('fold3','sum','latest.pt'),('fold1','sum','test_id.npz'),('fold1','other','metrics.json')]:
            with self.subTest(args=args),self.assertRaises(ValueError): obj.path(*args)

    def test_sample_order_guard(self):
        from patt_fc import ROLES
        arrays={r:dict(paths=np.array(['a','b']),names=np.array(['x','y'])) for r in ROLES}
        pack={f'{r}_{k}':v for r in ROLES for k,v in dict(paths=arrays[r]['paths'],
            names=arrays[r]['names'],logits=np.zeros((2,36)),scores=np.zeros(2),prediction=np.zeros(2,dtype=int)).items()}
        validate_pack(pack,arrays)
        bad=copy.deepcopy(pack); bad['dev_id_paths']=bad['dev_id_paths'][::-1]
        with self.assertRaises(RuntimeError): validate_pack(bad,arrays)


if __name__=='__main__':
    unittest.main()
