import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from evidence import (GROUPS,choose_cases,outcome,wilson,contributions,
                      resolve_case_path,checked_image,dhash,population)
from run import validate_shard,stats,working_copies,a


class CurrentTests(unittest.TestCase):
    def test_all_outcomes(self):
        got={outcome('dev_id',c,k) for c in (False,True) for k in (False,True)}
        got|={outcome('dev_ood',None,k) for k in (False,True)}
        self.assertEqual(got,set(GROUPS))
        with self.assertRaises(ValueError):outcome('test_id',True,True)

    def test_deterministic_case_selection(self):
        rr=[dict(path=str(i),label=str(i%3),outcome_group='OOD_accepted') for i in range(20)]
        self.assertEqual(choose_cases(rr),choose_cases(rr[::-1]))
        self.assertEqual(len({r['label'] for r in choose_cases(rr)}),3)
        self.assertEqual(choose_cases([]),[])
        with self.assertRaises(ValueError):choose_cases(rr,0)

    def test_decomposition_contains_norm_and_bias(self):
        g=np.random.default_rng(52);u=g.normal(size=(4,12,768));u/=np.linalg.norm(u,axis=2,keepdims=True)
        norm=np.array([1.,2.,5.,10.]);w=g.normal(size=(36,768));b=g.normal(size=36);expert=np.array([0,1,4,35])
        terms,z=contributions(u,norm,w,b,expert)
        expected=np.einsum('nd,nd->n',u.mean(1)*norm[:,None],w[expert])+b[expert]
        np.testing.assert_allclose(z,expected,atol=1e-12)
        np.testing.assert_allclose(z,terms.sum(1)+b[expert])
        with self.assertRaises(ValueError):contributions(u,norm*0,w,b,expert)
        u[0,0,0]=np.nan
        with self.assertRaises(ValueError):contributions(u,norm,w,b,expert)

    def test_wilson_boundaries(self):
        lo,hi=wilson(0,10);self.assertAlmostEqual(lo,0.);self.assertGreater(hi,0.)
        lo,hi=wilson(10,10);self.assertAlmostEqual(hi,1.);self.assertLess(lo,1.)
        with self.assertRaises(ValueError):wilson(1,0)
        with self.assertRaises(ValueError):wilson(11,10)

    def test_acceptance_retains_teacher_not_expert(self):
        q={}
        for role in ('dev_id','dev_ood'):
            z=np.zeros((1,36));z[0,2]=2
            q.update({role+'_logits':z,role+'_paths':np.array(['ID/A/a.jpg' if role=='dev_id' else 'Train_OOD/B/b.jpg']),
                role+'_prediction':np.array([1]),role+'_labels':np.array([1 if role=='dev_id' else -1]),
                role+'_names':np.array(['A' if role=='dev_id' else 'B']),role+'_ovr_scores':np.array([.5])})
        rr=population(2027,'fold1',q,{'threshold':.5},[str(i) for i in range(36)])
        self.assertTrue(rr[0]['accepted']);self.assertEqual(rr[0]['final_output'],'1')
        self.assertEqual(rr[0]['expert'],'2');self.assertFalse(rr[0]['teacher_expert_agree'])
        self.assertEqual(rr[1]['outcome_group'],'OOD_accepted')

    def test_image_scope_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);d=root/'ID/A';d.mkdir(parents=True)
            b=io.BytesIO();Image.new('RGB',(12,12),'red').save(b,format='PNG');raw=b.getvalue()
            (d/'x.png').write_bytes(raw);row=dict(role='calibration_id',relative_path='ID/A/x.png',label='A',bytes=len(raw))
            pinned={'ID/A':str(d)}
            actual,size=checked_image(root,row,pinned,hashlib.sha256(raw).hexdigest())
            self.assertEqual(actual,raw);self.assertEqual(size,(12,12));self.assertEqual(dhash(raw),dhash(actual))
            with self.assertRaises(RuntimeError):checked_image(root,row,pinned,'0'*64)
            for role in ('test_id','threshold_id','ood_test'):
                with self.assertRaises(ValueError):resolve_case_path(root,{**row,'role':role},pinned)
            with self.assertRaises(ValueError):resolve_case_path(root,{**row,'relative_path':'ID/A/../x.png'},pinned)
            (root/'outside.png').write_bytes(raw);(d/'escape.png').symlink_to(root/'outside.png')
            with self.assertRaises(RuntimeError):resolve_case_path(root,{**row,'relative_path':'ID/A/escape.png'},pinned)
            with self.assertRaises(RuntimeError):resolve_case_path(root,row,{'ID/A':str(root)})

    def test_layer_metadata_order_and_units(self):
        rows=[dict(relative_path='ID/A/x.png')];u=np.ones((1,12,768),dtype=np.float32)/np.sqrt(np.float32(768))
        q=dict(paths=np.array(['ID/A/x.png']),image_sha256=np.array(['a'*64]),unit=u,norm=np.ones(1,dtype=np.float32))
        d=dict(run_hash='token',role='calibration_id',rows_sha256=a.digest(rows),start=0,stop=1,dtype='float32')
        np.testing.assert_equal(validate_shard(q,d,rows,3407,'calibration_id','token',['a'*64]),[0])
        with self.assertRaises(RuntimeError):validate_shard(q,d,rows,3407,'calibration_id','wrong',['a'*64])
        with self.assertRaises(RuntimeError):validate_shard(q,d,rows,3407,'calibration_id','token',['b'*64])
        q['unit']=u*2
        with self.assertRaises(RuntimeError):validate_shard(q,d,rows,3407,'calibration_id','token',['a'*64])

    def test_risk_uses_full_population_not_pool(self):
        def row(path,accept):return dict(path=path,label='B',role='dev_ood',accepted=accept,teacher_correct=None,
            teacher_seed=2027,fold='fold1',teacher_expert_agree=True,outcome_group=outcome('dev_ood',None,accept))
        rr=[row('a',True),row('b',False),row('c',False)]
        risks,_,coverage,cases=stats({(2027,'fold1'):dict(rows=rr,evidence=rr[:1])})
        self.assertEqual(risks[0]['n'],3);self.assertEqual(risks[0]['successes'],1)
        self.assertEqual(len(cases),1);self.assertEqual(sum(r['full_population'] for r in coverage),3)
        self.assertEqual(sum(r['layer_evidence_pool'] for r in coverage),1)


if __name__=='__main__':unittest.main()
