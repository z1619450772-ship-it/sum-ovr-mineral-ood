from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from policy import (DINO_METHODS,DOMAIN,NATIVE,SCENARIOS,ROLES,HEADS,quality_reasons,quality_masks,
                    validate_rows,validate_index)
from run_final import access_record,cuts_for,score_role
from features import extract
from report import threshold_for,wilson


class FinalEvalTests(unittest.TestCase):
    def test_matrix_full_unique(self):
        self.assertEqual((len(DINO_METHODS),len(DOMAIN),len(NATIVE)),(16,4,2))
        rows=[dict(teacher_seed=s,method=m,scenario=k) for s in (2027,3407,2026)
              for m in (DINO_METHODS if s!=2026 else DOMAIN+NATIVE) for k in SCENARIOS]
        validate_rows(rows)
        with self.assertRaises(RuntimeError):validate_rows(rows[:-1]+rows[:1])

    def test_index_rejects_route_or_seed_substitution(self):
        index=[dict(teacher_seed=s,method=m,route=r,epochs=50) for s in (2027,3407) for m,r in HEADS.items()]
        validate_index(index)
        with self.assertRaises(RuntimeError):validate_index([{**index[0],'route':'last'},*index[1:]])

    def test_quality_filters_cross_label_and_cross_role_and_exact_groups(self):
        def r(p,role,label,byte=None,pixel=None,status='ok'):
            return dict(path=p,role=role,label=label,image_sha256=byte,rgb_pixel_sha256=pixel,status=status)
        rr=[r('a','test_id','x','h1','q1'),r('b','test_id','x','h1','q2'),r('c','test_id','x','h2','q2'),
            r('d','ood_test','y',status='error'),r('e','train_id','x'),r('f','test_id','z')]
        pp=[dict(path_a='f',path_b='e',cross_role=True,cross_label=True)]
        reasons=quality_reasons(rr,pp)
        self.assertEqual(sum('exact_duplicate_nonrepresentative' in reasons.get(p,'') for p in 'abc'),2)
        self.assertEqual(reasons['d'],'strict_decode_error');self.assertEqual(reasons['f'],'phash_cross_label|phash_cross_role')
        self.assertEqual(reasons,quality_reasons(rr[::-1],pp))

    def test_exact_cross_role_rejected(self):
        rr=[dict(path=p,role=role,label='x',image_sha256='same',status='ok') for p,role in [('a','train_id'),('b','test_id')]]
        with self.assertRaises(RuntimeError):quality_reasons(rr,[])

    def test_no_class_lost(self):
        rr={r:[dict(relative_path=r+'1',label='x'),dict(relative_path=r+'2',label='x')] for r in ROLES}
        self.assertEqual(quality_masks(rr,{'test_id1':'candidate'})['test_id'].tolist(),[False,True])
        with self.assertRaises(RuntimeError):quality_masks(rr,{'test_id1':'candidate','test_id2':'candidate'})

    def test_threshold_never_takes_other_roles_and_native_is_strict(self):
        score={'x':np.arange(20,dtype=float)};mask=score['x']>=5
        cuts=cuts_for(score,mask,['x'])
        self.assertAlmostEqual(threshold_for(cuts,'strict_fixed_threshold','x'),.95)
        self.assertAlmostEqual(threshold_for(cuts,'strict_ID_recalibrated','x'),5.7)
        cut=threshold_for({},'original','m14_literal_native')
        self.assertFalse(0.>=cut);self.assertTrue(np.nextafter(0.,1.)>=cut)

    def test_unlocked_test_blocked_before_data_dependency(self):
        with self.assertRaises(RuntimeError):score_role(None,None,'token',2027,'ood_test',None,None)
        with self.assertRaises(RuntimeError):extract(None,None,'token',2027,'test_id',None)

    def test_consume_is_write_once_and_resume_same_identity(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'lock.json';record=dict(protocol='a',thresholds_sha256='b')
            access_record(path,record);original=path.read_bytes();access_record(path,record)
            with self.assertRaises(RuntimeError):access_record(path,{**record,'protocol':'different'})
            self.assertEqual(path.read_bytes(),original)

    def test_wilson_count_endpoints(self):
        lo,hi=wilson(0,20);self.assertAlmostEqual(lo,0);self.assertGreater(hi,0)
        lo,hi=wilson(20,20);self.assertLess(lo,1);self.assertAlmostEqual(hi,1)


if __name__=='__main__':unittest.main()
