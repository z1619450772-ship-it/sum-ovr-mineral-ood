import copy
import unittest
import numpy as np
from final_heads import ARMS,check_audit_summary,guard_training


class FinalHeadsTests(unittest.TestCase):
    def audit(self):
        s=dict(images_expected=167637,images_audited=167637,historical_cache_compared=117957,
               historical_cache_mismatches=0,automatic_integrity_passed=False,
               exact_bytes=dict(cross_role_pairs=0,cross_label_pairs=0),
               exact_RGB_pixels=dict(cross_role_pairs=0,cross_label_pairs=0),
               phash_radius4_candidates=dict(cross_role_pairs=623))
        rows=[dict(role='train_id',status='ok',matches_historical_cache='True',path='training')]*117957
        return s,rows

    def test_training_not_blocked_by_formal_only_decode_error(self):
        s,rows=self.audit();rows=rows+[dict(role='ood_test',status='error',path='Test_OOD/Goethite/2121.jpg')]
        q=check_audit_summary(s,rows)
        self.assertTrue(q['training_and_development_integrity_passed'])
        self.assertFalse(q['whole_protocol_strict_decode_passed'])
        self.assertEqual(q['formal_image_errors'],['Test_OOD/Goethite/2121.jpg'])

    def test_training_error_and_cache_mismatch_block(self):
        s,rows=self.audit();rows[0]={**rows[0],'status':'error'}
        with self.assertRaises(RuntimeError):check_audit_summary(s,rows)
        s,rows=self.audit();s['historical_cache_mismatches']=1
        with self.assertRaises(RuntimeError):check_audit_summary(s,rows)

    def test_exact_boundary_duplicate_blocks(self):
        s,rows=self.audit();s['exact_RGB_pixels']['cross_label_pairs']=1
        with self.assertRaises(RuntimeError):check_audit_summary(s,rows)
        s,rows=self.audit();s['images_audited']-=1
        with self.assertRaises(RuntimeError):check_audit_summary(s,rows)

    def test_fixed_matrix(self):
        self.assertEqual(len(ARMS),6);self.assertEqual(sum(a.route=='last' for a in ARMS),2)
        main=next(a for a in ARMS if a.name=='equal_complete_uni100')
        self.assertEqual((main.absolute,main.uniform),(.2,1.))
        self.assertEqual(sum(a.family=='oe' for a in ARMS),1)
        self.assertFalse(any(a.name=='equal_idonly' for a in ARMS))

    def data(self):
        return {r:dict(features=np.zeros((n,768),dtype=np.float32),
                       names=np.array([prefix+str(i) for i in range(n)]),
                       paths=np.array([prefix+str(i) for i in range(n)]))
                for r,n,prefix in [('train_id',36,'ID/'),('train_aux',10,'Train_OOD/')]}

    def test_only_full_training_roles_and_labels(self):
        data=self.data();guard_training(data)
        with self.assertRaises(RuntimeError):guard_training({**data,'test_id':{}})
        data['train_aux']['names'][0]='ID/0'
        with self.assertRaises(RuntimeError):guard_training(data)

    def test_nonfinite_and_formal_paths_block(self):
        data=self.data();data['train_id']['features'][0,0]=np.nan
        with self.assertRaises(RuntimeError):guard_training(data)
        data=self.data();data['train_aux']['paths'][0]='Test_OOD/0'
        with self.assertRaises(RuntimeError):guard_training(data)


if __name__=='__main__':unittest.main()
