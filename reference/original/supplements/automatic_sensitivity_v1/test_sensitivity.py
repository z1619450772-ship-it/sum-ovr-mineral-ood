import unittest
import numpy as np
from sensitivity import adjacency,exclusions,summary,a


class SensitivityTests(unittest.TestCase):
    def arrays(self):
        return dict(dev_threshold=dict(paths=np.array(['t']),names=np.array(['A'])),
                    dev_id=dict(paths=np.array(['i','j']),names=np.array(['A','B'])),
                    dev_ood=dict(paths=np.array(['o']),names=np.array(['O'])))

    def test_adjacency_symmetry(self):
        g=adjacency([dict(path_a='a',path_b='b')]);self.assertEqual(g['a'],{'b'});self.assertEqual(g['b'],{'a'})

    def test_active_training_and_threshold_links(self):
        by=dict(train=dict(role='train_id',label='A'),aux=dict(role='train_aux',label='X'),
                o=dict(role='train_aux',label='O'),test=dict(role='ood_test',label='Z'))
        g=adjacency([dict(path_a='i',path_b='train'),dict(path_a='o',path_b='aux'),dict(path_a='j',path_b='test')])
        masks=exclusions(self.arrays(),by,g)
        np.testing.assert_equal(masks['dev_id'],[True,False]);np.testing.assert_equal(masks['dev_ood'],[True])
        masks=exclusions(self.arrays(),by,adjacency([dict(path_a='t',path_b='i')]))
        np.testing.assert_equal(masks['dev_threshold'],[True]);np.testing.assert_equal(masks['dev_id'],[True,False])

    def test_heldout_aux_is_not_training(self):
        by=dict(aux=dict(role='train_aux',label='O'))
        masks=exclusions(self.arrays(),by,adjacency([dict(path_a='i',path_b='aux')]))
        self.assertFalse(masks['dev_id'].any())

    def test_two_teacher_sd_not_cell_sd(self):
        rows=[dict(teacher_seed=seed,fold=f'fold{i}',scenario=s,method='m',score='ovr',
                   **{k:(.2 if seed==2027 else .4) for k in a.METRICS})
              for seed in (2027,3407) for i in range(1,6) for s in ('original','fixed_original_threshold','ID_only_recalibration')]
        out=summary(rows);self.assertEqual(len(out),9)
        for r in out:
            self.assertAlmostEqual(r['macro_far'],.3)
            self.assertAlmostEqual(r['macro_far_two_teacher_sample_sd'],np.std([.2,.4],ddof=1))


if __name__=='__main__':unittest.main()
