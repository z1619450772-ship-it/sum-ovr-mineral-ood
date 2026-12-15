"""Tests for leakage guards, score semantics and numeric OCSVM replay."""
import contextlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from torchvision.models import resnet50

from m14_inputs import allowed_rows, inner_split
from m14_cache import layer_mapping
from m14_fit import effective_gamma, choose, selection_scope, cached_fit, score_diagnostics
from domain import mean_abs, rbf_decision
from run_domain import native_metrics


class Quiet:
    @contextlib.contextmanager
    def heartbeat(self, *a, **k):
        yield
    def update(self, *a, **k):
        pass


class DomainTests(unittest.TestCase):
    def test_absolute_before_pool(self):
        a = torch.tensor([[[[-2., 2.]]]])
        self.assertEqual(mean_abs(a).item(), 2.)
        self.assertEqual(a.mean().abs().item(), 0.)

    def test_main_path_convolution(self):
        m = resnet50(weights=None)
        self.assertIs(layer_mapping(m), m.layer1[0].conv1)

    def test_final_roles_rejected(self):
        with self.assertRaises(ValueError):
            allowed_rows('test_id', [dict(role='test_id', relative_path='ID/a.jpg')])
        with self.assertRaises(RuntimeError):
            allowed_rows('train_aux', [dict(role='ood_test', relative_path='Test_OOD/a.jpg')])
        with self.assertRaises(RuntimeError):
            allowed_rows('train_aux', [dict(role='train_aux', relative_path='Train_OOD/../bad')])

    def test_inner_group_partition(self):
        rows = [dict(role='train_id', source_group=str(i//2)) for i in range(200)]
        fit = inner_split(rows)
        self.assertTrue(fit.any() and not fit.all())
        self.assertTrue(np.array_equal(fit[::2], fit[1::2]))
        with self.assertRaises(ValueError):
            inner_split([dict(role='calibration_id', source_group='1')])

    def test_scaled_gamma_and_constant_features(self):
        x = np.random.default_rng(1).normal(size=(100, 64))
        self.assertAlmostEqual(effective_gamma(x, 'scale', True), 1/64)
        x[:, :32] = 1
        self.assertAlmostEqual(effective_gamma(x, 'scale', True), 1/32)
        self.assertEqual(effective_gamma(np.ones((10, 64)), 'scale', True), 1.)

    def test_fixed_tie_order(self):
        records = [dict(status='valid', macro_auroc=.8, grid_index=2),
                   dict(status='valid', macro_auroc=.8-1e-13, grid_index=1)]
        self.assertEqual(choose(records)['grid_index'], 1)
        with self.assertRaises(RuntimeError):
            choose([])

    def test_heldout_selection_rejected(self):
        rows = [dict(role='train_id', relative_path=f'ID/{i}.jpg') for i in range(4)]
        inp = SimpleNamespace(bank_rows=rows, heldouts=[['hidden','hidden2']], inner_fit=np.array([1,1,0,0], dtype=bool))
        bank = dict(paths=np.array([r['relative_path'] for r in rows]), features=np.ones((4,64)))
        aux = dict(paths=np.array(['Train_OOD/a']*8), names=np.array(['hidden']+[str(i) for i in range(7)]))
        with self.assertRaises(RuntimeError):
            selection_scope(inp, 'fold1', bank, aux)

    def test_scaler_fit_and_saved_numeric_model(self):
        x = np.random.default_rng(5).normal(size=(80, 4))
        with tempfile.TemporaryDirectory(prefix='p2b_test_') as td:
            p = Path(td)/'model.npz'
            model, info = cached_fit(p, {'scope':'train'}, x, .1, .25, True, Quiet(), 'test')
            np.testing.assert_allclose(model['mean'], x.mean(0))
            self.assertLess(info['array_replay_max_abs_error'], 1e-8)
            restored, _ = cached_fit(p, {'scope':'train'}, x, .1, .25, True, Quiet(), 'test')
            np.testing.assert_array_equal(rbf_decision(model,x), rbf_decision(restored,x))
            with self.assertRaises(RuntimeError):
                cached_fit(p, {'scope':'changed'}, x, .1, .25, True, Quiet(), 'test')

    def test_strict_native_zero_and_empty_accept_error(self):
        inp = SimpleNamespace(classes=['a','b','c'], counts={'a':10,'b':20,'c':30})
        arrays = dict(dev_threshold=dict(labels=np.arange(3),names=np.array(['a','b','c'])),
            dev_id=dict(labels=np.arange(3), names=np.array(['a','b','c'])),
            dev_ood=dict(labels=np.array([-1,-1]), names=np.array(['u','u'])))
        scores = dict(dev_threshold=np.zeros(3), dev_id=np.zeros(3), dev_ood=np.zeros(2))
        pred = dict(dev_threshold=np.arange(3), dev_id=np.arange(3), dev_ood=np.zeros(2,dtype=int))
        m = native_metrics(scores,pred,arrays,inp)
        self.assertEqual(m['id_acceptance'],0.)
        self.assertEqual(m['macro_far'],0.)
        self.assertIsNone(m['accepted_id_error'])
        self.assertEqual(m['macro_auroc'],.5)

    def test_ties_are_reported(self):
        q = score_diagnostics(np.zeros(10), 0.)
        self.assertTrue(q['constant_scores'])
        self.assertEqual(q['threshold_tie_fraction'],1.)
        self.assertEqual(q['calibrated_acceptance'],1.)
        self.assertEqual(q['native_strict_positive_acceptance'],0.)


if __name__ == '__main__':
    unittest.main()
