"""Synthetic tests only: never access real mineral Test images or score caches."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.svm import OneClassSVM

from mineral_ftof.models import LinearHead, _loader
from mineral_ftof.abstention import _balanced_aux_loader
from mineral_ftof.calibration import id_threshold

from common import (digest, sha, save_npz, load_npz, save_torch, load_torch,
                    freeze_json, write_json, require_frozen, nested_banks,
                    row_arrays, validate_cache, Inputs)
from oe import uniform_loss, fit_head
from domain import mean_abs, fit_model, rbf_decision, choose_candidate, macro_auc, GRID


class SilentProgress:
    @contextmanager
    def heartbeat(self, *args, **kwargs):
        yield

    def update(self, *args, **kwargs):
        pass


class SupplementTests(unittest.TestCase):
    def test_uniform_formula_gradient_and_shift(self):
        z = torch.tensor([[.1, -.5, 1.2], [.7, .3, -.4]], dtype=torch.float64, requires_grad=True)
        actual = uniform_loss(z)
        target = torch.full_like(z, 1/3)
        expected = F.kl_div(F.log_softmax(z, 1), target, reduction='batchmean') + np.log(3)
        self.assertAlmostEqual(float(actual.detach()), float(expected.detach()), places=12)
        self.assertAlmostEqual(float(uniform_loss(z+100).detach()), float(actual.detach()), places=12)
        grad = torch.autograd.grad(actual, z)[0]
        self.assertTrue(torch.allclose(grad.sum(1), torch.zeros(2, dtype=z.dtype), atol=1e-14))

    def test_sum_aux_equivalence(self):
        z = torch.linspace(-4, 4, 72, dtype=torch.float64).reshape(2, 36).requires_grad_(True)
        a = 7.2 * F.softplus(z).mean()
        b = .2 * F.softplus(z).sum(1).mean()
        self.assertAlmostEqual(float(a.detach()), float(b.detach()), places=12)
        self.assertTrue(bool((torch.autograd.grad(a, z)[0] > 0).all()))

    def test_absolute_before_pooling(self):
        x = torch.tensor([[[[-1., 1.], [-2., 2.]]]])
        self.assertEqual(mean_abs(x).item(), 1.5)
        self.assertEqual(x.mean().abs().item(), 0.)
        with self.assertRaises(ValueError):
            mean_abs(torch.zeros(2, 3))

    def test_nested_sampling_not_intersection(self):
        rows = [{'relative_path': f'ID/{c}/{i}.jpg', 'label': c} for c in ('A', 'B') for i in range(650)]
        a, b, ix = nested_banks(rows)
        self.assertEqual((len(a), len(b)), (400, 1000))
        self.assertEqual([b[i]['relative_path'] for i in ix], [r['relative_path'] for r in a])

    def test_array_only_svm_replay(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(90, 4))
        model, meta = fit_model(x, .1, .25, True, SilentProgress(), 'test')
        y = rng.normal(size=(25, 4))
        z = (x-model['mean'])/model['scale']
        svm = OneClassSVM(nu=.1, gamma=.25, tol=.001).fit(z)
        np.testing.assert_allclose(rbf_decision(model, y), svm.decision_function((y-model['mean'])/model['scale']), atol=1e-10)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.npz'
            save_npz(path, model)
            np.testing.assert_array_equal(rbf_decision(model, y), rbf_decision(load_npz(path), y))
        self.assertEqual(meta['fit_status'], 0)

    def test_formula_svm_finite(self):
        x = np.random.default_rng(7).normal(size=(25, 4))
        model, _ = fit_model(x, .5, 2048., False, SilentProgress(), 'test')
        self.assertTrue(np.isfinite(rbf_decision(model, x)).all())

    def test_selection_tie_is_predefined(self):
        rs = [{'status': 'valid', 'nu': .5, 'gamma': .1, 'macro_auroc': .7},
              {'status': 'valid', 'nu': .01, 'gamma': .2, 'macro_auroc': .7-1e-13},
              {'status': 'valid', 'nu': .01, 'gamma': .1, 'macro_auroc': .7}]
        self.assertEqual(choose_candidate(rs)['gamma'], .1)
        self.assertEqual(choose_candidate(rs)['nu'], .01)
        self.assertEqual(len(GRID), 12)

    def test_macro_auc_not_majority_weighted(self):
        value = macro_auc(np.array([.5, .6]), np.array([.1, .2, .3, .9]), np.array(['A','A','A','B']))
        self.assertAlmostEqual(value, .5)

    def test_gate_blocks_missing_and_changed_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            with self.assertRaises(RuntimeError):
                require_frozen(p/'gate.json')
            write_json(p/'model.json', {'value': 1})
            gate = {'state': 'all_models_and_thresholds_frozen', 'artifacts': {'model.json': sha(p/'model.json')}}
            freeze_json(p/'gate.json', gate)
            require_frozen(p/'gate.json')
            write_json(p/'model.json', {'value': 2})
            with self.assertRaises(RuntimeError):
                require_frozen(p/'gate.json')

    def test_test_cache_gated_before_io(self):
        obj = Inputs.__new__(Inputs)
        with self.assertRaises(RuntimeError):
            obj.cache(3407, 'ood_v23')

    def test_immutable_config(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'f.json'
            freeze_json(p, {'a': 1})
            freeze_json(p, {'a': 1})
            with self.assertRaises(RuntimeError):
                freeze_json(p, {'a': 2})

    def test_safe_torch_and_npz_checksums(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'head.pt'
            save_torch(p, {'state': torch.ones(2)})
            self.assertTrue(torch.equal(load_torch(p)['state'], torch.ones(2)))
            p.with_suffix('.sha256').write_text('0'*64)
            with self.assertRaises(RuntimeError):
                load_torch(p)

    def test_cache_path_order(self):
        rows = [{'relative_path': f'ID/A/{i}.jpg', 'label_idx': 0, 'label': 'A'} for i in range(2)]
        arrays = {**row_arrays(rows), 'features': np.zeros((2, 3))}
        validate_cache(arrays, rows, 3)
        with self.assertRaises(RuntimeError):
            validate_cache(arrays, rows[::-1], 3)

    def test_native_strict_zero_threshold(self):
        values = np.array([-1., -0., 0., 1e-200, 1.])
        np.testing.assert_array_equal(values > 0, values >= np.nextafter(0., np.inf))
        tau = id_threshold(np.ones(30), .95)
        self.assertEqual(float((np.ones(30) >= tau).mean()), 1.)

    def test_synthetic_training_is_repeatable_and_teacher_unchanged(self):
        rng = np.random.default_rng(4)
        train = {'features': rng.normal(size=(12, 4)).astype(np.float32), 'labels': np.arange(12)%3}
        aux = {'features': rng.normal(size=(9, 4)).astype(np.float32)}
        groups = np.arange(9)%3
        state = LinearHead(4, 3).state_dict()
        before = {k: v.clone() for k, v in state.items()}
        a, hist = fit_head(state, train, aux, groups, seed=7, weight=.5, device='cpu', epochs=2, batch=5)
        b, _ = fit_head(state, train, aux, groups, seed=7, weight=.5, device='cpu', epochs=2, batch=5)
        self.assertEqual(sum(h['steps'] for h in hist), 6)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertTrue(all(torch.equal(state[k], before[k]) for k in state))
        self.assertTrue(any(not torch.equal(state[k], a[k]) for k in state))

    def test_same_sampling_for_controls(self):
        x = np.arange(60).reshape(20, 3).astype(np.float32)
        y = np.arange(20)%2
        a, b = _loader(x, y, 4, True, 7), _loader(x, y, 4, True, 7)
        for (aa, _), (bb, _) in zip(a, b):
            self.assertTrue(torch.equal(aa, bb))
        a = _balanced_aux_loader(x, y, y, 4, 8)
        b = _balanced_aux_loader(x, y, y, 4, 8)
        for (aa, _), (bb, _) in zip(a, b):
            self.assertTrue(torch.equal(aa, bb))

    def test_second_main_conv_mapping_no_weight_download(self):
        from torchvision.models import resnet50
        model = resnet50(weights=None)
        names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d) and '.downsample.' not in n]
        self.assertEqual(len(names), 49)
        self.assertEqual(names[1], 'layer1.0.conv1')


if __name__ == '__main__':
    unittest.main()
