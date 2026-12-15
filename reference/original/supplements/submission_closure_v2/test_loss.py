"""Numerical loss, no-exposure, resume and parent-parity tests for P1."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F

from loss_method import loss_parts, train_head, equal_view, TRAIN_ARMS
from loss_inputs import tensor_digest
from closure_method import train_head as old_train
from run_xmix import LinearHead
from common import load_torch, read_json
from run_loss import decision_for, diagnose, render


class Quiet:
    def __init__(self, interrupt=False):
        self.interrupt = interrupt

    def update(self, stage, **fields):
        if self.interrupt and stage == 'head_epoch' and fields['epoch'] == 1:
            raise RuntimeError('TEST_INTERRUPT')


class NoAuxFeatures:
    def __array__(self, *args, **kwargs):
        raise AssertionError('ID-only attempted to access auxiliary features')


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        self.data = dict(train_id=dict(features=rng.normal(size=(72, 768)).astype('float32'),
                        labels=np.arange(72) % 36),
                        train_aux=dict(features=rng.normal(size=(40, 768)).astype('float32'),
                        names=np.array(['a'] * 12 + ['b'] * 28)))
        self.initial = {k: v.detach().clone() for k, v in LinearHead(768, 36).state_dict().items()}
        self.args = SimpleNamespace(device='cpu', epochs=2, batch_size=32)

    def test_loss_cells_equal_analytical_objectives(self):
        zi = torch.randn(8, 36, requires_grad=True)
        za = torch.randn(9, 36, requires_grad=True)
        labels, weights = torch.arange(8), torch.linspace(.3, 2., 36)
        parts = {arm: loss_parts(zi, labels, za, weights, arm)
                 for arm in ('equal_idonly', 'equal_uniform_only', 'equal_sum', 'equal_uniform')}
        absolute = .2 * F.softplus(za).sum(1).mean()
        uniform = -.5 * F.log_softmax(za, 1).mean()
        for arm, (_, aux) in parts.items():
            expected = {'equal_idonly': za.new_zeros(()), 'equal_uniform_only': uniform,
                        'equal_sum': absolute, 'equal_uniform': absolute + uniform}[arm]
            self.assertTrue(torch.allclose(aux, expected, atol=1e-6), arm)
        for li, _ in parts.values():
            self.assertTrue(torch.equal(li, parts['equal_idonly'][0]))
        a = torch.autograd.grad(parts['equal_uniform'][1], za, retain_graph=True)[0]
        b = torch.autograd.grad(absolute + uniform, za)[0]
        self.assertTrue(torch.allclose(a, b, atol=1e-7))

    def test_uniform_gradient_sum_and_absolute_gradient_positive(self):
        z = torch.randn(5, 36, dtype=torch.float64, requires_grad=True)
        uniform = -.5 * F.log_softmax(z, 1).mean()
        g = torch.autograd.grad(uniform, z, retain_graph=True)[0]
        self.assertLess(float(g.sum(1).abs().max()), 1e-14)
        absolute = .2 * F.softplus(z).sum(1).mean()
        a = torch.autograd.grad(absolute, z)[0]
        self.assertTrue(torch.all(a > 0))

    def test_idonly_no_auxiliary_graph(self):
        zi = torch.randn(8, 36, requires_grad=True)
        za = torch.randn(9, 36, requires_grad=True)
        li, la = loss_parts(zi, torch.arange(8), za, torch.ones(36), 'equal_idonly')
        (li + la).backward()
        self.assertIsNone(za.grad)
        self.assertEqual(float(la), 0.)
        with self.assertRaises(ValueError):
            loss_parts(zi, torch.arange(8), None, torch.ones(36), 'equal_uniform_only')

    def test_idonly_never_reads_auxiliary_features(self):
        with tempfile.TemporaryDirectory(prefix='p1_noaux_', dir='/tmp') as tmp:
            p = Path(tmp)
            changed = {**self.data, 'train_aux': {**self.data['train_aux'], 'features': NoAuxFeatures()}}
            a, _ = train_head('equal_idonly', self.data, self.initial, p / 'a', 't', 'fold1',
                              self.args, Quiet(), 0)
            b, h = train_head('equal_idonly', changed, self.initial, p / 'b', 't', 'fold1',
                              self.args, Quiet(), 0)
            for k, v in a.state_dict().items():
                self.assertTrue(torch.equal(v, b.state_dict()[k]))
            self.assertTrue(all(v['aux_loss'] == 0 for v in h))

    def test_training_bitwise_matches_existing_full_loss_and_sum(self):
        with tempfile.TemporaryDirectory(prefix='p1_parity_', dir='/tmp') as tmp:
            p = Path(tmp)
            before = tensor_digest(self.initial)
            for arm in ('equal_sum', 'equal_uniform'):
                a, h = old_train(arm, self.data, self.initial, p / ('old_' + arm), 't',
                                  'fold1', self.args, Quiet(), 0)
                b, g = train_head(arm, self.data, self.initial, p / ('new_' + arm), 't',
                                  'fold1', self.args, Quiet(), 0)
                for k, v in a.state_dict().items():
                    self.assertTrue(torch.equal(v, b.state_dict()[k]), arm + k)
                for x, y in zip(h, g):
                    for k in ('loss', 'id_loss', 'aux_loss', 'optimizer_steps',
                              'id_order_sha256', 'aux_order_sha256'):
                        self.assertEqual(x[k], y[k], arm + k)
            self.assertEqual(before, tensor_digest(self.initial))

    def test_resume_exact_for_both_new_arms_and_identity_guard(self):
        with tempfile.TemporaryDirectory(prefix='p1_resume_', dir='/tmp') as tmp:
            p = Path(tmp)
            for arm in TRAIN_ARMS:
                a, _ = train_head(arm, self.data, self.initial, p / ('full_' + arm), 't',
                                  'fold2', self.args, Quiet(), 0)
                dest = p / ('resume_' + arm)
                with self.assertRaisesRegex(RuntimeError, 'TEST_INTERRUPT'):
                    train_head(arm, self.data, self.initial, dest, 't', 'fold2', self.args, Quiet(True), 0)
                self.assertEqual(load_torch(dest / 'latest.pt')['epoch'], 1)
                with self.assertRaisesRegex(RuntimeError, 'provenance'):
                    train_head(arm, self.data, self.initial, dest, 'wrong', 'fold2', self.args, Quiet(), 0)
                b, _ = train_head(arm, self.data, self.initial, dest, 't', 'fold2', self.args, Quiet(), 0)
                for k, v in a.state_dict().items():
                    self.assertTrue(torch.equal(v, b.state_dict()[k]), arm + k)

    def test_same_budget_and_id_stream_across_loss_cells(self):
        with tempfile.TemporaryDirectory(prefix='p1_stream_', dir='/tmp') as tmp:
            histories = []
            for arm in ('equal_idonly', 'equal_uniform_only', 'equal_sum', 'equal_uniform'):
                _, h = train_head(arm, self.data, self.initial, Path(tmp) / arm, 't', 'fold1',
                                  self.args, Quiet(), 0)
                histories.append(h)
            for h in histories[1:]:
                for a, b in zip(histories[0], h):
                    for k in ('optimizer_steps', 'id_order_sha256', 'aux_order_sha256'):
                        self.assertEqual(a[k], b[k])

    def test_outside_or_mixed_role_feature_request_rejected(self):
        banks = {'train_id': {'lookup': {'a': 0}}}
        views = {'train_id': np.ones((1, 768), np.float32)}
        for paths in ([], ['outside'], ['a', 'outside']):
            with self.assertRaises(RuntimeError):
                equal_view({'paths': paths}, banks, views)
        with self.assertRaises(ValueError):
            loss_parts(torch.ones(1, 36), torch.zeros(1, dtype=torch.long), None, torch.ones(36), 'sweep')

    def test_saturation_diagnostic_records_degeneracy(self):
        d = diagnose(np.full((5, 36), 1000., np.float32))
        self.assertEqual(d['sigmoid_exact_one_fraction'], 1.)
        self.assertEqual(d['score_unique_count'], 1)
        self.assertAlmostEqual(d['mean_softmax_entropy'], float(np.log(36)), places=5)

    def test_completion_does_not_promote_or_clear_historical_failure(self):
        for smoke in (True, False):
            for folds in ([], ['fold1'], ['fold1', 'fold2', 'fold3']):
                d = decision_for(folds, smoke)
                self.assertFalse(d['final_method_confirmed'])
                self.assertFalse(d['historical_operating_gate_passed'])
                self.assertFalse(d['final_test_read'])
        with tempfile.TemporaryDirectory(prefix='p1_report_', dir='/tmp') as tmp:
            render(Path(tmp), [], [], [], [], True)
            d = read_json(Path(tmp) / 'decision.json')
            self.assertEqual(d['next_step'], 'SMOKE_ONLY')


if __name__ == '__main__':
    unittest.main()
