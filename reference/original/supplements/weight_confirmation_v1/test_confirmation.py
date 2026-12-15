"""CPU checks for the fixed candidate matrix, pairing, metrics and recovery."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import contextlib
import copy
import io
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F

from confirmation_spec import (CENTER, CANDIDATES, ARMS, METRICS, FOLDS, EXPECTED_PAIRS,
    configuration, allowed_rows, validate_rows, guard_data, center_files,
    validate_center, center_parity, inside, digest, sha, verify_output)
from confirmation_runner import comparisons, combined_rows, render
from weight_runtime import runtime
from weight_runner import train_head
from weight_method import loss_parts


class ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rt = runtime()

    def test_fixed_matrix_counts_and_weights(self):
        for mode, counts in [('full', (8, 4, 12)), ('smoke', (4, 2, 6)), ('replay', (0, 4, 4))]:
            cfg = configuration(mode)
            self.assertEqual(tuple(cfg[k] for k in ('new_heads', 'replay_heads', 'rows')), counts)
            self.assertEqual(len(allowed_rows(mode)), counts[-1])
        self.assertEqual([(a.absolute, a.uniform) for a in ARMS], [(.2, .5), (.2, 1.), (.4, .5)])
        self.assertEqual(FOLDS, ('fold4', 'fold5'))
        with self.assertRaises(ValueError): configuration('final')

    def test_candidate_formulas_and_gradients(self):
        g = torch.Generator().manual_seed(829)
        zi = torch.randn(8, 36, generator=g, dtype=torch.float64, requires_grad=True)
        za = torch.randn(7, 36, generator=g, dtype=torch.float64, requires_grad=True)
        y, weights = torch.arange(8), torch.linspace(.5, 2., 36, dtype=torch.float64)
        for arm in ARMS:
            li, la, _ = loss_parts(zi, y, za, weights, arm)
            expected = arm.absolute * F.softplus(za).sum(1).mean()
            expected = expected + arm.uniform * (torch.logsumexp(za, 1) - za.mean(1)).mean()
            torch.testing.assert_close(li, self.rt.ovr_id_loss(zi, y, weights))
            torch.testing.assert_close(la, expected, atol=1e-12, rtol=1e-12)
            grad = torch.autograd.grad(la, za, retain_graph=True)[0]
            analytic = (arm.absolute * za.sigmoid() + arm.uniform * (za.softmax(1) - 1/36)) / len(za)
            torch.testing.assert_close(grad, analytic, atol=1e-12, rtol=1e-12)

    def data(self, fold='fold4'):
        pair = EXPECTED_PAIRS[int(fold[-1]) - 1]
        data = dict(train_id=dict(names=[f'id{i}' for i in range(36)]),
                    train_aux=dict(names=[f'aux{i}' for i in range(8)]))
        arrays = dict(dev_threshold={}, dev_id={}, dev_ood=dict(names=list(pair)))
        return data, arrays

    def test_role_and_label_isolation(self):
        for fold in FOLDS:
            data, arrays = self.data(fold); guard_data(data, arrays, fold)
            with self.assertRaises(RuntimeError): guard_data(data, {**arrays, 'test_id': {}}, fold)
            with self.assertRaises(RuntimeError): guard_data(data, {**arrays, 'dev_ood': data['train_aux']}, fold)
            with self.assertRaises(ValueError): guard_data(data, arrays, 'fold1')
        data, arrays = self.data(); data['train_id']['names'][0] = arrays['dev_ood']['names'][0]
        with self.assertRaises(RuntimeError): guard_data(data, arrays, 'fold4')

    def test_center_identity_and_history(self):
        identity = dict(run_hash='parent', teacher_seed=2027, fold='fold4', method='equal_uniform',
                        family='ovr', feature_route='equal', absolute_weight=.2, uniform_weight=.5,
                        initial_sha256='initial', head_seed=3407, batch_size=256, epochs=50)
        ck = dict(identity=identity, epoch=50, history=[dict(epoch=i) for i in range(1, 51)])
        validate_center(ck, 2027, 'fold4', 'initial', 'parent')
        for key, value in [('initial_sha256', 'wrong'), ('epochs', 25), ('feature_route', 'last')]:
            bad = copy.deepcopy(ck); bad['identity'][key] = value
            with self.assertRaises(RuntimeError): validate_center(bad, 2027, 'fold4', 'initial', 'parent')

    def test_reference_allowlist(self):
        self.assertIn('fold4/equal_uniform', str(center_files(2027, 'fold4')[0]))
        for seed, fold in ((2026, 'fold4'), (2027, 'fold1'), (2027, 'test_ood')):
            with self.assertRaises(ValueError): center_files(seed, fold)

    def test_all_matrix_cells_required(self):
        rows = [dict(teacher_seed=s, fold=f, method=m, score=k) for s, f, m, k in allowed_rows('full')]
        validate_rows(rows, 'full')
        for bad in (rows[:-1], rows + rows[:1], [{**rows[0], 'fold': 'test_ood'}, *rows[1:]]):
            with self.assertRaises(RuntimeError): validate_rows(bad, 'full')

    def test_center_parity_checks_nested_tail(self):
        m = {k: .5 for k in ('threshold', 'id_macro_correct_accepted', *METRICS)}
        m['id_groups_macro'] = dict(tail=dict(acceptance=.9, correct_and_accepted=.8))
        self.assertTrue(all(v == 0 for v in center_parity(m, m).values()))
        bad = copy.deepcopy(m); bad['id_groups_macro']['tail']['correct_and_accepted'] -= .01
        with self.assertRaises(RuntimeError): center_parity(bad, m)

    def row(self, seed, fold, arm, value=.5):
        return dict(teacher_seed=seed, head_seed=3407, fold=fold, method=arm.name, score='ovr',
                    absolute_weight=arm.absolute, uniform_weight=arm.uniform, **{k: value for k in METRICS})

    def test_comparisons_match_seed_and_fold(self):
        rows = [self.row(s, f, arm, .5 if arm is CENTER else .3)
                for s in (2027, 3407) for f in FOLDS for arm in ARMS]
        ds = comparisons(rows)
        self.assertEqual(len(ds), 8)
        self.assertTrue(all(abs(d['macro_far_delta'] + .2) < 1e-12 for d in ds))

    def test_discovery_and_additional_scopes_are_separate(self):
        discovery = [self.row(s, f, a) for s in (2027, 3407)
                     for f in ('fold1', 'fold2', 'fold3') for a in ARMS]
        extra = [self.row(s, f, a) for s in (2027, 3407) for f in FOLDS for a in ARMS]
        with patch('confirmation_runner.csv_rows', return_value=discovery):
            rows = combined_rows(extra)
        self.assertEqual(len(rows), 30)
        self.assertEqual(sum(r['scope'] == 'discovery_original_three' for r in rows), 18)
        self.assertEqual(sum(r['scope'] == 'additional_development_two' for r in rows), 12)

    def test_exact_adamw_epoch_resume_for_candidate(self):
        g = torch.Generator().manual_seed(821)
        torch.manual_seed(927)
        initial = self.rt.LinearHead(768, 36).state_dict()
        tensors = (torch.randn(40, 768, generator=g), torch.arange(40) % 36,
                   torch.randn(20, 768, generator=g), torch.ones(36), np.array(['a']*10+['b']*10))
        args = SimpleNamespace(device='cpu', epochs=3, batch_size=16)
        identity = dict(run_hash='synthetic', teacher_seed=2027, fold='fold4', epochs=3)
        class Progress:
            def update(self, *a, **kw): pass
        class Interrupted(Progress):
            def update(self, stage, **kw):
                if stage == 'training_epoch' and kw['epoch'] == 1: raise KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            full, history = train_head(self.rt, CANDIDATES[0], tensors, initial, root/'full', identity,
                                       None, args, Progress(), 0, 1)
            with self.assertRaises(KeyboardInterrupt):
                train_head(self.rt, CANDIDATES[0], tensors, initial, root/'resume', identity,
                           history, args, Interrupted(), 0, 1)
            resumed, actual = train_head(self.rt, CANDIDATES[0], tensors, initial, root/'resume', identity,
                                         history, args, Progress(), 0, 1)
            self.assertEqual(len(actual), 3)
            self.assertTrue(all(torch.equal(full.state_dict()[k], resumed.state_dict()[k]) for k in full.state_dict()))

    def test_locked_artifacts_and_volatile_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol = dict(mode='smoke', source_hashes={}, reference_hashes={}, final_test_read=False,
                            v24_read=False, backbone_trained=False)
            out = Path(tmp) / ('smoke_' + digest(protocol)[:16]); out.mkdir()
            rows = [self.row(s, f, next(a for a in ARMS if a.name == m)) for s, f, m, _ in allowed_rows('smoke')]
            self.rt.write_json(out/'protocol.json', protocol); self.rt.write_csv(out/'summary.csv', rows)
            self.rt.write_json(out/'COMPLETE.json', dict(mode='smoke', rows=6, new_heads=4,
                protocol_sha256=sha(out/'protocol.json'), artifacts={'summary.csv':sha(out/'summary.csv')}))
            verify_output(out)
            self.rt.write_json(out/'progress.json', dict(status='display')); verify_output(out)
            self.rt.write_csv(out/'summary.csv', rows[:-1])
            with self.assertRaises(RuntimeError): verify_output(out)

    def test_safe_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('../escape', '/tmp/escape'):
                with self.assertRaises(ValueError): inside(tmp, name)

    def test_replay_export_handles_no_candidates(self):
        rows = [dict(**self.row(s, f, CENTER), fold_scope='added_unknown_coverage')
                for s in (2027, 3407) for f in FOLDS]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); render(self.rt, out, rows, [], [], [], 'replay')
            self.assertTrue((out/'REPORT.md').exists())
            self.assertFalse((out/'paired_deltas.csv').exists())


if __name__ == '__main__':
    unittest.main()
