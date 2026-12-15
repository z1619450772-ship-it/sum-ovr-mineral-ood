"""CPU tests: formulas, protocol, roles, summaries and checkpoint recovery."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import tempfile
import unittest
import numpy as np
import torch
import torch.nn.functional as F

from closure_spec import (Arm, EXPECTED_PAIRS, NEW_STANDARD, NEW_COVERAGE,
    REPLAYS, all_pairs, matrix, planned, guard_roles, digest, sha, verify_output,
    inside, reference_files, validate_rows, METRICS)
from closure_runner import normalize_features, logit_statistics, view, component_effects
from weight_runtime import runtime
from weight_runner import train_head
from weight_method import loss_parts


COUNTS = dict(Apatite=687, Barite=9321, Dolomite=1308, Molybdenite=625, Muscovite=787,
              Rutile=2022, Spinel=791, Titanite=2367, Vesuvianite=1835, Zircon=1746)


class ClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rt = runtime()

    def test_declared_matrix_counts(self):
        self.assertEqual(planned('full'), dict(new_heads=34, historical_heads=24,
            normalization_fits=4, head_score_rows=68, statistical_score_rows=20, total_rows=88))
        self.assertEqual(planned('smoke')['new_heads'], 7)
        self.assertEqual(planned('smoke')['total_rows'], 12)
        self.assertEqual(planned('replay')['historical_heads'], 24)
        self.assertEqual(planned('replay')['total_rows'], 30)
        self.assertEqual(planned('replay')['new_heads'], 0)

    def test_all_labels_once_as_unknown(self):
        pairs = all_pairs(COUNTS)
        self.assertEqual(tuple(pairs), EXPECTED_PAIRS)
        self.assertEqual(set(sum((list(p) for p in pairs), [])), set(COUNTS))
        self.assertEqual(len(sum((list(p) for p in pairs), [])), 10)
        self.assertEqual(sum(COUNTS[n] for n in pairs[3]), 3154)
        self.assertEqual(sum(COUNTS[n] for n in pairs[4]), 2813)

    def test_metadata_pair_guard(self):
        with self.assertRaises(ValueError):
            all_pairs({'a': 1})
        with self.assertRaises(RuntimeError):
            all_pairs({**COUNTS, 'Muscovite': 100000})

    def test_roles_are_closed(self):
        data = dict(train_id={}, train_aux=dict(names=['A']))
        ev = dict(dev_threshold={}, dev_id={}, dev_ood=dict(names=['B']))
        guard_roles(data, ev)
        with self.assertRaises(RuntimeError):
            guard_roles(data, {**ev, 'test_id': {}})
        with self.assertRaises(RuntimeError):
            guard_roles(data, {**ev, 'dev_ood': dict(names=['A'])})

    def test_original_last_route_not_reconstructed(self):
        arrays = dict(train_id=dict(features=np.arange(6).reshape(2, 3)))
        self.assertIs(view(None, arrays, None, None, 'last'), arrays)
        with self.assertRaises(ValueError):
            view(None, arrays, None, None, 'test_id')

    def test_feature_normalization(self):
        x = np.array([[3., 4., 0.], [0., 0., 9.]])
        a, b = normalize_features(x), normalize_features(x * np.array([[2.], [7.]]))
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1., atol=1e-14)
        np.testing.assert_allclose(a, b, atol=1e-14)
        self.assertEqual(a.dtype, np.float64)
        for invalid in (np.zeros((2, 3)), np.array([[np.nan, 1.]]), np.empty((0, 3))):
            with self.assertRaises(ValueError):
                normalize_features(invalid)

    def test_uniform_only_formula_and_shift(self):
        g = torch.Generator().manual_seed(482)
        zi = torch.randn(18, 36, generator=g, dtype=torch.float64, requires_grad=True)
        za = torch.randn(11, 36, generator=g, dtype=torch.float64, requires_grad=True)
        y, w = torch.arange(18) % 36, torch.linspace(.5, 2., 36, dtype=torch.float64)
        arm = NEW_STANDARD[0]
        li, la, _ = loss_parts(zi, y, za, w, arm)
        self.assertTrue(torch.equal(li, self.rt.ovr_id_loss(zi, y, w)))
        expected = .5 * (torch.logsumexp(za, 1) - za.mean(1)).mean()
        torch.testing.assert_close(la, expected, atol=1e-13, rtol=1e-13)
        _, shifted, _ = loss_parts(zi, y, za + 13., w, arm)
        torch.testing.assert_close(la, shifted, atol=1e-13, rtol=1e-13)
        grad = torch.autograd.grad(la, za)[0]
        torch.testing.assert_close(grad, .5 * (za.softmax(1) - 1/36) / len(za), atol=1e-13, rtol=1e-13)

    def test_last_absolute_and_complete_formula(self):
        zi = torch.arange(72, dtype=torch.float64).reshape(2, 36) / 11
        za = -zi
        for arm in NEW_STANDARD[1:]:
            _, la, _ = loss_parts(zi, torch.tensor([0, 1]), za, torch.ones(36, dtype=torch.float64), arm)
            expected = .2 * F.softplus(za).sum(1).mean()
            if arm.uniform:
                expected += .5 * (torch.logsumexp(za, 1) - za.mean(1)).mean()
            torch.testing.assert_close(la, expected)

    def test_mechanism_relative_quantities_are_shift_invariant(self):
        g = np.random.default_rng(92)
        z = g.normal(size=(20, 36))
        a, b = logit_statistics(z), logit_statistics(z + 12.)
        self.assertAlmostEqual(b['mean_logit_mean'] - a['mean_logit_mean'], 12.)
        for key in a:
            if not key.startswith(('mean_logit', 'max_logit')):
                self.assertAlmostEqual(a[key], b[key], places=11)
        zero = logit_statistics(np.zeros((4, 36)))
        self.assertAlmostEqual(zero['kl_uniform_to_softmax_mean'], 0.)
        self.assertAlmostEqual(zero['softmax_entropy_mean'], np.log(36))

    def test_normalized_maha_matches_direct_quadratic_form(self):
        from posthoc import fit_mahalanobis, mahalanobis_scores
        g = np.random.default_rng(882)
        x, q, y = normalize_features(g.normal(size=(80, 7))), normalize_features(g.normal(size=(8, 7))), np.arange(80) % 4
        fit, meta = fit_mahalanobis(x, y, 4)
        d = q[:, None, :] - fit['means'][None, :, :]
        p = fit['precision_cholesky'] @ fit['precision_cholesky'].T
        expected = -np.einsum('ncd,de,nce->nc', d, p, d).min(1)
        np.testing.assert_allclose(mahalanobis_scores(q, fit), expected, atol=1e-11)
        self.assertEqual(meta['fit_role'], 'train_id')
        with self.assertRaises(ValueError):
            fit_mahalanobis(x, y, 4, fit_role='dev_ood')

    def test_reference_rejects_extra_folds(self):
        with self.assertRaises(ValueError):
            reference_files(2027, 'fold4', REPLAYS[0])

    def test_matrix_coverage_rejects_duplicate_or_missing(self):
        seeds, folds, arms = matrix('smoke')
        rows = [dict(teacher_seed=seed, fold=fold, method=a.name, score=s)
                for seed in seeds for fold in folds for a in arms[fold] for s in a.scores]
        rows += [dict(teacher_seed=2027, fold=fold, method=route + '_maha_pp_lw', score='negative_distance')
                 for fold in folds for route in ('last', 'equal')]
        validate_rows(rows, 'smoke')
        with self.assertRaises(RuntimeError):
            validate_rows(rows[:-1], 'smoke')
        with self.assertRaises(RuntimeError):
            validate_rows([*rows, rows[0]], 'smoke')

    def test_component_contrasts_are_paired_and_correct(self):
        values = dict(equal_uniform=.1, equal_sum=.3, last_uniform=.4, last_sum=.5)
        rows = [dict(teacher_seed=2027, fold='fold1', method=m, score='ovr',
                     **{k: v for k in METRICS}) for m, v in values.items()]
        effects, interactions = component_effects(rows)
        lookup = {r['contrast']: r for r in effects}
        self.assertAlmostEqual(lookup['multilayer_given_complete_loss']['macro_far_delta_candidate_minus_reference'], -.3)
        self.assertAlmostEqual(interactions[0]['macro_far_difference_of_differences'], -.1)
        self.assertEqual(len(component_effects(rows[:-1])[1]), 0)

    def test_output_hash_and_volatile_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = dict(source_hashes={}, reference_hashes={}, final_test_read=False, v24_read=False, backbone_trained=False)
            out = Path(tmp) / ('smoke_' + digest(p)[:16]); out.mkdir()
            self.rt.write_json(out / 'protocol.json', p)
            self.rt.write_json(out / 'value.json', dict(x=1))
            self.rt.write_json(out / 'COMPLETE.json', dict(protocol_sha256=sha(out / 'protocol.json'),
                final_test_read=False, v24_read=False, backbone_trained=False,
                artifacts={'value.json': sha(out / 'value.json')}))
            verify_output(out)
            self.rt.write_json(out / 'progress.json', dict(x=1)); verify_output(out)
            self.rt.write_json(out / 'value.json', dict(x=2))
            with self.assertRaises(RuntimeError):
                verify_output(out)

    def test_new_head_epoch_resume_is_exact(self):
        torch.manual_seed(773)
        initial = self.rt.LinearHead(768, 36).state_dict()
        g = torch.Generator().manual_seed(971)
        tensors = (torch.randn(40, 768, generator=g), torch.arange(40) % 36,
            torch.randn(24, 768, generator=g), torch.ones(36), np.array(['a'] * 12 + ['b'] * 12))
        args = SimpleNamespace(device='cpu', epochs=3, batch_size=16)
        identity = dict(run_hash='synthetic', teacher_seed=2027, fold='fold4', epochs=3)
        class Progress:
            def update(self, *a, **kw):
                pass
        class Interrupted(Progress):
            def update(self, stage, **kw):
                if stage == 'training_epoch' and kw['epoch'] == 1:
                    raise KeyboardInterrupt('test-only saved-epoch interruption')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            full, history = train_head(self.rt, NEW_STANDARD[0], tensors, initial, root / 'full',
                identity, None, args, Progress(), 0, 1)
            with self.assertRaises(KeyboardInterrupt):
                train_head(self.rt, NEW_STANDARD[0], tensors, initial, root / 'resume',
                    identity, None, args, Interrupted(), 0, 1)
            resumed, other = train_head(self.rt, NEW_STANDARD[0], tensors, initial, root / 'resume',
                identity, history, args, Progress(), 0, 1)
            self.assertEqual(len(other), 3)
            for key in full.state_dict():
                self.assertTrue(torch.equal(full.state_dict()[key], resumed.state_dict()[key]))

    def test_result_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                inside(tmp, '../elsewhere')


if __name__ == '__main__':
    unittest.main()
