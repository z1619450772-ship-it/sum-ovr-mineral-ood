"""Numerical, role-isolation, resume and paired-statistic checks for P2-A."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import logsumexp

from p2_inputs import fit_bank, control_source, old_oe_source, P1, CLOSURE, SEEDS, FOLDS
from posthoc import (unit_features, knn_scores, fit_mahalanobis, mahalanobis_scores,
                     fit_virtual_logit, virtual_scores)
from p2_oe import train_head, loss_parts, TRAIN_ARMS
from closure_method import train_head as old_train, known_scores
from run_xmix import LinearHead
from common import load_torch
from run_p2 import (METHODS, CLASSICS, ROLES, METRIC_KEYS, budget_audit, paired_summary,
                    decision_for, select_stat_scores, packed_selection, numeric_replay)


class Quiet:
    def __init__(self, interrupt=False):
        self.interrupt = interrupt

    def update(self, stage, **values):
        if self.interrupt and stage == 'head_epoch' and values['epoch'] == 1:
            raise RuntimeError('TEST_INTERRUPT')


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        torch.set_num_threads(2)

    def test_score_direction_and_energy_temperature_one(self):
        z = np.array([[2., 0., -1.], [0., 0., 0.]], dtype=np.float32)
        np.testing.assert_allclose(known_scores(z, 'energy'), logsumexp(z, axis=1), atol=1e-7)
        self.assertGreater(known_scores(z, 'maxlogit')[0], known_scores(z, 'maxlogit')[1])
        self.assertGreater(known_scores(z, 'msp')[0], known_scores(z, 'msp')[1])

    def test_global_knn_equals_brute_force_and_chunk_invariant(self):
        x = self.rng.normal(size=(73, 13))
        q = self.rng.normal(size=(7, 13))
        bank, query = unit_features(x), unit_features(q)
        expected = -np.sort(np.square(query[:, None, :] - bank[None, :, :]).sum(2), axis=1)[:, 49]
        for chunk in (1, 3, 20):
            s, info = knn_scores(q, x, k=50, chunk=chunk)
            np.testing.assert_allclose(s, expected, atol=2e-6)
            self.assertEqual(info['memory_rows'], 73)
            self.assertTrue(np.all(s <= 0))

    def test_knn_scale_invariance_and_entire_bank(self):
        bank = np.array([[1., 0.], [1., .01], [0., 1.], [-1., 0.]])
        q = np.array([[1., .001]])
        a, _ = knn_scores(q, bank, k=2)
        b, _ = knn_scores(7 * q, 3 * bank, k=2)
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertGreater(a[0], -.001)  # nearest samples over all rows, no class filtering

    def test_knn_invalid_norm_k_and_dimensions(self):
        for query, bank, k in ((np.zeros((1, 3)), np.ones((4, 3)), 2),
                               (np.ones((1, 3)), np.ones((4, 3)), 5),
                               (np.ones((1, 2)), np.ones((4, 3)), 2)):
            with self.assertRaises(ValueError):
                knn_scores(query, bank, k=k)

    def test_mahalanobis_squared_distance_matches_direct_precision(self):
        y = np.repeat(np.arange(3), 12)
        x = self.rng.normal(size=(36, 7)) + y[:, None] * 2
        q = self.rng.normal(size=(5, 7))
        model, info = fit_mahalanobis(x, y, 3)
        chol = model['precision_cholesky']
        precision = chol @ chol.T
        d = q[:, None, :] - model['means'][None, :, :]
        expected = -np.einsum('ncd,de,nce->nc', d, precision, d).min(1)
        np.testing.assert_allclose(mahalanobis_scores(q, model, chunk=2), expected, atol=1e-10)
        self.assertTrue(0 <= info['shrinkage'] <= 1)
        self.assertGreaterEqual(info['condition_number'], 1.)

    def test_mahalanobis_role_and_missing_class_rejected(self):
        x = self.rng.normal(size=(12, 4))
        y = np.repeat(np.arange(2), 6)
        with self.assertRaises(ValueError):
            fit_mahalanobis(x, y, 2, fit_role='dev_threshold')
        with self.assertRaises(ValueError):
            fit_mahalanobis(x, y, 3)

    def test_mahalanobis_common_translation_invariance(self):
        y = np.repeat(np.arange(2), 8)
        x = self.rng.normal(size=(16, 4)) + y[:, None]
        q = self.rng.normal(size=(3, 4))
        a, _ = fit_mahalanobis(x, y, 2)
        b, _ = fit_mahalanobis(x + 7, y, 2)
        np.testing.assert_allclose(mahalanobis_scores(q, a), mahalanobis_scores(q + 7, b), atol=1e-10)

    def test_vim_pseudo_origin_alpha_and_virtual_score(self):
        x = self.rng.normal(size=(60, 12)).astype(np.float32)
        state = {'linear.weight': torch.tensor(self.rng.normal(size=(3, 12)), dtype=torch.float32),
                 'linear.bias': torch.tensor([.2, -.1, .3])}
        model, info = fit_virtual_logit(x, state, dimension=5)
        w, b = state['linear.weight'].numpy().astype(float), state['linear.bias'].numpy().astype(float)
        np.testing.assert_allclose(model['origin'], -np.linalg.pinv(w) @ b)
        z = x.astype(float) @ w.T + b
        residual = np.linalg.norm((x.astype(float) - model['origin']) @ model['null_space'], axis=1)
        self.assertAlmostEqual(float(model['alpha']), z.max(1).mean() / residual.mean())
        score, _ = virtual_scores(x, state, model)
        np.testing.assert_allclose(score, logsumexp(z, axis=1) - float(model['alpha']) * residual)
        self.assertEqual(info['principal_dimension'], 5)

    def test_vim_role_and_unsupported_fit_bank_rejected(self):
        state = LinearHead(5, 3).state_dict()
        x = self.rng.normal(size=(8, 5))
        with self.assertRaises(ValueError):
            fit_virtual_logit(x, state, dimension=3, fit_role='train_aux')
        with self.assertRaises(ValueError):
            fit_virtual_logit(x[:3], state, dimension=3)

    def test_fit_bank_role_schema_and_duplicate_guard(self):
        a = dict(features=np.ones((3, 768)), paths=np.array(['ID/a', 'ID/b', 'ID/c']),
                 names=np.array(['a', 'b', 'c']), labels=np.arange(3))
        fit_bank(a, 'train_id')
        with self.assertRaises(ValueError):
            fit_bank(a, 'dev_ood')
        with self.assertRaises(RuntimeError):
            fit_bank({**a, 'paths': np.array(['ID/a', 'ID/a', 'ID/b'])}, 'train_id')
        with self.assertRaises(RuntimeError):
            fit_bank({**a, 'paths': np.array(['ID/a', 'ID/b', 'Train_OOD/c'])}, 'train_id')
        with self.assertRaises(RuntimeError):
            fit_bank({k: v for k, v in a.items() if k != 'labels'}, 'train_id')

    def test_fixed_control_sources_do_not_cross_seeds(self):
        self.assertEqual(control_source(3407, 'fold3', 'equal_uniform'), P1[3407] / 'fold3/equal_uniform')
        self.assertEqual(old_oe_source('fold1', 'equal_oe050'), CLOSURE / 'fold1/equal_oe050')
        with self.assertRaises(ValueError):
            control_source(2026, 'fold1', 'equal_uniform')
        with self.assertRaises(ValueError):
            old_oe_source('fold4', 'last_oe050')

    def test_statistics_path_mapping_labels_and_method_guard(self):
        arrays = {r: dict(paths=np.array([r + '/a']), names=np.array(['Quartz'])) for r in ROLES}
        packed = {}
        for source, paths in (('calibration_id', [r + '/a' for r in ROLES[:2]]),
                              ('heldout_pool', ['dev_ood/a'])):
            packed[source + '_paths'] = np.array(paths)
            packed[source + '_names'] = np.array(['Quartz'] * len(paths))
            packed[source + '_id_knn50'] = np.arange(len(paths), dtype=float)
        s = select_stat_scores(packed, arrays, 'id_knn50')
        self.assertEqual(s['dev_id'][0], 1.)
        with self.assertRaises(ValueError):
            select_stat_scores(packed, arrays, 'id_energy')
        packed['heldout_pool_names'][0] = 'Bad'
        with self.assertRaises(RuntimeError):
            select_stat_scores(packed, arrays, 'id_knn50')

    def test_packed_teacher_and_label_mismatch_rejected(self):
        arrays = {r: dict(paths=np.array([r + '/a']), names=np.array(['Quartz'])) for r in ROLES}
        packed = {r + '_' + k: v for r in ROLES for k, v in dict(
            paths=arrays[r]['paths'], names=arrays[r]['names'], scores=np.array([.2]), prediction=np.array([0])).items()}
        packed_selection(packed, arrays, {r: np.array([0]) for r in ROLES})
        with self.assertRaises(RuntimeError):
            packed_selection(packed, arrays, {r: np.array([1]) for r in ROLES})

    def test_replay_tolerance_uses_score_units_not_a_universal_probability_bound(self):
        raw = {r: np.array([18.]) for r in ROLES}
        small_roundoff = {r: np.array([18. + 4e-6]) for r in ROLES}
        for kind in ('energy', 'maxlogit'):
            audit = numeric_replay(small_roundoff, raw, kind)
            self.assertEqual(audit['relative_tolerance'], 1e-6)
            with self.assertRaises(RuntimeError):
                numeric_replay({r: np.array([18.01]) for r in ROLES}, raw, kind)
        probability = {r: np.array([.5]) for r in ROLES}
        with self.assertRaises(RuntimeError):
            numeric_replay({r: np.array([.5 + 4e-6]) for r in ROLES}, probability, 'msp')

    def test_oe_objective_equals_weighted_ce_plus_half_uniform(self):
        a = torch.tensor([[1., -1., .2], [-.3, .4, .5]], requires_grad=True)
        u = torch.tensor([[2., -.2, .8]], requires_grad=True)
        y, weights = torch.tensor([0, 1]), torch.tensor([1., 2., 3.])
        for arm in TRAIN_ARMS:
            li, la = loss_parts(a, y, u, weights, arm)
            torch.testing.assert_close(li, F.cross_entropy(a, y, weight=weights))
            torch.testing.assert_close(la, .5 * (-F.log_softmax(u, dim=1).mean()))

    def training_data(self):
        return dict(train_id=dict(features=self.rng.normal(size=(18, 768)).astype(np.float32),
                                  labels=np.arange(18) % 6),
                    train_aux=dict(features=self.rng.normal(size=(9, 768)).astype(np.float32),
                                   names=np.array(['A', 'B', 'C'] * 3)))

    def test_new_oe_trainer_is_bitwise_old_trainer(self):
        data = self.training_data()
        torch.manual_seed(34)
        initial = LinearHead(768, 36).state_dict()
        args = SimpleNamespace(device='cpu', epochs=2, batch_size=8, teacher_seed=3407)
        with tempfile.TemporaryDirectory() as temp:
            for arm in TRAIN_ARMS:
                new, nh = train_head(arm, data, initial, Path(temp) / ('new_' + arm), 'x', 'fold1', args, Quiet(), 0)
                old, oh = old_train(arm, data, initial, Path(temp) / ('old_' + arm), 'x', 'fold1', args, Quiet(), 0)
                for key, value in new.state_dict().items():
                    torch.testing.assert_close(value, old.state_dict()[key], rtol=0, atol=0)
                for a, b in zip(nh, oh):
                    for key in ('loss', 'id_order_sha256', 'aux_order_sha256', 'optimizer_steps'):
                        self.assertEqual(a[key], b[key])

    def test_oe_resume_bitwise_and_wrong_teacher_rejected(self):
        data = self.training_data()
        initial = LinearHead(768, 36).state_dict()
        args = SimpleNamespace(device='cpu', epochs=2, batch_size=8, teacher_seed=3407)
        with tempfile.TemporaryDirectory() as temp:
            for arm in TRAIN_ARMS:
                partial = Path(temp) / ('partial_' + arm)
                with self.assertRaises(RuntimeError):
                    train_head(arm, data, initial, partial, 'x', 'fold2', args, Quiet(True), 0)
                resumed, _ = train_head(arm, data, initial, partial, 'x', 'fold2', args, Quiet(), 0)
                full, _ = train_head(arm, data, initial, Path(temp) / ('full_' + arm), 'x', 'fold2', args, Quiet(), 0)
                for key, value in full.state_dict().items():
                    torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
                self.assertEqual(load_torch(partial / 'latest.pt')['teacher_seed'], 3407)
                wrong = SimpleNamespace(**{**vars(args), 'teacher_seed': 2027})
                with self.assertRaises(RuntimeError):
                    train_head(arm, data, initial, partial, 'x', 'fold2', wrong, Quiet(), 0)

    def test_budget_guard_and_smoke_does_not_compare_old_25_rounds(self):
        h = [dict(optimizer_steps=355 * (i + 1), id_order_sha256=str(i), aux_order_sha256=str(i)) for i in range(25)]
        budget_audit({'last_uniform': h, 'OE_last': h}, False)
        with self.assertRaises(RuntimeError):
            budget_audit({'last_uniform': h, 'OE_last': h[:-1]}, False)
        self.assertTrue(budget_audit({'last_uniform': h, 'OE_last': h}, True)['old_25_epoch_budget_not_compared'])

    def test_two_seed_summary_size_sd_and_missing_cell_guard(self):
        table, effects = [], []
        for seed in SEEDS:
            for fold in FOLDS:
                for name in METHODS:
                    table.append(dict(teacher_seed=seed, fold=fold, method=name, classifier='frozen_teacher',
                        **{k: .2 if seed == 2027 else .22 for k in METRIC_KEYS}))
                    if name != 'equal_uniform':
                        effects.append(dict(teacher_seed=seed, fold=fold, reference=name,
                            **{k + '_delta_candidate_minus_reference': -.1 for k in METRIC_KEYS}))
        summary, delta = paired_summary(table, effects)
        self.assertEqual((len(summary), len(delta)), (48, 45))
        self.assertAlmostEqual(summary[0]['macro_far_mean'], .21)
        self.assertAlmostEqual(summary[0]['macro_far_sample_sd'], np.sqrt(.0002))
        with self.assertRaises(RuntimeError):
            paired_summary(table[:-1], effects)

    def test_completion_never_promotes_or_claims_domain_complete(self):
        d = decision_for([(s, f) for s in SEEDS for f in FOLDS], False)
        self.assertTrue(d['all_seed_folds_finished'])
        for key in ('historical_operating_gate_passed', 'final_method_confirmed', 'final_test_read',
                    'automatic_full_training', 'domain_baseline_complete'):
            self.assertFalse(d[key])


if __name__ == '__main__':
    unittest.main()
