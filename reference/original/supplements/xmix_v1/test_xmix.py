import unittest
import numpy as np
import torch
from torch import nn
from xmix_method import LayerCapture, layer_weights, mix, contributions, fit_maha, maha_score
from run_xmix import paired_orders
from method import sampling_probabilities
from patt_fc import guard_against, promotion_gate


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(8,8), nn.Linear(8,8), nn.Linear(8,8)])
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:,0]


class XMixTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)
        self.h = self.rng.normal(size=(25,4,8))
        self.u = self.h / np.linalg.norm(self.h, axis=2, keepdims=True)
        self.norm = np.linalg.norm(self.h[:,-1], axis=1)

    def test_variance_matches_centered_reference(self):
        alpha, v = layer_weights(self.u, chunk=7)
        direct = ((self.u-self.u.mean(axis=0))**2).sum(axis=2).mean(axis=0)
        np.testing.assert_allclose(v, direct, rtol=1e-12)
        np.testing.assert_allclose(alpha, direct/direct.sum(), rtol=1e-12)

    def test_variance_chunk_and_permutation_invariance(self):
        a,_ = layer_weights(self.u, 1)
        b,_ = layer_weights(self.u[::-1], 23)
        np.testing.assert_allclose(a,b,atol=1e-14)

    def test_identical_layers_equal_weights(self):
        h = np.repeat(self.u[:,:1], 4, axis=1)
        a,_ = layer_weights(h)
        np.testing.assert_allclose(a,np.ones(4)/4)

    def test_constant_features_fail_closed(self):
        with self.assertRaises(ValueError):
            layer_weights(np.ones((10,4,8)))

    def test_single_last_restores_raw_feature(self):
        got = mix(self.u,np.array([0,0,0,1]),self.norm)
        np.testing.assert_allclose(got,self.h[:,-1],atol=2e-7,rtol=2e-7)

    def test_mixed_features_match_manual(self):
        a = np.array([.1,.2,.3,.4])
        got = mix(self.u,a,self.norm,chunk=6)
        expected = sum(self.u[:,i]*a[i] for i in range(4))*self.norm[:,None]
        np.testing.assert_allclose(got,expected,atol=2e-7,rtol=2e-7)

    def test_invalid_weights_rejected(self):
        for a in ([1,1,1,1],[-1,1,0,1],[np.nan,0,0,1]):
            with self.assertRaises(ValueError):
                mix(self.u,np.array(a))

    def test_nonfinite_and_invalid_norm_rejected(self):
        u = self.u.copy();u[0,0,0] = np.nan
        with self.assertRaises(ValueError): layer_weights(u)
        with self.assertRaises(ValueError): mix(u,np.ones(4)/4)
        with self.assertRaises(ValueError): mix(self.u,np.ones(4)/4,np.zeros(25))

    def test_contributions_reconstruct_fixed_expert(self):
        a = np.array([.1,.2,.3,.4])
        w = self.rng.normal(size=(3,8));b = self.rng.normal(size=3)
        z = mix(self.u,a,self.norm).astype(float)@w.T+b
        expert = z.argmax(1)
        terms, reconstructed = contributions(self.u,self.norm,a,w,b,expert)
        np.testing.assert_allclose(reconstructed,z.max(1),atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(terms.sum(1)+b[expert], reconstructed,atol=1e-12)

    def test_capture_preserves_forward_and_cleans_hooks(self):
        torch.manual_seed(0)
        model = FakeBackbone().eval()
        x = torch.randn(5,7,8)
        before = model(x).detach()
        capture = LayerCapture(model)
        final,u,n = capture(x)
        torch.testing.assert_close(final,before,atol=0,rtol=0)
        torch.testing.assert_close(u[:,-1]*n[:,None],before)
        self.assertEqual(u.shape,(5,3,8))
        capture.close()
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_maha_matches_direct_covariance_inverse(self):
        x = self.rng.normal(size=(80,8));y = np.arange(80)%4
        fitted = fit_maha(x,y,4)
        means = fitted['means'];delta = x-means[y]
        cov = delta.T@delta/len(x)+float(fitted['ridge_absolute'])*np.eye(8)
        q = self.rng.normal(size=(9,8))
        d = q[:,None]-means[None]
        expected = -np.einsum('ncd,de,nce->nc',d,np.linalg.inv(cov),d).min(1)
        np.testing.assert_allclose(maha_score(q,fitted,chunk=2),expected,atol=1e-10)

    def test_maha_missing_class_rejected(self):
        with self.assertRaises(ValueError):
            fit_maha(self.h[:,0],np.zeros(25,dtype=int),4)

    def test_sampling_replays_original_boundary_streams(self):
        names = np.array(['a']*3+['b']*8)
        ids,aux = paired_orders(37,names,2,8)
        np.testing.assert_array_equal(ids,np.random.default_rng(3407+100003*2).permutation(37))
        np.testing.assert_array_equal(aux,np.random.default_rng(3408+100003*2).choice(
            11,40,replace=True,p=sampling_probabilities(names)))
        ids2,aux2 = paired_orders(37,names,2,8)
        np.testing.assert_array_equal(ids,ids2);np.testing.assert_array_equal(aux,aux2)

    def test_gate_does_not_reward_coverage_sacrifice(self):
        def metric(far=.4,coverage=.95,tail=.94):
            return dict(macro_far=far,macro_auroc=.93,macro_f1_k1=.65,
                id_acceptance=coverage,accepted_id_error=.08,macro_far_at_id95_roc=.4,
                id_groups_macro={'tail':{'acceptance':tail}},per_ood={'a':{'far':far},'b':{'far':far}})
        ref = metric()
        self.assertTrue(guard_against(ref,metric(.35),.02)['passed'])
        self.assertFalse(guard_against(ref,metric(.35,.90),.02)['passed'])
        self.assertFalse(guard_against(ref,metric(.35,.95,.90),.02)['passed'])
        self.assertFalse(promotion_gate(ref,ref,ref,metric(.399))['passed'])


if __name__ == '__main__':
    unittest.main()
