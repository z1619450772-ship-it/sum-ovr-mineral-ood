import unittest
import numpy as np
from ora_method import geometry, fit_centers, fit_scale, standardized, class_mass


class GeometryTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(13)
        self.x, self.w, self.b, self.mu = r.normal(size=(29, 7)), r.normal(size=(4, 7)), r.normal(size=4), r.normal(size=7)

    def test_explicit_projection_reference_with_bias(self):
        g = geometry(self.x, self.w, self.b, self.mu)
        for i, h in enumerate(self.x):
            z = self.w @ h + self.b
            p = int(z.argmax())
            theta, dist, classes = [], [], []
            for c in range(4):
                if c == p: continue
                v = self.w[p]-self.w[c]
                projection = h - (z[p]-z[c])/(v@v)*v
                self.assertAlmostEqual(float(v@projection + self.b[p]-self.b[c]), 0., places=11)
                a, d = h-self.mu, projection-self.mu
                theta.append(np.arccos(np.clip(a@d/(np.linalg.norm(a)*np.linalg.norm(d)), -1, 1))/np.pi)
                dist.append(np.linalg.norm(h-projection)); classes.append(c)
            self.assertAlmostEqual(g['ora'][i], max(theta), places=11)
            self.assertAlmostEqual(g['fdbd'][i], sum(dist)/np.linalg.norm(h-self.mu), places=11)
            self.assertEqual(g['witness'][i], classes[int(np.argmax(theta))])

    def test_batch_order_and_chunk_independence(self):
        a = geometry(self.x,self.w,self.b,self.mu,chunk=1)
        b = geometry(self.x[::-1],self.w,self.b,self.mu,chunk=11)
        for key in a: np.testing.assert_allclose(a[key], b[key][::-1], atol=1e-11)

    def test_translation(self):
        shift = np.arange(7)*.7
        a = geometry(self.x,self.w,self.b,self.mu)
        b = geometry(self.x+shift,self.w,self.b-self.w@shift,self.mu+shift)
        np.testing.assert_allclose(a['ora'],b['ora'],atol=1e-11)

    def test_feature_scale(self):
        a = geometry(self.x,self.w,self.b,self.mu)
        b = geometry(3*self.x,self.w/3,self.b,3*self.mu)
        for key in ('ora','fdbd','maxlogit'): np.testing.assert_allclose(a[key],b[key],atol=1e-11)

    def test_common_affine_logit_shift(self):
        # ORA discards common confidence; this is why retaining OvR is meaningful.
        v = np.arange(7)*.2
        a = geometry(self.x,self.w,self.b,self.mu)
        b = geometry(self.x,self.w+v,self.b+2,self.mu)
        np.testing.assert_allclose(a['ora'],b['ora'],atol=1e-11)
        np.testing.assert_allclose(b['maxlogit']-a['maxlogit'],self.x@v+2,atol=1e-11)

    def test_balanced_center_and_mass(self):
        x = np.array([[0.,0.],[0.,2.],[12.,3.]])
        y = np.array([0,0,1])
        c = fit_centers(x,y,2)
        np.testing.assert_allclose(c['balanced'],[6,2])
        np.testing.assert_allclose(c['sample'],[4,5/3])
        np.testing.assert_allclose(class_mass(y,2),[.25,.25,.5])

    def test_standardization_and_additive_explanation(self):
        y = np.array([0,0,1]); a = np.array([1.,2.,5.]); b = np.array([8.,2.,4.])
        sa,sb = fit_scale(a,y,2),fit_scale(b,y,2)
        ca,cb = standardized(a,sa),standardized(b,sb)
        self.assertAlmostEqual(float(class_mass(y,2)@ca),0.)
        self.assertAlmostEqual(float(class_mass(y,2)@(ca*ca)),1.)
        np.testing.assert_allclose(ca+cb,standardized(a,sa)+standardized(b,sb))

    def test_degenerate_scale(self):
        with self.assertRaises(ValueError): fit_scale(np.ones(3),np.array([0,0,1]),2)

    def test_missing_class(self):
        with self.assertRaises(ValueError): class_mass(np.array([0,0]),2)

    def test_nonfinite(self):
        x = self.x.copy(); x[0,0] = np.nan
        with self.assertRaises(ValueError): geometry(x,self.w,self.b,self.mu)

    def test_equal_weights(self):
        w = self.w.copy(); w[1] = w[0]
        with self.assertRaises(ValueError): geometry(self.x,w,self.b,self.mu)

    def test_at_reference_center(self):
        with self.assertRaises(ValueError): geometry(self.mu[None],self.w,self.b,self.mu)

    def test_ties_exclude_self(self):
        # Two distinct boundaries, all logits tied; valid centered projection.
        g = geometry(np.zeros((1,2)),np.array([[1.,0.],[0.,1.]]),np.zeros(2),np.ones(2))
        self.assertEqual(g['witness'][0],1)
        self.assertEqual(g['ora'][0],0.)


if __name__ == '__main__': unittest.main()
