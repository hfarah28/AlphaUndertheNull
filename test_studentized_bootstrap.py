"""Independent reference checks for fixed and re-studentized max statistics."""
import unittest
import numpy as np
from serial_dependence import hac_variance, circular_block_cutoff
from heavy_tails import calibrated_cutoff
from studentized_bootstrap import (hac_scale, circular_indices, paired_maxima,
                                   simulate, wilson, paired_interval)


class StudentizedBootstrapTests(unittest.TestCase):
    def test_hac_against_direct_lag_formula(self):
        x = np.random.default_rng(11).normal(size=(5, 63, 4))
        for lag in (0, 1, 6, 20):
            np.testing.assert_allclose(hac_scale(x, lag)**2, hac_variance(x, lag),
                                       rtol=1e-12, atol=1e-12)

    def test_explicit_wraparound_and_shared_indices(self):
        path = np.random.default_rng(42).normal(size=(14, 3))
        starts = np.array([[13, 2], [1, 12], [5, 9], [0, 7]])
        ix = circular_indices(starts, 14, 7)
        np.testing.assert_array_equal(ix[0, :7], [13, 0, 1, 2, 3, 4, 5])
        fixed, studentized = paired_maxima(path, starts, 7, lag=3, batch=2)
        centered = path-path.mean(axis=0)
        expected = [[], []]
        for indices in ix:
            draw = centered[indices]
            num = np.sqrt(14)*draw.mean(axis=0)
            expected[0].append((num/np.sqrt(hac_variance(path, 3))).max())
            expected[1].append((num/np.sqrt(hac_variance(draw, 3))).max())
        np.testing.assert_allclose(fixed, expected[0], atol=1e-10)
        np.testing.assert_allclose(studentized, expected[1], atol=1e-10)

    def test_existing_fixed_scale_cutoff(self):
        path = np.random.default_rng(11).normal(size=(63, 4))
        scale = np.sqrt(hac_variance(path, 6))
        for block in (7, 21):
            starts = np.random.default_rng(5).integers(0, 63, (199, 63//block))
            fixed, _ = paired_maxima(path, starts, block)
            old = circular_block_cutoff(np.random.default_rng(5), path, block, 199, scale)
            self.assertAlmostEqual(calibrated_cutoff(fixed), old, places=10)

    def test_centering_and_scale_invariance(self):
        x = np.random.default_rng(22).normal(size=(21, 2))
        starts = np.random.default_rng(4).integers(0, 21, (30, 3))
        a = paired_maxima(x, starts, 7)
        b = paired_maxima(x*np.array([2., 4.])+np.array([5., -6.]), starts, 7)
        np.testing.assert_allclose(a, b, atol=1e-10)

    def test_degenerate_halts(self):
        with self.assertRaises(ValueError):
            hac_scale(np.ones((21, 2)))

    def test_simulated_covariance_and_autocorrelation(self):
        for structure, df in [("uniform", np.inf), ("clustered", 5)]:
            x = simulate(np.random.default_rng(7), 200, .3, structure, df)
            self.assertAlmostEqual(x.var(), 1, delta=.06)
            self.assertAlmostEqual((x[:,1:]*x[:,:-1]).mean(), .3, delta=.05)
            c = np.corrcoef(x.reshape(-1, 20).T)
            self.assertAlmostEqual(c[0, 1], .5 if structure=="uniform" else .7, delta=.06)
            self.assertAlmostEqual(c[0, 5], .5 if structure=="uniform" else .1, delta=.06)

    def test_uncertainty_helpers(self):
        lo, hi = wilson(0, 100)
        self.assertAlmostEqual(lo, 0)
        self.assertGreater(hi, 0)
        self.assertEqual(paired_interval([np.zeros((20, 2))], 2, draws=100),
                         [0., 0., 0.])
