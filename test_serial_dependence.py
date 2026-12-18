"""Deterministic and numerical checks for autocorrelated-return inference."""
import unittest
import numpy as np
from serial_dependence import (variance_inflation, simulate, hac_variance,
                               circular_block_cutoff, experiment)


class SerialDependenceTests(unittest.TestCase):
    def test_exact_variance(self):
        for phi in (-.6, 0., .6):
            days = 21
            idx = np.arange(days)
            cov = phi**np.abs(idx[:, None]-idx)
            self.assertAlmostEqual(variance_inflation(days, phi), cov.sum()/days)

    def test_stationary_initialization_and_mean_variance(self):
        paths = simulate(np.random.default_rng(42), 20000, 21, 2, .6, .5)
        np.testing.assert_allclose(paths.var(axis=0), 1., atol=.05)
        np.testing.assert_allclose((np.sqrt(21)*paths.mean(axis=1)).var(axis=0),
                                   variance_inflation(21, .6), rtol=.05)

    def test_bartlett_formula(self):
        x = np.array([[1.], [2.], [4.]])
        centered = x[:, 0]-x.mean()
        expected = (centered@centered + centered[1:]@centered[:-1])/3
        self.assertAlmostEqual(hac_variance(x, 1)[0], expected)
        self.assertAlmostEqual(hac_variance(x, 0)[0], x.var())

    def test_block_centering_and_joint_resampling(self):
        path = np.random.default_rng(31).standard_normal((21, 2))
        scale = np.sqrt(hac_variance(path, 6))
        cutoff = circular_block_cutoff(np.random.default_rng(2), path, 7, 199, scale)
        shifted = circular_block_cutoff(np.random.default_rng(2),
                                       path + np.array([3., -4.]), 7, 199, scale)
        self.assertAlmostEqual(cutoff, shifted)
        repeated = np.repeat(path[:, :1], 2, axis=1)
        result = circular_block_cutoff(np.random.default_rng(2), repeated, 7, 199,
                                       np.repeat(scale[0], 2))
        single = circular_block_cutoff(np.random.default_rng(2), path[:, :1], 7, 199, scale[:1])
        self.assertAlmostEqual(result, single)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            variance_inflation(20, 1)
        with self.assertRaises(ValueError):
            circular_block_cutoff(np.random.default_rng(2), np.ones((20, 2)), 7, 199, np.ones(2))

    def test_experiment_schema(self):
        rows = list(experiment(n=5, reps=20, boot=39, signals=1))
        self.assertEqual(len(rows), 56)
        for row in rows:
            self.assertTrue(all(0 <= value <= 1 for value in row[6:]))
            self.assertLessEqual(row[7], row[6])
