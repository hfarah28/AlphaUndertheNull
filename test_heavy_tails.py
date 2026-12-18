"""Regression checks for return-level heavy-tail simulations."""
import unittest
import numpy as np
from heavy_tails import calibrated_cutoff, collect, experiment


class HeavyTailTests(unittest.TestCase):
    def test_order_statistic_rank(self):
        self.assertEqual(calibrated_cutoff(np.arange(19), .1), 17)
        self.assertTrue(np.isinf(calibrated_cutoff(np.arange(5), .05)))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            calibrated_cutoff([], .05)
        with self.assertRaises(ValueError):
            collect(np.random.default_rng(1), 10, 21, 3, .5, 2)

    def test_reproducibility(self):
        for a, b in zip(collect(np.random.default_rng(7), 300, 21, 5, .5, 3),
                        collect(np.random.default_rng(7), 300, 21, 5, .5, 3)):
            np.testing.assert_array_equal(a, b)

    def test_perfect_dependence(self):
        z, sd = collect(np.random.default_rng(1), 300, 21, 5, 1., 3)
        np.testing.assert_allclose(z, np.broadcast_to(z[:, :1], z.shape))
        np.testing.assert_allclose(sd, np.broadcast_to(sd[:, :1], sd.shape))

    def test_unit_variance_and_correlation(self):
        # df=5 has finite fourth moment; tolerate Monte Carlo sampling error.
        z, sd = collect(np.random.default_rng(4), 20000, 21, 3, .5, 5)
        np.testing.assert_allclose(z.var(axis=0), np.ones(3), atol=.08)
        np.testing.assert_allclose((sd**2).mean(axis=0), np.ones(3), atol=.08)
        self.assertAlmostEqual(np.corrcoef(z.T)[0, 1], .5, delta=.04)

    def test_experiment_schema_and_probabilities(self):
        rows = list(experiment(n=5, reps=100, calibration=100, signals=1))
        self.assertEqual(len(rows), 60)
        for row in rows:
            self.assertTrue(all(0 <= x <= 1 for x in row[5:]))
            self.assertLessEqual(row[6], row[5])
