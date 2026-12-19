"""Regression checks for the DSR replication and selected-winner study."""
import unittest
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from deflated_sharpe import (expected_maximum, effective_trials,
                             probabilistic_sharpe, scores, sample, experiment)


class DeflatedSharpeTests(unittest.TestCase):
    def test_reference_maximum_integral(self):
        for n in (10, 50, 100):
            exact = quad(lambda x: x*n*norm.pdf(x)*norm.cdf(x)**(n-1),
                         -10, 10, epsabs=1e-9)[0]
            self.assertAlmostEqual(expected_maximum(n), exact, delta=.06)

    def test_effective_trial_endpoints(self):
        np.testing.assert_allclose(effective_trials(100, np.array([0, .9, 1])),
                                   [100, 10.9, 1])
        self.assertEqual(expected_maximum(1), 0.)
        self.assertGreater(expected_maximum(1.5), 0.)

    def test_normal_psr(self):
        sr = .12
        ref = norm.cdf(sr*np.sqrt(251)/np.sqrt(1+sr**2/2))
        self.assertAlmostEqual(probabilistic_sharpe(sr, 0, 252, 0, 3), ref)

    def test_deflation_monotonicity(self):
        values = scores(.2, .05, np.array([1, 10, 100]), 252, 0, 3)
        self.assertTrue(np.all(np.diff(values) < 0))
        self.assertAlmostEqual(scores(.2, 0, 100, 252, 0, 3),
                               probabilistic_sharpe(.2, 0, 252, 0, 3))

    def test_return_correlation_estimate(self):
        _, _, std, corr = next(sample(np.random.default_rng(42), 10, 63, 5, .5, 5))
        matrix = np.corrcoef(std[0].T)
        expected = np.clip((matrix.sum()-5)/20, 0, 1)
        self.assertAlmostEqual(corr[0], expected)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            expected_maximum(0)
        with self.assertRaises(ValueError):
            effective_trials(10, 2)
        with self.assertRaises(ValueError):
            probabilistic_sharpe(.2, 0, 1, 0, 3)

    def test_selected_winner_accounting(self):
        rows = list(experiment(reps=30, calibration=40))
        self.assertEqual(len(rows), 128)
        for row in rows:
            k, accepted, false, true = row[4], row[6], row[7], row[8]
            self.assertAlmostEqual(accepted, false+true)
            if k == 0:
                self.assertEqual(true, 0.)
