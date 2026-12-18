"""Sampling-distribution and interpolation checks for plug-in Max-T."""
import unittest
import numpy as np
from scipy.special import ndtr
from correlated import exact_fwer
from estimated_dependence import estimate_rho, threshold_grid, interpolated_threshold


class EstimatedDependenceTests(unittest.TestCase):
    def test_perfect_dependence(self):
        estimates = estimate_rho(np.random.default_rng(1), 100, 1, 10, 100)
        np.testing.assert_array_equal(estimates, np.ones(100))

    def test_estimation_improves_with_history(self):
        rng = np.random.default_rng(3)
        short = estimate_rho(rng, 100, .5, 10, 20000)
        long = estimate_rho(rng, 100, .5, 252, 20000)
        self.assertTrue(np.all((short >= 0) & (short <= 1)))
        self.assertLess(np.mean((long-.5)**2), np.mean((short-.5)**2))
        self.assertLess(abs(long.mean()-.5), .005)

    def test_invalid_history(self):
        with self.assertRaises(ValueError):
            estimate_rho(np.random.default_rng(1), 100, .5, 1, 10)

    def test_interpolation_calibration(self):
        grid, cutoffs = threshold_grid(100)
        for rho in (.255, .505, .905, .975, .995, .9995):
            c = interpolated_threshold(rho, grid, cutoffs)
            actual = exact_fwer(100, rho, ndtr(-c))
            with self.subTest(rho=rho):
                self.assertLess(abs(actual-.05), .001)
