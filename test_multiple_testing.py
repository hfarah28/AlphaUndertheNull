"""Deterministic regression tests for multiple-testing methods."""
import unittest
import numpy as np
from scipy.special import ndtr
from correlated import exact_fwer
from multiple_testing import holm, max_threshold


class MultipleTestingTests(unittest.TestCase):
    def test_holm_stops_at_first_failure(self):
        p = np.array([[.04, .001, .03], [.001, .02, .04]])
        np.testing.assert_array_equal(holm(p), [[False, True, False], [True, True, True]])

    def test_holm_contains_bonferroni(self):
        p = np.random.default_rng(42).uniform(0, .1, (100, 10))
        self.assertTrue(np.all(~(p <= .005) | holm(p)))

    def test_oracle_calibration(self):
        for rho in (0., .25, .5, .75, .9, 1.):
            c = max_threshold(100, rho)
            self.assertAlmostEqual(exact_fwer(100, rho, ndtr(-c)), .05, places=8)

    def test_independent_threshold(self):
        c = max_threshold(100, 0.)
        self.assertAlmostEqual(ndtr(c)**100, .95, places=8)
