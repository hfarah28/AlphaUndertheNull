"""Tests of the Gaussian common-factor benchmark."""
import unittest
from correlated import exact_fwer, experiment


class CorrelatedTests(unittest.TestCase):
    def test_independence(self):
        self.assertAlmostEqual(exact_fwer(100,0), 1-.95**100)

    def test_perfect_dependence(self):
        self.assertAlmostEqual(exact_fwer(100,1), .05)

    def test_single_strategy(self):
        for rho in (0,.25,.5,.9,1):
            self.assertAlmostEqual(exact_fwer(1,rho), .05)

    def test_dependence_grid(self):
        values = [exact_fwer(100,r) for r in (0,.25,.5,.75,.9,1)]
        self.assertEqual(values, sorted(values,reverse=True))

    def test_simulation_agreement(self):
        for rho, observed, expected, se in experiment(replications=20000):
            with self.subTest(rho=rho):
                self.assertLessEqual(abs(observed-expected),5*se+1/20000)
