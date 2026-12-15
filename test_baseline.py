"""Regression tests for the independent-null Monte Carlo benchmark.

Run with python -m unittest -v (requires NumPy).
"""
import math
import unittest

from baseline import experiment


class BaselineTests(unittest.TestCase):
    def test_analytic_probability_and_standard_error(self):
        for alpha in (0.001, 0.05, 0.2):
            for n, _, expected, se in experiment(replications=500, alpha=alpha):
                reference = 1 - (1 - alpha) ** n
                with self.subTest(alpha=alpha, n=n):
                    self.assertAlmostEqual(expected, reference, places=13)
                    self.assertAlmostEqual(se, math.sqrt(reference * (1-reference) / 500), places=9)

    def test_seed_reproducibility(self):
        self.assertEqual(list(experiment(seed=42)), list(experiment(seed=42)))

    def test_nested_search_monotonicity(self):
        rows = list(experiment())
        self.assertEqual([r[0] for r in rows], [1, 5, 10, 20, 50, 100, 200])
        observed = [r[1] for r in rows]
        self.assertTrue(all(0 <= x <= 1 for x in observed))
        self.assertEqual(observed, sorted(observed))

    def test_zero_significance(self):
        for _, observed, expected, se in experiment(alpha=0):
            self.assertEqual((observed, expected, se), (0, 0, 0))

    def test_monte_carlo_calibration(self):
        # Exact binomial variance for each marginal rejection count.
        # Five-SE tolerance is deliberately conservative for regression testing;
        # it is not a simultaneous confidence interval or a proof of calibration.
        replications = 10_000
        for n, observed, expected, se in experiment(replications=replications):
            with self.subTest(n=n):
                self.assertLessEqual(abs(observed - expected), 5 * se + 1 / replications)


if __name__ == '__main__':
    unittest.main()
