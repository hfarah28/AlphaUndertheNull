"""Exact-null Monte Carlo benchmark for independent one-sided tests."""
import numpy as np


def experiment(seed=20261215, replications=10_000, alpha=0.05):
    rng = np.random.default_rng(seed)
    # Under a continuous, correctly calibrated null, p-values are uniform.
    # This directly simulates the rejection events of independent t tests.
    p = rng.random((replications, 200))
    for n in (1, 5, 10, 20, 50, 100, 200):
        observed = (p[:, :n].min(axis=1) < alpha).mean()
        expected = -np.expm1(n * np.log1p(-alpha))
        se = np.sqrt(expected * (1 - expected) / replications)
        yield n, observed, expected, se


if __name__ == '__main__':
    print('N, observed FWER, exact FWER, null MC SE')
    for n, observed, expected, se in experiment():
        print(f'{n:3d}  {observed:.6f}  {expected:.6f}  {se:.6f}')
