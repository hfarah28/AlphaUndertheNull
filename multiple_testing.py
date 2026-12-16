"""One-sided Gaussian multiple-testing benchmark with known dependence."""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import brentq
from correlated import exact_fwer


def holm(p, alpha=.05):
    """Row-wise Holm step-down rejection mask."""
    order = np.argsort(p, axis=1)
    ranked = np.take_along_axis(p, order, axis=1)
    passed = ranked <= alpha / np.arange(p.shape[1], 0, -1)
    rejected = np.logical_and.accumulate(passed, axis=1)
    return np.take_along_axis(rejected, np.argsort(order, axis=1), axis=1)


def max_threshold(n, rho, alpha=.05):
    """Population critical value under the known Gaussian joint null."""
    if rho == 1:
        return ndtri(1-alpha)
    return brentq(lambda c: exact_fwer(n, rho, ndtr(-c))-alpha,
                  ndtri(1-alpha), ndtri(1-alpha/n)+1e-8)


def experiment(n=100, reps=50000, signals=5, effect=3., seed=20261216):
    """Yield FWER and per-signal power under global and sparse alternatives."""
    rng = np.random.default_rng(seed)
    for rho in (0., .25, .5, .75, .9):
        cutoff = max_threshold(n, rho)
        for k in (0, signals):
            z = np.sqrt(rho)*rng.standard_normal((reps,1))
            z = z + np.sqrt(1-rho)*rng.standard_normal((reps,n))
            z[:, :k] += effect
            p = ndtr(-z)
            methods = {'unadjusted': p <= .05, 'bonferroni': p <= .05/n,
                       'holm': holm(p), 'oracle_max': z >= cutoff}
            for name, reject in methods.items():
                fwer = reject[:, k:].any(axis=1).mean()
                power = reject[:, :k].mean() if k else float('nan')
                yield rho, k, name, fwer, power


if __name__ == '__main__':
    print('rho,signals,method,fwer,power')
    for rho,k,name,fwer,power in experiment():
        print(f'{rho},{k},{name},{fwer:.5f},{power:.5f}')
