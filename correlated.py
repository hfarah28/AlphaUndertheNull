"""Equicorrelated Gaussian z-test benchmark (known variance, global null)."""
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import norm


def exact_fwer(n, rho, alpha=0.05):
    """Integrate conditional rejection probability over the common factor."""
    if n < 1 or not 0 <= rho <= 1 or not 0 < alpha < 1:
        raise ValueError('Require n >= 1, rho in [0,1], alpha in (0,1)')
    if rho == 0:
        return -np.expm1(n * np.log1p(-alpha))
    if rho == 1 or n == 1:
        return alpha
    c = ndtri(1-alpha)
    def integrand(z):
        p = ndtr((np.sqrt(rho)*z-c)/np.sqrt(1-rho))
        # Clip only the floating-point endpoint to avoid log(0).
        reject = 1.0 if p == 1 else -np.expm1(n*np.log1p(-p))
        return norm.pdf(z)*reject
    return quad(integrand, -np.inf, np.inf, epsabs=1e-10)[0]


def experiment(n=100, replications=100_000, seed=20261215, alpha=0.05):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(replications)
    # Only the maximum idiosyncratic draw is needed for the rejection event.
    maximum = rng.standard_normal((replications,n)).max(axis=1)
    for rho in (0, .25, .5, .75, .9, 1):
        observed = np.mean(np.sqrt(rho)*common + np.sqrt(1-rho)*maximum > ndtri(1-alpha))
        expected = exact_fwer(n,rho,alpha)
        se = np.sqrt(expected*(1-expected)/replications)
        yield rho, observed, expected, se


if __name__ == '__main__':
    print('rho, observed FWER, exact FWER, null MC SE')
    for row in experiment():
        print(', '.join(f'{x:.6f}' for x in row))
