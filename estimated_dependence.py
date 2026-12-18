"""Evaluate plug-in Max-T when equicorrelation must be estimated.

Calibration uses an independent Gaussian history with unknown means.
The test statistics have known unit marginal variances, as in the oracle
benchmark; only the shared correlation parameter is estimated here.
"""
import numpy as np
from scipy.special import ndtri
from multiple_testing import max_threshold


def estimate_rho(rng, n, rho, history, reps):
    """Draw the exact sampling distribution of a pooled covariance estimator.

    In the orthogonal common-factor basis the covariance eigenvalues are
    a = 1 + (n-1)*rho and b = 1-rho (multiplicity n-1). Centered Gaussian
    sample variances are independent scaled chi-squares. Pool the residual
    eigenvalue estimates and recover rho from their ratio, clipping to [0,1].
    """
    if n < 2 or history < 2 or not 0 <= rho <= 1 or reps < 1:
        raise ValueError("Require n, history >= 2, rho in [0,1], reps >= 1")
    df = history - 1
    a = (1+(n-1)*rho)*rng.chisquare(df, reps)/df
    b = (1-rho)*rng.chisquare(df*(n-1), reps)/(df*(n-1))
    return np.clip((a-b)/(a+(n-1)*b), 0, 1)


def threshold_grid(n, points=101, alpha=.05):
    """Tabulate exact population cutoffs for linear interpolation."""
    grid = 1 - np.linspace(1, 0, points)**2
    return grid, np.array([max_threshold(n, r, alpha) for r in grid])


def interpolated_threshold(rho, grid, cutoffs):
    """Interpolate in residual standard deviation near perfect dependence."""
    return np.interp(1-np.sqrt(1-rho), 1-np.sqrt(1-grid), cutoffs)


def experiment(n=100, reps=20000, signals=5, effect=3., seed=20261217):
    """Report false discovery probability and marginal signal power.

    Each trial has a newly estimated rho from an independent calibration
    sample. Paired test draws compare oracle, plug-in and Bonferroni cutoffs.
    """
    if not 0 < signals < n or reps < 1:
        raise ValueError("Require 0 < signals < n and positive reps")
    rng = np.random.default_rng(seed)
    grid, cutoffs = threshold_grid(n)
    for rho in (.25, .5, .9):
        oracle = max_threshold(n, rho)
        for history in (10, 30, 252):
            estimates = estimate_rho(rng, n, rho, history, reps)
            plugin = interpolated_threshold(estimates, grid, cutoffs)
            noise = (np.sqrt(rho)*rng.standard_normal((reps, 1))
                     + np.sqrt(1-rho)*rng.standard_normal((reps, n)))
            for name, cutoff in (
                ("bonferroni", ndtri(1-.05/n)),
                ("oracle", oracle),
                ("plugin", plugin[:, None]),
            ):
                rejected = noise >= cutoff
                fwer = rejected.any(axis=1).mean()
                partial_fwer = rejected[:, signals:].any(axis=1).mean()
                power = ((noise + effect >= cutoff)[:, :signals]).mean()
                se = np.sqrt(fwer*(1-fwer)/reps)
                yield (rho, history, name, fwer, partial_fwer, power,
                       estimates.mean(), np.sqrt(np.mean((estimates-rho)**2)), se)


if __name__ == "__main__":
    print("rho,history,method,fwer,partial_fwer,power,mean_rho,rmse_rho,fwer_se")
    for rho, history, name, *values in experiment():
        print(f"{rho},{history},{name}," + ",".join(f"{v:.6f}" for v in values))
