"""Return-level inference under stationary Gaussian AR(1) dependence."""
import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm
from multiple_testing import max_threshold
from heavy_tails import calibrated_cutoff


def variance_inflation(days, phi):
    """Exact variance of sqrt(days)*sample mean for unit marginal variance."""
    if days < 2 or not -1 < phi < 1:
        raise ValueError("Require days >= 2 and |phi| < 1")
    k = np.arange(1, days)
    return 1 + 2*np.sum((1-k/days)*phi**k)


def simulate(rng, reps, days, n, phi, rho):
    """Stationary AR(1) paths with equicorrelated Gaussian innovations."""
    if reps < 1 or n < 2 or days < 2 or not -1 < phi < 1 or not 0 <= rho <= 1:
        raise ValueError("Invalid simulation parameters")
    noise = (np.sqrt(rho)*rng.standard_normal((reps, days, 1))
             + np.sqrt(1-rho)*rng.standard_normal((reps, days, n)))
    # The initial observation is drawn from the stationary distribution.
    noise[:, 1:] *= np.sqrt(1-phi**2)
    return lfilter([1], [1, -phi], noise, axis=1)


def hac_variance(paths, lag):
    """Bartlett-weighted Newey-West long-run variance, denominator T."""
    days = paths.shape[-2]
    if not 0 <= lag < days:
        raise ValueError("Require 0 <= lag < number of days")
    centered = paths - paths.mean(axis=-2, keepdims=True)
    variance = (centered**2).mean(axis=-2)
    for k in range(1, lag+1):
        gamma = (centered[..., k:, :]*centered[..., :-k, :]).sum(axis=-2)/days
        variance += 2*(1-k/(lag+1))*gamma
    return np.maximum(variance, np.finfo(float).tiny)


def circular_block_cutoff(rng, path, block, boot, scale):
    """Joint circular block bootstrap with fixed original HAC scaling.

    Resample the same time blocks for every strategy. Center columns under
    the null. Use precomputed block sums rather than materializing paths.
    The original scale is held fixed, so this is not a fully re-studentized
    bootstrap. Its finite-sample calibration is empirical, not guaranteed.
    """
    days, n = path.shape
    if block < 1 or days % block or boot < 1 or np.any(scale <= 0):
        raise ValueError("Positive block must divide days; scale must be positive")
    centered = path - path.mean(axis=0)
    extended = np.concatenate([centered, centered[:block-1]], axis=0)
    prefix = np.concatenate([np.zeros((1, n)), np.cumsum(extended, axis=0)])
    sums = prefix[block:]-prefix[:-block]
    starts = rng.integers(0, days, size=(boot, days//block))
    stats = sums[starts].sum(axis=1)/(np.sqrt(days)*scale)
    return calibrated_cutoff(stats.max(axis=1))


def experiment(n=20, reps=2000, boot=199, signals=3, effect=3., seed=20261217):
    """Compare paired null/alternative paths, with fixed daily mean shifts."""
    if not 0 < signals < n or reps < 2:
        raise ValueError("Require 0 < signals < n and at least two trials")
    settings = [(days, phi) for days in (63, 126) for phi in (-.3, 0., .3, .6)]
    for (days, phi), stream in zip(settings, np.random.SeedSequence(seed).spawn(len(settings))):
        rho = .5
        data_seed, bootstrap_seed = stream.spawn(2)
        rng = np.random.default_rng(data_seed)
        brng = np.random.default_rng(bootstrap_seed)
        vif = variance_inflation(days, phi)
        normal_cutoff = max_threshold(n, rho)
        methods = ("naive_bonferroni", "naive_max_z", "hac_bonferroni",
                   "hac_max", "oracle_max_z", "block7_max", "block21_max")
        counts = {name: [] for name in methods}
        for start in range(0, reps, 100):
            path = simulate(rng, min(100, reps-start), days, n, phi, rho)
            numerator = np.sqrt(days)*path.mean(axis=1)
            alt = numerator.copy()
            alt[:, :signals] += effect
            scale = np.sqrt(hac_variance(path, lag=6))
            bootstrap_cutoffs = [np.array([circular_block_cutoff(brng, p, block, boot, s)
                                           for p, s in zip(path, scale)])[:, None]
                                 for block in (7, 21)]
            thresholds = (norm.isf(.05/n), normal_cutoff,
                          scale*norm.isf(.05/n), scale*normal_cutoff,
                          np.sqrt(vif)*normal_cutoff,
                          scale*bootstrap_cutoffs[0], scale*bootstrap_cutoffs[1])
            for name, threshold in zip(methods, thresholds):
                null = numerator > threshold
                alternative = alt > threshold
                counts[name].append(np.column_stack((null.any(axis=1),
                    alternative[:, signals:].any(axis=1),
                    alternative[:, :signals].mean(axis=1))))
        for name, result in counts.items():
            metrics = np.concatenate(result)
            means = metrics.mean(axis=0)
            errors = metrics.std(axis=0, ddof=1)/np.sqrt(reps)
            yield days, phi, rho, name, vif, days/vif, *means, errors[0], errors[2]


if __name__ == "__main__":
    print("days,phi,rho,method,vif,effective_n,fwer,partial_fwer,power,fwer_se,power_se")
    for days, phi, rho, name, *values in experiment():
        print(f"{days},{phi},{rho},{name}," + ",".join(f"{v:.6f}" for v in values))
