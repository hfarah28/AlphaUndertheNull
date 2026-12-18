"""Stress-test one-sided multiple testing using simulated daily returns.

Each day has a Gaussian equicorrelated vector multiplied by a common
Student-t scale. The scale is normalized to give finite unit variance
when df > 2. Days are independent; the shared scale induces tail
dependence even if Pearson correlation is zero.
"""
import math
import numpy as np
from scipy.stats import norm, t
from multiple_testing import max_threshold


def sample_statistics(rng, reps, days, n, rho, df=math.inf, batch=256):
    """Return known-variance z statistics and sample standard deviations."""
    if reps < 1 or days < 2 or n < 2 or batch < 1:
        raise ValueError("Require positive reps/batch and days,n >= 2")
    if not 0 <= rho <= 1 or not (df > 2):
        raise ValueError("Require rho in [0,1] and df > 2")
    for start in range(0, reps, batch):
        size = min(batch, reps-start)
        returns = (np.sqrt(rho)*rng.standard_normal((size, days, 1))
                   + np.sqrt(1-rho)*rng.standard_normal((size, days, n)))
        if math.isfinite(df):
            returns *= np.sqrt((df-2)/rng.chisquare(df, (size, days, 1)))
        yield np.sqrt(days)*returns.mean(axis=1), returns.std(axis=1, ddof=1)


def calibrated_cutoff(maxima, alpha=.05):
    """Order-statistic cutoff for exchangeable continuous null maxima.

    With m calibration draws and one independent future draw, the
    unconditional rejection probability is at most alpha. Ties are
    conservative when the evaluation statistic must exceed the cutoff.
    """
    maxima = np.asarray(maxima)
    if maxima.ndim != 1 or not maxima.size or not 0 < alpha < 1:
        raise ValueError("Require nonempty 1-D maxima and alpha in (0,1)")
    rank = math.ceil((maxima.size+1)*(1-alpha))
    if rank > maxima.size:
        return math.inf
    return np.partition(maxima, rank-1)[rank-1]


def collect(rng, reps, days, n, rho, df):
    parts = list(sample_statistics(rng, reps, days, n, rho, df))
    return tuple(np.concatenate([part[i] for part in parts]) for i in (0, 1))


def experiment(n=50, reps=10000, calibration=10000, seed=20261217,
               signals=5, effect=3.):
    """Compare Gaussian thresholds with distribution-aware simulation oracles.

    Each configuration has independent calibration and evaluation samples.
    Alternatives add effect/sqrt(days) to the first signals' daily means,
    leaving variances unchanged. All methods share paired evaluation data.
    """
    if not 0 < signals < n:
        raise ValueError("Require 0 < signals < n")
    settings = [(df, days, rho) for df in (math.inf, 5, 3)
                for days in (21, 63) for rho in (0., .9)]
    streams = np.random.SeedSequence(seed).spawn(len(settings))
    for (df, days, rho), stream in zip(settings, streams):
        cal_seed, eval_seed = stream.spawn(2)
        z_cal, sd_cal = collect(np.random.default_rng(cal_seed),
                                calibration, days, n, rho, df)
        z, sd = collect(np.random.default_rng(eval_seed), reps, days, n, rho, df)
        alternative = z.copy()
        alternative[:, :signals] += effect
        methods = [
            ("gaussian_bonferroni", norm.isf(.05/n), z, alternative),
            ("gaussian_max_z", max_threshold(n, rho), z, alternative),
            ("student_bonferroni", t.isf(.05/n, days-1), z/sd, alternative/sd),
            ("oracle_max_z", calibrated_cutoff(z_cal.max(axis=1)), z, alternative),
            ("oracle_max_t", calibrated_cutoff((z_cal/sd_cal).max(axis=1)),
             z/sd, alternative/sd),
        ]
        for name, cutoff, null, alt in methods:
            rejection = null > cutoff
            alt_rejection = alt > cutoff
            fwer = rejection.any(axis=1).mean()
            partial = alt_rejection[:, signals:].any(axis=1).mean()
            power_by_trial = alt_rejection[:, :signals].mean(axis=1)
            yield (df, days, rho, name, cutoff, fwer, partial,
                   power_by_trial.mean(), np.sqrt(fwer*(1-fwer)/reps),
                   power_by_trial.std(ddof=1)/np.sqrt(reps))


if __name__ == "__main__":
    print("df,days,rho,method,cutoff,fwer,partial_fwer,power,fwer_se,power_se")
    for df, days, rho, name, *values in experiment():
        print(f"{df},{days},{rho},{name}," + ",".join(f"{v:.6f}" for v in values))
