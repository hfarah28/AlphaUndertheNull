"""Replicate Bailey & Lopez de Prado (2014), equations 1, 2 and 9.

Sharpe ratios are per observation, not annualized. All probabilities
are approximate normal-CDF confidence scores, not posterior probabilities.
"""
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
from heavy_tails import calibrated_cutoff


def expected_maximum(trials):
    """Approximate E[max of independent standard normals]; paper eq. 1.

    The approximation is motivated by large N. Set N=1 exactly to zero
    and interpolate between 1 and 2 for fractional effective trial counts.
    """
    trials = np.asarray(trials, dtype=float)
    if np.any(~np.isfinite(trials)) or np.any(trials < 1):
        raise ValueError("Trial counts must be finite and >= 1")
    safe = np.maximum(trials, 2)
    approx = ((1-np.euler_gamma)*norm.isf(1/safe)
              + np.euler_gamma*norm.isf(1/(safe*math.e)))
    return approx*np.minimum(trials-1, 1)


def effective_trials(candidates, rho):
    """Paper appendix 3 interpolation, for nonnegative equicorrelation."""
    rho = np.asarray(rho)
    if candidates < 1 or np.any(~np.isfinite(rho)) or np.any((rho < 0) | (rho > 1)):
        raise ValueError("Require positive candidates and rho in [0,1]")
    return rho + (1-rho)*candidates


def probabilistic_sharpe(sr, benchmark, days, skew, kurt):
    """Equation 2 with Pearson (not excess) kurtosis and daily Sharpe."""
    if days < 2:
        raise ValueError("Require at least two observations")
    sr, benchmark, skew, kurt = np.broadcast_arrays(sr, benchmark, skew, kurt)
    radicand = 1-skew*sr+(kurt-1)*sr**2/4
    if np.any(~np.isfinite(radicand)) or np.any(radicand <= 0):
        raise ValueError("Invalid moment combination")
    return ndtr((sr-benchmark)*np.sqrt(days-1)/np.sqrt(radicand))


def scores(sr, trial_sd, trials, days, skew, kurt):
    """Deflated Sharpe using the zero-mean null benchmark in equation 2."""
    if np.any(~np.isfinite(trial_sd)) or np.any(np.asarray(trial_sd) < 0):
        raise ValueError("Trial Sharpe standard deviation must be nonnegative")
    return probabilistic_sharpe(sr, trial_sd*expected_maximum(trials),
                                days, skew, kurt)


def sample(rng, reps, days, n, rho, df, batch=128):
    """Yield means, sample SDs, standardized residuals and estimated rho."""
    for start in range(0, reps, batch):
        size = min(batch, reps-start)
        x = (np.sqrt(rho)*rng.standard_normal((size, days, 1))
             + np.sqrt(1-rho)*rng.standard_normal((size, days, n)))
        if math.isfinite(df):
            x *= np.sqrt((df-2)/rng.chisquare(df, (size, days, 1)))
        mean = x.mean(axis=1)
        centered = x-mean[:, None, :]
        rms = np.sqrt((centered**2).mean(axis=1))
        standardized = centered/rms[:, None, :]
        # Average off-diagonal Pearson correlation without forming N x N matrices.
        corr = ((standardized.sum(axis=2)**2).mean(axis=1)-n)/(n*(n-1))
        yield mean, rms*np.sqrt(days/(days-1)), standardized, np.clip(corr, 0, 1)


def experiment(reps=3000, calibration=3000, seed=20261218):
    """Evaluate selected-winner acceptance under global and sparse nulls.

    Simulated calibration uses the true generator; it is an oracle benchmark,
    not a deployable trading method. Alternative shifts two candidate means
    by 3/sqrt(days), with paired innovations and unchanged centered moments.
    """
    settings = [(n, days, rho, df) for n in (20, 100) for days in (63, 126)
                for rho in (0., .9) for df in (math.inf, 5)]
    for (n, days, rho, df), stream in zip(settings, np.random.SeedSequence(seed).spawn(len(settings))):
        cal_seed, test_seed = stream.spawn(2)
        maxima = np.concatenate([(mean/sd).max(axis=1) for mean, sd, _, _ in
                                  sample(np.random.default_rng(cal_seed), calibration, days, n, rho, df)])
        cutoff = calibrated_cutoff(maxima)
        methods = ("psr", "dsr_all", "dsr_effective", "oracle_max_sr")
        counts = {(k, name): [] for k in (0, 2) for name in methods}
        diagnostics = {k: [] for k in (0, 2)}
        for mean, sd, standardized, corr in sample(np.random.default_rng(test_seed), reps, days, n, rho, df):
            eff = effective_trials(n, corr)
            for k in (0, 2):
                sr = mean/sd
                sr[:, :k] += 3/(np.sqrt(days)*sd[:, :k])
                winner = sr.argmax(axis=1)
                selected = sr[np.arange(len(sr)), winner]
                residual = standardized[np.arange(len(sr)), :, winner]
                skew, kurt = (residual**3).mean(axis=1), (residual**4).mean(axis=1)
                spread = sr.std(axis=1, ddof=1)
                decisions = (
                    probabilistic_sharpe(selected, 0., days, skew, kurt) >= .95,
                    scores(selected, spread, n, days, skew, kurt) >= .95,
                    scores(selected, spread, eff, days, skew, kurt) >= .95,
                    selected > cutoff,
                )
                for name, accept in zip(methods, decisions):
                    counts[k, name].append(np.column_stack((accept, accept & (winner >= k),
                                                          accept & (winner < k))))
                diagnostics[k].append(np.column_stack((selected*np.sqrt(252), eff)))
        for (k, name), batches in counts.items():
            data = np.concatenate(batches)
            diag = np.concatenate(diagnostics[k]).mean(axis=0)
            rates = data.mean(axis=0)
            se = data.std(axis=0, ddof=1)/np.sqrt(reps)
            yield n, days, rho, df, k, name, *rates, se[1], se[2], *diag


if __name__ == "__main__":
    print("candidates,days,rho,df,signals,method,acceptance,false_acceptance,true_acceptance,false_se,true_se,mean_winner_annualized_sr,mean_effective_trials")
    for n, days, rho, df, k, name, *values in experiment():
        print(f"{n},{days},{rho},{df},{k},{name}," + ",".join(f"{v:.6f}" for v in values))
