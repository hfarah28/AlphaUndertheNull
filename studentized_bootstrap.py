"""Paired fixed-scale versus fully re-studentized circular max-T study."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm

from heavy_tails import calibrated_cutoff


def hac_scale(x, lag=6):
    """Bartlett HAC scale via zero-padded sliding sums; no silent flooring."""
    x = np.asarray(x, dtype=float)
    days = x.shape[-2]
    if not 0 <= lag < days or not np.isfinite(x).all():
        raise ValueError("Invalid HAC inputs")
    centered = x - x.mean(axis=-2, keepdims=True)
    pad = [(0, 0)] * x.ndim
    pad[-2] = (lag+1, lag)
    prefix = np.cumsum(np.pad(centered, pad), axis=-2)
    width = lag+1
    windows = prefix[..., width:, :] - prefix[..., :-width, :]
    variance = (windows**2).sum(axis=-2)/(days*width)
    if np.any(variance <= 0) or not np.isfinite(variance).all():
        raise ValueError("Degenerate or invalid HAC scale; aborting inference")
    return np.sqrt(variance)


def circular_indices(starts, days, block):
    """Expand shared circular block starts to time indices."""
    starts = np.asarray(starts)
    if (starts.ndim != 2 or block < 1 or days % block
            or starts.shape[1] != days//block or np.any(starts < 0)
            or np.any(starts >= days) or not np.issubdtype(starts.dtype, np.integer)):
        raise ValueError("Invalid circular block starts")
    return ((starts[..., None] + np.arange(block)) % days).reshape(len(starts), days)


def paired_maxima(path, starts, block, lag=6, batch=64):
    """Use exactly the same joint resamples for both maximum statistics."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or batch < 1 or len(starts) < 1:
        raise ValueError("Invalid bootstrap inputs")
    days = len(path)
    scale = hac_scale(path, lag)
    centered = path - path.mean(axis=0)
    fixed, studentized = [], []
    for start in range(0, len(starts), batch):
        draws = centered[circular_indices(starts[start:start+batch], days, block)]
        numerator = np.sqrt(days)*draws.mean(axis=-2)
        fixed.append((numerator/scale).max(axis=-1))
        studentized.append((numerator/hac_scale(draws, lag)).max(axis=-1))
    return np.concatenate(fixed), np.concatenate(studentized)


def simulate(rng, reps, phi, structure, df, days=252, burn=500):
    """Twenty unit-variance AR(1) series with shared-scale innovations."""
    if structure not in ("uniform", "clustered") or not -1 < phi < 1:
        raise ValueError("Unknown dependence setting")
    shape = (reps, days+burn, 20)
    global_factor = rng.standard_normal((*shape[:2], 1))
    noise = rng.standard_normal(shape)
    if structure == "uniform":
        innovations = np.sqrt(.5)*global_factor + np.sqrt(.5)*noise
    else:
        groups = np.repeat(rng.standard_normal((*shape[:2], 4)), 5, axis=-1)
        innovations = np.sqrt(.1)*global_factor + np.sqrt(.6)*groups + np.sqrt(.3)*noise
    if math.isfinite(df):
        innovations *= np.sqrt((df-2)/rng.chisquare(df, (*shape[:2], 1)))
    return lfilter([np.sqrt(1-phi**2)], [1, -phi], innovations, axis=1)[:, burn:, :]


def wilson(count, n):
    z = norm.ppf(.975)
    p = count/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0., center-half), min(1., center+half)


def metrics(numerator, scale, cutoff, shifted=3, effect=2.):
    observed = numerator/scale
    alt = numerator.copy()
    alt[:shifted] += effect
    rejected = alt/scale > cutoff
    return (float((observed > cutoff).any()), float(rejected[shifted:].any()),
            float(rejected[:shifted].any()), rejected[:shifted].mean())


def paired_interval(cells, seed, draws=5000):
    """Resample paired outer paths within each cell, not bootstrap draws."""
    rng = np.random.default_rng(seed)
    deltas = np.zeros(draws)
    point = 0.
    for outcomes in cells:
        point += abs(outcomes[:, 1].mean()-.05)-abs(outcomes[:, 0].mean()-.05)
        for start in range(0, draws, 100):
            ix = rng.integers(0, len(outcomes), (min(100, draws-start), len(outcomes)))
            rates = outcomes[ix].mean(axis=1)
            deltas[start:start+len(rates)] += np.abs(rates[:, 1]-.05)-np.abs(rates[:, 0]-.05)
    return [point/len(cells), *np.quantile(deltas/len(cells), [.025, .975])]


SETTINGS = tuple((df, phi, structure) for df in (math.inf, 5)
                 for phi in (0., .3) for structure in ("uniform", "clustered"))
BLOCKS = (7, 21)
METHODS = ("fixed", "studentized", "hac_bonferroni", "oracle")


def run_cell(index, reps, boot, calibration, seed):
    """One independent cell; preserve the original seed streams and loop order."""
    df, phi, structure = SETTINGS[index]
    stream = np.random.SeedSequence(seed).spawn(len(SETTINGS))[index]
    cal_seed, data_seed, draw_seed = stream.spawn(3)
    cal_rng, rng, brng = map(np.random.default_rng, (cal_seed, data_seed, draw_seed))
    maxima = []
    for i in range(0, calibration, 32):
        x = simulate(cal_rng, min(32, calibration-i), phi, structure, df)
        maxima.extend((np.sqrt(252)*x.mean(axis=1)/hac_scale(x)).max(axis=1))
    oracle = calibrated_cutoff(maxima)
    outcomes = np.empty((len(BLOCKS), len(METHODS), reps, 4))
    bonferroni = norm.isf(.05/20)
    for start in range(0, reps, 16):
        paths = simulate(rng, min(16, reps-start), phi, structure, df)
        for offset, path in enumerate(paths):
            num = np.sqrt(252)*path.mean(axis=0)
            scale = hac_scale(path)
            for bi, block in enumerate(BLOCKS):
                starts = brng.integers(0, 252, (boot, 252//block))
                fixed, studentized = paired_maxima(path, starts, block)
                cutoffs = (calibrated_cutoff(fixed), calibrated_cutoff(studentized),
                           bonferroni, oracle)
                for mi, cutoff in enumerate(cutoffs):
                    outcomes[bi, mi, start+offset] = metrics(num, scale, cutoff)
    return outcomes


def write_summary(outcomes, reps, boot, calibration, seed, out, runtime):
    """Aggregate complete cells in canonical order; retain matched outer paths."""
    if len(outcomes) != len(SETTINGS):
        raise ValueError("All eight cells are required")
    rows, cells = [], {block: [] for block in BLOCKS}
    for (df, phi, structure), cell in zip(SETTINGS, outcomes):
        if cell.shape != (len(BLOCKS), len(METHODS), reps, 4):
            raise ValueError("Unexpected cell dimensions")
        if not np.isfinite(cell).all() or np.any((cell < 0) | (cell > 1)):
            raise ValueError("Invalid cell outcomes")
        for bi, block in enumerate(BLOCKS):
            cells[block].append(np.column_stack([cell[bi, mi, :, 0]
                                                 for mi in (0, 1)]))
            for mi, name in enumerate(METHODS):
                a = cell[bi, mi]
                means = a.mean(axis=0)
                rows.append([df, phi, structure, block, name, reps, boot, *means,
                             *wilson(a[:, 0].sum(), reps), *wilson(a[:, 1].sum(), reps),
                             *wilson(a[:, 2].sum(), reps), a[:, 3].std(ddof=1)/np.sqrt(reps)])
    out.mkdir(parents=True, exist_ok=True)
    with (out/"summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow("df phi structure block method reps boot fwer partial_fwer any_true power fwer_lo fwer_hi partial_lo partial_hi any_true_lo any_true_hi power_se".split())
        w.writerows(rows)
    result = {"seed": seed, "reps": reps, "boot": boot, "oracle_calibration": calibration,
              "paired_error_change": {str(b): paired_interval(cells[b], seed+b) for b in cells},
              "runtime_seconds": runtime}
    (out/"metadata.json").write_text(json.dumps(result, indent=2)+"\n")


def run(reps, boot, calibration, seed, out):
    start_clock = perf_counter()
    outcomes = []
    for index, setting in enumerate(SETTINGS):
        outcomes.append(run_cell(index, reps, boot, calibration, seed))
        print(f"Finished {setting}", flush=True)
    write_summary(outcomes, reps, boot, calibration, seed, out,
                  perf_counter()-start_clock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(2000 if args.full else 100, 999 if args.full else 99,
        10000 if args.full else 2000, 20261221, args.output)

