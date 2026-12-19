"""Combinatorially symmetric cross-validation (CSCV).

Bailey, Borwein, Lopez de Prado and Zhu (2017), section 2.
Returns are fixed candidate P&L histories; CSCV ranks strategies rather
than fitting them. All complementary half-block partitions are enumerated.
"""
import math
from functools import lru_cache
from itertools import combinations
import numpy as np


@lru_cache(maxsize=8)
def split_masks(blocks):
    """Binary training masks including both orientations of each split."""
    if not isinstance(blocks, int) or blocks < 2 or blocks % 2 or blocks > 16:
        raise ValueError("Require an even number of blocks between 2 and 16")
    masks = np.zeros((math.comb(blocks, blocks//2), blocks))
    for i, subset in enumerate(combinations(range(blocks), blocks//2)):
        masks[i, list(subset)] = 1
    masks.setflags(write=False)
    return masks


def sharpe_from_sums(sums, squares, observations):
    """Daily sample Sharpe from sufficient statistics."""
    variance = (squares-sums**2/observations)/(observations-1)
    if np.any(variance <= 0) or np.any(~np.isfinite(variance)):
        raise ValueError("Nonpositive or nonfinite within-split variance")
    return (sums/observations)/np.sqrt(variance)


def rank_winner(training, testing):
    """Select first IS maximizer; average ranks for exact OOS ties."""
    winner = training.argmax(axis=-1)
    selected_is = np.take_along_axis(training, winner[..., None], axis=-1)[..., 0]
    selected_oos = np.take_along_axis(testing, winner[..., None], axis=-1)[..., 0]
    lower = (testing < selected_oos[..., None]).sum(axis=-1)
    equal = (testing == selected_oos[..., None]).sum(axis=-1)
    relative_rank = (1+lower+.5*(equal-1))/(testing.shape[-1]+1)
    logits = np.log(relative_rank)-np.log1p(-relative_rank)
    return winner, selected_is, selected_oos, logits


def cscv(returns, blocks=8):
    """Accept (..., time, strategies) arrays and return all split diagnostics.

    For the Sharpe metric, block sums/squares avoid materializing each
    concatenated time subset. No time-path-dependent metric is implied.
    """
    x = np.asarray(returns, dtype=float)
    masks = split_masks(blocks)
    if x.ndim < 2 or x.shape[-1] < 2 or x.shape[-2] < 4 or x.shape[-2] % blocks:
        raise ValueError("Require >=2 strategies and time divisible by blocks")
    if not np.isfinite(x).all():
        raise ValueError("Returns must be finite")
    days, n = x.shape[-2:]
    b = x.reshape(*x.shape[:-2], blocks, days//blocks, n)
    sums = b.sum(axis=-2)
    squares = (b*b).sum(axis=-2)
    insum = masks @ sums
    insq = masks @ squares
    outsum = sums.sum(axis=-2, keepdims=True)-insum
    outsq = squares.sum(axis=-2, keepdims=True)-insq
    training = sharpe_from_sums(insum, insq, days//2)
    testing = sharpe_from_sums(outsum, outsq, days//2)
    return rank_winner(training, testing)


def chronological(returns):
    """Single first-half selection / second-half evaluation benchmark."""
    half = returns.shape[-2]//2
    a, b = returns[..., :half, :], returns[..., half:, :]
    train = a.mean(axis=-2)/a.std(axis=-2, ddof=1)
    test = b.mean(axis=-2)/b.std(axis=-2, ddof=1)
    return rank_winner(train, test)


def experiment(reps=500, seed=20261219):
    """Paired null, persistent shift, and deterministic regime reversal."""
    days = 240
    settings = [(n, rho) for n in (20, 100) for rho in (0., .9)]
    for (n, rho), stream in zip(settings, np.random.SeedSequence(seed).spawn(len(settings))):
        rng = np.random.default_rng(stream)
        metrics = {(name, blocks): [] for name in ("null", "persistent", "reversal")
                   for blocks in (8, 10)}
        for start in range(0, reps, 32):
            size = min(32, reps-start)
            noise = (np.sqrt(rho)*rng.standard_normal((size, days, 1))
                     + np.sqrt(1-rho)*rng.standard_normal((size, days, n)))
            for name in ("null", "persistent", "reversal"):
                x = noise.copy()
                if name != "null":
                    x[:, :, :2] += 3/np.sqrt(days//2)
                    if name == "reversal":
                        x[:, days//2:, :2] -= 6/np.sqrt(days//2)
                cw, ci, co, cl = chronological(x)
                for blocks in (8, 10):
                    winner, ins, outs, logits = cscv(x, blocks)
                    flagged = (winner < 2).mean(axis=-1) if name != "null" else np.zeros(size)
                    metrics[name, blocks].append(np.column_stack((
                        (logits <= 0).mean(axis=-1), (outs < 0).mean(axis=-1),
                        ins.mean(axis=-1)*np.sqrt(252), outs.mean(axis=-1)*np.sqrt(252),
                        flagged, cl <= 0, co < 0, ci*np.sqrt(252), co*np.sqrt(252))))
        for (name, blocks), batches in metrics.items():
            m = np.concatenate(batches)
            means = m.mean(axis=0)
            # Independent histories, not overlapping CSCV partitions, define MC units.
            se = m.std(axis=0, ddof=1)/np.sqrt(reps)
            yield n, rho, name, blocks, math.comb(blocks, blocks//2), *means, se[0], se[5], *np.quantile(m[:,0], [.1,.5,.9])


if __name__ == "__main__":
    print("candidates,rho,regime,blocks,splits,pbo,oos_loss,is_sr,oos_sr,shifted_selection,chronological_below_median,chronological_loss,chronological_is_sr,chronological_oos_sr,pbo_se,chronological_se,pbo_p10,pbo_p50,pbo_p90")
    for n, rho, name, blocks, splits, *values in experiment():
        print(f"{n},{rho},{name},{blocks},{splits}," + ",".join(f"{v:.6f}" for v in values))
