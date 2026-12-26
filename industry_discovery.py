"""Chronological validation and joint discovery inference, ending in 2015."""
import argparse
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import norm

from industry_momentum import (START, RULES, parse_archive, targets, backtest,
                               summarize, PathResult)
from studentized_bootstrap import hac_scale

END = np.datetime64("2015-12-31")
VALIDATION_START = np.datetime64("2005-01-01")
VINTAGE = "2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231"
SEED = 20261224
DRAWS = 9999
BLOCKS = (7, 21)
LAG = 6


def hac_t(x, lag=LAG):
    x = np.asarray(x, dtype=float)
    return np.sqrt(x.shape[-2])*x.mean(axis=-2)/hac_scale(x, lag)


def truncated_indices(starts, days, block):
    starts = np.asarray(starts)
    if (days < 1 or block < 1 or block > days or starts.ndim != 2
            or starts.shape[1] != (days+block-1)//block
            or not np.issubdtype(starts.dtype, np.integer)
            or np.any((starts < 0) | (starts >= days))):
        raise ValueError("Invalid circular block starts")
    return ((starts[..., None] + np.arange(block)) % days).reshape(len(starts), -1)[:, :days]


def max_t_null(active, block, rng, draws=DRAWS, lag=LAG, batch=16):
    """Centered joint circular resampling, with a fresh HAC scale each draw."""
    active = np.asarray(active, dtype=float)
    if (active.ndim != 2 or draws < 1 or batch < 1 or not np.isfinite(active).all()):
        raise ValueError("Invalid active-return panel or draw count")
    n = len(active)
    centered = active-active.mean(axis=0)
    maxima = np.empty(draws)
    for i in range(0, draws, batch):
        m = min(batch, draws-i)
        starts = rng.integers(0, n, (m, (n+block-1)//block))
        ix = truncated_indices(starts, n, block)
        maxima[i:i+m] = hac_t(centered[ix], lag).max(axis=-1)
    return maxima


def adjusted_p(observed, maxima):
    """One-sided max-T p-values, with finite Monte Carlo plus-one correction."""
    observed = np.asarray(observed)
    maxima = np.asarray(maxima)
    if maxima.ndim != 1 or not len(maxima) or not np.isfinite(maxima).all():
        raise ValueError("Invalid bootstrap maxima")
    return (1+np.count_nonzero(maxima[:, None] >= observed, axis=0))/(1+len(maxima))


def choose(active, rules=RULES):
    scores = hac_t(active)
    if len(scores) != len(rules):
        raise ValueError("Rule count mismatch")
    idx = min(range(len(rules)), key=lambda i: (-scores[i], rules[i].name))
    return rules[idx], float(scores[idx])


def annual_choices(dates, active, years=range(2005, 2016), rules=RULES):
    """Each January score only through the previous December."""
    choices = {}
    for year in years:
        cutoff = np.datetime64(f"{year}-01-01")
        before = dates < cutoff
        if not before.any() or not np.any(dates >= cutoff):
            raise ValueError("Missing training or evaluation period")
        rule, score = choose(active[before], rules)
        choices[year] = (rule, score, int(before.sum()), str(dates[before][-1]))
    return choices


def switch_schedule(dates, schedules, choices):
    """Choose one actual target at each trade, not a splice of funded returns."""
    result = {}
    for year, (rule, *_rest) in choices.items():
        for day, target in schedules[rule].items():
            if int(str(dates[day])[:4]) == year:
                result[day] = target
    return result


def subset(path, mask):
    return PathResult(*(getattr(path, field)[mask]
                        for field in ("dates", "gross", "net", "turnover", "weights")))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(archive, out):
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != VINTAGE:
        raise ValueError("Archive differs from frozen development vintage")
    dates, returns, meta = parse_archive(archive, END)
    out.mkdir(parents=True, exist_ok=True)
    bs = targets(dates, returns, START)
    schedules = {r: targets(dates, returns, START, r) for r in RULES}
    benchmark = backtest(dates, returns, bs)
    paths = {r: backtest(dates, returns, schedules[r]) for r in RULES}
    active = np.column_stack([paths[r].net-benchmark.net for r in RULES])
    stats = hac_t(active)
    winner, winner_t = choose(active)
    choices = annual_choices(benchmark.dates, active)
    switched = switch_schedule(dates, schedules, choices)
    rows = []
    for cost in (10, 0, 5, 25):
        # Choices fixed at primary 10-bps training cost for all sensitivities.
        dynamic = backtest(dates, returns, switched, VALIDATION_START, cost)
        bench = backtest(dates, returns, bs, VALIDATION_START, cost)
        for year, (rule, score, n, last) in choices.items():
            mask = dynamic.dates.astype("datetime64[Y]") == np.datetime64(str(year))
            rows.append({"period": str(year), "selected_rule": rule.name,
                         "training_t": score, "training_sessions": n,
                         "training_last_date": last, "cost_bps": cost,
                         **summarize(subset(dynamic, mask), subset(bench, mask))})
        rows.append({"period": "2005-2015", "selected_rule": "annual_walk_forward",
                     "training_t": "", "training_sessions": "",
                     "training_last_date": "", "cost_bps": cost,
                     **summarize(dynamic, bench)})
    write_csv(out/"industry_walk_forward.csv", rows)
    p = {}
    for block, seed in zip(BLOCKS, np.random.SeedSequence(SEED).spawn(2)):
        maxima = max_t_null(active, block, np.random.default_rng(seed))
        p[block] = adjusted_p(stats, maxima)
        print(f"Completed {block}-day bootstrap", flush=True)
    discovery = [{"rule": rule.name, **summarize(paths[rule], benchmark),
                  "hac_t": float(stats[i]), "unadjusted_normal_p": float(norm.sf(stats[i])),
                  "max_t_p_7": float(p[7][i]), "max_t_p_21": float(p[21][i]),
                  "frozen_winner": rule == winner}
                 for i, rule in enumerate(RULES)]
    write_csv(out/"industry_discovery_summary.csv", discovery)
    meta.update({"analysis": "discovery and walk-forward only", "seed": SEED,
                 "rng": "SeedSequence.spawn(2), blocks in order [7, 21]",
                 "draws": DRAWS, "hac_lag": LAG, "blocks": list(BLOCKS),
                 "cost_bps": 10, "frozen_winner": winner.name,
                 "winner_hac_t": winner_t, "discovery_end": str(END),
                 "numpy": np.__version__, "reserved_period_analyzed": False,
                 "walk_forward_entry": "Both paths enter from cash on first 2005 close; thereafter continuous",
                 "cost_sensitivity": "Annual rule choices fixed at 10 bps"})
    (out/"industry_discovery_metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.archive, a.output)
