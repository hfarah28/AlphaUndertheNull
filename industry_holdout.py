"""Evaluate only the frozen industry momentum rule on 2016–2025."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from industry_momentum import START, RULES, parse_archive, targets, backtest, summarize
from industry_discovery import (VINTAGE, SEED, DRAWS, BLOCKS, LAG, hac_t,
                                truncated_indices, subset, write_csv)

HOLDOUT_START = np.datetime64("2016-01-01")
HOLDOUT_END = np.datetime64("2025-12-31")
FROZEN_RULE = "L252_S00_K5"
PRIMARY_COST = 10


def lower_bound(active, block, rng, draws=DRAWS, batch=64):
    """Basic one-sided 95% bound: observed mean minus centered 95% quantile.

    Resampling paired strategy/benchmark rows is equivalent to resampling
    their daily return differences using the same circular time indices.
    """
    x = np.asarray(active, dtype=float)
    if (x.ndim != 1 or len(x) < block or block < 1 or draws < 1 or batch < 1
            or not np.isfinite(x).all()):
        raise ValueError("Invalid bootstrap inputs")
    centered = x-x.mean()
    offsets = np.empty(draws)
    for i in range(0, draws, batch):
        m = min(batch, draws-i)
        starts = rng.integers(0, len(x), (m, (len(x)+block-1)//block))
        offsets[i:i+m] = centered[truncated_indices(starts, len(x), block)].mean(axis=1)
    # Conservative empirical order statistic (ceil((B+1)*.95), one-based).
    rank = int(np.ceil((draws+1)*.95))
    quantile = np.partition(offsets, rank-1)[rank-1] if rank <= draws else np.inf
    return float(x.mean()-quantile)


def frozen_record(metadata_path, summary_path):
    """Check the committed discovery record; do not perform a new search."""
    meta = json.loads(metadata_path.read_text())
    if (meta["frozen_winner"] != FROZEN_RULE or meta["archive_sha256"] != VINTAGE
            or meta["discovery_end"] != "2015-12-31" or meta["cost_bps"] != PRIMARY_COST
            or meta["reserved_period_analyzed"] is not False):
        raise ValueError("Invalid frozen discovery record")
    with summary_path.open(newline="") as f:
        winners = [r for r in csv.DictReader(f) if r["frozen_winner"] == "True"]
    if len(winners) != 1 or winners[0]["rule"] != FROZEN_RULE:
        raise ValueError("Discovery summary winner mismatch")
    row = winners[0]
    if not np.isclose(float(row["hac_t"]), meta["winner_hac_t"], rtol=0, atol=1e-12):
        raise ValueError("Discovery statistic mismatch")
    return meta, row


def evaluate(archive, metadata_path, summary_path, output):
    meta, frozen = frozen_record(metadata_path, summary_path)
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != VINTAGE:
        raise ValueError("Archive differs from frozen discovery vintage")
    rule = next(r for r in RULES if r.name == FROZEN_RULE)
    dates, returns, provenance = parse_archive(archive, HOLDOUT_END)
    strategy_schedule = targets(dates, returns, START, rule)
    benchmark_schedule = targets(dates, returns, START)
    output.mkdir(parents=True, exist_ok=True)
    rows, annual = [], []
    for cost in (PRIMARY_COST, 0, 5, 25):
        strategy = backtest(dates, returns, strategy_schedule, START, cost)
        benchmark = backtest(dates, returns, benchmark_schedule, START, cost)
        discovery = strategy.dates < HOLDOUT_START
        if cost == PRIMARY_COST:
            observed = hac_t((strategy.net-benchmark.net)[discovery, None])[0]
            if not np.isclose(observed, float(frozen["hac_t"]), rtol=0, atol=1e-12):
                raise ValueError("Frozen discovery prefix disagrees")
        keep = ~discovery
        # Slice the continuous paths, never restart holdings at the boundary.
        s, b = subset(strategy, keep), subset(benchmark, keep)
        active = s.net-b.net
        t = float(hac_t(active[:, None])[0])
        child_seeds = np.random.SeedSequence([SEED, 2016]).spawn(2)
        bounds = {block: lower_bound(active, block, np.random.default_rng(child))
                  for block, child in zip(BLOCKS, child_seeds)}
        rows.append({"rule": rule.name, "cost_bps": cost, **summarize(s,b),
                     "hac_t": t, "one_sided_normal_p": float(norm.sf(t)),
                     "annualized_lower_95_7": 252*bounds[7],
                     "annualized_lower_95_21": 252*bounds[21]})
        for year in range(2016,2026):
            selected = s.dates.astype("datetime64[Y]") == np.datetime64(str(year))
            annual.append({"year":year, "cost_bps":cost,
                           **summarize(subset(s,selected),subset(b,selected))})
    write_csv(output/"industry_holdout_summary.csv",rows)
    write_csv(output/"industry_holdout_annual.csv",annual)
    primary = rows[0]
    discovery_p = float(frozen["max_t_p_7"])
    provenance.update({"analysis":"reserved historical evaluation of frozen rule only",
                       "rule":FROZEN_RULE, "start":str(HOLDOUT_START), "end":str(HOLDOUT_END),
                       "discovery_record_sha256":hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                       "discovery_summary_sha256":hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                       "seed_sequence":[SEED,2016], "draws":DRAWS,
                       "blocks":list(BLOCKS), "hac_lag":LAG,
                       "bootstrap":"centered paired circular basic lower bound, ceil((B+1)*.95)",
                       "continuous_positions":True, "primary_cost_bps":PRIMARY_COST,
                       "discovery_adjusted_p":discovery_p,
                       "discovery_criterion_pass":discovery_p<=.05,
                       "holdout_hac_test_pass":primary["one_sided_normal_p"]<=.05,
                       "holdout_lower_bound_pass":primary["annualized_lower_95_7"]>0,
                       "combined_criterion_pass":discovery_p<=.05 and primary["annualized_lower_95_7"]>0,
                       "numpy":np.__version__})
    (output/"industry_holdout_metadata.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--discovery-metadata",type=Path,default=Path("industry_discovery_metadata.json"))
    p.add_argument("--discovery-summary",type=Path,default=Path("industry_discovery_summary.csv"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    evaluate(a.archive,a.discovery_metadata,a.discovery_summary,a.output)
