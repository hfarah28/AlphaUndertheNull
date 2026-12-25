"""Leakage-aware industry-momentum backtest, using local French data only."""
import argparse
import csv
import hashlib
import itertools
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOURCE = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "10_Industry_Portfolios_daily_CSV.zip")
COLUMNS = ("NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops",
           "Hlth", "Utils", "Other")
START = np.datetime64("1990-01-01")
DEVELOPMENT_END = np.datetime64("2004-12-31")


@dataclass(frozen=True, order=True)
class Rule:
    lookback: int
    skip: int
    top: int

    @property
    def name(self):
        return f"L{self.lookback:03d}_S{self.skip:02d}_K{self.top}"


RULES = tuple(Rule(*x) for x in itertools.product(
    (63, 126, 189, 252, 378), (0, 21), (3, 5)))


def parse_archive(path, end=DEVELOPMENT_END):
    """Read only value-weighted daily rows in the requested time window."""
    raw = Path(path).read_bytes()
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError("Expected exactly one CSV member")
        lines = z.read(names[0]).decode("latin1").splitlines()
    sections = [i for i, s in enumerate(lines)
                if s.strip().lower() == "average value weighted returns -- daily"]
    if len(sections) != 1:
        raise ValueError("Missing or ambiguous value-weighted daily section")
    index = sections[0] + 1
    while not lines[index].strip():
        index += 1
    header = next(csv.reader([lines[index]]))
    columns = tuple(v.strip() for v in header[1:])
    if columns != COLUMNS:
        raise ValueError(f"Unexpected industry codes: {columns}")
    dates, returns = [], []
    for row in csv.reader(lines[index+1:]):
        if not row or not re.fullmatch(r"\d{8}", row[0].strip()):
            break
        s = row[0].strip()
        date = np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:]}")
        if date > end:
            break
        if date < np.datetime64("1988-01-01"):
            continue
        if len(row) != 11:
            raise ValueError(f"Malformed row on {date}")
        values = np.array([float(v) for v in row[1:]])
        if (not np.isfinite(values).all() or np.isin(values, [-99.99, -999]).any()
                or np.any(values <= -100)):
            raise ValueError(f"Missing or invalid return on {date}")
        dates.append(date)
        returns.append(values / 100.)
    dates, returns = np.asarray(dates, dtype="datetime64[D]"), np.asarray(returns)
    validate_panel(dates, returns)
    if dates[0] > np.datetime64("1988-01-07") or dates[-1] < end-np.timedelta64(7, "D"):
        raise ValueError("Insufficient calendar coverage")
    months = dates.astype("datetime64[M]")
    if np.any(np.diff(np.unique(months)).astype(int) != 1):
        raise ValueError("Missing calendar month")
    meta = {"source": SOURCE, "archive_sha256": hashlib.sha256(raw).hexdigest(),
            "member": names[0], "source_header": lines[0].strip(),
            "first_loaded": str(dates[0]), "last_loaded": str(dates[-1]),
            "loaded_sessions": len(dates), "columns": list(columns)}
    return dates, returns, meta


def validate_panel(dates, returns):
    if (dates.ndim != 1 or returns.shape != (len(dates), len(COLUMNS))
            or len(dates) < 2 or np.isnat(dates).any()
            or np.any(np.diff(dates).astype(int) <= 0)
            or not np.isfinite(returns).all() or np.any(returns <= -1)):
        raise ValueError("Invalid ordered return panel")


def targets(dates, returns, start, rule=None):
    """Signal at prior month-end; targets are executed next session's close."""
    validate_panel(dates, returns)
    months = dates.astype("datetime64[M]")
    execution = np.flatnonzero(months[1:] != months[:-1]) + 1
    logs = np.log1p(returns)
    result = {}
    for trade in execution:
        if dates[trade] < start:
            continue
        if rule is None:
            weight = np.full(len(COLUMNS), .1)
        else:
            end = trade - rule.skip  # exclusive end of signal window
            begin = end - rule.lookback
            if begin < 0 or end <= begin:
                raise ValueError("Insufficient signal warm-up")
            score = logs[begin:end].sum(axis=0)
            order = sorted(range(len(COLUMNS)), key=lambda i: (-score[i], COLUMNS[i]))
            weight = np.zeros(len(COLUMNS))
            weight[order[:rule.top]] = 1 / rule.top
        result[int(trade)] = weight
    return result


@dataclass
class PathResult:
    dates: np.ndarray
    gross: np.ndarray
    net: np.ndarray
    turnover: np.ndarray
    weights: np.ndarray


def backtest(dates, returns, schedule, start=START, cost_bps=10):
    """Old weights earn today's return; fee and rebalance happen at close."""
    validate_panel(dates, returns)
    first = int(np.searchsorted(dates, start))
    if first >= len(dates) or first not in schedule or not 0 <= cost_bps < 5000:
        raise ValueError("Need entry at start and valid cost")
    gross, net, turnover = (np.zeros(len(dates)-first) for _ in range(3))
    weights = np.zeros((len(gross), len(COLUMNS)))
    w = np.zeros(len(COLUMNS))  # initial cash; no return before entry
    for j, i in enumerate(range(first, len(dates))):
        g = float(w @ returns[i])
        drift = w * (1 + returns[i]) / (1 + g)
        change = 0.
        if i in schedule:
            target = np.asarray(schedule[i], dtype=float)
            if (target.shape != w.shape or not np.isfinite(target).all()
                    or (target < 0).any() or not np.isclose(target.sum(), 1)):
                raise ValueError("Invalid fully invested target")
            change = np.abs(target-drift).sum()
            w = target.copy()
        else:
            w = drift
        gross[j], turnover[j] = g, change
        net[j] = (1 + g) * (1 - cost_bps / 10000 * change) - 1
        weights[j] = w
    return PathResult(dates[first:], gross, net, turnover, weights)


def summarize(path, benchmark):
    if not np.array_equal(path.dates, benchmark.dates):
        raise ValueError("Mismatched dates")
    active = path.net-benchmark.net
    te = active.std(ddof=1)*np.sqrt(252)
    return {"sessions": len(active), "annual_active_mean": active.mean()*252,
            "annual_tracking_error": te,
            "information_ratio": active.mean()*252/te if te else None,
            "annual_l1_turnover": path.turnover.sum()*252/len(active),
            "relative_wealth": np.exp(np.log1p(path.net).sum()-np.log1p(benchmark.net).sum())}


def development(archive, output, retrieved):
    dates, returns, meta = parse_archive(archive)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    benchmark_schedule = targets(dates, returns, START)
    schedules = {rule: targets(dates, returns, START, rule) for rule in RULES}
    for cost in (10, 0, 5, 25):
        benchmark = backtest(dates, returns, benchmark_schedule, cost_bps=cost)
        for rule in RULES:
            path = backtest(dates, returns, schedules[rule], cost_bps=cost)
            rows.append({"rule": rule.name, "cost_bps": cost, **summarize(path, benchmark)})
    with (output/"development_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta.update({"retrieved_date": retrieved, "analysis": "development only",
                 "evaluation_start": str(START), "evaluation_end": str(DEVELOPMENT_END),
                 "rules": len(RULES), "cost_bps": [10, 0, 5, 25],
                 "numpy": np.__version__, "raw_data_redistributed": False})
    (output/"development_metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--retrieved", required=True, help="Actual source retrieval date")
    args = p.parse_args()
    development(args.archive, args.output, args.retrieved)
