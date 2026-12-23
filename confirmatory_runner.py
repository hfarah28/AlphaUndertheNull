"""Resumable, independently runnable cells for the prespecified bootstrap study.

Each cell saves matched outer-path outcomes, not just marginal rejection rates.
Aggregation refuses missing, stale, or malformed shards.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import scipy

import studentized_bootstrap as model
import heavy_tails

FULL = (2000, 999, 10000, 20261221)
SMOKE = (100, 99, 2000, 20261221)


def protocol(config):
    # Bind results to the simulation, cutoff implementation and runner source.
    files = (Path(model.__file__), Path(heavy_tails.__file__), Path(__file__))
    return {"config": list(config), "shape": [2, 4, config[0], 4],
            "source": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "numpy": np.__version__, "scipy": scipy.__version__}


def validate_cell(outcomes, config):
    if outcomes.shape != (2, 4, config[0], 4):
        raise ValueError("Unexpected shard shape")
    if not np.isfinite(outcomes).all() or not np.isin(outcomes[..., :3], (0, 1)).all():
        raise ValueError("Invalid binary outcomes")
    if not np.isin(outcomes[..., 3], (0, 1/3, 2/3, 1)).all():
        raise ValueError("Invalid per-signal power")
    if not np.array_equal(outcomes[..., 2], outcomes[..., 3] > 0):
        raise ValueError("Inconsistent signal detection")
    # Bonferroni and oracle do not depend on the block length.
    if not np.array_equal(outcomes[0, 2:], outcomes[1, 2:]):
        raise ValueError("Block-invariant comparator mismatch")


def load_cell(directory, index, config):
    path = directory / f"cell_{index}.npz"
    with np.load(path, allow_pickle=False) as shard:
        metadata = json.loads(str(shard["metadata"].item()))
        outcomes = shard["outcomes"]
    if metadata["protocol"] != protocol(config) or metadata["index"] != index:
        raise ValueError(f"Protocol or index mismatch: {path}")
    elapsed = metadata["elapsed_seconds"]
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid shard runtime")
    validate_cell(outcomes, config)
    return outcomes, elapsed


def save_cell(directory, index, config):
    if not 0 <= index < len(model.SETTINGS):
        raise ValueError("Unknown cell index")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"cell_{index}.npz"
    if path.exists():
        load_cell(directory, index, config)
        print(f"Validated existing {path}; skipping", flush=True)
        return
    start = perf_counter()
    outcomes = model.run_cell(index, *config)
    validate_cell(outcomes, config)
    metadata = {"protocol": protocol(config), "index": index,
                "elapsed_seconds": perf_counter()-start}
    # Atomic rename prevents an interrupted write from looking complete.
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, outcomes=outcomes, metadata=json.dumps(metadata))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)
    print(f"Completed {path} in {metadata['elapsed_seconds']:.2f}s", flush=True)


def aggregate(directory, config):
    loaded = [load_cell(directory, index, config) for index in range(len(model.SETTINGS))]
    outcomes, elapsed = zip(*loaded)
    # Sum of per-job computation times, not elapsed wall time for parallel jobs.
    model.write_summary(outcomes, *config, directory, sum(elapsed))
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update({"runtime_definition": "sum of cell elapsed times (not parallel wall time)",
                     "cell_elapsed_seconds": list(elapsed), "protocol": protocol(config)})
    metadata_path.write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Use preliminary configuration")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell", type=int, choices=range(len(model.SETTINGS)))
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    config = SMOKE if args.smoke else FULL
    if args.cell is not None:
        save_cell(args.output, args.cell, config)
    elif args.all:
        for index in range(len(model.SETTINGS)):
            save_cell(args.output, index, config)
        aggregate(args.output, config)
    else:
        aggregate(args.output, config)
