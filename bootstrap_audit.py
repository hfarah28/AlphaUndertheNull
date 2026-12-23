"""Archive and verify the paired global-null indicators for the full study."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from confirmatory_runner import FULL, load_cell
from studentized_bootstrap import BLOCKS, SETTINGS, paired_interval


def export_pairs(shards, destination):
    """Save exact path order in two bit-packed hex vectors per cell/block."""
    with destination.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell", "df", "phi", "structure", "block", "reps",
                         "fixed_rejections_hex", "studentized_rejections_hex"])
        for index, setting in enumerate(SETTINGS):
            data, _ = load_cell(shards, index, FULL)
            for bi, block in enumerate(BLOCKS):
                packed = [np.packbits(data[bi, mi, :, 0].astype(np.uint8),
                                      bitorder="big").tobytes().hex()
                          for mi in (0, 1)]
                writer.writerow([index, *setting, block, FULL[0], *packed])


def audit(pairs, summary, metadata):
    """Check calibration estimates and reproduce the original paired intervals."""
    metadata = json.loads(metadata.read_text())
    if [metadata[k] for k in ("reps", "boot", "oracle_calibration", "seed")] != list(FULL):
        raise ValueError("Not the full prespecified experiment")
    with summary.open(newline="") as f:
        rows = list(csv.DictReader(f))
    observed = {}
    for row in rows:
        if row["method"] in ("fixed", "studentized"):
            key = (float(row["df"]), float(row["phi"]), row["structure"],
                   int(row["block"]), row["method"])
            if key in observed or int(row["reps"]) != FULL[0] or int(row["boot"]) != FULL[1]:
                raise ValueError("Duplicate or incompatible summary row")
            observed[key] = float(row["fwer"])
    if len(observed) != 32:
        raise ValueError("Incomplete summary")
    cells = {b: {} for b in BLOCKS}
    with pairs.open(newline="") as f:
        for row in csv.DictReader(f):
            i, block, n = (int(row[k]) for k in ("cell", "block", "reps"))
            setting = (float(row["df"]), float(row["phi"]), row["structure"])
            if (not 0 <= i < len(SETTINGS) or setting != SETTINGS[i]
                    or block not in BLOCKS or i in cells[block] or n != FULL[0]):
                raise ValueError("Invalid or duplicate pair row")
            columns = []
            for method in ("fixed", "studentized"):
                raw = bytes.fromhex(row[f"{method}_rejections_hex"])
                if len(raw) != n // 8:
                    raise ValueError("Wrong packed indicator length")
                indicator = np.unpackbits(np.frombuffer(raw, dtype=np.uint8),
                                          bitorder="big")
                if indicator.mean() != observed[(*setting, block, method)]:
                    raise ValueError("FWER does not match archived indicators")
                columns.append(indicator)
            cells[block][i] = np.column_stack(columns)
    results = {}
    for block in BLOCKS:
        if set(cells[block]) != set(range(len(SETTINGS))):
            raise ValueError("Missing paired cell")
        ordered = [cells[block][i] for i in range(len(SETTINGS))]
        interval = paired_interval(ordered, FULL[3]+block)
        np.testing.assert_allclose(interval, metadata["paired_error_change"][str(block)],
                                   rtol=0, atol=1e-15)
        results[str(block)] = interval
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-from", type=Path, help="Directory containing all eight NPZ shards")
    p.add_argument("--pairs", type=Path, default=Path("bootstrap_full_paired.csv"))
    p.add_argument("--summary", type=Path, default=Path("bootstrap_full_summary.csv"))
    p.add_argument("--metadata", type=Path, default=Path("bootstrap_full_metadata.json"))
    args = p.parse_args()
    if args.export_from is not None:
        export_pairs(args.export_from, args.pairs)
    print(json.dumps(audit(args.pairs, args.summary, args.metadata), indent=2))
