"""Aggregate seeds within each time block and report paired block intervals."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from run import MODES, REQUEST
from schedule import DEADLINE, SLOTS


ROOT = Path(__file__).resolve().parent
METRICS = (
    "loss", "loss_lead_1", "loss_lead_3", "mse", "bias_intercept", "seen", "natural",
    "fresh", "accelerated", "requested", "busy", "no_gain_work", "stopped", "unfinished",
    "minimum", "predicted_capacity", "early_capacity",
)
REFERENCE = "refill"
RATIO_BASE_INDEX = METRICS.index("mse")
LOSS_INDEX = METRICS.index("loss")


def block_draws(count, span=5, draws=3000):
    rng = np.random.default_rng(16587)
    starts = rng.integers(count, size=(draws, (count + span - 1) // span))
    return ((starts[:, :, None] + np.arange(span)) % count).reshape(draws, -1)[:, :count]


def summarize(filename):
    values = defaultdict(list)
    settings = None
    schedules = defaultdict(Counter)
    records = set()
    natural_counts = {}
    with gzip.open(filename, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = row["mode"], int(row["block"])
            record = (*key, int(row["seed"]))
            if record in records:
                raise ValueError(f"Duplicate row: {filename} {record}")
            records.add(record)
            values[key].append([float(row[k]) for k in METRICS])
            natural, fresh, seen, accelerated, started = (
                int(row[k]) for k in ("natural", "fresh", "seen", "accelerated", "requested"))
            if natural_counts.setdefault(record[1:], natural) != natural:
                raise ValueError(f"Unpaired natural returns: {filename} {record}")
            expected = 0 if row["mode"] == "mature_only" else natural + fresh
            if not (0 <= fresh <= accelerated <= started <= SLOTS
                    and 0 <= seen == expected <= REQUEST
                    and 0 <= float(row["no_gain_work"]) <= float(row["busy"]) <= DEADLINE + 1e-10):
                raise ValueError(f"Budget or label accounting error: {filename} {record}")
            if row["mode"] in ("adaptive", "guarded"):
                schedules[row["mode"]][row["schedule"]] += 1
            settings = {key: row[key] for key in ("stream", "fold", "case", "estimator")}
    if not records:
        raise ValueError(f"Empty replay: {filename}")
    blocks = sorted({key[1] for key in values})
    replicate_counts = {len(rows) for rows in values.values()}
    if set(values) != {(mode, block) for mode in MODES for block in blocks} or len(replicate_counts) != 1:
        raise ValueError(f"Unpaired replay: {filename}")

    indices = block_draws(len(blocks))
    block_means = {mode: np.array([np.mean(values[mode, block], axis=0) for block in blocks])
                   for mode in MODES}
    rows = {}
    reference = block_means[REFERENCE]
    for mode, series in block_means.items():
        base_mse = reference[:, RATIO_BASE_INDEX]
        own_mse = series[:, RATIO_BASE_INDEX]
        loss_diff = series[:, LOSS_INDEX] - reference[:, LOSS_INDEX]
        replicates_mse = 100 * (1 - own_mse[indices].mean(1) / base_mse[indices].mean(1))
        replicates_loss = loss_diff[indices].mean(1)
        rows[mode] = dict(zip(METRICS, series.mean(0).tolist())) | {
            "mse_reduction_pct": 100 * (1 - own_mse.mean() / base_mse.mean()),
            "mse_reduction_ci": np.quantile(replicates_mse, [0.025, 0.975]).tolist(),
            "loss_delta": loss_diff.mean(),
            "loss_delta_ci": np.quantile(replicates_loss, [0.025, 0.975]).tolist(),
            "lead_1_delta": (series[:, 1] - reference[:, 1]).mean(),
            "lead_3_delta": (series[:, 2] - reference[:, 2]).mean(),
        }
    return settings | {
        "file": filename.name, "windows": len(blocks), "seeds": replicate_counts.pop(),
        "timing_choices": {mode: dict(counts) for mode, counts in schedules.items()}, "methods": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--fold", choices=("earlier", "final"))
    parser.add_argument("--prefix", default="summary")
    args = parser.parse_args()
    pattern = f"{args.fold}_*.csv.gz" if args.fold else "*.csv.gz"
    reports = [summarize(path) for path in sorted(args.results.glob(pattern))]
    if not reports:
        parser.error("no replay files match")
    prefix = args.results / args.prefix
    prefix.with_suffix(".json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = None
        for report in reports:
            config = {k: v for k, v in report.items() if k not in ("methods", "timing_choices")}
            for mode, data in report["methods"].items():
                row = config | {"mode": mode} | data
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
    print(f"Summarized {len(reports)} paired replay files.")


if __name__ == "__main__":
    main()
