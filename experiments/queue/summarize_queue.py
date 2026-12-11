"""Validate paired queue runs and summarize differences by time block."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from replay_queue import DEADLINE, FIXED, MODES, REQUEST, ROOT
from summarize import block_draws


FIELDS = ("mse_fixed", "mse_moving", "mse_raw", "loss", "fresh", "busy", "started",
          "censored", "canceled", "unfinished", "gradient_norm", "reference_shift", "bias_moving")
MSE_FIELDS = FIELDS[:3]


def read_runs(path):
    data = defaultdict(list)
    paired = {}
    seen_keys = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mode, block, seed = row["mode"], int(row["block"]), int(row["seed"])
            key = mode, block, seed
            assert key not in seen_keys, (path.name, key)
            seen_keys.add(key)
            natural, visible, fresh, started, censored = (
                int(row[field]) for field in ("natural", "seen", "fresh", "started", "censored"))
            assert 0 <= censored <= started <= int(row["budget"])
            assert censored == int(row["canceled"]) + int(row["unfinished"])
            assert 0 <= int(row["unfinished"]) <= 1
            assert 0 <= fresh <= min(started - censored, REQUEST - natural) and visible == natural + fresh
            assert 0 <= float(row["busy"]) <= DEADLINE + 1e-12
            signature = (natural, row["load"], row["gradient_norm"], row["reference_shift"], row["true_mean"])
            assert paired.setdefault((block, seed), signature) == signature, (path.name, key)
            data[mode, block].append(row)
    for block, seed in paired:
        assert all((mode, block, seed) in seen_keys for mode in MODES)
    return data, paired


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def compare_mse(actual, ref, resamples):
    reduction = 100 * (1 - actual.mean() / ref.mean())
    draw = 100 * (1 - actual[resamples].mean(1) / ref[resamples].mean(1))
    return float(reduction), interval(draw)


def summarize(path):
    data, paired = read_runs(path)
    blocks = sorted({block for block, _ in paired})
    sample = data[MODES[0], blocks[0]][0]
    runs = {seed for _, seed in paired}
    assert len(paired) == len(blocks) * len(runs)
    cases = {"all": blocks}
    if sample["case"] == "switch":
        cases |= {load: [block for block in blocks if data[MODES[0], block][0]["load"] == load]
                  for load in ("ample", "tight")}
    for partition, subset in cases.items():
        if not subset:
            continue
        indices = block_draws(len(subset))
        means = {
            mode: {field: np.array([np.mean([float(row[field]) for row in data[mode, block]])
                                   for block in subset]) for field in FIELDS}
            for mode in MODES
        }
        fixed_best = min(FIXED, key=lambda mode: means[mode]["mse_moving"].mean())
        metrics = {}
        for mode, series in means.items():
            result = {field: float(array.mean()) for field, array in series.items()}
            for field in MSE_FIELDS:
                point, bounds = compare_mse(series[field], means["refill"][field], indices)
                result[field + "_reduction"] = point
                result[field + "_ci"] = bounds
            point, bounds = compare_mse(series["mse_moving"],
                                        means["history"]["mse_moving"], indices)
            result["vs_history_reduction"] = point
            result["vs_history_ci"] = bounds
            result["vs_best_fixed_reduction"] = 100 * (
                1 - series["mse_moving"].mean() / means[fixed_best]["mse_moving"].mean())
            delta = series["loss"] - means["refill"]["loss"]
            result["loss_delta"] = float(delta.mean())
            result["loss_delta_ci"] = interval(delta[indices].mean(1))
            rows = [row for block in subset for row in data[mode, block]]
            counts = Counter(row["timing"] for row in rows)
            result["timing_counts"] = dict(counts)
            result["wait_share"] = counts["wait"] / len(rows)
            result["fresh_delta"] = float(result["fresh"] - means["refill"]["fresh"].mean())
            if rows[0]["mean_duration"]:
                errors = np.array([float(row["mean_duration"]) / float(row["true_mean"]) - 1
                                   for row in rows])
                result["duration_error_pct"] = float(100 * errors.mean())
                result["duration_mae_pct"] = float(100 * np.abs(errors).mean())
            metrics[mode] = result
        settings = {key: sample[key] for key in ("stream", "fold", "case")}
        yield settings | {"budget": int(sample["budget"]), "subset": partition, "windows": len(subset),
                          "seeds": len(runs), "source": path.name, "best_fixed": fixed_best,
                          "modes": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=("earlier", "final"))
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    parser.add_argument("--name", default="summary")
    args = parser.parse_args()
    paths = sorted(args.input.glob(f"{args.fold or '*'}_*.csv.gz"))
    if not paths:
        parser.error("no replay files found")
    result = [row for path in paths for row in summarize(path)]
    destination = args.input / args.name
    destination.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = [{key: value for key, value in report.items() if key != "modes"} | {"mode": mode} | values
            for report in result for mode, values in report["modes"].items()]
    with destination.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    all_rows = [row for row in result if row["subset"] == "all"]
    records = sum(r["windows"] * r["seeds"] * len(MODES) for r in all_rows)
    print(f"Validated {len(paths)} replay files, {records:,} policy-window rows")


if __name__ == "__main__":
    main()
