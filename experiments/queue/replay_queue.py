"""Replay paired queue policies with a policy-independent reference model and service telemetry."""

import argparse
from collections import deque
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from queue_clock import ServiceHistory, decide, serve

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "frozen_reference"))
from run import (
    DEADLINE, MATURITY, PENALTY, REQUEST, SCENARIOS, SOURCES, STEP, WIDTH, History,
    assessment_start, fit_logistic, label_residual, loss, real, return_probability, windows,
)


CHECKPOINT = DEADLINE / 2
BUDGETS = (4, 6, 8)
CASES = ("ample", "medium", "tight", "long_tail", "switch")
FIXED = ("refill", "wait", "split")
ESTIMATED = {"history": 1.0, "under": 0.7, "over": 1.3}
MODES = (*FIXED, *ESTIMATED, "known_mean")


@dataclass
class Cohort:
    x: np.ndarray
    y: np.ndarray
    proxy: np.ndarray
    groups: np.ndarray
    late: np.ndarray
    used: dict


@lru_cache(maxsize=len(SOURCES))
def initial_state(name):
    source = real(name)
    x, y = source.x, source.y
    initial = fit_logistic(x[:source.warm], y[:source.warm])
    logit = x @ initial
    probability = expit(logit)
    cuts = np.quantile(probability[:source.warm], [0.25, 0.5, 0.75])
    groups = np.searchsorted(cuts, probability, side="right")
    return source, x, y, initial, probability, expit(logit + 0.35), groups


def advance_reference(weight, initial, x, y):
    return weight - STEP * (x.T @ (expit(x @ weight) - y) / len(y)
                            + PENALTY * (weight - initial))


def diagnose(xx, yy, requested, visible, probabilities, prior, moving, fixed_truth):
    observed = requested[visible]
    truth = xx.T @ (probabilities - yy) / WIDTH
    prior_estimate = label_residual(xx[requested], prior[requested], yy[requested], visible)
    moving_estimate = label_residual(xx[requested], moving[requested], yy[requested], visible)
    fixed_error = prior_estimate - fixed_truth
    moving_error = moving_estimate - xx.T @ (moving - yy) / WIDTH
    if len(observed):
        raw_error = xx[observed].T @ (probabilities[observed] - yy[observed]) / len(observed) - truth
    else:
        raw_error = fixed_error
    return truth, prior_estimate, fixed_error, moving_error, raw_error


def replay(name, fold, seed, case, slots, *, interrupt=True):
    source, x, y, initial, initial_p, prior, groups_all = initial_state(name)
    modes = {mode: initial.copy() for mode in MODES}
    reference = initial.copy()
    histories = {mode: ServiceHistory() for mode in ESTIMATED}
    pending = deque()
    queue_priority = History()
    rng = np.random.default_rng(seed)
    score_start = assessment_start(source, WIDTH, fold)
    all_requested = np.ones(REQUEST, dtype=bool)
    for index, block in enumerate(windows(source, WIDTH, fold)):
        if len(pending) == MATURITY:
            mature = pending.popleft()
            reference = advance_reference(reference, initial, mature.x, mature.y)
            settled = label_residual(mature.x, mature.proxy, mature.y, all_requested)
            for mode, weight in modes.items():
                weight -= STEP * (settled - mature.used[mode])
            queue_priority.add(mature.groups, mature.late,
                               mature.x * (mature.proxy - mature.y)[:, None])

        load = ("ample" if index // 16 % 2 == 0 else "tight") if case == "switch" else case
        scenario = SCENARIOS[load]
        sl = slice(block, block + WIDTH)
        xx, yy, qq = x[sl], y[sl], prior[sl]
        reference_logit = xx @ reference
        probabilities = expit(reference_logit)
        moving = expit(reference_logit + 0.35)
        fixed_truth = xx.T @ (qq - yy) / WIDTH
        requested = rng.choice(WIDTH, REQUEST, replace=False)
        xr, yr, qr = xx[requested], yy[requested], qq[requested]
        pr = initial_p[sl][requested]
        groups = groups_all[sl][requested]
        on_time = rng.random(REQUEST) < return_probability(pr, yr, scenario.routine)
        routine = np.where(on_time, rng.uniform(0.05, DEADLINE, REQUEST), 2 * DEADLINE)
        factor = 0.8 + 0.2 * np.clip(np.linalg.norm(xr, axis=1) / np.sqrt(x.shape[1]), 0.25, 2.0)
        duration = scenario.median * factor * np.exp(scenario.sigma * rng.normal(size=REQUEST))
        order = queue_priority.priority(groups, pr, xr, factor, rng.permutation(REQUEST))[0]
        true_mean = float(scenario.median * np.exp(scenario.sigma**2 / 2) * factor.mean())
        used = {}
        for mode, weight in modes.items():
            if mode in FIXED:
                timing, early, late = mode, -1, -1
                mean = None
            else:
                mean = (true_mean if mode == "known_mean"
                        else histories[mode].mean() * ESTIMATED[mode] * factor.mean())
                timing, early, late = decide(slots, mean, DEADLINE, CHECKPOINT)
            service = serve(routine, duration, order, timing, slots, DEADLINE, CHECKPOINT, interrupt=interrupt)
            if mode in ESTIMATED:
                histories[mode].add(service, factor)
            visible = on_time | service.expedited
            truth, used[mode], fixed, adjusted, raw = diagnose(
                xx, yy, requested, visible, probabilities, qq, moving, fixed_truth)
            if block >= score_start:
                yield {
                    "stream": name, "fold": fold, "seed": seed, "block": block,
                    "case": case, "load": load, "budget": slots, "mode": mode,
                    "timing": timing, "mse_fixed": fixed @ fixed,
                    "mse_moving": adjusted @ adjusted, "mse_raw": raw @ raw,
                    "bias_moving": adjusted[0], "gradient_norm": np.linalg.norm(truth),
                    "reference_shift": np.linalg.norm(reference - initial),
                    "loss": loss(xx @ weight, yy).mean(),
                    "fresh": int((service.expedited & ~on_time).sum()),
                    "natural": int(on_time.sum()), "seen": int(visible.sum()),
                    "started": len(service.indices), "censored": int((~service.completed).sum()),
                    "canceled": int(service.canceled.sum()),
                    "unfinished": int((~(service.completed | service.canceled)).sum()),
                    "busy": service.busy, "predicted_early": early, "predicted_late": late,
                    "mean_duration": "" if mean is None else mean, "true_mean": true_mean,
                }
            online_probability = expit(xx @ weight)
            online_gradient = xx.T @ (online_probability - qq) / WIDTH + used[mode]
            weight -= STEP * (online_gradient + PENALTY * (weight - initial))
        pending.append(Cohort(xr, yr, qr, groups, ~on_time, used))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", choices=SOURCES, required=True)
    parser.add_argument("--fold", choices=("earlier", "final"), required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--case", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--budget", choices=BUDGETS, type=int, nargs="+", default=BUDGETS)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--no-cancel", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.case:
        for budget in args.budget:
            filename = args.output / f"{args.fold}_{args.stream}_{case}_{budget}.csv.gz"
            temporary = filename.with_suffix(".gz.tmp")
            with gzip.open(temporary, "wt", encoding="utf-8", newline="") as file:
                writer = None
                for seed in range(args.seed_start, args.seed_start + args.seeds):
                    for row in replay(args.stream, args.fold, seed, case, budget, interrupt=not args.no_cancel):
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
            temporary.replace(filename)
            print(filename.name, flush=True)


if __name__ == "__main__":
    main()
