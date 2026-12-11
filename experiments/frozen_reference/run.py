"""Replay paired timing policies with a fixed reference model and service-time budgets."""

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from schedule import DEADLINE, SLOTS, choose_timing, dispatch, guarded_timing

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "common"))
from streams import SOURCES, assessment_start, fit_logistic, loss, real, windows


WIDTH = 192
REQUEST = 32
STEP = 0.22
PENALTY = 0.012
MATURITY = 2
MODES = ("fixed", "refill", "wait", "split", "adaptive", "guarded", "refill_uniform",
         "wait_uniform", "none", "mature_only")


@dataclass(frozen=True)
class Scenario:
    median: float
    checkpoint: float = 3.0
    sigma: float = 0.28
    routine: str = "outcome"
    interrupt: bool = True


SCENARIOS = {
    "ample": Scenario(0.43),
    "medium": Scenario(0.72),
    "tight": Scenario(1.08),
    "earlier_check": Scenario(0.72, checkpoint=1.5),
    "later_check": Scenario(0.72, checkpoint=4.5),
    "noninterruptible": Scenario(0.72, interrupt=False),
    "feature_delay": Scenario(0.72, routine="feature"),
    "flat_delay": Scenario(0.72, routine="flat"),
    # Su, Deng and Fei-Fei, Table 1, quality verification mean / median.
    "long_tail": Scenario(0.72, sigma=float(np.sqrt(2 * np.log(21.9 / 9.0)))),
}
PRIMARY = ("ample", "medium", "tight")


def return_probability(score, label, rule):
    if rule == "outcome":
        return np.clip(np.where(label, 0.14, 0.78) + 0.09 * (score - 0.5), 0.05, 0.91)
    if rule == "feature":
        return np.clip(0.82 - 0.73 * score, 0.08, 0.90)
    if rule == "flat":
        return np.full(len(score), 0.48)
    raise ValueError(rule)


def trace_variance(values):
    return float(np.var(values, axis=0, ddof=1).sum()) if len(values) > 1 else 0.0


class History:
    def __init__(self):
        self.recent = deque(maxlen=24)
        self.total = np.zeros(4)
        self.late = np.zeros(4)

    def add(self, groups, pending, residual):
        total = np.bincount(groups, minlength=4)
        late = np.bincount(groups[pending], minlength=4)
        if len(self.recent) == self.recent.maxlen:
            self.total -= self.recent[0][0]
            self.late -= self.recent[0][1]
        self.recent.append((total, late, trace_variance(residual * pending[:, None]),
                            trace_variance(residual[pending])))
        self.total += total
        self.late += late

    def priority(self, groups, score, x, duration_factor, uniform):
        risk = score * (1.0 - score)
        size = np.einsum("ij,ij->i", x, x)
        late = (self.late[groups] + 2.0) / (self.total[groups] + 4.0)
        value = late * np.sqrt(risk * size) / duration_factor
        order = np.lexsort((uniform, -value))
        count = int(np.clip(np.rint(late.sum()), 0, len(late)))
        if self.recent:
            variance = np.mean([item[2:] for item in self.recent], axis=0)
        else:
            variance = np.asarray([late @ (risk * size) / len(late), (risk * size).mean()])
        return order, count, variance


def label_residual(x, q, y, visible):
    if not visible.any():
        return np.zeros(x.shape[1])
    return x[visible].T @ (q[visible] - y[visible]) / visible.sum()


def gradient(x, q, weight, requested, visibles, residual, estimator):
    p = expit(x @ weight)
    if estimator == "observed" and visibles.any():
        idx = requested[visibles]
        return x[idx].T @ (p[idx] - q[idx]) / len(idx) + residual
    return x.T @ (p - q) / len(x) + residual


@dataclass
class Cohort:
    x: np.ndarray
    y: np.ndarray
    q: np.ndarray
    groups: np.ndarray
    pending: np.ndarray
    early_residual: dict


def replay(name, fold, seed, case, estimator):
    source = real(name)
    x, y = source.x, source.y
    initial = fit_logistic(x[:source.warm], y[:source.warm])
    initial_p = expit(x @ initial)
    risk_bounds = np.quantile(initial_p[:source.warm], [0.25, 0.50, 0.75])
    q = expit(x @ initial + 0.35)
    group_all = np.searchsorted(risk_bounds, initial_p, side="right")
    weights = {mode: initial.copy() for mode in MODES}
    snapshots = {mode: deque([initial] * 3, maxlen=3) for mode in MODES}
    pending_batches = deque()
    history = History()
    rng = np.random.default_rng(seed)
    scenario = SCENARIOS[case]
    mean_factor = scenario.median * np.exp(scenario.sigma**2 / 2.0)
    score_start = assessment_start(source, WIDTH, fold)
    all_requested = np.ones(REQUEST, dtype=bool)
    no_labels = np.zeros(REQUEST, dtype=bool)
    for block in windows(source, WIDTH, fold):
        if len(pending_batches) == MATURITY:
            mature = pending_batches.popleft()
            settled = label_residual(mature.x, mature.q, mature.y, all_requested)
            for mode in MODES:
                weights[mode] -= STEP * (settled - mature.early_residual[mode])
            history.add(mature.groups, mature.pending,
                        mature.x * (mature.q - mature.y)[:, None])

        sl = slice(block, block + WIDTH)
        xx, yy, qq, prob = x[sl], y[sl], q[sl], initial_p[sl]
        requested = rng.choice(WIDTH, REQUEST, replace=False)
        x_request, q_request = xx[requested], qq[requested]
        y_request, p_request = yy[requested], prob[requested]
        groups = group_all[sl][requested]
        on_time = rng.random(REQUEST) < return_probability(p_request, y_request, scenario.routine)
        routine = np.where(on_time, rng.uniform(0.05, DEADLINE, REQUEST), 2 * DEADLINE)
        factor = 0.8 + 0.2 * np.clip(np.linalg.norm(x_request, axis=1)
                                     / np.sqrt(x.shape[1]), 0.25, 2.0)
        duration = scenario.median * factor * np.exp(scenario.sigma * rng.normal(size=REQUEST))
        uniform = rng.permutation(REQUEST)
        order, predicted_pending, variances = history.priority(
            groups, p_request, x_request, factor, uniform)
        adaptive, minimum, predicted_capacity, early_capacity = choose_timing(
            REQUEST, predicted_pending, float(mean_factor * factor.mean()),
            scenario.checkpoint, variances)
        truth = xx.T @ (prob - yy) / WIDTH
        early = {}
        for mode in MODES:
            if mode.endswith("_uniform"):
                schedule, priority = mode.removesuffix("_uniform"), uniform
            elif mode == "adaptive":
                schedule, priority = adaptive, order
            elif mode == "guarded":
                schedule, priority = guarded_timing(early_capacity, predicted_capacity), order
            else:
                schedule, priority = ("none" if mode == "mature_only" else mode), order
            work = dispatch(routine, duration, priority, schedule, scenario.checkpoint,
                            scenario.interrupt)
            expedited = np.isfinite(work.returned)
            visible = (on_time | expedited) if mode != "mature_only" else no_labels
            estimate = label_residual(x_request, q_request, y_request, visible)
            early[mode] = estimate
            reference_gradient = gradient(xx, qq, initial, requested, visible, estimate, estimator)
            online_gradient = gradient(xx, qq, weights[mode], requested, visible, estimate, estimator)
            err = reference_gradient - truth
            if block >= score_start:
                yield {
                    "stream": name, "fold": fold, "seed": seed, "case": case,
                    "estimator": estimator, "block": block, "mode": mode, "schedule": schedule,
                    "loss": loss(xx @ weights[mode], yy).mean(),
                    "loss_lead_1": loss(xx @ snapshots[mode][-1], yy).mean(),
                    "loss_lead_3": loss(xx @ snapshots[mode][0], yy).mean(),
                    "mse": err @ err, "bias_intercept": err[0],
                    "seen": int(visible.sum()), "natural": int(on_time.sum()),
                    "fresh": int((expedited & ~on_time).sum()), "accelerated": int(expedited.sum()),
                    "requested": work.started, "busy": work.busy, "no_gain_work": work.redundant,
                    "stopped": work.interrupted, "unfinished": work.unfinished,
                    "minimum": minimum, "predicted_capacity": predicted_capacity,
                    "early_capacity": early_capacity,
                }
            weights[mode] -= STEP * (online_gradient + PENALTY * (weights[mode] - initial))
            snapshots[mode].append(weights[mode].copy())
        pending_batches.append(Cohort(x_request, y_request, q_request, groups, ~on_time, early))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", choices=SOURCES, required=True)
    parser.add_argument("--fold", choices=("earlier", "final"), required=True)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, nargs="+", default=list(SCENARIOS))
    parser.add_argument("--estimator", choices=("adjusted", "observed"), default="adjusted")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.scenario:
        filename = args.output / f"{args.fold}_{args.stream}_{case}_{args.estimator}.csv.gz"
        stage = filename.with_name(filename.name + ".tmp")
        with gzip.open(stage, "wt", encoding="utf-8", newline="") as file:
            writer = None
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                for row in replay(args.stream, args.fold, seed, case, args.estimator):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
        stage.replace(filename)
        print(filename.name, flush=True)


if __name__ == "__main__":
    main()
