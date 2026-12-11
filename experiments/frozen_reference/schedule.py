"""One staffed expedite queue with an independent routine return process."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np


DEADLINE = 6.0
SLOTS = 6


@dataclass
class Dispatch:
    returned: np.ndarray
    started: int
    busy: float
    redundant: float
    interrupted: int
    unfinished: int


def dispatch(routine, duration, order, mode, checkpoint, interrupt=False):
    """The environment processes future events; choices use only eligible jobs now."""
    if mode not in {"fixed", "refill", "wait", "split", "none"}:
        raise ValueError(mode)
    returned = np.full(len(routine), np.inf)
    if mode == "none":
        return Dispatch(returned, 0, 0.0, 0.0, 0, 0)

    pool = order[:SLOTS] if mode == "fixed" else order
    now = checkpoint if mode == "wait" else 0.0
    attempted = np.zeros(len(routine), dtype=bool)
    started = interrupted = unfinished = 0
    busy = redundant = 0.0
    while now < DEADLINE and started < SLOTS:
        if mode == "split" and started >= SLOTS // 2:
            now = max(now, checkpoint)
        waiting = pool[(routine[pool] > now) & ~attempted[pool]]
        if not len(waiting) or now >= DEADLINE:
            break
        item = waiting[0]
        attempted[item] = True
        started += 1
        finish = now + duration[item]
        stop = min(finish, DEADLINE)
        if interrupt and routine[item] < stop:
            stop = routine[item]
            interrupted += 1
        else:
            if finish <= DEADLINE and finish < routine[item]:
                returned[item] = finish
            if finish > DEADLINE:
                unfinished += 1
        elapsed = stop - now
        busy += elapsed
        if not np.isfinite(returned[item]):
            redundant += elapsed
        now = stop
    return Dispatch(returned, started, busy, redundant, interrupted, unfinished)


def minimum_capacity(requested, pending, early_count, count_variance, pending_variance):
    """Smallest integer capacity for a static uniform list."""
    if pending == 0:
        return 0
    if pending_variance <= 0.0 or early_count <= 0:
        return 1
    denominator = (
        requested * (requested - early_count) * count_variance / early_count
        + pending * pending_variance
    )
    threshold = pending**2 * pending_variance / denominator
    return min(pending, max(1, ceil(threshold - 1e-12)))


def choose_timing(requested, pending, mean_duration, checkpoint, variances):
    """Use the static-design break-even estimate as a heuristic, before dispatch."""
    early_count = min(SLOTS, floor(DEADLINE / mean_duration))
    late_count = min(SLOTS, floor((DEADLINE - checkpoint) / mean_duration))
    need = minimum_capacity(requested, pending, early_count, *variances)
    if pending == 0:
        return "refill", need, late_count, early_count
    if late_count >= need:
        return "wait", need, late_count, early_count
    if late_count > 0 and late_count == need - 1:
        return "split", need, late_count, early_count
    return "refill", need, late_count, early_count


def guarded_timing(early_capacity, late_capacity):
    """Prefer using the queue early when waiting would forfeit most slots."""
    if late_capacity >= SLOTS:
        return "wait"
    if late_capacity >= SLOTS // 2 and late_capacity < early_capacity:
        return "split"
    return "refill"
