"""Adjustable queue capacity and a censored historical service-time estimate."""

from collections import deque
from dataclasses import dataclass
from math import floor

import numpy as np
from scipy.special import log_ndtr


@dataclass
class Service:
    indices: np.ndarray
    elapsed: np.ndarray
    completed: np.ndarray
    canceled: np.ndarray
    expedited: np.ndarray
    busy: float


def serve(routine, duration, order, mode, slots, deadline, checkpoint, *, interrupt=True):
    """Dispatch in rank order, using an attempt even if routine return stops it."""
    if mode not in ("refill", "wait", "split"):
        raise ValueError(mode)
    now = checkpoint if mode == "wait" else 0.0
    pending_order = iter(order)
    indices, elapsed, complete, canceled = [], [], [], []
    expedited = np.zeros(len(routine), dtype=bool)
    for position in range(slots):
        if mode == "split" and position == slots // 2:
            now = max(now, checkpoint)
        if now >= deadline:
            break
        job = next((item for item in pending_order if routine[item] > now), None)
        if job is None:
            break
        finish = now + duration[job]
        stop = min(finish, deadline)
        cancel = interrupt and routine[job] < stop
        if cancel:
            stop = routine[job]
        indices.append(job)
        elapsed.append(stop - now)
        complete.append(finish <= deadline and not cancel)
        canceled.append(cancel)
        expedited[job] = finish <= deadline and finish < routine[job]
        now = stop
    return Service(np.array(indices, dtype=int), np.array(elapsed),
                   np.array(complete, dtype=bool), np.array(canceled, dtype=bool),
                   expedited, sum(elapsed))


def decide(slots, mean_duration, deadline, checkpoint):
    early = min(slots, floor(deadline / mean_duration))
    late = min(slots, floor((deadline - checkpoint) / mean_duration))
    if late >= slots:
        return "wait", early, late
    if late >= slots // 2 and late < early:
        return "split", early, late
    return "refill", early, late


class ServiceHistory:
    """Fit the log location using completed jobs and right-censored attempts."""

    def __init__(self, span=24, prior_median=0.72, log_sd=0.28):
        self.recent = deque(maxlen=span)
        self.log_sd = log_sd
        self.prior = np.log(prior_median)
        self.log_mean = self.prior

    def add(self, service, factor):
        normalized = service.elapsed / factor[service.indices]
        times = np.log(normalized)
        self.recent.append((times[service.completed], times[~service.completed]))

    def mean(self):
        if not self.recent:
            return float(np.exp(self.prior + self.log_sd**2 / 2))
        exact = np.concatenate([row[0] for row in self.recent])
        censored = np.concatenate([row[1] for row in self.recent])
        count = len(exact) + 2
        total = exact.sum() + 2 * self.prior
        mu = np.clip(self.log_mean, -4.0, 2.0)
        for _ in range(12):
            z = (censored - mu) / self.log_sd
            mills = np.exp(-z**2 / 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(-z))
            slope = total - count * mu + self.log_sd * mills.sum()
            curvature = count + (mills * (mills - z)).sum()
            delta = slope / curvature
            mu = np.clip(mu + delta, -4.0, 2.0)
            if abs(delta) < 1e-8:
                break
        self.log_mean = mu
        return float(np.exp(mu + self.log_sd**2 / 2))
