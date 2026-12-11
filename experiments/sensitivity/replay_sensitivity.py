"""Replay paired queue policies under alternative timing and service assumptions."""
import argparse
import csv
import gzip
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, ndtr, ndtri

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "queue"))
import replay_queue as base
from queue_clock import serve

@dataclass(frozen=True)
class Design:
    name: str = "reference"
    strength: float = 1.
    checkpoint: float = 3.
    count: int = 32
    order: str = "ranked"
    cancel: bool = True
    clock: str = "uniform"
    light_matched: bool = False
    list_type: str = "queue"

DESIGNS = [Design(), Design("half_gap", strength=.5), Design("zero_gap", strength=0.),
           Design("no_cancel", cancel=False), Design("quarter", checkpoint=1.5),
           Design("three_quarters", checkpoint=4.5), Design("random", order="random"),
           Design("early_returns", clock="early"), Design("late_returns", clock="late"),
           Design("coupled", clock="coupled"), Design("16_requests", count=16),
           Design("48_requests", count=48)]
def write_rows(path, rows):
    if not rows:
        raise ValueError(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def run_seed(stream, fold, seed, service, design):
    source, x, y, initial, initial_p, fixed, group_all = base.initial_state(stream)
    rng = np.random.default_rng(seed)
    n = design.count
    policies = ("refill", "wait", "routine", "all_requests") if design.name == "reference" else ("refill", "wait")
    weights = {policy: initial.copy() for policy in policies}
    reference = initial.copy()
    history = base.History()
    pending = deque()
    start = base.assessment_start(source, base.WIDTH, fold)
    for block in base.windows(source, base.WIDTH, fold):
        if len(pending) == base.MATURITY:
            mature = pending.popleft()
            reference = base.advance_reference(reference, initial, mature.x, mature.y)
            settled = mature.x.T @ (mature.proxy - mature.y) / n
            for policy in policies:
                weights[policy] -= base.STEP * (settled - mature.used[policy])
            history.add(mature.groups, mature.late, mature.x * (mature.proxy-mature.y)[:, None])
        sl = slice(block, block+base.WIDTH)
        xx, yy, qq = x[sl], y[sl], fixed[sl]
        moving = expit(xx @ reference + .35)
        req = rng.choice(base.WIDTH, n, replace=False)
        xr, yr, qr = xx[req], yy[req], qq[req]
        p0, groups = initial_p[sl][req], group_all[sl][req]
        # Window prevalence enters only the simulator. All strengths have the same
        # expected full-window return rate; policies see only realized returns.
        intercept = .78 - .64 * (design.strength * yr + (1-design.strength) * yy.mean())
        prob = np.clip(intercept + .09*(p0-.5), .05, .91)
        ontime = rng.random(n) < prob
        clock = rng.uniform(.05, base.DEADLINE, n)
        z = rng.normal(size=n)
        if design.clock != "uniform":
            u = (clock-.05)/(base.DEADLINE-.05)
            if design.clock == "early": u = u**2
            if design.clock == "late": u = 1-(1-u)**2
            if design.clock == "coupled":
                u = ndtr(.8*z + .6*ndtri(np.clip(u, 1e-15, 1-1e-15)))
            clock = .05+(base.DEADLINE-.05)*u
        routine = np.where(ontime, clock, 2*base.DEADLINE)
        factor = .8 + .2 * np.clip(np.linalg.norm(xr,axis=1)/np.sqrt(x.shape[1]),.25,2.)
        scenario = base.SCENARIOS[service]
        sigma, median = scenario.sigma, scenario.median
        if design.light_matched:
            sigma = .28
            median *= np.exp((scenario.sigma**2 - sigma**2)/2)
        duration = median*factor*np.exp(sigma*z)
        perm = rng.permutation(n)
        ranked = history.priority(groups,p0,xr,factor,perm)[0]
        order = perm if design.order == "random" else ranked
        used = {}
        for policy, weight in weights.items():
            if policy in ("routine","all_requests"):
                visible = ontime if policy == "routine" else np.ones(n,dtype=bool)
            elif design.list_type in ("weighted","unweighted","timed_list"):
                launch = 0. if policy=="refill" else design.checkpoint
                pool = perm[routine[perm] > launch]
                selected = pool[:6]
                if design.list_type=="timed_list":
                    work = serve(routine,duration,selected,policy,6,base.DEADLINE,design.checkpoint)
                    visible = ontime | work.expedited
                else:
                    visible = ontime.copy()
                    visible[selected] = True
            else:
                work = serve(routine, duration, order, policy, 6, base.DEADLINE, design.checkpoint,
                             interrupt=design.cancel)
                visible = ontime | work.expedited
            used[policy] = base.label_residual(xr,qr,yr,visible)
            if design.list_type == "weighted":
                sampled = selected[~ontime[selected]]
                fixed_z = xr * (qr - yr)[:, None]
                multiplier = len(pool)/len(selected) if len(selected) else 0.
                used[policy] = (fixed_z[ontime].sum(axis=0) + multiplier*fixed_z[sampled].sum(axis=0))/n
            if block >= start:
                error = base.label_residual(xr,moving[req],yr,visible) - xx.T @ (moving-yy)/len(yy)
                if design.list_type=="weighted":
                    rz = xr*(moving[req]-yr)[:,None]
                    sampled = selected[~ontime[selected]]
                    followup = rz[sampled].sum(axis=0)*(len(pool)/len(selected)) if len(selected) else 0.
                    error = (rz[ontime].sum(axis=0)+followup)/n - xx.T @ (moving-yy)/len(yy)
                yield block, policy, dict(mse=error@error, loss=base.loss(xx@weight,yy).mean(),
                          fresh=(visible & ~ontime).sum(), natural=ontime.sum(), batch_pos=yy.mean(),
                          visible_pos=yr[visible].mean() if visible.any() else np.nan,
                          intercept=error[0]), error
            weight -= base.STEP*(xx.T @ (expit(xx@weight)-qq)/len(yy) + used[policy]
                                 + base.PENALTY*(weight-initial))
        pending.append(base.Cohort(xr,yr,qr,groups,~ontime,used))

def summarize(stream,fold,service,design):
    vectors = defaultdict(list)
    details = []
    seeds = range(16701,16709) if fold == "earlier" else range(16801,16813)
    for seed in seeds:
        for block,policy,metrics,error in run_seed(stream,fold,seed,service,design):
            details.append(dict(seed=seed,block=block,policy=policy,**metrics))
            vectors[block,policy].append(error)
    result=[]
    for policy in sorted({r["policy"] for r in details}):
        selected = [r for r in details if r["policy"]==policy]
        averages = {k:np.nanmean([r[k] for r in selected]) for k in selected[0] if k not in ("seed","block","policy")}
        bias2,dispersion=[],[]
        for (block,p),errors in vectors.items():
            if p != policy: continue
            mean=np.mean(errors,axis=0)
            bias2.append(mean@mean)
            dispersion.append(np.square(errors-mean).sum(axis=1).mean())
        assert np.isclose(averages["mse"], np.mean(bias2)+np.mean(dispersion))
        result.append(dict(stream=stream,fold=fold,service=service,design=design.name,policy=policy,
                           **averages,mean_error_sq=np.mean(bias2),within_window_dispersion=np.mean(dispersion)))
    if design.name=="reference":
        write_rows(ROOT/"results"/f"windows_{stream}_{fold}_{service}.csv.gz",details)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream",choices=base.SOURCES)
    parser.add_argument("--bridge",action="store_true")
    args=parser.parse_args()
    result=[]
    if args.bridge:
        for service in ("ample","medium","tight"):
            for key in ("weighted","unweighted","timed_list"):
                if key!="timed_list" and service!="ample": continue
                result.extend(summarize(args.stream,"final",service,Design(key,list_type=key)))
        write_rows(ROOT/"results"/f"bridge_{args.stream}.csv",result)
        return
    for service in ("ample","medium","tight"):
        for design in DESIGNS:
            result.extend(summarize(args.stream,"final",service,design))
    if args.stream=="bank":
        result.extend(summarize(args.stream,"earlier","tight",Design()))
    for design in (Design(),Design("equal_mean_light",light_matched=True)):
        result.extend(summarize(args.stream,"final","long_tail",design))
    write_rows(ROOT/"results"/f"sensitivity_{args.stream}.csv",result)

if __name__=="__main__":
    main()
