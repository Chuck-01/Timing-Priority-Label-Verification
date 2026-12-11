"""Aggregate the fixed-list, frozen-reference, and queue experiment results."""
from collections import defaultdict
import csv
import gzip
import numpy as np
from replay_sensitivity import ROOT, write_rows

INPUT = ROOT.parent / "queue" / "results"
OUT = ROOT/"results"
def read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as f:
        return list(csv.DictReader(f))
def avg(rows, key):
    return np.mean([float(r[key]) for r in rows])
def reduce(wait,early):
    return 100*(1-np.mean(wait)/np.mean(early))
def summarize():
    inventory, uncertainty, rules, fixed, frozen = [], [], [], [], []
    for stream in ("bank","bike","energy"):
        pair=read(next((ROOT.parent/"fixed_final"/"results").glob(f"{stream}_*.csv")))
        for mode in ("pre_random","post_random"):
            rows=[r for r in pair if r["mode"]==mode]
            fixed.append(dict(stream=stream,mode=mode,mse=avg(rows,"mse")))
        summary=read(ROOT.parent/"frozen_reference"/"results"/"summary.csv")
        for r in summary:
            if r["stream"]==stream and r["fold"]=="final" and r["mode"]=="wait" and r["estimator"]=="adjusted" and r["case"] in ("medium","later_check"):
                frozen.append(dict(stream=stream,service="medium",checkpoint=.5 if r["case"]=="medium" else .75,reduction=r["mse_reduction_pct"]))
        for case in ("ample","medium","tight","long_tail","switch"):
            for cap in (4,6,8):
                rows=read(INPUT/f"final_{stream}_{case}_{cap}.csv.gz")
                baseline=[r for r in rows if r["mode"]=="refill"]
                for mode in ("history","known_mean"):
                    subset=[r for r in rows if r["mode"]==mode]
                    rules.append(dict(stream=stream,case=case,cap=cap,mode=mode,
                        reduction=100*(1-avg(subset,"mse_moving")/avg(baseline,"mse_moving")),
                        **{p:100*np.mean([r["timing"]==p for r in subset]) for p in ("refill","split","wait")},
                        completions=avg(subset,"started")-avg(subset,"censored"),
                        planned_late=avg(subset,"predicted_late")))
                if case not in ("ample","medium","tight") or cap!=6: continue
                for mode in ("refill","wait"):
                    subset=[r for r in rows if r["mode"]==mode]
                    done=avg(subset,"started")-avg(subset,"censored")
                    inventory.append(dict(stream=stream,case=case,mode=mode,starts=avg(subset,"started"),
                        completions=done, duplicate=done-avg(subset,"fresh"),
                        canceled=avg(subset,"canceled"), unfinished=avg(subset,"unfinished"),
                        added=avg(subset,"fresh"),busy=avg(subset,"busy"),loss=avg(subset,"loss")))
        for fold,case in [("final",s) for s in ("ample","medium","tight")] + ([("earlier","tight")] if stream=="bank" else []):
            data=read(INPUT/f"{fold}_{stream}_{case}_6.csv.gz")
            array=[]
            for mode in ("refill","wait"):
                rows=sorted((r for r in data if r["mode"]==mode),key=lambda r:(int(r["seed"]),int(r["block"])))
                seeds=sorted({r["seed"] for r in rows})
                array.append(np.array([float(r["mse_moving"]) for r in rows]).reshape(len(seeds),-1))
            early,wait=array
            seed_reductions=100*(1-wait.mean(1)/early.mean(1))
            window_early,window_wait=early.mean(0),wait.mean(0)
            length=len(window_early)
            for b in (3,5,8):
                for circular in (True,False):
                    rng=np.random.default_rng(48372)
                    starts=rng.integers(length if circular else length-b+1,size=(3000,(length+b-1)//b))
                    indices=(starts[:,:,None]+np.arange(b))%length
                    indices=indices.reshape(3000,-1)[:,:length]
                    delta=100*(1-window_wait[indices].mean(1)/window_early[indices].mean(1))
                    lo,hi=np.quantile(delta,[.025,.975])
                    uncertainty.append(dict(stream=stream,fold=fold,case=case,block=b,circular=circular,
                        low=lo,high=hi,seed_min=min(seed_reductions),seed_max=max(seed_reductions)))
    for name,data in [("queue",inventory),("intervals",uncertainty),("rules",rules),("fixed",fixed),("frozen",frozen)]:
        write_rows(OUT/(name+".csv"),data)


if __name__ == "__main__":
    summarize()
