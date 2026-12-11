"""Compare estimators and ranking components on coupled streams."""
import argparse
import csv
from collections import defaultdict
import gzip
from pathlib import Path

import numpy as np
from cohorts import (base, HERE, STREAMS, TIMINGS, QUEUE_SEEDS, EXTENSION_SEEDS, D, T, K, M, CASES,
                     ServiceHistory, serve, windows, remaining_time, visibility,
                     visible_error, weighted_error)

OUTPUT = HERE/"results"

def save(path,rows):
    stage = path.with_suffix(path.suffix+".tmp")
    opener = gzip.open if path.suffix==".gz" else open
    with opener(stage,"wt",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)

def reference_mse(stream):
    saved={}
    for case in CASES:
        path=HERE.parent/"sensitivity"/"results"/f"windows_{stream}_final_{case}.csv.gz"
        with gzip.open(path,"rt") as f:
            for r in csv.DictReader(f):
                if r["policy"] in TIMINGS:
                    saved[int(r["seed"]),int(r["block"]),case,r["policy"]]=float(r["mse"])
    return saved

def evaluate(stream,seed,queue_replay):
    histories={(c,p):ServiceHistory() for c in CASES for p in TIMINGS}
    for win in windows(stream,seed,neural=not queue_replay,ablate=(not queue_replay and stream!="spam")):
        for case in CASES:
            model=base.SCENARIOS[case]
            duration=model.median*win.factor*np.exp(model.sigma*win.noise)
            for mode in TIMINGS:
                history=histories[case,mode]
                order=win.orders["full"]
                work=serve(win.routine,duration,order,mode,K,D,T)
                if win.score:
                    key=(case,mode,win.block)
                    seen=win.ontime|work.expedited
                    yield key,"visible",visible_error(win.residual,win.target,seen),None
                    if not queue_replay:
                        time=remaining_time(work,order,mode)
                        pi=visibility(win.prob,time,win.factor,model.median,model.sigma)
                        # Predicted risk is evaluated offline on the full request sample.
                        sampling=win.residual.mean(axis=0)-win.target
                        risk=sampling@sampling + ((1/pi-1)@np.square(win.residual).sum(axis=1))/M**2
                        error=weighted_error(win.residual,win.target,seen,pi[seen])
                        yield key,"true_weight",error,risk
                        fitted_median=history.mean()*np.exp(-.5*.28**2)
                        observed_rates=win.fitted_rates[win.cells[seen]]
                        pi_fit=visibility(observed_rates,time[seen],win.factor[seen],fitted_median,.28)
                        yield key,"fitted_weight",weighted_error(win.residual,win.target,seen,pi_fit),None
                        yield key,"neural",visible_error(win.neural,win.neural_target,seen),None
                        for name,other in win.orders.items():
                            if name=="full": continue
                            alternative=serve(win.routine,duration,other,mode,K,D,T)
                            v=win.ontime|alternative.expedited
                            yield key,name,visible_error(win.residual,win.target,v),None
                if not queue_replay:
                    history.add(work,win.factor)

def compute(stream,queue_replay):
    tag="12_seed" if queue_replay else "48_seed"
    seeds=QUEUE_SEEDS if queue_replay else EXTENSION_SEEDS
    reference_errors=reference_mse(stream) if queue_replay else {}
    stats={}
    totals=defaultdict(list)
    for seed in seeds:
        for (case,mode,block),name,error,risk in evaluate(stream,seed,queue_replay):
            key=(case,mode,name,block)
            squared=error@error
            if queue_replay:
                assert np.isclose(squared,reference_errors.pop((seed,block,case,mode)),atol=1e-12,rtol=1e-10)
            if key not in stats:
                stats[key]=[np.zeros_like(error),0.,0.,0]
            value=stats[key]
            value[0]+=error
            value[1]+=squared
            value[2]+=risk if risk is not None else 0.
            value[3]+=1
            totals[case,mode,name,seed].append(squared)
    assert not reference_errors
    rows=[]
    by_method=defaultdict(list)
    for (case,mode,name,block),(total,squared,risk,count) in sorted(stats.items()):
        assert count==len(seeds)
        mean_error_sq=total@total/count**2
        dispersion=squared/count-mean_error_sq
        variance=dispersion*count/(count-1)
        bias_sq=mean_error_sq-variance/count
        assert np.isclose(bias_sq+variance,squared/count)
        row=dict(stream=stream,seeds=tag,case=case,mode=mode,method=name,block=block,
                 mse=squared/count,empirical_mean_error_sq=mean_error_sq,dispersion=dispersion,
                 bias_sq=bias_sq,variance=variance,risk=risk/count if name=="true_weight" else "")
        rows.append(row)
        by_method[case,mode,name].append(row)
    save(OUTPUT/f"{stream}_{tag}_windows.csv.gz",rows)
    seed_rows=[dict(case=c,mode=mode,method=name,seed=seed,mse=np.mean(vals))
               for (c,mode,name,seed),vals in sorted(totals.items())]
    save(OUTPUT/f"{stream}_{tag}_scores.csv.gz",seed_rows)
    summary=[]
    for (case,mode,name),part in sorted(by_method.items()):
        metrics={key: np.mean([r[key] for r in part]) if part[0][key]!="" else ""
                 for key in ("mse","empirical_mean_error_sq","dispersion","bias_sq","variance","risk")}
        summary.append(dict(stream=stream,seeds=tag,case=case,mode=mode,method=name,**metrics))
    save(OUTPUT/f"{stream}_{tag}.csv",summary)
    print(stream,tag,len(seeds),len(rows),"window summaries",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream",choices=STREAMS)
    stream=parser.parse_args().stream
    if stream!="spam": compute(stream,True)
    compute(stream,False)
