"""Joint timing mechanisms and dispatch based on estimated duration quantiles."""
import argparse
from collections import defaultdict

import numpy as np
from scipy.special import ndtri
from cohorts import (base, EXTENSION_SEEDS, D, T, K, ServiceHistory, decide, windows, serve, visible_error)
from replay import save, OUTPUT

DESIGNS=("narrow","wide","wide_correlated")
POLICIES=("refill","wait","history_mean","history_q90")

def run(stream):
    seed_rows=defaultdict(list)
    window_rows=defaultdict(list)
    # Matched marginal service means by phase. Dependence changes conditional means.
    for seed in EXTENSION_SEEDS:
        histories={(c,p):ServiceHistory() for c in DESIGNS for p in POLICIES[2:]}
        for win in windows(stream,seed):
            phase="tight" if (win.index//16)%2 else "ample"
            mean=base.SCENARIOS[phase].median*np.exp(.28**2/2)
            for design in DESIGNS:
                sigma=.28 if design=="narrow" else base.SCENARIOS["long_tail"].sigma
                noise=win.noise
                if design=="wide_correlated":
                    noise=.7*ndtri(np.clip(win.u,1.e-15,1-1.e-15))+np.sqrt(1-.7**2)*noise
                duration=mean*win.factor*np.exp(sigma*noise-.5*sigma**2)
                for policy in POLICIES:
                    if policy.startswith("history"):
                        history=histories[design,policy]
                        predicted=history.mean()*win.factor.mean()
                        if policy=="history_q90":
                            predicted*=np.exp(ndtri(.9)*.28-.5*.28**2)
                        timing=decide(K,predicted,D,T)[0]
                    else:
                        timing=policy
                    work=serve(win.routine,duration,win.orders["full"],timing,K,D,T)
                    if policy.startswith("history"):
                        history.add(work,win.factor)
                    if win.score:
                        seen=win.ontime|work.expedited
                        error=visible_error(win.residual,win.target,seen)
                        record=[error@error,work.completed.sum(),(work.expedited&~win.ontime).sum(),
                                timing=="refill",timing=="split",timing=="wait"]
                        for part in ("all",phase):
                            seed_rows[design,part,policy,seed].append(record)
                        window_rows[design,phase,policy,win.block].append(record)
    def aggregate(groups,key):
        names=("mse","completed","added","early_share","split_share","wait_share")
        rows=[]
        for (design,part,policy,i),values in sorted(groups.items()):
            rows.append(dict(stream=stream,design=design,period=part,policy=policy,
                             **{key:i},**dict(zip(names,np.mean(values,axis=0)))))
        return rows
    details=aggregate(seed_rows,"seed")
    save(OUTPUT/f"{stream}_stress_seeds.csv.gz",details)
    save(OUTPUT/f"{stream}_stress_windows.csv.gz",aggregate(window_rows,"block"))
    result=[]
    for design in DESIGNS:
        for part in ("all","ample","tight"):
            for policy in POLICIES:
                subset=[r for r in details if (r["design"],r["period"],r["policy"])==(design,part,policy)]
                assert len(subset)==len(EXTENSION_SEEDS)
                metrics={key:np.mean([r[key] for r in subset])
                         for key in ("mse","completed","added","early_share","split_share","wait_share")}
                result.append(dict(stream=stream,design=design,period=part,policy=policy,**metrics))
    save(OUTPUT/f"{stream}_stress.csv",result)
    print(stream,"joint checks",len(result))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream",choices=base.SOURCES)
    run(parser.parse_args().stream)
