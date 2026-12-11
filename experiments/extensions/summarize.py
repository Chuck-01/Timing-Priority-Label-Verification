"""Summarize experiment contrasts with paired bootstrap intervals over simulation seeds."""
import csv
import gzip
import numpy as np
from cohorts import STREAMS, CASES, TIMINGS, M, N, initial_state, base, EXTENSION_SEEDS
from replay import OUTPUT, save
from stress import DESIGNS, POLICIES

def read(name):
    path=OUTPUT/name
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as handle:
        return list(csv.DictReader(handle))

def contrast(left,right):
    a=np.asarray(left)
    b=np.asarray(right)
    assert len(a)==len(b)==len(EXTENSION_SEEDS)
    draws=np.random.default_rng(17049).integers(len(a),size=(3000,len(a)))
    effect=100*(1-a.mean()/b.mean())
    resamples=100*(1-a[draws].mean(axis=1)/b[draws].mean(axis=1))
    lo,hi=np.quantile(resamples,[.025,.975])
    return dict(reduction=effect,low=lo,high=hi)

def assemble():
    comparisons,stress,ablations,budget,components=[],[],[],[],[]
    for stream in STREAMS:
        source,x,y,*_=initial_state(stream)
        w=len(base.windows(source,N,"final"))
        count=source.warm+w*M
        processed=source.warm+w*N
        start=source.warm if stream=="spam" else base.assessment_start(source,N,"final")
        budget.append(dict(stream=stream,rows=len(y),warm=source.warm,windows=w,processed=processed,
                           unique_labels=count,share_processed=count/processed,share_file=count/len(y),
                           prefix_positive=y[:source.warm].mean(),scored_positive=y[start:processed].mean()))
        for tag in ("12_seed", "48_seed") if stream != "spam" else ("48_seed",):
            cells={(r['case'],r['mode'],r['method']):r for r in read(f"{stream}_{tag}.csv")}
            for case in CASES:
                a,b=[cells[case,mode,"visible"] for mode in TIMINGS]
                mse=float(a["mse"])
                row={k:100*(float(a[k])-float(b[k]))/mse for k in ("mse","bias_sq","variance")}
                assert np.isclose(row["mse"],row["bias_sq"]+row["variance"])
                components.append(dict(stream=stream,case=case,seeds=tag,**row))
        scores={(r["case"],r["method"],r["mode"],int(r["seed"])):float(r["mse"])
                for r in read(f"{stream}_48_seed_scores.csv.gz")}
        methods=sorted({method for case,method,mode,seed in scores})
        def series(case,method,mode):
            return [scores[case,method,mode,seed] for seed in EXTENSION_SEEDS]
        for case in CASES:
            for method in methods:
                a,b=[series(case,method,mode) for mode in TIMINGS]
                comparisons.append(dict(stream=stream,case=case,method=method,early=np.mean(a),wait=np.mean(b),**contrast(b,a)))
                if method.startswith(("no_","prior_")):
                    for mode in TIMINGS:
                        effect=contrast(series(case,method,mode), series(case,"visible",mode))
                        ablations.append(dict(stream=stream,case=case,method=method,mode=mode,**effect))
        if stream=="spam": continue
        scores={(r["period"],r["design"],r["policy"],int(r["seed"])):float(r["mse"])
                for r in read(f"{stream}_stress_seeds.csv.gz")}
        for design in DESIGNS:
            for part in ("all","ample","tight"):
                for policy in POLICIES[1:]:
                    a,b=[[scores[part,design,key,seed] for seed in EXTENSION_SEEDS] for key in ("refill",policy)]
                    stress.append(dict(stream=stream,design=design,phase=part,policy=policy,**contrast(b,a)))
    for name,rows in (("comparisons",comparisons),("stress",stress),("ablations",ablations),
                      ("budget",budget),("components",components)):
        save(OUTPUT/(name+".csv"),rows)

if __name__=="__main__":
    assemble()
