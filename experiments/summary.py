"""Summarize paired randomized-list replays across dispatch policies."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def summarize(p):
    rng=np.random.default_rng(1606)
    output=[]
    for name in sorted(p.glob("*.csv")):
        grouped=defaultdict(list)
        for r in csv.DictReader(name.open()):
            grouped[r["mode"]].append(r)
        statistics={}
        for m,rr in grouped.items():
            statistics[m]={}
            for k in ("mse","bias_intercept","loss","fresh","natural","variance_pre","variance_post"):
                vals=[float(a[k]) for a in rr if a[k]!=""]
                statistics[m][k]=float(np.mean(vals)) if vals else None
        a,b=statistics["post_random"],statistics["pre_random"]
        c=statistics["pre_strat"]
        g=grouped["pre_random"][0]
        paired=defaultdict(list)
        left={(r["seed"],r["block"]):r for r in grouped["pre_random"]}
        right={(r["seed"],r["block"]):r for r in grouped["post_random"]}
        for k in left:
            paired[int(k[1])].append([float(left[k]["mse"]),float(right[k]["mse"]),
                                      float(left[k]["loss"]),float(right[k]["loss"])])
        blocks=np.array([np.mean(paired[k],axis=0) for k in sorted(paired)])
        n=len(blocks)
        clustered=(rng.integers(n,size=(2200,int(np.ceil(n/5)),1))+np.arange(5)[None,None,:])%n
        row=blocks[clustered.reshape(2200,-1)[:,:n]].mean(axis=1)
        result=dict(file=name.name,stream=g["stream"],blocks=n,rule=g["rule"],
                    slack=float(g["slack"]) if "slack" in g else 1.,budget=int(g["budget"]),
                    driver=float(g["proxy"]),mse_gain=1-a["mse"]/b["mse"],
                    strat_gain=1-a["mse"]/c["mse"],outcome_gains=np.quantile(1-row[:,1]/row[:,0],[.025,.975]).tolist(),
                    difference_loss=a["loss"]-min(b["loss"],c["loss"]),
                    fresh_delta=a["fresh"]-b["fresh"],
                    cond_var_ratio=a["variance_post"]/b["variance_pre"],
                    modes=statistics)
        output.append(result)
    return {"rows": output}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    r=summarize(a.directory)
    (a.directory/"summary.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f'Summarized {len(r["rows"])} randomized-list runs.')
    for x in r["rows"]:
        print(x["file"],x["blocks"],f'{x["mse_gain"]:.3%}',f'{x["strat_gain"]:.3%}',
              f'{x["difference_loss"]:.6f}',f'{x["fresh_delta"]:.3f}',f'{x["cond_var_ratio"]:.3f}')
