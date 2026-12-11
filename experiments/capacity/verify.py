"""Finite population checks for pre-checkpoint versus post-checkpoint priority."""

import json
from pathlib import Path
import itertools
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"fixed_list"))
from run import exact,simulate_plan,annotate,variance_trace


def verify():
    rng=np.random.default_rng(160224)
    exhaustive=0
    worst=0.
    examples=[]
    for frame in (4,5,6,7):
        z=rng.normal(size=(frame,3))
        for fsz in range(frame+1):
            for flags in itertools.combinations(range(frame),fsz):
                wait=np.ones(frame,dtype=bool)
                wait[list(flags)]=False
                observed=np.flatnonzero(~wait)
                remaining=np.flatnonzero(wait)
                target=z.mean(0)
                for budget in range(1,min(4,frame)+1):
                    before=[]
                    after=[]
                    base=z[observed].sum(0)/frame
                    for chosen in itertools.combinations(range(frame),budget):
                        t=np.array(chosen)
                        k=t[wait[t]]
                        before.append(base+z[k].sum(0)/budget)
                    u=min(len(remaining),budget)
                    if u==0:
                        after=[base]
                    else:
                        after=[base+len(remaining)*z[list(q)].mean(0)/frame
                               for q in itertools.combinations(remaining,u)]
                    assert np.allclose(np.mean(before,axis=0),target)
                    assert np.allclose(np.mean(after,axis=0),target)
                    e1=float(np.square(np.asarray(before)-target).sum(axis=1).mean())
                    e2=float(np.square(np.asarray(after)-target).sum(axis=1).mean())
                    assert np.isclose(e1,variance_trace(z*wait[:,None],frame,budget))
                    assert e2<=e1+1e-12
                    if u>1 and e1>1e-7:
                        reduced=variance_trace(z[wait],frame,1)
                        if reduced/e1>worst:
                            worst=reduced/e1
                            examples=[dict(frame=frame,n_pending=len(remaining),paid_budget=budget,
                                           late_available=1,mse_ratio=float(worst))]
                    exhaustive+=1
    x=np.arange(30,dtype=float).reshape(10,3)/20.
    w=np.array([.1,.4,.5])
    q=np.linspace(.1,.9,len(x))
    ids=np.array([0,1,3,4,6,7,9])
    labels=np.array([0,1,0,1,1,0,1])
    f=np.array([True,False,False,True,False,True,False])
    d,v=simulate_plan(np.zeros(len(ids),int),f,np.random.default_rng(829),2,"post_random",np.ones(3))
    plan=("post_random",f,ids,d,v)
    changed=labels.copy()
    changed[~(f|v)]=1-changed[~(f|v)]
    assert np.array_equal(annotate(x,w,q,labels,None,None,plan),
                          annotate(x,w,q,changed,None,None,plan))
    return dict(all_identity_checks=exhaustive,hidden_truth_check=True,
                dual_stage_unit_example=True,slack_fail_counterexample=examples)


if __name__=="__main__":
    exact()
    a=verify()
    (ROOT/"capacity_check.json").write_text(json.dumps(a,indent=2),encoding="utf-8")
    print(a)
