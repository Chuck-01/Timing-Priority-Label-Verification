"""One-cohort verification under a priority-capacity constraint."""

import argparse
from collections import deque
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"common"))
from streams import assessment_start, fit_logistic, loss, real, synthetic, windows

MODES=("pre_random","pre_strat","post_random","post_strat","naive","mature")
RULES=("outcome","flat","feature","reversed")


def bins(x):
    return np.digitize(x,np.quantile(x,[1/3,2/3]))


def priority(k,labels,rng,weights=None):
    # Each populated stratum gets a positive inclusion chance, then greedy
    # increments maximize a trace-variance approximation under the same cap.
    method_groups=[np.flatnonzero(labels==i) for i in np.unique(labels)]
    sizes=np.array([len(j) for j in method_groups])
    weights=np.ones(len(sizes)) if weights is None else weights[np.unique(labels)]
    n=np.ones(len(sizes),dtype=int)
    cap=min(k,int(sizes.sum()))
    if not len(sizes):
        return np.array([],int),np.array([],float),n
    if len(sizes)>cap:
        method_groups=[np.arange(len(labels))]
        sizes=np.array([len(labels)])
        weights=np.ones(1)
        n=np.ones(1,dtype=int)
    for _ in range(cap-n.sum()):
        gain=(weights*sizes)**2/(n*(n+1))
        index=int(np.argmax(np.where(n<sizes,gain,-1.)))
        n[index]+=1
    chosen=np.concatenate([rng.choice(group,k,replace=False) for group,k in zip(method_groups,n)])
    weight=np.concatenate([np.repeat(len(group)/k,k) for group,k in zip(method_groups,n)])
    return chosen,weight,n


def annotate(x,w,q,ys,mature_x,mature_y,plan):
    p=expit(x@w)
    hx=x.T@(p-q)/len(x)
    if plan is None:
        return np.zeros_like(w) if mature_x is None else mature_x.T@(expit(mature_x@w)-mature_y)/len(mature_y)
    method,fast,idx,inverse,active=plan
    if method=="naive":
        union=fast|active
        xp=x[idx][union]
        return xp.T@(p[idx][union]-ys[union])/max(1,len(xp))
    ex=idx[fast]
    observed=ys[fast]
    extra=idx[inverse[0]]
    more=ys[inverse[0]]
    return hx+(x[ex].T@(q[ex]-observed)+x[extra].T@((q[extra]-more)*inverse[1]))/len(idx)


def simulate_plan(group,f,rng,r,method,sd):
    pending=np.flatnonzero(~f)
    if method.startswith("pre"):
        g=group if method=="pre_strat" else np.zeros(len(f),int)
        indices,w,_=priority(r,g,rng,sd if method=="pre_strat" else None)
    else:
        g=group[pending] if method=="post_strat" else np.zeros(len(pending),int)
        positions,w,_=priority(r,g,rng,sd if method=="post_strat" else None)
        indices=pending[positions]
    w=w[~f[indices]]
    active_idx=indices[~f[indices]]
    active_mask=np.zeros(len(f),bool)
    active_mask[active_idx]=True
    return (active_idx,w),active_mask


def variance_trace(v,frame,m):
    u=len(v)
    if m>=u or u<2:
        return 0.
    trace=float(np.var(v,axis=0,ddof=1).sum())
    return u*(u-m)*trace/m/frame**2


def exact():
    values=np.array([[3.,-1.],[-1.,4.],[0.,-2.],[7.,-6.],[3.,1.],[8.,-4.]])
    for q in range(1,6):
        frame=len(values)
        available=np.arange(frame)>=q
        u=(~available).sum()
        for r in range(1,u+1):
            cleaned=values*(~available)[:,None]
            a=np.array([cleaned[list(p)].mean(0) for p in combinations(range(frame),r)])
            b=np.array([u/frame*values[list(p)].mean(0) for p in combinations(range(u),r)])
            g=cleaned.mean(0)
            assert np.allclose(a.mean(0),g) and np.allclose(b.mean(0),g)
            v1=np.square(a-g).sum(1).mean()
            v2=np.square(b-g).sum(1).mean()
            assert np.isclose(v1,variance_trace(cleaned,frame,r)) and v2<=v1+1e-12


def visibility(prob,y,mode):
    if mode=="outcome":
        return np.clip(np.where(y,.14,.78)+.09*(prob-.5),.05,.91)
    if mode=="reversed":
        return np.clip(np.where(y,.88,.23)+.12*(prob-.5),.06,.94)
    if mode=="feature":
        return np.clip(.82-.73*prob,.08,.90)
    if mode=="flat":
        return np.full(len(y),.48)
    raise ValueError(mode)


def replay(name,fold,seed,width,request,r,rule,offset,slack=1.):
    rng=np.random.default_rng(seed)
    stream=synthetic(seed+818,"mixed",9216) if name=="synthetic" else real(name)
    x,y=stream.x,stream.y
    w0=fit_logistic(x[:stream.warm],y[:stream.warm])
    reference=x@w0
    model={mode:w0.copy() for mode in MODES}
    maturity=deque()
    score_start=assessment_start(stream,width,fold)
    for block in windows(stream,width,fold):
        sl=slice(block,block+width)
        xx,yy,base=x[sl],y[sl],reference[sl]
        score=expit(base)
        q=expit(base+offset)
        risk=bins(score)
        idx=rng.choice(width,request,replace=False)
        f=rng.random(request)<visibility(score[idx],yy[idx],rule)
        srng=int(rng.integers(2**31))
        if len(maturity)==2:
            mx,my=maturity.popleft()
        else:
            mx=my=None
        maturity.append((xx[idx],yy[idx]))
        # Risk-specific scale is estimated from current covariates and the frozen
        # label variance proxy. It does not use any of the pending labels.
        sdev=np.array([np.sqrt(np.mean(q[risk==g]*(1-q[risk==g])*np.square(xx[risk==g]).sum(1))) if np.any(risk==g) else 1.
                       for g in range(3)])
        actual=xx.T@(score-yy)/len(yy)
        residual=xx[idx]*(q[idx]-yy[idx])[:,None]
        pre_var=variance_trace(residual*(~f)[:,None],request,r)
        timely=max(1,int(np.floor(r*slack+1e-9)))
        post_var=variance_trace(residual[~f],request,timely)
        if timely==r:
            assert post_var<=pre_var+1e-9
        for mode in MODES:
            z=xx@model[mode]
            if mode=="mature":
                plan=None
                watched=np.zeros(request,bool)
                ref=None
            else:
                slots=r if mode.startswith("pre") else timely
                double,watched=simulate_plan(risk[idx],f,np.random.default_rng(srng),slots,mode,sdev)
                plan=(mode,f,idx,double,watched)
                ref=annotate(xx,w0,q,yy[idx],mx,my,plan)-actual
            update=annotate(xx,model[mode],q,yy[idx],mx,my,plan)
            if block>=score_start:
                yield dict(stream=name,fold=fold,seed=seed,width=width,request=request,budget=r,rule=rule,proxy=offset,slack=slack,
                           block=block,mode=mode,loss=float(loss(z,yy).mean()),
                           mse=float(ref@ref) if ref is not None else "",
                           bias_intercept=float(ref[0]) if ref is not None else "",
                           fresh=int(watched.sum()),natural=int(f.sum()),pending=int((~f).sum()),
                           variance_pre=pre_var,variance_post=post_var)
            model[mode]-=.22*(update+.012*(model[mode]-w0))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stream",default="bank")
    p.add_argument("--fold",default="stress",choices=("stress","earlier","final"))
    p.add_argument("--seeds",type=int,default=6)
    p.add_argument("--seed-start",type=int,default=16101)
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--request",type=int,default=32)
    p.add_argument("--budget",type=int,default=6)
    p.add_argument("--rule",default="outcome",choices=RULES)
    p.add_argument("--proxy",type=float,default=.35)
    p.add_argument("--slack",type=float,default=1.)
    p.add_argument("--output",default=ROOT/"results",type=Path)
    a=p.parse_args()
    exact()
    rows=[]
    for s in range(a.seed_start,a.seed_start+a.seeds):
        rows.extend(replay(a.stream,a.fold,s,a.width,a.request,a.budget,a.rule,a.proxy,a.slack))
    a.output.mkdir(parents=True,exist_ok=True)
    path=a.output/f"{a.stream}_{a.width}_{a.request}_{a.budget}_{a.rule}_{a.proxy}_{a.slack}.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
