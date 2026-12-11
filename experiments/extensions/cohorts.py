"""Common request streams, reference models and deadline probability calculations."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "queue"))
import replay_queue as base
from queue_clock import ServiceHistory, serve, decide
from streams import Stream, data_directory

D, T, K = base.DEADLINE, base.CHECKPOINT, 6
N, M = base.WIDTH, base.REQUEST
QUEUE_SEEDS = range(16801, 16813)
EXTENSION_SEEDS = range(17001, 17049)
STREAMS = (*base.SOURCES, "spam")
CASES = ("ample", "medium", "tight")
TIMINGS = ("refill", "wait")
SPAM = data_directory() / "Spam.csv"

@lru_cache(maxsize=4)
def initial_state(stream):
    if stream != "spam":
        source, x, y, w0, p0, _, groups = base.initial_state(stream)
        return source, x, y, w0, p0, groups
    raw = np.loadtxt(SPAM, delimiter=",", skiprows=1)
    warm = len(raw)//6
    y = raw[:, -1].astype(int)
    # Stable order breaks equal prefix variances by original column index.
    keep = np.argsort(-raw[:warm, :-1].var(axis=0), kind="stable")[:32]
    cols = raw[:, keep]
    cols = (cols-cols[:warm].mean(axis=0))/np.maximum(cols[:warm].std(axis=0), .3)
    x = np.ascontiguousarray(np.column_stack((np.ones(len(y)), np.clip(cols,-4,4))))
    source = Stream(x, np.empty((len(y),0)), y, None, None, warm)
    w0 = base.fit_logistic(x[:warm],y[:warm])
    p0 = expit(x @ w0)
    groups = np.searchsorted(np.quantile(p0[:warm],[.25,.5,.75]),p0,side="right")
    return source, x, y, w0, p0, groups

def neural_loss_gradient(parameters,x,y):
    hidden_w, out_w = parameters
    hidden = np.tanh(x @ hidden_w)
    error = expit(hidden @ out_w[:-1] + out_w[-1]) - y
    first = x.T @ (error[:,None]*(1-hidden**2)*out_w[:-1])/len(y)
    second = np.r_[hidden.T @ error, error.sum()]/len(y)
    return first, second

@lru_cache(maxsize=4)
def neural_initial(stream):
    source, x, y, *_ = initial_state(stream)
    rng = np.random.default_rng(1962)
    w = [rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],8)),
         np.r_[rng.normal(0,1/np.sqrt(8),8),0.]]
    for _ in range(100):
        grad = neural_loss_gradient(w,x[:source.warm],y[:source.warm])
        for arr, g in zip(w,grad):
            arr -= .1*(g+.015*arr)
    return w

def neural_residuals(w,x,y):
    hidden = np.tanh(x @ w[0])
    offset = expit(hidden @ w[1][:-1]+w[1][-1]+.35) - y
    hidden_jac = x[:,:,None]*((1-hidden**2)*w[1][:-1])[:,None,:]
    jac = np.column_stack((hidden_jac.reshape(len(y),-1),hidden,np.ones(len(y))))
    return offset[:,None]*jac

@dataclass
class Window:
    index: int
    block: int
    score: bool
    routine: np.ndarray
    ontime: np.ndarray
    prob: np.ndarray
    cells: np.ndarray
    fitted_rates: np.ndarray
    u: np.ndarray
    noise: np.ndarray
    factor: np.ndarray
    orders: dict
    residual: np.ndarray
    target: np.ndarray
    neural: np.ndarray
    neural_target: np.ndarray

def windows(stream,seed,neural=False,ablate=False):
    source,x,y,initial,p0,groups_all = initial_state(stream)
    reference = initial.copy()
    if neural:
        initial_net = neural_initial(stream)
        net = [a.copy() for a in initial_net]
    start = source.warm if stream=="spam" else base.assessment_start(source,N,"final")
    rng = np.random.default_rng(seed)
    past = deque()
    frequencies = deque(maxlen=24)
    priority = base.History()
    for index,block in enumerate(base.windows(source,N,"final")):
        if len(past)==2:
            mx,my,mp,mg,ontime = past.popleft()
            reference = base.advance_reference(reference,initial,mx,my)
            if neural:
                grad = neural_loss_gradient(net,mx,my)
                for arr,g,w0 in zip(net,grad,initial_net):
                    arr -= base.STEP*(g+base.PENALTY*(arr-w0))
            priority.add(mg,~ontime,mx*(mp-my)[:,None])
            cell = 2*mg+my
            frequencies.append((np.bincount(cell,minlength=8),
                                np.bincount(cell[ontime],minlength=8)))
        score = block>=start
        b = slice(block,block+N)
        xx,yy=x[b],y[b]
        req=rng.choice(N,M,replace=False)
        xr,yr=x[b][req],y[b][req]
        pr,groups=p0[b][req],groups_all[b][req]
        prob=base.return_probability(pr,yr,"outcome")
        u=rng.random(M)
        ontime=u<prob
        routine=np.where(ontime,rng.uniform(.05,D,M),2*D)
        size=np.linalg.norm(xr,axis=1)
        factor=.8+.2*np.clip(size/np.sqrt(x.shape[1]),.25,2.)
        noise=rng.normal(size=M)
        perm=rng.permutation(M)
        orders={"full":priority.priority(groups,pr,xr,factor,perm)[0]}
        if score and ablate:
            late=priority.late[groups]
            total=priority.total[groups]
            rate=(late+2)/(total+4)
            uncertainty=np.sqrt(pr*(1-pr))
            magnitude=size*uncertainty
            variants={"no_late":magnitude/factor,"no_norm":rate*uncertainty/factor,
                      "no_uncertainty":rate*size/factor,"no_cost":rate*magnitude}
            for count in (.5,8):
                variants[f"prior_{count}"]=(late+count)/(total+2*count)*magnitude/factor
            orders.update({key:np.lexsort((perm,-val)) for key,val in variants.items()})
        if score:
            rz=xx*(expit(xx @ reference+.35)-yy)[:,None]
            residual,target=rz[req],rz.mean(axis=0)
            if neural:
                nz=neural_residuals(net,xx,yy)
                neural_rz,neural_target=nz[req],nz.mean(axis=0)
            else:
                neural_rz=neural_target=None
        else:
            residual=target=neural_rz=neural_target=None
        totals,arrived=np.sum(frequencies,axis=0) if frequencies else np.zeros((2,8))
        fitted_rates=(arrived+2.)/(totals+4.)
        yield Window(index,block,score,routine,ontime,prob,2*groups+yr,fitted_rates,u,noise,
                     factor,orders,residual,target,neural_rz,neural_target)
        past.append((xr,yr,expit(xr@initial+.35),groups,ontime))

def remaining_time(work,order,mode,cap=K):
    """Time available on reaching each rank, including ranks skipped on routine return."""
    if mode not in TIMINGS:
        raise ValueError(mode)
    remaining=np.zeros(len(order))
    job=0
    clock=0. if mode=="refill" else T
    for i in order:
        if job==cap or clock>=D:
            break
        remaining[i]=D-clock
        if job<len(work.indices) and work.indices[job]==i:
            clock += work.elapsed[job]
            job += 1
    return remaining

def visibility(prob, remaining, factor, median, sigma):
    """Conditional routine-or-priority visibility, assuming independent channels."""
    cdf=np.zeros(len(remaining))
    open_slot=remaining>0
    cdf[open_slot]=ndtr(np.log(remaining[open_slot]/(factor[open_slot]*median))/sigma)
    return prob + (1-prob)*cdf

def visible_error(residual, target, seen):
    return residual[seen].mean(axis=0)-target if seen.any() else -target

def weighted_error(residual, target, seen, probabilities):
    # probabilities contain only entries with visible labels.
    return (residual[seen]/probabilities[:,None]).sum(axis=0)/len(residual)-target
