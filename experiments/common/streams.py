"""Prepare public data streams and define chronological evaluation windows."""

from dataclasses import dataclass
import csv
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def data_directory():
    """Locate the experiment input CSVs."""
    return Path(os.environ.get("VERIFICATION_DATA_DIR", Path(__file__).resolve().parents[2] / "datasets"))
SOURCES = ("bank", "bike", "energy")


@dataclass
class Stream:
    base: np.ndarray
    extra: np.ndarray
    y: np.ndarray
    group: np.ndarray
    observed: np.ndarray
    warm: int

    @property
    def x(self):
        return np.column_stack((self.base, self.extra))


def encode(rows, warm, categories, numbers, constant=True):
    result = []
    for key in categories:
        names = sorted({row[key] for row in rows[:warm]})
        result.extend([float(row[key] == value) for row in rows] for value in names[1:])
    result.extend([float(row[key]) for row in rows] for key in numbers)
    x = np.asarray(result).T
    prefix = x[:warm]
    x = np.clip((x-prefix.mean(axis=0))/np.maximum(prefix.std(axis=0), .3), -4, 4)
    if constant:
        x = np.column_stack([np.ones(len(rows)), x])
    return np.ascontiguousarray(x)


def fit_logistic(x, y, strength=.015):
    def objective(w):
        pred = x @ w
        return ((np.logaddexp(0, pred) - y * pred).mean() + strength * (w @ w) / 2,
                x.T @ (expit(pred)-y) / len(y) + strength*w)
    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def loss(logits, y):
    return np.logaddexp(0, logits) - logits*y


@lru_cache(maxsize=None)
def real(name):
    data = data_directory()
    if name=="bank":
        with (data / "bank-additional-full.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=";"))
        y=np.array([row["y"]=="yes" for row in rows],dtype=int)
        observed=np.array([row["poutcome"]!="nonexistent" for row in rows])
        other={"blue-collar","services","technician","self-employed","entrepreneur","housemaid","student","unemployed","retired","unknown"}
        group=np.array([0 if row["job"] in other else (1 if row["job"]=="admin." else 2) for row in rows])
        base_cat=("job","marital","education","housing","loan","contact","month","day_of_week")
        base_num=("age","campaign")
        more_cat=("poutcome",)
        more_num=("previous","pdays")
    elif name=="bike":
        with (data / "hour.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        clocks=[(r["dteday"],int(r["hr"])) for r in rows]
        assert all(a<b for a,b in zip(clocks,clocks[1:]))
        targets=np.array([int(row["cnt"]) for row in rows])
        y=(targets>=np.quantile(targets[:len(rows)//6],.70)).astype(int)
        group=np.array([0 if row["workingday"]=="0" else (1 if int(row["hr"])<12 else 2) for row in rows])
        observed=np.ones(len(rows),dtype=bool)
        base_cat=("hr","mnth","weekday","holiday","workingday")
        base_num=()
        more_cat=("weathersit",)
        more_num=("temp","hum","windspeed")
    elif name=="energy":
        with (data / "energydata_complete.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert all(a["date"]<b["date"] for a,b in zip(rows,rows[1:]))
        for row in rows:
            row["hour"]=row["date"][11:13]
        yraw=np.array([int(row["Appliances"]) for row in rows])
        y=(yraw>=np.quantile(yraw[:len(rows)//6],.78)).astype(int)
        group=np.array([int(row["hour"])//8 for row in rows])
        observed=np.ones(len(rows),dtype=bool)
        base_cat=("hour",)
        base_num=("T_out","RH_out","Windspeed")
        more_cat=()
        more_num=("T1","T2","T3","RH_1","T6","RH_6")
    else:
        raise ValueError(name)
    warm=len(rows)//6
    return Stream(encode(rows,warm,base_cat,base_num),
                  encode(rows,warm,more_cat,more_num,False), y, group, observed, warm)


def synthetic(seed, variant="mixed", samples=8192):
    rng=np.random.default_rng(seed)
    timing=np.arange(samples)
    regime=timing//512
    g=rng.choice(3,samples,p=[.68,.25,.07])
    x=rng.normal(size=(samples,8))
    x[:,2]+=.4*g
    z=rng.normal(size=(samples,4))+.20*x[:,:4]
    shared=np.sin(regime*.40)*.85
    local=np.cos(regime*.34+g*1.45)*1.30
    if variant=="shared":
        local*=0
    elif variant in ("local","nonparallel"):
        shared*=0
    shift=.6*np.sin(timing*.002)
    w=np.array([1., .7, -.6, .4, .3, 0, .15, 0])
    heterogeneity=((g==1)*.75-(g==2)*.8)*x[:,4]
    score=-.4+x@w+z@np.array([1.,-.65,.35,.1])+shared*x[:,0]+local+heterogeneity
    if variant=="nonparallel":
        score+=1.8*np.sign(np.sin(regime*.35+g*1.10))*x[:,1]
    if variant=="counts":
        score+=shift
    y=rng.binomial(1,expit(score))
    return Stream(np.column_stack([np.ones(samples),x]),z,y,g,np.ones(samples,dtype=bool),1024)


def windows(stream, size, fold):
    n=len(stream.y)
    cutoff=stream.warm+int((n-stream.warm)*.68)//size*size
    stress_start=stream.warm+size*2
    if fold=="stress":
        return range(stress_start,min(cutoff-size+1,stress_start+size*30),size)
    if fold=="earlier":
        return range(stream.warm,cutoff-size+1,size)
    if fold=="final":
        return range(stream.warm,n-size+1,size)
    raise ValueError(fold)


def assessment_start(stream,size,fold):
    return (stream.warm+int((len(stream.y)-stream.warm)*.68)//size*size
            if fold=="final" else stream.warm)


def stable_inv(matrix):
    return np.linalg.solve(matrix,np.eye(len(matrix)))
