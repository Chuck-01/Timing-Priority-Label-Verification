"""Enumerate both random lists with routine returns before and after the checkpoint."""
from itertools import product, combinations
from math import ceil
import numpy as np

def check():
    count = 0
    for m in range(2,6):
        z = np.random.default_rng(912+m).normal(size=(m,3))
        for flags in product(range(3),repeat=m):
            # 0: routine return by T, 1: between T and D, 2: after D.
            state=np.asarray(flags)
            pool=np.flatnonzero(state>0)
            u=len(pool)
            v=z*(state==2)[:,None]
            observed=z[state<2].sum(axis=0)
            def variance(indices,capacity):
                slots=min(len(indices),capacity)
                samples=[]
                for draw in combinations(indices,slots):
                    tot=v[list(draw)].sum(axis=0)*len(indices)/slots if slots else 0.
                    samples.append((observed+tot)/m)
                assert np.allclose(np.mean(samples,axis=0),z.mean(0))
                return np.cov(np.asarray(samples).T,ddof=0) if len(samples)>1 else np.zeros((3,3))
            early={k:variance(range(m),k) for k in range(1,m+1)}
            late={k:variance(pool,k) for k in range(1,m+1)}
            for k in early:
                assert np.linalg.eigvalsh(early[k]-late[k]).min()>-1e-10
                minimum=ceil(u*u/(u+m*(m-k)*(u-1)/(k*(m-1)))-1e-12) if u>=2 else 1
                assert np.linalg.eigvalsh(early[k]-late[minimum]).min()>-1e-10
                count+=1
    return count
if __name__=="__main__":
    print(check(),"return-pattern/early-capacity combinations passed")
