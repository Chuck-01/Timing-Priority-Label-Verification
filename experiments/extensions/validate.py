"""Exact finite queue checks, including dependent channels, plus a neural derivative check."""
from itertools import product
import numpy as np
from scipy.special import expit
from cohorts import remaining_time, weighted_error, serve, neural_residuals, D, T, TIMINGS

def enumerate_queue(states,order,cap,residual,mode):
    """Each job has an independent table of (routine time, service duration, mass)."""
    n=len(order)
    model=realized=np.zeros((residual.shape[1],)*2)
    expectation=np.zeros(residual.shape[1])
    count=0
    for draws in product(*states):
        tau,duration,mass=np.asarray(draws).T
        prob=mass.prod()
        work=serve(tau,duration,order,mode,cap,D,T)
        time=remaining_time(work,order,mode,cap)
        seen=(tau<=D)|work.expedited
        rates=np.array([sum(p for t,s,p in table if t<=D or s<=time[i]) for i,table in enumerate(states)])
        diff=weighted_error(residual,residual.mean(axis=0),seen,rates[seen])
        expectation+=prob*diff
        realized=realized+prob*np.outer(diff,diff)
        model=model+prob*(residual.T*(1/rates-1))@residual/n**2
        count+=1
    assert np.allclose(expectation,0.,atol=1e-13)
    assert np.allclose(model,realized,atol=1e-13)
    return count,realized.trace()

def examples():
    states=[[(1,4,.5),(7,4,.5)],[(1,2,.5),(7,2,.5)]]
    for second in (1.,np.sqrt(2),2.):
        z=np.array([[1.],[second]])
        early,wait=[enumerate_queue(states,[0,1],1,z,mode)[1] for mode in TIMINGS]
        assert np.isclose(wait-early, (1-second**2/2)/4)
    count=0
    rng=np.random.default_rng(2741)
    for n in (2,3,4):
        z=rng.normal(size=(n,3))
        order=rng.permutation(n)
        states=[[(1.,2.,.2),(5.,1.,.3),(8.,1.5+i,.35),(9.,4.+i,.15)] for i in range(n)]
        for cap in range(1,n+1):
            for mode in TIMINGS:
                count+=enumerate_queue(states,order,cap,z,mode)[0]
    return count

def check_gradient():
    rng=np.random.default_rng(28)
    x=rng.normal(size=(6,4))
    y=np.array([0,1,0,1,1,0])
    a=rng.normal(size=(4,8))
    b=rng.normal(size=9)
    # The shifted loss has gradient (sigmoid(logit+.35)-y) times the logit Jacobian.
    def loss():
        logit=np.tanh(x@a)@b[:-1]+b[-1]+.35
        return np.logaddexp(0,logit)-y*logit
    numeric=[]
    for arr in (a,b):
        for idx in np.ndindex(arr.shape):
            value=arr[idx]
            arr[idx]=value+1e-5
            plus=loss()
            arr[idx]=value-1e-5
            minus=loss()
            arr[idx]=value
            numeric.append((plus-minus)*5e4)
    assert np.allclose(neural_residuals((a,b),x,y),np.array(numeric).T,atol=1.e-8)

if __name__=="__main__":
    print(examples(),"enumerated queue paths and the two-request boundary passed.")
    check_gradient()
    print("Neural residual Jacobian verified by central differences.")
