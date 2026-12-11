"""Compare the effects of mean and upper-quantile service forecasts on gradient error."""
import numpy as np
from scipy.special import ndtri
from summarize_results import INPUT, OUT, read
from replay_sensitivity import base, write_rows
from queue_clock import decide

def main():
    rows=[]
    for stream in base.SOURCES:
        for case in base.CASES:
            for cap in base.BUDGETS:
                raw=read(INPUT/f"final_{stream}_{case}_{cap}.csv.gz")
                fixed={(r["seed"],r["block"],r["mode"]):r for r in raw if r["mode"] in base.FIXED}
                reference=[r for r in raw if r["mode"]=="known_mean"]
                errors,early,counts=[],[],dict.fromkeys(base.FIXED,0)
                for r in reference:
                    sigma=base.SCENARIOS[r["load"]].sigma
                    ratio=max(1.,np.exp(ndtri(.90)*sigma - .5*sigma**2))
                    timing=decide(cap,float(r["true_mean"])*ratio,base.DEADLINE,base.CHECKPOINT)[0]
                    key=r["seed"],r["block"]
                    errors.append(float(fixed[*key,timing]["mse_moving"]))
                    early.append(float(fixed[*key,"refill"]["mse_moving"]))
                    counts[timing]+=1
                rows.append(dict(stream=stream,case=case,cap=cap,reduction=100*(1-np.mean(errors)/np.mean(early)),
                                 **{mode:100*count/len(reference) for mode,count in counts.items()}))
    write_rows(OUT/"forecast_margin.csv",rows)

if __name__=="__main__":
    main()
