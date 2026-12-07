"""Randomized QMC verification of the narrow HAY amplitude/lead ridge."""
import argparse
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import qmc, t as student_t

from src.io_utils import write_json
from src.configuration import read_config
from src.case_data import prepare_cases
from pathlib import Path
from .ridge_reference import LinearRidge


def execute(powers, count):
    started=perf_counter()
    cfg=read_config("config/production.yaml")
    cfg["paths"].update(input_files=["examples/New Vaal露天煤矿边坡_最终加速阶段.xlsx"],sheet_names=["P10"])
    cases, failures=prepare_cases(cfg)
    if failures or len(cases)!=1:
        raise ValueError(failures)
    _,data,audit,_=cases[0]
    ridge=LinearRidge("HAY",data,cfg["priors"])
    optimum=np.asarray([14.6988,.100001,.530453,.0001])
    q0=float(ridge.f.prior.coordinates(optimum)[0])
    boundary_q=np.log(np.linspace(12.3,17.1,101)/1e-7)/np.log(1e9)
    optimum_l=np.log(optimum[-2]-data.t_last)
    # Fit an importance proposal along the ridge where the profiled reciprocal b reaches its upper bound.
    upper_amp=ridge.amplitude[1]
    edges=np.asarray([brentq(lambda v:ridge.regression(q,v)[2][0]-upper_amp,
                            optimum_l-.35,optimum_l+.35,xtol=1e-13)
                      for q in boundary_q])
    output=[]
    for power in powers:
        estimates=[]
        for trial in range(count):
            u=qmc.Sobol(4,scramble=True,seed=81100+100*power+trial).random_base2(power)
            q=np.where(u[:,0]<.95,q0+.00027*student_t.ppf(u[:,1],df=4),u[:,1])
            q_density=.95*student_t.pdf((q-q0)/.00027,df=4)/.00027+.05*((q>0)&(q<1))
            residual=np.select([u[:,2]<.75,u[:,2]<.85],
                               [-.04*np.log1p(-u[:,3]),.0007*np.log1p(-u[:,3])],
                               default=.04+.09*student_t.ppf(u[:,3],df=3))
            lead_density=(.75/.04*np.exp(-np.maximum(residual,0)/.04)*(residual>=0)
                          +.10/.0007*np.exp(np.minimum(residual,0)/.0007)*(residual<0)
                          +.15/.09*student_t.pdf((residual-.04)/.09,df=3))
            logs=np.interp(q,boundary_q,edges)-residual
            active=np.flatnonzero((q>0)&(q<1)&(logs>ridge.log_lead_min)&(logs<ridge.log_lead_max))
            log_weights=np.full(len(u),-np.inf)
            for indices in np.array_split(active,max(1,len(active)//4096)):
                qv,lv=q[indices],logs[indices]
                log_weights[indices]=(ridge.integral_at_leads(qv,lv,48)
                                      -np.log(q_density[indices])-np.log(lead_density[indices]))
            s=logsumexp(log_weights)
            weights=np.exp(log_weights-s)
            estimates.append(dict(logz=float(s-np.log(len(log_weights))),
                                  importance_ess=float(1/(weights@weights)),
                                  max_weight=float(weights.max())))
        z=np.asarray([x["logz"] for x in estimates])
        output.append(dict(points=2**power, logz=float(logsumexp(z)-np.log(len(z))),
                           logz_span=float(np.ptp(z)),replicates=estimates))
        print(output[-1],flush=True)
    write_json(Path("verification/reference/HAY_ridge_rqmc.json"),dict(model="HAY",scheme="P0_CALIBRATED_V22",input_sha256=audit["sha256"],
                      results=output,seconds=perf_counter()-started))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--powers",nargs="+",type=int,default=(14,16,18))
    parser.add_argument("--replicates",type=int,default=6)
    args=parser.parse_args()
    execute(args.powers,args.replicates)
