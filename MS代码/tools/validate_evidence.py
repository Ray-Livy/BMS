"""T4 independent randomized Sobol integration against four native SMC populations."""
import argparse
import os
from multiprocessing import freeze_support
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
from scipy.special import gammainc, gammaincc, gammaln, logsumexp
from scipy.stats import norm, qmc
from arviz_stats import hdi

from src.io_utils import write_json
from src.models import DIMS, MODELS, PREDICT
from src.priors import prior_scheme, transform_for_case
from src.configuration import read_config
from src.case_data import prepare_cases
from src.pymc_backend.smc import run_smc_target
from src.pymc_backend.smc_settings import DEFAULT_SMC, VALID
from src.time_definition import make_series

PARAM = {"LOG": [.55,45.,.014], "MLOG": [.48,.004,62.,.014],
         "PLS": [.45,-.4,53.,.014], "HAY": [.03,5.,55.,.014],
         "MVIF": [.8,.5,61.,.014]}


def synthetic(model):
    rng=np.random.default_rng(76014+MODELS.index(model))
    t=np.linspace(0.,14.,14)
    y=PREDICT[model](t,PARAM[model])+rng.normal(0.,PARAM[model][-1],len(t))
    y[0]=0.
    return make_series(t+220.,y+.50,"m")


def uniform_sigma_log_integral(residual, lo, hi):
    """Integrate only the independent reference's uniform sigma dimension."""
    return uniform_sigma_log_integral_ss(np.sum(residual**2,axis=1),residual.shape[1],lo,hi)


def uniform_sigma_log_integral_ss(ss,n,lo,hi):
    k = (n-1)/2
    s = ss/2
    small, large = s/hi**2, s/lo**2
    mass = np.where(small < k, gammainc(k,large)-gammainc(k,small),
                    gammaincc(k,small)-gammaincc(k,large))
    with np.errstate(divide="ignore",invalid="ignore"):
        ll = gammaln(k)-k*np.log(s)+np.log(mass)-np.log(2*(hi-lo))-n/2*np.log(2*np.pi)
    zero = (-n/2*np.log(2*np.pi)-np.log((n-1)*(hi-lo))
            +(1-n)*np.log(lo)+np.log1p(-(lo/hi)**(n-1)))
    return np.where(large < 1e-12,zero,np.where(np.isfinite(ll),ll,-np.inf))


def sobol(model, data, power, scramble, priors, integrate_sigma=False):
    u=qmc.Sobol(DIMS[model]-int(integrate_sigma),scramble=True,seed=581981+scramble).random_base2(power)
    if integrate_sigma:
        u=np.column_stack((u,np.full(len(u),.5)))
    theta=transform_for_case(model,data,priors)(u)
    # Normal logpdf is independent of the SMC symbolic likelihood and evidence.
    scores=np.empty(len(u))
    for begin in range(0,len(u),8192):
        rows=slice(begin,begin+8192)
        pred=PREDICT[model](data.t[1:],theta[rows])
        if integrate_sigma:
            scores[rows]=uniform_sigma_log_integral(data.y[1:]-pred,*priors["sigma"]["bounds_m"])
        else:
            scores[rows]=norm.logpdf(data.y[1:],loc=pred,scale=theta[rows,-1,None]).sum(axis=1)
    log_total=logsumexp(scores)
    order=np.argsort(theta[:,-2])
    weights=np.exp(scores[order]-log_total)
    times=theta[order,-2]
    cumulative=np.cumsum(weights)
    equal_weight_proxy=np.interp((np.arange(40000)+.5)/40000,cumulative,times)
    return dict(logZ=float(log_total-np.log(len(u))),ess=float(1./np.dot(weights,weights)),
                tf_median=float(np.interp(.5,cumulative,times)),
                tf_hdi95=hdi(equal_weight_proxy,prob=.95,method="nearest").tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--max-power",type=int,default=20)
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    parser.add_argument("--config",type=Path,default=Path("config/production.yaml"))
    parser.add_argument("--xlsx",type=Path)
    parser.add_argument("--sheet")
    parser.add_argument("--reference-only",action="store_true")
    parser.add_argument("--integrate-uniform-sigma",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    settings=read_config(args.config)
    priors=settings["priors"]
    if args.integrate_uniform_sigma and priors["sigma"]["type"]!="uniform":
        raise ValueError("The analytical noise integral requires a uniform sigma prior")
    cfg=dict(DEFAULT_SMC, cores=2, seed_base=781000)
    real_data=None
    if args.xlsx:
        settings["paths"].update(input_files=[str(args.xlsx.resolve())],
                                 sheet_names=[args.sheet] if args.sheet else None)
        cases, failures=prepare_cases(settings)
        if failures or len(cases)!=1:
            raise ValueError(f"Expected one valid worksheet, found {len(cases)}: {failures}")
        real_data=cases[0][1]
    result={}
    for model in args.models:
        started=perf_counter()
        data=real_data if real_data is not None else synthetic(model)
        rounds=[]
        previous=None
        for power in range(16,args.max_power+1):
            runs=[sobol(model,data,power,i,priors,args.integrate_uniform_sigma) for i in range(4)]
            logz=np.array([x["logZ"] for x in runs])
            rse=float(np.std(np.exp(logz-logz.max()),ddof=1)/np.mean(np.exp(logz-logz.max()))/2)
            center=float(logsumexp(logz)-np.log(4))
            stable=bool(previous is not None and abs(previous-center)<=.1 and np.ptp(logz)<=.1)
            rounds.append(dict(power=power,scrambles=runs,logZ=center,range=float(np.ptp(logz)),rse=rse,stable=stable))
            previous=center
            if stable:
                break
        folder=args.output/model
        reference=rounds[-1]
        if args.reference_only:
            result[model]=dict(prior_scheme=prior_scheme(priors),reference_rounds=rounds,
                               verdict="REFERENCE_STABLE" if stable else "INCONCLUSIVE",
                               seconds=perf_counter()-started)
            write_json(args.output/"comparison.json",result)
            print(model,result[model]["verdict"],reference["logZ"],reference["range"],flush=True)
            continue
        smc=run_smc_target(model,"anchor",folder,cfg,data,priors,list(range(1,data.n)))
        posterior={}
        delta=tolerance=None
        if smc["status"] in VALID:
            with np.load(folder/"particles.npz",allow_pickle=False) as f:
                times=f["physical"][...,-2].reshape(-1)
            posterior=dict(tf_median=float(np.median(times)),tf_hdi95=hdi(times,prob=.95,method="nearest").tolist())
            delta=abs(smc["logZ"]-reference["logZ"])
            tolerance=.3
        verdict=("FAIL" if delta is None else "INCONCLUSIVE" if not stable else
                 "PASS" if delta <= tolerance else "FAIL")
        result[model]=dict(prior_scheme=prior_scheme(priors),reference_rounds=rounds,smc=smc,smc_posterior=posterior,
                           abs_error=delta,tolerance=tolerance,verdict=verdict,seconds=perf_counter()-started)
        write_json(args.output/"comparison.json",result)
        print(model,verdict,"QMC",reference["logZ"],"spread",reference["range"],"SMC",smc.get("logZ"),
              "delta",delta,"time",result[model]["seconds"],flush=True)
    return int(any(r["verdict"]=="FAIL" for r in result.values()))


if __name__=="__main__":
    freeze_support()
    raise SystemExit(main())
