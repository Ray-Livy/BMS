'''Full-support Sobol importance integration for calibrated LOG and MLOG.'''
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import expit, gammaln, log_expit, logit, logsumexp
from scipy.stats import chi2,qmc
from src.case_data import prepare_cases
from src.configuration import read_config
from src.io_utils import write_json
from src.models import PREDICT
from src.priors import transform_for_case,default_priors
from src.time_definition import original_tf_support
from .noise_integral import loguniform_sigma_log_integral

class Reference:
    def __init__(self,model,data,priors):
        self.model,self.data,self.priors=model,data,priors
        self.map=transform_for_case(model,data,priors)
        self.dim=len(self.map.specifications)-1
        self.amplitude_range=self.map.specifications[0][1:]

    def __call__(self,x):
        x=np.atleast_2d(x)
        t=self.map(np.column_stack((expit(x),np.full(len(x),.5))))
        prediction=PREDICT[self.model](self.data.t[1:],t)
        ll=loguniform_sigma_log_integral(prediction-self.data.y[1:],*self.priors["sigma"]["bounds_m"])
        value=ll+np.sum(log_expit(x)+log_expit(-x),axis=1)
        return np.where(original_tf_support(self.data,t[:,-2]),value,-np.inf)

def hessian(integrand, point):
    dim = len(point)
    v = float(integrand(point)[0])
    h = 1e-4
    axes = h*np.eye(dim)
    a = np.empty((dim,dim))
    for i,u in enumerate(axes):
        for j,w in enumerate(axes):
            if i==j:
                a[i,j] = (-float(integrand(point+u)[0])-float(integrand(point-u)[0])+2*v)/h**2
            else:
                a[i,j] = (-float(integrand(point+u+w)[0])+float(integrand(point+u-w)[0])
                          +float(integrand(point-u+w)[0])-float(integrand(point-u-w)[0]))/(4*h*h)
    eig,vec = np.linalg.eigh(a)
    return (vec*(1/np.maximum(eig,.03)))@vec.T


def proposals(integrand, centers):
    components = []
    for center in centers[:12]:
        scale = hessian(integrand,center)
        components.extend((center,scale*s**2) for s in (.75,2.,6.))
    dim = integrand.dim
    components.append((np.zeros(dim),np.diag([36.]*(dim-1)+[64.])))
    return components


def integrate(f, components, power, seed):
    df = 4
    cholesky = [np.linalg.cholesky(s) for c,s in components]
    inv_factor = [np.linalg.inv(c) for c in cholesky]
    log_norm = [gammaln((df+f.dim)/2)-gammaln(df/2)-f.dim/2*np.log(df*np.pi)
                -np.log(np.diag(c)).sum() for c in cholesky]
    unit = qmc.Sobol(f.dim+2,scramble=True,seed=seed).random_base2(power)
    which = np.minimum((unit[:,0]*len(components)).astype(int),len(components)-1)
    from scipy.special import ndtri
    norm = ndtri(unit[:,1:-1])
    rad = np.sqrt(df/chi2.ppf(unit[:,-1],df))
    x = np.empty((len(unit),f.dim))
    for i,(centre,shape) in enumerate(components):
        selected = which==i
        x[selected] = centre+(norm[selected]@cholesky[i].T)*rad[selected,None]
    terms = np.empty(len(unit))
    for sl in np.array_split(np.arange(len(unit)),max(1,len(unit)//8192)):
        part = x[sl]
        lp = np.stack([normalizer-(df+f.dim)/2*np.log1p(
            np.sum(((part-c)@inv.T)**2,axis=1)/df)
            for (c,_),inv,normalizer in zip(components,inv_factor,log_norm,strict=True)])
        proposal = logsumexp(lp,axis=0)-np.log(len(components))
        terms[sl] = f(part)-proposal
    z = logsumexp(terms)
    w = np.exp(terms-z)
    return dict(logz=float(z-np.log(len(x))), importance_ess=float(1/(w@w)),
                max_normalized_weight=float(w.max()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--model",required=True,choices=("LOG","MLOG","HAY","PLS","MVIF"))
    args=parser.parse_args()
    cfg=read_config("config/production.yaml")
    cfg["paths"].update(input_files=["examples/New Vaal露天煤矿边坡_最终加速阶段.xlsx"],sheet_names=["P10"])
    cases,failures=prepare_cases(cfg)
    if failures or len(cases)!=1:
        raise ValueError(failures)
    _,data,audit,_=cases[0]
    results={}
    for model in (args.model,):
        started=perf_counter()
        from scipy.optimize import minimize
        f=Reference(model,data,cfg["priors"])
        starts=qmc.Sobol(f.dim,scramble=True,seed=45201).random_base2(14)
        samples=logit(np.clip(starts,1e-12,1-1e-12))
        samples[:,-1]-=4.
        known={
            "LOG":[[.01,.17,.001]],
            "MLOG":[[.015,.15,.167,.00009],[.05,.13,.17,.0001]],
            "HAY":[[14.6988,.100001,.530453,.0001],[14.7,.102,.53,.0001]],
            "PLS":[[.033,-4.99999,.502985,.0001888]],
            "MVIF":[[10.,.9980788,.237931,.000531],[49.9,.99961,.237931,.000531]],
        }
        for row in known[model]:
            try: samples=np.vstack((samples,logit(f.map.coordinates(np.array(row))[:-1])))
            except ValueError: pass
        values=np.concatenate([f(x) for x in np.array_split(samples,16)])
        centers=[]
        candidates=list(np.argsort(values)[-22:][::-1])
        candidates.extend(range(len(samples)-len(known[model]),len(samples)))
        for index in dict.fromkeys(candidates):
            op=minimize(lambda x:-float(f(x)[0]),samples[index],method="Nelder-Mead",
                        options={"maxiter":600,"xatol":1e-8})
            if np.isfinite(op.fun) and not any(np.linalg.norm(op.x-y)<.18 for y in centers):
                centers.append(op.x)
        proposals_used=proposals(f,centers[:5])
        print("centers",[[x.tolist(),float(f(x)[0])] for x in centers],flush=True)
        runs=[]
        for power in (15,17,19):
            batch=[integrate(f,proposals_used,power,4518+j) for j in range(6)]
            z=np.array([r["logz"] for r in batch])
            runs.append(dict(power=power,logZ=float(logsumexp(z)-np.log(len(z))),range=float(np.ptp(z)),
                             replicates=batch))
        stable=runs[-1]["range"]<=.1 and abs(runs[-1]["logZ"]-runs[-2]["logZ"])<=.1
        results[model]=dict(prior_scheme="P0_CALIBRATED_V22",input_sha256=audit["sha256"],
                            reference_rounds=runs,seconds=perf_counter()-started,
                            verdict="REFERENCE_STABLE" if stable else "INCONCLUSIVE")
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.output,results)
        print(model,runs[-1]["logZ"],runs[-1]["range"],results[model]["verdict"],flush=True)


if __name__=="__main__":
    main()
