"""Nested deterministic quadrature using the exact linear-amplitude ridge."""
import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from src.io_utils import read, write_json
from src.time_definition import original_tf_support
from src.case_data import prepare_cases
from src.configuration import read_config
from src.models import PREDICT
from src.priors import transform_for_case
from .noise_integral import loguniform_sigma_log_integral_ss
from types import SimpleNamespace


@lru_cache
def rule(order):
    return leggauss(order)


def interval_rule(points, order):
    x,w = rule(order)
    half = (points[1:]-points[:-1])/2
    mid = (points[1:]+points[:-1])/2
    xx = (mid[:,None]+half[:,None]*x).ravel()
    ww = (half[:,None]*w).ravel()
    return xx, np.log(ww)


class LinearRidge:
    def __init__(self, model, data, priors):
        self.f = SimpleNamespace(prior=transform_for_case(model,data,priors),t=data.t[1:],
                                 y=data.y[1:],make_prediction=PREDICT[model])
        self.data = data
        self.model = model
        self.index = 1 if model=="HAY" else 0
        lo,hi = self.f.prior.specifications[self.index][1:]
        self.amplitude = (1/hi,1/lo) if model=="HAY" else (lo,hi)
        self.tf0 = data.t_last
        self.log_lead_min = np.log(max(np.spacing(self.tf0),np.spacing(abs(data.T_last_original))))
        self.log_lead_max = np.log(500.)
        self.scout = np.linspace(self.log_lead_min,self.log_lead_max,193)
        self.sigma = tuple(priors["sigma"]["bounds_m"])
        self.n = len(self.f.y)

    def basis(self, q, logs):
        tf = self.tf0+np.exp(logs)
        p = self.f.prior(np.column_stack([np.full(len(tf), .5 if self.index==0 else q),
                    np.full(len(tf), q if self.index==0 else .5), np.full(len(tf),.5), np.full(len(tf),.5)]))
        p[:,self.index] = 1.
        p[:,-2] = tf
        yhat = self.f.make_prediction(self.f.t,p)
        return yhat, original_tf_support(self.data,tf)&(tf>self.tf0)&(tf<self.tf0+500.)

    def regression(self,q,logs):
        basis, valid = self.basis(q,np.atleast_1d(logs))
        scale = np.sum(basis**2,axis=1)
        regular = (scale>1e-280) & np.isfinite(scale)
        safe_scale = np.where(regular,scale,1.)
        center = (basis@self.f.y)/safe_scale
        fit = np.clip(center,*self.amplitude)
        ss = np.sum((self.f.y-fit[:,None]*basis)**2,axis=1)
        return np.where(valid,ss,np.inf),fit,center,scale

    def amplitude_rule(self,q,logs,order):
        ss,fit,center,scale = self.regression(q,logs)
        lo,hi = self.amplitude
        valid = np.isfinite(ss)
        ss = np.where(valid,ss,1.)
        flat = scale <= 1e-280
        scale = np.where(flat,1.,scale)
        width = np.sqrt(np.maximum(ss,1e-100)/scale)
        left = np.arctan((lo-fit)/width)
        right = np.arctan((hi-fit)/width)
        x,w = rule(order)
        half=(right-left)/2
        angles=(right+left)[:,None]/2+half[:,None]*x
        delta = width[:,None]*np.tan(angles)
        r = fit[:,None]+delta
        residual = np.maximum(ss[:,None]+scale[:,None]*delta*(delta+2*(fit-center)[:,None]), 1e-100)
        with np.errstate(divide="ignore",invalid="ignore"):
            log_jacobian = np.log(half[:,None]*width[:,None]*w/np.cos(angles)**2)
            log_prior = -np.log(r)-np.log(np.log(hi/lo))
            value = loguniform_sigma_log_integral_ss(residual,self.n,*self.sigma)+log_jacobian+log_prior
        flat_value = loguniform_sigma_log_integral_ss(ss,self.n,*self.sigma)[:,None] + np.log(w/2)
        value = np.where(flat[:,None],flat_value,value)
        return r, np.where(valid[:,None],value+logs[:,None]-np.log(500.),-np.inf)

    def lead_rule(self,q,order):
        ss = self.regression(q,self.scout)[0]
        minima = np.flatnonzero((ss[1:-1]<=ss[:-2])&(ss[1:-1]<=ss[2:])&np.isfinite(ss[1:-1]))+1
        candidates = sorted(minima,key=lambda k:ss[k])[:3]
        knots = list(self.scout[::12])
        for i in candidates:
            optimum = minimize_scalar(lambda v:np.log(self.regression(q,v)[0][0]),method="bounded",
                                      bounds=(self.scout[i-1],self.scout[i+1]),
                                      options=dict(xatol=1e-11))
            at=optimum.x
            center=optimum.fun
            h=1e-4
            l,r=(np.log(self.regression(q,at+d)[0][0]) for d in (-h,h))
            width=max(1e-6,min(.4,1/np.sqrt(max(1e-6,(l+r-2*center)/h**2)*self.n/2)))
            knots.extend(at+m*width for m in (-12,-6,-3,-1,0,1,3,6,12))
        knots = np.unique(np.clip(knots,self.log_lead_min,self.log_lead_max))
        return interval_rule(knots,order)

    def shape_centers(self):
        # Full support remains in the integral. Profile peaks only place extra nodes.
        from scipy.optimize import minimize
        initial=[]
        for q in np.r_[np.linspace(0,1,89),1.-10.**-np.arange(2,8)]:
            ss=self.regression(q,self.scout)[0]
            at=np.argmin(ss)
            initial.append((ss[at],q,self.scout[at]))
        def target(x):
            return np.log(self.regression(x[0],x[1])[0][0])
        centers=[]
        for _,q,loglead in sorted(initial)[:18]:
            opt=minimize(target,[q,loglead],method="Nelder-Mead",
                         bounds=[(0.,1.),(self.log_lead_min,self.log_lead_max)],
                         options={"maxiter":550,"xatol":1e-10})
            x=float(opt.x[0])
            if not any(abs(x-y)<.0002 for y in centers):
                centers.append(x)
        return centers[:8]

    def estimate(self,order,centers):
        knots=[0.,1.,.001,.003,.01,.03,.08,.15,.3,.5,.7,.85,.92,.97,.99,.997,.999,.9999,.99999]
        for center in centers:
            knots.extend(center+d for d in (-.06,-.02,-.008,-.003,-.001,-.0003,0,.0003,.001,.003,.008,.02,.06))
        knots = np.unique(np.clip(knots,0.,1.))
        q, logweights = interval_rule(knots,order)
        res=np.array([self.lead_integral(v,order) for v in q])
        return float(logsumexp(res+logweights)), q, res+logweights

    def lead_integral(self,q,order):
        logs,weights=self.lead_rule(q,order)
        return float(logsumexp(self.integral_at_leads(q,logs,max(24,2*order))+weights))

    def integral_at_leads(self,q,logs,order):
        return logsumexp(self.amplitude_rule(q,logs,order)[1],axis=1)


def execute():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--model", required=True,choices=("HAY","PLS","MVIF"))
    parser.add_argument("--orders", nargs="+",type=int,default=(10,20,34))
    args=parser.parse_args()
    cfg=read_config("config/production.yaml")
    cfg["paths"].update(input_files=["examples/New Vaal露天煤矿边坡_最终加速阶段.xlsx"],sheet_names=["P10"])
    cases,failures=prepare_cases(cfg)
    if failures or len(cases)!=1:
        raise ValueError(failures)
    _,data,audit,_=cases[0]
    ridge=LinearRidge(args.model,data,cfg["priors"])
    centers=ridge.shape_centers()
    print("Scouted nonlinear centers", centers,flush=True)
    rows=[]
    for order in args.orders:
        t0=perf_counter()
        value,q,_=ridge.estimate(order,centers)
        rows.append(dict(order=order,logZ=value,shape_nodes=len(q),seconds=perf_counter()-t0))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.output,dict(model=args.model,input_sha256=audit["sha256"],scheme="P0_CALIBRATED_V22",estimates=rows,
            verdict="REFERENCE_STABLE" if len(rows)>=3 and abs(rows[-1]["logZ"]-rows[-2]["logZ"])<=.1 else "INCONCLUSIVE"))
        print(rows[-1],flush=True)


if __name__=="__main__":
    execute()
