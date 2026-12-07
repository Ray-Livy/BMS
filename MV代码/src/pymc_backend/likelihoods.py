"""Gaussian likelihood and observation support, with OINV in [S_A, S_D, tf, sigma_e] order."""
from math import log,pi
from dataclasses import dataclass

import numpy as np
import pytensor.tensor as pt

from src.model_evaluation import posterior_observation_indices
from src.priors import case_bounds, names
from .model_predictions import predict
from .tensor_ops import f64,finite,parameters


@dataclass(frozen=True)
class TargetTerms:
    prediction: object
    residual: object
    physical_support: object
    valid: object
    log_likelihood: object
    log_prior: object
    log_target: object


def terms(model,theta,data,priors=None,*,observation_indices=None):
    if data.t.ndim!=1 or data.t.shape!=data.y.shape or not data.t.size:
        raise ValueError("Expected matching nonempty one-dimensional observations")
    indices=np.array(posterior_observation_indices(model,len(data.t)) if observation_indices is None
                     else observation_indices,dtype=np.int64)
    lo,hi=case_bounds(model,data,priors)
    theta=parameters(theta,len(names(model)))
    box=pt.all(finite(theta)&(theta>f64(lo))&(theta<f64(hi)),axis=-1)
    support=box
    if model=="INV":
        support=support&(theta[...,-2]>=f64(data.t_last))
    # The inactive branch uses a finite interior point. It is never accepted in place of theta.
    midpoint=lo+(hi-lo)/2
    if model=="INV":
        midpoint[-2]=max(midpoint[-2],data.t_last)
    safe=pt.switch(support[...,None],theta,f64(midpoint))
    prediction=predict(model,theta,data)
    guarded=predict(model,safe,data)
    residual=f64(data.y[indices])-guarded[...,indices]
    sigma=safe[...,-1]
    denominator=f64(2.)*pt.sqr(sigma)
    squared=pt.sum(pt.sqr(residual),axis=-1)
    extreme=(~finite(squared))|(~finite(denominator))|(denominator<f64(np.finfo(float).tiny))
    ordinary=pt.switch(extreme,f64(0.),squared)/pt.switch(extreme,f64(1.),denominator)
    scaled=pt.switch(extreme[...,None],residual,f64(0.))/pt.switch(extreme,sigma,f64(1.))[...,None]
    penalty=pt.switch(extreme,f64(.5)*pt.sum(pt.sqr(scaled),axis=-1),ordinary)
    ll=f64(-len(indices)*log(2*pi)/2)-f64(len(indices))*pt.log(sigma)-penalty
    domain=support & pt.all(finite(guarded),axis=-1)
    valid=domain&finite(ll)
    prior=pt.switch(box,f64(-np.log(hi-lo).sum()),f64(-np.inf))
    ll=pt.switch(valid,ll,f64(-np.inf))
    return TargetTerms(prediction,f64(data.y[indices])-prediction[...,indices],domain,valid,ll,prior,ll+prior)

