"""Bijections from unconstrained coordinates into the configured open prior support."""
import numpy as np
import pytensor.tensor as pt

from src.priors import case_bounds
from .tensor_ops import f64, parameters


def interval(z,lo,hi):
    width=hi-lo
    # Independent lower and upper tails avoid subtracting a saturated sigmoid from 1.
    x=pt.switch(z<f64(0.),lo+width*pt.sigmoid(z),hi-width*pt.sigmoid(-z))
    return x,pt.log(width)-pt.softplus(-z)-pt.softplus(z)


def transformed(model,z,data,priors=None):
    lo,hi=case_bounds(model,data,priors)
    z=parameters(z,len(lo))
    physical, log_jacobian = interval(z, f64(lo), f64(hi))
    return physical, pt.sum(log_jacobian, axis=-1)


def inverse(model,theta,data,priors=None):
    """Host-side inverse for constructing initial points and independently testing the graph."""
    lo,hi=case_bounds(model,data,priors)
    theta=np.asarray(theta,dtype=np.float64)
    if theta.shape!=(len(lo),) or not np.isfinite(theta).all():
        raise ValueError("Expected one finite physical parameter vector")
    if np.any(theta<=lo) or np.any(theta>=hi):
        raise ValueError("Inverse requires a point strictly inside transformed support")
    return np.log(theta-lo)-np.log(hi-theta)

