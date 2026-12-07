"""Pickle-safe, batched anchor-conditional Gaussian likelihood in metres."""
from functools import partial
from math import log, pi

import numpy as np

from .models import DIMS, PREDICT
from .priors import transform_for_case
from .time_definition import original_tf_support


def evaluate(theta, model, data, prior, indices, constant):
    dims = DIMS[model]
    values = np.asarray(theta, dtype=float)
    scalar = values.ndim == 1
    if values.ndim not in (1, 2) or values.shape[-1] != dims:
        return -np.inf if values.ndim < 2 else np.full(len(values), -np.inf)
    batch = np.atleast_2d(values)
    output = np.full(len(batch), -np.inf)
    valid = np.flatnonzero(prior.contains(batch) & original_tf_support(data, batch[:, -2]))
    count = len(indices)
    block = max(1, 1_000_000 // count)
    with np.errstate(all="ignore"):
        for start in range(0, len(valid), block):
            rows = valid[start:start+block]
            sigma = batch[rows, -1]
            residuals = PREDICT[model](data.t[indices], batch[rows], data)
            np.subtract(data.y[indices], residuals, out=residuals)
            residuals /= sigma[:, None]
            np.square(residuals, out=residuals)
            likelihood = constant - count*np.log(sigma) - .5*np.sum(residuals, axis=1)
            output[rows] = np.where(np.isfinite(likelihood), likelihood, -np.inf)
    return float(output[0]) if scalar else output


def posterior_observation_indices(model, n):
    if model not in DIMS or n < 4:
        raise ValueError("Expected a known MS model and at least four observations")
    return range(1, n)


def likelihood_metadata(model, data, priors=None):
    indices = list(posterior_observation_indices(model, data.n))
    return dict(observation_count=data.n, likelihood_observation_count=len(indices),
                likelihood_observation_indices=indices, anchor_time_relative_d=0.,
                anchor_displacement_m=0., conditional_on_fixed_first_observation=True)


def likelihood_for(model, data, priors=None, observation_indices=None):
    canonical = list(posterior_observation_indices(model, data.n))
    if observation_indices is not None and list(observation_indices) != canonical:
        raise ValueError("Expected exactly the N-1 anchor likelihood indices")
    return partial(evaluate, model=model, data=data, prior=transform_for_case(model, data, priors),
                   indices=np.asarray(canonical), constant=-len(canonical)*.5*log(2*pi))
