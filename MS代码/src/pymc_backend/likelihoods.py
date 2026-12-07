"""Anchor-conditioned Gaussian likelihood and machine support."""
from math import log, pi

import numpy as np
import pytensor.tensor as pt

from src.model_evaluation import posterior_observation_indices
from .model_predictions import predict
from .parameter_transforms import support_mask
from .tensor_ops import finite


def anchor_loglike(model, theta, data, prior, observation_indices):
    indices = list(posterior_observation_indices(model, data.n))
    if list(observation_indices) != indices:
        raise ValueError("Expected the N-1 anchor likelihood indices")
    valid = support_mask(prior, theta, data)
    safe = prior(np.full(len(prior.specifications), .5))
    safe_theta = pt.switch(valid[..., None], theta, safe)
    sigma = safe_theta[..., -1]
    residuals = (data.y[indices]-predict(model, data.t[indices], safe_theta))/sigma[..., None]
    count = len(indices)
    ll = -count*.5*log(2*pi)-count*pt.log(sigma)-.5*pt.sum(pt.square(residuals), axis=-1)
    return pt.switch(valid & finite(ll), ll, -np.inf)
