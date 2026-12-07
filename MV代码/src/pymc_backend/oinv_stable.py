"""OINV in OOA-relative time with positive endpoint decline rates."""
from dataclasses import dataclass

import numpy as np
import pytensor.tensor as pt

from .tensor_ops import f64, parameters


def _prediction(tau, remaining, horizon, s_a, s_d):
    fraction = tau / horizon
    # Algebraically factor the endpoint slope weights. Both are nonnegative
    # across the forecast interval, even when the two slopes differ greatly.
    weight_a = (remaining / horizon) * (2.0 + fraction) / 3.0
    weight_d = (1.0 + fraction * (1.0 + fraction)) / 3.0
    return remaining * (weight_a * s_a + weight_d * s_d)


def prediction_components64(t, s_a, s_d, tf, data):
    t, tf = np.asarray(t, dtype=float), np.asarray(tf, dtype=float)
    return _prediction(t - data.t_min, tf - t, tf - data.t_min, s_a, s_d)


def prediction64(theta, data):
    """Predict at observed times from [..., S_A/S_D/tf/sigma_e]."""
    theta = np.asarray(theta, dtype=float)
    return prediction_components64(data.t, theta[..., 0, None], theta[..., 1, None],
                                   theta[..., 2, None], data)


def prediction_tensor(theta, data):
    theta = parameters(theta, 4)
    tf = theta[..., 2, None]
    return _prediction(f64(data.t - data.t_min), tf - f64(data.t), tf - f64(data.t_min),
                       theta[..., 0, None], theta[..., 1, None])


def margin64(theta, data):
    """Lower bound on the decline rate over [t0, tf] for a future tf."""
    theta = np.asarray(theta, dtype=float)
    return np.where(theta[..., 2] > data.t_last,
                    np.minimum(theta[..., 0], theta[..., 1]), -np.inf)


def margin_tensor(theta, data):
    return pt.switch(theta[..., 2] > f64(data.t_last),
                     pt.minimum(theta[..., 0], theta[..., 1]), f64(-np.inf))


@dataclass(frozen=True)
class OinvTerms:
    prediction: object
    margin: object
    support: object
    log_likelihood: object
    log_target: object


def physical_terms(theta, data, priors=None):
    """Inspect the OINV likelihood in physical parameter order."""
    from .likelihoods import terms

    theta = parameters(theta, 4)
    result = terms("OINV", theta, data, priors)
    return OinvTerms(result.prediction, margin_tensor(theta, data), result.physical_support,
                     result.log_likelihood, result.log_target)


def unconstrained_terms(z, data, priors=None):
    """Inspect the OINV target under the common logistic box transform."""
    from .parameter_transforms import transformed

    theta, log_jacobian = transformed("OINV", z, data, priors)
    result = physical_terms(theta, data, priors)
    return theta, result, log_jacobian, result.log_target + log_jacobian
