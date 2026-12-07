"""Five inverse-velocity functions on the original Excel Time coordinate."""

import numpy as np


def inv(t, theta, data):
    a, alpha, tf, _ = theta
    exponent = alpha - 1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.exp((np.log(a) + np.log(exponent) + np.log(tf - t)) / exponent)


def sinv(t, theta, data):
    a, tf, _ = theta
    return a * (tf - t)


def minv(t, theta, data):
    theta = np.asarray(theta)
    # Existing vectorized callers pass [parameter, sample, 1].
    q = theta[0] if theta.ndim == 3 and theta.shape[0] == 2 else theta[..., 0, None]
    elapsed = np.asarray(t) - data.t_min
    prediction = data.y0 - q * elapsed
    duration = data.t_last - data.t_min
    q_max = data.y0 / duration
    # Recover the positive sign if subtraction rounded an interior prediction to zero.
    rounded = (elapsed <= duration) & (prediction <= 0) & (q < q_max)
    return np.where(rounded, (q_max - q) * duration, prediction)


def kinv(t, theta, data):
    a_kinv_norm, tf, _ = theta
    return a_kinv_norm * ((tf - t) / data.t_min) * (t / data.t_min)


def oinv(t, theta, data):
    from .pymc_backend.oinv_stable import prediction_components64
    s_a,s_d,tf,_=theta
    return prediction_components64(t,s_a,s_d,tf,data)


PREDICT = {"INV": inv, "SINV": sinv, "MINV": minv, "KINV": kinv, "OINV": oinv}
