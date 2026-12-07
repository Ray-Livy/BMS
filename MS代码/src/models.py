"""Original displacement equations in relative days and metres."""
import numpy as np

PARAMETER_NAMES = {
    "LOG": ("B", "tf", "sigma"),
    "MLOG": ("a", "b", "tf", "sigma"),
    "PLS": ("K", "m", "tf", "sigma"),
    "HAY": ("a", "b", "tf", "sigma"),
    "MVIF": ("A", "B", "tf", "sigma"),
}
MODELS = tuple(PARAMETER_NAMES)
DIMS = {model: len(labels) for model, labels in PARAMETER_NAMES.items()}


def parameters(theta, dimension):
    values = np.asarray(theta, dtype=float)
    if values.ndim not in (1, 2) or values.shape[-1] != dimension:
        raise ValueError(f"Expected [{dimension}] or [samples, {dimension}]")
    return values.T[..., None]


def log_model(t, theta, data=None):
    B, tf, _ = parameters(theta, 3)
    return -B * log_time_ratio(t, tf)


def log_time_ratio(t, tf):
    """Evaluate log((tf-t)/tf), including both limiting ends."""
    with np.errstate(all="ignore"):
        ratio = t / tf
        return np.where(ratio > .5, np.log(tf - t) - np.log(tf), np.log1p(-ratio))


def mlog(t, theta, data=None):
    a, b, tf, _ = parameters(theta, 4)
    with np.errstate(all="ignore"):
        tau = tf - t
        x = t / tf
        logarithm = -np.log1p(-x)
        near_failure = (x > .5) & (tau > 0)
        if near_failure.any():
            logarithm[near_failure] = np.log(np.broadcast_to(tf,tau.shape)[near_failure])-np.log(tau[near_failure])
        # (a+b*tf)*L-b*t = a*x+(a+b*tf)*(L-x).
        near_zero = np.abs(x) < 1e-4
        remainder = logarithm - x
        z = x[near_zero]
        remainder[near_zero] = z*z*(.5 + z*(1/3 + z*(.25 + z*(.2 + z/6))))
        return a*x + (a+b*tf)*remainder


def pls_log_basis(t, m, tf):
    """Log of the nonnegative zero-origin PLS basis, shared with profiling."""
    with np.errstate(all="ignore"):
        z = m * log_time_ratio(t, tf)
        log_difference = np.where(z <= np.log(2.), np.log(np.expm1(z)),
                                  z + np.log1p(-np.exp(-z)))
        tiny = (z == 0) & (t > 0)
        log_difference = np.where(tiny, np.log(-m) + np.log(t) - np.log(tf), log_difference)
        return log_difference - np.log(-m)


def pls(t, theta, data=None):
    K, m, tf, sigma = parameters(theta, 4)
    with np.errstate(all="ignore"):
        out = np.exp(np.log(K) + pls_log_basis(t, m, tf))
        physical = ((K > 0) & (m < 0) & (tf > t) & (sigma > 0)
                    & np.isfinite(K) & np.isfinite(m) & np.isfinite(tf) & np.isfinite(sigma))
        return np.where(physical, out, np.nan)


def pls_log_b(K, m, tf):
    """Log of the original coefficient B induced by K, m and tf."""
    return np.log(K) - np.log(-m) - m * np.log(tf)


def pls_b(K, m, tf):
    return np.exp(pls_log_b(K, m, tf))


def _log1mexp(x):
    result = np.empty_like(x)
    small = x <= np.log(2.)
    result[small] = np.log(-np.expm1(-x[small]))
    result[~small] = np.log1p(-np.exp(-x[~small]))
    return result


def hay(t, theta, data=None):
    a, b, tf, _ = parameters(theta, 4)
    with np.errstate(all="ignore"):
        tau = tf - t
        log_ratio = -a*tau + _log1mexp(a*t) - _log1mexp(a*tau)
        tiny = (a*t == 0) & (t > 0)
        log_ratio = np.where(tiny, -a*tau + np.log(a) + np.log(t) - _log1mexp(a*tau), log_ratio)
        log_g = np.where(log_ratio < -35., log_ratio, np.log(np.logaddexp(0.,log_ratio)))
        out = np.exp(log_g - np.log(b))
        return np.where(t == 0, 0., out)


def mvif(t, theta, data=None):
    A, B, tf, _ = parameters(theta, 4)
    with np.errstate(all="ignore"):
        tau = tf - t
        increment = (1-B)*t
        log_ratio = np.log1p(increment/tau)
        overflow = np.isposinf(log_ratio) & (tau > 0)
        if np.any(overflow):
            log_ratio[overflow] = (
                np.logaddexp(np.log(tau), np.log(1-B)+np.log(t)) - np.log(tau)
            )[overflow]
        return A*log_ratio


PREDICT = {"LOG": log_model, "MLOG": mlog, "PLS": pls, "HAY": hay, "MVIF": mvif}


def valid_domain(model, theta, t_max):
    dims = DIMS[model]
    x = np.asarray(theta, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] != dims:
        raise ValueError(f"{model}: expected {dims} parameters")
    tf = x[..., -2]
    valid = np.all(np.isfinite(x), axis=-1) & (tf > t_max) & (x[..., -1] > 0)
    valid &= x[..., 0] > 0
    if model == "MLOG":
        with np.errstate(all="ignore"):
            valid &= x[..., 0] + x[..., 1]*tf > 0
    elif model == "PLS":
        valid &= x[..., 1] < 0
    elif model == "HAY":
        valid &= x[..., 1] > 0
    elif model == "MVIF":
        valid &= (x[..., 1] >= -1) & (x[..., 1] < 1)
    return valid



