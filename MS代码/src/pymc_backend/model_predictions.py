"""Float64 symbolic counterparts of the original NumPy displacement equations."""
from math import log

import pytensor.tensor as pt

from .tensor_ops import f64, finite

LOG2 = log(2.)


def log_time_ratio(t, tf):
    x = t/tf
    return pt.switch(x > .5, pt.log(tf-t)-pt.log(tf), pt.log1p(-x))


def log1mexp(x):
    return pt.switch(x <= LOG2, pt.log(-pt.expm1(-x)), pt.log1p(-pt.exp(-x)))


def predict(model, time, theta):
    t, theta = f64(time), f64(theta)
    tf = theta[..., -2, None]
    first = theta[..., 0, None]
    tau = tf-t
    if model == "LOG":
        return -first*log_time_ratio(t, tf)
    second = theta[..., 1, None]
    if model == "MLOG":
        x = t/tf
        remainder = pt.switch(pt.abs(x) < 1e-4,
                              x*x*(.5+x*(1/3+x*(.25+x*(.2+x/6)))),
                              -log_time_ratio(t, tf)-x)
        return first*x+(first+second*tf)*remainder
    if model == "PLS":
        z = second*log_time_ratio(t, tf)
        difference = pt.switch(z <= LOG2, pt.log(pt.expm1(z)), z+pt.log1p(-pt.exp(-z)))
        difference = pt.switch(pt.eq(z, 0.) & (t > 0.),
                               pt.log(-second)+pt.log(t)-pt.log(tf), difference)
        return pt.switch(pt.eq(t, 0.), 0., pt.exp(pt.log(first)-pt.log(-second)+difference))
    if model == "HAY":
        at = first*t
        log_numerator = pt.switch(pt.eq(at, 0.) & (t > 0.),
                                  pt.log(first)+pt.log(t), log1mexp(at))
        log_ratio = -first*tau + log_numerator - log1mexp(first*tau)
        log_g = pt.switch(log_ratio < -35., log_ratio, pt.log(pt.softplus(log_ratio)))
        return pt.switch(pt.eq(t, 0.), 0., pt.exp(log_g-pt.log(second)))
    if model == "MVIF":
        ratio = pt.log1p((1.-second)*t/tau)
        # Softplus(log(increment)-log(tau)) is the overflow-safe logaddexp identity.
        alternative = pt.softplus(pt.log1p(-second)+pt.log(t)-pt.log(tau))
        return first*pt.switch(finite(ratio), ratio, alternative)
    raise ValueError(f"Unknown displacement model {model}")
