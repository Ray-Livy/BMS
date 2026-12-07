"""Normalized physical prior pushforward from PyMC's unit cube."""
import numpy as np
import pytensor.tensor as pt

from src.priors import MLOG_CONDITIONAL_PRIORS, MLOG_UNIFORM_PRIOR
from .tensor_ops import f64, finite, nextafter


def amplitude_limits(prior, a, tf):
    _, b_min, b_max = prior.specifications[1]
    q_min, q_max = prior.amplitude_bounds
    return pt.maximum(q_min, a+b_min*tf), pt.minimum(q_max, a+b_max*tf)


def cube_to_physical_tensor(prior, unit):
    """Map a vector or a matrix with physical parameters on the last axis."""
    u = pt.cast(unit, "float64")
    columns = []
    for index, (kind, lo, hi) in enumerate(prior.specifications):
        coordinate = u[..., index]
        if kind in MLOG_CONDITIONAL_PRIORS:
            columns.append(None)
            continue
        if kind == "loguniform":
            left, right = prior.log_bounds[index]
            value = pt.clip(pt.exp(left+coordinate*(right-left)), lo, hi)
            value = pt.switch(pt.eq(coordinate, 0.), lo, pt.switch(pt.eq(coordinate, 1.), hi, value))
        else:
            value = pt.clip(lo+(hi-lo)*coordinate, lo, hi)
        if index == len(prior.specifications)-2:
            value = pt.clip(value, f64(np.nextafter(lo, np.inf)), f64(np.nextafter(hi, -np.inf)))
        if prior.model == "MVIF" and index == 1 and hi == 1.:
            value = pt.minimum(value, f64(np.nextafter(1., -np.inf)))
        columns.append(value)
    if prior.model == "MLOG":
        a, _, tf, _ = columns
        _, b_min, b_max = prior.specifications[1]
        lo, hi = amplitude_limits(prior, a, tf)
        feasible = (lo > 0) & (hi > lo) & finite(hi)
        safe_lo, safe_hi = pt.switch(feasible, lo, 1.), pt.switch(feasible, hi, 2.)
        linear = prior.specifications[1][0] == MLOG_UNIFORM_PRIOR
        relative = (safe_hi-safe_lo)/safe_lo
        width = safe_hi-safe_lo if linear else pt.switch(finite(relative), pt.log1p(relative), pt.log(safe_hi)-pt.log(safe_lo))
        coordinate = u[..., 1]
        step = coordinate * width
        q = safe_lo+step if linear else pt.switch(width < .5, safe_lo+safe_lo*pt.expm1(pt.minimum(step, .5)),
                      pt.exp(pt.log(safe_lo)+step))
        q = pt.switch(pt.eq(coordinate, 0.), safe_lo,
                      pt.switch(pt.eq(coordinate, 1.), safe_hi, pt.clip(q, safe_lo, safe_hi)))
        b = pt.clip((q-a)/tf, b_min, b_max)
        for _ in range(8):
            actual = a+b*tf
            b = pt.switch(actual < safe_lo, pt.minimum(b_max, nextafter(b, f64(np.inf))),
                          pt.switch(actual > safe_hi, pt.maximum(b_min, nextafter(b, f64(-np.inf))), b))
        columns[1] = pt.switch(feasible & (width > 0) & finite(width), b, np.nan)
    return pt.stack(columns, axis=-1)


def support_mask(prior, theta, data):
    tf = theta[..., -2]
    original = data.T0 + tf
    valid = (original > data.T_last_original) & (original < data.T_last_original+500.)
    for index, (_, lo, hi) in enumerate(prior.specifications):
        value = theta[..., index]
        valid = valid & finite(value) & (value >= lo) & (value <= hi)
    _, lo, hi = prior.specifications[-2]
    valid = valid & (tf > lo) & (tf < hi)
    if prior.model == "MVIF":
        valid = valid & (theta[..., 1] < 1.)
    if prior.model == "MLOG":
        a, b = theta[..., 0], theta[..., 1]
        lo, hi = amplitude_limits(prior, a, tf)
        q = a+b*tf
        valid = valid & (lo > 0.) & (hi > lo) & (q >= lo) & (q <= hi)
    return valid
