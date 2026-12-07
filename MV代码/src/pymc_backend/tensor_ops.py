"""Float64 tensor construction and validation."""
import numpy as np
import pytensor
import pytensor.tensor as pt


def f64(value):
    return pt.constant(np.asarray(value,dtype=np.float64))


def finite(value):
    return ~(pt.isnan(value) | pt.isinf(value))


def parameters(theta,size):
    if pytensor.config.floatX!="float64":
        raise ValueError("Phase 2 targets require PyTensor floatX=float64")
    theta=pt.as_tensor_variable(theta)
    if theta.dtype!="float64" or theta.ndim not in (1,2):
        raise TypeError("Expected a float64 parameter vector or a matrix of parameter rows")
    return pt.specify_shape(theta,([size] if theta.ndim==1 else [None,size]))


def preserve_rounding(value):
    """Keep a V5.4 rounding boundary visible to canonicalize, without changing finite values."""
    return pt.switch(pt.isnan(value),f64(np.nan),value)

def strict_numba_mode():
    """Preserve the floating-point expression tree at cancellation-sensitive boundaries."""
    from pytensor.compile.mode import Mode
    if pytensor.config.numba__fastmath:
        raise ValueError("Set PyTensor numba__fastmath=False before compiling Phase 2 targets")
    return Mode(linker="numba",optimizer=None)
