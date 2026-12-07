"""Shared symbolic float64 primitives and the native SMC compilation mode."""
import numpy as np
import pytensor.tensor as pt
from pytensor.compile.mode import Mode
from pytensor.scalar.basic import BinaryScalarOp, upcast_out
from pytensor.tensor.elemwise import Elemwise


class NextAfter(BinaryScalarOp):
    """One IEEE-754 step in an explicitly chosen direction."""
    nfunc_spec = ("nextafter", 2, 1)

    def impl(self, value, direction):
        return np.nextafter(value, direction)


nextafter = Elemwise(NextAfter(upcast_out, name="nextafter"))


def f64(value):
    return pt.cast(pt.as_tensor_variable(value), "float64")


def finite(value):
    return ~(pt.isnan(value) | pt.isinf(value))


def strict_numba_mode():
    return Mode(linker="numba", optimizer="fast_run")
