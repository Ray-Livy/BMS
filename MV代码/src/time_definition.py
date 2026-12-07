"""Original Excel time coordinates and inverse-velocity observations."""

from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class Acceleration:
    """Observations with the first point retained as the model anchor."""

    t: np.ndarray
    y: np.ndarray
    t_min: float
    t_last: float
    y0: float
