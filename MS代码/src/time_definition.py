"""Original and relative coordinates for displacement observations."""
from dataclasses import dataclass
import numpy as np

from .units import unit_metadata


@dataclass(frozen=True)
class DisplacementSeries:
    t: np.ndarray
    y: np.ndarray
    t_max: float
    T0: float
    S0_input: float
    input_unit: str
    date0: object = None
    n: int = 0
    T_last_original: float = 0.
    original_time: np.ndarray | None = None
    movement_direction: str = "positive"
    source_time_unit: str = "d"
    time_scale_to_d: float = 1.
    displacement_scale_to_m: float = 1.
    original_time_raw: np.ndarray | None = None

    @property
    def source_displacement_unit(self):
        return self.input_unit

    @property
    def t_min(self):
        return float(self.t[0])

    @property
    def t_last(self):
        return self.t_max


def make_series(time, displacement, input_unit, date0=None, *, time_unit="d"):
    units = unit_metadata({"displacement": input_unit, "time": time_unit})
    ct, cs = units["time_scale_to_d"], units["displacement_scale_to_m"]
    t = np.asarray(time, dtype=float)
    s = np.asarray(displacement, dtype=float)
    if t.ndim != 1 or t.shape != s.shape or len(t) < 4:
        raise ValueError("At least four Time, S observations are required")
    if not np.isfinite(t).all() or not np.isfinite(s).all() or np.any(t[1:] <= t[:-1]):
        raise ValueError("Time must be finite and strictly increasing and S finite")
    with np.errstate(over="ignore"):
        relative = (t-t[0])*ct
        original = t*ct
        metres = (s-s[0])*cs
    if (not np.isfinite(relative).all() or not np.isfinite(original).all()
            or np.any(relative[1:] <= relative[:-1]) or np.any(original[1:] <= original[:-1])
            or not np.isfinite(metres).all()):
        raise ValueError("Relative coordinates cannot represent the Excel observations")
    direction = "negative_flipped" if metres[-1] < 0 else "zero_net" if metres[-1] == 0 else "positive"
    if direction == "negative_flipped":
        metres = -metres
        metres[0] = 0.
    return DisplacementSeries(relative, metres, float(relative[-1]), float(original[0]),
                              float(s[0]), units["source_displacement_unit"], date0, len(t),
                              float(original[-1]), original, direction, units["source_time_unit"], ct, cs, t.copy())


def series_from_observations(rows, audit):
    """Read raw observations using the units saved by their producer."""
    displacement = audit.get("source_displacement_unit") or audit["input_unit"]
    return make_series([float(r["Time_original"]) for r in rows],
                       [float(r["S_original"]) for r in rows],
                       displacement, time_unit=audit.get("source_time_unit", "d"))



def original_tf_support(data, tf):
    """Reject relative values whose original coordinate rounds to a support boundary."""
    with np.errstate(over="ignore", invalid="ignore"):
        original = data.T0 + tf
    return (original > data.T_last_original) & (original < data.T_last_original+500.)
