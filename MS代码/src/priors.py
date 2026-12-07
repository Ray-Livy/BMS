"""Configuration-driven priors on the original MS parameters."""
from dataclasses import dataclass
import math
import numpy as np

from .models import DIMS, MODELS, PARAMETER_NAMES, valid_domain

MODEL_PRIOR = dict.fromkeys(MODELS, .2)
DEFAULT_TF_OFFSET = 500.
PRIOR_SCHEMA = "ms_anchor_conditional_v22"
MLOG_B_PRIOR = "conditional_amplitude_loguniform"
MLOG_UNIFORM_PRIOR = "conditional_amplitude_uniform"
MLOG_CONDITIONAL_PRIORS = (MLOG_B_PRIOR, MLOG_UNIFORM_PRIOR)
DISTRIBUTIONS = {
    "LOG": ("loguniform",),
    "MLOG": ("loguniform", MLOG_B_PRIOR),
    "PLS": ("loguniform", "uniform"),
    "HAY": ("loguniform", "loguniform"),
    "MVIF": ("loguniform", "uniform"),
}


def names(model):
    return list(PARAMETER_NAMES[model])


def default_priors():
    ranges = {
        "LOG": ((1e-5, 50.),),
        "MLOG": ((1e-5, 50.), (-1., 10.)),
        "PLS": ((1e-5, 50.), (-5., -1e-5)),
        "HAY": ((1e-7, 100.), (.1, 1000.)),
        "MVIF": ((1e-5, 50.), (-1., 1.)),
    }
    models = {
        m: {name: {"type": kind, "bounds": list(bounds)}
            for name, kind, bounds in zip(names(m)[:-2], DISTRIBUTIONS[m], ranges[m], strict=True)}
        for m in MODELS
    }
    models["MLOG"]["b"]["amplitude_bounds_m"] = [1e-5, 200.]
    models["MLOG"]["b"]["constraint"] = "positive_a_plus_b_tf"
    models["MVIF"]["B"]["strict_upper"] = True
    models["PLS"]["K"]["parameterization"] = "K=-m*B*tf^m"
    return dict(schema_version=PRIOR_SCHEMA, model_probabilities=dict(MODEL_PRIOR),
                tof=dict(type="rolling_uniform", lower="current_prefix_t_max",
                         forward_span_d=DEFAULT_TF_OFFSET, strict_lower=True),
                sigma=dict(type="loguniform", bounds_m=[1e-5, 1.]), models=models)


def prior_scheme(priors):
    _require(priors == default_priors(), "prior scheme: expected P0_CALIBRATED_V22")
    return "P0_CALIBRATED_V22"


def _require(ok, path):
    if not ok:
        raise ValueError(f"Invalid {path}")


def _keys(value, keys, path):
    _require(isinstance(value, dict) and set(value) == set(keys), path)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _range(value, path, positive=False):
    _require(isinstance(value, (list, tuple)) and len(value) == 2, path)
    lo, hi = value
    _require(_number(lo) and _number(hi) and lo < hi and (not positive or lo > 0)
             and math.isfinite(hi-lo), path)
    return float(lo), float(hi)


def validate_priors(p):
    prior_scheme(p)
    template = default_priors()
    _keys(p, template, "priors")
    _require(p["schema_version"] == PRIOR_SCHEMA,
             f"priors.schema_version (expected {PRIOR_SCHEMA}; old priors cannot be resumed)")
    probabilities = p["model_probabilities"]
    _keys(probabilities, MODELS, "priors.model_probabilities")
    _require(all(_number(v) and v >= 0 for v in probabilities.values())
             and math.isclose(sum(probabilities.values()), 1., rel_tol=0, abs_tol=1e-12),
             "priors.model_probabilities")
    tof = p["tof"]
    _keys(tof, template["tof"], "priors.tof")
    _require(tof["type"] == "rolling_uniform" and tof["lower"] == "current_prefix_t_max"
             and tof["strict_lower"] is True and _number(tof["forward_span_d"])
             and tof["forward_span_d"] == DEFAULT_TF_OFFSET, "priors.tof")
    _keys(p["sigma"], template["sigma"], "priors.sigma")
    _require(p["sigma"]["type"] == template["sigma"]["type"], "priors.sigma.type")
    _range(p["sigma"]["bounds_m"], "priors.sigma.bounds_m", True)
    _keys(p["models"], MODELS, "priors.models")
    for model in MODELS:
        items = p["models"][model]
        _keys(items, names(model)[:-2], f"priors.models.{model}")
        for label, kind in ((label, item["type"]) for label,item in template["models"][model].items()):
            path = f"priors.models.{model}.{label}"
            item = items[label]
            _keys(item, template["models"][model][label], path)
            _require(item["type"] == kind, path+".type")
            lo, hi = _range(item["bounds"], path+".bounds", (model, label) not in {("MLOG","b"),("PLS","m"),("MVIF","B")})
            if model == "MLOG" and label == "b":
                _require(item["constraint"] == "positive_a_plus_b_tf", path+".constraint")
                q_min, q_max = _range(item["amplitude_bounds_m"], path+".amplitude_bounds_m", True)
                a_min, a_max = items["a"]["bounds"]
                _require(lo < 0 < hi and q_min <= a_min < a_max <= q_max,
                         path+": expected b_min < 0 < b_max and amplitude bounds covering the a prior")
            if model == "PLS" and label == "m":
                _require(hi < 0, path+".bounds")
            if model == "MVIF" and label == "B":
                _require(lo >= -1 and hi <= 1 and item["strict_upper"] is True, path)
    return True


def time_bounds(data, priors=None):
    p = default_priors() if priors is None else priors
    return _time_bounds(float(data.t_max), p["tof"]["forward_span_d"])


def _time_bounds(lower, span):
    upper = lower + span
    _require(math.isfinite(lower) and lower >= 0 and math.isfinite(upper)
             and np.spacing(upper) <= DEFAULT_TF_OFFSET*1e-9
             and np.nextafter(lower, np.inf) < upper, "relative tf support")
    return lower, upper


def case_bounds(model, data, priors=None):
    return time_bounds(data, priors)


@dataclass(frozen=True)
class CasePrior:
    model: str
    specifications: tuple
    log_bounds: tuple
    amplitude_bounds: tuple | None = None

    @classmethod
    def build(cls, model, t_last, priors):
        p = default_priors() if priors is None else priors
        validate_priors(p)
        support = _time_bounds(t_last, p["tof"]["forward_span_d"])
        parameters = tuple((item["type"], *map(float, item["bounds"]))
                           for label in names(model)[:-2] for item in [p["models"][model][label]])
        specs = (*parameters, ("uniform", *support),
                 (p["sigma"]["type"], *map(float, p["sigma"]["bounds_m"])))
        amplitude_bounds = (tuple(map(float, p["models"]["MLOG"]["b"]["amplitude_bounds_m"]))
                            if model == "MLOG" else None)
        logs = tuple((math.log(lo), math.log(hi)) if kind == "loguniform" else None
                     for kind, lo, hi in specs)
        return cls(model, specs, logs, amplitude_bounds)

    def __call__(self, cube):
        u = np.asarray(cube, dtype=float)
        _require(u.ndim in (1, 2) and u.shape[-1] == DIMS[self.model]
                 and np.isfinite(u).all() and np.all((u >= 0) & (u <= 1)), "unit cube")
        columns = []
        for i, (kind, lo, hi) in enumerate(self.specifications):
            q = u[..., i]
            if kind in MLOG_CONDITIONAL_PRIORS:
                columns.append(None)
                continue
            if kind == "loguniform":
                log_lo, log_hi = self.log_bounds[i]
                value = np.clip(np.exp(log_lo + q*(log_hi-log_lo)),lo,hi)
                value = np.where(q == 0,lo,np.where(q == 1,hi,value))
            else:
                value = np.clip(lo + (hi-lo)*q,lo,hi)
                value = np.where(q == 1,hi,value)
            if i == u.shape[-1]-2:
                value = np.clip(value, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
            if self.model == "MVIF" and i == 1 and hi == 1:
                value = np.minimum(value, np.nextafter(1., -np.inf))
            columns.append(value)
        if self.model == "MLOG":
            a, _, tf, _ = columns
            columns[1] = self._mlog_slope(a, tf, u[..., 1])
        return np.stack(columns, axis=-1)

    def mlog_amplitude_limits(self, a, tf, *, strict=True):
        """Conditional amplitude support from the intersection in raw parameters."""
        a, tf = np.broadcast_arrays(a, tf)
        _, b_min, b_max = self.specifications[1]
        q_min, q_max = self.amplitude_bounds
        with np.errstate(over="ignore"):
            lower = np.maximum(q_min, a+b_min*tf)
            upper = np.minimum(q_max, a+b_max*tf)
        if strict:
            _require(np.all(np.isfinite(tf) & (tf > 0) & (lower > 0)
                            & (upper > lower) & np.isfinite(upper)),
                     "MLOG representable amplitude interval")
        return lower, upper

    @staticmethod
    def _log_ratio(high, low):
        with np.errstate(over="ignore"):
            relative = (high-low)/low
        if not np.isfinite(relative).all():
            return np.where(np.isfinite(relative), np.log1p(relative), np.log(high)-np.log(low))
        return np.log1p(relative)

    def _mlog_slope(self, a, tf, u):
        _, b_min, b_max = self.specifications[1]
        lower, upper = self.mlog_amplitude_limits(a, tf, strict=False)
        linear = self.specifications[1][0] == MLOG_UNIFORM_PRIOR
        width = upper-lower if linear else self._log_ratio(upper, lower)
        feasible = (upper > lower) & (width > 0) & np.isfinite(width)
        if not np.all(feasible):
            self._unrepresentable(~feasible, a, tf, lower, upper, u)

        step = u*width
        # Preserve resolution when the two endpoints are close.
        with np.errstate(over="ignore"):
            amplitude = lower+step if linear else np.where(width < .5, lower+lower*np.expm1(np.minimum(step, .5)),
                                 np.exp(np.log(lower)+step))
            amplitude = np.where(u == 0, lower, np.where(u == 1, upper,
                                 np.clip(amplitude, lower, upper)))
            b = np.clip((amplitude-a)/tf, b_min, b_max)
        for _ in range(8):
            actual = a+b*tf
            below, above = actual < lower, actual > upper
            if not np.any(below | above):
                break
            b = np.where(below, np.minimum(b_max, np.nextafter(b, np.inf)),
                         np.where(above, np.maximum(b_min, np.nextafter(b, -np.inf)), b))
        actual = a+b*tf
        valid = (np.isfinite(b) & (b >= b_min) & (b <= b_max)
                 & (actual > 0) & (actual >= lower) & (actual <= upper))
        if not np.all(valid):
            self._unrepresentable(~valid, a, tf, lower, upper, u)
        return b

    def _unrepresentable(self, mask, a, tf, lower, upper, u):
        i = int(np.flatnonzero(mask)[0])
        a, tf, lower, upper, u = (float(np.ravel(value)[i]) for value in (a, tf, lower, upper, u))
        _, b_min, b_max = self.specifications[1]
        raise ValueError(f"MLOG cannot represent conditional amplitude: a={a}, tf={tf}, "
                         f"L={lower}, H={upper}, b bounds=({b_min}, {b_max}), u_b={u}")

    def domains(self):
        bounds = [(lo, hi) for _, lo, hi in self.specifications]
        if self.model == "MLOG":
            t_min = bounds[-2][0]
            if t_min > 0:
                q_min, q_max = self.amplitude_bounds
                b_min, b_max = bounds[1]
                a_min, a_max = bounds[0]
                with np.errstate(over="ignore"):
                    lo = np.divide(q_min-a_max, t_min)
                    hi = np.divide(q_max-a_min, t_min)
                # Outward rounding accounts for arithmetic in the closure and in a+b*tf.
                for _ in range(4):
                    lo = np.nextafter(lo, -np.inf)
                    hi = np.nextafter(hi, np.inf)
                bounds[1] = (float(max(b_min, lo)), float(min(b_max, hi)))
        return dict(zip(names(self.model), bounds))

    def coordinates(self, values):
        values = np.asarray(values, dtype=float)
        if self.model == "MLOG":
            _require(self.contains(values).all(), "MLOG conditional prior coordinates outside support")
        result = []
        for i, (kind, lo, hi) in enumerate(self.specifications):
            x = values[..., i]
            if kind in MLOG_CONDITIONAL_PRIORS:
                a, tf = values[..., 0], values[..., -2]
                lower, upper = self.mlog_amplitude_limits(a, tf)
                q = a+x*tf
                result.append((q-lower)/(upper-lower) if kind == MLOG_UNIFORM_PRIOR
                              else self._log_ratio(q, lower)/self._log_ratio(upper, lower))
            elif kind == "loguniform":
                log_lo, log_hi = self.log_bounds[i]
                result.append((np.log(x)-log_lo)/(log_hi-log_lo))
            else:
                result.append((x-lo)/(hi-lo))
        return np.stack(result, axis=-1)

    def coordinate_resolution(self, values):
        """Absolute cube-coordinate roundoff bound induced by reconstructing q=a+b*tf."""
        values = np.asarray(values, dtype=float)
        bound = np.zeros_like(values)
        if self.model == "MLOG":
            a, b, tf = values[..., 0], values[..., 1], values[..., -2]
            lo, hi = self.mlog_amplitude_limits(a, tf)
            product = b*tf
            q = a+product
            error_q = 2*(tf*np.abs(np.spacing(b))+np.abs(np.spacing(product))+np.spacing(q))
            # The q reconstruction is ill conditioned when a and b*tf nearly cancel.
            near = np.maximum(q-error_q, np.finfo(float).tiny)
            if self.specifications[1][0] == MLOG_UNIFORM_PRIOR:
                bound[..., 1] = error_q/(hi-lo) + 4*np.finfo(float).eps
            else:
                bound[..., 1] = self._log_ratio(q+error_q, near)/self._log_ratio(hi, lo)
        return bound

    def contains(self, values):
        values = np.asarray(values, dtype=float)
        valid = valid_domain(self.model, values, self.specifications[-2][1])
        valid &= values[..., -2] < self.specifications[-2][2]
        for i, (kind, lo, hi) in enumerate(self.specifications):
            valid &= (values[..., i] >= lo) & (values[..., i] <= hi)
        if self.model == "MLOG":
            a, b, tf = (values[..., index][valid] for index in (0, 1, -2))
            lower, upper = self.mlog_amplitude_limits(a, tf, strict=False)
            q = a+b*tf
            inside = (upper > lower) & (q >= lower) & (q <= upper)
            checked = np.asarray(valid).copy()
            checked[valid] = inside
            return checked
        return valid


def transform(model, cube, t_max, priors=None):
    return CasePrior.build(model, float(t_max), priors)(cube)


def transform_for_case(model, data, priors=None):
    return CasePrior.build(model, float(data.t_max), priors)


transform_for = transform_for_case







tf_bounds = time_bounds


def posterior_parameter_bounds(model, data, priors=None):
    return transform_for_case(model, data, priors).domains()


def model_prior_probabilities(priors=None):
    return dict((default_priors() if priors is None else priors)["model_probabilities"])
