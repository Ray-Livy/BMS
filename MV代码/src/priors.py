"""Config-driven uniform priors and unit-cube transforms."""

import math
from pathlib import Path
from sys import float_info

import numpy as np
import yaml


# Parameter order is part of the model definition; numerical prior bounds are
# deliberately NOT stored here. All prior supports come from production.yaml.
PARAMETERS = {
    "INV": ("A_INV", "alpha"),
    "SINV": ("A_SINV",),
    "MINV": (),
    "KINV": ("A_KINV_norm",),
    "OINV": ("S_A", "S_D"),
}
MODELS = tuple(PARAMETERS)


def effective_priors(priors=None):
    """Use explicit priors, otherwise read the current production YAML."""
    if priors is not None:
        return priors
    config_path = Path(__file__).resolve().parents[1] / "config" / "production.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return config["priors"]


def model_prior_probabilities(priors=None):
    return effective_priors(priors)["model_probabilities"]


def names(model):
    return [*PARAMETERS[model], "q" if model == "MINV" else "tf", "sigma_e"]


def sampling_names(model: str) -> list[str]:
    """Return the physical parameter order used by the sampler."""
    return names(model)


def uniform_for(model, parameter, priors):
    options = priors["models"][model]
    return (options["physical_slope_prior"] if model == "OINV" else options)[parameter]


def tf_prior_spec(priors=None):
    """Return the configured lower anchor and the positive offset from it."""
    tf = effective_priors(priors)["shared"]["tf"]
    anchor, offset = tf.get("lower"), tf.get("upper_offset")
    if anchor != "t_last":
        raise ValueError("priors.shared.tf.lower must be 't_last'")
    if not _finite_number(offset) or offset <= 0:
        raise ValueError("priors.shared.tf.upper_offset must be a positive finite number")
    return anchor, offset


def _finite_number(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _require_keys(mapping, expected, path):
    if not isinstance(mapping, dict):
        raise ValueError(f"{path} must be a mapping")
    missing = expected - mapping.keys()
    unknown = mapping.keys() - expected
    if missing or unknown:
        details = []
        if missing:
            details.append("missing keys " + ", ".join(sorted(missing)))
        if unknown:
            details.append("unknown keys " + ", ".join(sorted(map(str, unknown))))
        raise ValueError(f"{path}: " + "; ".join(details))


def _uniform_bounds(bounds, path):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or not all(map(_finite_number, bounds)):
        raise ValueError(f"{path} must contain two finite numbers [lower, upper]")
    low, high = bounds
    if low >= high:
        raise ValueError(f"{path} must satisfy lower < upper")
    return low, high


def validate_priors(priors):
    """Validate prior structure and mathematical support without freezing ranges."""
    _require_keys(priors, {"models", "model_probabilities", "shared"}, "priors")
    models, probabilities, shared = (priors[key] for key in ("models", "model_probabilities", "shared"))
    _require_keys(models, set(MODELS), "priors.models")
    _require_keys(probabilities, set(MODELS), "priors.model_probabilities")
    for model, prob in probabilities.items():
        if not _finite_number(prob) or not 0 <= prob <= 1:
            raise ValueError(f"priors.model_probabilities.{model} must be a finite probability in [0, 1]")
    if not math.isclose(sum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("priors.model_probabilities must sum to one")
    _require_keys(shared, {"tf", "sigma_e_y0_factors"}, "priors.shared")
    _require_keys(shared["tf"], {"lower", "upper_offset"}, "priors.shared.tf")
    tf_prior_spec(priors)
    sigma_path = "priors.shared.sigma_e_y0_factors"
    low, _ = _uniform_bounds(shared["sigma_e_y0_factors"], sigma_path)
    if low <= 0:
        raise ValueError(f"{sigma_path} must satisfy lower > 0")
    for model, options in models.items():
        path = f"priors.models.{model}"
        parameters = set(PARAMETERS[model])
        if model == "OINV":
            _require_keys(options, {"physical_slope_prior"}, path)
            options = options["physical_slope_prior"]
            path += ".physical_slope_prior"
            _require_keys(options, parameters | {"unit"}, path)
            if not isinstance(options["unit"], str) or not options["unit"].strip():
                raise ValueError(f"{path}.unit must be a nonempty string")
        else:
            _require_keys(options, parameters, path)
        for parameter in PARAMETERS[model]:
            bound_path = f"{path}.{parameter}"
            low, _ = _uniform_bounds(uniform_for(model, parameter, priors), bound_path)
            if parameter == "alpha" and low <= 1:
                raise ValueError(f"{bound_path} must satisfy lower > 1")
            if parameter != "alpha" and low < 0:
                raise ValueError(f"{bound_path} must satisfy lower >= 0")


def sigma_e_bounds(data, priors=None):
    """Convert configured multipliers to raw inverse-velocity units."""
    factors = effective_priors(priors)["shared"]["sigma_e_y0_factors"]
    lower, upper = (float(data.y0) * factor for factor in factors)
    if not (0 < lower < upper and math.isfinite(upper)):
        raise ValueError("Invalid raw inverse-velocity sigma_e prior")
    return lower, upper


def tf_bounds(data, priors=None):
    """Shared open support for sampled or derived failure time."""
    _, offset = tf_prior_spec(priors)
    lower = float(data.t_last)
    upper = lower + offset
    if not (math.isfinite(lower) and math.isfinite(upper) and np.nextafter(lower, upper) < upper):
        raise ValueError("Invalid dynamic failure-time prior")
    return lower, upper


def minv_q_bounds(data, priors=None):
    lower_tf, upper_tf = tf_bounds(data, priors)
    duration = lower_tf - data.t_min
    if not (math.isfinite(duration) and duration > 0 and math.isfinite(data.y0) and data.y0 > 0):
        raise ValueError("MINV requires finite positive t_last - t0 and y0")
    low, high = data.y0 / (upper_tf - data.t_min), data.y0 / duration
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high):
        raise ValueError("Invalid dynamic MINV slope prior")
    return low, high


def minv_tf_from_q(q, data, *, support=None):
    q = np.asarray(q, dtype=float)
    times = data.t_min + data.y0 / q
    if support is None:
        return times
    lo, hi = support
    q_lo, q_hi = data.y0 / (hi - data.t_min), data.y0 / (lo - data.t_min)
    # An interior slope can round to a time endpoint when the origin is added.
    # Keep sampled draws inside the representable open interval.
    interior = (q > q_lo) & (q < q_hi)
    return np.where(interior, np.clip(times, np.nextafter(lo, hi), np.nextafter(hi, lo)), times)


def failure_time_from_samples(model, samples, data, priors=None):
    """Extract or derive failure time from samples with parameters on the last axis."""
    if model == "MINV":
        return minv_tf_from_q(samples[..., names(model).index("q")], data,
                              support=tf_bounds(data, priors))
    return samples[..., names(model).index("tf")]


def case_bounds(model, data, priors=None):
    priors = effective_priors(priors)
    static = [uniform_for(model, parameter, priors) for parameter in PARAMETERS[model]]
    dynamic = minv_q_bounds(data, priors) if model == "MINV" else tf_bounds(data, priors)
    return np.array([*static, dynamic, sigma_e_bounds(data, priors)], dtype=float).T


def posterior_parameter_bounds(model, data, priors=None):
    bounds = dict(zip(names(model), zip(*case_bounds(model, data, priors))))
    if model == "MINV":
        bounds["tf"] = tf_bounds(data, priors)
    return bounds


def prior_valid_fraction(lower, upper, t_last):
    """Prior fraction for future failure, also INV's real-domain fraction in measure."""
    return float(max(0., upper - max(lower, t_last)) / (upper - lower))


def _transform(cube, lower, upper):
    cube = np.asarray(cube)
    if cube.shape[-1] != lower.size or not np.all(np.isfinite(cube) & (cube >= 0) & (cube <= 1)):
        raise ValueError("Expected unit cube in the specified parameter order")
    physical = lower + (upper - lower) * cube
    # Represent measure-zero endpoints and rounded endpoints inside open support.
    return np.clip(physical, np.nextafter(lower, upper), np.nextafter(upper, lower))
