"""Batch Gaussian likelihoods on explicitly selected observations."""

from collections.abc import Sequence
from functools import partial
from typing import Any, Callable
from math import log, pi

import numpy as np

from .models import PREDICT
from .priors import _transform, case_bounds
from .priors import MODELS, tf_bounds, minv_q_bounds
from .time_definition import Acceleration


def oinv_monotonicity_margin(theta, data: Acceleration):
    """Return the smallest positive decline rate on the OOA-to-failure interval."""
    from .pymc_backend.oinv_stable import margin64
    return margin64(theta, data)


Likelihood = Callable[[np.ndarray], float | np.ndarray]
ObservationIndices = Sequence[int] | np.ndarray
INITIAL_EVIDENCE_MODELS = tuple(model for model in MODELS if model != "MINV")


def _evaluate_targets(theta, model, data, low, high, *, targets):
    """Apply support, and predict on the full data once for all observation targets."""
    theta = np.asarray(theta, dtype=float)
    scalar = theta.ndim == 1
    batch = np.atleast_2d(theta)
    if batch.ndim != 2 or batch.shape[1] != len(low):
        return tuple(-np.inf if scalar else np.full(len(batch), -np.inf) for _ in targets)
    with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
        valid = np.all(np.isfinite(batch), axis=1) & np.all(
            (batch > low) & (batch < high), axis=1
        )
        if model == "INV":
            valid &= batch[:, -2] >= data.t_last
        good = batch[valid]
        if len(good):
            prediction = PREDICT[model](data.t, good.T[:, :, None], data)
            finite = np.all(np.isfinite(prediction), axis=1)
        else:
            prediction = np.empty((0, len(data.t)))
            finite = np.empty(0, dtype=bool)
        rows = np.flatnonzero(valid)
        sigma = good[:, -1]
        if not finite.all():
            prediction = prediction[finite]
            rows = rows[finite]
            sigma = sigma[finite]
        denominator = 2 * sigma**2
        log_sigma = np.log(sigma)
        outputs = []
        for indices, constant in targets:
            output = np.full(len(batch), -np.inf)
            observation = data.y[indices]
            selected = prediction[:, indices] if isinstance(indices, slice) else np.take(prediction, indices, axis=1)
            residual = observation - selected
            squared = np.sum(residual**2, axis=1)
            penalty = squared / denominator
            # Preserve ordinary arithmetic and use scaled residuals at extreme magnitudes.
            extreme = (~np.isfinite(squared) | ~np.isfinite(denominator)
                       | (denominator < np.finfo(float).tiny))
            if extreme.any():
                penalty[extreme] = 0.5 * np.sum(
                    (residual[extreme] / sigma[extreme, None]) ** 2, axis=1
                )
            log_l = constant - observation.size * log_sigma - penalty
            output[rows] = np.where(np.isfinite(log_l), log_l, -np.inf)
            outputs.append(float(output[0]) if scalar else output)
    return tuple(outputs)


def evaluate(
    theta: np.ndarray, model: str, data: Acceleration, low: np.ndarray, high: np.ndarray,
    constant: float, *, indices: np.ndarray,
) -> float | np.ndarray:
    return _evaluate_targets(theta, model, data, low, high, targets=((indices, constant),))[0]


def time_bounds(data: Acceleration, priors: dict[str, Any] | None = None) -> tuple[float, float]:
    """Return the case-specific bounds for the failure time."""
    return tf_bounds(data, priors)


def transform_for_case(
    model: str, data: Acceleration, priors: dict[str, Any] | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the unit-cube transform in sampler parameter order."""
    lower, upper = case_bounds(model, data, priors)
    return partial(_transform, lower=lower, upper=upper)


def posterior_observation_indices(model: str, n: int) -> range:
    """Indices used by the production sampling target."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    if type(n) is not int or n < (2 if model == "MINV" else 1):
        raise ValueError(f"{model}: insufficient observations for posterior likelihood")
    return range(1 if model == "MINV" else 0, n)


def likelihood_metadata(model: str, data: Acceleration, priors=None) -> dict[str, Any]:
    """Describe the actual sampling target in receipts and reports."""
    indices = list(posterior_observation_indices(model, len(data.t)))
    anchored = model == "MINV"
    return dict(
        likelihood_policy="exclude_fixed_anchor" if anchored else "all_observations",
        likelihood_observation_indices=indices,
        likelihood_observation_count=len(indices),
        anchor_time=data.t_min,
        anchor_inverse_velocity=data.y0,
        sampling_evidence_role="anchor_likelihood" if anchored else "full_likelihood",
        conditional_evidence_role="direct_anchor_integral" if anchored else "full_over_initial",
        **(dict(slope_prior="uniform_q", q_prior_bounds=list(minv_q_bounds(data, priors)),
                tf_role="derived_from_q", tf_support=list(tf_bounds(data, priors))) if anchored else {}),
    )


def likelihood_for(
    model: str, data: Acceleration, priors: dict[str, Any] | None = None,
    observation_indices: ObservationIndices | None = None,
) -> Likelihood:
    """Build a Gaussian likelihood while preserving the full observation domain."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}")
    if data.t.ndim != 1 or data.t.shape != data.y.shape or not data.t.size:
        raise ValueError("Expected matching nonempty one-dimensional observations")
    n = len(data.t)
    posterior_observation_indices(model, n)
    requested = posterior_observation_indices(model, n) if observation_indices is None else observation_indices
    # Object conversion keeps mixed bool/int input from silently becoming integers.
    raw = np.asarray(requested, dtype=object)
    if (raw.ndim != 1 or not raw.size
            or not all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
                       and 0 <= i < n for i in raw)):
        raise ValueError("Observation indices must be a nonempty sequence of in-range integers")
    indices = raw.astype(np.intp)
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Observation indices must be unique and strictly increasing")
    lower, upper = case_bounds(model, data, priors)
    return partial(
        evaluate, model=model, data=data, low=lower, high=upper,
        constant=-indices.size * log(2 * pi) / 2,
        indices=indices,
    )


def posterior_likelihood_for(
    model: str, data: Acceleration, priors: dict[str, Any] | None = None,
) -> Likelihood:
    """Build the production posterior sampling target."""
    return likelihood_for(model, data, priors, posterior_observation_indices(model, len(data.t)))


def initial_observation_likelihood_for(
    model: str, data: Acceleration, priors: dict[str, Any] | None = None,
) -> Likelihood:
    """Build the first-point factor for a non-anchored model."""
    if model not in INITIAL_EVIDENCE_MODELS:
        raise ValueError(f"{model}: initial evidence is only defined for the four non-MINV models")
    return likelihood_for(model, data, priors, (0,))


def paired_evidence_likelihood_for(model: str, data: Acceleration, priors: dict | None = None) -> Callable:
    """Build a single full-domain prediction for paired or anchored evidence."""
    posterior = posterior_likelihood_for(model, data, priors)
    kwargs = dict(posterior.keywords)
    # These two integration targets are contiguous by construction.
    indices = kwargs.pop("indices")
    targets = [(slice(indices[0], indices[-1] + 1), kwargs.pop("constant"))]
    if model != "MINV":
        initial = initial_observation_likelihood_for(model, data, priors).keywords
        targets.append((slice(0, 1), initial["constant"]))
    return partial(_evaluate_targets, **kwargs, targets=tuple(targets))
