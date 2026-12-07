"""Weighted posterior input and observed-time fit summaries."""

from pathlib import Path

import numpy as np

from .io_utils import require
from .model_evaluation import PREDICT, posterior_observation_indices
from .posterior import normalize, quantiles
from .priors import names, transform_for_case
from .time_definition import DisplacementSeries


def read_posterior(
    folder: Path, model: str, *, filename="weighted_posterior.npz", data=None, priors=None
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Read weighted posterior columns in physical parameter order."""
    values, weights, columns = posterior_archive(folder / filename, model)
    if data is not None:
        require(transform_for_case(model, data, priors).contains(values).all(),
                f"{model}: samples outside physical prior support")
    return values, normalize(weights), columns


def posterior_archive(path, model):
    """Load the stored samples and weights in validated physical parameter order."""
    labels = names(model)
    with np.load(path, allow_pickle=False) as sampled:
        values, weights = sampled["samples"], sampled["weights"]
        require(sampled["names"].tolist() == labels, f"{model}: posterior parameter order differs")
        require(weights.ndim == 1 and values.shape == (weights.size, len(labels))
                and np.isfinite(values).all(), f"{model}: invalid posterior samples")
        columns = dict(zip(labels, values.T))
    return values, weights, columns


def posterior_fit(model: str, data: DisplacementSeries, values: np.ndarray, weights: np.ndarray):
    """Summarize the fitted parameter bands and displacement residuals in metres."""
    t = np.unique(np.r_[np.linspace(data.t_min, data.t_last, 120), data.t])
    live = weights > 0
    live_weights = normalize(weights[live])
    parameters = values[live]
    predict = PREDICT[model]
    fit_quantiles = []
    for start in range(0, len(t), 8):
        block = t[start : start + 8]
        prediction = predict(block, parameters, data)
        fit_quantiles.extend(
            quantiles(column, live_weights, [0.025, 0.25, 0.5, 0.75, 0.975])
            for column in prediction.T
        )
    band = np.asarray(fit_quantiles).T
    observed = band[:, np.searchsorted(t, data.t)]
    residuals = data.y - observed[2]
    indices = posterior_observation_indices(model, len(data.t))
    rows = [
        dict(
            model=model,
            time_relative_d=ti,
            time_original_d=data.original_time[i],
            displacement_observed_m=yi,
            mean_curve_p025_m=q[0],
            mean_curve_p25_m=q[1],
            mean_curve_median_m=q[2],
            mean_curve_p75_m=q[3],
            mean_curve_p975_m=q[4],
            median_curve_residual_m=r,
            included_in_likelihood=i in indices,
            observation_role="likelihood_observation" if i in indices else "fixed_anchor",
        )
        for i, (ti, yi, q, r) in enumerate(zip(data.t, data.y, observed.T, residuals))
    ]
    used = residuals[1:]
    return dict(time=t, quantiles=band, residuals=residuals, likelihood_n=len(used),
                rmse_m=float(np.sqrt(np.mean(used**2))), mae_m=float(np.mean(np.abs(used)))), rows
