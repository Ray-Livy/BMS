"""Prior predictive checks and posterior boundary diagnostics."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .case_data import INVERSE_VELOCITY_UNIT, TIME_UNIT
from .io_utils import write_json
from .model_evaluation import PREDICT, oinv_monotonicity_margin, transform_for_case
from .priors import MODELS, case_bounds, failure_time_from_samples, sampling_names


def check_priors(data, output, seed=59114, count=10000, priors=None, *, save_figures=True):
    rng = np.random.default_rng(seed)
    axes = None
    if save_figures:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    diagnostics = {}
    for index, model in enumerate(MODELS):
        axis = axes.flat[index] if axes is not None else None
        transform = transform_for_case(model, data, priors)
        parameters = transform(rng.random((count, len(sampling_names(model)))))
        lower, upper = case_bounds(model, data, priors)
        if not np.all((parameters > lower) & (parameters < upper)):
            raise ValueError(f"{model}: prior predictive parameters outside support")
        times = failure_time_from_samples(model, parameters, data, priors)
        curves = PREDICT[model](data.t, parameters.T[:, :, None], data)
        if not np.isfinite(curves).all():
            raise ValueError(f"{model}: nonfinite prior predictions within the model domain")
        diagnostics[model] = {
            "draws": count, "seed": seed,
            "math_domain_draws": count,
            "math_domain_fraction": 1.0,
            "future_tf_fraction": float(np.mean(times > data.t_last)),
        }
        title = model
        if model == "OINV":
            margin = oinv_monotonicity_margin(parameters, data)
            monotonic = np.isfinite(margin) & (margin > 0)
            diagnostics[model].update(
                monotonicity_valid_draws=int(monotonic.sum()),
                monotonicity_rejected_draws=int((~monotonic).sum()),
                monotonicity_valid_fraction=float(monotonic.mean()),
                monotonicity_rejected_prior_fraction=float((~monotonic).mean()),
                monotonicity_fraction_method="positive_ooa_and_failure_endpoint_slopes",
            )
        if axis is not None:
            axis.set(title=title, xlabel=f"Original Excel Time ({TIME_UNIT})",
                     ylabel=f"Inverse velocity ({INVERSE_VELOCITY_UNIT})")
        diagnostics[model].update({
            "fraction_any_negative_prediction": float(np.mean(np.any(curves < 0, axis=1))),
            "first_prediction_quantiles": np.quantile(curves[:, 0], [0, 0.01, 0.5, 0.99, 1]).tolist(),
            "last_prediction_quantiles": np.quantile(curves[:, -1], [0, 0.01, 0.5, 0.99, 1]).tolist(),
            "fraction_any_point_in_observed_range": float(np.mean(np.any(
                (curves >= data.y.min()) & (curves <= data.y.max()), axis=1))),
            "fraction_any_point_exceeds_100_times_max_observed": float(np.mean(
                np.max(curves, axis=1) > 100 * data.y.max())),
        })
        if axis is None:
            continue
        low, median, high = np.quantile(curves, [0.025, 0.5, 0.975], axis=0)
        axis.axhline(0, color="grey", linewidth=.7)
        axis.plot(data.t, curves[:100].T, color="#4787a4", alpha=0.07, linewidth=0.7)
        axis.fill_between(data.t, low, high, alpha=0.20, label="95% prior band")
        axis.plot(data.t, median, color="#19516e", label="Prior median")
        axis.scatter(data.t, data.y, s=8, color="black", label="Observed")
        if model == "INV":
            axis.legend(fontsize=8)
    if save_figures:
        (output / "figures").mkdir(exist_ok=True)
        axes.flat[-1].set_visible(False)
        for extension in ("png", "pdf"):
            fig.savefig(output / "figures" / f"00_five_model_prior_predictive.{extension}", dpi=200)
        plt.close(fig)
    (output / "logs").mkdir(exist_ok=True)
    write_json(output / "logs" / "prior_predictive.json", diagnostics)
    return diagnostics


def boundary_mass(values, weights, lower, upper, fraction=0.01):
    width = upper - lower
    return float(weights[values <= lower + width * fraction].sum()), float(
        weights[values >= upper - width * fraction].sum())
