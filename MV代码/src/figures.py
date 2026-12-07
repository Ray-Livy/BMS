"""Publication-ready posterior and sampler diagnostic figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .case_data import INVERSE_VELOCITY_SLOPE_UNIT, INVERSE_VELOCITY_UNIT, TIME_UNIT
from .posterior import arviz_intervals, quantiles
from .priors import MODELS, sampling_names


COLORS = dict(zip(MODELS, ("#0b6070", "#5666a0", "#a15a2c", "#926b25", "#99486b")))
TIME_LABEL = f"Original Excel Time ({TIME_UNIT})"
IV_LABEL = f"Inverse velocity ({INVERSE_VELOCITY_UNIT})"
RESIDUAL_LABEL = f"Inverse-velocity residual (observed − fitted, {INVERSE_VELOCITY_UNIT})"
TF_LABEL = f"Failure time, original Excel Time ({TIME_UNIT})"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#253743",
    "text.color": "#253743", "xtick.color": "#253743", "ytick.color": "#253743",
    "pdf.fonttype": 42, "figure.facecolor": "white", "axes.axisbelow": True,
})


def save_png(fig, path, dpi=185):
    try:
        fig.savefig(path, dpi=dpi)
    finally:
        plt.close(fig)


def parameter_figure(model, columns, w, estimates, *, display=None, slope_unit=INVERSE_VELOCITY_SLOPE_UNIT):
    labels = sampling_names(model)
    units = {"tf": TIME_UNIT, "sigma_e": INVERSE_VELOCITY_UNIT}
    if model == "OINV":
        units.update(S_A=slope_unit, S_D=slope_unit)
    if model == "MINV":
        units["q"] = INVERSE_VELOCITY_SLOPE_UNIT
    axis_labels = {label: f"{label} ({units[label]})" if label in units else label for label in labels}
    dimension = len(labels)
    joint, panels = plt.subplots(dimension, dimension, figsize=(2.4*dimension, 2.25*dimension),
                                 layout="constrained")
    displayed = [quantiles(columns[label], w, [.001,.999]) if display is None
                 else display[label]["plot_bounds"] for label in labels]
    for i, (y_label, row) in enumerate(zip(labels, panels)):
        for j, (x_label, panel) in enumerate(zip(labels, row)):
            if j > i:
                panel.set_visible(False)
                continue
            if i == j:
                est = estimates[x_label]
                panel.plot(est.centers, est.pdf, color=COLORS[model])
            else:
                h, xe, ye = np.histogram2d(columns[x_label], columns[y_label],
                                            bins=40, weights=w, range=[displayed[j], displayed[i]])
                panel.pcolormesh(xe, ye, h.T, cmap="Blues", shading="flat")
                panel.set_ylim(*displayed[i])
            panel.set_xlim(*displayed[j])
            panel.locator_params(axis="both", nbins=4)
            if i == dimension-1:
                panel.set_xlabel(axis_labels[x_label])
            else:
                panel.tick_params(labelbottom=False)
            if j == 0 and i:
                panel.set_ylabel(axis_labels[y_label])
    joint.suptitle(f"{model} · weighted marginal and joint posteriors")
    return joint


def charts(output, data, posterior, *, best=None, dpi=185, display=None,
           valid_estimates=None, valid_summary=None, slope_unit=INVERSE_VELOCITY_SLOPE_UNIT) -> None:
    """Save the failure-time and parameter posterior figures."""
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
    for model, axis in zip(MODELS, axes.flat):
        columns, w, estimates = posterior[model]
        tf = estimates["tf"]
        color = COLORS[model]
        axis.plot(tf.centers, tf.pdf, color=color)
        intervals = (display[model]["tf"]["hdi95"] if display is not None
                     else arviz_intervals(columns["tf"], w, .95)[0])
        for left, right in intervals:
            axis.axvspan(left, right, color=color, alpha=.18)
        axis.axvline(tf.centers[np.argmax(tf.pdf)], color=color, linestyle="--", lw=1)
        label = f"{model} *" if model == best else model
        axis.axvspan(data.t_min, data.t_last, color="#737373", alpha=.14)
        axis.axvline(data.t_last, color="#333333", linewidth=1)
        axis.set(xlim=(data.t_min, max(data.t_last, tf.edges[-1])), title=label,
                 xlabel=TF_LABEL, ylabel=f"Posterior density (1/{TIME_UNIT})")
        joint = parameter_figure(model, columns, w, estimates,
                                 display=None if display is None else display[model], slope_unit=slope_unit)
        save_png(joint, folder / f"{model}_parameter_posteriors.png", dpi)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Full failure-time posterior · grey: physically invalid · black line: last observation\n"
                 "Dashed line: MAP · model colour shading: 95% HDI")
    save_png(fig, folder / "failure_time_posteriors.png", dpi)

    if valid_estimates is not None:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
        for model, axis in zip(MODELS, axes.flat):
            axis.set(title=model, xlabel=TF_LABEL, ylabel=f"Conditional density (1/{TIME_UNIT})")
            estimate = valid_estimates.get(model)
            if estimate is None:
                axis.text(.5, .5, "No physically valid posterior mass",
                          ha="center", va="center", transform=axis.transAxes)
                axis.set_xticks([])
                axis.set_yticks([])
            else:
                axis.plot(estimate.centers, estimate.pdf, color=COLORS[model])
                if valid_summary is None:
                    columns, w, _ = posterior[model]
                    future = columns["tf"] > data.t_last
                    intervals = arviz_intervals(columns["tf"][future], w[future], .95)[0]
                else:
                    intervals = valid_summary[model]["hdi95"]
                for left, right in intervals:
                    axis.axvspan(left, right, color=COLORS[model], alpha=.18)
                axis.set_xlim(data.t_last, estimate.edges[-1])
        axes.flat[-1].set_visible(False)
        fig.suptitle("Failure-time posterior conditional on tf > t_last · shaded: 95% HDI")
        save_png(fig, folder / "failure_time_valid_posteriors.png", dpi)

def conditional_weight_figure(output, scores, status, dpi):
    """Render the current evidence state, with bars only when weights are available."""
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    best = max(scores, key=scores.get) if status == "ALL_MODELS_PASSED" and scores else None
    fig, axis = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    values = [scores[name] for name in MODELS] if scores else []
    labels = [f"{model} *" if model == best else model for model in MODELS]
    if values:
        bars = axis.bar(labels, values, color=[COLORS[m] for m in MODELS])
        axis.bar_label(bars, labels=[f"{100*x:.4g}%" for x in values], padding=4)
    else:
        axis.text(.5, .5, "Conditional weights unavailable", transform=axis.transAxes,
                  ha="center", va="center")
        axis.set_xticks([])
    title = f"Conditional Model Selection Given Initial Anchor ({status.lower().replace('_', ' ')})"
    axis.set(ylim=(0, 1.1), ylabel="Conditional model selection weight", title=title)
    save_png(fig, folder / "model_posterior_probabilities.png", dpi)


def fits_figure(output: Path, data, fits: dict, dpi: int = 180) -> None:
    """Render the fitted parameter bands and raw inverse-velocity residuals."""
    fig, panels = plt.subplots(5, 2, figsize=(10, 12), layout="constrained")
    for model, (fit, residual) in zip(MODELS, panels):
        item = fits[model]
        t, q = item["time"], item["quantiles"]
        color = COLORS[model]
        fit.fill_between(t, q[0], q[4], alpha=.15, color=color, label="95% parameter band")
        fit.plot(t, q[2], color=color, label="Posterior median")
        start = int(model == "MINV")
        fit.scatter(data.t[start:], data.y[start:], color="#202a32", s=9, label="Observed")
        if start:
            fit.scatter(data.t[0], data.y[0], marker="D", color="#a45127",
                        label="Fixed anchor (excluded from likelihood)")
            fit.legend(fontsize=7)
            residual.scatter(data.t[0], item["residuals"][0], marker="D", color="#a45127")
        fit.axhline(0, color="#87969b", lw=.8)
        fit.set(title=model, ylabel=IV_LABEL)
        residual.axhline(0, color="#87969b", lw=.8)
        residual.plot(data.t[start:], item["residuals"][start:], "o-", ms=3, color=color)
        residual.set(title=f"{model} residual", ylabel=RESIDUAL_LABEL)
    for axis in panels[-1]:
        axis.set_xlabel(TIME_LABEL)
    panels[0, 0].legend(fontsize=7)
    fig.suptitle("Inverse-velocity fits and residuals · full posterior", weight="bold")
    try:
        fig.savefig(output / "figures/posterior_fits_and_residuals.png", dpi=dpi)
    finally:
        plt.close(fig)
