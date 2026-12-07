"""Draw full and physically valid failure-time posteriors from native NUTS."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plot_qmc_cases import COLORS, FONT, save_figure, style
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from src.io_utils import digest, read, table, write_json
from src.posterior import density, normalize
from src.priors import MODELS
from src.posterior_artifacts import load_failure_time_draws
from src.posterior_diagnostics import describe, physical_validity


def panel(ax, estimate, stats, model, last, valid_view):
    color = COLORS[model]
    if estimate is None:
        ax.text(.5, .55, "采样中无有效样本", ha="center", va="center", transform=ax.transAxes,
                fontsize=12, color="#666666")
        ax.set_xticks([])
        ax.set_yticks([])
        style(ax)
        return
    q = estimate.centers
    if not valid_view and last > estimate.edges[0]:
        ax.axvspan(estimate.edges[0], min(last, estimate.edges[-1]), color="#757575", alpha=.11)
    for left, right in stats["hdi95"]:
        mask = (q >= left) & (q <= right)
        ax.fill_between(q, estimate.pdf, where=mask, color=color, alpha=.19)
    if not valid_view and estimate.edges[0] <= last <= estimate.edges[-1]:
        ax.axvline(last, color="#333333", lw=1, alpha=.75)
    if len(q) == 1:
        ax.axvline(q[0], color=color, lw=1.8)
    else:
        ax.plot(q, estimate.pdf, color=color, lw=1.8)
    ax.axvline(stats["median"], color=color, ls="--", lw=1)
    ax.set_xlim(estimate.edges[0], estimate.edges[-1])
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="both", style="sci", scilimits=(-3, 4), useOffset=True)
    ax.set_xlabel("失稳时间 (d)")
    ax.grid(axis="y", alpha=.16)
    style(ax)
    lower, upper = estimate.edges[[0, -1]]
    median = stats["median"]
    zoom_end = max(median + 2 * (median - lower), lower + 16 * estimate.bandwidth)
    if len(q) > 1 and zoom_end < lower + .20 * (upper - lower):
        inset = ax.inset_axes([.44, .43, .52, .48])
        inset.plot(q, estimate.pdf, color=color, lw=1.2)
        inset.axvline(median, color=color, ls="--", lw=.8)
        if not valid_view and lower <= last <= zoom_end:
            inset.axvline(last, color="#333333", lw=.8, alpha=.65)
        inset.set(xlim=(lower, zoom_end), ylim=(0, estimate.pdf.max() * 1.1), title="主峰附近放大")
        inset.title.set_fontsize(8)
        inset.tick_params(labelsize=7)
        inset.xaxis.set_major_locator(plt.MaxNLocator(3))
        inset.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4), useOffset=True)
        style(inset)


def view(folder, case, panels, last, valid_view):
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.1), layout="constrained")
    title = "有效失稳时间后验" if valid_view else "完整失稳时间后验"
    fig.suptitle(f"{case} · {title}", fontsize=17, fontweight="bold")
    fig.supylabel("概率密度 (1/d)", fontsize=11)
    for model, ax in zip(MODELS, axs.flat):
        row = panels[model]
        sampling_label = " · 诊断暂定" if row["sampling_status"] != "MCMC_CONVERGED" else ""
        mass = row["valid_mass"]
        if mass is None:
            suffix = " · 无可用后验"
        else:
            suffix = f" · 有效质量 {mass:.2%}" if valid_view else ""
        ax.set_title(f"{model}{suffix}{sampling_label}", loc="left", fontsize=11)
        if mass is None:
            ax.text(.5, .5, "缺少后验样本", ha="center", va="center", transform=ax.transAxes)
        else:
            key = "valid" if valid_view else "full"
            panel(ax, row[key], row[f"{key}_stats"], model, last, valid_view)
    notes = axs.flat[-1]
    notes.set_axis_off()
    if valid_view:
        lines = ["按 失稳时间 > 末次观测时间筛选并重新归一化", "有效质量为筛选前的后验占比",
                 "曲线下着色为 95% HDI，虚线为中位数"]
    else:
        lines = [f"末次观测时间 = {last:.8g} d", "灰区对应 失稳时间 ≤ 末次观测时间",
                 "曲线下着色为 95% HDI，虚线为中位数"]
    notes.text(.03, .7, "\n".join(lines), transform=notes.transAxes,
               va="top", fontsize=11, linespacing=1.75, color="#313C49")
    name = "failure_time_valid_posteriors" if valid_view else "failure_time_posteriors"
    save_figure(fig, folder / name)


def summarise(case_folder):
    output = case_folder / "posterior"
    receipt = read(output / "posterior_run.json")
    audit = read(output / "data_audit.json")
    prior_lower, prior_upper = audit["tf_prior"]
    last = audit["t_last"]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    panels = {}
    full_rows, valid_rows, curves = [], [], []
    for model in MODELS:
        status = receipt["statuses"][model]
        filename = receipt["completed"][model]
        if not filename:
            panels[model] = dict(sampling_status=status, valid_mass=None)
            continue
        model_folder = output / "models" / model
        times, weights = load_failure_time_draws(model_folder, model, filename)
        weights = normalize(weights)
        split = physical_validity(times, weights, last)
        full = density(times, weights, prior_lower, prior_upper)
        full_stats = describe(model, "tf", times, weights, full)
        mass = split["valid_mass"]
        valid = valid_stats = None
        if mass > 0:
            valid_times = times[split["valid_mask"]]
            valid = density(valid_times, split["conditional_weights"], last, prior_upper)
            valid_stats = describe(model, "tf", valid_times, split["conditional_weights"], valid)
        panel_data = dict(sampling_status=status, valid_mass=mass, full=full, valid=valid,
                          full_stats=full_stats, valid_stats=valid_stats)
        panels[model] = panel_data
        full_rows.append(dict(sampling_status=status, t_last=last, posterior_valid_mass=mass, **full_stats))
        summary_fields = dict.fromkeys(("mean", "sd", "median", "map", "p025", "p975", "hdi90", "hdi95"))
        if valid_stats is not None:
            summary_fields.update({key: valid_stats[key] for key in summary_fields})
        valid_rows.append(dict(model=model, sampling_status=status, t_last=last, conditional_on="tf > t_last",
                               valid_mass=mass, invalid_mass=split["invalid_mass"],
                               valid_samples=split["valid_sample_count"], status=split["status"],
                               **summary_fields))
        for name, estimate in (("full", full), ("tf_gt_t_last", valid)):
            if estimate is None:
                continue
            np.testing.assert_allclose(estimate.cdf[-1], 1., rtol=0., atol=1e-10)
            curves.extend(dict(model=model, distribution=name, tf=float(t), density=float(f))
                          for t, f in zip(estimate.centers, estimate.pdf))
    if not full_rows:
        raise RuntimeError(f"{case_folder.name}: no posterior samples available to plot")
    table(output / "failure_time_posterior_summary.csv", full_rows)
    table(output / "failure_time_posterior_valid_summary.csv", valid_rows)
    table(output / "failure_time_density_curves.csv", curves)
    for valid_view in (False, True):
        view(figures, case_folder.name, panels, last, valid_view)
    files = [*figures.glob("*.png"), *figures.glob("*.pdf"), *output.glob("failure_time*.csv"),
             output / "posterior_run.json"]
    write_json(output / "posterior_artifact_sha256.json",
               {file.relative_to(output).as_posix(): digest(file) for file in sorted(files)})
    return valid_rows


def render(batch):
    font_manager.fontManager.addfont(FONT)
    matplotlib.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                                "axes.unicode_minus": False, "pdf.fonttype": 42})
    rows = []
    for case in read(batch / "batch_receipt.json")["completed"]:
        rows.extend(dict(case=case, **row) for row in summarise(batch / case))
        print(f"{case}: full and valid posterior figures saved", flush=True)
    table(batch / "all_valid_failure_time_posteriors.csv", rows)


if __name__ == "__main__":
    render(Path(sys.argv[1]).resolve(strict=True))
