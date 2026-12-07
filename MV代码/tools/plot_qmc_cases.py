"""Export figures and a report from completed QMC-only case results."""
import csv
from math import isclose, isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_utils import read, digest, write_json
from src.priors import MODELS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

COLORS = dict(INV="#3A76AD", SINV="#217E80", MINV="#A66025", KINV="#8567A1", OINV="#515D77")
FONT = Path("C:/Windows/Fonts/msyh.ttc")


def read_observations(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [(float(row["Time"]), float(row["inverse_velocity"])) for row in csv.DictReader(stream)]


def save_figure(fig, path):
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=200, facecolor="white")
    plt.close(fig)


def style(ax):
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    ax.spines["left"].set_color("#A4AAB4")
    ax.spines["bottom"].set_color("#A4AAB4")
    ax.set_axisbelow(True)


def plot_case(folder, result, by_model):
    fig, axes = plt.subplot_mosaic([["weights", "logz"], ["observations", "observations"]],
                                  figsize=(10.5, 7.5), height_ratios=[1.05, 1],
                                  layout="constrained")
    fig.suptitle(f"{result['case']} · 五模型 QMC 证据", fontsize=17, fontweight="bold")
    models = [row["model"] for row in result["estimates"]]
    colors = [COLORS[model] for model in models]
    weights = [by_model[model]["normalized_qmc_weight"] for model in models]
    scores = [by_model[model]["conditional_log_evidence"] for model in models]
    ax = axes["weights"]
    bars = ax.barh(models, weights, color=colors, height=.59)
    ax.bar_label(bars, labels=[f"{value:.3g}%" if value*100 >= .01 else f"{value:.2e}%"
                              for value in (100*weight for weight in weights)],
                 padding=4, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, .25, .5, .75, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("归一化 QMC 权重", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=.2)
    style(ax)

    ax = axes["logz"]
    ax.scatter(scores, models, c=colors, s=65, zorder=3)
    ax.invert_yaxis()
    ax.margins(x=.17)
    ax.set_title("条件 logZ", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=.2)
    style(ax)

    ax = axes["observations"]
    x, y = zip(*read_observations(folder / "observations.csv"))
    ax.plot(x, y, marker="o", markersize=4, linewidth=1.2, color="#3A76AD")
    ax.scatter(x[:1], y[:1], color="#A66025", s=52, zorder=3, label="首点锚点")
    ax.set(title=f"输入逆速度序列 · {len(x)} 点", xlabel="输入时间", ylabel="逆速度")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    style(ax)
    save_figure(fig, folder / "qmc_evidence_and_observations")


def plot_comparison(batch, cases):
    fig, axes = plt.subplots(len(cases), 1, figsize=(9.0, 7.7), sharex=True, layout="constrained")
    fig.suptitle("三个案例的五模型 QMC 权重", fontsize=17, fontweight="bold")
    for ax, (result, by_model) in zip(axes, cases):
        weights = [by_model[model]["normalized_qmc_weight"] for model in MODELS]
        bars = ax.barh(MODELS, weights, color=[COLORS[model] for model in MODELS], height=.65)
        ax.bar_label(bars, labels=[f"{100*x:.4g}%" for x in weights], padding=4, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{result['case']} · {result['observations']} 个观测", loc="left", fontweight="bold")
        ax.set_xlim(0, 1.13)
        ax.set_xticks([0, .25, .5, .75, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", alpha=.2)
        style(ax)
    axes[-1].set_xlabel("归一化权重")
    save_figure(fig, batch / "qmc_weight_comparison")


def render(batch):
    receipt = read(batch / "batch_receipt.json")
    assert not receipt["failures"] and len(receipt["completed"]) == 3
    font_manager.fontManager.addfont(FONT)
    matplotlib.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                                "axes.unicode_minus": False, "pdf.fonttype": 42})
    cases = []
    lines = ["# 三个案例的 QMC 证据比较", "",
             "沿用 V5.5 的配对 Scrambled Sobol QMC 和原先验。下表按等模型先验对条件证据归一化。",
             "", "| 案例 | 工作表 | 观测点数 | 排名第一 | 第一名权重 | QMC 秒数 |",
             "|---|---|---:|---|---:|---:|"]
    for name in receipt["completed"]:
        folder = batch / name
        result = read(folder / "qmc_model_estimates.json")
        rows = result["estimates"]
        by_model = {row["model"]: row for row in rows}
        assert len(rows) == len(MODELS) and set(by_model) == set(MODELS)
        assert all(isfinite(row["conditional_log_evidence"]) for row in rows)
        assert isclose(sum(row["normalized_qmc_weight"] for row in rows), 1., abs_tol=1e-12)
        assert len(read_observations(folder / "observations.csv")) == result["observations"]
        source, = folder.glob("*.xlsx")
        assert digest(source) == result["input_sha256"]
        plot_case(folder, result, by_model)
        cases.append((result, by_model))
        lines.append(f"| {name} | {result['worksheet']} | {result['observations']} | {rows[0]['model']} | "
                     f"{rows[0]['normalized_qmc_weight']:.4%} | {result['seconds']:.2f} |")
    plot_comparison(batch, cases)
    lines.extend(["", "每个案例目录保存输入工作簿、观测 CSV、配置、五模型证据、逐重复结果、"
                  "QMC 检查点，以及证据和输入序列的 PNG/PDF 图。", "",
                  "[五模型证据总表](all_qmc_model_estimates.csv) · [权重对比图](qmc_weight_comparison.png)"])
    (batch / "QMC_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for result, _ in cases:
        folder = batch / result["case"]
        files = [file for file in sorted(folder.iterdir()) if file.is_file() and file.name != "artifact_sha256.json"]
        write_json(folder / "artifact_sha256.json", {file.name: digest(file) for file in files})


if __name__ == "__main__":
    render(Path(sys.argv[1]).resolve(strict=True))
