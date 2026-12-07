"""Native SMC reporting and compatible posterior summaries."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from src.evidence_report import publish_evidence
from src.posterior_diagnostics import (
    PHYSICAL_VALIDITY_RULE, describe, domains,
    physical_validity, posterior_boundary, sensitivity,
)
from src.diagnostics import check_priors
from src.figures import charts, conditional_weight_figure, fits_figure
from src.io_utils import require, table, write_json
from src.models import pls_b
from src.posterior import density, quantiles
from src.priors import MODELS, names, tf_bounds, transform_for_case
from src.pymc_backend.smc_settings import VALID
from src.reporting import posterior_fit, read_posterior


PEAK_SETTINGS = dict(prominence_fraction=.05, major_basin_mass_fraction=.05,
                     sensitivity_bandwidth_factors=[.5, 1., 2.])


@dataclass
class CasePosterior:
    posterior: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    display: dict = field(default_factory=dict)
    tf: dict = field(default_factory=dict)
    valid_tf: dict = field(default_factory=dict)
    valid_estimates: dict = field(default_factory=dict)
    validity: list = field(default_factory=list)
    parameters: list = field(default_factory=list)
    boundaries: list = field(default_factory=list)
    peaks: list = field(default_factory=list)
    observations: list = field(default_factory=list)



def time_coordinates(stats, data):
    """Translate the same statistical locations and intervals to three time axes."""
    output = {}
    locations = ("mean","median","map","p025","p50","p975","p99","q05","q95")
    intervals = ("hdi90","hdi95","eti90","eti95")
    for prefix, offset in (("tf_relative_d",0.),("Tf_original_d",data.T0),("lead_time_d",-data.t_last)):
        output.update({f"{prefix}_{key}": stats[key]+offset for key in locations})
        output[f"{prefix}_sd"] = stats["sd"]
        for key in intervals:
            shifted = np.asarray(stats[key])+offset
            output[f"{prefix}_{key}"] = shifted.tolist()
    return output


def posterior_results(output, data, priors, storage, models, runs, date_origin=None):
    result = CasePosterior()
    for model in models:
        folder = output / "models" / model
        values, weights, columns = read_posterior(folder, model, filename=runs[model]["posterior_file"], data=data, priors=priors)
        supports = domains(model, data, priors)
        prior = transform_for_case(model,data,priors)
        estimates = {}
        plot_data = {}
        rows = []
        for parameter, samples in columns.items():
            support = supports[parameter]
            estimate = estimates[parameter] = density(samples, weights, *support)
            descriptive = describe(model, parameter, samples, weights, estimate)
            rows.append(dict(descriptive, coordinate="tf_relative_d" if parameter == "tf" else "physical",
                             parameter_role="sampled"))
            if storage["save_figures"]:
                plot_data[parameter] = {"hdi95": descriptive["hdi95"],
                                        "plot_bounds": quantiles(samples, weights, [.001, .999])}
            if parameter == "tf":
                split = physical_validity(samples, weights, data.t_last)
                valid_mass, invalid_mass = split["valid_mass"], split["invalid_mass"]
                require(invalid_mass == 0. and valid_mass == 1., f"{model}: posterior outside future support")
                axes = time_coordinates(descriptive,data)
                if date_origin:
                    origin = datetime.fromisoformat(date_origin)
                    try:
                        axes["failure_date_median"] = (origin+timedelta(days=descriptive["median"])).isoformat()
                        for label in ("hdi90","hdi95"):
                            axes[f"failure_date_{label}"] = [[(origin+timedelta(days=t)).isoformat()
                                                            for t in segment] for segment in descriptive[label]]
                    except OverflowError:
                        axes.update(failure_date_median=None,failure_date_hdi90=None,failure_date_hdi95=None)

                result.tf[model] = dict(
                    descriptive, **axes, physical_validity_threshold_relative_d=data.t_last,
                    posterior_valid_mass=valid_mass, posterior_invalid_mass=invalid_mass,
                    physical_validity_rule=PHYSICAL_VALIDITY_RULE,
                )
                diagnostics = {key: split[key] for key in
                               ("valid_sample_count", "invalid_sample_count", "valid_weight_ess", "status")}
                result.validity.append(dict(
                    model=model, T0_original_d=data.T0, t_last_relative_d=data.t_last,
                    tf_prior_lower_relative_d=support[0], tf_prior_upper_relative_d=support[1],
                    prior_valid_fraction=1.0,
                    posterior_valid_mass=valid_mass, posterior_invalid_mass=invalid_mass,
                    **diagnostics,
                ))
                result.valid_estimates[model] = estimate
                result.valid_tf[model] = dict(
                    descriptive, **axes, conditional_on=PHYSICAL_VALIDITY_RULE,
                    valid_mass=valid_mass, invalid_mass=invalid_mass, **diagnostics,
                )
            index = names(model).index(parameter)
            kind = prior.specifications[index][0]
            result.boundaries.append(posterior_boundary(
                model, parameter, samples, weights, support,
                kind="conditional_b_marginal_support" if model=="MLOG" and parameter=="b" else kind))
            if model == "MLOG" and parameter == "b":
                coordinate = prior.coordinates(values)[:, 1]
                result.boundaries.append(posterior_boundary(
                    model, "q|a,tf", coordinate, weights, (0.,1.), kind=("conditional_uniform_cdf" if prior.specifications[1][0].endswith("_uniform")
                          else "conditional_loguniform_cdf")))
            if parameter == "tf" or len(estimate.hdi(.95)) > 1:
                diagnostics, _ = sensitivity(model, parameter, samples, weights, estimate, PEAK_SETTINGS)
                result.peaks.extend(diagnostics)
        if model == "PLS":
            original_b = pls_b(*values[:,:3].T)
            # Bound the density grid by the observed particle domain; B has no fixed prior range.
            estimate = density(original_b, weights, 0., float(np.nextafter(original_b.max(), np.inf)))
            rows.append(dict(describe(model, "B", original_b, weights, estimate),
                             coordinate="physical", parameter_role="derived"))
        result.parameters.extend(rows)
        result.display[model] = plot_data
        if storage["save_per_model_duplicate_tables"]:
            filename = ("parameter_posterior_summary.csv" if runs[model]["status"] in VALID
                        else "parameter_posterior_summary_provisional.csv")
            table(folder / filename, rows)
        result.posterior[model] = (columns, weights, estimates)
        result.fits[model], observed = posterior_fit(model, data, values, weights)
        result.observations.extend(observed)
    return result


def format_metric(value, spec=".6g"):
    return "—" if value is None else format(value, spec)


def publish(output, data, audit, runs, settings, metadata):
    status, records = publish_evidence(output, settings, metadata, runs)
    status.update(best_tf_median=None, best_tf_valid_median=None, best_tf_posterior_valid_mass=None,
                  best_tf_relative_d_median=None,best_Tf_original_d_median=None,best_lead_time_d_median=None)
    storage = settings["storage"]
    priors = settings["priors"]
    tf_low, tf_high = tf_bounds(data, priors)
    lines = [f"# {metadata['case_name']} · MS模型选择-V6", "",
             f"- 模式 · {metadata['mode']}",
             f"- 发布状态 · {status['status']} / {status['sampling_status']}",
             f"- 正式最优模型 · {status['best_model'] or '未发布'}",
             f"- 原始时间范围 · {data.T0:g} 至 {data.T_last_original:g} d",
             f"- 时间源单位 · {data.source_time_unit}，拟合单位 d",
             f"- 位移源单位 · {data.input_unit}（{audit['unit_status']}），拟合单位 m",
             f"- 共 {data.n} 个观测，似然使用后续 {data.n-1} 点", "",
             f"五模型均采用相对失稳时刻 U({tf_low:.8g}, {tf_high:.8g})。",
             "首点固定为原点。后续位移采用独立同方差的加性高斯误差，未传播首点测量不确定性。",
             f"先验方案 {metadata['prior_scheme']}。条件 logZ 取自各模型的 anchor 目标。概率区间使用 2048 次独立群体 Bootstrap。",
             "精确平局按 LOG、MLOG、PLS、HAY、MVIF 的顺序取首项。群体差异及多峰警告见 smc_diagnostics.json。", "",
             "| 模型 | SMC 状态 | 条件 logZ | 独立相对标准误 | 估计权重 | Bootstrap 95% 区间 |",
             "|---|---|---:|---:|---:|---|"]
    for row in records:
        interval = row["weight_interval95"]
        bounds = "—" if interval is None else f"[{interval[0]:.3%}, {interval[1]:.3%}]"
        lines.append(f"| {row['model']} | {row['smc_status']} | {format_metric(row['logZ_conditional'] if metadata['mode']=='PRODUCTION' else row['diagnostic_logZ_conditional'])} | "
                     f"{format_metric(row['conditional_relative_se'],'.3%')} | "
                     f"{format_metric(row['conditional_model_selection_weight'] if metadata['mode']=='PRODUCTION' else row['diagnostic_conditional_model_selection_weight'],'.3%')} | {bounds} |")
    if status["evidence_blockers"]:
        lines.extend(["", "发布阻断 · " + ", ".join(status["evidence_blockers"])])
    lines.extend(["", "## 本次使用的先验", "", "完整配置见 config_used.yaml。", "",
                  "| 模型 | 模型先验概率 | 分布与支持 |", "|---|---:|---|"])
    for model in MODELS:
        prior = transform_for_case(model,data,priors)
        bounds = ", ".join(f"{label} {kind} [{lo:.8g}, {hi:.8g}]"
                           for label,(kind,lo,hi) in zip(names(model),prior.specifications))
        lines.append(f"| {model} | {priors['model_probabilities'][model]:.8g} | {bounds} |")
    lines.extend(["", "## SMC 群体", "",
                  "| 模型 | Target | 每群粒子 | 群体数 | 阶段数 | 最终 beta | logZ 范围 | 本次目标秒数 |",
                  "|---|---|---:|---:|---|---|---:|---:|"])
    for model,run in runs.items():
        for target,row in run["targets"].items():
            stages = [r["stages"] for r in row["replicates"]]
            betas = [r["final_beta"] for r in row["replicates"]]
            lines.append(f"| {model} | {target} | {row['draws']} | {row['chains']} | {stages} | {betas} | "
                         f"{format_metric(row.get('logZ_range'))} | {row['seconds']:.3f} |")
    (output / "logs").mkdir(exist_ok=True)
    check_priors(data, output, priors=settings["priors"], save_figures=storage["save_figures"])
    posterior_output = output
    if status["sampling_status"] not in VALID or metadata["mode"] != "PRODUCTION":
        posterior_output = output / "posterior_provisional"
        posterior_output.mkdir(exist_ok=True)
        lines.extend(["", "后验诊断表与图保存在 posterior_provisional。"])
    else:
        # A successful retry supersedes any earlier diagnostic tables or figures.
        if (output / "posterior_provisional").exists():
            import shutil
            shutil.move(output / "posterior_provisional",
                        max((output / "resume_history").iterdir()) / "posterior_provisional")
    complete_models = [m for m in MODELS if "posterior_sha256" in runs[m]]
    if complete_models:
        posterior = posterior_results(output, data, settings["priors"], storage, complete_models, runs, audit["date_origin_iso"])
        for name, rows in {
            "parameter_posterior_summary": posterior.parameters,
            "failure_time_posterior_summary": list(posterior.tf.values()),
            "failure_time_posterior_valid_summary": list(posterior.valid_tf.values()),
            "failure_time_validity_diagnostics": posterior.validity,
            "prior_boundary_diagnostics": posterior.boundaries,
            "peak_bandwidth_sensitivity": posterior.peaks,
            "posterior_fit_observations": posterior.observations,
        }.items():
            table(posterior_output / f"{name}.csv", rows)
        write_json(posterior_output / "posterior_summary_method.json",
                   dict(density="4096-bin boundary-reflected weighted Gaussian with leave-one-out bandwidth",
                        interval="arviz_stats.hdi (nearest), shortest contiguous 90% and 95% HDIs",
                        unequal_weights="Deterministic midpoint inverse-CDF resampling",
                        sensitivity_interval="Highest-density grid bins, allowing disjoint segments",
                        **PEAK_SETTINGS, map="marginal density mode",
                        time_coordinates=["tf_relative_d","Tf_original_d","lead_time_d"]))
        table(posterior_output/"posterior_fit_metrics.csv",
              [dict(model=model, **{k: fit[k] for k in ("likelihood_n","rmse_m","mae_m")})
               for model,fit in posterior.fits.items()])
        winner = status["best_model"]
        if winner:
            status.update(best_tf_median=posterior.tf[winner]["Tf_original_d_median"],
                          best_tf_relative_d_median=posterior.tf[winner]["tf_relative_d_median"],
                          best_Tf_original_d_median=posterior.tf[winner]["Tf_original_d_median"],
                          best_lead_time_d_median=posterior.tf[winner]["lead_time_d_median"],
                          best_tf_valid_median=posterior.valid_tf[winner]["Tf_original_d_median"],
                          best_tf_posterior_valid_mass=posterior.valid_tf[winner]["valid_mass"])
        lines.extend(["", "## 失稳时间后验", "",
                      "95% HDI 使用 ArviZ 的最短连续区间。有效 HDI 基于 tf > t_last 的条件粒子。",
                      "",
                      "| 模型 | 相对失稳时刻中位数 (d) | 相对 95% HDI (d) | P(tf > t_last) | 原始失稳时刻中位数 (d) | 原始 95% HDI (d) | 剩余时间中位数 (d) |",
                      "|---|---:|---|---:|---:|---|---:|"])
        def interval_label(segments):
            return "—" if segments is None else ", ".join(f"[{lo:.6g}, {hi:.6g}]" for lo, hi in segments)

        for model in complete_models:
            row = posterior.valid_tf[model]
            lines.append(f"| {model} | {format_metric(posterior.tf[model]['median'])} | "
                         f"{interval_label(posterior.tf[model]['hdi95'])} | "
                         f"{format_metric(row['valid_mass'], '.4%')} | {format_metric(row['Tf_original_d_median'])} | "
                         f"{interval_label(row['Tf_original_d_hdi95'])} | "
                         f"{format_metric(row['lead_time_d_median'])} |")
        if storage["save_figures"] and len(complete_models) == len(MODELS):
            charts(posterior_output, data, posterior.posterior,
                   best=winner, dpi=storage["figure_dpi"], display=posterior.display,
                   valid_estimates=posterior.valid_estimates, valid_summary=posterior.valid_tf)
            fits_figure(posterior_output, data, posterior.fits, dpi=storage["figure_dpi"])
    if len(complete_models) < len(MODELS):
        missing = "、".join(m for m in MODELS if m not in complete_models)
        lines.extend(["", f"缺少完整 SMC 后验的模型为 {missing}。错误见 smc_diagnostics.json。"])
    if storage["save_figures"]:
        weights = ({r["model"]: r["conditional_model_selection_weight"] for r in records}
                   if status["best_model"] else
                   {r["model"]:r["diagnostic_conditional_model_selection_weight"] for r in records}
                   if status["diagnostic_best_model"] else {})
        conditional_weight_figure(output, weights, status["status"], storage["figure_dpi"])
    lines.extend(["", "PLS 采样参数为 K，原始 B 为逐粒子派生参数。先验边界警告依据 K。",
                  "工程完成状态和采样警告见证据表。独立证据准确性见验证报告。"])
    lines.extend(["", "群体种子、接受率、初始支持质量和证据分布见 smc_replicates.csv 与 smc_diagnostics.json。"])
    (output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status
