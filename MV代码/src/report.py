"""Native SMC reporting and compatible posterior summaries."""
from dataclasses import dataclass, field

from src.evidence_report import publish_evidence
from src.posterior_diagnostics import (
    PHYSICAL_VALIDITY_RULE, describe, domains, oinv_posterior_monotonicity,
    physical_validity, posterior_boundary, sensitivity,
)
from src.diagnostics import check_priors
from src.figures import charts, conditional_weight_figure, fits_figure
from src.io_utils import table, write_json
from src.posterior import density, quantiles
from src.priors import MODELS, case_bounds, names, tf_bounds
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
    oinv_monotonicity: dict = field(default_factory=dict)


def posterior_results(output, data, priors, storage, models, runs):
    result = CasePosterior()
    for model in models:
        folder = output / "models" / model
        values, weights, columns = read_posterior(folder, model, filename=runs[model]["posterior_file"], data=data, priors=priors)
        if model == "OINV":
            result.oinv_monotonicity = oinv_posterior_monotonicity(values, weights, data)
        supports = domains(model, data, priors)
        estimates = {}
        plot_data = {}
        rows = []
        for parameter, samples in columns.items():
            support = supports[parameter]
            estimate = estimates[parameter] = density(samples, weights, *support)
            descriptive = describe(model, parameter, samples, weights, estimate)
            rows.append(descriptive)
            if storage["save_figures"]:
                plot_data[parameter] = {"hdi95": descriptive["hdi95"],
                                        "plot_bounds": quantiles(samples, weights, [.001, .999])}
            if parameter == "tf":
                split = physical_validity(samples, weights, data.t_last)
                valid_mass, invalid_mass = split["valid_mass"], split["invalid_mass"]
                result.tf[model] = dict(
                    descriptive, physical_validity_threshold=data.t_last,
                    posterior_valid_mass=valid_mass, posterior_invalid_mass=invalid_mass,
                    physical_validity_rule=PHYSICAL_VALIDITY_RULE,
                )
                diagnostics = {key: split[key] for key in
                               ("valid_sample_count", "invalid_sample_count", "valid_weight_ess", "status")}
                result.validity.append(dict(
                    model=model, t0=data.t_min, t_last=data.t_last,
                    tf_prior_lower=support[0], tf_prior_upper=support[1],
                    prior_valid_fraction=1.0,
                    posterior_valid_mass=valid_mass, posterior_invalid_mass=invalid_mass,
                    **diagnostics,
                ))
                conditional = dict.fromkeys(("mean", "sd", "median", "map", "p025", "p975", "hdi90", "hdi95"))
                if valid_mass > 0:
                    future = samples[split["valid_mask"]]
                    conditional_weights = split["conditional_weights"]
                    valid_density = density(future, conditional_weights, data.t_last, support[1])
                    result.valid_estimates[model] = valid_density
                    valid_stats = describe(model, parameter, future, conditional_weights, valid_density)
                    conditional = {key: valid_stats[key] for key in conditional}
                result.valid_tf[model] = dict(
                    model=model, conditional_on=PHYSICAL_VALIDITY_RULE,
                    valid_mass=valid_mass, invalid_mass=invalid_mass, **diagnostics, **conditional,
                )
            result.boundaries.append(posterior_boundary(model, parameter, samples, weights, support))
            if parameter == "tf" or len(estimate.hdi(.95)) > 1:
                diagnostics, _ = sensitivity(model, parameter, samples, weights, estimate, PEAK_SETTINGS)
                result.peaks.extend(diagnostics)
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
    status.update(best_tf_median=None, best_tf_valid_median=None, best_tf_posterior_valid_mass=None)
    storage = settings["storage"]
    priors = settings["priors"]
    slope_unit = priors["models"]["OINV"]["physical_slope_prior"]["unit"]
    tf_low, tf_high = tf_bounds(data, priors)
    lines = [f"# {metadata['case_name']} · PyMC 原生 SMC V5.7", "",
             f"- 发布状态 · {status['status']} / {status['sampling_status']}",
             f"- SMC 证据点估计首位 · {status['best_model'] or '未发布'}",
             f"- 首点 · {data.t_min:g}，末次观测 · {data.t_last:g}", "",
             "INV、SINV、KINV、OINV 的条件 logZ 为 full − initial。MINV 固定 OOA 首点，仅对后续观测计算高斯似然，并按均匀 q 与均匀 sigma_e 先验直接积分。",
             f"五模型共享 tf 开区间 ({tf_low:.8g}, {tf_high:.8g})。MINV 的 tf = t0 + y0/q 由 q 派生，诱导密度与 (tf − t0)⁻² 成正比。其余四模型直接对 tf 使用均匀先验。",
             "权重区间来自独立 SMC 群体 bootstrap。近似性和多峰风险见 smc_diagnostics.json。", "",
             f"物理单位已确认。速度 {audit['velocity_unit']}，逆速度 {audit['inverse_velocity_unit']}，"
             f"时间 {audit['time_unit']}。INV、SINV 的逆速度下降斜率与 MINV 的 q 均为 "
             f"{audit['inverse_velocity_slope_unit']}。",
             f"OINV 以 OOA 为时间原点，直接估计端点下降斜率 S_A 和 S_D，单位 {slope_unit}。",
             f"速度单位审计 · {audit['velocity_unit_status']}", "",
             "| 模型 | SMC 状态 | 条件 logZ | 独立相对标准误 | 估计权重 | Bootstrap 95% 区间 |",
             "|---|---|---:|---:|---:|---|"]
    for row in records:
        interval = row["weight_interval95"]
        bounds = "—" if interval is None else f"[{interval[0]:.3%}, {interval[1]:.3%}]"
        lines.append(f"| {row['model']} | {row['smc_status']} | {format_metric(row['logZ_conditional'])} | "
                     f"{format_metric(row['conditional_relative_se'],'.3%')} | "
                     f"{format_metric(row['conditional_model_selection_weight'],'.3%')} | {bounds} |")
    if status["evidence_blockers"]:
        lines.extend(["", "发布阻断 · " + ", ".join(status["evidence_blockers"])])
    lines.extend(["", "## 本次使用的先验", "", "完整配置见 config_used.yaml。", "",
                  "| 模型 | 模型先验概率 | Uniform 参数范围 |", "|---|---:|---|"])
    for model in MODELS:
        bounds = ", ".join(f"{label} [{lo:.8g}, {hi:.8g}]"
                           for label, (lo, hi) in zip(names(model), case_bounds(model, data, priors).T))
        if model == "MINV":
            bounds += f"；派生 tf ({tf_low:.8g}, {tf_high:.8g})"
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
        posterior = posterior_results(output, data, settings["priors"], storage, complete_models, runs)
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
                        **PEAK_SETTINGS,
                        **{key: audit[key] for key in ("time_unit", "velocity_unit", "inverse_velocity_unit",
                                                       "inverse_velocity_slope_unit", "sigma_e_unit",
                                                       "velocity_unit_status")},
                        **({"minv_parameter_order": names("MINV"),
                            "minv_slope_prior": "uniform_q",
                            "minv_q_bounds": domains("MINV", data, priors)["q"],
                            "minv_tf_support": tf_bounds(data, priors),
                            "minv_tf_definition": "t0 + y0 / q"}
                           if "MINV" in complete_models else {}),
                        **({"oinv_parameter_order": names("OINV"),
                            "oinv_physical_slope_prior": audit["oinv_physical_slope_prior"]}
                           if "OINV" in complete_models else {})))
        if "OINV" in complete_models:
            write_json(output / "logs" / "oinv_posterior_monotonicity.json", posterior.oinv_monotonicity)
        winner = status["best_model"]
        if winner:
            status.update(best_tf_median=posterior.tf[winner]["median"],
                          best_tf_valid_median=posterior.valid_tf[winner]["median"],
                          best_tf_posterior_valid_mass=posterior.valid_tf[winner]["valid_mass"])
        lines.extend(["", "## 失稳时间后验", "",
                      "95% HDI 使用 ArviZ 的最短连续区间。有效 HDI 基于 tf > t_last 的条件粒子。",
                      "",
                      "| 模型 | 完整中位数 | 完整 95% HDI | P(tf > t_last) | 有效条件中位数 | 有效 95% HDI | 有效权重 ESS |",
                      "|---|---:|---|---:|---:|---|---:|"])
        def interval_label(segments):
            return "—" if segments is None else ", ".join(f"[{lo:.6g}, {hi:.6g}]" for lo, hi in segments)

        for model in complete_models:
            row = posterior.valid_tf[model]
            lines.append(f"| {model} | {format_metric(posterior.tf[model]['median'])} | "
                         f"{interval_label(posterior.tf[model]['hdi95'])} | "
                         f"{format_metric(row['valid_mass'], '.4%')} | {format_metric(row['median'])} | "
                         f"{interval_label(row['hdi95'])} | "
                         f"{format_metric(row['valid_weight_ess'])} |")
        if storage["save_figures"] and len(complete_models) == len(MODELS):
            charts(posterior_output, data, posterior.posterior,
                   best=winner, dpi=storage["figure_dpi"], display=posterior.display, slope_unit=slope_unit,
                   valid_estimates=posterior.valid_estimates, valid_summary=posterior.valid_tf)
            fits_figure(posterior_output, data, posterior.fits, dpi=storage["figure_dpi"])
    if len(complete_models) < len(MODELS):
        missing = "、".join(m for m in MODELS if m not in complete_models)
        lines.extend(["", f"缺少完整 SMC 后验的模型为 {missing}。错误见 smc_diagnostics.json。"])
    if storage["save_figures"]:
        weights = ({r["model"]: r["conditional_model_selection_weight"] for r in records}
                   if status["best_model"] else {})
        conditional_weight_figure(output, weights, status["status"], storage["figure_dpi"])
    lines.extend(["", "群体种子、接受率、初始支持质量和证据分布见 smc_replicates.csv 与 smc_diagnostics.json。"])
    (output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status
