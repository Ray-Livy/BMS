# MS-SMC V1.0 迁移审计

原始输入是两个 RAR 和带 (1) 后缀的指令文件。完整提取先于迁移，逐文件 SHA256 见 baseline_sha256.json。

## 逐文件来源

| 来源 | 路径 | 处理 |
|---|---|---|
| MV代码 | `src/__init__.py` | 保留通用实现 |
| MV代码 | `src/workflow.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/timing.py` | 保留通用实现 |
| MV代码 | `src/resources.py` | 保留通用实现 |
| MV代码 | `src/reporting.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/report.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/posterior_modes.py` | 保留通用实现 |
| MV代码 | `src/posterior_diagnostics.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/posterior_artifacts.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/posterior.py` | 保留通用实现 |
| MV代码 | `src/io_utils.py` | 保留通用实现 |
| MV代码 | `src/figures.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/evidence_report.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/evidence.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/diagnostics.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/configuration.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/checkpoints.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/pymc_backend/__init__.py` | 保留通用实现 |
| MV代码 | `src/pymc_backend/smc.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/pymc_backend/smc_kernel.py` | 保留通用实现 |
| MV代码 | `src/pymc_backend/smc_settings.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/pymc_backend/settings.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `src/pymc_backend/tensor_ops.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `run_xlsx.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `run_batch_xlsx.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `run_smc.cmd` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `run_batch_smc.cmd` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `tools/launch_smc.cmd` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MV代码 | `requirements.txt` | 保留通用实现 |
| MV代码 | `config/production.yaml` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `README.md` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/case_data.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/conditional_evidence.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/model_evaluation.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/models.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/priors.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/pymc_backend/likelihoods.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/pymc_backend/model_predictions.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/pymc_backend/nuts.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/pymc_backend/oinv_stable.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/pymc_backend/parameter_transforms.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/pymc_backend/target_builders.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/qmc_accumulators.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `src/time_definition.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/check_minv_aux_v57.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/compare_full_and_truncated_hdi.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/compare_minv_v57.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/compute_valid_hdi_arviz.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/plot_case_posteriors.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/plot_qmc_cases.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/run_case_posteriors.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/run_qmc_cases.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MV代码 | `tools/verify_cases_v57.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/models.py` | 保留通用实现 |
| MS代码 | `src/priors.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MS代码 | `src/time_definition.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MS代码 | `src/case_data.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MS代码 | `src/model_evaluation.py` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MS代码 | `config/production.yaml` | 移植并适配 MS 数据、先验、输出或运行身份 |
| MS代码 | `batch_arviz_summary.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `docs/ENGINEERING_CHANGES.md` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `docs/MODEL_FORMULAS_AND_PRIORS.md` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/__init__.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/benchmark.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/case_tree.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/configuration.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/posterior_diagnostics.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/report.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/resources.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/runner.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/summary_xlsx.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `nautilus_final/workflow.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `README.md` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `requirements.txt` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `run_batch_xlsx.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `run_xlsx.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `scripts/compare_experiments.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `scripts/diagnose_pls_bounds.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `scripts/extract_posterior_xlsx.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `scripts/prior_predictive.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/__init__.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/diagnostics.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/evidence.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/experiment.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/figures.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/io_utils.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/posterior.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/reporting.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |
| MS代码 | `src/run_integrity.py` | 保留于原始基线，未迁移旧入口、采样器、验证工具或旧契约 |

MS 输入工作簿逐字节复制。Excel 锁文件保留在原始基线。

MV 实际生产配置为 4×10000、4 核、温度阈值 0.8、相关阈值 0.01、3 个并发目标。MV 原生调度包含九个目标，只有一个模型直接使用 anchor。MS 改为五个 anchor。

原 MS 生产先验跨度 1096 d，模块默认跨度 500 d。原 NumPy 似然使用 N 点并包含首点正态常数和尺度项。MS-SMC 统一使用 500 d 和 N−1 点条件似然。

## 新增模块和测试

| 路径 | 用途 |
|---|---|
| src/pymc_backend/parameter_transforms.py | MS 立方体先验、稳定 MLOG 条件变换和物理支持 |
| src/pymc_backend/model_predictions.py | 五模型 float64 张量表达式 |
| src/pymc_backend/likelihoods.py | N−1 点条件高斯与安全数值分支 |
| config/smoke.yaml | 512 粒子、两群、独立 SMOKE 身份 |
| tests/test_math.py | 原 MS 三路回归、先验正规化和似然核对 |
| tests/test_smc.py | 原生常量证据、解析证据、同种子单位回归和概率 Bootstrap |
| tests/test_input_workflow.py | 工作簿边界、故障回归、检查点与发布保护 |
| tests/make_workbooks.py | 生成明确标注 mm 的两个合成工作簿和三个工作表 |
| tools/verify_ms_smc.py | 交叉核验运行文件、群体粒子、证据、ArviZ 后验与时间平移 |
| tools/validate_evidence.py | 独立扰动 Sobol 数值证据和后验 |
| tools/validate_schedule.py | 真实目标中断恢复和串行/并行对照 |

## 真实案例的单位和末行溯源

数据提供方随后确认随工程提供的所有原始工作簿采用位移 mm、时间 d。两套配置将 86 个已随工程提供的工作簿逐一列为单位已确认。全库 146 个工作表预检通过，观测点数为 4 至 409。Dosan、Abbotsford、Agoyama 的计算按工作簿给定的最终加速窗口执行。历史图和时间用于核查数据来源，不参与参数设定和后验计算。

- **Abbotsford**。Hancox 原始调查回顾的图 6 左轴明确为累计水平位移 mm。Mitchell Street 测线 1 的终段保留了约 2130 mm 和约 2800 mm 的标记。工作簿 8 月 7、8 日分别为 2105.57、2823.42，日期、量纲和测线曲线均相符，满足本次运行的单位核验。工作簿没有可验证的逐点数字化记录或日内测量时刻，最后一个日期附近的图上标注对应失稳。因此本结果仅对供给的全段数据进行回顾性条件拟合。图上给出的实测失稳日期未进入模型和先验。 [Hancox 图 6](https://www.nzgs.org/wp-content/uploads/2022/06/78_Dec2009_NZGeoNews-3.pdf#page=29)
- **Dosan**。Saito 的原始案例图给出 mm 和相同的 1962 年 2 月日期，可以支持所配置的位移量纲。原报告的事件时间为 2 月 20 日 02:50，工作簿末行是 03:00，且缺少采样时刻如何取整或数字化的记录。确认单位后保留所有 14 点进行正式预算的条件拟合。末行时刻的差异保留为回顾性数据限制。 [Saito 1965 图 3](https://www.issmge.org/uploads/publications/1/39/1965_02_0116.pdf#page=4) [Saito 1969 图 5](https://www.issmge.org/uploads/publications/1/38/1969_02_0087.pdf#page=6)
- **Agoyama**。历史图 21 为 mm，11 月下旬的位移演进与工作簿所配单位相符。工作簿最后两行约 4987 和 7171，第二个值超出该图的 5000 mm 标尺，尚无逐点原表或对应测线的末行记录可对齐。确认单位后按工作簿的 16 点进行正式预算的条件拟合。 [Saito 案例图 21 和 22](https://www.oyo.co.jp/pdf/technology_annual/1979_02.pdf#page=15) [Hayasi 与 Yamamori 的原数据出处](https://www.jstage.jst.go.jp/article/jls1964/28/2/28_2_1/_article)

原始的 408 个解压文件及两个压缩包均经过最终 SHA256 核对。回归初次导入曾刷新原目录中两个已随包附带的 Python 字节码。已用 RAR 恢复其完整原始字节，并关闭基线导入的字节码写入。新工程提供 86 个原 MS 工作簿的副本。
