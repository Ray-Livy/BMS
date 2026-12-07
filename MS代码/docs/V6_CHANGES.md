# V6 修改与检查说明

## 输入与运行行为

- `config/production.yaml` 和 `config/smoke.yaml` 通过 `input.units.displacement`、`input.units.time` 声明整批数据的单位。移除按工作簿的映射和确认名单。有单位的列头须匹配 YAML，冲突在预检阶段报告工作簿、工作表、列头和两侧单位。
- 模型时间和位移统一为天和米。相对时间按原始数据先求差再换算，原始坐标单独换算。继续按末点净位移判断是否整体翻转位移。Date 与换算后时间差的匹配容差仍为一秒。
- `observations.csv` 中 `Time_original`、`S_original` 是 Excel 原值，`time_original_d`、`time_relative_d`、`displacement_relative_m` 是转换后的坐标。审计中 `T0_raw`、`T_last_raw`、`S0_input` 保存原值，`T0`、`T_last_original`、`t_last` 均以天计，并记录系数、方向及先验支持域。预测仍以天报告相对、原始和剩余失稳时间。
- V6 初次交付采用每群 25,000 粒子，现按最新要求将正式 YAML 和默认预算同步设为每群 12,500 粒子。其余正式采样参数和 P0 参数保持原值。快速配置使用独立的 `results_smoke/`。
- 批量入口优先使用显式 CLI 设置，否则使用 YAML。配置的工作簿清单限制输入范围，显式通配符可以进一步筛选该清单。保持现有工作表选择方式。
- V6 更新运行、证据和 Excel 汇总身份，观测指纹含原始值、转换坐标、单位、系数和运动方向。读取早期归档的原始观测时，缺少时间单位按日处理。V5 检查点与 V6 隔离。

## 涉及文件

| 文件 | 修改 |
| --- | --- |
| `config/production.yaml`、`config/smoke.yaml` | 简化单位字段、恢复正式预算，补充快速配置 |
| `src/units.py`、`src/configuration.py`、`src/time_definition.py`、`src/case_data.py` | 单位规范化、坐标换算、列头和日期校验、审计输出 |
| `run_xlsx.py`、`run_batch_xlsx.py`、`src/workflow.py` | 入口预检、批量选择、配置和观测身份 |
| `src/evidence.py`、`src/pymc_backend/smc_settings.py`、`src/report.py` | 更新身份标识和正式审计、报告字段 |
| `tools/compare_calibration.py`、`tools/finalize_v22_trial.py`、`tools/verify_ms_smc.py` | 归档数据读取、输出和一致性校验 |
| `tools/check_v6_inputs.py` | 新增无采样轻量检查 |
| `README.md`、`docs/CHANGELOG.md`、`docs/MODEL_FORMULAS_AND_PRIORS.md`、`docs/V6_CHANGES.md` | 更新运行与单位说明、记录检查 |

核对了五个模型及 PLS-K、MLOG 的条件先验、HAY 稳定计算、先验变换、条件似然、原生 MH-SMC 内核、证据汇总与 Bootstrap、模型选择、后验统计及 HDI 的核心计算文件。上述计算代码与 V5 相同。86 个 Excel 工作簿逐个通过 SHA-256 比较，无文件遗漏。V5、MV 与历史结果沿用原路径。

## 实际执行的轻量检查

命令使用 Python 的 `-B`，在工程根目录运行。批量预检仅打开筛选到的工作簿。

| 命令或方式 | 结果 |
| --- | --- |
| `ast.parse` 解析全部 Python 文件 | 53 个通过 |
| `python -B -m tools.check_v6_inputs` | 生产、快速 YAML 均通过。非法或缺失单位、Excel 列头冲突、原始与相对时间、500 天严格未来支持域、日期对齐、负位移及零净位移、旧导出读取，以及批量显式清单均通过 |
| 同一脚本中的 mm/d、cm/h、m/min、mm/s 对照 | 对四个物理观测点、五个候选模型使用相同参数。最大预测绝对差为 0 m，最大 log 似然绝对差为 3.91e−14 |
| `python -B run_xlsx.py --check` | 仅选中 Abbotsford / Sheet1，20 个观测，各模型 19 个条件似然项 |
| `python -B run_batch_xlsx.py --check` | YAML 通配符仅选中 Abbotsford / Sheet1，1 个工作表预检通过 |
| `python -B run_batch_xlsx.py --check --pattern "Brienz_最终加速阶段.xlsx" --sheets R725` | CLI 选中 Brienz / R725，271 个观测，1 个工作表预检通过 |

轻量脚本首次执行因批量发现函数返回三个值而脚本只解包两个值出错，修正检查脚本后复跑通过。此次未执行正式或快速 SMC、全案例计算、先验预测敏感性分析、独立参考证据重算、含采样结果的 Excel 汇总或中断恢复。已知证据局限继续见 README。

将正式预算更新为每群 12,500 粒子后，重新执行单案例正式、批量正式和单案例快速预检，以及 `tools.check_v6_inputs`，均通过。正式校验对旧的 25,000 粒子配置给出了字段级差异。此次预算更新未执行采样或证据精度复测。
