# MS模型选择-V6

MS-SMC 使用五种位移模型（LOG、MLOG、PLS、HAY、MVIF）对最终加速阶段执行贝叶斯模型选择及失稳时间预测。当前先验身份为 `P0_CALIBRATED_V22`。PLS 以 K 表示位移幅值，输出同时保存逐粒子恢复的原始系数 B。输入首点归零，末点净位移为负时整体翻转位移，局部反向增量完整保留。

## 安装

在 `MS模型选择-V6` 目录打开 Windows PowerShell。使用 Python 3.12 和固定依赖。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

启动器默认使用本地 `.venv`。可通过环境变量 `MS_SMC_PYTHON` 指定同版本的解释器。也可直接执行 `python run_xlsx.py` 或 `python run_batch_xlsx.py`。

## 正式运行

```powershell
.\run_smc.cmd --config config/production.yaml --xlsx ".\examples\Dosan_最终加速阶段.xlsx"
.\run_batch_smc.cmd --config config/production.yaml --input-root examples --pattern "Brienz_最终加速阶段.xlsx" --sheets R725
.\run_batch_smc.cmd --config config/production.yaml --refresh-summary --output-root results
```

正式和快速结果默认分别保存在 `results/` 和 `results_smoke/`。默认按 YAML 的 `paths.xlsx_pattern` 选取 Abbotsford；需要全库搜索时可设置为 `*.xlsx`。显式 `--pattern` 优先于 YAML 通配符。如果 YAML 提供了 `paths.input_files`，只在该清单内运行，显式 `--pattern` 可进一步筛选清单。相对配置路径从工程根目录解析。单案例 `--xlsx` 可以替换配置内的文件清单。`--sheets` 或 `--all-sheets` 可覆盖 YAML 的工作表选择。

## 输入单位

在所用 YAML 中填写两项单位，同一批次使用同一套声明。

```yaml
input:
  units:
    displacement: mm
    time: d
```

位移接受 `mm`、`cm`、`m`，时间接受 `d`、`h`、`min`、`s`。在时间字段中 `m` 表示分钟。支持大小写和首尾空格规范化。Excel 需要 `Time` 和 `S`，可另含 `Date`。带单位的列头如 `Time(h)`、`S(cm)` 必须与 YAML 一致。合法的 YAML 单位是本次运行的用户声明 `CONFIGURED`。

模型内部统一使用米和天，先计算原始坐标差，再换算；原始时间绝对坐标另行换算为天。若末点净位移为负，程序整体翻转位移且保留局部反向波动。500 天先验跨度与源时间单位无关。Date 与换算后的相对时间一致时才输出实际失稳日期。`observations.csv` 及 `data_audit.json` 同时保存原始值和转换后的模型坐标。

中断恢复使用原单案例命令并追加 `--resume <运行目录>`。复用条件包含源码、配置、先验、含单位的观测身份及目标收据哈希。V5 的检查点应由原版本管理。正式 Excel 刷新针对同先验、经验证的 V6 批量收据。`--check` 仅预检。`--smoke` 保留为快速采样入口，使用 `config/smoke.yaml`。

## 最终生产配置与先验

生产配置为 `config/production.yaml`，唯一先验身份为 `P0_CALIBRATED_V22`。PyMC 6.4.0 使用原生 MH-SMC 和原生温度搜索，每群 12,500 粒子，共 4 个独立群体。`threshold=0.8`，`correlation_threshold=0.01`，基础种子为 930000。每个模型目标使用 4 核，最多 3 个目标并行，每群 BLAS 单线程。Bootstrap 进行 2,048 次独立群体证据重采样，报告模型概率的 95% 区间和胜出频率。

| 模型 | 最终先验 |
|---|---|
| LOG | `B ~ LogUniform(1e-5, 50)` |
| MLOG | `a ~ LogUniform(1e-5, 50)`。令 `q = a + b·tf`，给定 `a, tf` 后，`q ~ LogUniform(max(1e-5, a−tf), min(200, a+10·tf))`，恢复 `b = (q−a)/tf`，其支持域受 `[-1, 10]` 约束。 |
| PLS | `K ~ LogUniform(1e-5, 50)`，`m ~ Uniform(-5, -1e-5)`。原系数 `B = K/(−m·tf^m)` 由每个粒子派生。 |
| HAY | `a ~ LogUniform(1e-7, 100)`，`b ~ LogUniform(0.1, 1000)`。位移按稳定的等价对数表达式计算。 |
| MVIF | `A ~ LogUniform(1e-5, 50)`，`B ~ Uniform[-1, 1)`。 |
| 共有 | `sigma ~ LogUniform(1e-5, 1) m`。相对失稳时刻 `tf ~ Uniform(t_last, t_last+500 d)`，在最后一次观测之后。五模型的先验概率各为 0.2。 |

首点作为固定位移锚点，条件高斯似然使用后续 `N−1` 个观测。模型概率基于各模型的四群条件证据汇总。

## 结果文件

- `run_metadata.json` 和 `config_used.json/yaml` 记录生产配置、先验身份及指纹。`data_audit.json` 和 `observations.csv` 保存原始值、单位、归零坐标和运动方向。
- `models/<模型>/smc_runs/anchor` 保留四个原生群体的粒子、单位立方体坐标和阶段统计。PLS 后验归档的 `derived_B` 与每行物理粒子一一对应。
- `parameter_posterior_summary.csv` 通过 `parameter_role` 区分采样参数与派生 B。`failure_time_posterior_summary.csv` 区分相对时刻、原始时刻与剩余时间。
- `model_evidence_and_probabilities.csv` 保存条件证据、模型概率及四群重采样的 Bootstrap 区间。`ALL_MODELS_PASSED` 表示工程发布条件已满足。采样诊断和独立精度另行报告。
- 批量任务在生产输出根目录生成 `Results_summary.xlsx`。各案例运行目录中的 `figures/` 保存后验及拟合图。

## 已知数值局限

- PyMC 原生温度搜索采用约 `1e-6` 的固定绝对精度。群体证据彼此接近或 Bootstrap 区间较窄时，多个群体仍可能共同遗漏高后验质量区域。
- 既有的 New Vaal P10 独立积分对照中，五模型的两个种子共 10 项证据估计均超出 0.3 个 log 单位的容差。HAY 的独立参考 logZ 约为 402.81，两个 SMC 估计分别约为 267.29 和 270.15。正式归档状态仅反映工程发布条件。
- Allori 的 HAY 剖面在接近 500 天上界时仍具有高似然。HAY 的参数补偿和失稳时间弱可识别性会限制推断。首点锚定的条件似然未显式传播锚点测量误差。

## 文档

- [模型、先验和单位](docs/MODEL_FORMULAS_AND_PRIORS.md)
- [版本变更](docs/CHANGELOG.md)
- [V6 修改与检查说明](docs/V6_CHANGES.md)

`examples/` 保留 V5 的 86 个原始案例工作簿。V5 未随包附带的历史报告、工作簿及采样目录继续由各历史版本管理。依赖历史数据的专用工具应配合相应时期的代码与归档使用。
