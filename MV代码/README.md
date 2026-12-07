# MV 模型选择 · PyMC SMC 并行版 V5.7

用 Excel 中的最终加速阶段观测，对 INV、SINV、MINV、KINV 和 OINV 五个模型进行贝叶斯更新、失稳时间估计和模型比较。单文件入口用于指定一个或多个工作簿，批量入口用于扫描目录并更新 Excel 汇总表。

## 1. 代码与目录

| 文件或目录 | 用途 |
|---|---|
| `run_smc.cmd`、`run_xlsx.py` | 按配置或命令行参数选取工作簿和工作表 |
| `run_batch_smc.cmd`、`run_batch_xlsx.py` | 扫描目录、逐工作表运行、保存批次日志和汇总 Excel |
| `tools/launch_smc.cmd` | 两个 CMD 入口共用的环境选择器，优先使用项目内的 `.venv`，并检查 PyMC 6.4.0 |
| `requirements.txt`、`config/production.yaml` | 固定的 Python 依赖和运行配置 |
| `examples/`、`results/` | 输入案例和默认输出目录 |
| `src/case_data.py`、`src/workflow.py` | 输入数据审核和单案例工作流 |
| `src/pymc_backend/smc.py`、`src/pymc_backend/oinv_stable.py` | SMC 模型构建、目标调度、采样和粒子保存，以及 OINV 的稳定数值实现 |
| `src/evidence.py`、`src/report.py`、`src/posterior.py` | 条件证据与模型权重、报告、后验统计和 ArviZ HDI |

两个 CMD 入口共享同一套计算代码。PyMC 原生 `pm.sample_smc()` 为每张表计算 9 个目标。INV、SINV、KINV、OINV 各跑 `full` 和 `initial`，条件 logZ 为 `logZ_full - logZ_initial`。MINV 用首点锚定后的 `anchor` 目标直接计算证据。模型权重由条件证据和模型先验概率归一化得到，权重区间用独立 SMC 群体 bootstrap 估计。

## 2. 准备环境与换电脑

### 复制项目

复制本项目的源码、配置、CMD 启动脚本、`requirements.txt` 和所需案例。历史结果和 V5.7 结果按需归档到各自的目录。`.cache` 可跳过。`.venv` 记录了创建它的 Python 路径，每台电脑在自己的项目目录重新创建。如果已复制旧 `.venv`，或曾用 Python 3.14 创建过该目录，先将其改名为 `.venv-old`，再创建新的 `.venv`。

### 用 64 位 Python 3.12 创建虚拟环境

在新电脑安装 **64 位 Python 3.12**。如果系统的默认 `python` 是 3.14，可以同时安装 3.12，通过其完整路径为本项目创建环境。[Python 官方 Windows 下载页](https://www.python.org/downloads/windows/)

在项目根目录打开 PowerShell。已经知道 Python 3.12 的安装位置时，使用下面的命令，把路径换成这台电脑的实际位置。

~~~powershell
& 'D:\Software\Python312\python.exe' --version
& 'D:\Software\Python312\python.exe' -m venv .venv
~~~

也可用 `py -3.12 --version` 确认启动器能找到 3.12，再执行 `py -3.12 -m venv .venv`。如果 `py` 找不到，而 `python --version` 已显示 **3.12.x**，可直接执行 `python -m venv .venv`。

如果 `py install 3.12` 报 `can't open file '…\install'`，说明当前 `py` 把 `install` 当作 Python 脚本。若报错第一行已经显示 `D:\Software\Python312\python.exe` 这类路径，用该解释器执行上面的 `-m venv` 命令即可。

### 安装依赖并预检

创建环境后，在项目根目录依次执行以下命令。第一条应显示 `Python 3.12.x`。

~~~powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\run_smc.cmd --check
~~~

`requirements.txt` 固定了 PyMC 6.4.0、PyTensor、ArviZ 等依赖版本。单文件和批量 CMD 均可直接使用项目内的环境，无需手动激活。换电脑后，检查 `production.yaml` 里输入和输出路径中的盘符。相对路径以**项目根目录**为基准，例如 `./examples` 和 `./results`。

## 3. 准备 Excel 数据

输入为 `.xlsx`，每张被选中的工作表对应一个案例。第一行的前五列标题和顺序固定为 **Date、Time、S、V、1/V**。

- `Date` 使用 Excel 日期或日期时间单元格。`Time` 使用原始时间坐标，单位为天，首个值大于 0，之后严格递增。`Time` 的增量应与 `Date` 一致。
- `S`、`V`、`1/V` 使用数值，`V` 必须大于 0。程序用 `1/V` 重算逆速度，并核对表中的逆速度列。若该列是公式，请先在 Excel 内重算并保存，让公式单元格有数值缓存。
- 每张表至少有两条有效观测，数据行按时间顺序排列。可以先参考 `examples/` 下的工作簿版式，再用 `--check` 检查新数据。

### MINV 与共同失稳时间支持

五模型使用开区间 $(t_{last},t_{last}+500)$，由配置的 `t_last` 及 `upper_offset` 定义。MINV 采样向量为 `q, sigma_e`。斜率 $q$ 在 $y_0/(t_{last}+500-t_0)$ 与 $y_0/(t_{last}-t_0)$ 之间均匀分布，预测为 $y_0-q(t-t_0)$。首个观测是固定 OOA 锚点，高斯似然包含其余全部观测。

MINV 的 `tf = t0 + y0/q` 由样本派生。诱导密度为 $y_0/[(q_{max}-q_{min})(t_f-t_0)^2]$。其余四模型使用均匀 `tf`。MINV 证据在 $q,\sigma_e$ 的均匀先验下直接积分。NUTS 实现的 logistic 坐标 Jacobian 只用于从无约束坐标变换到采样参数。MINV 原始后验 NPZ 的样本列为 `q, sigma_e`，后验汇总与图使用派生 `tf`。

### OINV 物理斜率与单位

OINV 的参数顺序为 `S_A, S_D, tf, sigma_e`。OINV 使用 $\tau=t-t_0$ 和 $H=t_f-t_0$，端点斜率均为正时整个 OOA 至失稳区间严格下降。初始和失稳时刻的逆速度导数分别为 `-S_A` 和 `-S_D`。两项独立 Uniform 先验的生产范围均为 [0, 5]，上下界由 `priors.models.OINV.physical_slope_prior` 指定。末次观测附近的斜率是失稳时刻斜率的量级参考。

本研究已确认 Excel 的时间 `Time` 单位为 `d`，速度 `V` 为 `mm/d`，逆速度 `1/V` 与其误差标准差 `sigma_e` 均为 `d/mm`。INV、SINV 和 OINV 的逆速度下降斜率以及 MINV 的 `q` 均以 `1/mm` 表示。OINV 的 `S_A`、`S_D` 先验单位均为 `1/mm`。案例审计记录 `UNIT_CONFIRMED`。单位确认沿用 Excel 原始数值及已有计算口径。

## 4. 运行

以下命令在项目根目录的 PowerShell 执行。`--check` 只检查输入与模型配置。各入口的完整参数可用 `.\run_smc.cmd --help` 或 `.\run_batch_smc.cmd --help` 查看。

### 单案例和指定工作表

直接运行时，入口读取 `config/production.yaml`。当前配置在 `examples/` 下选取 `Eskihisar露天煤矿边坡_最终加速阶段.xlsx`。

~~~powershell
.\run_smc.cmd --check
.\run_smc.cmd
~~~

也可以显式指定工作簿和工作表。`--xlsx` 可以接多个带引号的路径。`--sheets` 按名称选择工作表，`--all-sheets` 选择全部工作表。默认依据配置中的 `paths.sheet_names`，取值为 `null` 时处理全部工作表。

~~~powershell
.\run_smc.cmd --check --xlsx ".\examples\Abbotsford_最终加速阶段.xlsx" --sheets "Sheet1"
.\run_smc.cmd --xlsx ".\examples\Abbotsford_最终加速阶段.xlsx" --sheets "Sheet1" --output-root ".\results_physical_slopes\single"
~~~

已有未完成的案例可用 `--resume` 指定其 `run_...` 目录。必须只选中这一张表，保持原运行的输入、输出根目录、代码和配置，并使用同一案例名。已正式完成的目录受保护。重新正式计算时按前面的正常命令启动，程序会创建新目录。

### 批量运行

批量入口按 `--input-root` 和 `--pattern` 扫描工作簿。`--pattern` 默认为 `*.xlsx`，用明确的通配式可缩小范围。输出目录应在输入目录之外。

~~~powershell
.\run_batch_smc.cmd --check --input-root ".\examples" --pattern "*最终加速阶段.xlsx"
.\run_batch_smc.cmd --input-root ".\examples" --pattern "*最终加速阶段.xlsx" --output-root ".\results_physical_slopes\batch"
~~~

- 可加 `--sheets "Sheet1"` 按工作表名筛选，或用 `--all-sheets` 覆盖配置。`--timeout-minutes 60` 示例表示每张工作表的整次运行最多 60 分钟。
- 单文件和批量入口都支持 `--config` 指定另一份 YAML。复制原配置后保留完整结构，再修改所需字段。
- 根据已有批次记录重建 Excel，不重新采样。

  ~~~powershell
  .\run_batch_smc.cmd --refresh-summary --output-root ".\results_physical_slopes\batch"
  ~~~

## 5. 调整配置

| 配置项 | 当前值或含义 |
|---|---|
| `paths.input_root`、`paths.output_root` | 默认从 `./examples` 读取，写入 `./results` |
| `paths.input_files`、`paths.xlsx_pattern` | 单文件入口的显式输入清单与扫描规则。清单为空时才按通配式扫描 |
| `paths.recursive_search`、`paths.sheet_names` | 是否递归搜索和要处理的工作表。`null` 表示全部工作表 |
| `paths.case_name_mode` | 单文件入口的案例命名方式，支持 `auto`、`parent_folder`、`workbook_stem`。批量入口使用工作簿名及必要的工作表后缀 |
| `performance.smc_max_parallel_targets` | 默认 `3`。每张工作表同时运行的目标上限，有空位即补下一个。支持整数 `1–9`，设为 `1` 可串行对照 |
| `smc_sampling.draws`、`chains`、`cores` | 目前每群 `10000` 粒子、每目标 `4` 个独立群体、最多 `4` 个群体同时运行。`cores` 应小于等于 `chains` |
| `smc_sampling.threshold`、`correlation_threshold` | 当前分别为 `0.75` 和 `0.01`，控制 SMC 温度推进和粒子突变的相关性停止判据 |
| `smc_sampling.seed_base`、`blas_cores` | 当前种子基数 `930000`，每采样进程使用 `1` 个 BLAS 线程 |
| `smc_sampling.progressbar`、`max_target_runtime_seconds` | 目标内部进度条和单次目标计算时限。时限单位为秒，`null` 表示不设目标时限 |
| `performance.sheet_timeout_seconds` | 批量每张工作表的整体时限，默认 `21600` 秒，可用 `--timeout-minutes` 覆盖 |
| `performance.enable_cpu_monitor` | 记录进程树 CPU 与内存用量 |
| `storage.save_figures`、`figure_dpi` | 是否保存图以及输出分辨率。目前开启，`170 dpi` |
| `storage.save_per_model_duplicate_tables` | 是否额外将参数汇总表按模型存入各模型目录，当前关闭 |

采样进程上限约为 `smc_max_parallel_targets × smc_sampling.cores`，另有调度和工作表管理进程。本配置最多同时运行约 12 个采样进程。批量按工作表依次执行，每张表共享同一个目标并发上限。调试调度速度时可保持粒子数、群体数与种子一致，比较案例的 `smc_seconds`。`inference_scheme`、`smc_sampling.method` 和 `priors` 由当前生产代码校验。

可直接在 YAML 的 `priors` 中设置各模型的 Uniform 上下界、`tf.upper_offset`、`sigma_e_y0_factors` 和五模型先验概率。参数名称和配置层级固定，上下界必须有限且递增，`alpha` 下界大于 1。OINV 的 `unit` 是非空单位声明，改写字段不会换算数值。修改后可用 `--check` 核验所选案例。

修改先验后应启动新运行。`--resume` 会核对先验指纹，批量汇总只选择与当前先验匹配的证据。若已有 Excel 汇总来自另一组先验，使用新的 `--output-root` 或空白模板，以保留原汇总。

## 6. 查看结果

V5.7 使用证据 schema 7、推断方案 `anchor_conditional_pymc_smc_minv_uniform_slope_oinv_ooa_v57` 和方法标识 `pymc_native_smc_conditional_minv_uniform_slope_oinv_ooa_v57`。QMC 与 NUTS 也使用各自的 V5.7 方法标识。五模型证据及权重须重新计算，旧版 checkpoint、证据和 MINV 样本使用独立的结果目录保存。

每次案例运行写入 `<输出根目录>/<案例名>/run_<时间戳>/`。批量汇总写入输出根目录的 `Results_summary.xlsx`，批次记录保存在 `batches/<时间戳>/`。

| 要查看的内容 | 文件 |
|---|---|
| 证据状态、最优模型、失稳时间、总体耗时 | `FINAL_REPORT.md`、`run_metadata.json` |
| 条件 logZ、模型权重、独立群体不确定性 | `model_evidence_and_probabilities.csv`、`smc_replicates.csv`、`smc_diagnostics.json` |
| 参数、完整失稳时间及有效失稳时间后验 | `parameter_posterior_summary.csv`、`failure_time_posterior_summary.csv`、`failure_time_posterior_valid_summary.csv` |
| 完整与有效失稳时间后验分布图 | `figures/failure_time_posteriors.png`、`figures/failure_time_valid_posteriors.png` |
| 模型参数分布、拟合及残差、权重图 | `figures/*_parameter_posteriors.png`、`figures/posterior_fits_and_residuals.png`、`figures/model_posterior_probabilities.png` |
| 新分析需要的原始粒子 | `models/<模型>/smc_posterior_particles.npz`、`models/<模型>/weighted_posterior.npz` |
| 运行参数、观测审计、时间与资源记录 | `config_used.yaml`、`data_audit.json`、`sampling_timing.json`、`resource_usage.json` |
| 批量失败和日志 | `batches/<时间戳>/BATCH_CASES.csv`、`BATCH_FAILURES.json`、`sheet_*.log` |

完整后验和有效后验使用 ArviZ 计算 90% 与 95% 最短连续 HDI。有效后验在符合 `tf > t_last` 的粒子上重新计算，`valid_mass` 表示这些粒子在完整后验中的概率质量。`smc_seconds` 是 SMC 阶段的实际墙钟时间，`smc_target_seconds_sum` 累加各目标的用时和补算用时。

案例状态 `ALL_MODELS_PASSED` 表示可发布模型权重。若同时出现 `SMC_WARNING_HIGH_VARIABILITY`，请结合 `smc_diagnostics.json` 和权重区间查看群体间证据波动。案例未满足正式后验发布条件时，可用的后验诊断会写入 `posterior_provisional/`。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| 找不到 `py`，而 `python --version` 是 3.14 | 用已安装的 Python 3.12 完整路径创建 `.venv`，参见第 2 节 |
| `py install 3.12` 报 `can't open file '…\install'` | 用报错中显示的 3.12 `python.exe` 执行 `-m venv .venv` |
| `PyMC 6.4.0 was not found` | 确认当前项目的 `.venv` 使用 3.12，然后用该环境的解释器执行 `-m pip install -r requirements.txt` |
| 未找到工作簿或指定的表 | 确认盘符、目录、`--pattern`/`--xlsx`、工作表名及 `recursive_search`，先用 `--check` 确认 |
| `unexpected columns`、`Date and Time disagree` 或 `Excel inverse mismatch` | 检查表头顺序、日期与时间坐标增量、`V` 和 `1/V`，重算并保存 Excel 后重跑预检 |
| 批量 Excel 无法写入或旧汇总格式不兼容 | 关闭正在打开的 `Results_summary.xlsx`。遇到旧格式报错时，可用新的 `--output-root` |

## 7. V5.7 验证记录

- [变更记录与逐文件清单](V5_7_CHANGELOG.md)
- [两案例测试报告与复现命令](V5_7_TEST_REPORT.md)
- [MINV 两种先验的积分、SMC 群体与后验数据](../validation/minv_v57/comparison.json)
- [五模型低预算重算与产物复核](../validation/five_model_v57/verification.json)

辅助 QMC 可用 `python tools/run_qmc_cases.py <工作簿路径>`。NUTS 的独立运行入口为 `src.pymc_backend.nuts.run_model`，两种辅助方法的低预算示例见 `tools/check_minv_aux_v57.py`。

V5.7.1 的单位确认结果见 [变更记录](V5_7_1_CHANGELOG.md) 和 [测试报告](V5_7_1_TEST_REPORT.md)。
