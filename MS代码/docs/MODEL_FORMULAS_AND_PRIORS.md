# 模型公式、先验和条件证据

V6 在 YAML 的 `input.units` 中声明源位移单位与源时间单位。模型采用相对时间 t=(T_raw−T_raw[0])·ct（d）和位移 s=(S_raw−S_raw[0])·cs（m），ct 与 cs 分别为到天和米的转换系数。T₀ 与原始末次时刻先从源坐标转换为天。净运动为负时整条位移乘 −1，等于零时记录 `zero_net`，按原有数据规则预检。审计保留 Excel 原值。失稳时刻相对、转换后的原始和剩余坐标分别为 tf、T₀+tf、tf−t_last。Date 与转换后的相对时间一致时，以首个 Date 加 tf 天计算实际失稳日期。tf 先验跨度始终为 500 天。

## 先验与位移方程

| 模型 | 固定首点的位移函数 | V2.1 原 P0 | V2.2 P0_CALIBRATED_V22 |
|---|---|---|---|
| LOG | B ln(tf/(tf−t)) | B ∼ LogUniform[10⁻⁵,10] | B ∼ LogUniform[10⁻⁵,50] |
| MLOG | (a+b tf) ln(tf/(tf−t))−bt | a ∼ LogUniform[10⁻⁵,10]，b∈[−1,1]，全局 q∈[10⁻⁵,10] | a ∼ LogUniform[10⁻⁵,50]，b∈[−1,10]，全局 q∈[10⁻⁵,200] |
| PLS | B[(tf−t)^m−tf^m]，等价于 K·expm1(m ln((tf−t)/tf))/(−m) | B ∼ LogUniform[10⁻⁵,1000] | K ∼ LogUniform[10⁻⁵,50]，m ∼ Uniform[−5,−10⁻⁵]（m 范围沿用） |
| HAY | [ln(1−exp(−a tf))−ln(1−exp(−a(tf−t)))]/b | a ∼ LogUniform[0.001,1000]，b ∼ LogUniform[0.1,100000] | a ∼ LogUniform[10⁻⁷,100] d⁻¹，b ∼ LogUniform[0.1,1000] m⁻¹ |
| MVIF | A ln((tf−Bt)/(tf−t)) | A ∼ LogUniform[10⁻⁵,10]，B ∼ Uniform[−1,1) | A ∼ LogUniform[10⁻⁵,50]，B ∼ Uniform[−1,1) |
| 共有 | 固定首点，独立加性高斯误差 | σ ∼ LogUniform[10⁻⁵,1] m，tf ∼ Uniform(t_last,t_last+500) d | 与 V2.1 相同 |

五模型先验概率各 0.2。有限区间 [l,h] 内，LogUniform 密度为 1/[x ln(h/l)]，CDF 为 ln(x/l)/ln(h/l)。范围采用案例库探索性拟合与先验预测作为尺度依据，探索性分位数不代表参数后验区间。生产运行使用固定参数范围，HAY 的物理上下限可能排除部分极端拟合和弱识别解。

## MLOG 正规化

令 q=a+b·tf。a、q 的单位均为 m，b 的单位为 m/d。新 P0 的条件范围为 L=max(10⁻⁵,a−tf)，H=min(200,a+10tf)。在 a、tf 给定时，q 具有 1/[q ln(H/L)] 的正规化密度，b=(q−a)/tf 的诱导密度为 tf/[q ln(H/L)]。积分对应 b 的条件可行区间。先验图用单位立方体向 q 的 LogUniform 逆映射实现概率测度，逆立方体坐标为 ln(q/L)/ln(H/L)。保留极窄区间误差界、nextafter 修正和支持约束。

## PLS 幅值

K=−mBtf^m 的单位为米，原始 B 的量纲为 m·d^(−m)。原 B 按 log B=log K−log(−m)−m log tf 逐粒子计算。在给定 m、tf 时，B 在 [10⁻⁵/(−m tf^m),50/(−m tf^m)] 上为 LogUniform。绘图和边界检查使用 K 的实际先验。该改变重新定义先验测度，旧证据不能直接验证新 PLS 证据。m 在负侧趋零时预测趋于 K ln(tf/(tf−t))。

## HAY 数值稳定性

HAY 对应的速度演化为 dv/dt=a·v+b·v²。以 x=a(tf−t) 写出位移对数比的差值。令 R=exp(−x)[1−exp(−at)]/[1−exp(−x)]，则 s=log1p(R)/b。实际代码用对数、expm1 和稳定 softplus 计算，并保留双精度下可表达的极小正值。首点显式为 0。a 向零趋近时 s 趋于 (1/b)ln(tf/(tf−t))。诊断量 a·tf、a·(tf−t_last)、log C=−a·tf−log b 由后验粒子形成。b 的下界 0.1 为保留的物理尺度约束。a 和 b 的固定上界可能排除极短时或小位移案例的部分探索性拟合。

## 似然、证据与计算配置

首点锚定后条件似然由后续 N−1 个独立同方差高斯项组成。单位立方体先验通过确定性变换实现正规化物理先验，Potential 中只有条件似然及支持域检查。PyMC 6.4.0 原生 MH 与原生温度搜索采用 25000×4 粒子、每目标 4 核、最多 3 目标并行、threshold 0.8、correlation_threshold 0.01 和单群 BLAS 线程 1。生产默认种子 930000。

四个独立群体的原生 logZ 用 logmeanexp 汇总。等模型先验下用归一化证据计算模型后验概率，以最大概率选择模型。Bootstrap 的 2048 次重抽只涉及独立群体证据。参数与时间后验使用 ArviZ 的最短连续 90%、95% HDI。原生 beta 搜索 10⁻⁶ 绝对精度和群体共同遗漏仍可能影响结果。
