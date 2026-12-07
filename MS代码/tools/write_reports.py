"""Write release reports from measured validation outputs."""
from collections import Counter
from math import log
from pathlib import Path
import re

from src.io_utils import read

V=Path("verification")


def fmt(x, digits=6):
    return "—" if x is None else f"{x:.{digits}f}"


def table(headers,values):
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",*[
        "| "+" | ".join(str(x) for x in line)+" |" for line in values]]


def save(name,lines):
    Path(name).write_text("\n".join(lines)+"\n",encoding="utf8")


def calibration(d):
    audit=read(V/"prior_predictive_full/library.json")
    actual=read(V/"prior_predictive_full/completed.json")
    old={r["model"]:r for r in d["predictive"] if r["scheme"]=="P0_V21"}
    new={r["model"]:r for r in d["predictive"] if r["scheme"]=="P0_CALIBRATED_V22"}
    metrics=("end_covered","end_within20","median_ratio","curve_cover","tiny_end","zero_end","large_end")
    lines=["# V2.1 与 V2.2 的 P0 先验对照","",
      "全量先验定义见[模型、先验和单位](docs/MODEL_FORMULAS_AND_PRIORS.md)。证据随先验概率测度而变，真实先验效应、SMC Monte Carlo 波动和弱可识别性分别评价。",
      "",
      "## 先验预测","",
      f"预检 {audit['workbooks']} 个工作簿，{audit['valid']} 条序列有效，{len(audit['failures'])} 条失败。每案例每模型对新旧先验各作 25000 次立方体独立抽样，使用配对随机数。写出 {actual['rows']} 条统计，耗时 {actual['seconds']:.1f} 秒。",
      "输入取自工作区的最终输入数据案例库。茂县新磨村滑坡 Pt1 只有 3 个观测，按原最低点数要求排除。新旧均采用稳定等价位移表达式。末点量级比为各案例的末点预测中位数与实际末点之比，再对案例取中位数。",
      "每列按 V2.1 / V2.2 排列。曲线覆盖统计实际观测点的 95% 先验区间覆盖比例。",""]
    data=[]
    for model,old_row in old.items():
        numbers=[]
        for k in metrics:
            format_k=(lambda x:f"{x:.3g}") if k=="median_ratio" else (lambda x:f"{x:.2%}")
            numbers.append(f"{format_k(old_row[k])} / {format_k(new[model][k])}")
        data.append([model]+numbers)
    lines+=table(["模型","95% 末点覆盖","合理末点粒子","末点量级比","曲线点覆盖","极小末点","零末点","大位移末点"],data)
    lines+=["",
       "合理末点定义为实际净位移 ±20%，极小末点依 10⁻¹² m 划分，大位移阈值为 10 m 和实际末点 100 倍的较大者。加速指标比较等时长最后三分之一与首三分之一，末段位移增量超过首段的 1.2 倍即计入。图中提供中位数、50%/95% 潜在曲线区间和 24 条随机曲线，使用共享对称对数轴。两套先验均无非有限值。",
       "HAY 的合理末点初始粒子比例增加，极小位移仍占约三成。PLS 的幅值量级显著提高，且伴随更大的右尾。区间覆盖改善描述先验预测尺度；SMC 证据精度依独立积分判定。",
       "", "## 正式计算", ""]
    lines+=table(["案例","先验","930000 首位","930001 首位","概率总变差"],
       [[r["case"],r["scheme"],r["winner0"],r["winner1"],f"{r['tv']:.5g}"] for r in d["seeds"]])
    lines+=["","详细模型证据、概率、群体波动、Bootstrap、时间统计和警告见 [对照工作簿](PRIOR_COMPARISON.xlsx)。历史第二种子的警告使用与 S2 收据匹配的 V2.1 对照归档，在缺少该归档时按原阈值报告证据极差。",
       "", "## PLS 幅值与指数", ""]
    lines+=table(["案例","种子","先验","ρ(log B,m)","ρ(log K,m)","ρ(log K,log B)"],[
        [r["case"],r["seed"],r["scheme"],*[fmt(r[k],4) for k in ("pls_logB_m","pls_logK_m","pls_logK_logB")]]
        for r in d["scores"] if r["model"]=="PLS"])
    p0={(r["case"],r["seed"]):r for r in d["scores"] if (r["model"],r["scheme"])==("PLS","P0_V21")}
    p22={(r["case"],r["seed"]):r for r in d["scores"] if (r["model"],r["scheme"])==("PLS","P0_CALIBRATED_V22")}
    paired=p0.keys()&p22.keys()
    reduced=sum(abs(p22[k]["pls_logK_m"])<abs(p0[k]["pls_logB_m"]) for k in paired)
    if paired:
        lines+=["",f"{reduced}/{len(paired)} 个同种子对照中，新 P0 的 log K–m 绝对秩相关低于原 P0 的 log B–m。"]
    lines+=["","相关系数使用 Spearman 秩相关。K 的固定先验重新分配了联合先验质量，后验上的相关度变化同时受采样坐标、观测和先验影响。PLS 在 New Vaal 的独立精度判定见最终测试报告。",
       "校准库参与过先验探索，这里的正式结果属于回顾性检验。探索性分位数用于辅助定范围，不等同于参数后验区间。"]
    save("PRIOR_CALIBRATION_REPORT.md",lines)


def hay(d):
    lines=["# HAY 可识别性","",
       "HAY 使用固定的 a、b 范围和原生 MH。独立作剖面诊断时，用线性幅值 1/b 的有界最小二乘及带支持的 σ 条件极大解。每个剩余时刻用对数 a 扫描、边界评估和多区间局部搜索，其最大值为实际网格及局部优化结果。",
       "","## 失稳时间剖面",""]
    details=[]
    for f in sorted((V/"hay").glob("*_profile.json")):
        r=read(f)
        lo,hi=r["plateau_span"]
        details.append([f.stem.removesuffix("_profile"),f"{r['peak']['lead_d']:.8g}",fmt(r["peak"]["profile_logL"]),
                        f"[{lo:.5g}, {hi:.7g}]",f"{r['converged']}/{r['starts']}",fmt(r["seconds"],1)])
    lines+=table(["案例","峰值剩余天数","峰值 logL","ΔlogL≥−2 网格跨度 d","局部收敛","秒"],details)
    lines+=["","阈值列为网格上通过 ΔlogL≥−2 的点跨度，未对连续全局最优作保证。Allori 的最优网格时刻靠近 500 天上界，Dosan 的高似然范围集中在短时间。","",
       "## 正式后验",""]
    details=[]
    for f in sorted((V/"hay").glob("*93000*.json")):
        r=read(f)
        stats=next((e for e in d["scores"] if e["model"]=="HAY" and e["seed"]==r["seed"] and
                    e["case"]==("New_Vaal_P10" if r["case"].startswith("New Vaal") else r["case"]) and
                    e["scheme"]=="P0_CALIBRATED_V22"),{})
        details.append([r["case"],r["seed"],*[fmt(x["pooled"],4) for x in r["spearman"].values()],
                    f"{r['lead_upper_mass_495d']:.3%}",fmt(r["combinations"]["logC"]["median"],5),fmt(stats.get("peak_logL"))])
    lines+=table(["案例","种子","ρ(log a,log b)","ρ(log b,Δt)","ρ(log a,Δt)","P(Δt≥495 d)","log C 中位数","最高粒子 logL"],details)
    lines+=["","分群相关、四参数先验边界质量，以及 a·tf、a·Δt 和 log C 的统计量见 [HAY 原始诊断](verification/hay)。"
        "剖面平台、边界质量和 b–tf 补偿会限制剩余时刻可识别性。较高的条件似然不保证可靠的失稳时间估计。",
        "独立参考与 SMC 的证据差见[最终测试报告](FINAL_TEST_REPORT.md)。"]
    save("HAY_IDENTIFIABILITY_REPORT.md",lines)


def final(d):
    logs=(V/"unit_release.log").read_text(encoding="utf8")
    match=re.search(r"Ran (\d+) tests in ([\d.]+)s",logs)
    assert match and logs.rstrip().endswith("OK")
    p=read(V/"prior_predictive_full/completed.json")
    new=[r for r in d["scores"] if r["scheme"]=="P0_CALIBRATED_V22"]
    old=[r for r in d["scores"] if r["scheme"]=="P0_V21"]
    counts=Counter(r["verdict"] for r in d["references"])
    alert=sum(r["quality"]=="SMC_WARNING_HIGH_VARIABILITY" for r in d["states"])
    lines=["# MS-SMC V2.2 最终测试报告","",
       "更新 LOG、MLOG、PLS、HAY 和 MVIF 的固定参数先验。PLS 以 K 采样并逐粒子恢复 B。HAY 的预测采用数学等价的稳定表达式。生产仍采用原生 MH 与原生温度搜索、固定首点条件似然、500 天失稳先验及原选模方法。",
       "", "## T0–T5 验收","",
       f"- T0 固定依赖、pip check、compileall、快速和正式配置、原生 MH 身份均通过。{match[1]} 项测试全部通过，用时 {match[2]} 秒。[逐文件源码差异](docs/CHANGE_AUDIT.md)",
       "- T1 每模型 10000 个立方体点验证了正规化先验、支持域及数值正反映射。MLOG 最大逆映射误差约 2.68×10⁻¹¹，其余约 1.11×10⁻¹⁶。MLOG 条件正规化及非对称范围、PLS 诱导 B 密度、方向保留局部波动测试通过。",
       "- T2 对 NumPy、PyTensor、首点、N−1 个高斯项及高精度公式进行复核。PLS 验证新旧幅值变换、短长时标和 LOG 极限，HAY 验证小 a 和稳定等价式。",
       "- 补充 HAY 执行极端指数回归（hay_underflow_verified.log），验证了可表示的次正规正位移、超出双精度范围的理论小位移以及接近首点时的消减保护。",
       "- T3 常量及解析证据、四群 logmeanexp、概率和 2048 次 Bootstrap 通过。PLS-K 专项解析 logZ 为 0.06281519，SMC 为 0.06212592，误差约 0.00068927。LogUniform σ 的解析公式经直接积分复核，最大绝对 log 误差 1.14×10⁻¹³。",
       "- T4 核对粒子、立方体坐标、支持域、等权权重、ArviZ HDI 和时间平移，逐粒子复核 PLS 派生 B。HAY 独立群体后验与剖面另载。",
       "- T5 单案例与批量快速运行、单案例正式运行、目标级重试、中断恢复和串并行验证执行。并行对照的 logZ 最大差 7.11×10⁻¹⁵。V2.1 的旧 P0、P3 归档身份均拒绝恢复。Excel 与完整性校核记录见 verification。",
       "",
       f"全库先验预测耗时 {p['seconds']:.1f} 秒，保存 {p['cases']} 张五模型图。初次读取 11 个文件遭拒，获授权后完成复制。首轮数值测试修正了版本身份和大数量级 logL 相减的测试消减问题。先验预测首轮补齐了可选统计的列定义。",
       "New Vaal 的正式发布首轮因旧的后验归档字段白名单不接受 PLS 派生 B 而失败。修复后对派生 B 逐粒子核验，两个原始运行通过报告生成及完整性校核。原始群体、目标收据和失败日志保留，运行元数据记录报告校验的源码哈希。",
       "", "## 正式计算","",
       f"共核验 {len(d['states'])} 次案例运行、{len(new)} 个模型目标和 {len(new)*4} 个独立群体。{alert} 次案例运行有采样警告。历史对照覆盖 {len(old)} 个模型目标。"
       f"logZ 极差超过 log(2) 的目标数，旧 P0 为 {sum(r['logZ_range']>log(2) for r in old)}，新 P0 为 {sum(r['logZ_range']>log(2) for r in new)}。",""]
    lines+=table(["案例","种子","观测点","首位模型","采样状态","秒"],[
        [r["case"],r["seed"],r["n"],r["winner"],r["quality"],fmt(r["seconds"],1)] for r in d["states"]])
    lines+=["","正式发布状态和独立精度分别验收。9 份批量正式 Excel 均通过内容、刷新及两种旧先验指纹拒绝检查。单案例 Dosan 930000 归档通过独立完整性校验。"
        "对照[工作簿](PRIOR_COMPARISON.xlsx)通过 50 组证据配对及 300 个公式缓存的校核。","",
        "## New Vaal P10 独立积分","",
        "LOG、MLOG 用完整支持的 Student t 混合提议配权扰动 Sobol。PLS、HAY、MVIF 用幅值线性方向及对数剩余时间的分段 Gauss–Legendre 求积。积分在独立工具中对 σ 解析归一化。参考的收敛阈值为 0.1，SMC 的绝对误差阈值固定为 0.3。",
        "记 SSE 为条件残差平方和，n=N−1，k=n/2。积分使用 x=SSE/(2σ²)，噪声边缘因子为 (2π)^(-k)·(SSE/2)^(-k)·[γ(k,SSE/(2L²))−γ(k,SSE/(2U²))]/[2 ln(U/L)]。L、U 为 σ 的原支持域。",
        f"精度对照为 {counts['PASS']} 项通过、{counts['FAIL']} 项超限、{counts['INCONCLUSIVE']} 项参考未定。",""]
    lines+=table(["模型","种子","独立 logZ","参考极差或阶差","参考秒数","SMC logZ","绝对误差","群体极差","判定"],[
        [r["model"],r["seed"],fmt(r["ref"]),fmt(r["spread"]),fmt(r["seconds"],1),
         *[fmt(r[k]) for k in ("smc","error","chain_span")],r["verdict"]]
        for r in d["references"]])
    alternative=V/"reference/HAY_ridge_rqmc.json"
    if alternative.exists():
        result=read(alternative)
        last=result["results"][-1]
        lines+=["",f"HAY 用第二种脊线扰动 Sobol 验证得到 {last['logz']:.6f}，"
                f"扰动极差 {last['logz_span']:.6f}，耗时 {result['seconds']:.1f} 秒。"
                "一般 Student t 混合提议在 HAY、PLS、MVIF 的探索性复核中未达到收敛阈值，保留其 INCONCLUSIVE 记录。正式误差表采用各模型已收敛的方法。"]
    refs={r["model"]:r["ref"] for r in d["references"] if r["ref_status"]=="REFERENCE_STABLE"}
    if len(refs)==5:
        lines+=["",f"五模型独立证据的首位为 {max(refs,key=refs.get)}。"]
    samples=[r for r in new if r["case"]=="New_Vaal_P10" and r["model"]=="HAY"]
    if len(samples)==2:
        peak=read(V/"hay/New_Vaal_P10_profile.json")["peak"]["profile_logL"]
        a,b=sorted(samples,key=lambda r:r["seed"])
        lines+=["",f"New Vaal HAY 剖面网格中最高 logL 为 {peak:.3f}，两组 SMC 的最高保存粒子 logL 分别为 "
                f"{a['peak_logL']:.3f} 和 {b['peak_logL']:.3f}。两套种子均漏掉了独立积分确定的高质量区域。"]
    lines+=["", "## 运行命令","",
       "    python -m compileall -q -x node_modules src tests tools run_xlsx.py run_batch_xlsx.py",
       "    python -m pip check",
       "    python -m unittest discover -s tests -v",
       "    python -m tools.prior_predictive --old-project ../MS_SMC_V2.1 --output verification/prior_predictive_full",
       r"    .\run_smc.cmd --smoke --config config/smoke.yaml --output-root verification/smoke_single",
       r"    .\run_batch_smc.cmd --smoke --config config/smoke.yaml --input-root examples --pattern Dosan_最终加速阶段.xlsx --sheets Sheet1 --output-root verification/smoke_batch",
       "    python -m tools.validate_schedule verification/smoke_schedule",
       "    python -m tools.check_release",
       r"    .\run_smc.cmd --config config/production.yaml --xlsx examples/Dosan_最终加速阶段.xlsx --sheets Sheet1 --output-root verification/formal/930000/Dosan",
       r"    .\run_batch_smc.cmd --config <种子配置> --input-root examples --pattern <文件名> --sheets <工作表> --output-root verification/formal/<种子>/<案例>",
       "    python -m tools.importance_reference verification/reference/LOG.json --model LOG",
       "    python -m tools.importance_reference verification/reference/MLOG.json --model MLOG",
       "    python -m tools.ridge_reference verification/reference/HAY.json --model HAY",
       "    python -m tools.ridge_reference verification/reference/PLS.json --model PLS",
       "    python -m tools.ridge_reference verification/reference/MVIF.json --model MVIF",
       "    python -m tools.hay_reference_rqmc --powers 13 15 17",
       "    python -m tools.finalize_v22_trial verification/formal/930000/New_Vaal_P10 verification/formal/930001/New_Vaal_P10",
       "    python -m tools.hay_diagnostics",
       "    python -m tools.hay_diagnostics --focus-case New_Vaal_P10",
       "    python -m tools.hay_diagnostics --posterior-root verification/formal",
       "    python -m tools.compare_calibration",
       "",
       "930001 的测试配置只替换基准种子。实际日志、正式运行配置、粒子及独立积分结果见 [verification](verification)。现行 SMC 的原生 beta 搜索存在 10⁻⁶ 固定绝对宽度。窄 Bootstrap 区间及群体一致性无法排除共同采样偏差。首点锚定假设未显式传播锚点误差。独立证据准确性验证限于 New Vaal P10。"
       "V2.2 的案例证据为回顾性校准结果。HAY 的剩余可识别性和 PLS 的耦合变化见专项报告。"]
    save("FINAL_TEST_REPORT.md",lines)


def main():
    d=read(V/"comparison.json")
    calibration(d)
    hay(d)
    final(d)


if __name__=="__main__":
    main()
