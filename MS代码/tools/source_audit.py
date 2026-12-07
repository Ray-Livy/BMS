"""Hash both versions and write the release-source audit."""
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path

root=Path(".")
old=Path("../MS_SMC_V2.1")
manifest=json.loads(Path("docs/V2_1_SHA256.json").read_text(encoding="utf8"))
reasons={
 "src/case_data.py":"在观测与审计中记录整条曲线的符号调整。",
 "src/time_definition.py":"按净位移统一符号，保留局部波动和零净位移标志。",
 "src/models.py":"PLS 按 K 稳定预测并逐粒子恢复 B。HAY 使用等价对数计算。",
 "src/priors.py":"锁定唯一校准 P0 模板，更新先验范围、MLOG 非对称约束及 PLS-K 身份。",
 "src/pymc_backend/model_predictions.py":"同步 PyTensor 的 PLS K 及 HAY 稳定表达式。",
 "src/pymc_backend/smc.py":"PLS 等权后验归档附加逐粒子派生 B，采样调用保持原配置。",
 "src/pymc_backend/smc_settings.py":"更新推断版本身份。",
 "src/report.py":"V2.2 标识、PLS 派生角色和逐粒子边际统计。",
 "src/evidence.py":"更新证据架构，在正式验收中逐粒子核查 PLS 派生 B。",
 "run_batch_xlsx.py":"更新正式 Excel 架构身份。",
 "config/production.yaml":"采用唯一校准先验和正式输出根目录。",
 "config/smoke.yaml":"采用相同先验和隔离的快速测试根目录。",
 "README.md":"更新安装、运行、输出和验收入口。",
 "CHANGELOG.md":"保留历史版本并记录本轮变更。",
 "docs/MODEL_FORMULAS_AND_PRIORS.md":"新旧公式、正规化、参数量纲与采样设置。",
 "tests/test_math.py":"适配新 P0、K 形式、HAY 高精度极限及稳定似然检验。",
 "tests/test_calibration.py":"新增方向、先验身份、诱导 B、解析证据和 σ 边缘化检验。",
 "tools/verify_ms_smc.py":"校验 PLS 原 B 的额外粒子和后验统计。",
 "tools/validate_evidence.py":"合成 PLS 以 K 表示位移幅值。",
 "tools/prior_predictive.py":"配对全库先验预测图与逐案例指标。",
 "tools/ridge_reference.py":"用规范化的校准先验及 LogUniform σ 做独立脊线求积。",
 "tools/importance_reference.py":"对 LOG 与非对称 MLOG 做配权的独立 Sobol 积分。",
 "tools/noise_integral.py":"独立验证用 LogUniform σ 边缘化。",
 "tools/hay_diagnostics.py":"HAY 分群联合后验、派生组合量和失稳时间剖面。",
 "tools/compare_calibration.py":"匹配原 P0 归档与新运行并生成比较数据。",
 "tools/build_prior_comparison.mjs":"可复算的新旧证据、预测与后验工作簿。",
 "tools/check_release.py":"实际旧身份、正式 Excel 刷新与错配拒绝。",
 "tools/check_workbook.py":"验收对照工作簿公式、缓存和数据完整性。",
 "tools/finalize_v22_trial.py":"修复后的 New Vaal 报告发布重试，保留原始收据和粒子。",
 "tools/hay_reference_rqmc.py":"以扰动 Sobol 对 HAY 脊线求积进行交叉校核。",
 "tools/write_reports.py":"由验收数据生成最终验证及专项报告。",
 "tools/source_audit.py":"源码哈希及差异审计。",
 "tools/build_release.py":"可复核的完整发行 ZIP 构建及成员校验。",
 "docs/CHANGELOG.md":"增加 V2.2 条目并保留旧版本记录。",
 "FINAL_TEST_REPORT.md":"实际测试验收、命令、误差及限制。",
 "PRIOR_CALIBRATION_REPORT.md":"新旧 P0 的全库和正式对照。",
 "HAY_IDENTIFIABILITY_REPORT.md":"实测剖面与后验联合分布。",
}
def digest(f):
    return sha256(f.read_bytes()).hexdigest()
for name,value in manifest.items():
    assert digest(old/name)==value,name
paths=set(manifest)
for pattern in ("src/**/*.py","tests/**/*.py","tools/*.py","tools/*.mjs","config/*.yaml","*.md"):
    paths.update(f.as_posix() for f in root.glob(pattern) if f.is_file())
all_hashes={}
text=["# V2.1 至 V2.2 源码审计","",
      f"按修改前的 [SHA256 清单](V2_1_SHA256.json) 逐一核验原 V2.1 的 {len(manifest)} 个发布文件，全部匹配。"
      "新文件哈希见 [V2.2 清单](V2_2_SHA256.json)，文本差异见 [统一差异](V2_1_TO_V2_2.diff)。",
      "数据副本、验证结果和编译缓存独立。","",
      "| 文件 | 类型 | 旧 / 新 SHA256 前 12 位 | 变更原因 |","|---|---|---|---|"]
diff=[]
for rel in sorted(paths):
    now=root/rel
    before=manifest.get(rel)
    after=digest(now) if now.is_file() else None
    if after is not None: all_hashes[rel]=after
    if before==after: continue
    reason=reasons.get(rel,"仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。")
    state="修改" if before and after else "新增" if after else "移除"
    text.append(f"| {rel} | {state} | {(before or '—')[:12]} / {(after or '—')[:12]} | {reason} |")
    if rel.endswith((".py",".yaml",".mjs")):
        a=(old/rel).read_text(encoding="utf-8-sig").splitlines() if before else []
        b=now.read_text(encoding="utf-8-sig").splitlines() if after else []
        diff.extend(unified_diff(a,b,"a/"+rel if before else "/dev/null","b/"+rel if after else "/dev/null",lineterm=""))
Path("docs/V2_2_SHA256.json").write_text(json.dumps(all_hashes,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
Path("docs/V2_1_TO_V2_2.diff").write_text("\n".join(diff)+"\n",encoding="utf8")
Path("docs/CHANGE_AUDIT.md").write_text("\n".join(text)+"\n",encoding="utf8")
print(f"All {len(manifest)} original files matched. {len(all_hashes)} V2.2 release files recorded.")
