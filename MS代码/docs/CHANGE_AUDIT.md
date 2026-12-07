# V2.1 至 V2.2 源码审计

按修改前的 [SHA256 清单](V2_1_SHA256.json) 逐一核验原 V2.1 的 158 个发布文件，全部匹配。新文件哈希见 [V2.2 清单](V2_2_SHA256.json)，文本差异见 [统一差异](V2_1_TO_V2_2.diff)。
数据副本、验证结果和编译缓存独立。

| 文件 | 类型 | 旧 / 新 SHA256 前 12 位 | 变更原因 |
|---|---|---|---|
| CHANGELOG.md | 修改 | d0881c07a6d0 / 44d09121b4bb | 保留历史版本并记录本轮变更。 |
| FINAL_TEST_REPORT.md | 修改 | 595952231bae / e896d7e23ae9 | 实际测试验收、命令、误差及限制。 |
| HAY_IDENTIFIABILITY_REPORT.md | 新增 | — / 143805719c34 | 实测剖面与后验联合分布。 |
| PRIOR_CALIBRATION_REPORT.md | 新增 | — / bd5ccc5a30d8 | 新旧 P0 的全库和正式对照。 |
| README.md | 修改 | b29181814c41 / 44ace5f1a2d8 | 更新安装、运行、输出和验收入口。 |
| config/production.yaml | 修改 | a9942dd92d70 / 440aac57a181 | 采用唯一校准先验和正式输出根目录。 |
| config/production_uniform.yaml | 移除 | cbdca162c4a3 / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| config/smoke.yaml | 修改 | c76a02eae8c3 / 5cb5b052fa75 | 采用相同先验和隔离的快速测试根目录。 |
| config/smoke_uniform.yaml | 移除 | 8cd8e9d32a68 / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| docs/CHANGELOG.md | 修改 | e795c8da4bb7 / f11441245636 | 增加 V2.2 条目并保留旧版本记录。 |
| docs/CHANGE_AUDIT.md | 修改 | c287d8695d39 / 160b3d7ff673 | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| docs/MODEL_FORMULAS_AND_PRIORS.md | 修改 | b1eb050667ae / 0ddb3ff3b55e | 新旧公式、正规化、参数量纲与采样设置。 |
| docs/V2_0_TO_V2_1.diff | 移除 | 244d760def7a / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| run_batch_xlsx.py | 修改 | ab5ab8b78457 / d4a4edceb773 | 更新正式 Excel 架构身份。 |
| src/case_data.py | 修改 | e39cc812f719 / 222eab5351fc | 在观测与审计中记录整条曲线的符号调整。 |
| src/evidence.py | 修改 | 2863d94b20c5 / 39aaffa0855c | 更新证据架构，在正式验收中逐粒子核查 PLS 派生 B。 |
| src/models.py | 修改 | c6a3bf70d395 / d90312218311 | PLS 按 K 稳定预测并逐粒子恢复 B。HAY 使用等价对数计算。 |
| src/priors.py | 修改 | f1a900599d68 / b634772b6eb8 | 锁定唯一校准 P0 模板，更新先验范围、MLOG 非对称约束及 PLS-K 身份。 |
| src/pymc_backend/model_predictions.py | 修改 | 2bf43ec794da / 4a47bf3e1d40 | 同步 PyTensor 的 PLS K 及 HAY 稳定表达式。 |
| src/pymc_backend/smc.py | 修改 | 57c738547040 / d728e48ae5cb | PLS 等权后验归档附加逐粒子派生 B，采样调用保持原配置。 |
| src/pymc_backend/smc_settings.py | 修改 | afa18e84d846 / 57f4c1574242 | 更新推断版本身份。 |
| src/report.py | 修改 | 3df01f95a4ea / 7377ac00fa8d | V2.2 标识、PLS 派生角色和逐粒子边际统计。 |
| src/time_definition.py | 修改 | 2b68ba6cf007 / 153fbb19e70f | 按净位移统一符号，保留局部波动和零净位移标志。 |
| tests/test_calibration.py | 新增 | — / 1128489421d3 | 新增方向、先验身份、诱导 B、解析证据和 σ 边缘化检验。 |
| tests/test_math.py | 修改 | c07f8e741bc4 / 8c77e8849381 | 适配新 P0、K 形式、HAY 高精度极限及稳定似然检验。 |
| tests/test_p3.py | 移除 | 0ffe30783026 / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/build_prior_comparison.mjs | 新增 | — / bdb1871842bb | 可复算的新旧证据、预测与后验工作簿。 |
| tools/build_prior_workbook.mjs | 移除 | 49149eb4a062 / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/build_release.py | 新增 | — / d301df7b5df9 | 可复核的完整发行 ZIP 构建及成员校验。 |
| tools/check_prior_excel.py | 移除 | 5386bcdc9d1a / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/check_prior_resume.py | 移除 | 0ebf865756fd / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/check_release.py | 新增 | — / b0109d9743b4 | 实际旧身份、正式 Excel 刷新与错配拒绝。 |
| tools/check_workbook.py | 新增 | — / dd54f2b74a54 | 验收对照工作簿公式、缓存和数据完整性。 |
| tools/compare_calibration.py | 新增 | — / ea1231ce63c8 | 匹配原 P0 归档与新运行并生成比较数据。 |
| tools/compare_priors.py | 移除 | d64fc4315dec / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/finalize_v22_trial.py | 新增 | — / 618aa7b8fccb | 修复后的 New Vaal 报告发布重试，保留原始收据和粒子。 |
| tools/hay_diagnostics.py | 新增 | — / fe58d026945f | HAY 分群联合后验、派生组合量和失稳时间剖面。 |
| tools/hay_reference_rqmc.py | 新增 | — / 1f5c2a95bcbc | 以扰动 Sobol 对 HAY 脊线求积进行交叉校核。 |
| tools/importance_reference.py | 新增 | — / 38baa29f2483 | 对 LOG 与非对称 MLOG 做配权的独立 Sobol 积分。 |
| tools/noise_integral.py | 新增 | — / 1ca3e276d2ae | 独立验证用 LogUniform σ 边缘化。 |
| tools/p3_hay_rqmc.py | 移除 | 3653372526ef / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/p3_importance_reference.py | 移除 | 3e690e9de84b / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/p3_ridge_reference.py | 移除 | 162922c7a05b / — | 仅在新副本中移除旧版本报告、P3 入口或旧先验专用的对照/积分工具。 |
| tools/prior_predictive.py | 新增 | — / 35888b3359b5 | 配对全库先验预测图与逐案例指标。 |
| tools/ridge_reference.py | 新增 | — / 3e8d52356ceb | 用规范化的校准先验及 LogUniform σ 做独立脊线求积。 |
| tools/source_audit.py | 新增 | — / 5e4123345e0f | 源码哈希及差异审计。 |
| tools/validate_evidence.py | 修改 | f860c12e47a3 / cae85053db62 | 合成 PLS 以 K 表示位移幅值。 |
| tools/verify_ms_smc.py | 修改 | 7a679bfa8cbf / bc0a2ac30d29 | 校验 PLS 原 B 的额外粒子和后验统计。 |
| tools/write_reports.py | 新增 | — / 030e02c9f955 | 由验收数据生成最终验证及专项报告。 |
