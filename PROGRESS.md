# Phase 1A 基线恢复与失败定位

[新会话交接](HANDOFF.md) · [Phase 1A 报告](docs/phase1a_report.md) · 2026-12-25 已完成并验收。当前状态 **COMPLETED**，等待用户明确批准 Phase 1B 小规模基线对照训练（`ReturnBins` vs `ReturnBins + RWIS`）。

最近检查点　2026-12-25T19:25:00+08:00

状态　COMPLETED

已完成　['Phase 0 环境/数据/兼容补丁验收', 'Phase 1 H0 30000轮训练与全量/固定集评估（11.95%/16.59%）', 'Phase 1 诊断与 A831 单动作 3000 轮实验（3/8成功、2/8严格成功）', 'Phase 1A 接管核验、Orca Run run_74ce405d4e08 创建与最新 Agent 规范更新', 'T1_B 隔离 F0/F65 诊断入口实现与 14/14 CPU 预检', 'T2 源码与上游差异矩阵（原论文 vs 171e83c vs bfe11a7）及 paper/robust 终止项审计', 'T1_C 863 动作全量清册与 F0/F65 分析渲染管线自检', 'D(Codex) GPU 前独立预审（CONDITIONAL-GO）与 T2 paper 细节勘误', 'T1 F0 GPU 一致性校验（228.643s，初态/RNG 逐位一致，3/8成 2/8严）', 'T1 F65 中途起步 GPU 诊断（225.618s，8/8存活成功 5/8严格，validation ok=true）', 'T1_C F0 vs F65 全量轨迹、第65帧误差鸿沟图表与同视角关键帧渲染', 'T1_D 独立 MuJoCo FK 复算与 F65 初态/扰动完整性验收（PASS）', 'T2 预锁3动作(636/829/831)冻结权重 paper 模式补充诊断（470.233s，暴露 runner.py:1690 xi Bug；H0 829/831仍0/8，A831 831升至8/8）', 'T3 8训+4未见动作集审计、原生 CSI 源码核查与 Opus 5.5 Medium 独立科研审查（确定改用 RWIS 替代倒序 CSI）', 'Phase 1A 最终中文报告（docs/phase1a_report.md）与项目状态原子归档']

进行中　[]

待完成　[]

问题　[]

暂停原因　None

本轮 GPU 用量　924.495 / 3600.0 秒（0.257 / 1.0 卡时）；项目累计 87,748.018 / 129,600 秒（24.374 / 36.0 卡时），余 11.626 卡时。

下一步　Phase 1A 已收尾停机，等待用户批准启动 Phase 1B（8 动作小规模基线对照：ReturnBins vs ReturnBins+RWIS，约 6.3 卡时，在现有 11.626 卡时余量内）。
