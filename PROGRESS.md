# ACP Phase 1C：RWIS 跨随机种子复验（seed 43）

[新会话交接](HANDOFF.md) · [Phase 1C 报告](docs/phase1c_report.md) · 2026-12-26 已完成并通过独立数据审计（`PASS_WITH_NOTES`）与独立科研审查（`GO with guardrails`）。当前状态 **COMPLETED**，等待用户明确批准是否启动 Phase 2 深度图对照。

最近检查点　2026-12-26T22:58:00+08:00

状态　COMPLETED

已完成　['Phase 0–1A 历史归档', 'Phase 1B (seed 42) 4000 轮 A/B 对照与独立验收归档（P1 +0.1666, P2 +23.05 pp）', 'Phase 1C Orca Run run_85483f5e9645 初始化与独立账本/隔离目录建立', 'T1-B seed=43 hook/脚本适配、A/B 及 seed42-vs-43 配置差异核验、CPU 5/5 预检与无损 metadata.yaml 缓存 GPU 一致性测试（因 MuJoCo Warp step-0 ULP 非确定性，默认关闭评估/M2 缓存保持与 Phase 1B 协议一致）', 'T1-C Phase 1B 完整性核验、历史 solver iterations limit reached 专项审计（LOW_INSTABILITY_RISK_KNOWN_SOLVER_CAP）及跨种子分析/视频管线 CPU 自测', 'T1-Review-C 独立代码 diff 审查（GO，0 P0/P1）', 'T2 Arm A 基线（seed 43, α=0.0）0→2000→4000 轮训练、12×8 与 12×32 评估及离线 M2（P1=0.5333, P2=0.3398, strict=0.3086）', 'T3 Arm B RWIS（seed 43, α=0.5）0→2000→4000 轮训练、精确 50/50 采样与 bin-0 核验、12×8 与 12×32 评估及离线 M2（P1=0.5862, P2=0.3984, strict=0.3438）', 'T4-C-Analysis 四组跨种子（A42/B42/A43/B43）统计、M1/M2 机制、812/831/846 姿态质量分解与 6 张 200 DPI 图表目检', 'T4-C-Videos 8 段三画面 MP4 对比视频与 8 张关键帧拼图渲染及全量解码核验', 'T4-Review-C 独立数据/账本/哈希/视频/报告一致性审计（PASS_WITH_NOTES，9/9 类通过，0 阻塞项）', 'T4-Sci-E 独立 MBRL 科研审查（Opus 5.5 Medium，GO with guardrails）', 'Phase 1C 中文报告 docs/phase1c_report.md 修订、状态原子更新与 Git 提交归档']

进行中　[]

待完成　[]

问题　['seed 43 提升幅度较 seed 42 显著收窄（ΔP2 +5.86 pp vs +23.05 pp；按选项 B ΔP1=+0.0529 临界过线）', '高动态阈值动作存在显著跨种子分岔：B43 跳箱 831 为 0/32（全死于第 42–51 帧），翻越 846 仅 2/32', 'Unseen-4 进度在 seed 43 上下降 -0.0544（固定权重 CI 排除 0，746 P1 -0.155、829 两种子均降）', '846 翻越非严格成功手部偏差大（maxdev 中位 0.542–0.727 m），可能为不同撑手策略而非无害摆臂']

暂停原因　None

本轮 GPU 用量　Phase 1C 实际 GPU 25,151.89 秒（6.9866 卡时，较 Phase 1B 少用 0.8558 卡时）；阶段服务器租用挂钟时长约 9.7 小时（自 13:17:17 起；容器开机自 12:26:20 起约 10.5 小时）；项目累计实验 GPU 141,132.54 秒（39.2035 卡时，历史口径不等于平台余额）。

下一步　Phase 1C 已停机归档，等待用户明确批准是否冻结 ReturnBins + RWIS (α=0.5) 作为 Stage 1 基线并启动 Phase 2 深度图 Tracker 受控对照（遵循 T4-Sci-E 非劣效与动作质量护栏）。
