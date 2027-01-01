# ACP Phase 2B：鲁棒性因子化归因、Seed-43 全四臂 Matched-1024 跨种子复验与 Phase 3 门禁决策

[新会话交接](HANDOFF.md) · [Phase 2B 报告](docs/phase2b_report.md) · 2027-01-01 已完成并通过独立数据终审（`T4-Review-D`, Codex `gpt-6.3-astra` `medium`: `PASS_WITH_NOTES`, 0 P0）与独立科研审查（`T4-Sci-E`, Opus 5.5 `medium`: 归档 `REVISE_REPORT → GO`, Phase 3 `GO_WITH_GUARDRAILS`）。当前状态 **COMPLETED**，GPU 空闲，等待外部总控推送与批准 Phase 3。

最近检查点　2027-01-01T09:15:00+08:00

状态　COMPLETED

已完成　['Phase 0–2A 历史归档（Phase 2A d3cb8fb 及 34/34 关键文件与账本已验只读未动，InstinctMJ bfe11a7 / mjlab ffdc192 干净）', 'T0 预注册协议锁定（preregistered_protocol.md/.json）、Group S/P 逐位配置差分与 seed-43 对等核验、Phase 2A 丢失任务 task_de8a0157f972 形式对账与隔离 Pass-2 +6 cm 恢复（hit_z 误差 5.34e-7 m，0/480 未完成，独立目录不混 Pass-1）', 'T0 独立 CPU 代码门禁（T0-Rev-C-Gate 拦截并验证修复 P0-1 eval_seed 覆盖缺陷 -> GO）与 9 组 GPU 冒烟 PASS + 活体配对 2,710 帧采集', 'T1 冻结 seed-42 纯评估诊断：T1a 高程 clean_f0（A42/B42-H1024）、T1b 2x2 因子化 clean（B42-D 与 B42-H1024）、T1c 四臂 eval_seed=43 复评、T1d 活体配对 ||Δz||2/||z_std_wm||2（0.3239/0.3405，发现 dim 41 归一化坍缩）、T1e 12x16 因果探针（Suite A/C PASS，Suite B FIDELITY_FAILED 诚实排除）', 'T2 全新 seed=43 完整四臂 Matched-1024 训练与评估（B43-D, B43-H1024, A43-D, A43-H1024 各 0->2000->4000 轮严格续训 + 中点 12x8/M2 + 终轮 12x32 robust es42 主评 + clean_f0 es42 分列主评 + robust es43 次要评 + 终轮 M2；32 项全通过、0 未完成、0 NaN/Inf、RWIS 精确 3,500 / 1,792,000 / 1,792,000 / fallback=0）', 'T3 全量两种子统计分析、补充表、102 项产物清册、6 张 200 DPI 视觉核验图表（fig1–fig6）与 8 段含深度画中画 F0 对比视频（2.32 MiB，0 解码错误）', 'T4 独立双审：T4-Review-D（Codex gpt-6.3-astra medium, PASS_WITH_NOTES, 0 P0）与 T4-Sci-E（Opus 5.5 medium, 归档 REVISE_REPORT->GO, Phase 3 GO_WITH_GUARDRAILS）', 'Phase 2B 中文总报告 docs/phase2b_report.md 吸纳全部 D(P1-1..5, P2-1..2) 与 E(P0-1..3, P1-1..10, W1..W5) 修订、共享状态原子更新与安全本地 Git 提交归档']

进行中　[]

待完成　[]

问题　['前瞻性非劣效（Depth - Height）在主要 robust es42 下双种子均 FAIL：B43-D - B43-H1024 Train-8 -7.42 pp / Train-6 -11.46 pp / 最差 c62 -31.25 pp，双种子均值 Train-8 -6.25 pp / Train-6 -8.59 pp / 最差 c621 -25.00 pp（c621 在 4/4 独立训练对全落后 -18.75..-28.12 pp，但 clean_f0 全员 100%）；clean_f0 下 seed-43 缺口扩至 -26.56 pp（受 c310/c812 分岔驱动）', 'T1b 因子化表明 B42-D clean 增益由 Group P 主导（+16.02 pp, 74.55%）而非纯传感器去噪（+1.17 pp, 5.45%），编码器门禁 FAIL；但 Group P 捆绑 4 类机制且对前视相机非感知中性，且仅在 seed=42 验证', 'Unseen-4 负向交互在 seed-43 未复现（NOT_REPLICATED：robust es42 交互 -1.56 pp / D-RWIS -1.56 pp；es43 0.00 pp；clean_f0 交互 -14.84 pp 由高程 +13.28 pp 驱动），但受深度 Unseen-4 低地板限制统计功效低，决策封闭（维持 RWIS alpha=0.5 共享默认）、科学未决', 'T1e Suite B（B42-D Design B 纯视觉障碍偏移）保真失败（846/852 s0 偏移、height_scanner 泄漏 5.84 m、Flat-5 动作偏移 0.545），已诚实排除，尚无认证的深度纯视觉探针', '1024 尺度 4000 轮下 831/45/829/852 在 es42 两条件全 0/32（仅 B43-D robust es43 c45 出现 1/32 非严格成功），M1 831@f65 全员 0/32；n=2 训练种子不足以作跨种子显著证明']

暂停原因　None

本轮 GPU 用量　Phase 2B 实验 GPU 57,795.75 秒（16.0544 卡时，69 条运行记录含 T1-e 首试 8 条诚实保留错误记录 8.03 s，diff=0.00 s，active_run=null）；Phase 2B 服务器租用挂钟自 2026-12-31 15:12:00+08:00 至 2027-01-01 08:28:37+08:00 计 62,197.86 秒（17.2772 小时，用户已取消租期硬上限，与实验 GPU 严格分列）；项目累计实验 GPU 250,449.64 秒（69.5693 卡时）。

下一步　Phase 2B 已完成安全本地归档（未 push、未关机、未启动 Phase 3），交外部总控验收与推送。推荐按 T4-Sci-E（GO_WITH_GUARDRAILS）推进面向 1 月 28 日目标的门禁化 Phase 3：先执行零 GPU 的 Stage 3-C 配置与逐动作分解核查，再执行约 5.5 卡时 Stage 3-0 预注册纯评估门禁（seed-43 T1-b 复验 + Group P 4 项单子因子消融 + es44 第 3 评估种子），按门禁 G0 仅选一项匹配 2 种子训练干预（I-A / I-D / I-R，GPU 硬截止 1 月 16 日）并维持 RWIS alpha=0.5 共享默认。
