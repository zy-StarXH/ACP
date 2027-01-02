# ACP Phase 3B：I-R 训练期高程辅助监督单一匹配干预验证（`D'42 / D'43`）与安全否决裁决

[新会话交接](HANDOFF.md) · [Phase 3B 报告](docs/phase3b_report.md) · [Phase 3A 报告](docs/phase3a_report.md) · [Phase 2B 报告](docs/phase2b_report.md) · 2027-01-02 已完成全部 T0–T5 阶段并通过独立双终审：`T5-Audit-D`（Codex `gpt-6.3-astra` `medium`: 0 P0，确认 Rank 3 `SAFETY_VETO_NO_GO`，4 P1+2 P2 全修）与 `T5-Sci-E`（Antigravity `claude-opus-5-5` `medium`: `REVISE_REPORT → 归档 GO`，2 P0+9 P1+12 W 全修）。当前状态 **COMPLETED**，GPU 空闲，未启动 `seed=44` 或任何下一阶段实验，等待外部总控验收与决策。

最近检查点　2027-01-02T12:58:00+08:00

状态　COMPLETED

已完成　['Phase 0–3A 历史归档（基线 443b941f732a410d452961f48f37e07f6d9ab7ec 及 Phase 3A 账本 b857260d... 只读未动，mjlab ffdc192 干净）', 'Phase 3B T0 冻结锁复核、InstinctMJ 仅 2 处 opt-in 极小改动（config.py 0f2243fe... / runner.py 9e7d635d...：HeightScanAuxHead 64->128->63, 16,447 参数，opt_wm + sidecar，CUDA Graph 捕获外计算 1 步前瞻 s1 9x7 高程目标，推理 Actor 严格保持 469-d）、4 套纯 CPU 单测（139 项测试定义）与 Role D 5 轮独立代码审计 GO_SMOKE', 'Phase 3B T1 GPU 冒烟套件：经 v2-v4 拦截修复与审计（GO_SMOKE_V3/V4/V5）后，v5 全部 7/7 门禁 PASS（含 Check 1 controlled_parity_pass_with_repeated_raw_physics_split、15 轮 WM-only、推理零调用、ExactHeightScanner 0.0m 误差、7 步图一致性 max_abs<=7.004e-7、iter-0/128-env/seed-42 Check 4 机制探针与独立进程 15->16 续训）', 'Phase 3B T2 双训练种子串行匹配正式训练：D′42 (arm_dp42_d) 与 D′43 (arm_dp43_d) 严格匹配 0->2000 -> eval_2000 (12x8 仅日志) -> 同臂续训 2000->4000，4 组权重（6,413,365 B）及 sidecar（87,283,772-87,283,964 B）登记于 frozen_checkpoints_p3b.json，0 告警、bins_exact_match=true (7,973 bins)', 'Phase 3B T3 全部 10 组正式 12x32 评估（每种子 robust es42/43/44 + physics_only_clean es42 + clean_f0 es42，共 3,840 回合，0 未完成，全部不变量及 clean xi 还原通过，同变体 s0_states.npz 逐字节一致）', 'Phase 3B T4 纯 CPU 独立统计裁决、5 张 200 DPI 目视核验图表（fig1-fig5）与 14 项无自哈希清册（2306f18f...）：Gate G1 裁决 SAFETY_VETO_NO_GO（Rank 3，S_CF0_42 失败）', 'Phase 3B T5 独立双终审：T5-Audit-D（Codex gpt-6.3-astra medium, 0 P0, 独立复算全量 34 份 CSV/权重/账本/清册确认 Rank 3 SAFETY_VETO_NO_GO, 4 P1+2 P2 全修）与 T5-Sci-E（Antigravity claude-opus-5-5 medium, REVISE_REPORT->归档 GO, 2 P0+9 P1+12 W 全修）', 'Phase 3B 中文终稿报告 docs/phase3b_report.md（0ad7fc2c...）、共享状态原子更新与安全本地 Git 提交归档（未 push、未关机、未启 seed=44）']

进行中　[]

待完成　[]

问题　['Gate G1 预注册裁决为 SAFETY_VETO_NO_GO（Rank 3，仅由 S_CF0_42 触发：D′42 clean_f0 es42 Train-6 84/192 vs B42-D 123/192，-20.3125 pp < -5.0 pp，由 c310 -32/32 与 c62 -7/32 构成）；反事实地即便无安全否决，双种子均未达 C_621 >= +12/96（+7/96, +8/96）且 D′42 Train-6 robust 为 -9/576 (-1.5625 pp) vs D′43 +43/576 (+7.4653 pp)，亦至多为 Rank 6 INCONCLUSIVE_STOP；seed=44 不具备资格', '描述性 NI 核查（D′ - H1024，n_train_seeds=2，在 SAFETY_VETO_NO_GO 下无决策效力）虽在 3 评估种子均值点估计通过（-1.56 / -0.87 pp），但种子 42 过关在 I-R 前即已由 B42-D 满足、D′42 es44 c62 = -31.25 pp 败于单切片，且 Unseen-4 上 H1024 仍双种子领先', '机制未唯一判别：iter-0/128-env/seed-42 未训练探针显示辅助编码器梯度为重建项 99.7x 且训练末 wm/recon 抬升 +0.0083/+0.0072（与 H1 相容但跨种子对称），而 T1 Check 1 表明同配置重跑在第 0 步原始物理子步即分叉（H2 重跑方差不可排除）；H3 须在训练后 model_4000 上对照检验', '审计保留披露（不影响耗时与 s0 校验）：budget_ledger.json 前 32 条冒烟子项 start_iso 误写为结束时刻，12 份 eval_run_record.json 中 s0_states_npz_sha256 为 null（以实测及 capture_meta/output_validation 为准），原记录保留未篡改']

暂停原因　None

本轮 GPU 用量　Phase 3B 实验 GPU 27,359.24 秒（7.5998 卡时 < 9.0 h Stage 3-1 规划线：T1 冒烟 v2-v5 共 32 条 1.5877 h + T2 双种子续训 4 条 3.9869 h + T2 中点评估 2 条 0.3258 h + T3 10 组正式评估 1.6994 h，48 条记录 diff=0.000000 s，active_run=null）；Phase 3B 服务器租用挂钟自 2027-01-01T17:37:00+08:00 至末次记账刷新计 68,496.17 秒（19.0267 小时，与实验 GPU 严格分列）；项目累计实验 GPU 300,040.89 秒（83.3447 卡时）。

下一步　Phase 3B 已完成安全本地归档（未 push、未关机、未启动 seed=44 或新训练），交外部总控与导师决策（距 1 月 16 日训练截止余 14 天，距 1 月 28 日最终交付余 26 天）。推荐方案 A（零新增训练 GPU，以完整 Phase 0-3B 证据链整合 1 月 28 日最终交付报告），可选经外部授权后辅以方案 A+（零训练既有权重梯度/线性探针/iter-4000 滚动误差诊断）；若未来另行立项新权重方案 B 须先经 A+ 测量并单独新立预注册与预算审批。
