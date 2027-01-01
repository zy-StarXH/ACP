# ACP Phase 3A：Group P 鲁棒性缺口因子拆解、Seed-43 因子化复验、3 评估种子基线与 Phase 3B 单一匹配干预预注册

[新会话交接](HANDOFF.md) · [Phase 3A 报告](docs/phase3a_report.md) · [Phase 2B 报告](docs/phase2b_report.md) · 2027-01-01 已完成全部纯评估门禁并通过独立双终审：`T5-Audit-D`（Codex `gpt-6.3-astra` `medium`: `PASS_WITH_NOTES`, 0 P0）与 `T5-Sci-E`（17:19 CST 授权全新独立 Codex `gpt-6.3-astra` `medium` 会话: 归档 `REVISE_REPORT → GO`, Phase 3B `GO_WITH_GUARDRAILS`）。当前状态 **COMPLETED**，GPU 空闲，等待外部总控推送与批准 Phase 3B。

最近检查点　2027-01-01T17:30:00+08:00

状态　COMPLETED

已完成　['Phase 0–2B 历史归档（Phase 2B ed9eee2fb32275de3b6794f25a0a712396a770cf 及 Phase 2B 账本 d5eaa355... 只读未动，InstinctMJ bfe11a7 / mjlab ffdc192 干净）', 'Phase 3A T0 零 GPU 诊断：C1 训练仿真动作噪声 1.403x-2.190x 评估 / imagine_action_noise=0、C2 逐动作 T1-b 归因（c621 占 B42-D 物理恢复 34.15% 非多数）、C3 纠偏 ParallelLayer 末层 nn.ELU(1.0) 证伪 dim-41 110x 坍缩（真实 emp/wm=1.019x，bf16 差 0.41%-0.44%）、C4 描述性 Δz 参照尺度（移出选型）', 'Phase 3A T0 预注册协议、8 冻结权重/28 基线锁定、4 路 Group P 正交拆分脚本、T0-Preflight-D Codex 3 轮审定 GO（0 P0/P1/P2，12/12 CPU 测试）与 7 组最小 GPU 冒烟 7/7 PASS（xi 逐位还原、es44 覆盖与 s0 配对实证）', 'Phase 3A T1 E1（seed=43 T1-b 4 组）、T2 E2（Group P 四路单因子消融 16 组）与 T3 E3（全部 8 冻结臂 robust eval_seed=44 8 组）：共 28 组正式 12x32 评估（10,752 回合，0 未完成，0 错误，35 条账本记录 diff=0.00 s，active_run=null）', 'Phase 3A T4 全量统计、7/7 分析单测、5 张 200 DPI 视觉核验图表（fig1-fig5）、18 项无自哈希清册与 Phase 3B I-R 工程可行性及预注册协议', 'Phase 3A T5 独立双终审：T5-Audit-D（Codex gpt-6.3-astra medium, PASS_WITH_NOTES, 0 P0, 3 P1+3 P2 全修）与 T5-Sci-E（17:19 CST 授权全新独立 Codex gpt-6.3-astra medium 会话, 归档 REVISE_REPORT->GO, Phase 3B GO_WITH_GUARDRAILS, 3 P0+4 P1+2 W 全修）', 'Phase 3A 中文总报告 docs/phase3a_report.md、共享状态原子更新与安全本地 Git 提交归档（未 push、未启 3B 训练）']

进行中　[]

待完成　[]

问题　['Gate G0-A 在 seed=43 上明确 FAIL：关闭 Group P 后 B43-D - B43-H1024 Train-8 由 -7.42 pp 扩至 -20.70 pp（2.79x），Train-6 由 -11.46 pp 扩至 -27.08 pp（2.36x），share_S = -13.64%', 'Gate G0-B 四项单因子全员 FAIL：no_action_noise（46.88%/6.25%，初态配对）、no_actuator_delay（46.88%/37.50%，初态配对）、no_reset_rand（12.50%/68.75%，通用增益、初态未配对）、no_physics_dr（15.62%/100.00%，通用增益、初态未配对）；缺口由 c621/c62/c812 多动作共担', '3 评估种子（es42/43/44，n_train_seeds=2）鲁棒基线呈训练种子分化：B42 Train-6 D-H = +0.00 pp（Train-8 -2.08 pp），B43 Train-6 = -8.33 pp（三次评估全负，均值未过 -6.0 pp NI 点估计，Train-8 -5.73 pp）；不构成联合 NI 通过', '盲性透明披露：G0 门禁算术与分支仅用 Train-8 与 c621，初版理由曾引用含未见动作 829/852 的 C4 混合指标，现已移出选型、独立仅凭训练动作与 depth_enc 架构论证 I-R', 'Phase 3B I-R 须先通过 15 轮 GPU 冒烟实证 CUDA Graph 捕获外计算 h_tgt、显存/吞吐与零推理输入增量后方可启动完整 2 种子续训']

暂停原因　None

本轮 GPU 用量　Phase 3A 实验 GPU 22,232.01 秒（6.1756 卡时：7 冒烟 1.5177 h + 28 正式评估 4.6579 h，35 条记录 diff=0.00 s，active_run=null）；Phase 3A 服务器租用挂钟自 2027-01-01T09:37:27+08:00 至 Block 3 结束计 24,745.81 秒（6.8738 小时，与实验 GPU 严格分列）；项目累计实验 GPU 272,681.65 秒（75.7449 卡时）。

下一步　Phase 3A 已完成安全本地归档（未 push、未关机、未启动 Phase 3B 训练），交外部总控验收与推送。推荐按 T5-Sci-E（GO_WITH_GUARDRAILS）在外部批准后启动单一匹配 Phase 3B I-R 干预：在 opt_wm 内新增训练期 9x7 tracker_height_scan 辅助头（捕获外计算无噪 s1 目标，SmoothL1 beta=0.1 / 0.25，weight=1.0，推理 Actor 严格保持 469-d），先过 CPU 单测 + 15 轮 GPU 冒烟，再训全新 D′42/D′43（匹配 0->2000->4000 续训 + 10 组终评，总计 5.5-8.5 GPU-h <= 9.0 GPU-h 上限，安全否决优先完备 G1 判定与双种子 < +2.0 pp 止步）。
