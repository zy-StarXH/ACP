# ACP Phase 3C：冻结检查点零训练机制诊断与下一步科研路线决策

[新会话交接](HANDOFF.md) · [Phase 3C 报告](docs/phase3c_report.md) · [Phase 3B 报告](docs/phase3b_report.md) · [Phase 3A 报告](docs/phase3a_report.md) · 2027-01-02 已完成全部 T0–T4 阶段并通过独立双终审：`T4-Audit-D`（Codex `gpt-6.3-astra` `medium`, `task_027964999663` / `ctx_34ff5ba5412d`: 0 P0，独立复算全部 27 行裁决/16 份权重/13 条账本/41 项清册确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`，5 P1 + 4 P2 全修）与 `T4-Sci-E`（Antigravity `claude-opus-5-5` 触限后依互备政策启用的全新独立 Codex `gpt-6.3-astra` `medium` 会话, `task_194531580386` / `ctx_f832607cd934`: 0 P0，确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE` 获科学支持，6 P1 + 5 W 全修）。当前状态 **COMPLETED**，GPU 空闲，未启动新训练或 `seed=44`，交外部总控与导师决策。

最近检查点　2027-01-02T15:45:00+08:00

状态　COMPLETED

已完成　['Phase 0–3B 历史归档（起始归档锁 c78af130b1446966e5a1039edf7f65116cef4d03 叠加于 Phase 3B 报告提交 4e575a57… 之上，InstinctMJ bfe11a7 + 既有 2 处 opt-in diff 零新增修改，mjlab ffdc192 干净，Phase 3B 账本 46cc43a5… 只读未动）', 'Phase 3C T0 冻结锁（16 份诊断检查点 + 2 组 H1024 参考）、预注册协议 v1_2（核实 depth_enc 为前馈 AcpDepthEncoderConv2dCfg 178,032 参数 + 精确 ELU、0 GRU/RNN、skip=5 / offsets=[35..0]）、Role D 3 轮独立 GPU 前预审 GO_GPU（闭环 1 P0 + 6 P1 + 2 P2，批准 verified-lossless 缓存）及 61 项参数化纯 CPU 单元测试', 'Phase 3C T1-T2 串行零训练 GPU 冻结快照采集（4 组对称 Train-8 池 + 1 组重复对照证实原生仿真非逐位确定 max_abs_diff=611.872）与 8 组冻结检查点诊断（全张量/xi/opt_wm 零变更 max_abs_diff=0.0，16 份权重 SHA-256 不变，469-d Actor 推理零调用 aux head，0 NaN/Inf）', 'Phase 3C T2 离线纯 CPU 公共线性/岭回归几何探针（0 回合重叠，4047/4053 去重样本，heldout 总体 -24.72%/-23.40%、边缘 -9.18%/-6.31%，8 折 LOCO -27.79%/-25.67%）、成对 k=1..8 世界模型有效性（W1 recon_l1 双池一致恶化 +22.26%/+24.66%，W2/W3/latent_loss 跨池反转）与 30 份归档 capture.npz 失败回合解剖（c310/c62/c621/c812）', 'Phase 3C T3 严格 v1_2 预注册裁决（STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE：C1=FAIL [D′42@4000 R_raw=4.9134x < 5.0x], C2=PASS [W1], C3=PASS；反事实权重 0.2 仅作诊断）、5 张 200 DPI 目视核验图表与 41 项无自哈希清册（5c09118f…53fc1）', 'Phase 3C T4 独立双终审：T4-Audit-D（Codex gpt-6.3-astra medium, 0 P0, 5 P1+4 P2 全修）与 T4-Sci-E（互备全新独立 Codex gpt-6.3-astra medium, 0 P0, 6 P1+5 W 全修），终稿 docs/phase3c_report.md（a94ec039…29d337）、纯文本源码备份 configs/phase3c/ 与安全本地 Git 提交归档（未 push、未关机、未启新训练）']

进行中　[]

待完成　[]

问题　['正式预注册裁决为 STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE（C1=FAIL：D′42@4000 合并中位 R_raw=4.9134x 低于锁定 5.0x 门槛 -0.0866x，尽管 R_adam_precond 5.074x-5.785x 与 Conv 9.55x-9.93x 持续存在；绝不事后放宽阈值）', '机制发现：离线岭回归探针确认 D′ 线性几何解码观测降误 -23.4% 至 -24.7%（LOCO -25.7% 至 -27.8%，所有视图触及 alpha*=1000 上界），但仅 W1 recon_l1 在双池一致恶化（+22.3%/+24.7%），W2/W3/pelvis_pos/latent_loss 均在 from_B 与 from_Dp 两池间反转，且闭环增益仍跨种子分裂、Unseen-4 落后 H1024（强支持 H3 并与中等 H1 并存；n_train_seeds=2 无法识别 H2 重跑方差）', '14:01 CST 宿主机 /usr/bin/nvidia-smi 曾短暂因缺 nvsmi_wrapper.py 报错，未改宿主机文件并实现了 PyTorch CUDA 显存回退字段；至 14:47:48 CST 实际执行 GPU 任务时 nvidia-smi 已恢复（13/13 available）']

暂停原因　None

本轮 GPU 用量　Phase 3C 实验 GPU 1,823.83 秒（0.5066 卡时：5 组快照采集 740.72 s + 8 组冻结诊断 1,083.10 s，13 条记录 sum_diff_s=0.000000 s，active_run=null）；Phase 3C 服务器租用挂钟自 2027-01-02T13:13:16+08:00 至末次账本写入计 7,576.52 秒（2.1046 小时，与实验 GPU 严格分列）；项目累计实验 GPU 301,864.72 秒（83.8513 卡时）。

下一步　Phase 3C 已完成安全本地归档（未 push、未关机、未启动任何新训练或 seed=44），交外部总控与导师决策（规划输入：1 月 16 日训练截止 / 1 月 28 日最终交付）。推荐默认路线 1（0 GPU-h，停止 I-R 权重调参，基于 Phase 0-3C 完整可复查证据链整合 1 月 28 日最终交付报告与可视化/视频演示包）；可选路线 2（0.5-1.5 GPU-h 冻结权重演示补强，须外部批准）；不推荐路线 3（6.0-6.5 GPU-h 新权重训练，须另行预注册与审批）。
