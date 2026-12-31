# ACP Phase 2A：Stage 1 深度相机输入栈与 RWIS 受控 2×2 对照

[新会话交接](HANDOFF.md) · [Phase 2A 报告](docs/phase2a_report.md) · 2026-12-31 已完成并通过独立数据终审（`T4-Review-D`, Codex `gpt-6.3-astra` `medium`: `PASS_WITH_NOTES`）与独立科研审查（`T4-Sci-E`, Opus 5.5 `medium`: 归档 `REVISE_REPORT → GO`, Phase 2B `GO_WITH_GUARDRAILS`）。当前状态 **COMPLETED**，GPU 空闲，等待外部总控决定下一阶段与推送。

最近检查点　2026-12-31T14:06:00+08:00

状态　COMPLETED

已完成　['Phase 0–1C 历史归档（Phase 1C 02ac70d 已验证只读未动）', 'Phase 2A Orca Run run_db653094ed4f 初始化与独立账本/隔离目录建立', 'T1-C 静态深度架构审计（G1–G11：PLAY/disable_randomization 不关 depth_noise、depth_enc 仅收去噪 L1 梯度无策略/WM 梯度、bf16/fp32 不对称、silent latent_dec 跳过、裁剪 FOV 49.59x79.88）与 Phase 1B 锁', 'T1-B 六大工程对等支柱 PASS（架构/轴向几何/重置隔离与回放重构/clean_f0/1024 冒烟续训与 M2/CPU 预检 5/5）及 2048 环境 OOM 实测（cgp=True/False 均于 iter 6 Warp 图启动 OOM，峰值 24,069 MiB）', 'T1-Review-C 独立工程复核（CONDITIONAL_GO，0 P0，4 项 P1 全修）与 T2-C-Height1024-Prep + T2-Height-Review-C（GO，0 P0/P1）锁定 Matched-1024 完整 2×2 协议', 'T2 四臂正式训练与评估（B42-D, B42-H1024, A42-D, A42-H1024 各 0→2000→4000 轮 + 12×8/12×32 robust 评 + 离线 M2 + 两深度臂独立 clean_f0，0 未完成、0 NaN/Inf、RWIS 精确 50/50 无回退）', 'T3-B-Probes & T3-B-H1024-Probes 固定权重匹配 F0 探针（B42-D Family A OOD 深度消融 4 组 + B42-D Family B 物理地形 ±3/6cm 首轮一致 5 组 + B42-H1024 Family B 物理地形 ±3/6cm 5 组；815 地形 CPU 全检 ok=true）', 'T3-C-Analysis 四臂 matched-1024 2×2 统计、姿态分解、M1/M2/RWIS、2048→1024 语境、clean_f0 与 fig1–fig7 200 DPI 图表目检', 'T3-C-Videos 10 段含 20×30 头部深度画中画 F0 对比视频与 10 张关键帧拼图 CPU 渲染与全量零错误解码', 'T3-C-PreAudit（PASS_WITH_NOTES）、T4-Review-D（Codex gpt-6.3-astra medium, PASS_WITH_NOTES, 0 P0）与 T4-Sci-E（Opus 5.5 medium, 归档 REVISE_REPORT→GO, Phase 2B GO_WITH_GUARDRAILS）独立审查', 'Phase 2A 中文总报告 docs/phase2a_report.md 吸纳全部 P1/W1–W15 修订、状态原子更新与安全本地 Git 提交归档']

进行中　[]

待完成　[]

问题　['探索性非劣效（Depth − Height）双臂均 FAIL：B42-D − B42-H1024 Train-8 ΔP2=-5.08 pp（CI 下界 -10.94 pp 越界，6 动作去 831/846 -5.73 pp）且跨沟 621 单动作 -28.12 pp < -25 pp；A42-D − A42-H1024 为 -8.59 pp', 'Unseen-4 在 robust 下出现单种子负向 2×2 交互 -17.97 pp（[-26.56, -9.38]；-23 回合中 -18 来自 746，主由高程 RWIS 1→16/32 驱动；clean_f0 下深度 RWIS 未见差缩至 -2.34 pp）', '本阶段未对高程臂运行 clean_f0，故 B42-D clean_f0 − robust (+21.48 pp) 无法判定深度特有或拆离传感器噪声 vs 物理 DR', '1024 尺度 4000 轮下高动态阈值动作 831/45/829/852 四臂全 0/32（812/846 仅 0–3/32），本阶段结论实质上仅覆盖沟/慢跑/攀爬类动作', 'B42-D Family B 第 2 轮 dz=+6cm 遇欠费停机中断并覆盖了 4 组磁盘 CSV（已原子对账 11.62 s；报告严守完整一致的首轮汇总且不混用两轮指标）']

暂停原因　None

本轮 GPU 用量　Phase 2A 实验 GPU 51,521.35 秒（14.3115 卡时，70 条运行记录 diff=0.00 s，active_run=null）；Phase 2A 服务器租用挂钟自 2026-12-30 19:31:00+08:00 至 2026-12-31 13:44:04+08:00 计 65,584.19 秒（18.2178 小时，用户于 12-30 21:37 取消旧 20h 硬截断并完成续费）；项目累计实验 GPU 192,653.89 秒（53.5150 卡时，历史口径不等于平台余额）。

下一步　Phase 2A 已完成本地归档（未 push、未关机），交外部总控推送与决策。推荐 Phase 2B 按 T4-Sci-E 分层路线先执行 Tier 0 廉价纯评估/CPU 诊断（高程 clean_f0、因子化传感器 vs 物理 clean 消融、eval_seed=43、CPU ‖z(noisy)-z(clean)‖ 与 step-0 像素差），再决定是否开展 seed-43 完整 4 臂（含 A43-H1024）复验或深度编码器梯度干预。
