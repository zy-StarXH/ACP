# ACP 新会话交接

**截至 2026-12-25 19:25（北京时间），Phase 1A 基线恢复与失败定位（T1/T2/T3）已完成验收并归档，当前状态 `COMPLETED`，等待用户明确批准启动 Phase 1B 训练。** 本轮 1.0 卡时诊断授权已结束，禁止在新会话未经用户批准前启动训练或额外 GPU 评估。

## Phase 1A 核心结论与证据

详见总报告 [docs/phase1a_report.md](docs/phase1a_report.md)，所有原始证据隔离在 `artifacts/phase1a/`：

1. **T1 跳箱失败定位（A831_3000 冻结权重，原生 `robust` 8 回合）**：
   - **F0（第 0 帧起）**：历史与本次复跑均为 **3/8（37.5%）存活/成功、2/8（25.0%）严格成功**（初态/RNG/`t=0` 控制逐位一致，首步后 MuJoCo-Warp 浮点微差 `1.22e-6`）。
   - **F65（第 65 帧箱顶起步）**：**8/8（100%）存活/成功、5/8（62.5%）严格成功**（`output_validation ok=true`，7/8 含完整重置噪声，3 次非严格均仅在 `right_wrist_yaw_link` 超 1.9–8.9 mm；参考动作 831 第 49 帧右肩有 `52.97 rad/s` 尖峰）。
   - **第 65 帧状态鸿沟**：F0 后续失败回合在第 65 帧已累积 **0.248–0.303 m** 骨盆水平误差与 **1.18–1.21 m/s** 速度误差，远超 F0 成功组（0.058–0.062 m）与 F65 初态（0.040 m / 0.296 m/s）。**结论**：策略已具备箱顶平衡能力，失败主因是起跳–落箱段（0–64 帧）误差累积超出恢复域。*F65 仅作诊断，不替代 F0 评分。*
   - 证据：[gpu_eval_summary.md](artifacts/phase1a/T1_B/gpu_eval_summary.md)、[f0_f65_analysis_report.md](artifacts/phase1a/T1_C/f0_f65_analysis_report.md)、[t1_post_gpu_review.md](artifacts/phase1a/T1_review/t1_post_gpu_review.md)。
2. **T2 差异核查与 `paper` 模式审计**：
   - 历史 `171e83c` 155 条 Vault 未公开清单，无法与本地 140 条 `motions/vaulting/` 映射；93.3%/86.8% 在数据、自碰撞（关 vs 开）、MuJoCo（3.11 vs 4.0.1）和环境数（4096 vs 2048）上均不可直接对比。H0 单动作回放池份额较历史 155 低 **11.1×**（2,373 vs 26,426）。
   - **发现两项上游 `paper` 模式 Bug**：(a) `eval_tracker.py --mode paper` 保留全部 5 项失败终止，文档失实（根因 `4846ba9`）；(b) 原生 `paper` 模式加载 `robust` 权重会在 `runner.py:1690` 因 sidecar `xi` 不匹配崩溃（需评估态内存对齐 shim）。
   - **冻结权重 3 动作（`636/829/831`）`paper` 补充诊断**：`H0_30000` 在 `829/831` 仍为 **0/8**（`636` 8/8），说明 H0 未学会起跳而非仅怕噪声；`A831_3000` 在 `831` 从 `robust` 3/8 升至 **`paper` 8/8（0 严）**，证实存在名义可行轨迹但抗扰鲁棒性不足。
   - 证据：[t2_audit_report.md](artifacts/phase1a/T2/t2_audit_report.md)、[eval_mode_audit.md](artifacts/phase1a/T2/eval_mode_audit.md)、[paper_eval_summary.md](artifacts/phase1a/T2/paper_eval/paper_eval_summary.md)。
3. **T3 Phase 1B 方案定稿（经 C-T3 工程核查与 Opus 5.5 Medium 科研审查）**：
   - 锁定 **8 训练动作**（`636, 310, 621, 812, 45, 831, 846, 62`，全第 0 帧零穿入）+ **4 未见描述动作**（`746, 674, 829, 852`，12 块独立地形）。
   - **唯一优先改进改选 RWIS（Return-Weighted Imagination Starts, α=0.5）**，放弃倒序 CSI：实测 ReturnBins 已给 831 前 0–49 帧 52.2% 重置，73.5% 想象起点落于 50–216 帧系回放池占据偏差所致；倒序 CSI 在 SuperMimic MBRL 中会造成 500 轮 WM 预热盲区与短动作（如 45）8 步窗口饥饿；RWIS 仅在 `runner.py:sample_valid_starts` 改 ~20 行（50% 均匀 + 50% 按 `bin_p/n_b` 加权），零 WM 风险且直击 MBRL 想象梯度分配。
   - **预算**：2 组 × 4,000 轮（seed 42）+ 2000/4000 轮评估约 **6.3 卡时**，完全在剩余 11.626 卡时内（留 ~5.3 卡时余量）。
   - 证据：[phase1b_final_decision.md](artifacts/phase1a/T3/phase1b_final_decision.md)、[opus_scientific_review.md](artifacts/phase1a/T3/opus_scientific_review.md)、[phase1b_plan_draft.md](artifacts/phase1a/T3/phase1b_plan_draft.md)。

## 版本、预算与运行状态

- **代码版本**：项目根 `/root/gpufree-data/ACP`（`experiment/a831-seed42`）；子仓 `InstinctMJ` @ `bfe11a7`（干净）、`mjlab` @ `ffdc192`（干净）。H0 与 A831 权重/配置/原评分均原封保留。
- **GPU 预算**：Phase 1A 新增 **924.495 / 3600.0 秒**（0.257 卡时：T1 F0 `228.643 s` + F65 `225.618 s` + T2 `paper` 含首试报错 `470.233 s`）；项目累计 **87,748.018 / 129,600 秒**（24.374 / 36.0 卡时），**剩余约 11.626 卡时**。
- **硬件与进程**：RTX 4090 空闲（0 进程），数据盘余 **32 GiB**。Orca Run `run_74ce405d4e08` 全部 11 项任务均 `completed`，无活动 Worker。
- **角色与规范**：见最新 [AGENTS.md](AGENTS.md)（A Gemini Neon High；B Claude Code DeepSeek V4.1 Flash `xhigh`/`max` 按需开 UltraCode；C Gemini Helium/Hydrogen High；D Codex GPT-6.3 Astra Medium；E Antigravity Claude Opus 5.5 Medium；Cursor 暂不主动调用）。

## 历史资产索引
- Phase 0：[docs/phase0_report.md](docs/phase0_report.md) · [docs/phase0_supplement.md](docs/phase0_supplement.md)
- Phase 1 H0：[docs/phase1_report.md](docs/phase1_report.md) · [docs/phase1_diagnosis.md](docs/phase1_diagnosis.md)
- 实验 A831：[docs/experiment_A831.md](docs/experiment_A831.md)
