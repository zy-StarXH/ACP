# ACP 新会话交接

**截至 2027-01-02 15:45（北京时间），Phase 3C（冻结检查点零训练机制诊断与下一步科研路线决策：8 组冻结检查点 `B42-D / B43-D / D'42 / D'43 @ 2000 & 4000` 的 T1 后期梯度诊断 + T2 离线线性岭回归探针 / 成对 `k=1..8` 世界模型有效性 / 归档失败回合轨迹解剖 + T3 严格预注册裁决与双终审，Orca Run `run_a1409e9d19f1`）已全部完成并通过独立双终审：`T4-Audit-D`（[t4_final_audit_d.md](artifacts/phase3c/T4_review/t4_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，`task_027964999663` / `ctx_34ff5ba5412d`，**0 P0，独立复算全部 27 行裁决/16 份权重/13 条账本/41 项清册确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`**，5 P1 + 4 P2 已全数合入）与 `T4-Sci-E`（[t4_scientific_review_e.md](artifacts/phase3c/T4_review/t4_scientific_review_e.md)，Antigravity `claude-opus-5-5` 5h 额度触限后依互备政策启用的全新独立 Codex `gpt-6.3-astra` `medium` 会话，`task_194531580386` / `ctx_f832607cd934`，**0 P0，确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE` 获科学支持**，6 P1 + 5 W 已全数合入）。终稿见 [docs/phase3c_report.md](docs/phase3c_report.md)（SHA-256 `a94ec039…29d337`），纯文本源码备份见 [configs/phase3c/README.md](configs/phase3c/README.md)。当前状态 `COMPLETED`，GPU 空闲（0 计算进程），仅完成安全本地 Git 提交，未 `git push`、未关机、未启动任何新训练或 `seed=44`，交外部总控与导师验收决策。**

## Phase 3C 核心结论与证据（历史 Phase 0–3B 详见 [docs/phase3b_report.md](docs/phase3b_report.md)）

所有新产物严格隔离在 `artifacts/phase3c/`、`experiments/phase3c/` 与 `configs/phase3c/`（所核查的 Phase 0–3B 历史路径与 [artifacts/phase3b/budget_ledger.json](artifacts/phase3b/budget_ledger.json) `46cc43a5…40e4` 未检出变更；`mjlab` 干净 @ `ffdc192`；`InstinctMJ` 保持 `bfe11a7` + Phase 3B 既有 2 处 opt-in diff 零新增修改）：

1. **T0 冻结锁、架构核清与 3 轮 GPU 前预审（`GO_GPU`）**：
   - 核实 `depth_enc` 为前馈 `AcpDepthEncoderConv2dCfg`（`178,032` 参数，精确 `nn.ELU(1.0)`，**0 GRU/RNN**，`skip=5`/`offsets=[35,30,25,20,15,10,5,0]` + `delay ∈ {0,1}`，全部 8 张量属 `opt_wm.adam`）；历史归档无回放缓冲/8 帧深度栈/高程扫描，故在隔离命名空间下执行对称双池 Train-8 零更新快照采集 + 重复对照（`repeat_control_nondeterminism.json` 证实原生仿真非逐位确定，`max_abs_diff=611.872`，跨模型评估严格复用同一份落盘张量）。
   - Role D 3 轮 GPU 前独立审计闭环 1 P0 + 6 P1 + 2 P2 签发 **`GO_GPU`** 并批准 `--metadata-cache verified-lossless`；61 项参数化 CPU 单元测试全部通过；16 份诊断权重文件在 GPU 诊断前后 SHA-256 逐位不变，内存全张量（含 `xi`/`opt_wm`）`max_abs_diff=0.0`，推理契约 `actor 469-d` / `height_head_forward_calls=0`。
2. **T1 后期梯度与 T2 表征 / 世界模型 / 失败解剖关键发现**：
   - **T1 后期梯度**：相对 Phase 3B iter-0 单批 128-env 未训练网络（仅 seed 42）的 `99.7×`，iter 2000/4000 原始比收缩约 `14.4–20.3×`（iter 4000 为 `4.913× / 5.478×`，Conv `9.546× / 9.931×`，MLP `3.380× / 4.153×`），Adam 预条件瞬时比跨双种子双池维持 `5.074×–5.785×`。因 `D'42@4000` 合并中位 `R_raw = 4.9134× < 5.0×`（差 `-0.0866×`），**C1 = FAIL**。
   - **T2 离线线性/岭回归几何探针（C3 = PASS）**：在严格 episode-disjoint（0 重叠）Train-8 留出集上，iter 4000 `D'` 相对 `B-D` 降低总体 MAE `-24.72% / -23.40%`、边缘 MAE `-9.18% / -6.31%`（双池一致胜出，合并留出集胜双基线最低约 `14.94%`），8 折 LOCO 降低总体 `-27.79% / -25.67%`、边缘 `-9.26% / -7.26%`（诚实披露全部视图触及 `α*=1000` 上界且 LOCO 内层为 7 动作分组）。
   - **T2 成对世界模型 `k=1..8` 有效性（C2 = PASS via W1）**：**唯有 W1 深度重建 `recon_l1` 在双种子双池一致恶化**（`+22.26%` [`+26.26% / +18.53%`] 与 `+24.66%` [`+27.93% / +21.69%`]）；W2 `wm_dynamics_loss`、W3 `contact_bce`、`pelvis_pos_l2` 及模型内归一化 `latent_loss` 均在 `from_B` 与 `from_Dp` 两池间发生符号翻转（强分布依赖）。
   - **T2 归档失败回合解剖**：`c310 clean_f0` 上 `D'42`（`0/32`, 第 43–45 步 `foot_pos_too_far`）、`B43-D`（`0/32`, 第 43–46 步 `base_xy_too_far`）与 `B42-H1024`（`0/32`, 第 34–37 步 `base_xy_too_far`）呈现相似转向横向漂移与不同触发终止项；`c62 clean_f0` `D'43` 胜 `29/32` 却在 `25/29` 胜场因 `right_wrist_yaw_link |z_err|>0.35 m`（中位相位 `0.585`）失 `strict_success`。
3. **T3 正式预注册裁决与预算账本**：
   - **正式裁决：`STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`**（反事实诊断权重 `0.2` / Conv `0.1` 明确标定为 `counterfactual_diagnostic_only_NOT_proposed`）。
   - **账本（[artifacts/phase3c/budget_ledger.json](artifacts/phase3c/budget_ledger.json)，13 条 `sum_diff_s=0.0`，`active_run=null`）**：Phase 3C 实验 GPU **`1,823.83 秒`（`0.5066 卡时`）**，项目累计实验 GPU **`301,864.72 秒`（`83.8513 卡时`）**；服务器租用挂钟单独计为 **`7,576.52 秒`（`2.1046 小时`，至末次账本写入）**。41 项无自哈希清册 `phase3c_artifact_manifest.json`（SHA-256 `5c09118f…53fc1`）与 5 张 200 DPI 图表经独立复算 100% 匹配。

## 下一步推荐方案（规划输入：1 月 16 日训练截止 / 1 月 28 日最终交付；严禁自动启动）
- **路线 1（主推荐默认，规划 `0 GPU-h`）**：停止 I-R 权重调参，基于 Phase 0–3C 完整可复查证据链（Stage 1 复现与诚实范围 → RWIS `12/12` 跨种子正向证据 → 深度/高程因子化归因 → I-R 预注册阴性结果与 Phase 3C 完整机制诊断）整理 1 月 28 日最终交付报告与可视化/视频演示包。
- **路线 2（可选轻量补强，规划 `0.5–1.5 GPU-h`，须外部批准）**：不改模型、不训练新权重，仅在冻结 `B42/B43-H1024` 与 `B42/B43-D` 上补充可视化演示与鲁棒性边界展示素材。
- **路线 3（不推荐，规划 `6.0–6.5 GPU-h`，须另行立项新预注册与外部批准）**：单一低权重匹配训练（重跑方差未知且 H3 已表明几何大幅改善仍未闭合 `Unseen-4` 缺口，新增收益高度不确定）。
- **硬性约束**：严禁启动 `seed=44` 或任何未审批训练，不事后放宽阈值，不执行 `git push` 或关机。
