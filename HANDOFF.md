# ACP 新会话交接

**截至 2027-01-02 12:58（北京时间），Phase 3B（I-R 训练期高程辅助监督单一匹配干预验证：`D'42 / D'43` 完整 `0→2000→4000` 匹配续训 + 10 组正式 `12×32` 评估 + 独立统计裁决与双终审，Orca Run `run_36ec99387dd9`）已全部完成并通过独立双终审：`T5-Audit-D`（[t5_final_audit_d.md](artifacts/phase3b/T5_review/t5_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，`task_0af4652bb52f` / `ctx_562e360dcdfc`，**0 P0，确认 Rank 3 `SAFETY_VETO_NO_GO`**，4 P1 + 2 P2 已全部合入）与 `T5-Sci-E`（[t5_scientific_review_e.md](artifacts/phase3b/T5_review/t5_scientific_review_e.md)，Antigravity `claude-opus-5-5` `medium`，`task_578b72b4fe36` / `ctx_96704c3f3467`，**`REVISE_REPORT → 归档 GO`**，2 P0 + 9 P1 + 12 W 已全部合入）。终稿见 [docs/phase3b_report.md](docs/phase3b_report.md)（SHA-256 `0ad7fc2c…5e22`）。当前状态 `COMPLETED`，归档时点 GPU 空闲（`116 MiB`, `0%`, 0 计算进程），仅完成安全本地 Git 提交，未 `git push`、未关机、未启动 `seed=44` 或任何下一阶段实验，交外部总控验收与决策。**

## Phase 3B 核心结论与证据（历史 Phase 0–3A 详见 [docs/phase3a_report.md](docs/phase3a_report.md) 与 [docs/phase2b_report.md](docs/phase2b_report.md)）

所有新产物严格隔离在 `artifacts/phase3b/` 与 `experiments/phase3b/`（Phase 0–3A 及 [artifacts/phase3a/budget_ledger.json](artifacts/phase3a/budget_ledger.json) `b857260d…125f` 只读零变更；`mjlab` 干净 @ `ffdc192`；`InstinctMJ` 基线 `bfe11a7` 仅含 2 处审定 opt-in 改动：`config.py` `0f2243fe…5268c` 与 `runner.py` `9e7d635d…1cd7a`）：

1. **T0 实现、CPU 测试与 T1 冒烟（7/7 PASS）**：
   - `HeightScanAuxHead(64→128→ELU→63)`（`16,447` 参数，`self.ac` 外，隔离 CPU RNG，挂入 `opt_wm` 32 Adam + 2 Muon 与 sidecar，`s0→s1` 无噪 `9×7` `tracker_height_scan` 于 CUDA Graph 捕获外计算并校验有限性，推理 Actor 严格保持 `469-d` 零新增输入）。
   - 四套 CPU 单元测试（139 项测试定义）与 Role D 5 轮代码审计签发 **`GO_SMOKE`**；T1 冒烟经 v2–v4 严格拦截修复后，v5 全部 **7/7 门禁 `PASS`**（Check 1 诚实记录为 `controlled_parity_pass_with_repeated_raw_physics_split`，同配置重复运行 `aux0_rep2` 亦在第 0 步原始物理子步分叉；Check 4 为 iter-0 / 128-env / seed-42 未训练固定批探针，测得 `enc_grad_aux/recon = 0.2532/0.00254 ≈ 99.7×`，余弦 `-0.0339`）。
2. **T2 双种子串行训练与 T3 10 组正式评估（`3,840` 回合，0 未完成）**：
   - `D'42`（`arm_dp42_d`）与 `D'43`（`arm_dp43_d`）完成严格匹配 `0→2000 → eval_2000 (12×8 仅日志) → 同臂续训 2000→4000`，4 组权重（`6,413,365 B`）与 sidecar（`87,283,772–87,283,964 B`）已锁入 [frozen_checkpoints_p3b.json](artifacts/phase3b/T2_train/frozen_checkpoints_p3b.json)，续训 `bins_exact_match=true`（7,973 bins）、Adam 计步 `20,000→40,000`、0 告警。
   - T3 10 组正式 `eval_4000`（每种子 `robust es42/43/44` + `physics_only_clean es42` + `clean_f0 es42`，`12×32=384` eps/组）全部 0 未完成、`use_metadata_cache=false`、5 阶段 `observed_seed` 一致、`height_head_forward_calls=0`、`xi_restored_from_sidecar=true`（clean 变体），两臂同变体 `s0_states.npz` 逐字节一致。
3. **T4 预注册 Gate G1 裁决与描述性 NI**：
   - **Gate G1 正式裁决：`SAFETY_VETO_NO_GO`**（优先级第 3 级，仅由 `S_CF0_42` 触发：`D'42` 在 `clean_f0 es42` `Train-6` 胜 `84/192` vs `B42-D 123/192`，`-39/192 = -20.3125 pp < -5.0 pp`，精确由 `c310` `-32/32` 与 `c62` `-7/32` 构成）。反事实地，即便忽略安全守卫，因双种子均未达 `C_621 ≥ +12/96`（`D'42 +7/96 = +7.29 pp`、`D'43 +8/96 = +8.33 pp`）且 `D'42 Train-6 robust` 为 `-9/576`（`-1.56 pp`）vs `D'43 +43/576`（`+7.47 pp`），亦至多落入第 6 级 `INCONCLUSIVE_STOP`。**`seed=44` 不具备资格，严禁自动启动。**
   - **独立 NI 核查（`D' − H1024`，`n_train_seeds=2` 描述性点估计，在 `SAFETY_VETO_NO_GO` 下无决策效力）**：3 评估种子均值点估计两臂均满足门槛（`D'42` T6 `-1.56 pp` / T8 `-2.08 pp`；`D'43` T6 `-0.87 pp` / T8 `+0.52 pp`），但种子 42 过关在 I-R 前即已由 `B42-D` 满足且 `D'42 es44 c62 = -31.25 pp` 败于单切片，`Unseen-4` 上 `H1024` 仍双种子领先（`16.41% vs 10.68%`；`8.59% vs 2.34%`）。
   - **相关工作与 C3 护栏**：已按 [user_addendum_related_work.md](artifacts/phase3b/T0_protocol/user_addendum_related_work.md) 将 *Light-Loco-Parkour* §VI Eq. 13 仅作背景引用，定位 I-R 为 `InstinctMJ`/RWIS MBRL 跟踪器下的严格匹配对照检验，且不复用已证伪的 dim-41 110× 旧解释。
4. **账本与资源（[artifacts/phase3b/budget_ledger.json](artifacts/phase3b/budget_ledger.json)，48 条 `diff=0.00 s`，`active_run=null`）**：
   - Phase 3B 实验 GPU：**`27,359.24 秒`（`7.5998 卡时` < `9.0 h` Stage 3-1 规划线）**；项目累计实验 GPU：**`300,040.89 秒`（`83.3447 卡时`）**；服务器租用挂钟单独计为 **`68,496.17 秒`（`19.0267 小时`，至末次记账刷新）**。
   - 14 项无自哈希清册 [phase3b_artifact_manifest.json](artifacts/phase3b/T4_analysis/phase3b_artifact_manifest.json)（SHA-256 `2306f18f…409d9`）与 5 张 200 DPI 图表经独立复算 100% 匹配。

## 下一步可选方案（距 1 月 16 日训练截止余 14 天 / 距 1 月 28 日交付余 26 天；严禁未经批准启动新实验）
- **方案 A（推荐默认，零新增训练 GPU）**：接受 `SAFETY_VETO_NO_GO` 预注册阴性结果，将 Phase 0–3B 完整证据链整理为 1 月 28 日最终交付报告。
- **方案 A+（可选零训练既有权重诊断，低 GPU 成本）**：在现有 `B4x-D`/`D'4x` `model_2000/4000` 上测量训练中后期梯度比、`z→9×7` 线性探针及 iter-4000 潜变量滚动误差，直接检验 H1/H3。
- **方案 B（须先经 A+ 测量并单独新立预注册与预算审批）**：针对单一重标定权重设计新实验（约 `6 GPU-h`；双权重扫描约 `11–12 GPU-h > 9.0 h` 须多重性控制）。
- **硬性约束**：不在 `SAFETY_VETO_NO_GO` 下启动 `seed=44`，不事后放宽阈值，不仓促扩至 863 动作或 Stage 2/3，未经指令不 `git push` 或关机。
