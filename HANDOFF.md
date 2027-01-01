# ACP 新会话交接

**截至 2027-01-01 17:30（北京时间），Phase 3A（冻结 Phase 2B 纯评估门禁：T0 零 GPU 诊断 C1–C4 + T1 E1 seed-43 T1-b 复验 + T2 E2 Group P 四路单因子消融 + T3 E3 第 3 评估种子 `es44` + T4 G0 判定与 Phase 3B 单一干预预注册，Orca Run `run_a676151c3c5e`）已全部完成并通过独立双终审：`T5-Audit-D`（[t5_final_audit_d.md](artifacts/phase3a/T5_review/t5_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，**`PASS_WITH_NOTES`**，0 P0）与 `T5-Sci-E`（[t5_scientific_review_e.md](artifacts/phase3a/T5_review/t5_scientific_review_e.md)，依 17:19 CST 授权于 Opus `3p-weekly=0` 时启用的全新独立 Codex `gpt-6.3-astra` `medium` 会话，**归档 `REVISE_REPORT → GO`、Phase 3B `GO_WITH_GUARDRAILS`**）。全部 3 P1+3 P2 (D) 与 3 P0+4 P1+2 W (E) 修订已落入终稿 [docs/phase3a_report.md](docs/phase3a_report.md)（SHA-256 `b2a877f7…fe66`）与 [phase3b_intervention_preregistration.md](artifacts/phase3a/T4_analysis/phase3b_intervention_preregistration.md)。当前状态 `COMPLETED`，GPU 空闲（`116 MiB`, `0%`, 0 计算进程），仅完成安全本地 Git 提交，未 `git push`、未关机、未启动 Phase 3B 训练，交外部总控验收与推送。**

## Phase 3A 核心结论与证据（历史 Phase 0–2B 详见 [docs/phase2b_report.md](docs/phase2b_report.md)）

所有新产出严格隔离在 `artifacts/phase3a/`（Phase 0–2B 及 Phase 2B 账本 `d5eaa355…e2e` 只读零变更，`InstinctMJ` 干净 @ `bfe11a7`，`mjlab` 干净 @ `ffdc192`）：

1. **T0 零 GPU 诊断（C1–C4）、预注册与 3 轮预审门禁**：
   - **C1**：训练仿真采集按 `0.1 × sm_action_scale / 0.25` 施加各向异性动作噪声（`0.1403–0.2190`，L2 `0.8657`），为鲁棒评估各向同性 `0.1000`（L2 `0.4796`）的 **`1.403×–2.190×`**；WM 想象 `imagine_action_noise = 0.0`；8 项物理 DR、`delay_max_lag=4`、`xi_dim=110`、重置与 7 级 D435i 管线 18/18 对齐。
   - **C2**：`c621` 仅占 `B42-D` `physics_only_clean` 深度增益的 `34.15%`（非多数），且 `B42` 宏观收窄还受 `c310` 高程下跌 `-31.25 pp` 影响。
   - **C3（重要纠偏）**：发现 Phase 2B T1-d/T4 遗漏 `ParallelLayer` 末层 `nn.ELU(1.0)`（`parallel_layer.py:77-85`，`max|diff|=0.0`）；真实 ELU 下 `B42-D` dim 41 `emp/wm = 1.019×`（普通饱和神经元，证伪 110× 坍缩），`bf16` vs `fp32` 差仅 `0.41%–0.44%`。
   - **C4（严格描述性背景，移出选型）**：真实 ELU 下活体 D435i 噪声 `0.3046 ||wm_z_std||₂` 为 20 ms 步长 `3.14–3.60×`、Pass-2 3 cm 位移 `2.47–2.96×`、T1-e 12 cm 位移 `0.83–1.17×`；因 `Elev-7` 含未见动作 `829/852`，已按 `T5-Sci-E` P0-1 公开披露并严格移出 Phase 3B 选型依据。
   - **`T0-Preflight-D` 3 轮审定 `GO`**（0 P0/P1/P2，12/12 CPU 测试通过）+ **7 组最小 GPU 冒烟 `7/7 PASS`**（`1.5177 GPU-h`）。
2. **28 组正式 `12×32` GPU 评估（`10,752` 回合，0 未完成，0 错误）与 Gate G0 判定**：
   - **T1 E1 & Gate G0-A `FAIL`**（`seed=43`, Train-8, `es42`）：`B43-D` `robust 23.83% → sensor_clean 22.66% (-1.17 pp, share_S=-13.64%) → physics_clean 33.98% (+10.16 pp)` vs `B43-H1024` `31.25% → 35.55% → 54.69% (+23.44 pp)`；关闭 Group P 后 `D−H` 反扩至 **`-20.70 pp`（`2.79×`）**、Train-6 **`-27.08 pp`（`2.36×`）**，`G0-A FAIL`。
   - **T2 E2 & Gate G0-B 全员 `FAIL`**（双种子均值 Train-8 / `c621` 闭合率）：`no_action_noise` **`46.88% / 6.25%`**（初态配对）、`no_actuator_delay` **`46.88% / 37.50%`**（初态配对）、`no_reset_rand` **`12.50% / 68.75%`**（通用增益 `+11.72/+10.94 pp`，初态未配对）、`no_physics_dr` **`15.62% / 100.00%`**（通用增益 `+6.64/+5.66 pp`，初态未配对）。`c621 / c62 / c812` 共担缺口。
   - **T3 E3 — 3 评估种子（`es42/43/44`，`n_train_seeds=2`）鲁棒基线**：RWIS 在 12/12 单元全正（继续维持 `α=0.5` 默认）；`B42` Train-6 `D−H = +0.00 pp`（`227/576 vs 227/576`，Train-8 `-2.08 pp`），`B43` Train-6 **`-8.33 pp`**（`195/576 vs 243/576`，三次点估计全负：`es42 -11.46, es43 -4.17 [-11.98,+4.17], es44 -9.38`，均值未过 `-6.0 pp` NI，Train-8 `-5.73 pp`，最差 `c812/c62 = -18.75 pp`）。
3. **双独立终审与预算账本**：
   - `T5-Audit-D`（Codex `gpt-6.3-astra` `medium`）：**`PASS_WITH_NOTES`**（0 P0；独立复算 28 正式+24 基线 CSV / `7,516` 字段 / 35 账本 / 5 图 / I-R 源码；3 P1+3 P2 全修，18 项清册 `f8cdb510…6960` 无自哈希）。
   - `T5-Sci-E`（全新独立 Codex `gpt-6.3-astra` `medium`，17:19 CST 授权回退）：**归档 `REVISE_REPORT → GO`；Phase 3B `GO_WITH_GUARDRAILS`**（全部 3 P0+4 P1+2 W 已修）。
   - **账本（[artifacts/phase3a/budget_ledger.json](artifacts/phase3a/budget_ledger.json)，35 条 `diff=0.00 s`，`active_run=null`）**：Phase 3A 实验 GPU **`22,232.01 秒`（`6.1756 卡时`）**；项目累计实验 GPU **`272,681.65 秒`（`75.7449 卡时`）**；Phase 3A 租用挂钟 **`24,745.81 秒`（`6.8738 小时`）**。RTX 4090 空闲（`116 MiB`, `0%`）。

## 下一步建议（交外部总控验收与推送，严禁未经批准启动 Phase 3B 训练）
按 `T5-Sci-E` **`GO_WITH_GUARDRAILS`** 启动单一匹配 **Phase 3B I-R**（若匹配/安全/预算无法保障则直转 `NO-GO` 交付 1 月 28 日报告）：
- **工程合同**：`opt_wm` 内为 `z_recon` 挂载 `HeightScanAuxHead(64→128→63)`（`16,447` 参数，`self.ac` 外，保存入 `acp_state_*.pt`，隔离初始化 RNG），**CUDA Graph 捕获外**计算无噪 `s1` `9×7` `tracker_height_scan` 与有限性检查并通过静态缓冲区传入，固定 `SmoothL1(beta=0.1)` 于 `/0.25`、`aux_height_weight=1.0`，推理期不新增任何 Actor 输入（严格 `469-d`）。
- **验证与预算**：先过 CPU 单测 + 15 轮 GPU 冒烟（含实际 WM 更新、图重放一致、吞吐显存与梯度诊断），再训全新 `D′42/D′43`（严格匹配 `0→2000→4000` 续训）+ 10 组终评（含 `physics_only_clean`），总预算 `5.5–8.5 GPU-h ≤ 9.0 GPU-h` 上限（1 月 16 日硬截止），按完备安全否决优先 G1 优先级裁决（双种子 `< +2.0 pp` 止步；任意安全违规否决；`seed=44` 仅在另行批准且距 1 月 16 日 ≥ 6 天时以三臂匹配运行）。
