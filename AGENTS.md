# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。历史 Phase 0、Phase 1 (H0)、Phase 1 诊断、A831、Phase 1A、Phase 1B（seed 42）、Phase 1C（seed 43 跨种子复验）、Phase 2A（Stage 1 深度相机输入栈 × RWIS `matched-1024` seed 42）、Phase 2B（鲁棒性因子化归因 + Seed-43 完整四臂跨种子复验）、Phase 3A（Group P 四路单因子消融 + Seed-43 T1-b 复验 + 第 3 评估种子 `es44` + Phase 3B I-R 预注册门禁）与 **Phase 3B（I-R 训练期高程辅助监督单一匹配干预验证与 `SAFETY_VETO_NO_GO` 裁决）** 均已结束归档，禁止擅自重跑历史任务。

## 公共工程规范
- 项目根：`/root/gpufree-data/ACP`
- 每个项目终端先执行：`cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`，复用 `.conda/acp`。
- 所有下载、缓存、临时文件留在项目盘，磁盘至少保留 5 GiB，不改 HOME、系统、认证或其他环境，禁止泄露凭证或公开数据。
- 保留原 H0/A831/Phase 1B/Phase 1C/Phase 2A 代码、配置、权重和评分只读，后续阶段严格隔离在独立目录下，单文件单写者。
- Worker 不提交 Git、不改共享状态（`AGENTS.md` / `PROGRESS.md` / `PROJECT_STATE.json` / `HANDOFF.md` 由 A 原子维护）。
- 强制使用 Orca 原生 Orchestration（真实 Run/Task/Worker/Dispatch），不得单会话模拟角色。
- 明确额度耗尽即全局暂停（`PROJECT_STATE.json` 置为 `PAUSED_QUOTA`），安全完成原子操作并通知 A；发现 `PAUSING` / `PAUSED_QUOTA` / `PAUSED_USER` 即停止新工作。不得静默切换未经指定的模型。

## 当前角色分工与模型限制
- **A — 总指挥**：Gemini Neon High。负责科研路线、实验设计、任务拆分、Orca 调度、GPU 预算、结果验收、Git 与状态维护及最终报告。
- **B — 主力工程师**：Claude Code + DeepSeek V4.1 Flash（`deepseek-v4.1-flash[1M]`），`--permission-mode auto`，effort 仅允许 `xhigh` / `max`，支持时开启 UltraCode。独占 GPU 及 `.conda/acp` 写入权限。
- **C — 常规开发与代码审查**：Antigravity Gemini Helium High（`gemini-helium`，备选 `gemini-4-hydrogen` high）。负责数据分析、轨迹分析、测试、可视化与独立审查（CPU-only）。
- **D — 高级工程与独立审计**：Codex GPT-6.3 Astra Medium（`gpt-6.3-astra`，effort `medium`），用于棘手工程问题或独立终审。
- **E — 科研审查专家**：Antigravity Claude Opus 5.5 Medium（`claude-opus-5-5`，effort `medium`；不使用 Sonnet）。**2027-01-01 17:19 CST 用户授权回退政策**：当 Opus 5.5 Medium 与 Codex GPT-6.3 Astra Medium 任一额度耗尽时，二者互为备用，启用有额度一方（须开启全新独立会话，禁止复用同一审核会话、禁止使用 Sonnet）。
- **Cursor**：不使用。

## Phase 2A 归档状态（2026-12-31 完成）
- Phase 2A（Orca Run `run_db653094ed4f`）已完成 Stage 1 头部深度相机输入栈 vs 局部高程图输入栈 × RWIS (`α=0.5` vs `α=0.0`) 的完整 `matched-1024` 2×2（4 臂 × 4000 轮，`seed=42`, `eval_seed=42`, `--no-metadata-cache`）、T3 固定权重 OOD 深度消融与物理地形高度 `±3/6 cm` 同步扰动探针、10 段含 `20×30` 深度画中画 F0 对比视频及 7 张 200 DPI 图表，并通过独立双审：`T4-Review-D`（[t4_final_audit.md](artifacts/phase2a/T4_review/t4_final_audit.md)，Codex `gpt-6.3-astra` `medium`，`PASS_WITH_NOTES`，0 P0）与 `T4-Sci-E`（[t4_scientific_review.md](artifacts/phase2a/T4_review/t4_scientific_review.md)，Opus 5.5 `medium`，归档 `REVISE_REPORT → GO`、Phase 2B `GO_WITH_GUARDRAILS`）；全部措辞与单位修订已吸纳进 [docs/phase2a_report.md](docs/phase2a_report.md)。
- **4000 轮 `12×32` `robust` 终评（Matched-1024, `seed=42`）**：
  - `A42-H1024`: Train-8 `P1=0.5212 / P2=29.69% / strict=29.30%`, Unseen-4 `P1=0.4725 / P2=6.25%`
  - `B42-H1024`: Train-8 `P1=0.5396 / P2=32.81% / strict=29.69%`, Unseen-4 `P1=0.4711 / P2=16.41%`
  - `A42-D`: Train-8 `P1=0.4484 / P2=21.09% / strict=20.70%`, Unseen-4 `P1=0.4160 / P2=10.16%`（分列 `clean_f0`: Train-8 `P2=33.98%`）
  - `B42-D`: Train-8 `P1=0.5113 / P2=27.73% / strict=27.34%`, Unseen-4 `P1=0.4056 / P2=2.34%`（分列 `clean_f0`: Train-8 `P2=49.22%`, Unseen-4 `P2=13.28%`）
- **核心结论**：`B42-D − B42-H1024` 探索性 NI 综合判定 **FAIL**（Train-8 `ΔP2=-5.08 pp`、6 动作去 `831/846` `-5.73 pp`，CI 下界 `-10.94 pp` 越界且 `621` 单动作 `-28.12 pp < -25 pp`）；RWIS 提升深度 Train-8（`+6.64 pp P2 / +0.0629 P1`），但 Unseen-4 呈单种子负向交互（`-17.97 pp`，主要由 `746` 高程增益与 `674` 深度回落构成，且 `clean_f0` 下深度未见差缩至 `-2.34 pp`）；2048 深度在测试的 `cgp=True/False` 下均于第 6 轮 OOM（`24,069 MiB`）。
- **预算与状态**：Phase 2A 实验 GPU **`51,521.35 秒`（`14.3115 卡时`）**，项目累计实验 GPU **`192,653.89 秒`（`53.5150 卡时`）**；Phase 2A 服务器租用挂钟（至 `13:44:04 CST` GPU 结束）计 **`65,584.19 秒`（`18.2178 小时`）**，与实验 GPU 严格分列于 [artifacts/phase2a/budget_ledger.json](artifacts/phase2a/budget_ledger.json)。
- 本轮已归档（`COMPLETED`），`InstinctMJ` (`bfe11a7`) 与 `mjlab` (`ffdc192`) 保持干净，GPU 空闲。

## Phase 2B 归档状态（2027-01-01 完成）
- Phase 2B（Orca Run `run_6ce275a4cc59`，基线 `d3cb8fb`）已完成 T0 预注册协议与 Pass-2 `+6 cm` 隔离恢复、T1 冻结 seed-42 因子化 clean 消融 / 高程 `clean_f0` / `eval_seed=43` / 活体配对 `z` 诊断 / T1-e 16 回合因果探针、T2 全新 `seed=43` 完整 4 臂 Matched-1024 训练与双评估种子评估（`A43-H1024 / B43-H1024 / A43-D / B43-D`，4000 轮，0 未完成，0 NaN/Inf，RWIS 精确 `3,500 / 1,792,000 / 1,792,000 / fallback=0`）、T3 全量 2 种子统计 + 6 张 200 DPI 图表 + 8 段含深度画中画 F0 视频，并通过独立双审：`T4-Review-D`（[t4_final_audit.md](artifacts/phase2b/T4_review/t4_final_audit.md)，Codex `gpt-6.3-astra` `medium`，`PASS_WITH_NOTES`，0 P0）与 `T4-Sci-E`（[t4_scientific_review.md](artifacts/phase2b/T4_review/t4_scientific_review.md)，Opus 5.5 `medium`，归档 `REVISE_REPORT → GO`、Phase 3 `GO_WITH_GUARDRAILS`）；全部 P0/P1/P2/W 修订已落入 [docs/phase2b_report.md](docs/phase2b_report.md)。
- **T1 机制与 T2/T3 前瞻性 `seed=43` 终评（`eval_4000`, `12×32`, `eval_seed=42` PRIMARY）**：
  - T1a 高程 `clean_f0`：`B42-H1024` `32.81% → 38.28%`（`+5.47 pp < 14 pp`，未触发通用扰动阈值）；T1b 因子化：`B42-D` `robust 27.73% → sensor_only_clean 28.91% (+1.17 pp, 5.45%) → physics_only_clean 43.75% (+16.02 pp, 74.55%) → clean_f0 49.22% (+21.48 pp)`，编码器门禁 **FAIL**（但 Group P 对前视相机非感知中性，且仅单种子）；T1c `es42→es43` 未见交互偏移 `|Δ|=10.16 pp > 8 pp`；T1d 活体配对 `‖Δz‖₂/‖z_std_wm‖₂ = 0.3239 / 0.3405`（dim 41 归一化坍缩）；T1e Suite A/C PASS，Suite B `FIDELITY_FAILED` 诚实排除。
  - `seed=43` `robust es42`：`A43-H1024` T8 `0.4874 / 26.17% / 25.78%`（U4 `7.03%`）；`B43-H1024` `0.5141 / 31.25% / 28.12%`（U4 `7.03%`）；`A43-D` `0.4392 / 20.70% / 20.31%`（U4 `3.12%`）；`B43-D` `0.4816 / 23.83% / 22.66%`（U4 `1.56%`）。分列 `clean_f0 es42`：`A43-H1024 25.78%`, `B43-H1024 58.98%`, `A43-D 30.47%`, `B43-D 32.42%`。次要 `robust es43`：B 臂深度−高程差收窄至 `-0.78 pp (s42) / -2.74 pp (s43)`。
  - **核心判定**：NI **FAIL**（`B43-D − B43-H1024` `robust es42` T8 `-7.42 pp` / T6 `-11.46 pp` / 最差 `62 -31.25 pp`；双种子均值 T8 `-6.25 pp` / T6 `-8.59 pp` / 最差 `621 -25.00 pp`）；RWIS 在 8/8 `robust` Train-8 单元全正，Unseen-4 负向交互 **NOT_REPLICATED**（受地板效应限制、科学未决，按预注册维持 `RWIS α=0.5` 共享默认）。
- **预算与状态**：Phase 2B 实验 GPU **`57,795.75 秒`（`16.0544 卡时`）**，项目累计实验 GPU **`250,449.64 秒`（`69.5693 卡时`）**；Phase 2B 服务器租用挂钟（`2026-12-31 15:12:00` → `2027-01-01 08:28:37`）计 **`62,197.86 秒`（`17.2772 小时`）**，严格分列于 [artifacts/phase2b/budget_ledger.json](artifacts/phase2b/budget_ledger.json)（69 条运行记录，`active_run=null`）。
- 本轮已归档（`COMPLETED`），Phase 0–2A 只读未动，`InstinctMJ` (`bfe11a7`) 与 `mjlab` (`ffdc192`) 保持干净，GPU 空闲。**严禁在外部总控/用户批准前启动 Phase 3、`git push` 或关机。**


## Phase 3A 归档状态（2027-01-01 完成）
- Phase 3A（Orca Run `run_a676151c3c5e`，基线 `ed9eee2fb32275de3b6794f25a0a712396a770cf`，纯评估门禁零训练）已完成 T0 零 GPU 诊断（C1 训练仿真动作噪声 `1.403×–2.190×` 于评估、`imagine_action_noise=0`；C2 逐动作 T1-b 拆解；C3 重要纠偏：`ParallelLayer` 末层 `nn.ELU(1.0)` 证伪 dim-41 110× 坍缩，真实 `emp/wm=1.019×`，`bf16` 差 `0.41%–0.44%`；C4 真实 ELU 下描述性 `Δz` 参照尺度）、T0 预注册与 4 路 Group P 严格正交拆分脚本（`T0-Preflight-D` Codex 3 轮审定 **`GO`**，0 P0/P1/P2）及 7 组最小冒烟（`7/7 PASS`）；T1 E1（`seed=43` T1-b 4 组）、T2 E2（Group P 四路单因子消融 16 组）与 T3 E3（全部 8 个冻结检查点 `eval_seed=44` 8 组），共 **28 组正式 `12×32` 评估（`10,752` 回合，0 未完成，0 错误）**；T4 统计、5 张 200 DPI 视觉核验图表与 Phase 3B I-R 预注册，并通过独立双终审：`T5-Audit-D`（[t5_final_audit_d.md](artifacts/phase3a/T5_review/t5_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，**`PASS_WITH_NOTES`**，0 P0）与 `T5-Sci-E`（[t5_scientific_review_e.md](artifacts/phase3a/T5_review/t5_scientific_review_e.md)，依 17:19 CST 授权于 Opus `3p-weekly=0` 时启用的全新独立 Codex `gpt-6.3-astra` `medium` 会话，**归档 `REVISE_REPORT → GO`、Phase 3B `GO_WITH_GUARDRAILS`**）；全部修订已落入终稿 [docs/phase3a_report.md](docs/phase3a_report.md)（SHA-256 `b2a877f7…fe66`）与 [phase3b_intervention_preregistration.md](artifacts/phase3a/T4_analysis/phase3b_intervention_preregistration.md)。
- **核心门禁与基线结论**：
  - **Gate G0-A `FAIL`**（`seed=43` `physics_only_clean` 下 `B43-D − B43-H1024` Train-8 由 `-7.42 pp` 扩至 **`-20.70 pp`** [`2.79×`]、Train-6 由 `-11.46 pp` 扩至 **`-27.08 pp`** [`2.36×`]，`share_S = -13.64%`）。
  - **Gate G0-B 全员 `FAIL`**（双种子均值 Train-8 / `c621` 闭合率：`no_action_noise` `46.88% / 6.25%` [初态配对]、`no_actuator_delay` `46.88% / 37.50%` [初态配对]、`no_reset_rand` `12.50% / 68.75%` [通用增益、初态未配对]、`no_physics_dr` `15.62% / 100.00%` [通用增益、初态未配对]）；多动作缺口由 `c621 / c62 / c812` 共担。
  - **3 评估种子（`es42/43/44`）鲁棒基线（`n_train_seeds=2`）**：RWIS 12/12 单元全正（维持 `α=0.5` 默认）；`B42` Train-6 `D−H = +0.00 pp`（Train-8 `-2.08 pp`），`B43` Train-6 `-8.33 pp`（三次评估全负，均值未过 `-6.0 pp` NI 点估计，Train-8 `-5.73 pp`，最差 `c812/c62 = -18.75 pp`）。
  - **Phase 3B 预注册决策（`GO_WITH_GUARDRAILS`: I-R）**：仅凭训练动作与架构论证，锁定 `HeightScanAuxHead(64→128→63)`（`16,447` 参数，`opt_wm` + sidecar，CUDA Graph 捕获外计算无噪 `s1` `9×7` `tracker_height_scan` 供 `z_recon` 监督，`SmoothL1(beta=0.1)` 于 `/0.25`，`aux_height_weight=1.0`，推理期不新增任何 Actor 输入保持 `469-d`），全新双种子 `D′42/D′43` 匹配 `0→2000→4000` 续训 + 10 组终评（含 `physics_only_clean`），总预算 `5.5–8.5 GPU-h ≤ 9.0 GPU-h` 并设安全否决优先完备 G1 判定与双种子 `< +2.0 pp` 止步规则。
- **预算与状态**：Phase 3A 实验 GPU **`22,232.01 秒`（`6.1756 卡时`）**，项目累计实验 GPU **`272,681.65 秒`（`75.7449 卡时`）**；Phase 3A 服务器租用挂钟计 **`24,745.81 秒`（`6.8738 小时`）**，严格分列于 [artifacts/phase3a/budget_ledger.json](artifacts/phase3a/budget_ledger.json)（35 条记录 `diff=0.00 s`，`active_run=null`）。Phase 0–2B 只读未动，`InstinctMJ` (`bfe11a7`) 与 `mjlab` (`ffdc192`) 保持干净，GPU 空闲。

## Phase 3B 归档状态（2027-01-02 完成）
- Phase 3B（Orca Run `run_36ec99387dd9`，基线 `443b941f732a410d452961f48f37e07f6d9ab7ec`，`InstinctMJ` `bfe11a7` + 仅 2 处 opt-in 源码改动 `config.py` `0f2243fe…` / `runner.py` `9e7d635d…`，`mjlab` 干净 @ `ffdc192`，Phase 0–3A 只读未动）已完成锁定 I-R 干预（`HeightScanAuxHead 64→128→ELU→63`，`16,447` 参数，`self.ac` 外，`opt_wm` + sidecar，CUDA Graph 捕获外计算 1 步前瞻 `s1` `9×7` `tracker_height_scan`，`SmoothL1 beta=0.1` 于 `/0.25`，`aux_height_weight=1.0`，推理期 Actor 保持 `469-d` 零新增输入）的全流程验证：T0 冻结锁复核、4 套 CPU 单测（139 项测试定义）与 Role D 5 轮代码审计 **`GO_SMOKE`**；T1 冒烟 v5 **7/7 PASS**（含 Check 1 `controlled_parity_pass_with_repeated_raw_physics_split` 与 iter-0/128-env/seed-42 Check 4）；T2 双种子 `D'42`（`arm_dp42_d`）与 `D'43`（`arm_dp43_d`）严格匹配 `0→2000 → eval_2000 (12×8 仅日志) → 同臂续训 2000→4000`；T3 全部 **10 组正式 `12×32` 评估（`3,840` 回合，0 未完成，全部不变量通过）**；T4 纯 CPU 统计裁决、5 张 200 DPI 目视核验图表与 14 项无自哈希清册（`2306f18f…`）；以及独立双终审：`T5-Audit-D`（[t5_final_audit_d.md](artifacts/phase3b/T5_review/t5_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，`task_0af4652bb52f` / `ctx_562e360dcdfc`，**0 P0，确认 Rank 3 `SAFETY_VETO_NO_GO`**，4 P1+2 P2 已合入）与 `T5-Sci-E`（[t5_scientific_review_e.md](artifacts/phase3b/T5_review/t5_scientific_review_e.md)，Antigravity `claude-opus-5-5` `medium`，`task_578b72b4fe36` / `ctx_96704c3f3467`，**`REVISE_REPORT → 归档 GO`**，2 P0+9 P1+12 W 已合入），终稿见 [docs/phase3b_report.md](docs/phase3b_report.md)（SHA-256 `0ad7fc2c…5e22`）。
- **核心预注册裁决与关键指标**：
  - **Gate G1 正式裁决：`SAFETY_VETO_NO_GO`**（优先级第 3 级，仅由 `S_CF0_42` 触发：`D'42 clean_f0 es42 Train-6` `84/192` vs `B42-D 123/192`，`-39/192 = -20.3125 pp < -5.0 pp`，由 `c310` `-32/32` 与 `c62` `-7/32` 驱动）；反事实地，即便无该否决，因双种子均未过 `C_621 ≥ +12/96`（`D'42 +7/96`, `D'43 +8/96`）且 `D'42 Train-6 robust` 为 `-9/576`（`-1.5625 pp`）vs `D'43 +43/576`（`+7.4653 pp`），亦至多为 Rank 6 `INCONCLUSIVE_STOP`。**`seed=44` 不具备资格，严禁自动启动。**
  - **描述性 NI 核查（`D' − H1024`，`n_train_seeds=2`，在 `SAFETY_VETO_NO_GO` 下无决策效力）**：3 评估种子均值点估计两臂均满足门槛（`D'42` T6 `-1.56 pp` / T8 `-2.08 pp`；`D'43` T6 `-0.87 pp` / T8 `+0.52 pp`），但种子 42 过关在 I-R 前即已由 `B42-D` 满足且 `D'42 es44 c62 = -31.25 pp` 未过单切片，`Unseen-4` 上 `H1024` 仍双种子领先。
  - **预算与状态**：Phase 3B 实验 GPU **`27,359.24 秒`（`7.5998 卡时` < `9.0 h` Stage 3-1 规划线）**，项目累计实验 GPU **`300,040.89 秒`（`83.3447 卡时`）**；服务器租用挂钟单独计为 **`68,496.17 秒`（`19.0267 小时`，至末次记账刷新）**，严格分列于 [artifacts/phase3b/budget_ledger.json](artifacts/phase3b/budget_ledger.json)（48 条记录 `diff=0.00 s`，`active_run=null`）。归档时点 GPU 空闲（`116 MiB`, `0%`, 0 计算进程）。**严禁未经外部总控/用户批准启动 `seed=44`、新训练、`git push` 或关机。**
