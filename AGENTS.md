# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。历史 Phase 0、Phase 1 (H0)、Phase 1 诊断、A831、Phase 1A、Phase 1B（seed 42）、Phase 1C（seed 43 跨种子复验）、Phase 2A（Stage 1 深度相机输入栈 × RWIS `matched-1024` seed 42）与 **Phase 2B（鲁棒性因子化归因 + Seed-43 完整四臂跨种子复验 + 下一阶段门禁决策）** 均已结束归档，禁止擅自重跑历史任务。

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
- **E — 科研审查专家**：Antigravity Claude Opus 5.5 Medium（`claude-opus-5-5`，effort `medium`；不使用 Sonnet）。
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
