# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。历史 Phase 0、Phase 1 (H0)、Phase 1 诊断、A831、Phase 1A、Phase 1B（seed 42）、Phase 1C（seed 43 跨种子复验）与 **Phase 2A（Stage 1 深度相机输入栈 × RWIS `matched-1024` 2×2 受控对照）** 均已结束归档，禁止擅自重跑历史任务。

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
- 本轮已归档（`COMPLETED`），`InstinctMJ` (`bfe11a7`) 与 `mjlab` (`ffdc192`) 保持干净，GPU 空闲。**严禁在外部总控/用户批准前启动 Phase 2B、git push 或关机。**
