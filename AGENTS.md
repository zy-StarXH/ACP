# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。历史 Phase 0、Phase 1 (H0)、Phase 1 诊断、A831、Phase 1A、Phase 1B（seed 42）与 **Phase 1C（seed 43 跨种子复验）** 均已结束归档，禁止擅自重跑历史任务。

## 公共工程规范
- 项目根：`/root/gpufree-data/ACP`
- 每个项目终端先执行：`cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`，复用 `.conda/acp`。
- 所有下载、缓存、临时文件留在项目盘，磁盘至少保留 5 GiB，不改 HOME、系统、认证或其他环境，禁止泄露凭证或公开数据。
- 保留原 H0/A831/Phase 1B/Phase 1C 代码、配置、权重和评分只读，后续阶段严格隔离在独立目录下，单文件单写者。
- Worker 不提交 Git、不改共享状态（`AGENTS.md` / `PROGRESS.md` / `PROJECT_STATE.json` / `HANDOFF.md` 由 A 原子维护）。
- 强制使用 Orca 原生 Orchestration（真实 Run/Task/Worker/Dispatch），不得单会话模拟角色。
- 明确额度耗尽即全局暂停（`PROJECT_STATE.json` 置为 `PAUSED_QUOTA`），安全完成原子操作并通知 A；发现 `PAUSING` / `PAUSED_QUOTA` / `PAUSED_USER` 即停止新工作。不得静默切换未经指定的模型。

## 当前角色分工与模型限制
- **A — 总指挥**：Gemini Neon High。负责科研路线、实验设计、任务拆分、Orca 调度、GPU 预算、结果验收、Git 与状态维护及最终报告。
- **B — 主力工程师**：Claude Code + DeepSeek V4.1 Flash（`deepseek-v4.1-flash[1M]`），`--permission-mode auto`，effort 仅允许 `xhigh` / `max`，支持时开启 UltraCode。独占 GPU 及 `.conda/acp` 写入权限。
- **C — 常规开发与代码审查**：Antigravity Gemini Helium High（`gemini-helium`，备选 `gemini-4-hydrogen` high）。负责数据分析、轨迹分析、测试、可视化与独立审查（CPU-only）。
- **D — 高级工程辅助**：Codex GPT-6.3 Astra Medium（`gpt-6.3-astra`，effort `medium`），仅在棘手工程问题或高级代码复核时调用。
- **E — 科研审查专家**：Antigravity Claude Opus 5.5 Medium（`claude-opus-5-5`，effort `medium`；不使用 Sonnet）。
- **Cursor**：不使用。

## Phase 1C 归档状态（2026-12-26 完成）
- Phase 1C `seed=43` 跨随机种子 4000 轮 A/B 复验已完成，并通过独立数据审计（[t4_final_audit.md](artifacts/phase1c/T4_review/t4_final_audit.md)，`PASS_WITH_NOTES`）及独立科研审查（[t4_scientific_review.md](artifacts/phase1c/T4_review/t4_scientific_review.md)，`GO with guardrails`），详见 [docs/phase1c_report.md](docs/phase1c_report.md)。
- 4000 轮 `12×32` `robust` 终评（seed 43，A43 → B43）：Train-8 **P1 `0.5333 → 0.5862`（`+0.0529`）**、**P2 `0.3398 → 0.3984`（`+5.86 pp`）**、**strict `0.3086 → 0.3438`（`+3.52 pp`）**；Unseen-4 **P2 `0.0313 → 0.0703`（`+3.91 pp`）**、P1 `0.4723 → 0.4179`（`-0.0544`）。
- 跨两种子（42 & 43）均值：**Train-8 `ΔP1 = +0.1097`**（`[+0.0529, +0.1666]`）、**`ΔP2 = +14.45 pp`**（`[+5.86, +23.05] pp`）；方向一致且过线，但幅度收窄、`831`/`846` 具高种子分岔方差（B43 `831=0/32`, `846=2/32`）。
- 本轮实际消耗 GPU **`25,151.89 秒`（`6.9866 卡时`）**，项目累计 GPU **`141,132.54 秒`（`39.2035 卡时`）**；Phase 1C 服务器租用挂钟时长另行记录于 [artifacts/phase1c/budget_ledger.json](artifacts/phase1c/budget_ledger.json)。
- 本轮已停机归档（`COMPLETED`），**严禁在用户明确批准前启动 Phase 2 深度图训练、seed 44、Stage 2/3 或 863 动作全量扩训**。
