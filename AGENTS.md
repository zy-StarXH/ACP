# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。历史 Phase 0、Phase 1 (H0)、Phase 1 诊断、A831、Phase 1A 与 **Phase 1B** 均已结束归档，禁止擅自重跑历史任务。

## 公共工程规范
- 项目根：`/root/gpufree-data/ACP`
- 每个项目终端先执行：`cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`，复用 `.conda/acp`。
- 所有下载、缓存、临时文件留在项目盘，磁盘至少保留 5 GiB，不改 HOME、系统、认证或其他环境，禁止泄露凭证或公开数据。
- 保留原 H0/A831/Phase 1B 代码、配置、权重和评分只读，后续阶段严格隔离在独立目录下，单文件单写者。
- Worker 不提交 Git、不改共享状态（`AGENTS.md` / `PROGRESS.md` / `PROJECT_STATE.json` / `HANDOFF.md` 由 A 原子维护）。
- 强制使用 Orca 原生 Orchestration（真实 Run/Task/Worker/Dispatch），不得单会话模拟角色。
- 明确额度耗尽即全局暂停（`PROJECT_STATE.json` 置为 `PAUSED_QUOTA`），安全完成原子操作并通知 A；发现 `PAUSING` / `PAUSED_QUOTA` / `PAUSED_USER` 即停止新工作。不得静默切换未经指定的模型。

## 当前角色分工与模型限制
- **A — 总指挥**：Gemini Neon High / Helium。负责科研路线、实验设计、任务拆分、Orca 调度、GPU 预算、结果验收、Git 与状态维护及最终报告。
- **B — 主力工程师**：Claude Code + DeepSeek V4.1 Flash（`deepseek-v4.1-flash[1M]`），`--permission-mode auto`，effort 仅允许 `xhigh` / `max`，支持时开启 UltraCode。独占 GPU 及 `.conda/acp` 写入权限。
- **C — 常规开发与代码审查**：Antigravity Gemini Helium High（`gemini-helium`，备选 `gemini-4-hydrogen-high`）。负责数据分析、轨迹分析、测试、可视化与独立审查（CPU-only）。
- **D — 高级工程辅助**：Codex GPT-6.3 Astra Medium（`gpt-6.3-astra`，effort `medium`），仅在额度可用时调用。
- **E — 疑难科研专家**：Antigravity Claude Opus 5.5 Medium（`claude-opus-5-5-medium`，不使用 Sonnet）。
- **Cursor**：暂不主动调用。

## Phase 1B 归档状态（2026-12-26 完成）
- Phase 1B 小规模 8 动作 Stage 1 高程图基线与 RWIS（`α=0.5`）单变量对照实验已完成并独立审计通过（`PASS_WITH_NOTES`，详见 [docs/phase1b_report.md](docs/phase1b_report.md)）。
- 4000 轮 `12×32` `robust` 终评（seed 42）：Train-8 **P1 `0.5045 → 0.6711`（`+0.1666`）**、**P2 `0.2930 → 0.5234`（`+0.2305`）**；Unseen-4 **P2 `0.0313 → 0.1797`（`+0.1484`）**。
- 本轮实际消耗 GPU **`28,232.63 秒`（`7.8424 卡时`）**，项目累计 **`115,980.65 秒`（`32.2168 / 36.0 卡时`）**，剩余 **`13,619.35 秒`（`3.7832 卡时`）**。
- 本轮已停机归档（`COMPLETED`），**严禁在用户明确批准前启动 `seed 43` 复验、深度图训练、Stage 2/3 或 863 动作全量重训**。
