# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。历史 Phase 0、Phase 1 (H0)、Phase 1 诊断与 A831 均已结束归档，禁止重跑历史任务。

## 公共工程规范
- 项目根：`/root/gpufree-data/ACP`
- 每个项目终端先执行：`cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`，复用 `.conda/acp`。
- 所有下载、缓存、临时文件留在项目盘，磁盘至少保留 5 GiB，不改 HOME、系统、认证或其他环境，禁止泄露凭证或公开数据。
- 保留原 H0/A831 代码、配置、权重和评分只读；本轮输出严格隔离在 `artifacts/phase1a/` 下对应子目录，单文件单写者。
- Worker 不提交 Git、不改共享状态（`AGENTS.md` / `PROGRESS.md` / `PROJECT_STATE.json` / `HANDOFF.md` 由 A 原子维护）。
- 强制使用 Orca 原生 Orchestration（真实 Run/Task/Worker/Dispatch），不得单会话模拟角色。
- 明确额度耗尽即全局暂停（`PROJECT_STATE.json` 置为 `PAUSED_QUOTA`），安全完成原子操作并通知 A；发现 `PAUSING` / `PAUSED_QUOTA` / `PAUSED_USER` 即停止新工作。不得静默切换未经指定的模型。

## 当前角色分工与模型限制（Phase 1A 生效）
- **A — 总指挥**：Gemini Neon High（`gemini-4-neon-high`）。负责科研路线、实验设计、任务拆分、Orca 调度、GPU 预算、结果验收、Git 与状态维护及最终报告。
- **B — 主力工程师**：Claude Code + DeepSeek V4.1 Flash（`deepseek-v4.1-flash[1M]`），`--permission-mode auto`，effort 仅允许 `xhigh`（常规）与 `max`（复杂），根据任务实际情况决定是否开启 UltraCode（开启时通过 `--settings '{"ultracode": true}'` 并核验实际生效状态）。可并行派发多个 DeepSeek Worker，指定主 Worker 独占 GPU 及 `.conda/acp` 写入权限，其余 B Worker 仅 CPU（`CUDA_VISIBLE_DEVICES=""`）。
- **C — 常规开发与代码审查**：Antigravity Gemini Helium High（`gemini-helium-high`，备选 `gemini-4-hydrogen-high`）。负责数据分析、轨迹分析、测试、可视化与独立审查（CPU-only）。
- **D — 高级工程辅助**：Codex GPT-6.3 Astra Medium（`gpt-6.3-astra`，effort `medium`），仅在 Codex 额度可用时调用。负责复杂代码实现、跨模块排错和关键技术复核（CPU-only）。
- **E — 疑难科研专家**：Antigravity Claude Opus 5.5 Medium（`claude-opus-5-5-medium`，不使用 Sonnet）。按需短时调用，负责重大科研决策、MBRL 算法、世界模型、复杂 Bug 及实质性技术分歧。
- **Cursor**：暂不主动调用。

## Phase 1A 归档状态（2026-12-25 完成）
- Phase 1A 诊断与方案设计（T1 F0/F65、T2 上游差异与 `paper` 模式核查、T3 Phase 1B 方案与 Opus 5.5 审查）已完成并归档（见 [docs/phase1a_report.md](docs/phase1a_report.md)），实际新增 GPU 用时 **924.495 / 3600 秒**（0.257 卡时），项目累计余约 **11.626 卡时**。
- 本轮诊断授权已结束（`COMPLETED`），**严禁在用户明确批准前启动 Phase 1B 训练、额外 GPU 评估、购买算力或 Stage 2/3 / 深度训练**。
