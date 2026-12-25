# ACP-MBRL-Depth

新会话先读 [HANDOFF.md](HANDOFF.md)。下文授权按时间归档，H0、诊断和 A831 均已结束。当前 D 使用 Opus 5.6 Medium，等待用户明确指令。

项目根 /root/gpufree-data/ACP。用户已授权 Phase 1 高程图 H0_S1_HeightMap_Seed42 全量性能测试及一次 30000 轮正式训练、评估和视频，建议总预算36 GPU小时。禁止使用四地形、测试权重、改算法、深度或 Stage 2/3。
先读本文件、PROGRESS.md、PROJECT_STATE.json、最近日志、Git 状态和未完任务，检查进程和证据再续跑。每个 shell 先 cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh。所有新增内容留在项目内，不改 HOME、系统、认证或其他环境。下载先预算含解压及并发写入，保留 5 GiB。禁止泄露凭证或公开数据。
A 负责 Git、状态、调度和报告。B 独占 .conda/acp 依赖写入，负责环境、仿真和联合测试。C 独占数据、统计和动作可视化。D 独立只读复测。Worker 不提交、不改共享状态。每个关键检查点写 logs/workers/角色名.log。只用真实证据。
明确额度耗尽即全局停止新工作，安全完成原子操作，保存进度并通知 A，禁止换账号或模型。发现 PROJECT_STATE.json 为 PAUSING、PAUSED_QUOTA 或 PAUSED_USER 即安全暂停。仅用户或 Bot 恢复后核验额度和环境再继续。COMPLETED 不自动进入下一阶段。

用户指定 Cursor Opus 5.5 使用 Medium（claude-opus-5-5-medium），Grok 4.7 仍为 High。

Phase 1 由 B 独占 GPU 执行性能测试、训练与监控。A 不接手 Worker 任务，负责决策、核验、状态与报告。Claude 必须以 --permission-mode auto --model 'deepseek-v4.1-flash[1m]' --effort max 在 Orca 终端启动，再用 worker-start --terminal 派发，核实 auto mode on。Cursor 使用已登录原版及 Run Everything。

Phase 1 已验收归档。仅授权的一次 30000 轮训练和 8 组评估均已完成。已有结果见 docs/phase1_report.md。不得由恢复流程再次启动训练、评估、Stage 2 或深度改造。等待用户下一阶段指令。

2026-12-23 新授权仅限 Phase1 诊断，允许 H0 30000 配套权重最多六条动作配对评估与必要推理，禁止训练和全量重评。B 独占 GPU，新增上限10800秒。各人只写 artifacts/phase1_diagnosis/ 个人子目录，A 统一状态和提交。原始文件只读。遇额度耗尽全局暂停。

Phase 1 诊断完成。状态和报告已归档。A–D 对照训练仅为设计，必须等用户新授权，恢复时不得重跑。

2026-12-23 仅授权 A831_S1_HeightMap_Seed42 从零一次，2048 环境，最多 3000 轮，全部 GPU 操作累计硬限 9360 秒。禁止其他训练。B 独占 GPU，C Grok 4.7 high 仅 CPU（Grok 额度耗尽时按用户最新指令由 Claude Code DeepSeek V4.1 Flash Max 接替 C），D Cursor Opus 5.6 medium 独立 CPU 审查。其他额度限制按原规则暂停。各角色仅写 artifacts/A831/个人目录，B另可写 experiments/phase1/A831_S1_HeightMap_Seed42。A 统一状态与版本。H0 只读。详见各 spec.md。
