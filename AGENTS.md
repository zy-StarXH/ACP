# ACP-MBRL-Depth
项目根 /root/gpufree-data/ACP。入组考核，目标为复现 ACP 并研究 MBRL 和深度输入。本阶段只部署与验收，不训练，不改算法。第三方已有实现明确标注。
先读本文件、PROGRESS.md、PROJECT_STATE.json、最近日志、Git 状态和未完任务，检查进程和证据再续跑。每个 shell 先 cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh。所有新增内容留在项目内，不改 HOME、系统、认证或其他环境。下载先预算含解压及并发写入，保留 5 GiB。禁止泄露凭证或公开数据。
A 负责 Git、状态、调度和报告。B 独占 .conda/acp 依赖写入，负责环境、仿真和联合测试。C 独占数据、统计和动作可视化。D 独立只读复测。Worker 不提交、不改共享状态。每个关键检查点写 logs/workers/角色名.log。只用真实证据。
明确额度耗尽即全局停止新工作，安全完成原子操作，保存进度并通知 A，禁止换账号或模型。发现 PROJECT_STATE.json 为 PAUSING、PAUSED_QUOTA 或 PAUSED_USER 即安全暂停。仅用户或 Bot 恢复后核验额度和环境再继续。COMPLETED 不自动进入下一阶段。

用户指定 Cursor Opus 5.5 使用 Medium（claude-opus-5-5-medium），Grok 4.7 仍为 High。
