# ACP 新会话交接

**截至 2026-12-25 15:18（北京时间），Phase 1 高程图 Tracker 基线、诊断和实验 A 已归档。当前状态 COMPLETED，实验 A 的科研判定为待确认。等用户新指令。** 新会话只做恢复核对，历史授权均已用完。

## 研究结论与证据

目标是建立可复现的 G1 全身跟踪基线，后续研究基于模型的强化学习（MBRL）和深度感知。当前采用第三方 InstinctMJ ACP + SuperMimic，结果不能等同于原作者 PPO 复现。

- [Phase 0](docs/phase0_report.md) 和 [训练链路补验](docs/phase0_supplement.md) 已完成环境、863 条动作与 815 块地形、GPU 仿真、参数更新和配对权重续训验证。四地形仅用于历史冒烟。
- [H0 报告](docs/phase1_report.md) 和 [独立审查](artifacts/phase1/review/final.md) 记录 seed 42、2048 环境、30000 轮。全量已见动作 robust 成功 825/6904（11.95%），固定 55 条为 73/440（16.59%）。训练完成，尚不足以进入 Stage 2。
- [单动作 A831 报告](docs/experiment_A831.md) 和 [40 回合明细](artifacts/A831/A/episodes.csv) 记录只允许抽取 831、地形 1045，保留完整布局，从零训练 3000 轮。三个千轮节点从片头成功 0、0、3 次，各 8 回合，末档严格成功 2/8。同协议 H0 的 3000 和 30000 轮均 0/8。A 与 H0 初态及扰动不同，不能逐回合归因。
- A3000 有 6/8 双踝投影在箱内且连续支撑至少 5 帧，边界放宽 3 cm 则为 7/8，差在回合 4。仅 3/8 站到片尾。另有 3 次明确落箱后失败、1 次箱边失稳、1 次早跳。见[轨迹与图表](artifacts/A831/C/analysis/report.md)、[采样审查](artifacts/A831/D/review_train.md)、[评分审查](artifacts/A831/D/review_eval.md)。

## 版本与恢复资产

项目根为 /root/gpufree-data/ACP，分支 experiment/a831-seed42。交接前归档提交 0147567，A831 训练采样修订 66df49c。InstinctMJ 从 a79a540 到 bfe11a7，mjlab 从 447b0ed 到 ffdc192。两子仓核对时干净。A831 通过进程内 hook 限制采样，首次重置和 ReturnBins 重算都会写回权重，单改首次分配会失效。评估隔离训练 hook。

| 权重目录 | 核验 |
|---|---|
| [H0](experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/) | 30 对文件齐全，3000、30000 轮对照与[预检哈希](artifacts/A831/A/preflight.json)一致 |
| [A831](experiments/phase1/A831_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-23_21-53-28_g1AcpTrackV1_supermimic/) | 1000、2000、3000 三对与[训练记录](artifacts/A831/B/run/completion_report.json)哈希一致 |

每个节点必须保留同轮 model_N.pt、acp_state_N.pt 和目录内 params/ 配置。续训缺完整回放池和随机状态。保留全部原件。另见 [H0 启动记录](artifacts/phase1/train/launch_meta.json)、[A 配置差异](artifacts/A831/B/evidence/config_diff.json)和[已校验的 A 证据包](artifacts/A831/ACP_A831.zip)。

## 排查边界及下一步

[诊断报告](docs/phase1_diagnosis.md)在抽检范围排除了脚与骨盆终止阈值算错、高程原点和方向错误、COM 重算补丁造成可测动力学差异。H0 有全局采样覆盖，缺少 831 历史连续曝光计数。六动作关闭动作噪声后 9/48 变为 8/48，第 47 步后随机流分叉，唯一翻转无法单独归因。多任务冲突、准备段覆盖、长时模型误差及落地初态影响均待验证。单动作结果不能解释全量低分。

1. **再次使用后台监控前**核验暂停链路。原监控退出后由临时脚本接管，137.8 秒空档在首次采集前。Orca 额度耗尽时 8 次通知返回码为 0 且正文提示排队，项目状态仍为 RUNNING，训练未按约定暂停。详见[原始通知](artifacts/A831/B/run/notify_log.jsonl)。[候选补丁](artifacts/A831/E/monitor_fix/README.md)仅离线验证，10 个回归场景通过，未应用。验收应以模拟限额能阻止新任务、完整轮配对存档可加载、状态与 PID 可恢复、网络错误不误停及恢复不重复为准。SIGINT 停机本身不能证明已保存。
2. **获授权后唯一建议**是冻结 A3000，比较片头和参考第 65 帧起步。先验姿态、速度、接触和历史缓存，再按原协议分别报告第 95 帧及片尾存活、骨盆水平误差、脚部超限。中途起步明显改善支持检查落地前累积偏差，否则优先查落地后跟踪。两种起点的物理状态和历史不同。原 A 初步通过仍要求连续两个节点各至少 6/8，诊断不能替代验收。

## 资源、人员和防重复

- [预算账本](artifacts/A831/B/eval/eval_sequence_ledger.json)含训练 7338.60 秒、评估 1154.99 秒。A 共 8493.58/9360 秒，余 866.42 秒。项目按历史估计 78329.94 秒加 A，累计约 24.12/36 卡时，余约 **11.88 卡时**。余量不构成新授权。
- RTX 4090，数据盘剩约 32 GiB。核对时无 GPU 计算进程，项目训练、监控和评估 PID 均已退出。Orca 1.4.310，历史 run_cabe7fa23821 无活动 Worker。B 训练和评估、C 轨迹、D 复核、E 评估入口及监控补丁均已完成。详见 [状态与派发记录](PROJECT_STATE.json)。
- Orca 的 44 个任务中 43 项完成。历史 task_84053e0ec815 仍显示 blocked，断线后由 task_189097ad92ab 和 task_e911c377c233 完成，勿重试。早期 Claude Full access 启动失败也已由 auto 模式解决。保留终端不代表任务在跑。
- 新会话先读 [AGENTS.md](AGENTS.md)、[进度](PROGRESS.md)、状态、[最近评估日志](artifacts/A831/B/eval/logs/orchestrator.log)和 Git 状态，核对磁盘、进程、锁、额度及完成证据。每个 shell 先执行 `cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`，复用 .conda/acp。下载、缓存、临时文件仅留项目盘。禁止自动安装、重下、重训、重评、启动实验 B/C、Planner、Stage 2/3 或深度改造。
- 新任务用原生 Orca，先查本机帮助和 orchestration skill。Codex A 统筹、核验、提交和原子更新状态。B 为 Claude Code DeepSeek V4.1 Flash Max，auto 模式，独占 GPU 和环境写入。C 用已登录 Cursor Grok 4.7 High，D 用 Cursor Opus 5.6 Medium 独立只读复核，Cursor 使用 Run Everything。E 为 Claude Code CPU 助手。单文件单写者，子任务也经 Orca。仅 Grok 额度耗尽时按用户指令转交 Claude Code DeepSeek 同配置。其他明确限额全局安全暂停，保存进度，等待用户或 Bot 恢复。
