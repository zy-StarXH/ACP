# 项目概览
ACP G1，Conda、mjlab、MuJoCo Warp，单卡 4090。
## 需求清单
Phase 0 的 E01–E12，真实数据和独立审查，不训练。
## 进度追踪
见 PROGRESS.md 与 PROJECT_STATE.json。
## 关键决策
固定上游提交，使用项目内独立前缀和 Orca 终端。
## 问题记录
mjlab 标签依赖与 ACP 锁不一致，需定位兼容源码。
## 会话快照
首次启动，恢复入口见 AGENTS.md。

已启动 Run run_50383b8131ee。Cursor 原版需进程级 CURSOR_AGENT_GROK_HANDOFF=1 防止转到未登录客户端，已确认 High 和 Run Everything。B 与 C 的 Dispatch 见 PROJECT_STATE.json。

E06 通过。A 独立复算 3426 个本地 SHA-256 与下载清单一致，所有文件 MD5 与远端 ETag 一致，见 artifacts/phase0/dataset/etag_check.json。SHA-256 为下载时本地生成。E09 只有接触轨迹，E07 和真实 G1 回放待 B 环境就绪。
