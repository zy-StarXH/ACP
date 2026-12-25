# A831 monitor/launcher 离线修复补丁与测试（角色 E，CPU only）

仅写 `artifacts/A831/E/monitor_fix/`。未修改 `artifacts/A831/B/` 已审源码、`PROJECT_STATE`、运行中进程或 Git；未运行真实通知（测试全部用 fake `subprocess.run` 与不存在的 fake orca 路径）。补丁未应用到 B 源码，需 A/B 复核后自行决定应用；当前评估不受影响。

## 文件

| 文件 | 说明 |
|---|---|
| `monitor_a831.py.patch` | 对 `artifacts/A831/B/monitor_a831.py` 的最小独立 unified diff（`patch -p1`） |
| `a831_launch.py.patch` | 对 `artifacts/A831/B/a831_launch.py` 的最小独立 unified diff（`patch -p1`） |
| `original/` | 两个已审源文件的只读快照（用于旧版失败测试与 diff 校验；sha 与当前 B 源一致） |
| `patched/` | 应用补丁后的完整副本（测试新版使用；未覆盖 B 源） |
| `test_offline.py` | CPU 离线测试（旧版 vs 新版；无 GPU、无真实通知、临时目录只在 `test_work/` 并在通过后清理） |
| `offline_results.json` / `test_offline.log` | 实测结果与日志（`ok=true`，`old_fails_new_passes=true`） |
| `legacy_monitor_selftest_patched.json` | B 原有 `tests/monitor_selftest.py` 加载 patched monitor 的兼容性结果（8/8 通过） |

源哈希：
- original/current B `monitor_a831.py` = `e8fe79509b5cedbaddda3a2bac28f0d555d064593d91feb3ea41aa46ba7faba7`
- original/current B `a831_launch.py` = `e4d0583633b3f1e1cb291092135f209dd9c716d953488b26554d58a39799488d`
- patched `monitor_a831.py` = `0b09e5c1c035fd6d8b05999050818f0a0f15cee0814e8bd6ac12739d37284dbe`
- patched `a831_launch.py` = `cb960c1b0c5d9c6152591a00bbc161bdc6ce59650cd790757eea33e424c273be`

## 补丁内容（最小改动）

### `monitor_a831.py`

1. **poll 返回值反转**：`poll()` 原来 `return not (not alive and self.exit_seen)`，训练存活时返回 `True`，`run()` 一轮即退出。改为 `return bool((not alive) and self.exit_seen)`；存活轮询继续，进程退出处理后返回 `True` 结束。
2. **Orca rc0 仍含额度警告**：`_notify()` 对 `stdout/stderr` 不区分大小写检测 `stopped at its usage limit`（参考 `B/run/notify_log.jsonl` 的实际 rc0 `warnings="Queued. ... stopped at its usage limit ..."`）。命中时：
   - `sent=False`、`delivery="quota_limited"`、`error_kind="quota_limit"`、`retryable=False`；
   - 不写入 `sent` 去重表，改记入 `notify_state.quota_limited_events`，同一事件不重复调用/刷屏；
   - 原子写入暂停标记 `pause_marker.json`（`atomic_json`：临时文件 + `os.replace`），`reason="orca_usage_limit"`，带 `notify_event/notify_kind/subject/orca_exitcode/stdout_tail/stderr_tail`。
3. **网络错误与额度区分**：`subprocess.TimeoutExpired` / `OSError` / 非零退出且 stdout+stderr 含 network/connection/timeout/unreachable 等提示 → `delivery="network_error"`、`error_kind="network_error"`、`retryable=True`、不写暂停标记、下一轮可重试；其他非零为 `orca_error`；其他异常为 `notify_error`；正常 rc0（无额度短语）→ `sent=True`、`delivery="sent"`。`no_orca` 行为保留为 `delivery="orca_disabled"`。
4. **明确额度 → 原子暂停标记**：`PROJECT_STATE` 为 `PAUSED_QUOTA`、`pause_reason=PAUSED_QUOTA` 或 `quota_exhausted_agent` 非空时，除原有 pause alert/SIGINT/通知外，先原子写 `pause_marker.json`（`reason="project_state_quota"`）。`status.json` 增加 `quota_limited_events` 与 `pause_marker` 摘要。
5. 保留原有预算/暂停/日志解析/告警/去重语义；原有 `tests/monitor_selftest.py` 在 patched 副本上 8/8 通过（`legacy_monitor_selftest_patched.json`）。

### `a831_launch.py`

1. 新增 `read_pause_marker(evidence_dir)` 与 `stop_for_pause_marker(...)`；标记路径为 `<evidence_dir>/pause_marker.json`，即默认 `artifacts/A831/B/run/pause_marker.json`。
2. **启动前优先检查**：`check_preconditions()` 第一项读取暂停标记；存在则把 `explicit pause marker present (priority check): ...` 作为 `errors[0]`（先于 `PROJECT_STATE`/GPU/进程检查）并拒绝启动；`info["pause_marker"]` 记录内容。
3. **运行循环优先检查**：execute 主循环在 `PROJECT_STATE`/预算检查之前先调用 `stop_for_pause_marker`；命中则一次 `SIGINT` 训练 pgid（安全停机，不直接 SIGKILL；原有硬限 SIGKILL 兜底保留）、写 `worker.log` 的 `PAUSE MARKER ... SIGINT`、原子更新 `launch_meta.json` 记录 `pause_marker_stop_*`，并避免重复发送；最终 `launch_meta.json`/`budget.json` 增记 `pause_marker_stopped` 与 `pause_marker_stop_sigint_sent`。
4. 未改变正常启动、预算软停、hook 隔离、锁和拒绝重复逻辑。

### 暂停标记格式（`pause_marker.json`）

```json
{
  "kind": "a831_pause_marker",
  "reason": "orca_usage_limit",
  "source": "monitor_a831",
  "ts": 0.0,
  "ts_iso": "...",
  "monitor_pid": 0,
  "training_pid": 0,
  "evidence_dir": "/root/gpufree-data/ACP/artifacts/A831/B/run",
  "notify_event": "training_completed_3000",
  "notify_kind": "handoff",
  "subject": "...",
  "orca_exitcode": 0,
  "stdout_tail": "...stopped at its usage limit...",
  "stderr_tail": "",
  "note": "explicit quota signal; launcher must check this marker first and stop training safely"
}
```

## 离线测试（实测 CPU）

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python artifacts/A831/E/monitor_fix/test_offline.py
```

结果：`offline_results.json` `ok=true`、`old_fails_new_passes=true`、`source_unchanged_vs_snapshot=true`、`patch_apply.ok=true`；`real_orca_invoked=false`；临时目录已清理。

| 场景 | 旧版 | 新版 |
|---|---|---|
| 正常多轮后退出 (`normal_multi_round_exit`) | 1 轮（alive=True）即返回 True 退出，最终状态未退出/无完成通知，失败 | 存活 3 轮均返回 False 继续轮询，第 4 轮进程退出/exitcode 0/passive completed 后返回 True，状态与通知正确，通过 |
| Orca rc0 + 额度警告 (`notify_quota_rc0`，stdout 取自真实 `B/run/notify_log.jsonl`) | `sent=True`，无暂停标记，失败 | `sent=False`、`delivery=quota_limited`、`error_kind=quota_limit`、单次调用/日志、原子写 `pause_marker.json` 且无 `.tmp`，进入 `quota_limited_events`，通过 |
| 网络超时后恢复 (`notify_network_timeout_then_ok`) | 无网络分类/不可重试区分，失败 | 第一次 `network_error`+`retryable=True`+无标记；第二次重试 rc0 成功 `sent=True`；通过 |
| 非零网络错误 (`notify_network_nonzero`) | 无网络分类，失败 | `delivery/error_kind=network_error`、`retryable=True`、无标记，通过 |
| 正常 rc0 (`notify_normal_ok`) | 通过 | 通过；`sent=True`、无标记 |
| `PROJECT_STATE=PAUSED_QUOTA` / `quota_exhausted_agent` (`state_paused_quota`/`state_quota_agent`) | 不发暂停标记，失败 | 写 `pause_marker.json` (`reason=project_state_quota`) + SIGINT + pause 状态，通过 |
| 启动器启动前检查 (`launcher_marker_priority_running` / `_pausing`) | 无标记检查（RUNNING 时 ready=True），失败 | 标记错误为 `errors[0]`（在 state 错误之前），`info.pause_marker.reason=orca_usage_limit`，拒绝启动，通过 |
| 启动器停机 helper (`launcher_marker_stop_helper`) | 无 helper，失败 | 仅向 fake pgid 发送一次 SIGINT、记录 worker.log、原子更新 meta、无 `.tmp`，通过 |
| 静态顺序 (`launcher_priority_static`) | 缺失，失败 | precondition 标记检查在 state 之前；循环标记检查在 state/budget 之前，通过 |
| 补丁应用 (`patch_apply`) | — | 两份 patch 在临时副本上 `patch -p1` 干净应用且结果 sha 等于 `patched/`，通过 |

## 应用/复核（不在本任务执行）

```bash
cd /root/gpufree-data/ACP
patch -p1 --dry-run < artifacts/A831/E/monitor_fix/monitor_a831.py.patch
patch -p1 --dry-run < artifacts/A831/E/monitor_fix/a831_launch.py.patch
# 复核后由 A/B 决定是否实际应用（会改已审 B 源码；需同步更新哈希/证据）
```

测试验证了在临时副本应用后与 `patched/` 哈希一致；本任务未对 B 源执行实际 patch，未改 Git/状态，也未影响当前运行中的评估。
