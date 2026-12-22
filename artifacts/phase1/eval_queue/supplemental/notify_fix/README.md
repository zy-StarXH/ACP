# p1robust_notify.py 最终汇总补证分支离线修复与回归

日期：2026-12-22（Asia/Shanghai）
范围：仅 CPU 离线修复 `scripts/p1robust_notify.py` 的最终汇总判断并写离线正反回归证据到本目录；未重新发送实际通知、未改原记录、未重跑评估/训练、未改共享状态或 Git 提交。

## 1. 问题

- 原通知器 PID 200778 在队列 02–08 全部 completed 且首组 01 有补证时，最终仍发送 `queue_final_failed`（msg_029ad812c1c7，13:39）。
- 原因：`_final_handoff()` 的补证分支写死 `meta.get("status") == "completed"`；但保留的 attempt1 `results/01_fixed_1000/step.json` 状态为 `"failed"`（由已知缓存覆盖错误导致 validation false，exitcode 仍为 0），因此正常补证场景被误判为失败。同时旧 `self.supp_ok` 仅检查补证 JSON 的 `ok` 布尔，未严格校验补证完整性与“仅已知缓存覆盖错误且其他失败不放行”的边界。

## 2. 修复（严格门控，不改变原记录/校验标准）

- 新增 `validate_supplement_bundle(supp_dir, step_dir)`：严格校验 6 个补证文件存在、`ok=True`、6 个 components 全 True；首组 440 回合/55 clips/per-clip 8/上游四项 rate 有限；trajectories 55/55、坏数组 0、<1GiB、样本正；outcomes 合计 440；cache 独立证据 10 个检查全 True、PID198368 零读取覆盖取证、日志首载行 lossless True 且哈希与独立解析一致；capture_audit rc0/ok/complete/no errors/55 clips/440 episodes/轨迹通过；capture_summary；upstream 四段 ok；`original_failed_state_manifest.json` 所列原 01 文件当前 size/sha256 全部匹配（确保补证完整且原文件未被改）。
- 新增 `first_group_supplement_eligible(supp_dir, step_dir, meta, val)`：仅允许原始 `meta.status == "failed"`（修复原要求 completed 的误报）且 **exitcode 为 int 0**、`timed_out is False`、`pause_detected is None`、`queue_signal is None`、`validation_ok is False`、无其他 error；原始 `validation.json.ok is False` 且 `errors` 恰为三条已知缓存覆盖错误（`cache lossless_verified=None`、`cache canonical parse hashes missing/different`、`cache misses<1 (first load not recorded)`，数量/集合严格一致）；raw/log/seed/aggregate 四段 ok=True；metadata_cache 为 `ok=False`、hits/misses/total=0、lossless None、log_marker True 的零读取覆盖取证；coverage 精确（55 clips / 440 episodes / 未完成0 / 4 batches）；补证 bundle 完整且采集/轨迹通过。任何超时、暂停、信号、非零 exit、其他验证错误、缺失/篡改补证、采集或轨迹失败均拒绝放行。
- `Notifier.__init__` 仅在严格门控通过时将 01 标记为补证完成；`_final_handoff` 改用纯函数 `_compute_final_summary(qs)`：01 仅走上述严格门控，02–08 仍要求原始 `status=completed` + `validation.ok=True`；全部 8 步通过且 queue status=completed 才判 completed。保留原记录不变。

## 3. 离线正反回归（`offline_regression_results.json`）

命令（CPU-only，只读真实原件；测试 monkeypatch 禁止 `subprocess.run`/`send_orca`/`save`/`log`/`atomic_json`）：

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
python artifacts/phase1/eval_queue/supplemental/notify_fix/run_offline_regression.py
```

结果：`ok=true`。

- 正向 2/2 通过：
  1. 真实保留的 01（`meta.status=failed`、exitcode=0、三条已知缓存错误 + 完整补证）通过严格门控（修复前因要求 completed 失败）。
  2. 真实 `queue_state.json`（02–08 completed）+ 真实 8 步结果通过 `_compute_final_summary`：`all_ok=true, completed=true, supplement_used=true`，8 步全 ok。
- 反向 56/56 全部拒绝/判失败（无放行）：
  - 原始 meta 情形：status completed/timeout/paused_stopped/signal_stopped、exitcode 1/False、timed_out True、pause_detected、queue_signal、validation_ok True、validation_errors 多/少、error 字段、非零 etc；
  - 原始 validation 情形：ok True、额外非缓存错误、缺已知错误、raw/log/seed/aggregate 任一 false、metadata_cache ok True/hits 1/log_marker False、coverage 不匹配；
  - 补证/证据篡改情形：supp ok False、任一 components False、episodes 439、clips 54、capture/traj audit false、traj 文件54/坏数组1/超1GiB、outcomes 非440、overall 非有限、缺报告文件、cache 条件 false、覆盖 PID 改写、首载行清空、capture_audit ok/errors/episodes/traj、capture_summary 不符、upstream ok/aggregate 不符、manifest 缺必需文件/哈希不匹配/文件数不符；
  - 最终汇总负向：01 meta timeout、exitcode1、validation 额外错误、补证无效(`supp_ok=False`)、另一正常步骤(02)失败 → completed/all_ok 均 false。
- 原记录未改动：测试前后对真实 `notify/{state.json,log.jsonl,daemon.log}`、`queue_state.json`、`results/01_fixed_1000` 原件（step/validation/cache/raw/capture manifest/episodes）、`supplemental/01_fixed_1000` 补证文件的 size/sha256 快照完全一致（`original_records_unchanged=true`）；未发送任何实际通知（`notifications_sent=false`）、未调用 subprocess（`subprocess_calls=false`）、未启动评估/训练。

## 4. 产物

- `run_offline_regression.py`
- `offline_regression_results.json`（含逐条正向/反向案例、失败检查项、原记录哈希不变证明）
- `README.md`（本文件）
- 修改代码：`scripts/p1robust_notify.py`（未提交；未改 `notify/` 历史状态、结果或补证原文件）
