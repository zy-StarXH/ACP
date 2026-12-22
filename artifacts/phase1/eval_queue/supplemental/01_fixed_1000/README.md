# Attempt1 首组 01_fixed_1000 缓存证据覆盖：排查、修复与补充验证

日期：2026-12-22（Asia/Shanghai）
范围：原 B 在 A 授权下修复非评估子进程缓存记录覆盖；只读保留原失败现场、原始结果与历史状态；继续串行评估 02–08（不重复 01、不重启训练、不改 C 脚本/上游/评分/共享状态、不提交）。

## 1. 根因（已确认）

- 首组评估子进程 PID **196630** 正常 exit 0；原始上游 JSON、seed sidecar、聚合、capture 均有效，唯一失败项为缓存校验：`metadata_cache_verification.json` 变成 PID **198368** 的零读取记录。
- 根因：`scripts/p1robust_queue.py::_run_aggregate()` 原先把 `_child_env(step)` 传给非评估子进程 `scripts/p1eval_aggregate.py`。该环境继承 `P1EVAL_META_CACHE_LOG=<step>/metadata_cache_verification.json` 与 `PYTHONPATH=artifacts/phase1/eval_queue/hook`，聚合 Python 启动加载 `sitecustomize.py`，atexit 无条件写同一路径；聚合进程不导入地形模块，故 `hits=0, misses=0, verification=null`，覆盖了评估 PID 196630 的 atexit 记录（文件 mtime 12:34:39.728，紧随评估 finish 之后）。

## 2. 修复（不影响模型/评分/评估命令）

1. `scripts/p1robust_queue.py` 新增 `_aggregate_env()`：对 `p1eval_aggregate.py` 清除 `P1EVAL_*`、`P1CAPTURE*`、`P1TRAIN_*`、`P1BENCH_*` 以及 `PYTHONPATH` 中的评估 hook 目录；`_run_aggregate()` 改用该环境。评估子进程仍使用原 `_child_env(step)`，保留 `P1CAPTURE=1`、`P1CAPTURE_TRAJ=1`、`P1CAPTURE_DIR` 未设置、`P1EVAL_META_CACHE_LOG` 与种子/参数完全不变。
2. `artifacts/phase1/eval_queue/hook/sitecustomize.py` 加固隔离：仅在实际发生首次 metadata 缓存 load（miss 分支）后才注册 atexit；`_write_log()` 在 `verification is None` 时直接返回，非评估进程即使继承环境也不会覆盖/写出缓存证据。原 lossless 双解析与校验标准不变（未放宽任何校验）。
3. CPU 回归验证（`supplemental/regression_attempt1_fix/regression_results.json`，`ok=true`）：
   - `_aggregate_env` 清除 P1EVAL/P1CAPTURE/P1TRAIN/P1BENCH 并从 PYTHONPATH 去除 hook；
   - 模拟旧式泄漏环境但无 metadata load 的进程退出后 sentinel 哈希完全不变；
   - 在注入 P1EVAL_META_CACHE_LOG/P1CAPTURE/PYTHONPATH hook 的环境下调用修复后的 `_run_aggregate()`，sentinel 不变且 bycat 正常生成、聚合退出码 0；
   - `CUDA_VISIBLE_DEVICES=""` CPU 正向测试真实 metadata 加载两次：`lossless_verified=True`、canonical SHA 相同、atexit 后 `hits=1, misses=1`；
   - `scripts/p1robust_queue.py --self-check` 全部通过（manifest/hook/select check/aggregate self-check/queue plan/synthetic validator）。

## 3. 原失败现场与历史状态（未改写）

- 原 `results/01_fixed_1000/` 内所有文件保持原样（`validation.json` 仍 `ok=false`，`step.json` 仍 `validation_ok=false`）；原始 `metadata_cache_verification.json`（PID198368 零读取）保留，未伪造/覆盖。
- `original_failed_state_manifest.json`：补充核查前后 01 目录全部文件哈希一致（含 55 个轨迹 npz）。
- 历史状态归档：`attempt1_archive/`（queue_state、queue_runs/20261222_122635、run_launch_meta、queue_run.log、queue_run.pid、notify 状态/日志、precheck、launch refused attempt1）、`artifacts/phase1/eval_queue/notify_attempt1/`（原通知器状态与日志，已停止）；原 `queue_run.log` 保留。
- 原通知器已发送：first_group ANOMALY `msg_dcd943c8debb`、queue_final_failed `msg_efef4aa5b4b7`；启动通知 `msg_3a84c48caaf8`。

## 4. 首组独立核验（440 回合、轨迹、上游分数）

- `supplemental_validation.json`：`ok=true`，由 `verify_01_fixed_1000.py` CPU-only 生成。
- 上游原始 JSON（`validation.json` 中 raw/log/sidecar/aggregate 各项原件复核均为 `ok=true`）：55 条 × 8 回合 = **440**，unfinished **0**，finished **440**；`overall`: survive **0.0**, success **0.0**, strict_success **0.0**, label_agreement **0.9295077800750733**；28 类聚合一致（clips55、episodes440、unfinished0）。
- Capture（`capture_audit.json` / `capture_summary.json`）：`manifest.complete=true`、`errors=[]`、`traj_requested=true`、`traj_enabled=true`、n_episodes=440、nq=30、23 joint_names；55 条逐动作计数均与上游 raw 完全一致（episodes=8、unfinished=0、survive/success/strict 率相等）；440 回合全部 `early_terminated`（steps min/median/mean/max = 2/49/54.42/236；终止原因计数见下）；`patch_check.strip_equals_original=true`、upstream SHA256 一致（无 capture 脚本问题，无需另派 C）。
- 轨迹（`capture/traj/`）：55/55 个 `motion_id` npz，共 24,383 样本，磁盘 6,470,226 B（原始估算 3,316,088 B ≈ 0.0031 GiB << 1 GiB）；440 段 `qpos/ref_frame/ref_frame_local/origin/root_pos/root_quat/joint_pos/steps/outcome/success` 形状/有限性/身份/与 capture 记录一致，0 个坏数组。
- 终止原因计数：`base_xy_too_far` 223、`foot_pos_too_far` 110、`base_pos_too_far` 86、`contact_violation` 30、`illegal_reset_contact` 1、`base_pg_too_far` 1（可多条同时触发；early termination 不等于摔倒，按上游含义保留）。

## 5. 缓存条件从原始日志的独立复核（`cache_independent_verification.json`）

- 原 eval 子进程 196630 的未篡改原始 `eval.log` 含唯一首载行：
  `[P1EVAL_META_CACHE] first_load path=.../metadata.yaml size=227291 lossless_verified=True canonical_sha256=9df59847ee8a232b0b8680ccbd6b70471f47e0048e2c490246d941f57274054b`
- 独立 CPU 复算当前 `metadata.yaml`：size=227291；raw SHA256 `8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d` 与训练前 `provenance/preflight.txt` 一致；按 hook 同一 canonical 规则解析两次：`h1=h2=9df59847...` 且等于 raw log；`first_load` 打印位于 miss 分支 → misses=1；timeline `cache_marker` 同一时刻 t=13.531s 记录相同行；10 项错误级条件全 `True`。
- 局限：原评估进程 atexit 的最终 hits 计数已被 PID198368 覆盖，原始日志未打印 hits（原校验器中 hits 仅为 warning 级，不是 error 级）。未伪造 hits，未修改原文件，未放宽校验；补充结论明确标注。

## 6. 继续执行（保留 01，仅 02–08）

- 决定：原始日志 + 元数据 + 代码分支可独立、严谨复核全部缓存错误级条件，首组结果有效，保留 01；按 A 指示仅执行 02–08。
- 新队列（detached，独占 GPU，`P1CAPTURE=1 P1CAPTURE_TRAJ=1`，`P1CAPTURE_DIR` 未设置）：PID **200303**（PGID 200303，start 2026-12-22T12:42:44+08:00），命令：
  `env -u P1CAPTURE_DIR P1CAPTURE=1 P1CAPTURE_TRAJ=1 .../python -u scripts/p1robust_queue.py --execute --only 02_fixed_5000,03_fixed_10000,04_fixed_15000,05_fixed_20000,06_fixed_25000,07_fixed_30000,08_full_30000`
  日志 `artifacts/phase1/eval_queue/queue_run_02_08.log`；状态 `queue_state.json`（run 20261222_124244）；02 子进程 PID **200307** 环境已核实含 P1CAPTURE=1/P1CAPTURE_TRAJ=1 且无 P1CAPTURE_DIR，capture 目录 `results/02_fixed_5000/robust_fixed_seed42.json.capture`。
- 新轻量只读通知器 PID **200778**（detached，15s，`notify/state.json`）：已识别 01 补充验证并标记完成，等待 02–08，异常/最终退出继续 Orca handoff 唤醒 A。旧通知器与状态保留在 `notify_attempt1/` 及 `attempt1_archive/notify/`。
- 修复后估计：首组实测初始化约 433s、rollout 约 75.6 ms/step（batch 日志反推）；队列将在 `queue_state.json -> measured_refinement` 中更新实测剩余估计。原 01 结果与后续 02–08 输出均按步隔离，不覆盖已有结果；若后续步骤异常按同样规则保留现场并由通知器 handoff。

## 7. 文件清单

- `cache_independent_verification.json`、`capture_audit.json`、`capture_summary.json`、`upstream_validation.json`、`original_failed_state_manifest.json`、`supplemental_validation.json`
- `verify_01_fixed_1000.py`（CPU-only 补充核查脚本）
- `attempt1_archive/`（原失败历史状态副本）
- `../regression_attempt1_fix/regression_results.json`（CPU 回归验证）
