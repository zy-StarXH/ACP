# Phase 1 正式评估串行队列预备（Worker B，CPU only）

日期：2026-12-22（Asia/Shanghai）
范围：仅 CPU 端静态/干跑准备；未启动评估、未使用 GPU、未修改训练/通知器/原监控进程、未改 C 脚本/上游、未改共享状态或 Git。
入口：`scripts/p1robust_queue.py`；本目录：`artifacts/phase1/eval_queue/`（计划、hook、自检与后续执行结果）。

## 1. 评估顺序与固定规则

调用现有 `scripts/p1eval_select.py --execute`（内部调用上游 `eval_tracker.py`，不改成功定义）与 `scripts/p1eval_aggregate.py`：

1. `01_fixed_1000`：`model_1000.pt`，cohort `fixed`（55 条 × 8 次 = 440 episodes）
2. `02_fixed_5000`：`model_5000.pt`，fixed 55 × 8
3. `03_fixed_10000`：`model_10000.pt`，fixed 55 × 8
4. `04_fixed_15000`：`model_15000.pt`，fixed 55 × 8
5. `05_fixed_20000`：`model_20000.pt`，fixed 55 × 8
6. `06_fixed_25000`：`model_25000.pt`，fixed 55 × 8
7. `07_fixed_30000`：`model_30000.pt`，fixed 55 × 8
8. `08_full_30000`：`model_30000.pt`，cohort `full`（863 条 × 8 次 = 6904 episodes）

共同规则保持原样：`--task Instinct-ACP-Track-G1-v1 --mode robust --episodes 8 --num-envs 128 --max-steps 2500 --xy-end 0.5 --xy-max 1.0 --z-end 0.1 --strict-eps 0.35`；由 `p1eval_select.py --execute` 固定 `PYTHONHASHSEED=42`、random/NumPy/torch/cfg.seed=42；`ACP_DATASET` 指向完整 863/815 原始数据包；`HOME=tmp/home`。队列不传/不改任何阈值或模型/环境参数。

精确命令模板（每一步的完整 shell 命令写入 `plan.json -> steps[].shell_command` 与执行后的 `step.json`）：

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh && \
  ACP_DATASET=/root/gpufree-data/ACP/datasets/raw/unitree_g1_parkour_94201b8e \
  HOME=/root/gpufree-data/ACP/tmp/home PYTHONHASHSEED=42 PYTHONUNBUFFERED=1 \
  PYTHONPATH=/root/gpufree-data/ACP/artifacts/phase1/eval_queue/hook \
  P1EVAL_META_CACHE_LOG=<step_dir>/metadata_cache_verification.json WANDB_MODE=disabled \
  /root/gpufree-data/ACP/.conda/acp/bin/python scripts/p1eval_select.py \
  --cohort <fixed|full> --checkpoint <formal_run>/model_<it>.pt \
  --out <step_dir>/robust_<cohort>_seed42.json --execute
```

聚合（每步自动执行）：

```bash
python scripts/p1eval_aggregate.py --eval <step_dir>/robust_<cohort>_seed42.json \
  --out <step_dir>/robust_<cohort>_seed42.json.by_category.json
```

## 2. 用法（默认 dry-run，显式执行需满足前置条件）

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh

# 1) 默认 dry-run（只读检查/打印/更新 plan.json；不启动评估/GPU）
python scripts/p1robust_queue.py

# 2) CPU-only 显式执行前置条件检查（不启动评估/GPU；ready 退出0，未 ready 退出2）
python scripts/p1robust_queue.py --check-execute-preconditions

# 3) 纯 CPU 静态 + 合成校验器自测（含运行现有 p1eval_select --check / p1eval_aggregate --self-check）
python scripts/p1robust_queue.py --self-check

# 4) 训练正常退出且 A 明确另行调度后，显式执行（严格串行；本任务期间未执行）
python scripts/p1robust_queue.py --execute

# 可选：指定正式 run 目录 / 仅部分步骤 / 干净重试目录（不覆盖旧结果）/ 单步超时
python scripts/p1robust_queue.py --execute --run-dir <dir> --only 01_fixed_1000,02_fixed_5000
python scripts/p1robust_queue.py --execute --attempt-label retry1   # 输出到 attempts/retry1/results
```

`--execute` 通过 `artifacts/phase1/eval_queue/queue.lock` 独占锁、单实例进程扫描与 `nvidia-smi` compute 检查防并发；执行前若任一前置条件不满足会写 `execute_refused.json` 并以退出码 2 拒绝启动任何评估。

### 显式执行前置条件（每次启动与每步开始前检查）

- `PROJECT_STATE.json`：`status == "RUNNING"`，无 `pause_reason`，非 `PAUSING` / `PAUSED_QUOTA` / `PAUSED_USER`；
- 训练正常退出：训练进程（launch_meta pid / `train_on_dataset` 进程扫描）不存在；`train.exitcode` 或 `launch_meta.exitcode == 0`；训练日志最后 `it >= 30000`；`passive_final.json`（若存在）须 `status=completed, final_it>=30000`；
- 最终权重齐全：`model_30000.pt` 与 `acp_state_30000.pt` 均存在且非空；所有目标轮次 `1000/5000/10000/15000/20000/25000/30000` 的 `model_<it>.pt` + `acp_state_<it>.pt` + `params/agent.yaml` 均存在且非空；
- 无并发评估/训练：无其他 `eval_tracker.py` / `p1eval_select.py` / `p1robust_queue.py` 进程；无 `train_on_dataset`；`--execute` 时 GPU 无其他 compute 进程；队列锁可获取；
- 输出不覆盖：若目标 step 目录已是完整通过校验的结果则跳过（不重跑不覆盖）；若存在不完整/冲突目录则拒绝执行，需 `--attempt-label` 写到新目录；
- 磁盘可用 >= 5 GiB。

### 当前 dry-run 前置检查结果（2026-12-22 09:23–09:24，仅快照）

`ready_for_execute=false`，阻塞项均为训练尚未完成（非评估器阻塞）：
- 训练进程 PID 130622 仍运行（日志最新 `it 25460`→`25490` 持续增长），`train.exitcode` 未生成、`passive_final.json` 未生成；
- `model_30000.pt` / `acp_state_30000.pt` 尚不存在（1000–25000 成对权重与 `params/agent.yaml` 均齐全）；
- `PROJECT_STATE.json` 为 RUNNING，无暂停标志；无并发评估进程；磁盘可用约 33.5 GiB。

`plan.json` 与 `precheck_execute.json` 保存该次干跑快照；训练结束、A 另行调度时请重新运行 dry-run / check 获取最新就绪状态。

## 3. 产物结构（每步独立目录，永不覆盖原始结果）

`artifacts/phase1/eval_queue/results/<step_id>/`（`--attempt-label X` 时在 `attempts/X/results/`）：

- `robust_<cohort>_seed42.json`：上游 `eval_tracker` 原始 JSON（原样保留）；
- `robust_<cohort>_seed42.json.seed.json`：`p1eval_select.py --execute` 写出的 seed sidecar（seed 42、cohort、checkpoint、out、robust argv、cfg_seed 观测、状态）；
- `robust_<cohort>_seed42.json.by_category.json`：`p1eval_aggregate.py` 的 28 类目录汇总；
- `eval.log`：该步完整 stdout/stderr 原始日志；
- `aggregate.log`：聚合命令 stdout/stderr；
- `timeline.json` / `progress.json`：批次行时间戳/步数/未完成进度；
- `metadata_cache_verification.json`：仅 metadata.yaml 无损缓存的双解析校验与命中统计；
- `validation.json`：逐批片段 ID、覆盖数、分母、未完成、有限性、sidecar、聚合、日志与缓存校验报告；
- `step.json`：精确 argv、环境覆盖、shell 命令、PID/PGID、起止时间、耗时、退出码、聚合结果、实测 batch 时序与每步耗时估计、校验摘要、文件哈希、检查点/参数 sha256。

队列级记录：`artifacts/phase1/eval_queue/plan.json`（最新 dry-run 计划/就绪/估算）、`self_check.json`、`precheck_execute.json`、`execute_refused.json`（若拒绝）、`queue_state.json`、`queue_runs/<timestamp>/{plan_at_start.json,queue.json}`。

## 4. 校验契约（`validation.json` 必须 `ok=true` 才计该步完成）

- 原始 JSON 的 `clips[]` 片段 ID/顺序必须精确等于清单（fixed 55 条按 motion_id 顺序；full 863 条），无重复；`checkpoint`、`task`、`mode=robust` 精确匹配；
- 每条 `episodes==8`（分母）；总数 fixed=440、full=6904；`unfinished` 0..8；总未完成与日志逐批未完成一致；
- 日志内部批次：fixed 4 批、full 54 批（每批最多 16 条×8 环境=128 envs）；逐批 `batch i of N: steps, unfinished` 序号/总数完整，`1<=steps<=2500`，每批 log unfinished 等于该批 16（末批 7/15）条 raw clip 的 unfinished 之和；日志总未完成、total episodes、overall 行与 raw 对照；
- 有限性：`survive/success/strict_success/label_agreement` 全部有限且 ∈[0,1]；重算 overall 与 family(stepping) 均值并精确比对；`max_xy_median` / `onset_err_*` 仅在 `finished==0` / `onsets==0` 时允许 NaN（记录数量，属上游预期），其余非有限均报错；`max_xy_episodes` 键集合 = 有完成回合的 clip，长度 = `episodes-unfinished`，值有限非负；
- sidecar：`status=="returned"`、`seed==42`、`pythonhashseed=="42"`、`cohort/checkpoint/out` 精确、robust `argv_tail` 与模板完全一致（固定集含 `--clip-regex`）、`observed.cfg_seed_assigned/after_init==42`、`host_seed.cuda_available==true`；
- 聚合：28 个目录；总 clips=55/863、episodes=440/6904、unfinished 总和对齐；逐类 clips/episodes/unfinished/四项 rate 与独立重算精确一致；保留 `stepping` 退化标记与 `max_xy_episodes_joinable`；
- 日志不得含 Traceback/CUDA OOM 标记；缓存校验 `lossless_verified=true` 且两次规范化解析 SHA-256 相同、日志含 `[P1EVAL_META_CACHE] first_load` 标记；每步保留全部文件哈希与检查点 sha256。

`--self-check` 已用合成 fixed 结果 + 真实 `p1eval_aggregate.py` 走通上述校验器，并验证故意把某条 `episodes` 改为 7 时能检出失败。

## 5. 全量地形初始化与 metadata 缓存（仅此 hook，无训练/bench 探针）

`eval_tracker` 每次进程都会构建全量 815 地形场景；`motion_matched_terrain` 对每个 tile 重复 `yaml.safe_load(metadata.yaml)`，实测单次 ~0.492s，815 次约 400s（未缓存时每步初始化多 ~7 分钟）。`artifacts/phase1/eval_queue/hook/sitecustomize.py` 仅 patch `instinct_mj.terrains.trimesh.mesh_terrains` 的 `yaml.safe_load`：首次调用用原 PyYAML 解析两次并比较规范化 SHA-256（`lossless_verified`），后续命中返回独立 deepcopy；写 `metadata_cache_verification.json` 并打印单行 marker。hook 由 `PYTHONPATH` 只指向该目录注入；队列清空 `P1TRAIN_*`/`P1BENCH_*`/`P1EVAL_HASH_REEXEC`，不导入训练或 bench 探针，不修改模型/环境/随机化/成功判定。CPU-only 单元验证（`CUDA_VISIBLE_DEVICES=""`，仅一次 metadata 加载）：首次 1.29s、命中 0.0058s、解析对象完全相等、`lossless_verified=True`、canonical SHA-256 `9df59847ee8a232b0b8680ccbd6b70471f47e0048e2c490246d941f57274054b`。

## 6. 评估开销估算（给 A 留出视频制作时间）

- 内部批次步数上界（假设全部回合跑到 clip end，早失败只会减少）：fixed 每次 4538 步（4 批：805/2127/1334/272）；full 每次 42051 步（54 批，均值约 779，最大 2127）。实际日志逐步记录，队列据第 2..N 批时间戳反推实测 ms/step 并更新 `queue_state.json -> measured_refinement`。
- 初始化估计：每评估进程约 150s（2.5min；依据正式训练 launch 16:40:09→setup 记录 16:42:38 ≈149s，含已验证 metadata 缓存；若缓存失效另加 ~400s/次）。
- 敏感性（上界 rollout 步数 × 每步耗时 + 8×150s init；**尚未实跑 GPU 评估**，128 env 实测步耗未知；bench 实测训练 collect 512 env ~140ms/vec-step、2048 env ~414ms/vec-step，可作为上界参考）：

| 每步耗时 | 单次 fixed | 单次 full | 全部 8 次合计 |
|---:|---:|---:|---:|
| 20 ms | 0.07 h | 0.28 h | 0.74 h |
| 30 ms | 0.08 h | 0.39 h | 0.95 h |
| 50 ms | 0.10 h | 0.63 h | 1.36 h |
| 80 ms | 0.14 h | 0.98 h | 1.98 h |
| 100 ms | 0.17 h | 1.21 h | 2.39 h |
| 120 ms | 0.19 h | 1.45 h | 2.80 h |
| 150 ms | 0.23 h | 1.80 h | 3.41 h |

- 预算快照（09:23 dry-run 时 PROJECT_STATE）：预算 36h，已估算使用 16.93h，剩余 19.07h（训练仍在消耗）。即使按保守 150ms/step 上限，8 次评估约 3.4h；视频/分析预留充足。

## 7. 静态发现 / 限制（不改上游）

1. `eval_tracker.py` 在 `runner.load(checkpoint)` 后调用 `runner.setup_training()`；`ACPRunner.setup_training()` 在 `resume_path` 非空时会 `_load_sidecar()`，因此每个被评估的 `model_<it>.pt` 都需要同目录的 `acp_state_<it>.pt`（与 `_load_sidecar` 的 iteration 断言一致）。正式 1000–25000 配对齐全，30000 待训练结束；队列前置检查已强制要求 **model + acp_state 成对**，而不仅是 final 模型。
2. 上游 raw JSON 用 Python `json.dump`，在无完成回合/无接触起点时可能写出 `NaN`（非严格 JSON），仅允许在可选字段出现；校验器精确统计并只允许这些条件性 NaN，其余非有限均报错；原始 JSON 不改写；`p1eval_aggregate.py` 可正常读取。
3. 上游 family 汇总中 `torch.quantile(fam_xy[name], ...)` 在全 family 无完成回合时会遇到空张量（静态潜在风险；fixed/full 均有大量完成/尚未完成回合时不会触发；若真实发生会由日志 traceback 捕获并停止队列，不会掩盖）。
4. `eval_tracker` 设备硬编码 `cuda:0`；必须等训练正常退出、GPU 空闲后由 A 另行调度 `--execute`。本次 CPU 准备没有启动任何评估/GPU 训练，也没有自动预约。
5. 第一次实际评估后，队列会把实测 batch 时间与每步 ms 写入该步 `step.json`/`timeline.json` 并更新 `queue_state.json` 的剩余估算；此前估算均为上界敏感性区间。
