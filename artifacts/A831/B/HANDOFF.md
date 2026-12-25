# A831 B handoff: isolated sampling hook + CPU regression (ready for D, awaiting A launch signal)

状态：CPU 实现和 CPU 回归已完成，**未使用 GPU、未启动训练、未改 H0/上游/PROJECT_STATE/Git**。只写了 `artifacts/A831/B/`。等待 A 发启动信号；启动器需显式 `--execute --authorized-by-a`。

更新（2026-12-23 第二轮，响应 A 预算到点保存要求与 D `msg_0b5a54c5a5eb` 两项阻塞）：
- D 阻塞 1 已修：`_verify_runtime_config` 允许 `/policy/class_name` 缺失（H0 值 `ActorCritic`，上游 runner.py:222-223 `pop` 取走），并另行核对 `runner.ac` 类名为 `ActorCritic`；自测用真实 H0 `acp_state_1000.pt["cfg"]` 验证通过。
- D 阻塞 2 已修：`wm_update` 每次返回 None 直接累加连续无窗口计数（不再按不推进的 `self.it` 去重），第 50 次触发 `no_valid_wm_window_streak` 非零退出；已加 it 不变故障注入测试。
- A 新要求：预算训练软限前默认留 60 s（`--budget-stop-margin-s 60` / env `A831_BUDGET_STOP_MARGIN_S`），在下一次 `collect` 之前的完整轮边界检查；到阈值时调用原 `self.save` 保存配套 `model_{it}.pt` + `acp_state_{it}.pt`（先写同目录临时对、torch.load 校验后替换），已有同轮有效文件绝不覆写（双有效直接复用；仅单边有效时保留有效文件、只补齐缺失边），记录 `budget_stop.json` 与 `passive_final.status="budget_stop"`（`exit_kind="budget_stop"`，与 `completed` 区分），正常返回退出 0；正常轮（未到阈值）不触发且不产生副作用；SIGINT 仅在到训练 cap（8160 s 默认）时兜底，硬限前 30/15 s SIGKILL 兜底。监控对 `budget_stop` 发 handoff 通知（`budget_stop_saved`/`training_budget_stop`），不当作异常退出。
- A 新决定：准备段前按 **0–26 帧含 26**。所有 `_bucket_sums` 增加 `prep_before_0_26_inclusive`（与 `lt_27`/`le_26` 相等），原多边界 `lt_20/lt_27/le_26/lt_40/lt_45` 全部保留。

## 1. 代码位置（供 D 独立检查）

| 文件 | 作用 |
|---|---|
| `artifacts/A831/B/hook/sitecustomize.py` | 仅在主训练进程（`python -m instinct_mj.scripts.acp.train_on_dataset`）或显式 CPU 测试（`A831_FORCE_HOOK=1`）且设置了 `A831_PASSIVE_DIR` 时激活；跳过 glfw 等 helper 子进程；安装/补丁异常写 ALERT 并以 101/102 退出，不进入采集 |
| `artifacts/A831/B/hook/a831_lock.py` | 全部锁定与只读计数（见下） |
| `artifacts/A831/B/cpu_preflight.py` | CPU 预检入口，生成 `artifacts/A831/B/evidence/` |
| `artifacts/A831/B/tests/hook_selftest.py` | 挂钩自测 + D `lock_oracle.py` 对照 + 统计核心测试 |
| `artifacts/A831/B/tests/parity_worker.py` | 统计开/关 RNG 与抽样逐位一致测试 |
| `artifacts/A831/B/tests/failure_worker.py` | 故障注入（其他 ID/非有限/非法写回/缺目标方法） |
| `artifacts/A831/B/tests/monitor_selftest.py` | 监控解析、预热 NaN 豁免、暂停与预算停机自测 |
| `artifacts/A831/B/a831_launch.py` | 启停器：默认 dry-run；flock 单实例；拒绝重复进程/已有权重/非空 train.log；需 `--execute --authorized-by-a`；PID/日志/预算 |
| `artifacts/A831/B/monitor_a831.py` | 后台监控：预算硬限与评估预留、暂停状态、非有限/异常日志、里程碑 Orca 通知、状态与监控日志 |

`a831_lock.py` 主要位置：

- `_patch_mesh_terrains` L752：复用 H0 无损 metadata cache（双重解析 + 深拷贝 + raw sha 校验，校验失败即停）。
- `_patch_amass_motion` L823：**保留原 `torch.multinomial` 调用**，抽样后所有 `assigned_ids` 必须为 831；设备端异步断言（CUDA 不逐 reset 同步到主机，CPU 测试立即失败），无“抽到后改回”（按 A 决定）。
- `_patch_terrain_motion` L859：`_refresh_motion_file_list` 返回后立刻把 `_motion_weights` 设为 831 one-hot（早于初始分配）；`enable_trajectories(traj_ids)` 非 None 直接拒绝（防裁剪 863 表）；`_safe_motion_resampling` 校验 831 有合法原点且结果仍为 831；`_sample_assigned_env_origins` 在静态合法性测量之外校验 831。
- `_patch_reset_bins` L956：原地替换绑定类 `ReturnBins` 的 `__init__` / `_distribution` / `_returns` / `update_probabilities` / `set_start_phase`：
  - 挂接后初始 `bin_p` 在 831 四区间各 0.25、区间外恰 0（V3）；
  - 每次 `_distribution` 均匀/低回报 focus/历史 effort 都只在 831 四区间归一化后按原 0.5/0.4/0.1 混合（不固定 0，区间内原规则）；
  - `update_probabilities` 写回 831≈1、其余恰 0（V5）；写回前还断言 `bin_p` 区间外质量恰为 0；
  - 片段结束自举 `value.mean()` 换成 831 四区间均值（A 决定，`_ActiveMean` L945）；
  - 续训 `_load_sidecar`（L1977）期间临时标志使上游 1720–1725 行内联全表 softmax 在调用 `update_probabilities` 时被 831 重算覆盖；不累加 effort；`bin_p` 快照对照与 effort/count 不变（V6）。
- `_patch_legal_start` L1123：允许 `LegalStarts._measure` 临时遍历全部 863 片段与 400135 帧；测量前后核对 assignments / start times / origins / 权重完全恢复；`snap_starts` 记录 bins 挂接前的 reset 起点帧。
- `_patch_buffer` L1275 + `_record_wm_windows` L1232：在 `sample_complete_windows` 返回后按 `age0/env` 从 `buffer.data["f"]` 读取起点帧（不改返回字段）；核对 mask 全有效、8 步窗口内无提前 done、全部转换与起点 clip=831；累计有效窗口起点分帧统计。
- `_patch_runner` L1513：
  - `setup_training` L1543：进入前 `_verify_runtime_config` L1398 对 H0 `env.yaml`/`agent.yaml`（SHA256 锁定）逐字典比较：环境配置完全一致（含运行时 scene 字段），agent 只允许 `max_iterations 3000` 与 `run_name` 差异；再核对 N/utd/bins/权重/metadata 计数/原点/累积器；保存 `pre_sampling.json`、`setup.json`；
  - `collect` L1726 + `_collect_rows_update` L1294：核对新转换 clip=831、s/s1/a/r 有限、起点与帧范围、ep_step 连续；累计真实曝光逐帧直方图与“从起点连续到 45 帧”事件；预热结束写 `warmup_collect.json`；
  - `wm_update` L1787：输出有限性断言、WM 误差累计、首 WM 更新权重/梯度检查、连续 50 轮无有效 8 步窗口立即停止；写 `first_wm_update.json`；
  - `sample_valid_starts` L1857 / `policy_update` L1875：32 步想象起点全部 831、首策略更新（runner it=500 / log_it=501）核验起点 2048、actor/critic 实际变化与有限性；写 `first_policy_update.json`；
  - `save`（约 L2060 起）：每 1000 轮核对 `model_N.pt` + `acp_state_N.pt` 双文件及大小；
  - 预算软停（`_maybe_budget_stop` / `_budget_save_checkpoint` / `_A831BudgetStop` / `_classify_learn_exception`，位于 `_weights_onehot` 前）：`collect` 包装器在调用原 `collect` 前检查 `elapsed >= A831_TRAIN_WALL_CAP_S - A831_BUDGET_STOP_MARGIN_S`；触发时在 `self.it` 完整轮边界保存配套（复用原 `self.save`；有效同轮不覆写；部分有效只补缺失边），随后 `learn` 包装器捕获控制异常，写 `passive_final.status="budget_stop"`、`exit_kind="budget_stop"`、`checkpoint_it/model/sidecar`，正常退出 0；`summary.json`/`stats` 以 `budget_stop` 原因收尾；`SIGINT` 仅作启动器/监控到训练 cap 的兜底。

只读统计：热路径只用设备端计数张量、索引与非随机张量操作，无 `rand*`/随机函数、无逐 step 主机同步；只在 setup、预热结束、首 WM、首策略、日志间隔（1/10/100...）、1000/2000/3000 与结束做主机拷贝并原子写 JSON。`A831_COUNTERS=0` 可关闭统计，与开启逐位一致（证据见 parity）。

## 2. CPU 证据（全部真实运行，CPU-only）

入口：
```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
export HOME=/root/gpufree-data/ACP/tmp/home
CUDA_VISIBLE_DEVICES="" python artifacts/A831/B/cpu_preflight.py
```
主要文件：
- `artifacts/A831/B/evidence/cpu_preflight.json`（总报告与文件哈希）
- `artifacts/A831/B/evidence/config_diff.json`（H0 对比）
- `artifacts/A831/B/evidence/partition_probabilities.json`（布局/分量/初始概率）
- `artifacts/A831/B/evidence/selftest/selftest.json`（锁定回归、初始起点分布、统计核心）
- `artifacts/A831/B/evidence/parity/parity_check.json`（统计开/关逐位相同）
- `artifacts/A831/B/evidence/fault_injection/fault_injection_summary.json`（8 项停止条件注入）
- `artifacts/A831/B/evidence/monitor_selftest/monitor_selftest.json`
- `artifacts/A831/B/evidence/budget_stop_selftest/budget_stop_selftest.json`（正常轮不触发、触发保存配对、已有有效对不覆写、单边有效只补缺失边、it=0 不保存、budget_stop 分类）
- `artifacts/A831/B/evidence/launcher/launcher_check.json`（dry-run 预算含 margin=60、soft_stop_threshold=8100；需授权；锁冲突拒绝）

关键实测值（见 JSON）：
- 元数据：863 动作 / 815 地形 / 7973 区间；831 = `box_jump_on_180_001__A361`，terrain_id 1045（地形表下标 783），218→217 帧；区间索引 7819–7822，起点 0/50/100/150，大小 50/50/50/66。
- 锁定回归对 D `lock_oracle` 单片基准：`max_abs_diff_active = 0.0`，区间外质量 `0.0`；初始四区间 p=[0.25,0.25,0.25,0.25]，区间外 0；写回 weight[831]=1.0，其余和 0，仅 1 个非零；续训重算 p 差 0.0，effort/count 不变。
- 自举：合成序列 `value.mean()` 全表 37.98 vs 831 四区间 5.20（D 预审中另一合成序列 37.99 vs 10.78），已证明用区间均值。
- 初始起点 204800 样本：0–19 9.962%，20–39 10.021%，40–49 5.057%，50+ 74.96%，第 0 帧 0.475%（理论 10/10/5/75/0.5%），范围 0–215。
- 统计核心：合成转换验证起点/连续至 45 帧（f==45 与 f1==45 两种口径）/曝光/WM 8 步窗口直方图逐项符合预期；8 步窗口完整性与全 clip=831 校验触发故障注入均退出非零并写 ALERT。
- 故障注入（均非零退出）：其他 clip 抽样 91 `other_clip_sampled`；非零区间外 bin_p 写回 91 `writeback_bin_p_outside`；非有限采集 91 `nonfinite_collect`；采集其他 ID 91 `other_clip_collect`；WM 窗口其他 ID 91 `other_clip_wm_window`；静态合法性以外 origins 非 831 91 `other_clip_origins`；缺目标方法非零；sitecustomize 安装失败 101 且用户代码未执行。
- 统计开/关 parity：frames/hist/weights/selection/next-rand/RNG state 全部哈希一致（逐位相同）。
- 配置差异：A831 运行配置（2048 env、seed 42、task Instinct-ACP-Track-G1-v1、wm_only 500、save 1000、log 10）与 H0 仅 `--agent.max-iterations` 30000→3000；环境配置逐项完全一致；H0 env/agent 文件 SHA256 未变。运行时 hook 还会在 `setup_training` 前再次逐字典核验实际对象（不符即停）。

## 3. 统计口径与输出

每次写入 `artifacts/A831/B/run/passive/`（真实运行时）：
- `hook_installed.json`、`metadata_cache_verification.json`、`config_runtime_check.json`、`legal_static_measurement.json`、`pre_bins_resets.json`（bins 挂接前首次环境重置/初始化的 uniform+合法性吸附起点，单独列出，均要求 clip=831）
- `pre_sampling.json`：挂接 ReturnBins 后 setup_training 返回 reset（2048 env）起点逐帧/分桶、四区间 bin 概率、权重、布局、配置核验、耗时
- `warmup_collect.json`：64 步预热真实曝光、重置、起点、连续 45 帧计数、耗时；明确标注 WM/策略指标未定义
- `first_wm_update.json`（首个成功 WM 更新的权重/梯度变化与返回标量）、`first_policy_update.json`（runner it=500/log_it=501，2048 起点全 831 分帧统计、actor/critic 变化、曝光/更新计数）
- `stats_000001.json`、`stats_000010.json`、每 100 轮、`stats_000500.json`、`stats_000501.json`、1000/2000/3000、`stats_latest.json`、`summary.json`、`frame_stats.csv`、`checkpoints.jsonl`、`passive_final.json`
- 每次 flush 包含：真实曝光（按 clip 与 217 帧逐帧、分桶）；重置起点数（四区间 bin、按帧、分桶、clip）；连续执行至 45 帧次数（按起点帧、分桶，同时给 `reached45_state_by_start` 与 `reached45_step_by_start` 两种口径）；WM 有效 8 步窗口（总数、起点逐帧/分桶、窗口步数、clip）；32 步想象起点（逐帧/分桶、clip）；WM/策略真实更新次数、WM loss/e8/contact_bce、policy/value/imag_r、耗时与预算字段；每个 flush 附 `delta_since_last` 汇总。
- 分桶固定 0–19 / 20–39 / 40–49 / 50+；另含 `frame0`、逐帧 0..216 完整数组、`prep_before_0_26_inclusive`（A 决定：准备段前 = 0–26 含 26，即 `[0:27]` 之和），并保留原 `boundary_sensitivity`（`lt_20/lt_27/le_26/lt_40/lt_45`）。`frame_stats.csv` 仍保留逐帧数据。

## 4. 启动器/监控（已实现并 CPU 自测；未执行 GPU）

- dry-run（默认，不建实验目录、不碰 GPU）：
  `CUDA_VISIBLE_DEVICES="" python artifacts/A831/B/a831_launch.py`
- 真正启动（**须等 A 明确信号**）：`python artifacts/A831/B/a831_launch.py --execute --authorized-by-a --orca-from <terminal> --task-id <id> --dispatch-id <ctx> [--eval-reserve-s 1200] [--prior-gpu-used-s <state值>]`
- 原样 CLI：`train_on_dataset Instinct-ACP-Track-G1-v1 --num-envs 2048 --device cuda:0 --agent.seed 42 --agent.max-iterations 3000 --agent.wm-only-iters 500 --agent.save-interval 1000 --agent.log-interval 10`，cwd=`experiments/phase1/A831_S1_HeightMap_Seed42`，HOME=`tmp/home`，前缀与 `.cache` 保持。
- 单实例 flock（`artifacts/A831/B/run/train.lock`，monitor 另有 `monitor.lock`）；拒绝重复 python 训练/启动进程、已有权重、非空 train.log；PID/命令/哈希/预算写入 `run/launch_meta.json`；训练日志 `experiments/phase1/A831_S1_HeightMap_Seed42/train.log`，worker 日志 `run/worker.log`。
- 预算：`gpu_wall_limit_s=9360`（读取/允许覆盖 `a831_gpu_used_s` 作为先前用量），默认 `eval_reserve_s=1200`（A 最新建议；E 单节点历史 209–484 s、建议 900 s/节点，动态调整由 A 在启动参数/评估前协调）。训练墙钟 cap = 9360 - prior - reserve（当前 prior=0 时 8160 s）；`budget_stop_margin_s` 默认 60 s -> 软停阈值 8100 s。启动器把 `A831_TRAIN_WALL_CAP_S=8160`、`A831_BUDGET_HARD_LIMIT_WALL_S=9360`、`A831_BUDGET_STOP_MARGIN_S=60`、`A831_LAUNCH_EPOCH`（Popen 前）传入 hook；运行中 elapsed 从启动（含初始化/编译）计到退出；hook 在完整轮边界（下一次 collect 之前）到达阈值时保存配套并安全退出 0（status=budget_stop）；启动器/监控仅在到 cap 时发 SIGINT 兜底、到硬限前 15/30 s SIGKILL 兜底；`budget.json` 记录 exit_status/exit_kind/budget_stop/fallback_sigint；不自动写 PROJECT_STATE，A 负责把评估耗时计入。按 H0 3000 轮约 7211 s + 启动约 150 s（总约 7361 s），距软停 8100 s 约 740 s 余量；实际以 A831 实测速率（monitor `status.json` 给出 it/s 与 ETA）为准。
- 监控每 5 s 读 log/passive/状态：解析 `it ...` 行、允许预热至 log_it<510 的 policy NaN、WM 指标非有限立即告警+停；`[collect] non-finite simulator state` / `device-side assert` / `[A831] FATAL` / Traceback 告警；PROJECT_STATE PAUSING/PAUSED_* 发 SIGINT；里程碑用 `orca orchestration send --type handoff`，告警用 `escalation`（去重 `notify_state.json`、`notify_log.jsonl`）：pre_sampling_ready、warmup_complete、first_wm_update、first_policy_update_501、checkpoint_1000/2000/3000、training_completed_3000、异常退出、暂停/预算/非有限。评估脚本由 E 负责，未重复开发。

## 5. 给 D 的独立复测入口

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
export HOME=/root/gpufree-data/ACP/tmp/home
mkdir -p artifacts/A831/D/cpu_check
CUDA_VISIBLE_DEVICES="" A831_FORCE_HOOK=1 \
  A831_PASSIVE_DIR=$PWD/artifacts/A831/D/cpu_check \
  PYTHONPATH=$PWD/artifacts/A831/B/hook \
  python artifacts/A831/B/tests/hook_selftest.py \
  --out artifacts/A831/D/cpu_check/selftest.json
```
注意：独立脚本必须 `A831_FORCE_HOOK=1`（否则 sitecustomize 只在 `-m instinct_mj.scripts.acp.train_on_dataset` 激活）；glfw 的 `python -c` 子进程会自动跳过。也可 `A831_COUNTERS=0` 重跑 parity_worker 对比。D 的 `lock_oracle.py` 可继续独立使用；本实现未改 D 文件。

## 6. 尚待完成 / 风险与注意

1. 等 A 安排 D 复核并发出启动信号；**本任务未启动 GPU 训练/评估**。
2. GPU 运行时仍需实测确认（启动后由 hook/监控自动产出）：初始分配与首次 reset 之前全 831、两次 pre-bins reset 与 pre-sampling 2048 reset 分帧、warmup/总曝光与 45 帧连续计数、首 WM/首策略 831 与有限性、连续 50 轮无窗口停机、1000/2000/3000 双文件、实际 it/s 与预算、评估预留。
3. 全表 multinomial 在 CUDA 上零权重极小概率抽到索引 0（D 预审推断约 2^-24/次）；按 A 决定保留原调用且任何其他 ID 立即停，不做静默改写。CPU 测试验证了其他 ID 会非零退出与 ALERT；GPU 设备端用 `torch._assert_async`（无逐步主机同步），故障时由 CUDA 设备断言+监控告警/异常退出体现，不会静默继续。预算软停保存用同目录临时配对 + `torch.load` 校验（H0 1000 轮配对 CPU 实测约 0.07 s）+ `os.replace`，60 s 余量充足；已有同轮有效文件不覆写；若磁盘/校验异常会写 `[A831] FATAL budget_stop_save_failed/...` 非零退出，启动器/监控按异常处理。
4. `first_policy_update` 的 runner it=500 对应 log_it=501；训练日志首个含策略指标的常规行是 log_it=510（监控允许之前 policy NaN）。
5. 未改 H0（3000/30000 权重与 params 哈希不变）、未改上游（InstinctMJ bfe11a7 / mjlab ffdc192 干净）、未改 PROJECT_STATE/Git；所有新增文件仅 `artifacts/A831/B/`（后续训练日志/权重在 `experiments/phase1/A831_S1_HeightMap_Seed42/`）。
