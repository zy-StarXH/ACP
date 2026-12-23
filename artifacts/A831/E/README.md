# A831 评估入口与 CPU 核验（角色 E，交接 A/B）

角色 E，CPU only（`CUDA_VISIBLE_DEVICES=""`），只写 `artifacts/A831/E/`。本目录不含任何真实评估成绩；唯一的评估入口由 B 在独占 GPU 上运行。

## 文件

| 文件 | 用途 |
|---|---|
| `run_a831_eval.py` | 串行单节点评估入口（父进程逐节点起新子进程；`--plan` 只读预检；`--worker` 为内部子进程模式） |
| `selfcheck.py` | CPU-only 自检脚本（不导入仿真器、不启动评估、不占 GPU） |
| `cpu_selfcheck.json` / `cpu_selfcheck.log` | 实测 CPU 核验证据与日志 |
| `selftest/` | 自检产生的探针/夹具；`synthetic_fixture_NOT_EVAL/` 是明确标注的合成夹具，不是评估结果 |
| `spec.md` / `receipt.json` / `terminal.json` | 原任务说明与回执 |

## 固定协议（不修改算法/评分/阈值）

- 上游 `InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py` 未改盘（sha256 `9a562aa5…58d46e`）；内存中可逆被动补丁复用 `artifacts/phase1_diagnosis/B/scripts/diag_capture.py`（strip 还原逐字一致，补丁 7 个被动 hook；动作噪声单行拆分为 `eps=randn_like(a); a=clamp(a_pre+noise*eps,-20,20)`，CPU 逐位等价且 RNG 状态一致）。
- 原生 `--mode robust`，原阈值 `--xy-end 0.5 --xy-max 1.0 --z-end 0.1 --strict-eps 0.35`，原扰动/延迟/观测噪声；显式 `--noise 0.1`（等价 robust 默认）。
- 仅动作 831 `box_jump_on_180_001__A361`，地形 1045，完整场景（863 动作 / 815 地形，`ACP_DATASET=datasets/raw/unitree_g1_parkour_94201b8e`），`--clip-regex '^(?:box_jump_on_180_001__A361)$'`。
- 从片头 phase 0 开始（`eval_tracker` 内置 `start.mode="start"`）；`--num-envs 8 --episodes 8` 单批 1 条动作 × 8 回合；`--max-steps 2500`；种子 42（`PYTHONHASHSEED=42`、host seed、`cfg.seed=42` 注入）。
- 训练 hook 隔离：子进程从 sanitized env 启动，清除 `P1TRAIN_*`/`P1BENCH_*`/`P1CAPTURE*`，`PYTHONPATH` 仅指向已验证无损 metadata 缓存 hook 目录；子进程运行前后核验 `sitecustomize` 来源、无训练 hook 模块/sys.path/env。
- 复用已验证无损 metadata 缓存（`artifacts/phase1/eval_queue/hook/sitecustomize.py`，sha256 `b1642e61…a557ae`，仅缓存 `mesh_terrains` 的 `metadata.yaml` 解析并双解析校验）；完整场景要求 815 次加载（1 miss + 814 hits，lossless=True）。

## B 的调用接口

所有命令先 `cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`；真实评估不要设置 `CUDA_VISIBLE_DEVICES=""`（B 独占 GPU）。

```bash
# 1) 只读预检/计划（不占 GPU、不写输出；可看到各节点权重是否就绪）
python artifacts/A831/E/run_a831_eval.py --plan --nodes all --json

# 2) 按单节点执行（每次新子进程；硬超时，默认 900 s，可调）
python -u artifacts/A831/E/run_a831_eval.py --node A831_1000 --time-limit-s 900
python -u artifacts/A831/E/run_a831_eval.py --node A831_2000 --time-limit-s 900
python -u artifacts/A831/E/run_a831_eval.py --node A831_3000 --time-limit-s 900

# 3) 串行跑完 A831 三个节点（新进程逐个执行；H0 不自动包含）
python -u artifacts/A831/E/run_a831_eval.py --all --time-limit-s 900

# 4) 可选：预算允许才显式加 H0 3000 / H0 30000（默认不跑，避免重复）
python -u artifacts/A831/E/run_a831_eval.py --node H0_3000 --time-limit-s 900
python -u artifacts/A831/E/run_a831_eval.py --node H0_30000 --time-limit-s 900
# 或显式列出：--nodes A831_1000,A831_2000,A831_3000,H0_3000,H0_30000

# 5) 兼容/重跑保护
# 输出目录默认 artifacts/A831/B/eval/<node>（B 自己的目录）；已有完整结果自动 SKIP，不重复占 GPU。
# 若目录存在但未完成/校验失败，拒绝覆盖；需显式给新后缀：
python -u artifacts/A831/E/run_a831_eval.py --node A831_1000 --attempt-label retry1 --time-limit-s 900
# 若 A831 存在多个日志目录，可对单节点显式指定 --run-dir <checkpoint_dir>
```

- 节点名：`A831_1000`, `A831_2000`, `A831_3000`（默认必需）；`H0_3000`, `H0_30000`（可选，仅显式请求时运行）。
- 资源/预算安全：父进程持 `outroot/.a831_eval.lock` 串行锁；启动前和运行中每 5 s 检查 `PROJECT_STATE.json`（`PAUSING`/`PAUSED_QUOTA`/`PAUSED_USER`/`pause_reason`/`quota_exhausted_agent`/`a831_gpu_used_s >= a831_gpu_limit_s` 即安全杀进程组）；硬超时先 SIGTERM 再 SIGKILL 整个子进程组，子进程另有 deadline watchdog 兜底；`wall_s` 记入 `supervisor.json`/`run_meta.json`，请 B/A 计入 9360 s 累计 GPU 预算。
- 权重解析：`experiments/phase1/A831_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/*/` 下同时存在 `model_<it>.pt`、`acp_state_<it>.pt`、`params/agent.yaml`、`params/env.yaml` 的唯一目录；H0 节点同样扫描并核对 `artifacts/A831/A/preflight.json` 中 3000/30000 的 model+state 哈希。当前 A831 尚未产出权重，`--plan` 显示未就绪；H0 3000/30000 就绪且 preflight 匹配。

### 单节点输出（`artifacts/A831/B/eval/<node>/`）

- `robust_eval.json`：原生 eval_tracker 原始评分 JSON（未改）；`robust_eval.json.seed.json`：种子/命令侧记。
- `run_meta.json`：PID、起止、墙钟、权重/state/agent/env/eval_tracker/diag_capture 哈希、argv、seed、state gate、isolation、capture 摘要；`launch.json`：父进程命令/shell 命令/env 覆盖/移除的 hook env/超时；`supervisor.json`：父进程退出码/超时/暂停/墙钟；`eval.log`：完整 stdout/stderr。
- `patch/`：`eval_tracker.main.original.py`、`.patched.py`、`patch_proof.json`（上游哈希、可逆证明）。
- `capture.npz` + `capture_meta.json`：复用 B Phase1 diagnosis 原采集结构（126 个数组；`steps_used` 裁剪；schema/dtypes/观测布局/噪声配置/终止项/求解器名）。包含：
  - 初态/扰动/DR：`init_qpos/qvel/obs_policy`, `init_motion_id/frame/phase/origin/frame_local/sidecar_frame`, `init_goal`, `init_odo_drift/delay`, `init_xi_dyn`, `init_actuator_lags_all`, `init_encoder_bias`, `init_ref_*`, `init_meas_*`, `init_target_*`, `init_next_onset_frame`, `init_ref_contact_age`, `init_reset_penetration_stats`, `init_rng_torch_cpu_state/cuda_state`, `xi_static`, `normalizer_mean/std`；逐步骤噪声与延迟：`xi_dyn`, `odo_drift/delay`, `actuator_lags_all`, `encoder_bias`, `raw_*`/`noise_*`, `a_pre/a_eps/a_applied`。
  - 指令/ctrl：`joint_pos_target/joint_vel_target/joint_effort_target`, `processed_action`, `ctrl`, `actuator_force`, `qfrc_actuator/qfrc_constraint/qfrc_constraint_norm`。
  - 逐帧 reset 前轨迹：`qpos`, `qvel`, `active`, `motion_id`, `f0/f1`, `phase0/phase1`, `origin0/origin1`, `frame_local1`, `sidecar_frame`, `bad`, `term_flags`, `dones`, `reset_terminated/time_outs`, `first_done_active`, `reset_event_envs`, `reset_stats_delta`，参考/实测 link 位置、`ref_flag`/`meas_flag`、`pelvis_err`/`xy`/`maxxy_run`/`maxdev_run`/`link_err9`, targets/onset 等。
  - 接触力子步历史/标记：`acp_force_history`（9 链 × 4 子步 × xyz）、`all_force_history`（全接触体 × 4 子步 × xyz）、`cp_found`/`cp_pos`/`cp_force`；求解器诊断 `nacon/ncollision/nefc/ne/nf/nl/overflow/solver_niter`。
- `metadata_cache_verification.json` + `cache_validation.json`：hook 无损缓存校验（full scene=815 loads, lossless=True）。
- `output_validation.json`：父进程 CPU 后验检查（raw JSON 1 clip/8 episodes/unfinished 0、capture schema/初态 phase0 全 831/有限性/shape、phase0 本地帧 0、日志与缓存/lossless、隔离、权重未变、eval_tracker 未变等），`ok=true` 才算完成。

## 实测 CPU 核验（2026-12-23，`selfcheck.py`，`CUDA_VISIBLE_DEVICES=""`）

证据：`cpu_selfcheck.json`，`ok=true`，`errors=[]`；未导入仿真器、未启动评估、未调用 GPU 工具。

| 检查 | 结果 |
|---|---|
| 环境 | Python 3.11.18，conda prefix `.conda/acp`，`CUDA_VISIBLE_DEVICES=""`，`ran_simulator_or_eval=false` |
| 上游与补丁 | eval_tracker sha `9a562aa5…58d46e` 匹配；diag_capture sha `0ecf2457…e2c8477`；`strip_patch(apply_patch(main))==main`；7 个被动 hook 调用齐全；原噪声行和 `start.mode="start"` 存在 |
| 动作噪声拆分 | seeds 0/42/1234，noise 0.1/0.0：原式与拆分式逐位相等、max diff 0、RNG 状态逐位相等（6/6） |
| 数据选择/协议 | pairings 863 clips/815 terrain；metadata.yaml raw sha `8397b2b1…ec000d`、863 motions/815 terrains；831→`box_jump_on_180_001__A361`/terrain 1045；regex 仅匹配该动作；robust argv 与 p1eval_common 一致（num-envs=8）；8 env/8 ep 单批 1 clip |
| 采集 schema 复用 | B arm_base `capture_meta` 126 键；所需 119 键全部存在；`CaptureRecorder` 8 个方法齐全；同一 `diag_capture.py` |
| metadata 缓存实测 | hook sha `b1642e61…a557ae`；新鲜 CPU 子进程用真实 metadata.yaml 经 fake 小模块实测：miss=1/hit=1/lossless=True、raw sha 一致、canonical 双解析相同；Phase1 完整场景既有证据 815 loads/lossless=True |
| 训练 hook 隔离 | `clean_child_env` 清除 `P1TRAIN_*`/`P1BENCH_*`/`P1CAPTURE*`；`PYTHONPATH` 仅 hook 目录；新鲜 Python `sitecustomize` 指向 metadata hook；无训练 hook sys.path/env/modules；`isolation_report.ok=true` |
| 状态门 | RUNNING 允许；PAUSING/PAUSED_QUOTA/PAUSED_USER/pause_reason/quota_exhausted_agent/缺失/预算耗尽全部拒绝 |
| 超时与子进程 | 0.5 s 超时实际 SIGTERM 子进程组并返回 -15（墙钟 0.50 s）；worker deadline guard 提前返回 124 并记录 isolation ok |
| 计划 CLI | `--plan --nodes all --json` 0.26 s 返回 ok；默认节点 A831 1000/2000/3000、可选 H0 3000/30000；A831 当前未就绪（训练权重尚未写出），H0 3000/30000 就绪且 preflight 哈希匹配；不写文件 |
| 输出校验器 | 合成夹具（`selftest/synthetic_fixture_NOT_EVAL`，明确非评估结果）正例 ok=true；把缓存加载数改坏后 ok=false 能拦截 |

## 时间与预算提示（供 B/A 决策）

- 历史 Phase1 fixed 55 动作评估单进程实测：1000 轮 484 s（冷启动），5000 轮 209 s，30000 轮 260 s（均含初始化/编译；metadata 缓存命中 814/815）。本入口单动作 8 环境 rollout 步数更少（831 在 H0 上 48–49 步终止；A831 可能到 clip 末 217 帧），主要成本是每新进程初始化/编译，建议 `--time-limit-s` 默认 900 s；预算紧时 B 可设 300–600 s 并在超时后按未完成处理。
- 每个节点完成后读取 `supervisor.json` 的 `wall_s` 计入 A831 9360 s 累计；H0 3000/30000 仅预算允许时显式运行，本入口不自动触发；同目录完整结果不会重复运行。
