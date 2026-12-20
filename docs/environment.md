# Phase 0 环境部署与验收（角色 B）

日期：2026-12-20（Asia/Shanghai）
项目根：`/root/gpufree-data/ACP`
Conda prefix：`/root/gpufree-data/ACP/.conda/acp`（Python 3.11）
范围：仅部署与验收 E02/E03/E04/E05/E08；未训练、未改算法、未改共享状态。
所有证据均在 `artifacts/phase0/{environment,gpu,renders}`，脚本在 `scripts/env_*`，进度在 `logs/workers/B.log`。

## 1. 主机、路径与隔离边界

| 项 | 实测值 |
|---|---|
| 主机 | `gpufree-container` |
| 项目挂载 | `/root/gpufree-data` ext4（49G，初始可用 49G） |
| GPU | NVIDIA GeForce RTX 4090，24564 MiB（torch 报告 24080.88 MiB），capability 8.9，128 SM |
| 驱动 / nvcc | 580.126.09（CUDA 13.0 driver）/ nvcc 12.8.93 |
| CPU / 内存 | 128 cores / 503 GiB，cgroup memory.max 50 GiB |
| InstinctMJ | commit `a79a54086d8f070cd6441607136dd8a237894f19`（原克隆保留，未重复克隆） |
| mjlab | `/root/gpufree-data/ACP/mjlab`，固定 commit `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`（工作树干净） |
| 状态文件 | `PROJECT_STATE.json` 启动/结束状态 `RUNNING` |

隔离措施：
- 只向项目内 `.conda/acp`、`.conda/pkgs`、`.cache/`、`tmp/`、`artifacts/`、`logs/` 写入；未安装到 `/opt/conda` base 或 `isaaclab`，未改系统包、认证或 `/root`。
- `conda create` 使用 `CONDA_REGISTER_ENVS=false`，`/root/.conda/environments.txt` 保持原有两行未变。
- InstinctMJ 的 `write_acp_g1_mjcf()` 会写 `~/.cache/instinct_mj`；所有脚本通过 `scripts/env_common.py` 将**进程级** `HOME` 指向项目内 `tmp/home`，`/root/.cache/instinct_mj` 不存在（证据：`ls` 空）；`tmp/home/Datasets/acp/acp_motions_v1_50hz` 为指向 `datasets/raw/unitree_g1_parkour_94201b8e` 的软链，仅用于实例化 ACP 配置，未修改数据。
- 主机 `/usr/lib/x86_64-linux-gnu/libcudnn.so.9` 为 9.8.0，与锁定 torch 2.15.0+cu132 编译期 cuDNN 9.26（wheel `nvidia-cudnn-cu13 9.26.0.51`）冲突。`scripts/env_activate.sh` 与 `scripts/env_common.py` 将项目内 `.conda/acp/lib/python3.11/site-packages/nvidia/{cudnn,nvshmem,nccl,cusparselt,cu13}/lib` 前置到**子进程** `LD_LIBRARY_PATH`，不改主机库；验证 `torch.backends.cudnn.version() == 92600`。

## 2. 下载/磁盘预算

预算脚本：`scripts/env_budget.py`（读取 `InstinctMJ/uv.lock`，无网络）。
- 锁定 155 个 registry 包（另有 editable `instinct-mj`、`mjlab` 与 git `instinct-rl`）：按 Linux x86_64 / CPython 3.11 选择 wheel，预计下载 **3.395 GiB**（`uv.lock` 中缺 size 的 nvidia-index `warp-lang 1.20.0` 采用 PyPI 同 sha256 wheel 的实际大小 150,140,619 B）；conda Python 约 0.15 GiB。
- 预算估算：环境 + 缓存约 **11.31 GiB**，低于 30 GiB 上限；预留 5 GiB 满足（估算时可用 45.6 GiB）。
- 安装后实测（`artifacts/phase0/environment/budget.json`，同一 inode 硬链接去重，uv 将 `archive-v0` 硬链接进 `.conda/acp`）：
  - `.conda/acp` 7.456 GiB，`.conda/pkgs` 1.484 GiB（含 conda-forge repodata 缓存），`.cache/uv` 8.608 GiB；
  - 三者去重合计 **10.294 GiB**（≤30 GiB）；项目根合计 10.676 GiB；磁盘剩余 **38.124 GiB**（>5 GiB 安全余量）。

## 3. 安装与复现

完整脚本：`scripts/env_setup.sh`。实际步骤：
1. `source scripts/setup_project_env.sh`；检查项目挂载。
2. `CONDA_REGISTER_ENVS=false conda create -p /root/gpufree-data/ACP/.conda/acp --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge python=3.11 pip -y` → **Python 3.11.18**、pip 26.3.1（日志 `artifacts/phase0/environment/conda_create.log`）。
3. 克隆 mjlab 到项目内 `mjlab/` 并固定 `447b0ed`。
4. 对 InstinctMJ 应用最小兼容补丁（见第 4 节，补丁文件 `configs/instinctmj_mjlab_compat.patch`）。
5. 导出锁定依赖：`cd InstinctMJ && uv export --frozen --no-dev --no-emit-project --format requirements-txt` → 156 条 registry 需求（`artifacts/phase0/environment/requirements-lock.txt`、`requirements-registry.txt`）。
6. 下载源：直连 `files.pythonhosted.org` 经代理仅约 0.1–1.5 MB/s（`uv sync --frozen` 慢，已中止，留痕 `uv_sync.log`）；改用清华 PyPI 镜像 `https://pypi.tuna.tsinghua.edu.cn/simple`，保持锁定版本与 sha256 校验：
   `uv pip install --python "$ACP_PREFIX/bin/python" --no-deps --require-hashes --default-index https://pypi.tuna.tsinghua.edu.cn/simple -r artifacts/phase0/environment/requirements-registry.txt`（日志 `uv_pip_install.log`，`Resolved 155 packages`，全部 hash 通过）。
7. 安装 bootstrap 之外的 3 个直接依赖：
   - `uv pip install --python "$ACP_PREFIX/bin/python" --no-deps -e ./mjlab` → `mjlab==1.6.0`
   - `uv pip install --python "$ACP_PREFIX/bin/python" --no-deps "instinct-rl @ git+https://github.com/project-instinct/instinct_rl.git@3a2844890387eda6d93a4465cdef9e767aba8546"` → `instinct-rl==1.0.2`
   - `uv pip install --python "$ACP_PREFIX/bin/python" --no-deps -e ./InstinctMJ` → `instinct-mj==0.1.0`
   （日志 `uv_pip_editable.log`；pip/setuptools 保留在 conda prefix 中，未执行会删除它们的 `uv sync`。）
8. 验证：`.conda/acp/bin/python -m pip check` → `No broken requirements found.`

## 4. mjlab 兼容性定位、差异与最小补丁

**问题**：InstinctMJ README 要求 `mjlab 1.6.1`（`stable/mjlab-v1.6.1`，含 MuJoCo Warp 4.0.1 支持）放在 `../mjlab`；但公开上游：
- PyPI `mjlab 1.6.1` 与 git tag `v1.6.1`（commit `11ffee9`）依赖 `mujoco~=3.11.0`、`mujoco-warp~=3.11.0`，与 InstinctMJ `uv.lock` 的 `mujoco-core 4.0.1`/`mujoco-warp 4.0.1` 不匹配；
- 上游公开 refs（12 branches、tags 至 v1.6.1）**不存在** `stable/mjlab-v1.6.1` 分支；
- 上游 `main` 的 commit `447b0ed`（2026-12-07）包含 `c855b31` “Upgrade MuJoCo and MuJoCo Warp to 4.0.1 (#1319)”（2026-11-11），是公开的兼容 MuJoCo 4.0.1 源码。按协调者指示固定 `447b0ed`。

**真实差异**（未伪造版本、未跳过依赖检查）：
| 项 | InstinctMJ 原 `uv.lock` 记录 | 实际 `mjlab@447b0ed` |
|---|---|---|
| 版本 | `1.6.1` | `pyproject.toml` 实际为 `1.6.0` |
| MuJoCo | `mujoco-core[rendering]~=4.0.1`, `mujoco-warp~=4.0.1` | 同左（4.0.1） |
| torch | `>=2.7.0`（extras cu128/cpu） | `>=2.14.0`（extras cu130/cu126/cpu）；锁定 `2.15.0` 满足 |
| rsl-rl-lib | `>=5.4.2` | `==5.5.2`；锁定 `5.5.2` 满足 |
| viser / mjviser | `>=1.0.27` / `>=0.0.17` | `>=1.1.1` / `>=0.0.17`；锁定 `1.1.1` / `0.0.17` 满足 |
| 其他 | warp-lang>=1.15.0、onnxscript>=0.5.4、scipy>=1.15、trimesh>=4.8.3、imageio-ffmpeg<0.8 | 锁定 `1.20.0`/`0.6.2`/`1.17.1`/`4.11.2`/`0.6.0` 全部满足 |
| 事件 API | InstinctMJ 使用 `mjlab.managers.event_manager.RecomputeLevel` | `c855b31` 删除了 `RecomputeLevel`，`requires_model_fields(*fields)` 自动推断 set_const 组 |

**已记录的最小可复现补丁**（`configs/instinctmj_mjlab_compat.patch`；InstinctMJ 兼容提交 8cb720f，涉及 5 个文件；mjlab 工作树保持干净）：
1. `InstinctMJ/pyproject.toml`：`mjlab==1.6.1` → `mjlab==1.6.0`（匹配上游 `447b0ed` 的真实版本）。
2. `InstinctMJ/uv.lock`：在项目内运行 `uv lock`，仅更新 mjlab 包条目版本与 `[package.metadata].requires-dist` 为真实值（其余 158 个包版本不变）。
3. 与 mjlab 4.0 API 对齐（3 文件 4 处装饰器）：移除 `RecomputeLevel` 导入及 `recompute=RecomputeLevel.*` 参数，改为 `@requires_model_fields(fields...)`：
   - `src/instinct_mj/tasks/locomotion/mdp/events.py`（`randomize_rigid_body_mass`）
   - `src/instinct_mj/envs/mdp/events/motion_reference.py`（`virtualize_articulation`）
   - `src/instinct_mj/envs/mdp/events/randomization.py`（`randomize_rigid_body_com`）
   语义：mjlab 4.0 根据字段自动映射 `SetConstGroup`（`body_mass/body_ipos/body_inertia/body_iquat` 等均在新 `_RECOMPUTE_GROUPS` 内）；`body_gravcomp` 在新表无派生常量项（不再强制 `set_const_fixed`），属上游 `c855b31` 行为变化，已记录。
4. 未修改 mjlab 源码/版本号；`pip check` 通过；`uv export` 的 156 个 registry 包均用 `--require-hashes` 校验安装。

## 5. E02 版本 / 路径 / 导出 / pip check（通过）

脚本：`scripts/env_verify.py`（`source scripts/setup_project_env.sh && source scripts/env_activate.sh && .conda/acp/bin/python scripts/env_verify.py`，rc=0）。
证据：`artifacts/phase0/environment/env_verify.{json,txt}`、`instinct_list_envs.txt`。

- Python：3.11.18；`sys.executable=/root/gpufree-data/ACP/.conda/acp/bin/python`（real：`.../bin/python3.11`）；`sys.prefix == /root/gpufree-data/ACP/.conda/acp == base_prefix`（非 venv、非 isaaclab/base）；`conda-meta` 存在；pip 26.3.1；`PYTHONNOUSERSITE=1`。
- `all_import_ok=True`（17 组导入/导出检查，含 `mjlab.envs.ManagerBasedRlEnv`, `mjlab.sim.Simulation`, `mjlab.viewer.OffscreenRenderer`, `instinct_mj.tasks.registry` 及 ACP runner/env 入口、`instinct_mj.assets.acp_g1.get_acp_g1_spec`、`mujoco_warp.*`、`warp.*`）。
- `location_checks_ok=True`：所有第三方包位于 `.conda/acp/lib/python3.11/site-packages`；mjlab/instinct_mj 源码位于项目内 `mjlab/src`、`InstinctMJ/src`；无 base/isaaclab/site 包混入。
- `pip check` rc=0：`No broken requirements found.`。
- 控制台入口导出全部存在且可执行：`instinct-train`, `instinct-play`, `instinct-list-envs`, `instinct-supermimic-eval`, `instinct-amass-filter`, `train`, `play`, `list-envs`, `export-scene`；`instinct-list-envs` 实际运行 rc=0，列出 **31 个任务，其中 10 个 ACP 任务**。
- 关键版本：

| 包 | 版本 | 包 | 版本 |
|---|---|---|---|
| Python | 3.11.18 | torch | 2.15.0+cu132 |
| torchvision | 0.29.2 | triton | 3.9.0 |
| mujoco-core | 4.0.1 | mujoco-warp | 4.0.1 |
| warp-lang | 1.20.0 | numpy | 2.4.2 |
| scipy | 1.17.1 | opencv-python | 4.13.0.92 |
| mjlab | 1.6.0 (@447b0ed) | instinct-mj | 0.1.0 (editable) |
| instinct-rl | 1.0.2 (@3a28448) | rsl-rl-lib | 5.5.2 |
| viser | 1.1.1 | mjviser | 0.0.17 |
| trimesh | 4.11.2 | onnxruntime | 1.24.2 |
| cuda-toolkit | 13.2.2 | nvidia-cudnn-cu13 | 9.26.0.51 |

## 6. E03 CUDA 运算与显存（通过）

脚本：`scripts/env_gpu_check.py`，rc=0。证据：`artifacts/phase0/gpu/gpu_check.{json,txt}`、`nvidia_smi_before.txt`、`nvidia_smi_after.txt`。

- `torch.cuda.is_available()=True`，设备 `NVIDIA GeForce RTX 4090`，capability `[8, 9]`，128 SM，总显存 24,080.88 MiB；torch 2.15.0+cu132，CUDA 13.2，cuDNN `92600`（9.26.0）。
- 数值正确性：128x64 @ 64x96 与 CPU 参考最大绝对误差 `1.144e-05`，`allclose(atol=rtol=1e-3)=True`；1e6 元素 float64 逐元素+归约和误差 0.0。
- 实测算力（8192³ matmul，CUDA events 计时，20 iters）：FP32 **53.93 TFLOP/s**（20.388 ms），BF16 **169.29 TFLOP/s**（6.495 ms），FP16 **164.87 TFLOP/s**（6.669 ms）。
- 显存分配实测：分配 2 GiB float32 张量后 `memory_allocated=2.007 GiB`，`reserved=2.041 GiB`，`max_allocated=2.007 GiB`，`max_reserved=2.041 GiB`；`mem_get_info` 可用显存 24,773,328,896 → 22,493,724,672 B（释放后回落 24,664,276,992 B）。测试后 GPU 无残留进程（`nvidia-smi` 560 MiB / 空闲）。
- `checks` 全 True，`ok=True`。

## 7. E04 MuJoCo Warp GPU G1 真实 step 数值（通过）

脚本：`scripts/env_mujoco_warp_g1.py`，rc=0。证据：`artifacts/phase0/gpu/mujoco_warp_g1_step.{json,txt}`。

- 模型：InstinctMJ 原始 `InstinctMJ/src/instinct_mj/assets/resources/acp_g1/g1_29dof.xml`（`get_acp_g1_spec(simplified_collision=False, articulated_wrists=False)`：pelvis free joint + 23 hinge joints，meshes 碰撞体）；脚本添加 1 个地面 plane 与 23 个 torque motor（effort 限幅取自关节 `actuatorfrcrange`：88/139/50/25 N·m）。
- 编译后：`nq=30, nv=29, nu=23, nbody=31, ngeom=82`；物理参数与 InstinctMJ `make_sim()` 一致：`dt=0.005 s`（200 Hz）、implicitfast、Newton solver、iterations=10、ls_iterations=20、tolerance=1e-8、ls_tolerance=0.01、pyramidal cone、sparse Jacobian、impratio=1.0、gravity=(0,0,-9.81)、ccd_iterations=128。
- 运行：MuJoCo 4.0.1 + mujoco_warp 4.0.1 + warp 1.20.0，`cuda:0`，`put_model/put_data(nworld=1, nconmax=128, njmax=700)`；`wp_data` 经 `wp.to_torch` 零拷贝为 torch tensor，与 torch CUDA stream 统一（`torch_stream=0`, `warp_stream=0`）；PD 控制增益复制自 `acp_tracking_cfg.py`（hip 88/2、knee 139/3、ankle 35/0.8、waist 88/2 或 50/1、shoulder 35/0.8 或 40/1，力矩限幅）。
- 初始位姿：base `(0,0,0.78)`、quat `(1,0,0,0)`、`G1_CFG.InitialStateCfg` 关节目标；连续执行 **400 步 = 2.000 s 仿真时间**，全部数值有限。
- 真实 step 数值（完整快照见 JSON）：

| step | t (s) | base pos (x,y,z) | ctrl L2 norm | nacon |
|---:|---:|---|---:|---:|
| 1 | 0.005 | (0.0, -0.0, 0.779755) | 0.000 | 0 |
| 10 | 0.050 | (0.0, 0.0, 0.766511) | 0.000 | 0 |
| 20 | 0.100 | (-0.003104, -9e-06, 0.747423) | 33.043 | 26 |
| 50 | 0.250 | (0.013326, -6.1e-05, 0.748552) | 23.350 | 24 |
| 100 | 0.500 | (0.026947, -0.00019, 0.749355) | 22.341 | 24 |
| 200 | 1.000 | (0.102088, -0.000392, 0.744864) | 21.057 | 24 |
| 300 | 1.500 | (0.389940, -0.000671, 0.651935) | 27.818 | 6 |
| 400 | 2.000 | (0.969903, -0.001032, 0.096095) | 16.939 | 11 |

- 末态：`base_pos=(0.969903, -0.001032, 0.096095)`, `base_quat=(0.629778, 0.003042, 0.776768, -0.001418)`, `root_linvel=(0.023295, 0.004434, 0.160177)`, `joint_qpos_norm=1.447953`, `ctrl_norm=16.939`, `nacon=11`, `time_s=1.999998`（float32 累加误差），`all_finite=True`。说明：未训练、纯 PD 测试轨迹 2 s 后前倾倒下，属正常物理结果（并非稳定站立验证）。
- 性能：warm Warp 缓存下首步 0.774 s，总 5.466 s（400 步，含 10 次快照同步），约 **73.2 steps/s**；首次冷缓存编译 Warp kernel 约 3.5 分钟（缓存在项目 `.cache/warp`，现 23 MiB）。两次重复运行的轨迹差约 1e-6 m 量级（GPU solver 原子操作非严格 bitwise 确定性），量级一致。
- `checks`：`all_finite/time_matches/base_dropped_or_moved/nonzero_contacts_seen/ctrl_nonzero` 全 True，`ok=True`。

## 8. E05 枚举全部 ACP 配置（通过）

脚本：`scripts/env_enum_configs.py`，rc=0。证据：`artifacts/phase0/environment/acp_configs.{json,txt}`。

- 注册表共 **31** 个任务（`instinct_mj.tasks.registry.list_tasks()` / `instinct-list-envs` 一致），其中 **10 个 ACP 任务**，全部 cfg factory 实例化成功（非 Play + Play + RL cfg），`ok=True`；共记录 **67** 条 ACP 配置符号（dataclass / factory / 常量）与 **28** 条环境变量引用。
- 默认 `MOTION_FOLDER = "~/Datasets/acp/acp_motions_v1_50hz"`；实例化时仅在项目 `tmp/home` 建立指向 `datasets/raw/unitree_g1_parkour_94201b8e` 的软链读取 `metadata.yaml`，未写数据集。
- 公共环境特征：`decimation=4`，`sim.mujoco.timestep=0.005`（策略 50 Hz / 物理 200 Hz），`simplified_collision=True`，`AcpRlEnv`（entry `instinct_mj.tasks.acp.env:AcpRlEnv`），配置了 8 个 terminations、18-19 个 rewards（见 JSON）、`policy/planner/critic` 三个观测组。
- ACP 任务枚举表：

| Task ID | Env cfg | Play cfg | RL cfg | Runner | num_envs | episode_len_s | perception | RL exp / iters / contact_source |
|---|---|---|---|---:|---:|---|---|
| `Instinct-ACP-Track-G1-v1` | `G1AcpTrackV1EnvCfg` | `G1AcpTrackV1EnvCfg_PLAY` | `G1AcpTrackRunnerCfg` | `ACPRunner` | 4096 | 10.0 | heightmap | `g1AcpTrackV1` / 30000 / reference |
| `Instinct-ACP-Track-G1-Play-v1` | `G1AcpTrackV1EnvCfg_PLAY` | `G1AcpTrackV1EnvCfg_PLAY` | `G1AcpTrackRunnerCfg` | `ACPRunner` | 1 | 120.0 | heightmap | `g1AcpTrackV1` / 30000 / reference |
| `Instinct-ACP-Stage2-G1-v1` | `G1AcpStage2V1EnvCfg` | `G1AcpTrackV1EnvCfg_PLAY` | `G1AcpStage2RunnerCfg` | `ACPRunner` | 2048 | 20.0 | heightmap | `g1AcpStage2V1` / 10000 / mixed |
| `Instinct-ACP-Stage3-G1-v1` | `G1AcpStage3V1EnvCfg` | `G1AcpStage3V1EnvCfg_PLAY` | `G1AcpStage3RunnerCfg` | `ACPStage3Runner` | 2048 | 120.0 | heightmap | `g1AcpStage3V1` / 10000 / planner |
| `Instinct-ACP-Stage3-G1-Play-v1` | `G1AcpStage3V1EnvCfg_PLAY` | `G1AcpStage3V1EnvCfg_PLAY` | `G1AcpStage3RunnerCfg` | `ACPStage3Runner` | 1 | 120.0 | heightmap | `g1AcpStage3V1` / 10000 / planner |
| `Instinct-ACP-Depth-Track-G1-v1` | `G1AcpDepthTrackV1EnvCfg` | `G1AcpDepthTrackV1EnvCfg_PLAY` | `G1AcpDepthTrackRunnerCfg` | `ACPRunner` | 2048 | 10.0 | depth | `g1AcpDepthTrackV1` / 30000 / reference |
| `Instinct-ACP-Depth-Track-G1-Play-v1` | `G1AcpDepthTrackV1EnvCfg_PLAY` | `G1AcpDepthTrackV1EnvCfg_PLAY` | `G1AcpDepthTrackRunnerCfg` | `ACPRunner` | 1 | 120.0 | depth | `g1AcpDepthTrackV1` / 30000 / reference |
| `Instinct-ACP-Depth-Stage2-G1-v1` | `G1AcpDepthStage2V1EnvCfg` | `G1AcpDepthTrackV1EnvCfg_PLAY` | `G1AcpDepthStage2RunnerCfg` | `ACPRunner` | 2048 | 20.0 | depth | `g1AcpDepthStage2V1` / 10000 / mixed |
| `Instinct-ACP-Depth-Stage3-G1-v1` | `G1AcpDepthStage3V1EnvCfg` | `G1AcpDepthStage3V1EnvCfg_PLAY` | `G1AcpDepthStage3RunnerCfg` | `ACPStage3Runner` | 2048 | 120.0 | depth | `g1AcpDepthStage3V1` / 10000 / planner |
| `Instinct-ACP-Depth-Stage3-G1-Play-v1` | `G1AcpDepthStage3V1EnvCfg_PLAY` | `G1AcpDepthStage3V1EnvCfg_PLAY` | `G1AcpDepthStage3RunnerCfg` | `ACPStage3Runner` | 1 | 120.0 | depth | `g1AcpDepthStage3V1` / 10000 / planner |

- 观测组：`policy`（proprio 5 帧历史 + `contact_targets` + `goal_command`，depth 变体另含 `depth_image` 8 帧 20×30 堆叠替代 `tracker_height_scan` 9×7）、`planner`（`planner_height_scan` 17×11）、`critic`（353 维特权观测）；动作：`joint_pos` 23 关节位置偏移 scale 0.25（`ACP_ARTICULATED_WRISTS=1` 时 29 关节）。
- 配置符号包含：`G1Acp*EnvCfg*`/`TerrainMotionCfg`/`AcpTrackEnvCfg`/`AcpStage3EnvCfg`/`AcpSceneCfg`/`AcpStage3SceneCfg` 及 mdp/terrain/viewer 子配置；RL：`G1Acp*RunnerCfg`, `AcpDepthEncoderConv2dCfg`, `AcpDepthPolicyCfg`, `ACPRunnerCfg`, `ACPStage3Cfg`。
- 环境变量覆盖（文档记录）：`ACP_ARTICULATED_WRISTS`, `ACP_DATASET`, `ACP_ARM_EFFORT_SCALE`, `ACP_WRIST_TRACK_SCALE`, `ACP_TORQUE_RATIO_WEIGHT`, `ACP_TORQUE_SOFT_RATIO`, `ACP_TORQUE_EXCESS_SCALE`, `ACP_ARM_TORQUE_MULT`, `ACP_ARM_QUIET_WEIGHT/VEL_SCALE/ACT_SCALE/WRIST_MULT`, `ACP_STEP_WM_COMPILE_MODE`, `CUDA_VISIBLE_DEVICES`（逐行位置见 `acp_configs.txt`）。

## 9. E08 G1 离屏渲染（通过）

脚本：`scripts/env_render_g1.py`，rc=0，`MUJOCO_GL=egl`。证据：`artifacts/phase0/renders/render_report.{json,txt}` 及 PNG。

1. **ACP G1 直接离屏渲染**（`mujoco.Renderer`，960×720，EGL）：使用 InstinctMJ 原始 `g1_29dof.xml` 视觉网格，添加棋盘地面/天空盒/主辅光；初始默认位姿 4 视角 + 抬右臂位姿 1 视角，共 5 张，全部非空白（`std 67.9–77.8`，`nonblack_fraction=1.0`）：
   - `artifacts/phase0/renders/g1_acp_front34_default.png` (front-3/4, 325,985 B, mean 163.02, std 67.92)
   - `artifacts/phase0/renders/g1_acp_side_default.png` (side, 242,208 B, mean 168.61, std 69.72)
   - `artifacts/phase0/renders/g1_acp_back34_default.png` (back-3/4, 309,680 B, mean 165.39, std 69.21)
   - `artifacts/phase0/renders/g1_acp_upper_default.png` (upper body closeup, 241,075 B, mean 167.61, std 77.84)
   - `artifacts/phase0/renders/g1_acp_front34_wave.png` (wave pose, 326,689 B, mean 162.46, std 68.66)
   渲染 5 张耗时 4.289 s；已人工查看确认机器人网格/光照/地面阴影正常。
2. **mjlab 内置 G1 环境离屏渲染（附加验证）**：`Mjlab-Velocity-Flat-Unitree-G1` play cfg（`num_envs=1`, `device="cuda:0"`, `render_mode="rgb_array"`, `OffscreenRenderer`），`env.reset()` 后取帧成功：`artifacts/phase0/renders/g1_mjlab_env_flat_offscreen.png`（480×640×3，118,689 B，mean 48.56，std 47.27，nonblack=0.6032）；观测键 `actor/critic`。说明：该内置任务默认无天空盒、地形为蓝色棋盘；机器人位于地面，画面有效。

## 10. 脚本 / 证据索引

| 文件 | 用途 |
|---|---|
| `scripts/env_setup.sh` | 一键复现环境安装（conda prefix + mjlab pin + 补丁 + hash 校验安装） |
| `scripts/env_activate.sh` | source 在 `setup_project_env.sh` 后，隔离项目 NVIDIA 库与 `MUJOCO_GL=egl` |
| `scripts/env_common.py` | 进程级 `LD_LIBRARY_PATH`/`HOME` 沙箱辅助（被各脚本复用） |
| `scripts/env_budget.py` | 解析 `uv.lock` 预算 + 当前磁盘/inode 去重占用，写 `budget.json` |
| `scripts/env_verify.py` | E02 版本/路径/导入导出/控制台入口/`pip check` |
| `scripts/env_gpu_check.py` | E03 CUDA 正确性、算力、显存 |
| `scripts/env_mujoco_warp_g1.py` | E04 InstinctMJ ACP G1 MuJoCo Warp GPU 400 步真实数值 |
| `scripts/env_enum_configs.py` | E05 全部 ACP 任务/配置符号/环境变量枚举 |
| `scripts/env_render_g1.py` | E08 EGL 离屏渲染（ACP G1 5 视图 + mjlab 内置 G1 环境帧） |
| `artifacts/phase0/environment/` | `budget.json`, `env_verify.*`, `acp_configs.*`, `instinct_list_envs.txt`, `conda_create.log`, `uv_pip_install.log`, `uv_pip_editable.log`, `uv_sync.log`, `requirements-*.txt`, `instinctmj_mjlab_compat.patch`, `upstream_snapshot/` |
| `artifacts/phase0/gpu/` | `gpu_check.*`, `nvidia_smi_{before,after}.txt`, `mujoco_warp_g1_step.*` |
| `artifacts/phase0/renders/` | 6 张 PNG + `render_report.*` + `render.stdout` |
| `logs/workers/B.log` | B 进度检查点 |

## 11. 已知限制 / 交接备注

- 基础环境检查后完成了 [E10 联合测试](integration.md)，未训练。E04/E08 使用 InstinctMJ 原始 ACP G1 模型与 mjlab 内置 G1 环境做真实 GPU 步进/渲染验证。
- InstinctMJ 工作树含 5 个已记录补丁文件（已提交 8cb720f）；`configs/instinctmj_mjlab_compat.patch` 可 `git -C InstinctMJ apply` 复现。mjlab 保持 `447b0ed` 干净工作树。
- 若后续出现公开 `stable/mjlab-v1.6.1` 分支，需重新核对 `RecomputeLevel`/`requires_model_fields` 与版本号，并撤销本兼容补丁后复测。
- 主机 cuDNN 9.8 与锁定 torch 9.26 冲突需通过 `scripts/env_activate.sh`（或脚本内 `env_common.ensure_nvidia_lib_path()`）隔离；直接运行裸 Python 会触发 torch cuDNN 版本检查错误。
- 新进程首次加载 MuJoCo Warp 会编译 kernel（约 3–4 分钟，单核 CPU），之后走项目 `.cache/warp` 缓存（23 MiB）；请保留该缓存以加速复测。
- conda repodata 缓存占 `.conda/pkgs/cache` 约 1.3 GiB，可按需保留/清理，不影响复现；当前 env+cache 去重 10.294 GiB 远低于 30 GiB 预算。

## 存储和恢复

运行 `bash scripts/check_storage.sh` 验证真实路径与设备。初始和本轮系统盘已用均显示 6.4 GiB。数据盘使用约 11 GiB。环境与 uv 缓存共享硬链接，按同一条 du 命令去重。Orca 自身会话和认证仍由客户端管理。

新终端先运行 `source scripts/setup_project_env.sh`，再运行 `python scripts/check_resume.py`。用 `bash scripts/test_resume.sh` 验证正常复用、模拟用户暂停和已完成状态，真实状态文件保持不变。测试没有耗尽额度或触发外部 Bot。恢复前按 AGENTS.md 检查实际 Worker、进程和额度。

E07 初次执行发现 /root/.cache/instinct_mj 下两份 G1 XML，合计 59761 字节，与项目内副本校验一致。已修复脚本进程级 HOME 并复测，不修改全局 HOME 或清理系统目录。

E10 后固定 InstinctMJ d83202f 与 mjlab ffdc192，重建时 env_setup.sh 在基础版本上顺序应用 configs 中的兼容补丁。已用独立 Git 索引验证重放结果与当前源码一致。
