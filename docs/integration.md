# Phase 0 联合验收 E10（角色 B）

日期：2026-12-20（Asia/Shanghai）
任务：真实 `Instinct-ACP-Track-G1-v1` 训练环境配置（禁止启动训练），固定种子 42，4 环境 reset + 100 控制步；核验 G1、真实动作文件与接触、对应地形加载、观测/动作 shape 与空间、有限性、CUDA 物理变化与显存；另测 `Instinct-ACP-Depth-Track-G1-v1` 初始化与深度观测数值。
结论：**E10 全部检查通过**（`e10_track.json` 18/18 checks，`e10_depth_track.json` 23/23 checks）；未训练、未改算法、未改共享状态。

证据目录：`artifacts/phase0/integration/`
脚本：`scripts/integration_e10.py`
日志：`logs/workers/B.log`

## 1. 数据与仓库 `ACP_DATASET` 实际机制

真实数据目录：`/root/gpufree-data/ACP/datasets/raw/unitree_g1_parkour_94201b8e`（C 下载并校验，本任务只读）。

按 `InstinctMJ/src/instinct_mj/scripts/acp/train_on_dataset.py:8-13` 的原始机制，在实例化任务配置前设置 `ACP_DATASET` 并覆写模块级 motion buffer：

```python
os.environ["ACP_DATASET"] = <dataset_view>
import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1
if os.environ.get("ACP_DATASET"):
    dataset = os.path.expanduser(os.environ["ACP_DATASET"])
    buffer = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buffer.path = dataset
    buffer.metadata_yaml = os.path.join(dataset, "metadata.yaml")
```

`_set_motion_terrain` 随后把 terrain sub-cfg 指向同一数据集，实际 loader `AcpTerrainMotion` / `MotionMatchedTerrainCfg` / `AcpReferenceContacts` 均原样运行，没有绕过模块。

### 1.1 全量数据静态审计（真实 metadata）

`e10_track.json -> full_dataset_audit`、`e10_depth_track.json -> full_dataset_audit`：

- `metadata.yaml` sha256 `8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d`
- 815 个 terrain、863 个 motion（均覆盖 815 个 terrain_id），`total_frames=400135`，`framerate_hz=50`，`robot_model_exists=True`
- 文件存在性审计：missing motion files **0**、missing contact sidecars **0**、missing terrain files **0**、missing terrain geoms **0**
- 声明动作/接触一一配对（C 的 E07 已逐文件校验 23 关节顺序与接触侧车契约）

### 1.2 为何动态验收使用“完全配对的小型真实子集”

若直接构建全量 815 地形/863 动作的真实 env（`num_envs=4`）：

1. `motion_matched_terrain()` 每个 tile 重新打开并 `yaml.safe_load(metadata.yaml)`（实测 0.567 s/次 × 815 ≈ 7.7 min/env，仅地形构建即 ~8 min）；
2. `reset_motion_start_phase` 的 `LegalStarts` 会扫描全部 **400,135** 个参考帧做穿透检测，按 `num_envs=4` 批量约 100,034 次碰撞测试（实测在 num_envs=1 上 3+ min 未完成），小批量环境下不可行；
3. 任务要求固定 4 环境（不足缩至 1），不能为加速而改成 4096 环境。

经协调者允许（“若全地形构建过重，可另用真实 metadata 关联的少量地形动作子集做小规模验收并说明”），动态 env 使用 **完全配对** 的真实子集：

- 直接取原始 `metadata.yaml` 中 4 个真实 terrain 条目及各自唯一配对 motion 条目（verbatim，不改字段），按原始顺序写入 `tmp/e10_paired_subset/metadata.yaml`（sha256 `7aaf61e6613e6259...`）；`robot/terrains/motions/metadata` 目录为指向原始数据的绝对软链；**未修改原始 dataset 任何文件**。
- 子集完全配对：4 terrain ⇔ 4 motion ⇔ 4 contact sidecar；`match_scene` 不再出现 has-no-origins 警告，每个 motion 的 `selectable_origins=1`，不触发 motion 重采样。

| terrain_id | 地形文件（primitives） | 配对 motion 文件（组） | 帧数 | 接触帧数（9 接触体顺序：左膝,右膝,骨盆,左脚,右脚,左肘,右肘,左手,右手） | 文件 sha256 前缀（npz / contacts） |
|---:|---|---|---:|---|---|
| 88 | `terrains/steps/descent/terrain_0088.stl`（2 box，42 中占 2） | `motions/steps/descent/box_down__zc2_s1.1_000437.npz`（下台阶） | 90 | `[0,0,0,63,66,0,0,0,19]` | `a8789946db49` / `ab1dffb926eb` |
| 118 | `terrains/climbing/terrain_0118.stl`（2 box） | `motions/climbing/climb_58_04.npz`（攀爬） | 201 | `[15,13,0,98,101,0,0,31,28]` | `62973da5064a` / `8c2ba5b64393` |
| 570 | `terrains/ladder_climbing/terrain_0570.stl`（8 prim: box+cylinder） | `motions/ladder_climbing/ladder__ladder_65_zc2_v01.npz`（爬梯） | 154 | `[13,21,0,81,78,0,7,36,20]` | `6cf79d6b7c24` / `12b393b52a39` |
| 706 | `terrains/low_clearance/crouching/terrain_0706.stl`（30 box） | `motions/low_clearance/crouching/long_crouch.npz`（蹲走） | 208 | `[0,0,0,162,159,0,0,0,0]` | `6397fd86abc7` / `cd3e7ece5875` |

合计 4 地形、4 动作、**653 帧**（`LegalStarts` 实测 649 帧，11 帧穿透 >1cm，占 1.69%，无 clip 无合法起始帧）。完整文件/哈希清单：`artifacts/phase0/integration/e10_paired_subset_manifest.json`。`--full-dataset` 选项保留用于后续大机器/长时复测。

## 2. 最小兼容修复记录（原理、差异、补丁）

本任务逐项真实复现了公开 `mjlab@447b0ed` 与 `InstinctMJ@8cb720f` 的 4 处接口/运行时差异并做了最小修复，全部有补丁文件：

| # | 现象/根因 | 最小修复 | 记录文件 |
|---|---|---|---|
| 1 | `mjlab` `ManagerBasedRlEnv.__init__` 直接 `Scene(...)`，不再调用子类 `_create_scene`；InstinctMJ 的 `InstinctRlEnv._create_scene`/`InstinctScene` 被跳过，`hacked_generator` 地形在 mjlab `TerrainEntity` 报 `Unknown terrain type` | 在 `mjlab/src/mjlab/envs/manager_based_rl_env.py` 把 `self.scene = Scene(...)` 改为 `self._create_scene(device) if hasattr(self, "_create_scene") else Scene(...)`；普通 mjlab env 行为不变 | `artifacts/phase0/integration/mjlab_compat_e10.patch` |
| 2 | `mjlab@447b0ed` 的 `Actuator` 只有私有 `_delay_buffer`，无公共 `delay_buffer`；InstinctMJ `SharedDelayPdActuator._init_delay_buffer` 访问 `leader.delay_buffer` 报 `AttributeError` | 在 `mjlab/src/mjlab/actuator/actuator.py` 增加只读 `@property delay_buffer -> self._delay_buffer`（恢复 InstinctMJ 预期接口，含 `rl/acp/sim.py` 等后续复用点） | 同上 `mjlab_compat_e10.patch` |
| 3 | `pytorch_kinematics.mjcf.JOINT_TYPE_MAP` 以 `mujoco.mjtJoint` 枚举成员为 key，而 MuJoCo 4 的 `MjModel.joint.type[0]` 为 `numpy.int32`，原始 `_initialize_robot_kinematics` 调 `pk.build_chain_from_mjcf` 时 `KeyError: np.int32(3)`（E07 阻塞根因） | **持久化在 InstinctMJ 原始调用路径**：`InstinctMJ/src/instinct_mj/motion_reference/motion_reference_manager.py::_initialize_robot_kinematics` 在调用 `pk.build_chain_from_mjcf` 前把 `JOINT_TYPE_MAP` key 规范为 `int`；完全保留原 PK 建链流程；实测 env init 前 key 类型 `mjtJoint`，init 后 `{3:'revolute', 2:'prismatic'}`，原管理器生成 `_robot_kinematics_chain` 23 关节名与 G1/动作文件完全一致 | `artifacts/phase0/integration/instinctmj_compat_e10.patch` |
| 4 | Depth-Track 相机初始化 `torch.inverse(intrinsic_matrices)`（CUDA）触发懒加载 `libtorch_cuda_linalg.so` 失败：torch 以裸 soname `dlopen`，该文件位于 `site-packages/torch/lib`，不在默认 loader 路径 | 在 `scripts/env_activate.sh` 与 `scripts/env_common.py` 将项目 `site-packages/torch/lib` 加入子进程 `LD_LIBRARY_PATH`（与既有 nvidia libs 同机制）；不改系统库；验证 `torch.linalg.inv` CUDA 正常 | 脚本内注释 + 本文件 |

### 2.1 Solver iterations 警告及影响（未打补丁，记录实际结果）

构建 env 时 mjlab 输出：

```
UserWarning: Entity 'robot' has non-default <option> fields (iterations) that will not be propagated by MjSpec.attach(). Use MujocoCfg instead.
WARNING: Attach conflict ... iterations: parent has 100 (default), child has 50, keeping parent value
```

- 原理：`g1_29dof.xml` `<option iterations="50">` 在 mjlab `Scene` 附加实体时被 parent scene 默认 100 覆盖；随后 `Simulation` 执行 `cfg.sim.mujoco.apply(compiled)`。
- 影响：ACP `acp_env_cfg.make_sim()` 显式设置 `iterations=10, ls_iterations=20, timestep=0.005, solver=newton, integrator=implicitfast, cone=pyramidal, jacobian=sparse, ccd_iterations=128, impratio=1.0, gravity=(0,0,-9.81)`；**最终编译模型实测 `compiled_model.opt.iterations=10, ls_iterations=20, timestep=0.005, solver=2(newton), integrator=3(implicitfast), cone=0(pyramidal), jacobian=1(sparse), ccd_iterations=128, impratio=1.0`**。因此 XML 的 50 不生效，最终行为与 ACP 显式 `MujocoCfg` 一致（仓库注释也说明作者 MJCF 50 vs v1 使用 mjlab 10/20）。
- 其他构建观察（未改）：`[reset rejection] batched rejection disabled, using the sequential one: the env model differs from the nominal one in ['geom_aabb','geom_rbound']`；实际走顺序 rejection，重置统计 `[4 reset, 2 resampled, 1 fallback, 0 reference penetrates]`，逻辑正常。

## 3. E10 Track：真实 `Instinct-ACP-Track-G1-v1` 验收

命令（已 source `setup_project_env.sh` + `env_activate.sh`）：

```bash
.conda/acp/bin/python scripts/integration_e10.py \
  --task Instinct-ACP-Track-G1-v1 --num-envs 4 --steps 100 \
  --out artifacts/phase0/integration/e10_track.json
```

证据：`artifacts/phase0/integration/e10_track.json` / `.txt` / `.log`；结果 `ok=True`，18/18 checks 全 True。

### 3.1 配置、G1、地形、动作与接触

- **配置**：真实训练任务 cfg `instinct_mj.tasks.acp.config.g1.acp_tracking_cfg.G1AcpTrackV1EnvCfg`（非 Play），`run_name=g1AcpTrackV1`，`tracker_perception=heightmap`，`simplified_collision=True`，`decimation=4`，`dt=0.005 s`（50Hz policy / 200Hz physics），`episode_length_s=10.0`，`seed=42`，`num_envs=4`；`AcpRlEnv` + `InstinctRlVecEnvWrapper`（与 `train.py` 构造路径一致）。配置含 3 个观测组（policy/planner/critic）、23 个动作关节、19 个 reward terms、8 个 terminations、7 个 events、2 个 commands。
- **编译模型**：`nq=30, nv=29, nu=46, nbody=32, njnt=24, ngeom=123, nmesh=42`；`nu=46` = 23 关节 ×（position+velocity）BuiltinPdActuator；实体暴露 8 个 `SharedDelayPdActuator` 组（与 ACP PD 分组一致）；初始 `ngeom` 中 terrain 几何 42 个 = 选中 4 个地形 `geoms.yaml` 的 primitive 总数 2+2+8+30=42，完全对应。
- **G1**：`Entity`，23 个 hinge joints（`left/right_hip_*`、`knee`、`ankle_*`、`waist_*`、`shoulder_*`、`elbow`），30 bodies，23 个关节名与动作文件 `joint_names`（23）顺序完全一致；PK 建出的 23 关节名与 G1 集合一致（见兼容修复 #3）。
- **地形**：`TerrainImporter`（`hacked_generator` → generator pipeline），`terrain_origins` shape `[4,1,3]`；4 行 difficulty `[0, 1/3, 2/3, 1]` 分别映射 terrain_id `[88,118,570,706]`，origin `[-14.5,-9]`, `[14.5,-9]`, `[-14.5,9]`, `[14.5,9]`；`scene.env_origins` shape `[4,3]` 随机来自 curriculum 4 行；所有选中 terrain 的 STL/geoms.yaml 存在并加载。
- **动作与接触**：
  - `TerrainMotion` buffer：`num_trajectories=4`，`motion_terrain_ids=[88,118,570,706]`，`_all_motion_num_selectable_origins=[1,1,1,1]`，`all_motions_have_origins=True`，4 动作文件 & 4 侧车全部存在。
  - 4 个侧车逐文件核验：`frames` 与 motion 一致 (90/201/154/208)，`framerate=50`，`body_names == CONTACT_BODIES`，`contact_flag` shape `[T,9]`，`contact_pos_w` shape `[T,9,3]` 全有限，`joint_names` 23 个与 G1 完全一致；接触帧数见 1.2 表。
  - `AcpReferenceContacts` 预计算表：`table_num_frames=[90,201,154,208]`，`table_fps=[50,50,50,50]`，`table_flag/valid/pos_w` 形状 `[4,208,9]` / `[4,208,9]` / `[4,208,9,3]`；4 条动作的 table flag 与原始 sidecar `contact_flag` **逐元素完全一致**（`flag_exact_match=True`），`table_valid` 计数（帧×9 身体，table 用 max_frames=208 对齐，合计 119/801/670/347）；`max_clip_length_s=4.16`（Stage1 `require_full_clip=False`，`allow_label_collision_mismatch=True`）。
  - 初始 reset 实际分配（4 env）：env0/1/2 抽到 motion 2（`ladder__ladder_65_zc2_v01.npz`, terrain 570, 各自 frame 34/12/84），env3 抽到 motion 3（`long_crouch.npz`, terrain 706, frame 27）；全部 `terrain_is_built=True`、`terrain_row_origin_matches=True`、`contact_file_exists=True`、`table_flag_matches_sidecar=True`；参考骨盆世界位置与动作文件对应帧+origin 最大差 0.0134 m（50Hz 帧间/插值采样误差量级），四元数差最大 0.017，动作文件实际参与 reference。
- **配对持续性证明**：每一步（100 控制步）对全部 4 env 复查 motion_id/terrain_id/assigned origin/contact 文件/table flag：`invalid_assignment_steps=[]`；100 步内实际出现全部 4 个 motion id `[0,1,2,3]` 与全部 4 个 terrain id `[88,118,570,706]`；期间发生 **24 次 done/自动重置**（20 terminated + 4 truncated，涉及所有 env），自动重置后仍全部有效。
- **附加 reset 路径验证**：
  - 部分重置 `env.reset(env_ids=[0,3])` 0.030 s：motions `[1,2,0,0] -> [0,2,0,2]`，obs 有限，全部配对有效；
  - 自动重置探测：大动作（scale 1.5，固定种子）第 13 步触发 env1 terminated 自动重置，重置后配对仍全部有效、obs 有限。
- **Reset 耗时**：首次 reset 含 wrapper 初始化共 0.969 s；`LegalStarts` 扫描 649 帧（11 illegal, 1.69%），`legal_start_stats=[4,0]`，`reset_penetration_stats=[4,2,1,0]`。

### 3.2 观测/动作 shape 与空间、有限性

| 项 | shape / 空间 | 实测 |
|---|---|---|
| `observation_space` | `Dict`，batch shape (4,)；`single`: policy `Box[468]`、planner `Box[561]`、critic `Box[353]`，low=-inf, high=+inf | reset obs shapes `[4,468] / [4,561] / [4,353]`, dtype float32, all finite |
| `action_space` | `Box[23]`（batch `[4,23]`），low=-inf, high=+inf | `action_manager.total_action_dim=23`，仅 active term `joint_pos`（JointPositionAction scale 0.25）；`last_action_buffer` 与输入最大差 0.0 |
| `InstinctRlVecEnvWrapper` | `num_envs=4, num_obs=468, num_critic_obs=353, num_actions=23, max_episode_length=500`（10.0s / 0.02s） | 与训练 wrapper 契约一致 |

- 观测组 term dims：`policy` 468 = `base_ang_vel[15]` + `projected_gravity[15]` + `joint_pos[115]` + `joint_vel[115]` + `last_action[115]` + `tracker_height_scan[63]` + `contact_targets[27]` + `goal_command[3]`；`planner` 561（`planner_height_scan`）；`critic` 353；`obs_format` 记录全部 term 维度。
- 初始 reset obs：policy mean -0.032 / std 1.108 / range [-6.227, 9.908]；planner mean 0.037 / std 0.457；critic mean 0.054 / std 0.834；全部有限。
- 100 控制步：所有步 `obs_finite=True`、`reward_finite=True`、`physics_finite=True`；reward 返回 shape `[4,1]`（MultiRewardManager 1 组，19 terms，`scale_by_dt=True`），累计 reward/env `[7.483, 7.949, 7.528, 7.255]`。
- 物理变化（CUDA）：`device=cuda:0`，warp device cuda:0；100 步 wall 6.043 s（平均 60.4 ms/step；第 1 步 0.769 s 含首次 kernel 加载，稳态约 0.04–0.06 s/step）；`max_qpos_delta_from_reset=30.61`、`max_qvel_delta_from_reset=45.51`（包含自动重置后新起点，物理状态显著变化）；contact sensor `found` shape `[4,9]`，实测最多 9/9 接触体接触，最大接触力 2176.7 N。
- CUDA 显存：nvidia-smi 占用 1087 MiB → 1397 MiB（**Δ +310 MiB**）；`torch.cuda.mem_get_info` free 24,111,415,296 → 23,786,356,736 B（Δ ~325 MiB）；torch caching allocator `max_allocated=10.75 MB, max_reserved=27.3 MB`（Warp/mujoco_warp 直接经 CUDA runtime 分配，torch allocator 统计不含 Warp 内存，故以 nvidia-smi / mem_get_info 为准）。

## 4. E10 Depth-Track：`Instinct-ACP-Depth-Track-G1-v1` 初始化与深度观测

命令：

```bash
.conda/acp/bin/python scripts/integration_e10.py \
  --task Instinct-ACP-Depth-Track-G1-v1 --num-envs 4 --steps 100 \
  --out artifacts/phase0/integration/e10_depth_track.json
```

证据：`artifacts/phase0/integration/e10_depth_track.{json,txt,log}`；`ok=True`，23/23 checks 全 True。

- **配置**：真实训练 cfg `G1AcpDepthTrackV1EnvCfg`（非 Play），`tracker_perception='depth'`，`run_name=g1AcpDepthTrackV1`，`depth_shape=[20,30]`，`depth_history_frames=8`，`depth_history_skip=5`，`depth_delay_range=[0,1]`，`depth_range=[0.0,2.5]`，`depth_noise=True`；场景 sensors 额外含 `camera`（`NoisyGroupedRayCasterCamera`）。
- **G1/地形/动作/接触**：与 Track 相同（23 joints、4 paired terrains/motions、42 primitive terrain geoms、sidecar/table flag 全部一致；`reset_pairs_valid`、每步配对校验 0 异常，100 步内观测到全部 4 个 motion id 与 4 个 terrain id；19 次 done/自动重置（17 terminated + 2 truncated）后仍有效；部分重置 + 自动重置探测 step 4 均有效）。
- **观测/动作 shape**：policy 因 `concatenate_terms=False` 为 `Dict`，各 term space shape：`base_ang_vel[15]`, `projected_gravity[15]`, `joint_pos[115]`, `joint_vel[115]`, `last_action[115]`, `contact_targets[27]`, `goal_command[3]`, **`depth_image[8,20,30]`**；planner `[561]`、critic `[353]`；action `[23]`；wrapper `num_obs=5205`（所有 policy term flatten 求和）、`num_critic_obs=353`、`num_actions=23`。
- **相机传感器**：`NoisyGroupedRayCasterCamera`，`data_types=['distance_to_image_plane']`，`data_histories={'distance_to_image_plane_noised': 37}`，`update_period=0.02`，`image_shape=[24,34]`；实际输出 shape：raw `[4,24,34,1]`（distance min 0.182, max 1e6 = ray miss/clipping cap, finite），noised `[4,20,30,1]`，history `[4,37,20,30,1]`，全部 finite、归一化范围 [0,1]。
- **深度观测数值（`obs['policy']['depth_image']` shape `[4,8,20,30]`, float32）**：

| 时刻 | min | max | mean | std | distinct values | 帧历史差 mean_abs(frame0−frame7) / adjacent |
|---|---:|---:|---:|---:|---:|---|
| reset / step 1 | 0.0 | 1.0 | 0.5656 | 0.2610 | 2105 | 0.0 / 0.0（初始 history 尚未推进） |
| step 5 | 0.0 | 1.0 | 0.5667 | 0.2624 | 4075 | 0.0836 / 0.0119 |
| step 100 | 0.0 | 1.0 | 0.4846 | 0.3045 | 7089 | 0.1712 / 0.0582 |

  全部 finite、`in_unit_interval_tol_1e-4=True`；per-env reset 统计示例：env0 mean 0.269/std 0.074，env1 mean 0.874/std 0.124，env2 mean 0.525/std 0.119，env3 mean 0.595/std 0.227；非平凡（不同 env/不同步变化明显）；40% 左右饱和 1.0 对应远距/未击中地形（D435i 深度截断归一化到 1.0）。
- **过程**：首次 wrapper 初始化（含 reset）1.054 s；100 控制步 wall 6.346 s（平均 63.5 ms/step，step 1 0.625 s）；所有步 obs/reward/physics 有限；接触最大 9 个，最大接触力 1124.5 N；`max_qpos_delta=30.24`, `max_qvel_delta=45.15`；nvidia-smi 占用 1087→1399 MiB（Δ +312 MiB；比 Track +2 MiB 为深度相机缓冲）；torch allocator max_allocated 11.89 MB。

## 5. 环境导出补齐（Conda + pip freeze）

已写入 `artifacts/phase0/environment/`：

| 文件 | 内容 |
|---|---|
| `conda_env.yml` | `conda env export -p .conda/acp`（194 行，含 conda 区与 pip 区、prefix） |
| `conda_packages_explicit.txt` | `conda list -p .conda/acp --explicit`（conda 包精确 URL，供离线重建 conda 基础层） |
| `conda_packages.txt` | `conda list -p .conda/acp`（含 conda 包列表） |
| `pip_freeze.txt` | `.conda/acp/bin/python -m pip freeze`（157 行，全部锁定包 + editable/VCS 记录） |
| `conda_export.err` | 导出 stderr（空） |

## 6. 证据与复现

| 文件 | 说明 |
|---|---|
| `scripts/integration_e10.py` | E10 唯一集成脚本：构建/审计配对子集、应用 `ACP_DATASET` 机制、建 env、验证 G1/地形/动作/接触/空间/有限性/深度/CUDA 显存、100 步、部分重置、自动重置探测 |
| `artifacts/phase0/integration/e10_track.json` / `.txt` / `.log` | Track 4 env 100 步全部原始指标与检查结果 |
| `artifacts/phase0/integration/e10_depth_track.json` / `.txt` / `.log` | Depth-Track 4 env 100 步与深度观测数值 |
| `artifacts/phase0/integration/e10_paired_subset_manifest.json` | 配对子集来源、原始条目、真实文件 sha256、地形 primitive 计数、软链映射 |
| `artifacts/phase0/integration/mjlab_compat_e10.patch` | mjlab 447b0ed 本地兼容补丁（scene hook + delay_buffer property，2 文件） |
| `artifacts/phase0/integration/instinctmj_compat_e10.patch` | InstinctMJ 持久化 PK `JOINT_TYPE_MAP` 整数键补丁（1 文件；基于提交 8cb720f） |
| `artifacts/phase0/environment/conda_*` / `pip_freeze.txt` | Conda 导出与 pip freeze |

复现命令（每个 shell 先 `cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh && source scripts/env_activate.sh`）：

```bash
.conda/acp/bin/python scripts/integration_e10.py --task Instinct-ACP-Track-G1-v1 --num-envs 4 --steps 100
.conda/acp/bin/python scripts/integration_e10.py --task Instinct-ACP-Depth-Track-G1-v1 --num-envs 4 --steps 100
```

## 7. 限制与交接备注

- 未启动训练、未加载 checkpoint、未改 ACP 算法/MDP/奖励/配置；无共享状态文件（PROJECT_STATE.json/PROGRESS.md）修改、无 Git 提交。
- 兼容补丁：`InstinctMJ` 相对提交 `8cb720f` 有 1 个文件改动（`motion_reference_manager.py`，PK 兼容，`artifacts/phase0/integration/instinctmj_compat_e10.patch`）；`mjlab` 相对 `447b0ed` 有 2 个文件改动（`envs/manager_based_rl_env.py`、`actuator/actuator.py`，`artifacts/phase0/integration/mjlab_compat_e10.patch`）；已分别提交 d83202f 和 ffdc192，重放补丁与 Git 树一致。
- Depth-Track 初始化依赖项目 `torch/lib` 在 `LD_LIBRARY_PATH`（`env_activate.sh`/`env_common.py` 已处理；直接裸跑 Python 可能触发 `libtorch_cuda_linalg.so` dlopen 失败）。
- 全量 815 地形/863 动作动态构建与 `LegalStarts`（400,135 帧）在 4 环境下代价过高（~8 min 解析 + 10 万次碰撞批），E10 动态验收使用完全配对真实子集；全量 metadata 与全部文件/侧车已静态审计为零缺失。若需全量运行动态测试，建议用更大 `num_envs`（注意显存/内存预算）或先由上游优化 `motion_matched_terrain` 的 metadata 重复解析与 `LegalStarts` 批量化，并完整记录。
- `C` 的 E07 原始 `MotionReferenceManager._initialize_robot_kinematics` 已用补丁后的 InstinctMJ 原路径复测成功（无需临时脚本 monkeypatch；`tmp/e10_paired_subset` 可用于快速复测）。

首轮 JSON 中空间上下界使用 Python 的 Infinity 表示无界。后续脚本改为 null 并保留无界标志，便于严格 JSON 解析。显式指定 --out 时，子集清单跟随结果目录。
