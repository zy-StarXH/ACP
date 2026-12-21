# Stage 1 高程图源码索引（C，只读）

任务 `Instinct-ACP-Track-G1-v1`。环境 `G1AcpTrackV1EnvCfg`，runner `ACPRunner`。高程图是默认 `tracker_perception`，不是 Depth 任务。下列行号对应当前工作区源码。815 / 863 不是源码常量，是 `metadata.yaml` 的 `terrains` / `motion_files` 长度；Phase 0 静态审计为 815 个地形、863 条动作。

## 1. 全量入口与默认路径

| 项 | 位置 |
|---|---|
| 注册 | `InstinctMJ/src/instinct_mj/tasks/acp/config/g1/__init__.py` `register_instinct_task` 145–152 行。env `G1AcpTrackV1EnvCfg`，play `G1AcpTrackV1EnvCfg_PLAY`，runner `instinct_mj.rl.acp.runner:ACPRunner` |
| 环境类 | `tasks/acp/env.py` `AcpRlEnv` 10–50 行。终止前多一次 `sim.forward()`，避免运动学滞后一物理步 |
| 默认数据根 | `config/g1/acp_tracking_cfg.py` `MOTION_FOLDER` 28 行：`~/Datasets/acp/acp_motions_v1_50hz`。`TerrainMotionCfg.path` / `metadata_yaml` 143–145 行指向该目录及其中 `metadata.yaml` |
| 换目录 | `scripts/acp/train_on_dataset.py` 11–15 行：进程内若有 `ACP_DATASET`，改 `motion_reference_cfg` 的 buffer 路径后再调用 `instinct_rl.train.main`。`eval_tracker.py` 31–34 行同样改路径 |
| 本仓库数据 | 配置默认路径不是 `datasets/raw/unitree_g1_parkour_94201b8e`。要用全量包必须设 `ACP_DATASET` |
| 读入 | `motion_files/terrain_motion.py` `TerrainMotion._refresh_motion_file_list` 33–48 行：全部 `motion_files`，`terrain_id`，缺省 `weight` 为 1。`AcpTerrainMotion._read_motion_file`（`acp_tracking_cfg.py` 131–136 行）一律走 retarget 读取 |
| 接触侧车 | 同目录 `<stem>.contacts.npz`。`mdp/commands.py` `contacts_sidecar_path` 31–33 行，`AcpReferenceContacts._build_tables` 185–229 行。缺文件即报错。`body_names` 必须等于 `planner.py` `CONTACT_BODIES` 22 行 |
| 进程划分 | `motion_reference_cfg.mp_split_method="None"`（`acp_tracking_cfg.py` 189 行）。`MotionReferenceManager._assign_motion_trajectories_for_this_process` 961–965 行：不切分，每个进程启用全部轨迹 |
| 规模 | Stage 1 默认 `num_envs=4096`，`episode_length_s=10`，`require_full_clip=False`（`acp_tracking_cfg.py` 230–244 行）。物理 200 Hz、`decimation=4`，控制周期 0.02 s（`acp_env_cfg.py` 532–560 行） |

没有 train/val/test 字段，也没有按 `group` 留出测试集。`group` 只用于家族统计：`runner.py` `clip_family` 140–144 行，以及 `eval_tracker.py` 86 行。

## 2. 815 地形布局

生成器要求 `curriculum=True`、`num_cols=1`、`CompactFiledTerrainGenerator`（`acp_tracking_cfg.py` `_set_motion_terrain` 208–226 行）。`num_rows` 占位 0，启动时改成 `len(terrains)`（224–226 行）。

课程模式实际列数是子地形种类数，这里只有 `motion_matched` 一种，所以仍是一列（`mjlab/.../terrain_generator.py` `TerrainGenerator.__init__` 157–159 行，`_generate_curriculum_terrains` 250–268 行）。难度

`difficulty = row / max(num_rows - 1, 1)`，默认区间 `(0, 1)`。

选地形（`terrains/trimesh/mesh_terrains.py` `motion_matched_terrain` 1643–1650 行，以及 `terrain_motion.py` `match_scene` 72–77 行）：

`terrain_idx = int(clip(difficulty * N, 0, N - 1))`，`N = len(terrains)`。

当 `num_rows = N` 时，行 `0 .. N-2` 映射到同号地形，最后一行难度 1 被截到 `N-1`。815 行对 815 个地形是一一对应，不是由易到难的课程。`terrains` 列表顺序就是瓦片顺序；`terrain_id` 可以不连续，匹配用列表下标再读 `terrain_id`。

瓦片 29 m × 18 m，无边（`terrain_layout.py` `TILE_SIZE` 35–38 行）。单列再折成近方阵：`grid_shape` 41–44 行，`CompactFiledTerrainGenerator._get_sub_terrain_position` 63–66 行，`index = row`（只有一列）。815 块时 `nx = ceil(sqrt(815 * 18 / 29)) = 23`，`ny = ceil(815 / 23) = 36`，占地 667 m × 648 m。瓦片中心相对世界原点最远约 448 m（半对角）。注释里的约 300 m 是设计量级，不是 815 的计算结果。任务只用相对 env origin 的量。

有 `terrain_geoms` 时用 box/cylinder/capsule，原点在瓦片中心（1646–1650 行）。否则走网格加 CoACD（`scene_cfg.py` `make_acp_terrain` 62–82 行）。`use_input_origin_frame=True`：瓦片中心 = env origin = 动作原点。

一条地形可对应多条动作。`match_scene` 80–101 行按 `terrain_id` 收集原点；每条动作最多留 49 个（`max_origins_per_motion` 147 行）。全量一一对应时每条动作只有 1 个原点。没有原点的动作在 `_safe_motion_resampling` 120–136 行按当前权重重抽。

## 3. 动作与起点

每个 env 独立、有放回（`acp_tracking_cfg.py` `env_starting_stub_sampling_strategy="independent"` 165 行）。

1. `AmassMotion._sample_assigned_env_motion_selection`（`amass_motion.py` 855–865 行）按 `_motion_weights` 做 `multinomial`。
2. 缓冲自带起点是 `motion_start_from_middle_range=[0,0]`（`acp_tracking_cfg.py` 154–155 行），`_sample_env_motion_start_time`（867–895 行）不改时间，先停在 0。
3. reset 事件 `reset_motion_start_phase`（`mdp/events.py` 39–63 行）在动作已抽到之后、机器人写入之前，调用 `EpisodeStart.set_start_phase`（`mdp/curriculums.py` 70–83 行）覆盖起点。
4. `TerrainMotion._sample_assigned_env_origins`（138–150 行）在该动作的原点里均匀抽一个。全量布局下只有一个。

默认 `mode="bins"`（`acp_env_cfg.py` `make_curriculum` 463–469 行）。runner 在 `ACPRunner.setup_training` 427–430 行挂上 `ReturnBins`。无 runner 时 bins 模式退回均匀相位，上限 `uniform_max_phase=0.98`。

`ReturnBins`（`mdp/reset_bins.py` 86–173 行）把每条片段切成约 1 s 的 bin，起点帧是 `0 .. T-2`，尾段不足半个 bin 就并进前一个。概率

`p = 0.5/B + 0.4 softmax(-25 V / v_max) + 0.1 effort/sum(effort)`。

`ReturnBins` 固定 `difficulty_k=0`，片段失败率不加权。片段权重是其各 bin 概率之和（`update_probabilities` 171–173 行），所以长片段 bin 更多，初始更常被抽到；低回报 bin 随后被 softmax 抬高。抽中片段后再在该片段的 bin 内均匀抽帧，时间写成 `(frame + 0.01) / fps`，使 `floor` 落在这一帧（`ResetBins.set_start_phase` 76–83 行）。

`mode="start"` 从相位 0 开始，评估和 play 用它。`mode="csi"` 是论文表 S4（初相位 0.9，成功则减 0.05，否则加，夹在 `[0, 0.99]`），v1 runner 不启用。CSI 成功还要求骨盆水平误差 `< 0.5 m`（`curriculums.py` 12、104–106 行）。

合法起点：环境事件默认 `legal_start_max_penetration=0.01`（`acp_env_cfg.py` 418–421 行）。`LegalStarts`（`mdp/legal_start.py` 22–107 行）量测无噪声参考对地形的穿透，把非法帧吸到同片段最近合法帧。`mode="start"` 不吸。Stage 1 runner 在第一次 reset 前把该参数改成 `None`（`runner.py` 469–472 行），因此训练不吸帧，只保留机器人 reset 的穿透拒绝。

机器人 reset（`acp_env_cfg.py` 427–446 行）：参考姿态加根位置 `U(±0.05, ±0.05, ±0.01) m`、姿态噪声、关节 `U(±0.1) rad`。`max_penetration=0.01`，最多重抽 3 次，仍穿透则抬出地形。这是 1 cm 阈值，不是接触位置奖励的尺度。

## 4. 课程、难度权重、公平评估

Stage 1 没有地形难度课程。所谓 difficulty 只是地形下标。采样权重来自 `ReturnBins`，不是 metadata 里的 `weight`（那个只作 bin 更新前的初值）。`eta_obs = eta_rew = 0`：`ACPRunnerCfg.contact_source="reference"`（`rl/acp/config.py` 202–206 行）。接触项不随 eta 衰减。`rl_cfg.py` 里的 eta 日程只属于 Stage 2。

公平评估用 `scripts/acp/eval_tracker.py`，不要用训练回报。

- 每条片段从相位 0 起（82–83 行），`episode_length_s=120`，队列固定 `--episodes`（默认 8），只计每个 env 的第一次结束。
- 按片段平均，不按帧平均，避免长片段主导。
- `--mode paper`：`disable_randomization`（`acp_env_cfg.py` 672–698 行），动作延迟 0，动作噪声 0。成功：片段末骨盆水平误差 `< --xy-end`（默认 0.5 m）；`get_up` 改为竖直误差 `< --z-end`（默认 0.1 m）。严格成功再要求九个接触连杆高度偏差 `< --strict-eps`（默认 0.35 m）。
- `--mode robust`：保留训练随机化，动作噪声默认 0.1，且全程最大水平误差 `< 1.0 m`。
- 文档字符串第 6–7 行写 paper 模式会去掉接触与水平位置终止。`main` 里没有这条删除。`base_xy_too_far`（0.5 m）、`foot_pos_too_far`（0.5 m）、`contact_violation` 仍在。paper 的存活率因此严于文档。

`G1AcpTrackV1EnvCfg_PLAY`（267–294 行）同样关随机化、相位 0、120 s、延迟 0，但默认 1 个 env，且不计算片段级成功率。

## 5. Runner 与 env 的差别

策略和价值在想象 MDP 上训练（`rl/acp/mdp.py` `ACPMDP.reward` 405–483 行）。Stage 1 的 env 奖励只喂 `ReturnBins`（`runner.py` `uses_env_reward` 480–483 行）。`eta_rew=0` 时两边权重相同，数值仍不同：env 用传感器 `|Fz|`，想象用世界模型接触概率（`reward` 的 `contact` 参数；几何接触需显式 `use_geo_contact`）。想象终止是软 sigmoid（`soft_termination` 550–565 行），env 是硬阈值。

| 项 | env | Stage 1 runner |
|---|---|---|
| 奖励 | `make_rewards` 真实接触与连杆 | 同公式的解析 FK；接触不是力传感器 |
| 末帧 | `dataset_exhausted`（`envs/mdp/terminations/general.py` 18–41 行）：请求帧 `>= buffer_length` 则 validity 为假，记为 time-out。数据夹到最后一帧（`amass_motion.py` `fill_motion_data` 280–295 行） | 采集额外 `done \|= (f1 >= clip_end)`（`runner.py` 811–813 行），在到达最后有效帧时截断，而不是再迈出一帧。`clip_end = clip_start + clip_len - 1`（`rl/supermimic/motion_lib.py` 35 行） |
| 想象 | 无 | `advance_reference_frame`（`runner.py` 121–124、1209 行）停在末帧，不终止，奖励继续跟踪冻结末帧 |
| 合法起点 | 默认吸到 1 cm 内 | 关闭吸帧；reset 的 1 cm 拒绝仍在 |
| critic 观测 | 有 `critic` 组 | `skip_env_critic_obs=True`（`config.py` 263–265 行），不计算该组 |
| 高程 | actor 用估计骨盆的 17×11 中心 9×7（`observations.py` 36–38、96–97 行；`scene_cfg.py` `height_scanner` 292–306 行，0.1 m，含里程计噪声） | 想象扫描默认精确射线 `exact_scan=True`（`config.py` 194–197 行） |

`episode_end_flags`（127–134 行）：同时 timeout 和失败时，bin 记为 timeout，不记摔倒。`ReturnBins._returns`（138–139 行）：摔倒后续价值 0，片段结束用全体 `V` 的均值，普通 timeout 用下一帧所在 bin 的 `V`。

## 6. 接触奖励、厘米、阈值

九个接触体见 `planner.py` `CONTACT_LINKS` 23–26 行。测量（`mdp/rewards.py` `measured_contact_flags` 23–27 行）：传感器 `acp_contact_forces` 在 4 个物理子步上 `|Fz| > force_threshold`。阈值来自配置，**1.0 N**（`acp_env_cfg.py` 239–242 行），与厘米无关。

| 项 | 权重 | 尺度 | 函数 |
|---|---|---|---|
| `track_contact_label` | 5 | 力 1 N，九体平均 `(c_meas * (2 c_ref - 1))` | `rewards.py` 110–114 |
| `track_contact_pos_base` | 2 | `sigma=1.0` m，`exp(-sum_b \|\|e_b\|\|^2 / sigma^2)` | 117–125 |
| `track_contact_pos_global` | 1 | 同上，且参考骨盆速度 `> 0.1 m/s` 才计入 | 128–139 |
| `track_planned_contact` | 0 | Stage 1 诊断；Stage 2/3 runner 写成 `1.5 * eta_rew` | 191–202；`mdp.py` `weights` 394–402 |

九个接触体误差都是 `d` 米时，位置项为 `exp(-9 d^2)`（`sigma=1`）：

| 偏差 | 单项值 | 相对满分 |
|---|---|---|
| 1 cm | 0.9991 | 约少 0.09% |
| 5 cm | 0.9778 | 约少 2.2% |
| 10 cm | 0.9139 | 约少 8.6% |
| 33.3 cm | 0.3679 | `9 d^2 = 1` |

只有一个身体差 10 cm、其余为零时，该项仍约 0.990。厘米级几何偏差几乎不改变位置奖励。1 cm 出现在起点穿透和 reset 拒绝，5 cm 出现在躯干违规间隙，都不是这个 `sigma`。

标签项是 1 N 上的开关。Stage 1 默认 `simplified_collision=True`（`acp_tracking_cfg.py` 237–251 行），侧车按作者网格标注，`allow_label_collision_mismatch=True`（非 `ACP_ARTICULATED_WRISTS`）。碰撞体差几厘米就可以让 `|Fz|` 跨过 1 N，从而翻转权重为 5 的标签项，同时位置项几乎不动。

`contact_violation`（`mdp/terminations.py` `body_contact_violation` 51–59 行）用的是力向量范数 `> 1 N`，不是 `|Fz|`，并且参考躯干 SDF `> VIOLATION_REF_CLEARANCE = 0.05 m`（`rl/acp/sdf_contact.py` 46 行）。想象里对应距离是 `VIOLATION_D = 0.002 m`（2 mm，同文件 43 行）。

## 7. body_gravcomp

`virtualize_articulation`（`envs/mdp/events/motion_reference.py` 31–58 行）把参考机器人 `body_gravcomp` 写成 1.0。全仓库没有调用它。ACP 场景在 `debug_vis` 关闭时去掉 `robot_reference`（`scene_cfg.py` 250–254 行），Stage 1 事件列表也不写该字段。

`mjlab/src/mjlab/managers/event_manager.py` `_RECOMPUTE_GROUPS` 31–47 行没有 `body_gravcomp`。`recompute_groups` 88–94 行因此给出 `SetConstGroup.NONE`，不会跑 FIXED 重算。这是兼容 mjlab 4.0 之后的行为；当前 Stage 1 训练路径不依赖它。

## 8. 末帧与终止

硬失败（`acp_env_cfg.py` `make_terminations` 473–528 行）：

- `base_pos_too_far`：骨盆 `|z - z_ref| > 0.25 m`（`terminations.py` `pos_far_from_ref` 24–34 行）
- `base_pg_too_far`：投影重力 z 分量差 `> 0.8`（62–74 行）
- `base_xy_too_far`：水平 `> 0.5 m`（37–40 行）
- `foot_pos_too_far`：任一脚三维 `> 0.5 m`（43–48 行）
- `contact_violation`：见上，1 N 且参考间隙 `> 5 cm`

time-out，不是失败：`time_out`（10 s 训练帽，评估里改成 120 s）、`dataset_exhausted`（越过最后一帧）、`illegal_reset_contact`（非手脚在前 2 个策略步接触力 `> 500 N`）。

env 在越帧那一步结束，参考状态夹在末帧。Stage 1 采集在参考已经到达末帧时就 `done`。想象滚动不停在末帧上，也不把末帧当终止。
