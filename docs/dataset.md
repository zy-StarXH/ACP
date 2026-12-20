# TerrainMotion 数据集

InstinctMJ `acp` 分支 README 指定的数据入口是 BotWorld 资产 [Unitree_G1_Parkour_Dataset](https://botworld.enkeebot.com/asset/94201b8e-0cba-4bfb-86d0-95f1a5c3f291)（`94201b8e-0cba-4bfb-86d0-95f1a5c3f291`）。页面状态为 `published`、`visibility=public`、`usageBlocked=false`，页面许可证为 CC0-1.0。下载使用站点公开画廊列出的文件地址，没有登录，也没有改用其他数据集。

包内 `metadata.yaml` 的 `distribution_status` 为 `internal_pending_source_redistribution_clearance`。随包 README 写明来源包括 AME2、PartyMimic、RoboParty、BONES-SEED 和 Motion Decode，并写明对外再分发许可待确认。本地副本只用于本项目验收，不向外再分发。

## 下载与体积

目录：`datasets/raw/unitree_g1_parkour_94201b8e`

| 项 | 值 |
|---|---|
| 文件数 | 3426 |
| 落盘大小 | 96318593 字节（0.090 GiB） |
| npz 成员解压后 | 208618827 字节（0.194 GiB） |
| 预算 | 12 GiB，含解压；两项都低于预算 |
| 断点 | 对象存储对 GET 返回 `Accept-Ranges: bytes`；`scripts/data_fetch_botworld.py` 用 Range 续传 |
| 校验 | 3426 个文件的字节数和 sha256 与 `artifacts/phase0/dataset/download_manifest.json` 一致 |

这次传输一次完成，没有发生续传。对象在下载前已按 Range 读出总长度。页面标注时长 133 分钟、50 Hz、NPZ。`7985.44 / 60 = 133.09` 分钟，与元数据里的跨度时长一致。

## 目录与元数据

`metadata.yaml` 记录 `ACP G1 23DOF`、`robot/g1_acp_23dof_simplified.xml`、`base_link=pelvis`、`framerate_hz=50`。863 条 `motion_files`（`motion_file`、`terrain_id`、`group`）对应 815 个 `terrains`（`terrain_id`、`terrain_file`、`terrain_geoms`）。每个地形都至少被一条动作引用。703 个网格是 STL，112 个是 OBJ。解析几何共 7372 个 box 和 557 个 cylinder。28 个类别索引与 `metadata/motions/*.yaml` 的条数、帧数一致。

动作文件含 `framerate`、`joint_names`、`joint_pos`、`base_pos_w`、`base_quat_w`。旁边的 `<stem>.contacts.npz` 含 `framerate`、`body_names`、`link_names`、`contact_flag`、`contact_pos_w`、`contact_normal_w`、`onset_pos_w`、`contact_segment_id`。九个身体的顺序与 `CONTACT_BODIES` 相同：左膝、右膝、骨盆、左脚、右脚、左肘、右肘、左手、右手。

## E06 统计

`scripts/data_e06_stats.py` 写出 `artifacts/phase0/dataset/e06_stats.json`。完整性问题为 0。

- 400135 帧。按 `frames/50` 合计 8002.70 秒；元数据 `total_duration_s=7985.44` 等于 `sum((frames-1)/50)`。
- 单条时长最短 1.80 秒，中位 8.26 秒，90 分位 15.64 秒，最长 42.56 秒。
- 全部文件帧率为 50。关节角范围约 -3.089 到 2.912 弧度。骨盆位置 x、y、z 的极值约为 [-9.61, -7.54, 0.053] 到 [10.73, 7.12, 4.56] 米。
- 四元数范数相对 1 的最大绝对误差约 1.1e-7。动作和接触位置没有非有限值。
- 九个身体的接触帧占全部身体帧的 18.05%。脚的接触最多（左脚 280795 帧、右脚 280554 帧），其次是手，骨盆只有 1791 帧。

## E07 加载约定

仓库入口是 `AcpTerrainMotion._read_retargetted_motion_file`：读取上述五个动作字段，再按 `sim_joint_names` 重排 `joint_pos`。`sim_joint_names` 来自 MJCF 关节体，在 `MotionReferenceManager` 里赋值。接触由 `AcpReferenceContacts` 读取 `<stem>.contacts.npz`，世界系位置，四元数约定为 wxyz。配置里的目标帧率是 50 Hz，`frame_interval_s=0.02`。

`scripts/data_e07_loader.py` 现在会构造 mjlab 的 `Entity(G1_CFG)`，再用真实的 `AcpTerrainMotion.enable_trajectories` 在 CPU 上加载全部 863 条。结果在 `artifacts/phase0/dataset/e07_runtime.json`。早先的文件契约记录仍留在 `artifacts/phase0/dataset/e07_loader.json`。

仿真关节名就是这 23 个铰链，顺序与每条 npz 的 `joint_names` 相同，重排是恒等排列。加载后的关节角、骨盆位置和四元数（允许整体变号）相对源文件的最大绝对误差约为 1.2e-4、5.7e-6 和 5.2e-4。`link_pos_w` 的形状是 `(T, 14, 3)`，14 个连杆按 `TRACKED_LINKS`。动作缓冲和接触位置都是有限值，863 条的 `terrain_id` 都能找到网格和 `geoms.yaml`。

`motion_interpolate_bilinear` 在 50 Hz 到 50 Hz 时按 `ceil((N-1)/fps*fps)` 取样，所以 813 条缓冲长度是 `N-1`，另外 50 条因浮点取整仍是 `N`。接触侧车仍是原始 `N` 帧，身体顺序与 `CONTACT_BODIES` 一致，读取用的是 `contacts_sidecar_path`。`MotionReferenceManager._initialize_robot_kinematics` 会在 MuJoCo 4 的铰链类型上抛出 `KeyError: np.int32(3)`，因此这次前向运动学用的是同一套编译后 G1 上的 `mujoco.mj_kinematics`，没有改仓库代码。

接触侧车里 702 条没有 `params`，加载器会跳过碰撞体和手腕一致性检查。另外 161 条有 `params`：`simplified_collision` 为 false 的 112 条、为 true 的 49 条；显式写出 `articulated_wrists=false` 的是那 49 条。v1 环境默认 `simplified_collision=True`，并且 `allow_label_collision_mismatch=True`，因此标成 false 的侧车会被接受并打印一次提示。

## E09 关键帧与视频

`scripts/data_e09_video.py` 选择了 5–15 秒、带 STL、并且手膝肘有接触的片段 `motions/low_clearance/crawling/diagonal_01.npz`（组名“斜向匍匐”，地形 716，`terrain_0716.stl`）。片段 666 帧、50 Hz、13.32 秒。视频按 10 fps 播放全部抽样帧，时长 13.4 秒：

- `artifacts/phase0/videos/e09_terrain_contacts.mp4`
- `artifacts/phase0/videos/e09_preview.png`
- `artifacts/phase0/dataset/e09_keyframes.json`（每 0.5 秒一条：骨盆位置和 `contact_flag` 为真的接触点、法向）

画面是该窗口内的 STL、骨盆轨迹、每秒关键帧和当前接触点。

同一条片段又用随包 `robot/g1_acp_23dof_simplified.xml` 和地形 `terrain_0716.geoms.yaml` 做了 MuJoCo EGL 回放。`scripts/data_e09_mujoco.py` 把参考 qpos 送进模型，并用蓝色、橙色、绿色、红色小球标出左右脚和左右手的接触点。视频 640×480、10 fps、13.4 秒：

- `artifacts/phase0/videos/e09_g1_egl.mp4`
- `artifacts/phase0/videos/e09_g1_preview.png`
- `artifacts/phase0/videos/e09_g1_keyframes.png`
- `artifacts/phase0/dataset/e09_hand_foot_contacts.png`
- `artifacts/phase0/dataset/e09_stats.png`（时长直方图、各身体接触帧、28 个类别的条数）

## 兼容修复后复测

默认加载路径仍是配置里的 `MOTION_FOLDER`；换目录时用 `ACP_DATASET=<dir> python -m instinct_mj.scripts.acp.train_on_dataset`。InstinctMJ 提交 d83202f 将枚举映射键转为整数。重跑全部 863 条动作后，原生建链探针通过，详见 [复测日志](../logs/e07_after_pk.log)。全量加载使用 MuJoCo FK，原生运动学链的环境内验证见 [E10](integration.md)。本阶段没有训练。

## 复核

下载时本地生成 SHA-256 清单，供后续检测文件变化。另逐个比对本地 MD5 与远端对象 ETag，3426 项均一致，见 [比对记录](../artifacts/phase0/dataset/etag_check.json)。

## 采样时刻复测

运行 `python scripts/data_e07_loader.py`，读取 [加载结果](../artifacts/phase0/dataset/e07_runtime.json)。以加载后每帧的时间 i / 50 调用原始 AcpReferenceContacts.frame_index，399322 个保留时刻均返回 i。813 个缺失的末帧没有引起前面帧的整体偏移。单独的时刻检查不覆盖仿真随机起点与重置。

运行 `python scripts/data_e09_mujoco.py`，按原始 666 帧姿态抽样，生成 [G1 匍匐参考回放](../artifacts/phase0/videos/e09_g1_egl.mp4)。横梁遮挡部分姿态，接触点来自标签。以下两图分别展示地形 716 的手脚接触以及全数据分布。

![手脚接触](../artifacts/phase0/dataset/e09_hand_foot_contacts.png)

![数据统计](../artifacts/phase0/dataset/e09_stats.png)

## 低机位回放

[播放带时间和接触图例的视频](../artifacts/phase0/videos/e09_clear.mp4) · [相机和渲染参数](../artifacts/phase0/videos/e09_clear.json)

![G1 在地形 716 上匍匐的八个参考姿态](../artifacts/phase0/videos/e09_clear_keyframes.png)

在项目根目录加载环境后执行 `python scripts/data_e09_clear.py`。脚本用随包 G1、地形 716 的解析几何和 diagonal_01 的真实姿态与接触标签，通过 MuJoCo EGL 渲染 134 帧，10 fps，13.4 秒。相机跟随骨盆，横梁与侧轨的显示透明度参数 alpha 为 0.25。蓝、橙、绿、红依次代表左脚、右脚、左手、右手的参考接触。颜色表示数据集标注，不能据此判断仿真中的实际受力。
