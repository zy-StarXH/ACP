# Phase 0 独立审查报告（角色 D）

审查日期 2026-12-20 · 主机 `gpufree-container` · 单卡 NVIDIA GeForce RTX 4090（24564 MiB，sm_89）· 项目根 `/root/gpufree-data/ACP` · 前缀 `/root/gpufree-data/ACP/.conda/acp`（Python 3.11.18）

## 结论

**小规模验收通过，完整训练尚未就绪。** 本次复测确认：项目前缀、pip check、CUDA 张量运算、ACP 任务注册、全量真实数据读取都正常；高程图和深度图两种 Stage 1 环境都能在 GPU 上真实 reset/step；原生 PK 与 MuJoCo FK 一致；补丁可从基线完整重放，且没有绕过关键模块。E01–E12 的结论与证据相符，没有发现需要推翻的项。未验证的是：815 个地形全量动态加载后的连续步进、默认 2048/4096 个并行环境的显存与吞吐、训练循环、Stage 2/3，以及接触标签与实际碰撞在训练中的一致性。

## 两段分工

| 段 | 模型 | 内容 | 产物 |
|---|---|---|---|
| 第一段 | Cursor Claude Opus 5.5 High（task_6c7d88dec08b） | 前缀/pip check、CUDA 与任务注册、全量数据一致性、碰撞标注差异；d04 环境探针编写后，末次运行在接触判定处失败（`sensor.data.found` 为 None），随后按用户要求停止 | d01–d05 |
| 第二段 | Cursor Claude Opus 5.5 Medium（task_bec92e1a07de） | 检查未结束进程（无残留）；复用 d01–d03、d05；把 d04 复制为 d06，接触判定改用项目自身的 `measured_contact_flags`，补跑 Track 与 Depth-Track；恢复检查；补丁独立重放；源码审阅；撰写本报告 | d06–d08、review.md |

d04 原文件及其失败输出 `d04_env_probe_track.json` 保持原样，没有覆盖。

## 复测证据（均在 `artifacts/phase0/review/`）

每个 shell 都先执行 `cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`。导入 InstinctMJ 的进程通过 `env_common.sandbox_home()` 使用 `tmp/home` 作为 HOME。

| 编号 | 命令 | 结果 |
|---|---|---|
| d01 | `pip check`、`which python`、`findmnt` | 前缀和解释器路径正确，`No broken requirements found.`，数据盘为独立 ext4 |
| d02 | `python d02_cuda_registry.py` | torch 2.15.0+cu132 在 4090 上可用；f64 matmul 误差 0，cuDNN conv 正常，CUDA `linalg.inv` 误差 1.8e-7；Warp 设备为 `cuda:0`；共注册 31 个任务，10 个 ACP 配置全部可加载 |
| d03 | `python d03_data_check.py` | 全量 863 条动作、400135 帧，问题数 0；数据集机器人与 ACP 模型的连杆位置差为 0.0；接触标签到地形 SDF 的距离在 1 cm 以内的占 99.98%，没有超过 5 cm 的穿透；轨迹 XY 最大值为半个地形块的 0.855 倍 |
| d05 | `python d05_collision_label.py`（60 条动作，步长 3） | mesh 碰撞体与简化碰撞体对比，见下文“碰撞标注差异” |
| d06 | `python d06_env_probe.py --task Instinct-ACP-Track-G1-v1` 与 `--task Instinct-ACP-Depth-Track-G1-v1`（8 个环境、60 步、40 次 reset、种子 7） | Track 10/10、Depth 12/12 项通过，见下文 |
| d07 | `python scripts/check_resume.py` | 识别出 REVIEWING 状态，本地清单 3426 个文件一致，不会重复下载，pip check 通过，复用现有环境 |
| d08 | 用 `git archive` 导出基线，按 `env_setup.sh` 的顺序应用 `configs/*.patch`，再与 HEAD 做 `diff -r` | InstinctMJ 与 mjlab 重放结果均与 HEAD 完全一致；两个仓库工作区无未提交改动，均为 editable 安装 |

d06 选用的真实配对子集为地形 716（匍匐）、2（梅花桩）、6、189（翻越），共 6 条动作、2410 帧，与 B 在 E10 中用的地形 88/118/570/706 不重叠。

## 重点核实项

**GPU 实际设备。** `env.device`、`sim.data.qpos`、`wp_data.qpos`、`wp_model.opt.timestep`、`robot.joint_pos` 都在 `cuda:0` 上，`nworld=8`。8 个环境的构建与 reset 只占约 720 MiB 显存。60 步中 G1 物理状态有实际变化，无 NaN/Inf。编译后模型为 `timestep=0.005`、`iterations=10`、`ls_iterations=20`、`decimation=4`，与 ACP 的 `make_sim()` 一致。

**原生 PK。** `MotionReferenceManager._robot_kinematics_chain` 由 `pytorch_kinematics` 原生建链（`Chain`，23 个关节，顺序与 MJCF 铰链一致）。缓冲中全部 2410 帧、14 个连杆的 `link_pos_w`，与独立 `mujoco.mj_kinematics` 的结果相比，最大误差为 2.5e-7 m。

**motion、地形原点与接触标签。** reset 后机器人根位置与参考根位置的误差为 1.8–5.2 cm（阈值 10 cm）。d03 的全量 SDF 检查说明地形原点与动作对齐正确。接触表按 `floor(t·fps+1e-3)` 取帧并 clamp 到 `N-1`，不会提前跳到下一帧。

**少一帧。** 原因在上游 `motion_reference/utils.py::motion_interpolate_bilinear`：它用 `ceil((N-1)/fps·fps)` 取样，所以 813 条动作的缓冲长度为 `N-1`，另外 50 条因浮点取整仍为 `N`。接触侧车保留原始 `N` 帧，表格索引有 clamp，因此不会错位；唯一影响是末帧接触标签不会被用到。这是第三方原有行为，按本阶段规则不修改，记录即可。

**碰撞标注差异。** 702 条侧车没有记录 `params`，112 条为 `simplified_collision=False`，49 条为 `True`。v1 环境使用 `simplified_collision=True` 且 `allow_label_collision_mismatch=True`。在 d05 的 60 条抽样中，脚的标签在两种碰撞体下几乎一样（中位距离 -0.5 mm，3 cm 以内占 99.5%）。膝、肘、手在简化碰撞体下，有标签帧的中位距离为 0.5–1.4 cm，3 cm 以内只占 76–93%，比 mesh 碰撞体差 1–10 个百分点。无标签帧大多远离地形，不存在系统性漏标。结论：只有脚的标签可以直接信任；膝、肘、手的标签与简化碰撞体之间存在厘米级偏差，完整训练前需要评估。

**采样覆盖。** 两个任务在 40 次 reset、320 个样本中都采到了全部 6 条动作（每条 44–60 次）。起始相位的分位数大约在 0.005–0.976 之间均匀分布，`episode_start` 采用 `bins` 模式，`LegalStarts` 的非法比例为 2.4%。

**观测与动作空间及数值。**

| 项 | 高程图 Track | 深度图 Depth-Track |
|---|---|---|
| policy | 468 维 | 字典，展平共 5205 维（其中 `depth_image` 为 [8, 20, 30]） |
| planner / critic | 561 / 353 | 561 / 353 |
| 动作 | 23 维，`JointPositionAction`，scale 0.25，使用默认偏置 | 同左 |
| 回合长度 | 500 步 | 500 步 |
| reset 后数值 | 全部有限，policy 范围 [-5.2, 3.1] | 全部有限，`joint_vel` 范围 [-8.7, 11.7] |
| 深度 | — | 范围在 [0, 1]，均值约 0.5，饱和占 6–8%；历史帧差从 0 增至 0.18，且在 `cuda:0` 上 |

执行器为 8 组 `SharedDelayPdActuator`，延迟缓冲由 1 个 leader 和 7 个 follower 组成，各组延迟相同，取值在 0–4 内。随机动作下的仿真接触与参考接触一致率为 0.93（Track）和 0.88（Depth）。这只说明接触管线能工作，不代表跟踪质量。

**补丁是否绕过关键模块。** 我逐行阅读了 `git diff a79a540..d83202f` 和 `447b0ed..ffdc192`。

- mjlab 恢复了 `_create_scene` 钩子，并新增只读的 `delay_buffer` 属性。两者都只是恢复 InstinctMJ 预期的接口；普通 mjlab 环境的行为不变。
- InstinctMJ 在调用 PK 前把 `JOINT_TYPE_MAP` 的键规范为 `int`，PK 建链流程本身没有改动。d06 已证明原生 PK 的结果正确。
- InstinctMJ 删除了 3 处 `recompute=RecomputeLevel.*` 参数。mjlab 447b0ed 的 `recompute_groups()` 会根据字段自动推导重算组：`body_mass` 推导为 ALL，`body_ipos` 为 KIN0|INERT0，`body_iquat`/`body_inertia` 为 INERT0，足以覆盖原本请求的重算。唯一的差别是 `body_gravcomp`：原本请求 FIXED，现在不重算。gravcomp 不进入 set_const 的派生量，所以影响很小，但属于与上游行为的差异。
- 深度相机所需的 `libtorch_cuda_linalg.so` 只靠 `LD_LIBRARY_PATH` 解决，没有修改代码。

没有发现 mock、跳过或替换 ACP 环境、PK、接触、相机或物理模块的情况。

**复现与恢复。** 补丁可以从固定基线重放（d08）。`check_resume.py` 能识别现有环境和数据，不会重新下载或安装（d07）。E12 只模拟过暂停，没有实际触发额度耗尽或外部 Bot。

## E01–E12 复核

| 编号 | 复核结论 | 依据 |
|---|---|---|
| E01 | 同意 | 主机、GPU 型号和显存由 nvidia-smi 复核 |
| E02 | 同意 | d01 |
| E03 | 同意 | d02 |
| E04 | 同意 | d06 在 `cuda:0` 上真实步进 G1；原 400 步证据未重跑 |
| E05 | 同意 | d02，10 个 ACP 配置可加载；Stage 2/3 只验证了注册，未运行 |
| E06 | 同意 | d03、d07，3426 个文件一致 |
| E07 | 同意 | d03 全量读取；d06 原生 PK 正确。dataset.md 中“用 MuJoCo FK 替代 PK”是 PK 修复前的历史描述，后文已更新 |
| E08 | 同意，未重跑 | 仅审阅已有证据 |
| E09 | 同意，未重跑 | 回放的是参考姿态，不是物理仿真 |
| E10 | 同意 | d06 在不重叠的子集上独立通过 |
| E11 | 有条件同意 | 系统缓存 `/root/.cache/instinct_mj` 仍有两份 XML（共 59761 字节），报告已披露；数据盘剩余 38 GiB |
| E12 | 有条件同意 | d07；未实测额度耗尽 |

## 小规模测试与完整训练就绪的区别

已验证：8 个环境 × 60 步、4–6 条动作的真实子集，以及两类观测。尚未验证：815 个地形/863 条动作的全量动态构建（B 估计仅解析就需约 8 分钟，`LegalStarts` 需要约 10 万次碰撞批处理）、默认 4096（Track）和 2048（Depth）个环境的显存/内存/吞吐、`ACPRunner` 的 PPO 更新与 checkpoint 保存和恢复、Stage 2/3 的 planner 与 runner，以及长时间运行的数值稳定性。

## 风险与需返工项

1. **完整训练前必须做**：全量数据在目标 `num_envs` 下的构建与连续步进压测，记录显存、内存和 FPS。如果 `LegalStarts` 太慢，需要先评估批量化方案。
2. **完整训练前必须做**：评估膝、肘、手的接触标签与简化碰撞体之间的厘米级偏差（d05），以及 112 条 `simplified_collision=False` 动作是否需要单独处理。
3. **建议**：在报告中写明，删除 `recompute` 参数后 `body_gravcomp` 不再触发 FIXED 重算，以及末帧接触标签不会被使用。
4. **建议**：由用户决定是否清理 `/root/.cache/instinct_mj` 中的两份 XML。D 不修改系统目录。
5. **低风险**：随机动作下回合提前结束较多（60 步内 12–14 次），这是未训练策略的正常现象。

本次审查没有发现需要推翻 E01–E12 的返工项。

## 审查边界

没有训练、安装、修改源码/环境/原证据或提交 Git，也没有对外发送数据。新增文件只有本目录下的 d06–d08、D.log 追加内容和本报告，外加临时子集目录 `tmp/review_subset_d06_*`（只含符号链接和 metadata）。审查结束时没有遗留进程，显存回到 664 MiB。
