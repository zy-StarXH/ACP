# Phase1 诊断 B：H0 30000 六条动作真实配对评估报告

- 角色：B（唯一 GPU 执行者）；任务 `task_5378b45c91a4` / dispatch `ctx_ea611d824043`
- 日期：2026-12-23（Asia/Shanghai）
- 范围：只读 H0 `model_30000.pt` + `acp_state_30000.pt`，固定 `motion_id=67,208,418,636,829,831`（六条同类混合 CTI，各 8 回合，48 env 单批），双组配对评估（robust 动作噪声 0.1 vs 乘 0 但保留采样）与被动逐步采集。
- 禁止项均未做：未训练、未更新权重、未全量重评、未安装、未改上游源码、未提交 Git、未改 `PROJECT_STATE.json`/共享状态。所有新增文件仅写 `artifacts/phase1_diagnosis/B/`。原始评分 JSON 与原始文件保留。
- 预算：两进程 GPU 墙钟合计 **1197.94 s**（`budget.json`，硬上限 10500 s，剩余约 9302 s，`within_cap=true`）。`PROJECT_STATE.json` 进入/结束时均为 RUNNING（`diagnosis_gpu_s` 仍为 0，由 A 统一更新）。

## 1. 结论摘要

1. **真实配对成立**：两组仅 `--noise` 不同（0.1 vs 0.0，采样保留）。38 项逐环境初态/外部条件数组**全部逐位相等**，初始化 RNG 指纹（torch CPU/CUDA、Python、NumPy）全部相等；动作噪声第 0 步逐位相等。共同有效帧上的差异均由动作噪声干预引起；首个非干预随机流分叉在步骤 47 的 reset/done 掩码（6 vs 7 env），首个实际采样值差异在步骤 48 的 reset 行观测噪声，共同有效帧上从步骤 49 起（动作 eps 与观测噪声）分叉。
2. **原始评分（保留不变，逐项对账通过）**：base（noise=0.1）success **9/48 = 18.75%**，strict 8/48 = 16.67%，label agreement 0.946298；noise0（noise=0.0）success **8/48 = 16.67%**，strict 8/48 = 16.67%，label agreement 0.946584。唯一翻转：`env23`（cohort 位置 2，motion_id 418 `CTI_Obstacle_Crossing_00942`，episode 7）base 成功（577 步 `dataset_exhausted`，final_xy 0.0792 m，max_xy 0.3105 m，maxdev 0.3742 m，strict 失败）→ noise0 失败（298 步 `foot_pos_too_far`，final_xy 0.2298 m，max_xy 0.2320 m，maxdev 0.2603 m）。仅一个种子、单个翻转，不能据此判定噪声因素敏感。
3. **无容量溢出**：所有活动步的 `overflow` 位只出现 `ITERATIONS(bit9)` 与 `LS_ITERATIONS(bit10)`（求解器 10/20 迭代上限），**没有任何** `NEFC/NJMAX_NNZ/BROADPHASE/NARROWPHASE/CCD/HFIELD/CONTACT_MATCH/NVMAX/EPA_HORIZON/TACTILE` 位；`nefc` 最大 131（配置 700）、无 `njmax/nconmax` 溢出告警。**不需要单独调整 njmax**。
4. **目标可见性证据**（base）：活动步 9 接触链共 88,119 链-格；有下一次接触目标（sidecar 1.5 s 内）占 **22.18%**；扣除足印过滤（|x|≤0.8 m、|y|≤0.5 m，估计位姿系）后有效目标占 **17.00%**；存在目标中 **23.33%** 因在足印外被 `contact_targets` 置零（actor 不可见）。分链：骨盆/肘 0%；踝存在 82.3%/82.2%、有效 69.4%/59.9%；膝 5.3%/14.0%；腕 8.0%/7.8%。分动作（存在/有效 valid|exists）：67 38.1%/32.2%（0.845）；208 21.9%/15.5%（0.710）；418 17.1%/8.9%（**0.522**）；636 16.4%/14.6%（0.895）；829 19.4%/19.0%（0.982）；831 22.2%/22.2%（1.0）。实收 actor 的 targets 与无噪目标+U(±0.1) 在 valid 上最大差 3.7e-9，invalid 严格为 0；`next_onset_frame` 与 17,741 个存在链-格逐一比对 sidecar 0 差异，世界目标点与 `contact_pos_w[onset]+origin` 0 差异。
5. **同状态观测/归一化/动作核实**：捕获 9,791 个活动状态的无噪项与实收 468 维观测；CPU 载入只读 `model_30000.pt` 用保存的 normalizer（eps 0.01）和 actor MLP 复算 `a_pre`，最大绝对差 0.00382（mean 3.36e-4，p99 1.36e-3，相关 0.99999995；与 GPU 开启 TF32 的舍入一致）。无噪观测重构与 `obs_policy − 实测噪声` 最大差 5.96e-8；无噪与带噪观测的 actor 动作差（每维 RMS 0.048–0.164 动作单位，均值绝对差 0.058，最大 1.27）。训练端检查仅静态源码/配置（未执行训练，遵守禁令）。
6. **接口 handoff 已先发**：`collect_format.md` 与 `handoff_interface.txt` 于首臂启动前落盘并经 Orca handoff 发出。

## 2. 固定对象、配置与运行

- 权重：`experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/model_30000.pt`（sha256 `170a6a49…`），`acp_state_30000.pt`（`072ece2b…`）。
- 数据：`datasets/raw/unitree_g1_parkour_94201b8e`（完整 863 clip / 815 地形场景）。
- 六条动作（数据集顺序，同批 6×8=48 env）：`67 left_90_walk0.6s_step0.7s`（攀爬，790 帧）、`208 CTI_Obstacle_Crossing_00002`（569）、`418 CTI_Obstacle_Crossing_00942`（578）、`636 gap__d20_g49_001_upright`（269）、`829 jump_on_50cm_R_002__A416`（155，原固定集）、`831 box_jump_on_180_001__A361`（218）。全部 `eval_family=stepping`（`clip_family` 对六个 group 前缀回退为 stepping）。
- 评估参数：原始 `InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py`（未改文件，sha256 `9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e`）；`--mode robust --episodes 8 --num-envs 48 --max-steps 2500 --xy-end 0.5 --xy-max 1.0 --z-end 0.1 --strict-eps 0.35`，`--clip-regex` 精确锚定六条，seed 42（`PYTHONHASHSEED=42`、random/numpy/torch 42、`cfg.seed=42`，同 Phase1 wrapper）。
- 两组唯一差异：base `--noise 0.1`，noise0 `--noise 0.0`。源码行等价于 `a = clamp(a + noise * randn_like(a), -20, 20)`；内存补丁拆为 `eps = randn_like(a); a = clamp(a_pre + noise * eps, -20, 20)`，CPU 测试 6 例按位一致且 RNG 状态一致（`evidence/static_check.json`）；`--noise 0` 仍执行 `randn_like` 采样。
- 运行记录：
  | 组 | PID | 开始 | 结束 | 墙钟 s | 状态 | capture |
  |---|---|---|---|---:|---|---|
  | base | 33397 | 2026-12-23T15:44:47+0800 | 15:54:55 | 607.328 | returned | 577 步, 214,217,602 B, errors=[] |
  | noise0 | 38888 | 2026-12-23T15:56:51+0800 | 16:06:42 | 590.610 | returned | 313 步, 116,303,170 B, errors=[] |
  每臂 `run_meta.json` 记录起止 epoch/PID/argv/哈希/GPU 进程/状态门；`budget.json` 累计 1197.94 s。两臂 `eval_tracker_sha256_before==after` 且未变；运行前后 checkpoint/acp_state 哈希一致。

## 3. 采集格式与交付文件

完整字段/语义见 `collect_format.md`。要点：

- `arm_base/robust_eval.json`、`arm_noise0/robust_eval.json`：原始 `eval_tracker.main` 评分 JSON（sha256 分别 `ab435e6e…`、`56597e3d…`，未后处理）；`.seed.json` 为种子/命令侧记；`arm_*/run_meta.json`、`arm_*/patch/{eval_tracker.main.original.py,eval_tracker.main.patched.py,patch_proof.json}`。
- `arm_*/capture.npz`：步索引第一维；逐步记录 `active, a_pre, a_eps, a_applied, obs_policy, qpos, qvel, bad, f0/phase0/origin0, f1/phase1/origin1, frame_local1, sidecar_frame, motion_id, goal, odo_drift, odo_delay, xi_dyn, encoder_bias, actuator_lags_all, ref_link_pos, meas_link_pos, ref_flag, meas_flag, pelvis_err, xy, maxxy_run, maxdev_run, link_err9, acp_force_history, all_force_history, cp_found/cp_pos/cp_force, target_b_pos/valid, target_w_pos/exists, next_onset_frame, ref_contact_age, joint_pos/vel/effort_target, processed_action, ctrl, actuator_force, qfrc_actuator, qfrc_constraint, 8 项 term_flags, dones, reset_terminated, reset_time_outs, first_done_active, reset_event_envs, reset_stats_delta, raw_<8 policy terms>, noise_<7 noisy policy terms>, nacon/ncollision/nefc/ne/nf/nl/overflow/solver_niter, qfrc_constraint_norm`。
- 初态/外部条件：`init_qpos/qvel/obs_policy, init_motion_id/frame/phase/origin/frame_local/sidecar_frame/goal, init_odo_drift/delay, init_xi_dyn, init_actuator_lags_all, init_encoder_bias, init_ref_{p,R,v,w,q,qd}, init_ref_link_pos, init_meas_link_pos, init_ref_flag/meas_flag, init_target_b_pos/valid, init_target_w_pos/exists, init_next_onset_frame, init_ref_contact_age, init_reset_penetration_stats, init_rng_torch_{cpu,cuda}_state, xi_static, normalizer_mean/std, trainer_action_noise_std_action_units, env_clip_global, env_origins, assigned_origins, unfinished_active, final_reset_penetration_stats`。
- 采集为被动读：上游文件未写；内存补丁 `strip_patch(apply_patch(main))==main` 逐字验证通过；除动作噪声拆分外只插入 hook；`contact_targets` 无噪项用 `targets(estimated=True)` 重构，未调用含随机采样观测函数；hook 内不调用 reset/step/sense/forward 或任何随机函数。
- 日志：`arm_base.log`、`arm_noise0.log`（原始 stdout/stderr；含求解器迭代警告：base 282 行 "solver iterations limit reached"、260 行 linesearch；noise0 156/119）。`worker.log` 为关键检查点。
- 配对输出：`paired_episodes.csv`（48 env 行，base/noise0 逐回合结果、原因、步数、误差、共同有效步数）、`paired_clips.csv`（六条动作汇总与差值/flip）、`paired_env_trajectory.csv`（共同有效帧轨迹差与 eps 分叉）、`target_visibility.csv`、`pairing_check.json`、`evidence_summary.json`、`evidence/{static_check,patch_proof,verify_actor_cpu,target_sidecar_validation}.json`。
- WM 开环状态历史：`arm_base/wm_openloop_state.npz`（46,494,358 B，577×48×50 数组）与 `arm_noise0/wm_openloop_state.npz`（25,243,414 B，313×48×50 数组），含 `p, quat_wxyz, R, v, w, q, qd`（与 `ACPSimReader.state()` 同式，qpos 四元数归一化）、`a_action_order, a_joint_order, a_prev_joint_order`、`xi_full`(110=23 bias+86 static+1 lag)、`xi_static`、`f0/phase0/origin0/f1/phase1/origin1/frame_local1/sidecar_frame/motion_id/goal/odo_drift/odo_delay`、`active/dones/reset_terminated/reset_time_outs/bad/first_done_active/term_flags`、`ref_link_pos/meas_link_pos/ref_flag/meas_flag/target_w_pos/target_exists/target_b_pos/target_b_valid/next_onset_frame/ref_contact_age/env_origins/assigned_origins/init_qpos/init_qvel`；`wm_openloop_export.json` 记录。

## 4. CPU 源码核查（未运行训练）

### 4.1 三路径输入与顺序
- **策略观测（468，`policy` 组，`concatenate_terms=True`，term-major）**：`base_ang_vel`(3×5 历史, 15) → `projected_gravity`(3×5, 15) → `joint_pos`(23×5, 115) → `joint_vel`(23×5, 115) → `last_action`(23×5, 115) → `tracker_height_scan`(9×7, 63) → `contact_targets`(9×3, 27) → `goal_command`(3)。历史槽按 oldest→newest 排列（`CircularBuffer.buffer` 转置后 reshape）。`last_action` 为 `action_manager.action`（已加噪并 clamp 后送入 env 的原始动作），无额外噪声。
- **训练**：`instinct_rl` actor MLP（468→512→256→128→23，ELU）在 actor 推理前显式 `pol_norm.update(obs_in)`，`action_noise_std` 按关节缩放；`collect` 把 `obs_in`（env 观测）、`a_prev` 等入回放，世界模型输入由 `WorldModel.inputs = cat(invariant_features(S) [58：tilt6+body-frame v/w 6+q 23+qd 23], a_pad[23], xi_n[110], context[211：pelvis_z 1 + critic 17×11 scan 187 + a_prev 23])` 构成（总 402）；世界模型内部 `in_norm` 对精确扫描下限做过 ScanFloorRunningNorm，输出用半隐式积分。
- **想象**：`_imagine` 从回放状态起点与 6 步真实状态历史出发；对每个不同历史观测按 `slot` 施加同一组 `U(±half)` 本体噪声（与 env 历史回填同分布），估计位姿由历史/odom 延迟+漂移生成，scan/targets/goal 同环境噪声分布，`imagine_action_noise=0.0`（agent.yaml），参考帧每步 `f+1` 并在 clip 末尾钳位；奖励/终止用解析 MDP 与 FK，不是环境 step。Stage 1 `contact_source=reference`、`train_planner=false`，无 planner 参与。
- **评估 robust**：`eval_tracker.main` 构建同任务 env；`runner.load` → `setup_training` → `get_inference_policy`；`setup_training` 建 reset bins（此时 `episode_start.mode` 仍是 bins，并做一次额外 `env.reset()`，消耗 RNG；随后 `eval_tracker` 把 `start.mode="start"`），之后 `auto_reset=False`，按 6 个 cohort 手动 reset（phase 0）。评估保留全部 DR、观测噪声、动作延迟、reset 噪声；不加 `disable_randomization`。`env.skip_observation_group("critic")` 使 critic 组不计算。每步顺序：`S0=reader.state()` → `policy(obs)` → 加动作噪声/clamp → `vec.step(a)`（4×200 Hz 物理、`sim.forward`、`command_manager.compute`、`sim.sense`、观测 compute）→ 读 `S1`（非有限则替换）、`motion.current_frame`、测得接触、参考误差 → done 处理/成功判定 → reset 已完成 env 并 `vec.get_observations()`。`setup_training` 设置 `torch.backends.cuda.matmul.allow_tf32=True`。
- 关键 RNG 细节：目标/非历史观测项在每次 `observation_manager.compute` 都重新抽样；`vec.get_observations()`（`update_history=False`）仍会对所有 env 抽噪声但历史槽不推进（仅返回旧历史），非历史项更新；`env.reset(env_ids)` 的 compute 对所有 env 抽噪声、仅 reset 行回填历史；`planner_height_scan` 每步内部 `torch.randn_like` 拉高斯噪声（σ=0.03），即使 Stage1 不使用 planner 也消耗 RNG。以上解释了步骤 49 之后历史项在步骤 50 才出现差异的次序。

### 4.2 噪声实际弧度/扰动范围
- **训练动作噪声**：`runner.action_noise_std = action_noise(0.1) * alpha_j / act_scale_j(0.25)`（动作单位），目标关节位置 `default + 0.25*a`，故等效目标 rad 标准差 `0.1*alpha_j`，`alpha_j=0.25*effort/(armature*(2π·10)^2)`。逐关节 0.035066（hip_roll/knee）至 0.054755 rad（hip_pitch/hip_yaw/waist_yaw）；其余 0.04386/0.0439。按关节独立高斯，非各向同性；完整 23 行见 `evidence/static_check.json`。
- **评估 robust 动作噪声**：网络动作单位各向同性 0.1 → 目标 rad 标准差 **0.025 rad**（23 关节相同），再 `clamp(±20 动作单位)`（目标 ±5 rad）。实测捕获 `a_pre` 最大 9.026、`a_applied` 最大 9.162，clamp 从未触发；`a_eps` 活动统计 mean -0.0014、std 0.9970、min -4.71、max 4.41。
- **想象动作噪声**：`imagine_action_noise=0.0`（`agent.yaml`），无动作噪声。
- **观测噪声（Uniform 半宽，robust 保留）**：base_ang_vel 0.05 rad/s；projected_gravity 0.0125；joint_pos 0.01 rad；joint_vel 1.5 rad/s；tracker_height_scan 0.1 m；contact_targets 0.1 m（仅 valid 项，函数内部）；goal_command 0.2；planner_height_scan z 高斯 σ=0.03 m（内部）。捕获 `noise_*` 全部落在配置界内（如 `noise_joint_pos` ±0.0100、`noise_tracker_height_scan` ±0.100、`noise_contact_targets` valid ±0.09997、invalid 0）。
- **启动 DR（startup，robust 保留）**：摩擦 U(0.3,1.2) abs；torso 附加质量 U(-2,4) kg；腿段质量×U(0.85,1.15)；躯干 COM x±0.025、y/z±0.05 m；关节 armature×U(0.9,1.1)；PD kp/kd×U(0.9,1.1)；关节零偏 U(±0.01) rad，踝 U(±0.03) rad。
- **reset 扰动（每回合）**：位姿 x/y±0.05 m、z±0.01 m、roll/pitch±0.1 rad、yaw±0.2 rad；速度 x/y±0.5、z±0.2、roll/pitch±0.52、yaw±0.78；关节位置±0.1 rad（限位截断）；穿透拒绝 1 cm、最多 3 次重采样、否则无噪参考；写入后按最深穿透抬升根部。里程计漂移 XY 半径 0.05 m、Z±0.05 m，延迟 U(0.05,0.1) s。初态重置统计：两臂初始化均为 `[192,72,10,0]`（192 次 reset，72 被重采样，10 回退参考，参考自身穿透 0 次）；base 全程 `[303,104,11,0]`，noise0 `[256,91,10,0]`——一致初始化证据。
- **动作延迟**：`SharedDelayPdActuator` 共享 leader lag，lag ∈ 0..4 物理步（200 Hz → 0–20 ms），`delay_update_period=1e6` 仅 reset 时重采样；50 Hz 控制（decimation 4），每物理步 `apply_action` 重复目标。实测 48 env 的 8 个 actuator 组 lag 每 env 全相等且活动期恒定；活动 env-step 计数 base `{0:2567,1:1177,2:2502,3:1850,4:1695}`，noise0 `{0:2343,1:1153,2:2487,3:1805,4:1711}`。`ctrl` 位置列与 `joint_pos_target` 对比：lag 0–3 末子步 100% 精确等于当前控制步目标；lag 4 有 99.53%（base）/99.53%（noise0）等于上一控制步目标（余量为 reset/延迟缓冲边界），验证了 200 Hz 步延迟语义与共享 lag。`joint_vel_target` 全 0，ctrl 速度列全 0；`qfrc_actuator` 最大 121.57/125.16 N·m。

### 4.3 历史 reset 与归一化加载
- `CircularBuffer` reset 清零并使首个新帧回填整段历史（5 槽同值）；`ObservationManager.reset` 清历史/延迟缓冲；`env.reset(env_ids)` 仅回填 reset 行，但 compute 内噪声对全 batch 抽样。初始 `obs_policy` 的 5 个历史槽在 48/48 env 的五个历史项上逐槽相等（实测），与回填语义一致。
- `runner.load` 载入 `model_state_dict`（actor/critic）及 `policy_normalizer_state_dict`（`_mean/_var/_std/count`）；`EmpiricalNormalization` eps=0.01，`count` 307,331,072，mean/std 哈希 base/noise0 完全相同；`get_inference_policy` 将 normalizer 置 eval（前向 `(x-mean)/(std+eps)`，不更新）；训练 `collect` 则显式 `pol_norm.update(obs_in)`。CPU 复算证明归一化+actor 与捕获 `a_pre` 一致（见摘要 5），无噪观测重构误差 5.96e-8。

### 4.4 补丁与确定性
- InstinctMJ HEAD `bfe11a7`（另含 `8cb720f` mjlab 事件接口/版本声明兼容、`d83202f` pytorch_kinematics `JOINT_TYPE_MAP` int 键归一化）；mjlab HEAD `ffdc192`（`Actuator.delay_buffer` 只读属性、`_create_scene` hook 恢复）。这些是兼容适配，不改奖励/评分/算法；D 报告已实测 COM recompute 补丁等效，本轮不重复。
- 评估上游文件 sha256 运行前后均为 `9a562aa5…`；两组同一 seed 且初始 RNG 状态（CPU/CUDA torch、Python、NumPy）完全相同；但 Warp 声明非完全确定性，实际配对以逐环境初态与噪声样本验证，而非仅依赖 seed。

## 5. 配对验证（`pairing_check.json`）

- 运行配置：`argv` 仅 2 处不同（`--noise` 的 `0.1` vs `0.0`；`--out` 输出路径），其余参数/任务/数据集/checkpoint/acp_state 哈希一致，`cfg_diff_excluding_noise={}`。
- 初态（38 静态数组）：`init_qpos/qvel/obs_policy/motion_id/frame/phase/origin/frame_local/sidecar_frame/goal/odo_drift/odo_delay/xi_dyn/lags/encoder_bias/ref_*/target_*/reset_stats/xi_static/normalizer` **全部逐位相等**；初始化 RNG 指纹完全相等（`init_rng_torch_cpu_state`、`init_rng_torch_cuda_state` 逐字节相等，`fingerprint_batch_begin` 相同）。
- 共同有效帧：每个 env 取两臂都仍 active 的步数（`min(n_active_base,n_active_noise0)`），总计 **9,416** env-步，单 env 46–298 步（中位 241.5）；`active` 连续前缀验证通过。所有 env `first_qpos_diff_step_common=0`（第 0 步动作噪声即造成状态差异，符合干预预期）。
- 共同帧差异幅度：`max|qpos diff|` 0.138–1.164（中位 0.439）；`max|qvel diff|` 4.68–55.06；`max|obs_policy diff|` 4.42–55.36；`max link 3D diff` 0.052–0.861 m；`max|a_pre diff|` 2.59–9.61（动作单位）。仅作配对状态分歧度量，不用于归因大小。
- 随机流时序（精确）：
  - 动作噪声 `a_eps[0]` 两臂逐位相等；`a_eps` 在共同帧首次不同均在 **step 49**（env0 最大差 4.55；共同步 ≤48 的短动作 831 在共同帧内全等；其余动作在 step 0–48 共 49 步逐位相等，之后不同）。
  - 首次 done/reset 掩码不同：**step 47**（base done 6 vs noise0 7；共同帧内不同 env 单元格 25 个）。但 CUDA RNG 在 6 vs 7 长度抽取后对共同有效帧仍对齐：step48 `a_eps` 仍逐位相等，观测噪声在 1e-5 容差内一致（除 reset 行的环境）。
  - 首个实际采样值差异：**step 48 env47 观测噪声**（该 env 在 noise0 被 reset）；共同有效帧上首个非干预采样值差异在 **step 49**（观测噪声：scan/goal/contact_targets 在 49，历史项因 get_observations 不推进历史槽而在 50）；首个 reset 抽取长度差异在 **step 48**（base reset 1 vs noise0 0）。
  - 因状态分歧导致的 `contact_targets` 有效性掩码差异首次出现在 step 22（env39，motion_id 829，足印边界附近），属于动作噪声干预的下游效应，不是随机流分叉。
  - 结论口径：**首个非干预随机流分叉 = 步骤 47 的 reset/done 调度掩码**；实际随机抽样值首次不同 = 步骤 48（重置行）/步骤 49（共同有效帧）。所有共同有效帧比较均已截止到双方均有效的帧（未把 reset 后无效状态混入）。
- 原始评分对账：`verify_raw` 对 base/noise0 均 `ok=true, reasons=[]`：逐 clip `episodes=8`、`unfinished=0`、survive/success/strict、`max_xy_median`、`label_agreement`、`onset_err_median/p90`、`onsets`、`max_xy_episodes` 与 `overall` 全部与原生 `robust_eval.json` 一致（`compare_run.log`、`pairing_check.json`）。

## 6. 原始评分与配对结果（未改写的原始 JSON 为准）

| motion_id | 动作 | base 成功/8 | noise0 成功/8 | base 均步 | noise0 均步 | base agree | noise0 agree |
|---:|---|---:|---:|---:|---:|---:|---:|
| 67 | left_90_walk0.6s_step0.7s | 0 | 0 | 221.75 | 222.00 | 0.93968 | 0.93831 |
| 208 | CTI_Obstacle_Crossing_00002 | 0 | 0 | 285.25 | 282.50 | 0.96937 | 0.97148 |
| 418 | CTI_Obstacle_Crossing_00942 | 1 | 0 | 334.25 | 300.38 | 0.96414 | 0.95607 |
| 636 | gap__d20_g49_001_upright | 8 | 8 | 268.00 | 268.00 | 0.96087 | 0.96331 |
| 829 | jump_on_50cm_R_002__A416 | 0 | 0 | 66.75 | 66.75 | 0.93945 | 0.94340 |
| 831 | box_jump_on_180_001__A361 | 0 | 0 | 47.88 | 47.75 | 0.90426 | 0.90692 |
| **合计/overall** | 6 clips × 8 = 48 | **9 (18.75%)** | **8 (16.67%)** | — | — | 0.94630 | 0.94658 |

- strict：base 8/48（16.67%），noise0 8/48（16.67%）。仅 `env23` 成功翻转（418 ep7），非零差异仅此一条；其余 47/48 回合成功标记相同。`unfinished=0` 两臂。
- 首完成终止原因（可多因，活动首完成合计 48）：base `dataset_exhausted` 9、`base_pos_too_far` 11、`base_pg_too_far` 1、`foot_pos_too_far` 31、`contact_violation` 0、`base_xy_too_far` 0、`illegal_reset_contact` 0、`time_out` 0；noise0 `dataset_exhausted` 8、`base_pos_too_far` 9、`foot_pos_too_far` 32、其余 0。
- 接触：实测 `meas_flag` 与 `|Fz|max>1N` 逐位一致（两臂）；活动步实测接触 true 占 17.77%（base）/17.88%（noise0），参考瞬时 flag 17.74%/17.72%，逐格一致率 95.65%/95.54%（按 clip 等权的原生 label agreement 为 0.94630/0.94658，两者加权口径不同）。
- 求解器：base/noise0 的 `overflow` 仅有 `ITERATIONS`（活动格 4136/3699 次）与 `LS_ITERATIONS`（3146/2298）；`nacon`（全局每步）240–610/246–608，`ncollision` 370–695/363–700，`nefc`（每 env）23–131/23–135，`solver_niter` 最大 10；无容量类溢出位（无 NEFC/NJMAX_NNZ/BROADPHASE/CCD 等），故**不启用单独 njmax**。

## 7. 目标可见性 / 实收目标 / 接触点与关节响应证据

- 逐环境/逐接触链的 valid、exists、`targets(estimated=True)` 的位置、原始世界目标 `target_w_pos`、下一次落脚帧 `next_onset_frame`（sidecar 帧；无效=-1）、参考/实测 9 链位置与 flags、力历史、接触点均已按步保存。
- `evidence/target_sidecar_validation.json`：对每个存在目标核验“下一 onset=当前 sidecar 帧之后 75 帧内首个 `flag & ~flag_prev` 帧”，并核验 `target_w_pos == contact_pos_w[onset]+origin`：base 17,741 个存在链-格、noise0 18,003 个（每 clip 最多 2000 采样）**全部 0 差异**。`target_exists` 与 `next_onset_frame>=0` 全等；`valid`（足印过滤）与 `exists` 的差异为 actor 目标掩码语义（非错误），差值统计见 `target_visibility.csv`。
- 实收目标核验：`target_invalid_actual_obs_zero=True`、`noise_on_invalid_max_abs=0.0`、`received_targets_minus_pre_noise_max_abs=3.73e-9`；证实 actor 收到的 `contact_targets` 切片正是估计位姿无噪目标 + 仅 valid 的 U(±0.1) 噪声，不足印的“存在但不可见目标”被置 0（23.3% 存在目标不可见）。目标延迟/提前量：下一 onset 距当前 sidecar 帧 1–75 帧（中位 22 帧，存在项）；invalid 计数 base 174,093 / noise0 99,871（链-格）。
- 关节响应：`joint_pos_target == processed_action - encoder_bias` 最大差 0（两臂）；`processed_action = default + 0.25*a`（模型/配置核对）；`ctrl` 与 `joint_pos_target` 的延迟关系见 4.2（lag 0–3 末子步 100% 当前，lag4 99.53% 上一步）；实际关节 `q/qd`、`qfrc_actuator`、`qfrc_constraint` 全步保存。
- `projected_gravity`/`base_ang_vel` 等实际新槽与无噪项差 = 捕获噪声（误差 0），`last_action` 与无噪最新槽最大差 0。

## 8. 限制与说明

- 本任务仅两臂、单 seed、48 env 子集，不是全量 863 动作评估；不能据单次翻转推断噪声是主因或排除其他因素。没有增加种子/实验臂，符合“保持原定两组、不追加其他种子”的指示。
- 两个 arm 的初始化各约 9.5 分钟（完整 863 动作/815 地形场景构建与加载），rollout 约 36 s；预算均按进程墙钟保守计入。
- 评估 `setup_training` 在 `start.mode="start"` 之前按 bins 模式做过一次额外 reset（消耗 RNG，但不参与评分），两臂相同；已在源码与初态配对中覆盖。
- `sidecar_frame` 与 `motion.current_frame` 的本地帧在 9,791 个活动格中有 9 格差 1 帧（phase 正微小偏移时 floor/round 差异），其余 9,782 格相等；已将两者与 `phase1/frame_local1` 一并保存供 C 对齐目标时间。
- D 报告已确认 COM 补丁等效；本轮未重复 COM 动力学实验，也未改动算法、奖励、阈值、场景或 njmax。

## 9. 复现命令与证据路径

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
# CPU 静态与源码核查（无 GPU）
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/static_check.py
# 两臂（原始 eval_tracker.main；仅 --noise 0.1 vs 0.0；每臂约 10 分钟；会更新 B/budget.json 需手动加）
python -u artifacts/phase1_diagnosis/B/scripts/run_arm.py --arm base   --outdir artifacts/phase1_diagnosis/B/arm_base   > artifacts/phase1_diagnosis/B/arm_base.log 2>&1
python -u artifacts/phase1_diagnosis/B/scripts/budget.py --add artifacts/phase1_diagnosis/B/arm_base/run_meta.json
python -u artifacts/phase1_diagnosis/B/scripts/run_arm.py --arm noise0 --outdir artifacts/phase1_diagnosis/B/arm_noise0 > artifacts/phase1_diagnosis/B/arm_noise0.log 2>&1
python -u artifacts/phase1_diagnosis/B/scripts/budget.py --add artifacts/phase1_diagnosis/B/arm_noise0/run_meta.json
# CPU 配对核验与汇总（不占 GPU）
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/compare_pair.py
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/evidence_summary.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -u artifacts/phase1_diagnosis/B/scripts/verify_actor_cpu.py
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/validate_targets.py
CUDA_VISIBLE_DEVICES="" python -u artifacts/phase1_diagnosis/B/scripts/export_wm_state.py
```

等价入口：`bash artifacts/phase1_diagnosis/B/commands.sh`。

证据路径（均在 `artifacts/phase1_diagnosis/B/` 下）：
- 接口/报告：`collect_format.md`、`handoff_interface.txt`、`report.md`、`commands.sh`、`worker.log`
- 原始评分与日志：`arm_base/robust_eval.json`、`arm_noise0/robust_eval.json`、`arm_base.log`、`arm_noise0.log`、`arm_base/run_meta.json`、`arm_noise0/run_meta.json`、`budget.json`
- 采集：`arm_base/capture.npz`（214 MB，577 步）、`arm_noise0/capture.npz`（116 MB，313 步）、各 `capture_meta.json`、`patch/`、`arm_*/wm_openloop_state.npz`、`wm_openloop_export.json`
- 配对/表格：`pairing_check.json`、`paired_episodes.csv`、`paired_clips.csv`、`paired_env_trajectory.csv`、`target_visibility.csv`、`evidence_summary.json`、`compare_run.log`
- 静态/验证：`evidence/static_check.json`、`evidence/patch_proof.json`、`evidence/verify_actor_cpu.json`、`evidence/target_sidecar_validation.json`、`evidence/patches/`
- 脚本：`scripts/{diag_capture,run_arm,static_check,compare_pair,evidence_summary,verify_actor_cpu,validate_targets,export_wm_state,budget}.py`
