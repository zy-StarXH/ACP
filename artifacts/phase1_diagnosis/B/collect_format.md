# B 配对评估采集格式与命令（接口 handoff）

角色 B，Phase1_diagnosis，H0 30000 只读配套。原始文件只读；只写
`artifacts/phase1_diagnosis/B/`。未训练、未更新权重、未全量重评、未改上游/状态/Git。

## 固定对象与两组

- 权重：`experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/model_30000.pt` + `acp_state_30000.pt`
- 数据：`datasets/raw/unitree_g1_parkour_94201b8e`（完整 863 动作 / 815 地形场景）
- 锁定 motion_id（6 条，各 8 回合 = 48 env 单批）：
  `67 left_90_walk0.6s_step0.7s`（攀爬，790 帧）、`208 CTI_Obstacle_Crossing_00002`（569）、
  `418 CTI_Obstacle_Crossing_00942`（578）、`636 gap__d20_g49_001_upright`（269）、
  `829 jump_on_50cm_R_002__A416`（155，原固定集）、`831 box_jump_on_180_001__A361`（218）。
- 评估：`InstinctMJ/.../eval_tracker.py` 原文件（sha256 `9a562aa5...58d46e`）未改；内存中可逆补丁仅插入被动采集（strip 还原原文逐字相同）。`--mode robust`、`--episodes 8`、`--num-envs 48`、`--max-steps 2500`、`--xy-end 0.5 --xy-max 1.0 --z-end 0.1 --strict-eps 0.35`、seed 42（PYTHONHASHSEED=42、cfg.seed=42，同 Phase1 wrapper）。
- 两组唯一参数差异：`--noise 0.1`（base） vs `--noise 0.0`（noise0）。eval_tracker 行仍执行
  `eps = torch.randn_like(a); a = clamp(a_pre + noise * eps, -20, 20)`（保留采样；CPU 证明与原始单行按位一致且 RNG 状态一致）。
- 预算记录：`artifacts/phase1_diagnosis/B/budget.json`，累计 GPU 墙钟上限 10500 s；每进程起止 PID/时刻/墙钟写入各 `arm_*/run_meta.json`。

## 命令

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
python -u artifacts/phase1_diagnosis/B/scripts/run_arm.py --arm base   --outdir artifacts/phase1_diagnosis/B/arm_base   > artifacts/phase1_diagnosis/B/arm_base.log 2>&1
python -u artifacts/phase1_diagnosis/B/scripts/run_arm.py --arm noise0 --outdir artifacts/phase1_diagnosis/B/arm_noise0 > artifacts/phase1_diagnosis/B/arm_noise0.log 2>&1
python -u artifacts/phase1_diagnosis/B/scripts/compare_pair.py
```

（每臂结束后用 `scripts/budget.py` 记录实际墙钟/GPU 累计；单臂预计数分钟。）

## 每臂输出

- `arm_<arm>/robust_eval.json`：原始 `eval_tracker.main` 原生评分 JSON（未改）
- `arm_<arm>/robust_eval.json.seed.json`：种子/命令侧记
- `arm_<arm>/run_meta.json`：PID、起止 epoch/墙钟、命令 argv、检查点/上游哈希、状态门、GPU 进程、预算
- `arm_<arm>/patch/`：`eval_tracker.main.original.py`、`.patched.py`、`patch_proof.json`（哈希与可逆证明）
- `arm_<arm>/capture.npz`：逐步被动采集（下表；第一维为步数 `steps_used`，动态数组已裁剪到实际步数）
- `arm_<arm>/capture_meta.json`：数组形状/dtype、观测项布局与噪声配置、传感器/关节/终止项名称、求解器参数、初态/RNG 指纹、错误列表
- `arm_<arm>.log`：stdout/stderr 全量日志

## capture.npz 字段（约定：步骤 t 的动作使用 `obs_policy[t]` 与状态 `qpos[t-1]`；`qpos[t]/qvel[t]` 是动作 t 步进后、reset 前的原始仿真状态）

### 初态/配对指纹（静态数组，N=48）
`env_clip_global[N]`(motion_id)、`env_origins[N,3]`、`assigned_origins[N,3]`、`init_qpos[N,30]`、`init_qvel[N,29]`、
`init_obs_policy[N,468]`、`init_motion_id[N]`、`init_frame[N]`、`init_phase[N]`、`init_origin[N,3]`、`init_frame_local[N]`、
`init_sidecar_frame[N]`、`init_goal[N,5]`(pos3,yaw,time*fps)、`init_odo_drift[N,3]`、`init_odo_delay[N]`、`init_xi_dyn[N,24]`(bias23+lag)、
`init_actuator_lags_all[N,n_groups]`、`init_encoder_bias[N,23]`、`init_ref_p/R/v/w/q/qd`（f0 参考状态）、`init_ref_link_pos[N,9,3]`、
`init_meas_link_pos[N,9,3]`、`init_ref_flag[N,9]`、`init_meas_flag[N,9]`、`init_target_b_pos/valid`（估计位姿下 `targets(estimated=True)`）、
`init_target_w_pos/exists`、`init_next_onset_frame[N,9]`、`init_ref_contact_age[N,9]`、`init_reset_penetration_stats[4]`、
`init_rng_torch_cpu_state`/`init_rng_torch_cuda_state`（uint8 原始 RNG 状态）、`xi_static[N,86]`、`normalizer_mean/std[1,468]`、
`trainer_action_noise_std_action_units[N? 23]`（runner 训练动作噪声换算）、`unfinished_active[N]`、`final_reset_penetration_stats[4]`。

### 逐步骤（第一维 = T_actual）
- 执行：`active[T,N]`（动作前 cohort 仍有效）、`a_pre[T,N,23]`（policy 原始输出）、`a_eps[T,N,23]`（采样的标准正态，未被乘）、
  `a_applied[T,N,23]`（clamp(a_pre+noise*a_eps,-20,20) 送入 env）、`processed_action[T,N,23]`（动作项 scale/offset 后，未减 encoder bias）、
  `joint_pos_target/joint_vel_target/joint_effort_target[T,N,23]`、`ctrl[T,N,46]`（物理控制=延迟后的位置/速度目标）、
  `actuator_force[T,N,46]`、`qfrc_actuator[T,N,29]`、`qfrc_constraint[T,N,29]`、`encoder_bias[T,N,23]`、`actuator_lags_all[T,N,8]`。
- 状态：`qpos[T,N,30]`、`qvel[T,N,29]`（步进后 reset 前原始值，逐步）、`bad[T,N]`、`motion_id[T,N]`、
  `f0/phase0/origin0`（动作前参考）、`f1/phase1/origin1`（步进后参考）、`frame_local1[T,N]`、`sidecar_frame[T,N]`（命令表 sidecar 帧）、
  `goal[T,N,5]`、`odo_drift[T,N,3]`、`odo_delay[T,N]`、`xi_dyn[T,N,24]`。
- 目标/接触（9 接触链顺序见 meta `contact.contact_links`）：`ref_link_pos[T,N,9,3]`（参考）、`meas_link_pos[T,N,9,3]`（实测 FK）、
  `pelvis_err[T,N,3]`、`xy[T,N]`、`maxxy_run[T,N]`、`maxdev_run[T,N]`、`link_err9[T,N,9]`；
  `ref_flag[T,N,9]`（`motion.flag(f1,phase1)` 瞬时参考接触标签）、`meas_flag[T,N,9]`（`reader.contact()` |Fz|>1N 实测）；
  `target_b_pos[T,N,9,3]`、`target_b_valid[T,N,9]`（**估计位姿下** `targets(estimated=True)` 的噪声前目标与 valid）；
  `target_w_pos[T,N,9,3]`、`target_exists[T,N,9]`（世界目标点及有效性）；`next_onset_frame[T,N,9]`（sidecar 下一次落脚起始帧，-1 无效；与 `table_valid` 逐帧校验 0 差异）；
  `ref_contact_age[T,N,9]`；`acp_force_history[T,N,9,4,3]`、`all_force_history[T,N,n_body,4,3]`（各 4 子步接触力）、
  `cp_found[T,N,9]`、`cp_pos[T,N,9,3]`、`cp_force[T,N,9,3]`（`acp_contact_points` 最强接触点）。
- 实收观测噪声：`obs_policy[T,N,468]` 为**实际送入 actor** 的张量；`raw_<term>[T,N,d]` 为同状态无噪项（确定性函数，无 RNG）；
  `noise_<term>[T,N,d]` = 实际最新历史槽 − 无噪项（base_ang_vel 3、projected_gravity 3、joint_pos 23、joint_vel 23、
  tracker_height_scan 63、contact_targets 27、goal_command 3；last_action 无噪仅存 raw）。`contact_targets` 由 `targets(estimated=True)` 重构，未调用含噪声观测函数。
- 终止：`term_flags[T,N,n_terms]`（`term_names` 顺序，含 time_out/dataset_exhausted/illegal_reset_contact 等）、`dones[T,N]`、
  `reset_terminated[T,N]`、`reset_time_outs[T,N]`、`first_done_active[T,N]`、`reset_event_envs[T,N]`、`reset_stats_delta[T,4]`。
- 求解器/约束：`nacon/nefc/ne/nf/nl/overflow/solver_niter`（`nacon/ncollision` 若为全局则为 [T,1]，其余 [T,N]；meta `sim_fields_kinds` 标明）、
  `qfrc_constraint_norm[T,N]`。实际溢出（overflow>0 或 njmax/nconmax 告警）才考虑单独 njmax；本轮不改。

## 配对验证口径（compare_pair.py）
1. 逐环境初态/外部条件/RNG 状态逐位比较（fp 数组 byte-equal 或 max abs diff）；动作噪声第 0 步逐位比较。
2. 逐环境到双方共同有效帧（双方 active 且未完成前）比较 qpos/qvel/观测噪声/动作噪声；标注首个动作噪声分叉、首个观测噪声分叉、首个 reset 调度分叉（非干预随机流分叉）。
3. 重算逐回合 survive/success/strict/cause 与原始 `robust_eval.json` 逐项对账；输出 `paired_episodes.csv`、`paired_clips.csv`、`pairing_check.json`、`rng_divergence.json`、中文报告。
