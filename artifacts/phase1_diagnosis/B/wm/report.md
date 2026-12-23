# B WM 开环诊断报告（H0 30000，task_6c59601847f9）

## 1. 范围与约束
- 仅写入 `artifacts/phase1_diagnosis/B/wm/`；未新增仿真/环境构造/步进、未训练/更新权重/安装、未改原件/共享状态/Git。
- 全部 4 个脚本以 `CUDA_VISIBLE_DEVICES=""` CPU 运行，GPU 使用 **0 s**；额外上限 1800 s（剩余 1800 s），B 先前累计 1197.94 s 不变。账本：`B/wm/budget.json`（CPU wall 合计 71.3 s）。
- 输入只读：`B/arm_base/capture.npz`（48 envs、6 条固定动作、active 9791 transitions、9 成功/39 失败回合）与 H0 30000 配套 `model_30000.pt` / `acp_state_30000.pt`。未跨 reset。

## 2. WM/归一化/输入对齐核验（全通过）
证据：`verify_setup.log`、`evidence/setup_verification.json`（ok=true）。
- 配套身份：model/sidecar 均 iter 30000；sha256 见 json；`WorldModel(ctx_dim=211, xi_dim=110, num_joints=23)` 严格加载 state_dict，输入 402 = 58 invariant + 23 action + 110 xi + 211 context（pelvis z 1 + 17×11 scan 187 + a_prev 23），输出 67。
- 归一化：重实现 `ScanFloorNorm` 与模块输出差 0；scan slice 192:379 floor=0.05、passthrough 81:191 原样、eps=0.01、count=200001536；`denormalize_output=False`；semi_implicit dt=0.02 decimation=4 c=0.625；xi 用 sidecar `xi_mean/scale` 归一化，`xi_full_pre` 范围 [-1,1]（100%）。
- 动作/参考对齐：`action_target_ids=[0..22]` 恒等且名称与关节一致；参考重建 FK 最大误差 3.81e-4 m、flag 匹配 1.0（88119 格）、初始参考 p/R/v/w/q/qd 差 ≤1e-5；机器人状态 FK vs 采集 `meas_link_pos` 最大 3.05e-5 m，pelvis FK=root 精确。
- 精确 scan：按地形 yaml box + 射线解析重建，对全部 9791 状态与采集 tracker scan 最大差 4.77e-7（中位 5.96e-8）。
- 一步 WM 对齐（9791 真实转换，真实 scan/动作/xi）：pelvis 3D 平均 2.81e-4 m、旋转 2.57e-3 rad、脚 1.11e-3 m、contact acc 0.9941/bce 0.01687；对照 persistence p 1.11e-2/R 1.48e-2、shuffle-scan p 1.55e-3、shuffle-action p 1.94e-3。

## 3. 开环协议与样本数
- 起点取真实有效历史状态 `S=(p,R,v,w,q,qd)`；后续逐步输入真实采集 `a_applied[t]`、真实 `a_prev` 与 pre-state 归一化 `xi_full_pre`，条件为预测 pelvis 位姿下的精确 box scan；**全程不纠正状态、不跨 reset、不用真实中间状态替代**。
- `paired_openloop_predictions.csv`：2344 行（59 列）。其中 terminal：k=1/8/16/32 各 n=48（192 行，每回合从 S-k 滚到同一末帧 S）；common-start：u=0,16,... 且 u+32≤S，共 n=538 起点（155 成功/383 失败回合计入），4 时距共 2152 行。
- 时距单位为控制步 × 0.02 s（k=32 → 0.64 s）。真实状态 FK 对表后计算 pelvis/左/右脚/9 接触链位置误差、9 旗标接触、软终止风险。
- 接触逐链统计：`contact_link_summary.csv`（72 行）。软终止：4 个几何比 (e_z/0.25,e_pg/0.8,e_xy/0.5,e_foot/0.5) + torso-terrain SDF hazard，softness=0.05；真实终止用采集硬终止 flags 作对照。

### 3.1 末端预测（每 k n=48；9 成功/39 失败）
| k | pelvis 3D 均(m) | 旋转均(rad) | 左脚均(m) | 右脚均(m) | 脚最大均(m) | contact acc / bce | 对比参考 acc / bce | 失败软风险 预测/真实 | 预测≥0.5 | 软风险 MAE / 最大差 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000610 | 0.00592 | 0.00314 | 0.00320 | 0.00432 | 0.9838 / 0.0592 | 0.9167 / 0.8708 | 0.6965 / 0.7068 | 38/39 | 0.0141 / 0.0985 |
| 8 | 0.00969 | 0.0450 | 0.0324 | 0.0214 | 0.0389 | 0.9745 / 0.0902 | 0.9167 / 0.8078 | 0.5676 / 0.7068 | 28/39 | 0.1357 / 0.8983 |
| 16 | 0.0211 | 0.0711 | 0.0398 | 0.0325 | 0.0494 | 0.9722 / 0.1120 | 0.9144 / 0.7805 | 0.6120 / 0.7068 | 32/39 | 0.1162 / 0.8983 |
| 32 | 0.0624 | 0.1446 | 0.0594 | 0.0446 | 0.0718 | 0.9537 / 0.2089 | 0.9144 / 0.8182 | 0.5555 / 0.7068 | 29/39 | 0.1621 / 0.9292 |

- 真实失败末帧软风险分布：均值 0.7068，中位 0.6681，最小 0.5216（39/39 真实≥0.5）；真实到达（9 成功）末帧软风险均值 9.93e-8（0/9≥0.5）。
- 预测到达回合末帧软风险均值 ≤1.33e-7（各 k 0/9≥0.5）；失败回合预测均值随 k 偏低（0.697→0.555），但仍有 28–38/39 ≥0.5；最坏单例差达 0.93（失败/到达混淆或风险饱和）。
- 成功/失败分层：k32 成功 pelvis 0.0597 m、脚 0.0200 m、contact acc 1.0；失败 pelvis 0.0630 m、脚 0.0837 m、acc 0.9430、风险 0.5555/0.7068。逐链中 `pelvis` 始终 0 接触；`left_knee_link` 有少量误报（k1 acc 0.8958、bce 0.373，真实率 0.083、预测 0.104）；其余见 CSV。

### 3.2 共同起点四时距（n=538 起点；每 k 538 样本）
| k | pelvis 均(m) | 旋转均(rad) | 左脚均(m) | 右脚均(m) | 脚最大均(m) | contact acc / bce | 对比参考 acc / bce | 软风险均 预测/真实 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000309 | 0.00340 | 0.00114 | 0.00100 | 0.00141 | 0.9952 / 0.00989 | 0.9587 / 0.4276 | 7.81e-5 / 7.75e-5 |
| 8 | 0.00324 | 0.0118 | 0.00666 | 0.00691 | 0.00907 | 0.9936 / 0.0168 | 0.9595 / 0.4678 | 1.79e-4 / 1.86e-4 |
| 16 | 0.00962 | 0.0283 | 0.0130 | 0.0118 | 0.0164 | 0.9924 / 0.0290 | 0.9641 / 0.3954 | 6.27e-4 / 8.87e-5 |
| 32 | 0.0419 | 0.0879 | 0.0263 | 0.0243 | 0.0330 | 0.9872 / 0.0737 | 0.9649 / 0.4160 | 0.0165 / 0.0133 |

## 4. 奖励分项对齐、软终止与回报
依据 `align_rewards.py` / `evidence/reward_formula_alignment.json(csv)` 与 `rollout_rewards.py` / `terminal_return_summary.json`、`terminal_rollout_returns.csv`（192 行）、`terminal_final_reward_terms_long.csv`（3648 行=192×19）。
- 单位/时间：原始分项为无量纲 exp kernel 值；权重贡献 = `weight * dt * term`，`dt=0.02`（physics 0.005×decimation 4）；reward=Σ贡献。返回为 k 步折扣和（γ=0.99）；生存加权按 `prod_{l<j}(1-soft_risk_l)` 逐转移乘，与 ACPRunner `_policy_step` 语义一致。参考时间/坐标系/phase/origin 在预测与真实两路使用同一采集状态时间索引（见第 5 节限制）。
- 同状态公式对齐（全部 9791 真实转换）：19 分项中 18 项完全/数值吻合（其余分项最大差 ≤6.6e-6、action_rate 精确），仅 `joint_torque` 来源不同（env 用采集 `qfrc_actuator`，mdp 用状态/动作/xi 重建 PD 力矩；最大差 4142.8、均 98.4，权重 -1e-5 贡献极小）。总 reward 差最大 8.29e-4、均 1.97e-5、p99 1.66e-4、相关 0.99999988；均值 mdp 0.223259 vs env 0.223275。`track_planned_contact` 权重 0，env RewardManager 跳过。
- 末端末步奖励（均）：真实 env 各 k 相同 0.10019（真实 mdp 0.10017）；预测 k1/8/16/32 为 0.09787 / 0.09857 / 0.09933 / 0.09985；预测-真实 env 均差 -0.00233 / -0.00163 / -0.00086 / -0.00035。预测末步绝对差主要来自 `contact_acc`（贡献 -1.15 vs -1.05 左右）及 `track_base_pos`、`track_contact_pos_*` 随 k 增大；分项明细见 long CSV。
- 折扣/生存加权回报（均）：
| k | 预测 final reward | 真实 env final | 预测折扣回报 | 真实 env 折扣回报 | 真实 mdp 折扣回报 | 预测生存加权 | 真实 env 生存加权 | 回报均差(预测-env) [min,max] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.09787 | 0.10019 | 0.09787 | 0.10019 | 0.10017 | 0.09787 | 0.10019 | -0.00233 [-0.0328,0.0252] |
| 8 | 0.09857 | 0.10019 | 0.90397 | 0.89309 | 0.89285 | 0.86783 | 0.85475 | +0.01088 [-0.0448,0.1439] |
| 16 | 0.09933 | 0.10019 | 2.0794 | 2.0619 | 2.0615 | 2.0376 | 2.0203 | +0.01745 [-0.0759,0.3300] |
| 32 | 0.09985 | 0.10019 | 4.6180 | 4.5871 | 4.5864 | 4.5596 | 4.5331 | +0.03093 [-0.2265,1.0074] |
- 分层（k32）：成功预测/真实折扣回报 7.123/7.194，失败 4.040/3.986；失败生存加权 3.968/3.919。失败回合预测软风险偏低但总回报略偏高，回报差绝对值仍受瞬时奖励分项与终态位置误差影响；k8/16/32 最大单例回报差 0.144/0.330/1.007。

## 5. 条件缺失与对齐边界（严格列明，未用真实中间态替代）
1. base capture 未采集 live env `RewardManager._termwise_reward_buf`；env 分项由源码公式在真实状态/动作/采集 `ctrl`/`qfrc_actuator` 上离线重算。
2. 未采集机器人各 body `link_lin_vel_w/ang_vel_w`；由采集 qpos/qvel 经 `ACPKinematics` FK 重建（位置已核验 3.05e-5 m）。
3. 参考 14 body 四元数/速度由源 motion loader（frontbackward 速度估计）重建；位置/flag/初始状态已核验（3.81e-4 m / 1.0 / ≤1e-5）。
4. env `torque_limit_excess` 依赖 DR 后编译模型 `actuator_gainprm`；按名义配置增益 × xi_static kp/kd 比例与 effort 上限重建。
5. `joint_torque` 两路来源不同（env 用采集 `qfrc_actuator`，mdp 重建 PD 力矩），已量化其数值/加权差。
6. `track_planned_contact` 权重 0，RewardManager 跳过，仅解析重算。
7. 预测状态没有仿真 `ctrl`/`qfrc_actuator`，故 env 路径力矩分项无法在预测态计算；预测态奖励只用 ACPMDP 解析公式，不代入真实中间态。
8. 参考时间：两路均用采集状态时间帧/phase/origin；ACP 的 imagination 保留起点 fractional phase，而采集 phase 随仿真时钟推进，未为复现整套环境重建 phase。
9. `contact_violation`：真实 env 终止为接触力 >1 N，想象软终止为 torso-terrain SDF hazard；仅角色对应，不是同一判据；真实硬终止 flags 与模型软风险分别报告。
10. 接触输入：预测用 WM contact head sigmoid 概率，真实用测量 `|Fz|max>1 N` flags；静态参考 flag 也在 CSV 中给出。

## 6. 证据与复现
- 主结果：`paired_openloop_predictions.csv`、`openloop_summary.json`、`contact_link_summary.csv`、`rollout_predictions.npz`；`terminal_return_summary.json`、`terminal_rollout_returns.csv`、`terminal_final_reward_terms_long.csv`。
- 核验：`verify_setup.log`、`evidence/setup_verification.json`、`evidence/reward_formula_alignment.json(csv)`；运行日志：`verify_setup.log`、`run_openloop.log`、`align_rewards.log`、`rollout_rewards.log`；脚本：`scripts/{wm_common,wm_metrics,wm_reward,verify_setup,run_openloop,align_rewards,rollout_rewards}.py`。
- 复现：`bash artifacts/phase1_diagnosis/B/wm/commands.sh`（内部 `cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`，设置 `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8`，依次运行四个 CPU 脚本）。
- 约束核验：未修改 `PROJECT_STATE.json`（保持 RUNNING，未暂停）；未执行 Git 提交；未启动仿真/训练/安装；无 GPU 进程。
