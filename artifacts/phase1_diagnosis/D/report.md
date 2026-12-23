# Phase1 诊断 D：H0 30000 CPU 独立只读审查报告

- 角色：D（独立只读复测）；任务 `task_5b6a3212540c` / `ctx_868eebf65240`
- 对象：`experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/`（model_30000.pt + acp_state_30000.pt）
- 固定配对 motion_id：831, 208, 67, 829, 636, 418（同类混合 CTI，由 B 在 GPU 上执行；D 未使用 GPU）
- 约束遵守：未训练、未改权重、未重评、未安装、未改上游代码、未提交、未改 PROJECT_STATE；全部写入仅限 `artifacts/phase1_diagnosis/D/`；原始评分与原始文件只读。
- 栈：mjlab 447b0ed + 本地补丁 ffdc192；InstinctMJ bfe11a7（兼容提交 8cb720f、d83202f）；MuJoCo 4.0.1；mujoco_warp 4.0.1；warp 1.20（CPU device）。

## 0. 结论摘要

1. **COM 兼容补丁等效（实测）**：`randomize_rigid_body_com` 去掉显式 recompute 后，当前 mjlab 由 EventManager 按字段推断 `KIN0|INERT0` 并统一 `recompute_constants`；孤立 COM 事件下与旧 `ALL/set_const` 的派生量差 0（subtreemass 仅 1.9e-6 浮点舍入），1/4 步动力学差**精确为 0.0**；负对照（不重算）dof_invweight0 偏 10–15%、qacc 偏 2.69，说明检验灵敏。startup 中 `body_mass` 同批触发，新旧并集均为 ALL。→ COM 补丁**不是** H0 失败原因的候选。
2. **"batched rejection disabled (geom_aabb, geom_rbound)" 来源（实测）**：ALL 组中 FIXED `_set_bound` 重算使 15 个 geom 的 aabb/rbound 与编译值差 ≤7.4e-9，导致 `torch.equal` 失败而回退顺序精确拒绝采样；起因是 body_mass（ALL），与 COM 补丁无关，只影响速度不影响正确性。
3. **107 组 fallback（源码+统计）**：107 个唯一组全部映射到 `stepping`；训练中 `clip_family` 仅用于 bins 日志；评估中仅影响 get_up 的 z<0.1 m 门控未被施加。全量评估影响上界 ≈ 0.1696×14/863 ≈ **0.275 个百分点**（11.95% → 不低于 11.68%）；fixed 集 ground_recovery 成功数为 0，影响为 0。→ 非主因。
4. **最大可疑差异（源码，待 B 配对实测证伪）**：
   - 动作噪声：训练采集 0.035–0.055 rad（高斯），评估 robust 0.025 rad，想象 0 —— 三路径不一致。
   - 接触标签：sidecar 以 `simplified_collision=False` 标注，环境以 `True` 仿真（手臂/上身为胶囊），手、肘标签一致性可能偏低，与 vaulting/climbing 0% 成功相关（假设）。
   - 目标时间：评估从 phase 0 起，训练 bins 使用分数相位；commands 的 frame_index 用 `floor(t·fps+1e-3)`，MotionLib current_frame 用 `round`，存在半帧标签偏移。
   - 真实环境 contact_violation 用接触力 >1 N，想象用 SDF 距离——判据不同。
   - 求解器：train.log 中 3,275,621 行 "solver iterations limit"、2,923,242 行 line-search limit（Newton 10/20），物理精度受限。

---

## 1. 源码核查（未运行，仅读代码）

### 1.1 三路径输入与评分

| 项 | 训练采集 | 评估 `scripts/acp/eval_tracker.py` | 想象 `rl/acp/runner.py::_imagine` |
|---|---|---|---|
| 观测 | env obs + 噪声 | robust 模式保留 DR、obs 噪声、延迟、reset 噪声 | 复现同一套 obs 噪声；scan/targets/goal 使用估计位姿（里程计延迟+漂移） |
| 归一化 | 每步动作前显式 `pol_norm.update(obs)` | 冻结，`runner.load` 载入 normalizer，`setup_training` 载入 acp_state sidecar | 同训练 normalizer（只读使用） |
| 动作噪声 | `action_noise_std = 0.1·alpha_j/0.25`，alpha 0.35–0.55 → 0.035–0.055 rad | `noise·randn`，0.1 动作单位 = 0.025 rad | `imagine_action_noise = 0` |
| 起点 | bins，分数相位 | start 模式 phase 0 | 从当前帧，参考帧每步 f+1，片段末尾钳位，相位固定 |
| 时长上限 | 10 s，`require_full_clip=False` | 120 s | horizon 32 |
| 评分 | 奖励 dt·Σw·r（`scale_rewards_by_dt=True`，dt=0.02） | outcome/success（见 eval 结果目录） | 奖励 dt·Σw·r + 软终止 |
| 接触违规 | 接触力 >1 N | 同环境 | SDF 距离 hazard |

- 训练与评估都用 `setup_training`；bins 模式下它设 `legal_start_max_penetration=None`，这一点**同样作用于评估**。
- 评估中部分 reset 后，`vec.get_observations()` 会对**所有** env 的非历史项重新加噪声（对未 reset 的 env 是额外的一次噪声重采样，属轻微差异）。

### 1.2 目标时间
- `tasks/acp/mdp/commands.py`：frame_index = `floor(t·fps + 1e-3)`；MotionLib current_frame = `round`。phase<0 时出现半帧标签偏移。
- 评估 phase=0，训练 bins 为分数相位；想象中 f+1 推进、相位固定。
- targets 使用估计位姿而非真值。

### 1.3 接触与动作映射
- G1 机器人 23 关节，`JointPositionAction` scale 0.25，偏置为默认关节位姿。
- 动作通过 `SharedDelayPdActuator` 执行（它覆盖了 `BuiltinPdActuator.compute`，所以不走 fused/builtin 路径，走自定义逐执行器路径）。
- 接触标签来自 sidecar（`simplified_collision=False`），仿真为 `True`（腿保留网格，手臂/上身为胶囊）。这是已接受的不一致。

### 1.4 噪声（UniformNoiseCfg 半宽）

| 项 | 半宽 |
|---|---|
| 角速度 | 0.05 |
| 重力 | 0.0125 |
| 关节位置 | 0.01 |
| 关节速度 | 1.5 |
| scan | 0.1 |
| targets | 0.1（仅有效项） |
| goal | 0.2 |
| planner z | 高斯 σ 0.03 |

想象路径复现上述噪声；动作噪声三路径不一致（见 1.1）。

### 1.5 历史 reset
- mjlab `CircularBuffer` 在 reset 行用 reset 后第一帧回填，因此同一噪声样本被复制 5 次。
- 想象通过 `h["slot"]` 以相同方式复制噪声，与环境一致。

### 1.6 奖励与软终止单位
- 奖励：dt·Σw·r，dt=0.02（每步奖励，环境同为 `scale_rewards_by_dt=True`），单位与环境一致。
- 软终止：`sigmoid((max(e_z/0.25, e_pg/0.8, e_xy/0.5, e_foot/0.5) − 1)/0.05)`，与 SDF 接触违规 hazard 合并。各分项分别以 0.25 m、0.8（重力投影差）、0.5 m、0.5 m 归一化成无量纲量；真实环境终止条件为硬阈值，属判据形式差异。

### 1.7 延迟
- `SharedDelayPdActuator` 的 lag 为 0–4 个物理步（200 Hz → 0–20 ms），仅在 reset 时重采样（`update_period` 1e6）。
- `FollowerDelayBuffer` 复制 leader 的 lag，所有关节共享同一延迟；`xi` 读取 leader lag，`rl/acp/mdp.py::torque_terms` 按该 lag 建模延迟。
- 结论（源码）：延迟实现自洽、共享，未见补丁破坏。**未实测**。

### 1.8 建场景
- InstinctMJ `envs/manager_based_rl_env.py::_create_scene` 返回 `cfg.scene_class_type(cfg.scene)`，钩子已恢复；InstinctScene 的 hacked_generator 地形被正常构建（phase0 E10 已核实 863/815/7929 geoms）。

### 1.9 107 组 fallback
- `rl/acp/runner.py` 第 140 行 `clip_family` 只在第 1564 行用于 bins 日志，以及评估 get_up 门控（`clip_family == "get_up"`）。
- 107 个唯一组全部落到 `stepping`，因此 get_up 的 z<0.1 m 门控从未施加。

### 1.10 reset 拒绝采样
- `reset_rejection.py::AuxPenetrationProbe` 在碰撞字段 `torch.equal` 失败时回退顺序精确拒绝采样。

---

## 2. 实测（CPU，未用 GPU）

### 2.1 COM recompute 等效性 —— `scripts/com_recompute_check.py`
设置：`get_acp_g1_spec(simplified_collision=True)` + 地面，ACP sim 选项（200 Hz、Newton 10/20）；4 world DR，seed 42：躯干质量 +U(−2,4)、腿伪惯量 alpha、躯干 COM 偏移 x±0.025 / y,z±0.05、armature ×U(0.9,1.1)。参考为 MuJoCo C `mj_setConst`；warp CPU 按训练日志的字段列表扩展（`expand_model_fields`）。初始状态：pelvis z 0.772，qvel~N(0,0.2)，qfrc~N(0,5)。

| 用例 | warp 组 | dof_invweight0 相对误差 vs C | qacc0 最大绝对误差 vs C |
|---|---|---|---|
| startup_all_union_ALL | 7 (ALL) | 1.18e-5 | 6.6e-3 |
| com_only_new_KIN0_INERT0 | 6 | 8.74e-6 | 1.67e-3 |
| com_only_old_ALL | 7 | 8.74e-6 | 1.67e-3 |
| all_dr_no_recompute_NEG（负对照） | 0 | **0.148** | **2.69** |
| com_only_no_recompute_NEG（负对照） | 0 | **0.101** | 0.084 |

新(KIN0|INERT0) vs 旧(ALL) 直接对比：body_subtreemass 1.9e-6（float32 舍入），dof_invweight0 / body_invweight0 = 0，1 步与 4 步 qacc0/qpos/qvel 差 = **0.0**。

### 2.2 geom 边界
FIXED 后 15 个 geom 的 aabb 最大差 6.6e-9、rbound 7.4e-9（与编译值不按位相等）→ 解释了 train.log 中 "batched rejection disabled … geom_aabb, geom_rbound"。

### 2.3 train.log 统计（只读）
- reset 穿透：41.0% 重采样，6.9% 回退到无噪声参考（3000 个日志点）。
- 求解器：3,275,621 行 iterations limit，2,923,242 行 line-search limit。

### 2.4 107 组影响量化（基于已有评估结果，只读）
- `artifacts/phase1/eval_queue/results/08_full_30000`：ground_recovery 14 个片段，成功率 19/112 = 16.96%；整体逐片段成功率下降上界 0.275 个百分点。
- `07_fixed_30000`：ground_recovery 成功 0 → 影响 0。
- 08 的 capture episodes.json 没有最终 z，无法精确重算门控，只能给上界。

---

## 3. 可证伪预测（交给 B 的六条配对评估检验）

配对对象：motion_id 831, 208, 67, 829, 636, 418，H0 model_30000 + acp_state_30000。

| # | 预测 | 若出现以下结果则被证伪 |
|---|---|---|
| P1 | COM 补丁无影响：任何配对中把 COM 事件换成旧 ALL 重算，轨迹按位/1e-5 内一致 | 同种子下 pelvis 轨迹差 >1e-4 m 或成功判定改变 |
| P2 | 动作噪声 0 vs 0.025 rad：六条中成功/失败判定翻转 ≤1 条；如果噪声是主因，则 0 噪声下首次偏离（pelvis z 误差超过 0.25 m 的时刻）至少推迟 0.5 s | 0 噪声下 ≥2 条由失败转成功 → 噪声敏感是主因 |
| P3 | 训练级噪声（0.035–0.055 rad）下成功率不低于 0.025 rad | 训练级噪声下明显更好 → 存在训练/评估噪声分布不匹配导致的策略依赖 |
| P4 | 延迟固定 lag=0 vs lag=4：首次偏离时间差 <0.2 s | 差 ≥0.5 s 或判定翻转 → 延迟建模是主因候选 |
| P5 | 起点 phase 0 vs 训练 bins 分数相位：首次偏离帧差 ≤1 帧 | 系统性 ≥2 帧偏移 → 目标时间不对齐 |
| P6 | 手/肘接触为主的动作（vault/climb 类）失败时刻与手部接触标签切换时刻相差 ≤3 帧 | 无相关 → 排除接触标签不一致假设 |
| P7 | 107 组 fallback：六条动作（非 get_up）结果不受影响 | 任何一条判定依赖 clip_family → 该结论错误 |

## 4. 配对审查标准

1. **单变量**：每对只改变一个因素（动作噪声倍率、lag、起始相位之一），其余完全一致：初始状态、seed、motion_id、地形 origin、DR 抽样、obs 噪声 RNG 流。
2. **前置等价检验**：先跑"同配置两次"，pelvis 轨迹最大差须 ≤1e-5 m（GPU 非确定性下限）；不满足则配对结论无效。
3. **指标**：保留原始评分（success/outcome 不覆盖）；另报首次偏离时间（软终止四个分项中任一项超过 1 的首帧）、偏离分项名称、最终 pelvis 误差、接触违规次数。
4. **判定**：翻转需在 ≥3 个 seed 中复现才算"因素敏感"；单 seed 翻转只记为"可疑"。
5. **预算**：最多六条动作配对，B 独占 GPU，总新增时长 ≤10800 秒；不进行全量重评。
6. **证据**：每对记录命令、git commit、seed、输出路径和 sha256，写入 B 的个人子目录。

---

## 5. 复现命令

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
cd artifacts/phase1_diagnosis/D
CUDA_VISIBLE_DEVICES="" /root/gpufree-data/ACP/.conda/acp/bin/python scripts/com_recompute_check.py
# 输出：evidence/com_recompute_check.json / .log（约数十秒，CPU）
# 脚本内部 HOME=D/home，WARP 缓存=D/.warp_cache

# train.log 统计
cd /root/gpufree-data/ACP
grep -c "solver iterations limit" experiments/phase1/H0_S1_HeightMap_Seed42/train.log
grep -ci "linesearch\|line-search" experiments/phase1/H0_S1_HeightMap_Seed42/train.log
grep -m1 "batched rejection disabled" experiments/phase1/H0_S1_HeightMap_Seed42/train.log
```

## 6. 证据路径
- `artifacts/phase1_diagnosis/D/scripts/com_recompute_check.py`
- `artifacts/phase1_diagnosis/D/evidence/com_recompute_check.json`
- `artifacts/phase1_diagnosis/D/evidence/com_recompute_check.log`
- `experiments/phase1/H0_S1_HeightMap_Seed42/train.log`（只读）
- `artifacts/phase1/eval_queue/results/07_fixed_30000/`、`08_full_30000/`（只读）
- `artifacts/phase1_diagnosis/D/worker_D.log`

## 7. 偏差与注意事项
- 第一次 CPU warp 测试曾把内核缓存写到共享 `.cache/warp`（项目内，仅缓存文件，不影响结果）；之后全部改为 `D/.warp_cache`。请 A 决定是否清理。
- AGENTS.md 要求写 `logs/workers/D.log`，但本任务限定只写 D/，因此日志放在 `D/worker_D.log`，由 A 决定是否同步。
- 延迟、接触标签一致性、动作噪声敏感性均**仅为源码结论**，需 B 的配对实测证伪。
