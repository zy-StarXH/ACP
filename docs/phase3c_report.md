# ACP Phase 3C 报告：冻结检查点机制诊断（零训练）与下一步科研路线决策

**截至 2027-01-02（北京时间），Phase 3C（Orca 原生 Run `run_a1409e9d19f1`，历史归档锁 `ACP` `c78af130b1446966e5a1039edf7f65116cef4d03` [叠加于 Phase 3B 报告提交 `4e575a577d56079e58ea4552421075d6f5235653` 之上]，`InstinctMJ` `bfe11a7` + 既有 2 处审定 opt-in I-R 源码改动零新增修改，`mjlab` 干净 @ `ffdc192`，所核查的 Phase 0–3B 历史路径与冻结锁未检出变更，全程零策略/世界模型参数更新）已完成 T0 协议锁定与 Role D 3 轮独立 GPU 前预审（`GO_GPU`）、T1 冻结后期梯度诊断（8 组冻结检查点 × 8 组对称 Train-8 公共匹配批）、T2 冻结离线线性/岭回归几何探针 + 成对 `k=1..8` 世界模型有效性诊断 + 归档失败回合轨迹解剖、T3 严格预注册裁决 + 5 张 200 DPI 目视核验图表 + 41 项无自哈希清册，以及 T4 独立双终审：`T4-Audit-D`（[t4_final_audit_d.md](../artifacts/phase3c/T4_review/t4_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，`task_027964999663` / `ctx_34ff5ba5412d`，**0 P0，独立复算全部 27 行裁决/16 份权重/13 条账本/41 项清册确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`**，全部 5 P1 + 4 P2 修订已合入本终稿）与 `T4-Sci-E`（[t4_scientific_review_e.md](../artifacts/phase3c/T4_review/t4_scientific_review_e.md)，在 Antigravity `claude-opus-5-5` 5h 额度触限后依授权互备政策启用的全新独立 Codex `gpt-6.3-astra` `medium` 会话，`task_194531580386` / `ctx_f832607cd934`，**0 P0，确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE` 获科学支持**，全部 6 P1 + 5 W 修订已合入本终稿）。本阶段实验 GPU 总计实耗 `1,823.83 秒`（`0.5066 卡时`，13 条账本记录 `sum_diff_s = 0.0`，`active_run = null`），项目累计实验 GPU `301,864.72 秒`（`83.8513 卡时`）；服务器租用挂钟单独计为 `7,576.52 秒`（`2.1046 小时`，至末次账本写入，与实验 GPU 严格分列）。GPU 于采集与诊断结束后（据执行报告记录及归档时点总指挥复核）保持空闲（`116 MiB`, 0 计算进程）。本轮仅完成安全本地 Git 归档，未启动新训练、`seed=44`、`git push` 或关机。**

---

## 执行摘要（Plain-Language Executive Summary）

**一句话结论**：Phase 3C 在**不进行任何新训练**的前提下，对 Phase 3B `I-R (w=1.0)` 的 8 组冻结检查点（`B42-D / B43-D / D'42 / D'43` @ `2000 & 4000`）完成了同输入、同掩码、零更新机制剖析。严格按照 GPU 前锁定的预注册判据（`phase3c_preregistered_protocol_v1_2`），正式裁决为 **`STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`（停止继续对 I-R 权重调参，转向 1 月 16 日规划训练截止 / 1 月 28 日导师交付的高价值收口路线）**。

**诚实科研范围声明**：当前全部实证仅覆盖 **Stage 1 跟踪器**、**8 个训练动作 + 4 个历史留出动作（Unseen-4）**、**`n_train_seeds = 2`**、以及**8 帧深度堆叠前馈 Conv2d 编码器（不含 GRU）**；863 动作 / 815 地形仅指数据盘资产清单，**绝不宣称已完成原 ACP 论文 863 动作定量复现或全深度 Planner**。

**四大实证发现（用人话讲清发生了什么）**：
1. **架构与数据边界诚实核清**：
   - `InstinctMJ` 中的共享深度编码器 `depth_enc` 是前馈 **`AcpDepthEncoderConv2dCfg`**（Conv2d + MLP + `ParallelLayer` 末层精确 `nn.ELU(1.0)`，共 `178,032` 参数，全部 8 个张量由 `opt_wm.adam` 优化），**不含 GRU/RNN**（GRU 属于相关工作 *Light-Loco-Parkour*）；本栈的时序信息来自 8 帧深度历史堆叠 `(8, 20, 30)`（`history_skip_frames=5`, `offsets=[35,30,25,20,15,10,5,0]` + `delay ∈ {0, 1}`）。
   - 训练回放缓冲与 8 帧深度栈/高程扫描未在历史归档中落盘，因此我们在独立隔离命名空间 `experiments/phase3c/` 内，用**对称双采集池**（分别由冻结 `B4x-D@4000` 与 `D'4x@4000` 在 **Train-8 动作**上零更新采集，绝不接触 Unseen-4）生成了固定公共快照，并经同配置重复采集对照诚实证实原生 MuJoCo/Warp 仿真**不具逐位确定性**（`max_abs_diff = 611.872`），故全部 T1/T2 跨模型对比严格基于同一份落盘张量执行。
2. **T1 后期梯度主导并未维持 `99.7×`，但 `~5×` 级主导持续到 4000 轮**：
   - 相对 Phase 3B iter-0 单批 128-env 未训练网络（仅 seed 42）测得的 `99.7×`（跨不同批的描述性参照），后期原始梯度比收缩约 `14.4–20.3×`（其中 iter 4000 为 `18.2–20.3×`）：在 iter `2000` 为 `R_raw = 5.674× / 6.932×`（Conv `7.182× / 8.415×`，MLP `5.099× / 5.918×`），在 iter `4000` 为 **`R_raw = 4.913× / 5.478×`**（Conv `9.546× / 9.931×`，MLP `3.380× / 4.153×`）。在真实保存的 `opt_wm.adam` 二阶矩归一化后，瞬时预条件比 `R_adam_precond` 在 iter 2000 与 4000、双种子双采集池上均维持 **`5.074×–5.785×`**。
   - **严格预注册门禁 C1 = FAIL**：因 `D'42 @ 4000` 合并中位 `R_raw = 4.9134×` 略低于预注册 `≥ 5.0×` 门槛（差 `-0.0866×`），遵循“绝不事后放宽阈值”原则，C1 判为未通过（其余 7/8 项 C1 子项及全部 `R_adam_precond` 均通过）。
3. **T2 线性几何解码观测到大幅降误（C3 PASS），但跨池稳健恶化的仅是深度重建 W1（C2 PASS），且未转化为可靠闭环控制收益**：
   - **离线公共线性/岭回归探针（C3 = PASS）**：在严格 episode-disjoint（0 回合重叠）的 Train-8 留出集上，iter `4000` 的 `D'` 冻结深度潜变量比 `B-D` 在线性解码 `9×7` 高程扫描上观测到更低误差：**Seed 42 总体 `-24.72%` / 边缘 `-9.18%`，Seed 43 总体 `-23.40%` / 边缘 `-6.31%`**（描述性观测降幅，不推断跨训练种子总体显著性），在 `from_B` 与 `from_Dp` 两池均严格优于 `B-D`，且合并留出集相对 `const_zero` 与 `fit_mean` 两基线降幅最低约 `14.94%`（精确 `14.9361%`；按单池看最低 `13.8243%`）。在次要 8 折留一动作交叉验证（LOCO，评估编码器已见训练动作集内的线性读出跨地形迁移）上，分别观测到总体 `-27.79% / -25.67%`、边缘 `-9.26% / -7.26%` 降幅。（诚实披露：所有主划分与 LOCO 折均选到预设正则网格上界 `α* = 1000`，网格外最优收缩与排序未知；且次要 LOCO 内部交叉验证使用了 7 个训练动作分组而非主协议的 5 折回合分组，主门禁 C3 仅使用主划分。）
   - **世界模型成对有效性（C2 = PASS via W1）**：在完全相同的输入窗口上，**唯有 W1（深度重建 `recon_l1`）在双种子、双采集池上一致恶化**：Seed 42 `+22.26%`（`+26.26% from_B / +18.53% from_Dp`）、Seed 43 `+24.66%`（`+27.93% / +21.69%`），证实 Phase 3B 训练曲线中的 `wm/recon` 抬升是真实的同输入重建代价而非状态分布假象。相比之下，**`wm_dynamics_loss`（W2）、`contact_bce`（W3）乃至模型内归一化 `latent_loss` 在 `from_B` 与 `from_Dp` 两池间全部发生符号翻转**（例如 `latent_loss` 算术对照在 `from_B` 上 `D'` 高 `+143.2% / +120.4%`，而在 `from_Dp` 上 `D'` 反而低 `-3.4% / -15.2%`），体现明显的分布依赖性（与各臂 WM 特化于自身策略轨迹分布相容）；合并统计上骨盆位置误差与接触 `F1` 接近，但未检验动力学等效性（Seed 42 合并 `k=1..8` 旋转、关节位置与 Brier 误差仍分别上升 `+6.42% / +5.40% / +5.64%`，且单池骨盆误差亦在两池间呈 `+38.8% / -37.2%` 与 `+69.1% / -38.1%` 翻转）。
   - **失败回合解剖（纯 CPU，归档轨迹）**：`B-D` 与 `D'` 在全部 5 种评估条件下初态 `init_qpos/init_qvel/f_pre[0]` 逐位一致（`max_abs_diff = 0.0`）。触发 Phase 3B 安全否决的 `D'42 c310 clean_f0` `0/32` 全部集中失败于第 `43–45` 步（中位 `44`，相位 `0.260`，平均骨盆误差 `[+0.108, +0.463, -0.060] m`，中位末步 XY `0.477 m` [均值 `0.476 m`]，`right_ankle_roll_link > 0.50 m` 触发 `foot_pos_too_far`），与 `B43-D`（`0/32`, 第 `43–46` 步, `base_xy_too_far`）及 `B42-H1024`（`0/32`, 第 `34–37` 步, `base_xy_too_far`）呈现**相似的转向横向漂移与不同的触发终止项**；而在 `c62 clean_f0` 上，`D'43` 虽增 `8/32` 胜场却在 `25/29` 胜场中因 `right_wrist_yaw_link |z_err| > 0.35 m`（中位首次违例相位 `0.585`，IQR `0.580–0.595`）丢失 `strict_success`。
4. **综合决策（预注册纪律与科研性价比一致指向停止调参）**：
   - 形式裁决严格遵守预注册 C1 未达标，判定 **`STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`**。
   - 透明披露反事实诊断权重：由 iter `4000` 双种子原始比几何均值 `R_geo_raw = 5.1879×` 推得 `1/R = 0.1928 → 0.2`（`R_geo_adam = 5.3320× → 0.2`；探索性 Conv 层 `9.7363× → 0.1`），**明确标定为 `counterfactual_diagnostic_only_NOT_proposed`**。即使撇开 C1 `-0.087×` 的边界差，当前证据显示 Train-8 线性几何解码改善与混合闭环表现、`c310` 反转及 `c621 < +12.5 pp` 并存（与 **H3** 高度一致且与中等 **H1** 并存，同时 `n_train_seeds = 2` 与单次物理重复对照无法识别 **H2** 训练重跑方差或确立因果）；因此再投入规划估算 `~6.0–6.5 GPU-h` 仅微调辅助权重的新增收益高度不确定，面向导师 1 月 28 日交付整合完整 Phase 0–3C 证据与演示材料是更稳健的选择。

---

## 一、T0 冻结基线锁定、架构核实、数据可得性与 3 轮 GPU 前独立审计

### 1.1 仓库、备份与 8 组冻结检查点锁（`T0-C`）
Role C（Antigravity `gemini-helium / high`，`task_2545497953ee`，[verify_frozen_lock_p3c.py](../artifacts/phase3c/scripts/verify_frozen_lock_p3c.py)）于纯 CPU 下独立核验了全部输入与历史基线（[frozen_lock_p3c.json](../artifacts/phase3c/T0_protocol/frozen_lock_p3c.json) SHA-256 `f75ec007…147c`，[frozen_lock_p3c.md](../artifacts/phase3c/T0_protocol/frozen_lock_p3c.md)，0 错）：
- **仓库与备份锁**：进入 Phase 3C 时的历史归档锁为 `ACP` `c78af130b1446966e5a1039edf7f65116cef4d03`（`HEAD~1` = Phase 3B 报告提交 `4e575a577d56079e58ea4552421075d6f5235653`；注：Phase 3C 本地归档提交推进 `HEAD` 后，该提交号作为历史基线锁保留）；`configs/phase3b/` 补丁（`2c04ac38…`）与全部 11/11 复现脚本与 `configs/phase3b/README.md` 参考哈希及 `artifacts/phase3b/scripts/` 副本逐字节一致；`InstinctMJ` `bfe11a7e8c6200d67b936192b1fa52320a105326` 仅含既有审定两文件 diff（`config.py` `0f2243fe…`、`runner.py` `9e7d635d…`，Phase 3C 零源码改动）；`mjlab` `ffdc192d23aea45b60a5193e6dd0dad89f280f95` 干净；数据集 `metadata.yaml`（`8397b2b1…000d`）精确含 `863` 动作 / `815` 地形；Phase 3B 账本 [artifacts/phase3b/budget_ledger.json](../artifacts/phase3b/budget_ledger.json)（`46cc43a5…40e4`）锁为只读基线 `300,040.890331 s`（`83.344692 GPU-h`，48 条，`active_run=null`）。所核查的历史归档路径与冻结锁未检出变更（注：未跟踪且未纳入清册的孤立历史文件缺乏全量事前摘要集）。
- **8 组诊断检查点（16 文件）+ 2 组只读参考 H1024 检查点**：全部 0 NaN/Inf；深度臂 `actor.0.weight = (512, 469)`、`depth_enc = 178,032` 参数（**0 GRU/RNN**）；`B-D` 严格无 `height_head`（`opt_wm.adam` 28 项 + Muon 2 项），`D'` 含已训练 `height_head` `16,447` 参数（`opt_wm.adam` 32 项 + Muon 2 项），步数精确为 `20,000 / 40,000`；全部 16 文件在 T1/T2 GPU 运行结束后经独立复核 SHA-256 **16/16 逐位不变**。

| 检查点 | `model_*.pt` SHA-256（`6,413,365 B`） | `acp_state_*.pt` 字节 / SHA-256 | `height_head` | `opt_wm` 步数 | 诊断前后一致 |
|---|---|---|---:|---:|:---:|
| `B42-D@2000` | `217f6dc8…065e04de` | `87,081,580` / `2110060c…8d010c9ab` | ABSENT | `20,000` | **EXACT** |
| `B42-D@4000` | `c522475f…c9da70b5` | `87,081,708` / `0eddede7…054f81041` | ABSENT | `40,000` | **EXACT** |
| `D'42@2000` | `d242a0f8…24a8930e` | `87,283,772` / `05c79244…45dc5965` | `16,447` | `20,000` | **EXACT** |
| `D'42@4000` | `653e3747…c9a3f888` | `87,283,964` / `ba3bf2d9…e7e250f` | `16,447` | `40,000` | **EXACT** |
| `B43-D@2000` | `c5fc8e7e…00587477` | `87,081,580` / `b1715be0…84e6fc205` | ABSENT | `20,000` | **EXACT** |
| `B43-D@4000` | `7075d412…65d10a25` | `87,081,708` / `68e4f760…f1968678` | ABSENT | `40,000` | **EXACT** |
| `D'43@2000` | `f04b5415…dd4eb15b3` | `87,283,772` / `a68b162b…48668a8c` | `16,447` | `20,000` | **EXACT** |
| `D'43@4000` | `2bd3b72b…2a63ef5d7` | `87,283,964` / `3eedd2d3…ed62e6e15` | `16,447` | `40,000` | **EXACT** |

### 1.2 历史数据可得性与对称公共快照协议（`preregistered_protocol_p3c.md/.json` `v1_2`）
- **历史归档审计**：30/30 归档 `capture.npz` 仅存物理轨迹与单帧 `depth_frame_u8`（20/20 深度臂），**0 份回放缓冲、0 份 8 帧策略深度栈、0 份 `9×7` 高程扫描**，证实必须执行极短冻结快照采集。
- **3 轮 Role D 独立 GPU 前审计（`GO_GPU`）**：
  - Role D（Codex `gpt-6.3-astra / medium`）历经 R1（[t0_d_pre_gpu_audit.md](../artifacts/phase3c/T0_protocol/t0_d_pre_gpu_audit.md)，拦截 1 P0 sidecar 恢复全 7,973 bin 触发 Train-8 门禁 + 6 P1 + 2 P2，批准 `--metadata-cache verified-lossless`）→ R2（[t0_d_pre_gpu_reaudit_r2.md](../artifacts/phase3c/T0_protocol/t0_d_pre_gpu_reaudit_r2.md)，关闭 P0 与 7 项，收紧 P1.1 优化器缺失/Muon 核验与 P1.4 JSON/MD 零自由度同步）→ R3（[t0_d_pre_gpu_reaudit_r3.md](../artifacts/phase3c/T0_protocol/t0_d_pre_gpu_reaudit_r3.md)，验证全部 16 项 Muon 变异测试与 Adam 缺态拦截，签发 **`GO_GPU`**，时间早于首条 GPU 账本 `14:47:48 CST`）。
  - 历史记录的纯 CPU 单元测试参数化清册合计 **61 项**（[test_p3c_diag_cpu.py](../artifacts/phase3c/scripts/tests/test_p3c_diag_cpu.py) 35 项、[test_p3c_ridge_probe_cpu.py](../artifacts/phase3c/scripts/tests/test_p3c_ridge_probe_cpu.py) 14 项、[test_analyze_phase3c_cpu.py](../artifacts/phase3c/scripts/tests/test_analyze_phase3c_cpu.py) 12 项，运行记录 100% PASS）。
- **物理非确定性重复对照（[repeat_control_nondeterminism.json](../artifacts/phase3c/T0_protocol/repeat_control_nondeterminism.json)，SHA-256 `20378974…4ab7c`）**：
  - 同检查点 `B42-D@4000`、同种子 `4201` 重复采集 `pool_s42_from_B` vs `pool_s42_from_B_rep2`：`fully_bitwise_identical = false`（`max_abs_diff_all_float_keys = 611.872`，`total_depth0_diff_elements = 3,062,327`，4 组批在窗口 0 即出现物理分叉）。我们诚实记录原生 MuJoCo/Warp 仿真非逐位确定，所有跨模型对比严格基于同一份已落盘快照张量（零采集分叉）。
- **14:01 CST 宿主机监控事件披露**：14:01 CST 外部监控观察到 `/usr/bin/nvidia-smi` 因缺少 `/usr/local/lib/nvidia-gpu-health/nvsmi_wrapper.py` 报错；团队严格未修改或绕过宿主机包装脚本，先行通过受支持 PyTorch CUDA 运行时核验设备健康（RTX 4090，`23,574 / 24,081 MiB` 空闲）并在脚本中落入 `torch.cuda.mem_get_info` + 分配器峰值回退字段。至约 `14:47:48 CST` 实际启动首条 GPU 采集时，宿主机 `nvidia-smi` 已恢复可用（13/13 运行均记录 `nvidia_smi_status = available` 及两套显存读数）。

---

## 二、T1 冻结后期梯度诊断（零更新、真实 `opt_wm.adam` 二阶矩剖析）

在完全冻结且经前/后 `max_abs_diff = 0.0`（含 `pol_norm`、`wm.in_norm`、`wm.z_mean/z_std/dz_std`、`xi_mean/xi_scale`、`opt_wm` 状态）及推理契约（`actor 469-d`, `height_head_forward_calls = 0`）验证的 8 组检查点上，分别在同种子 8 组对称公共 Train-8 批（`4 from_B + 4 from_Dp`，`B=1024, Bz=512, Br=512`）上测量 `depth_enc` 与 `wm_params` 分项梯度（详数据见 [t1_grad_diagnostics.json](../artifacts/phase3c/T1_grads/t1_grad_diagnostics.json) 与 [p3c_t1_grads_table.csv](../artifacts/phase3c/T3_analysis/p3c_t1_grads_table.csv)）：
- **定义与口径**：原始比 `R_raw = ‖g_aux‖₂ / ‖g_recon‖₂` 为未裁剪单向梯度范数比；共享全局裁剪系数 `c = min(1, 1/‖g_total‖₂)` 对两项等比缩放故不改变比值；瞬时 Adam 预条件梯度 `u_term = (c · g_term) / (sqrt(v̂_t) + ε)` 使用各检查点 `acp_state_*.pt` 中真实保存的 `opt_wm.adam` 二阶矩 `v_t` 与步数 `t`（`beta2=0.999, eps=1e-8`，只读不更新），对应比值 `R_adam_precond = ‖u_aux‖₂ / ‖u_recon‖₂`；仿真单步增量 `Δθ`（`fixed_clip_counterfactual`）在共享 `c` 下叠加真实保存的一阶动量 `m_t`（`beta1=0.9`）计算。
- **零梯度路径核实**：全部 8 个检查点 × 8 批均验证 `autograd.grad(wm_dynamics_loss, depth_enc)` 与 `autograd.grad(latent_loss, depth_enc)` 严格全为 `None`（与 `runner.py:985–987` `z0/z_tgt` 经 `torch.no_grad()` 分离一致）；`B-D` 不存在 `height_head`（未编造虚拟头）。

| 检查点 | `R_raw` 合并中位 (IQR) | `R_raw` Conv / MLP | `R_adam_precond` 合并 (IQR) | `R_adam` `from_B` / `from_Dp` | `cos(g_aux,g_recon)` 合并 | `‖u_recon‖₂` / `‖u_aux‖₂` | `clip_scale` | `cos(Δθ_comb,Δθ_recon)`* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B42-D@2000` | — | — | — | — | — | `291.70` / — | `0.169` | — |
| `B42-D@4000` | — | — | — | — | — | `283.10` / — | `0.166` | — |
| `D'42@2000` | `5.674×` (`1.229`) | `7.182×` / `5.099×` | `5.785×` (`0.740`) | `5.624×` / `5.785×` | `+0.204` | `37.95` / `227.81` | `0.109` | `+0.975` |
| **`D'42@4000`** | **`4.913×`** (`0.883`) | `9.546×` / `3.380×` | `5.223×` (`0.579`) | `5.094×` / `5.484×` | `+0.193` | `54.99` / `303.73` | `0.349` | `+0.951` |
| `B43-D@2000` | — | — | — | — | — | `231.47` / — | `0.088` | — |
| `B43-D@4000` | — | — | — | — | — | `252.85` / — | `0.191` | — |
| `D'43@2000` | `6.932×` (`1.689`) | `8.415×` / `5.918×` | `5.339×` (`0.814`) | `5.533×` / `5.150×` | `-0.060` | `38.48` / `239.87` | `0.098` | `+0.968` |
| **`D'43@4000`** | **`5.478×`** (`1.775`) | `9.931×` / `4.153×` | `5.443×` (`0.576`) | `5.457×` / `5.074×` | `+0.009` | `48.56` / `270.88` | `0.247` | `+0.960` |

*\*注：`Δθ` 仿真单步增量（`fixed_clip_counterfactual`）共享保存的一阶动量 `m_t` 与更新后的二阶矩；其高余弦（`+0.951–0.975`）与共享历史动量相容，本身不能孤立分离辅助梯度对训练期 `v_t` 积累或实际更新轨迹的因果效应。iter `4000` 上 `D'` 的瞬时重建项 `‖u_recon‖₂`（`48.56–54.99`）约为同种子 `B-D`（`252.85–283.10`）的 `~1/5`，而 `R_adam_precond` 在 iter 2000 与 4000 双池均维持 `5.074×–5.785×`。*

![Phase 3C T1 冻结后期梯度诊断（原始范数比、Adam 预条件比与对齐余弦）](../artifacts/phase3c/T3_analysis/fig1_t1_late_gradients_raw_vs_adam.png)

**T1 核心解读**：
1. **相比 Phase 3B iter-0 单批 128-env 未训练网络（仅 seed 42）的 `99.7×`，后期原始梯度比跨两个节点收缩约 `14.4–20.3×`（iter 4000 为 `18.2–20.3×`），但未消失**：跨 iter 2000/4000，Conv 层原始梯度比为 `7.182×–9.931×`（其中 iter 4000 达 `9.546×–9.931×`），MLP 头为 `3.380×–5.918×`（iter 4000 为 `3.380×–4.153×`）；Adam 预条件瞬时比双种子、双池一致维持在 `5.074×–5.785×`；
2. **余弦符号呈跨种子轻微差异、无强烈反向抵消**：Seed 42 为温和正相关（`+0.204 → +0.193`），Seed 43 接近正交（`-0.060 → +0.009`）；较小瞬时 `‖u_recon‖₂` 与较高重建误差同时出现，**与容量/幅值竞争假说相容，但不构成因果隔离证明**；
3. **严格预注册门禁 C1 = FAIL**：`D'42@4000` 合并中位 `R_raw = 4.9134× < 5.0×`（差 `-0.0866×`），按预注册纪律不予事后放宽。

---

## 三、T2 冻结表征探针、世界模型成对有效性及失败回合解剖

### 3.1 公共离线线性/岭回归几何探针（纯 CPU，Train-8 严格无泄漏）
在完全一致的去重配对样本上（Seed 42: `4,096 → 4,047`，`fit 2,844 / 330 ep`，`heldout 1,203 / 139 ep`；Seed 43: `4,096 → 4,053`，`fit 2,806 / 326 ep`，`heldout 1,247 / 141 ep`；**0 回合重叠，0 Unseen-4 样本**），使用 float64 SVD 岭回归（网格 `[1e-3..1000]`）：主划分严格按预注册在 `fit` 集内部执行 5 折 `(pool_name, episode_uid)` 分组交叉验证选 `α*`；**次要 LOCO 方法披露**：全部 64 折次要 8 折留一动作交叉验证（LOCO）在内层选参时以剩余 7 个训练动作作为 7 组分组（而非 5 折回合分组），外层严格将留出动作排除于岭回归拟合之外，测试编码器已见 Train-8 动作集内的线性读出跨地形迁移能力（门禁 C3 仅使用主划分）。此外，**全部 24 组主划分与 64 折 LOCO 均选到正则网格上界 `α* = 1000`**，说明公共网格内优势一致成立，但网格外最优收缩与排序未知（不作事后扩网重调）。详表见 [t2_ridge_probe.json](../artifacts/phase3c/T2_probe_wm/t2_ridge_probe.json) 与 [p3c_t2_probe_table.csv](../artifacts/phase3c/T3_analysis/p3c_t2_probe_table.csv)：

| 种子 | 评估视图（iter 4000） | `B-D` Ridge 总体 / 平坦 / 边缘 (m) | `D'` Ridge 总体 / 平坦 / 边缘 (m) | `D' − B-D` 总体 Δ% / 边缘 Δ% | `const_zero` 总体 / 边缘 (m) | `fit_mean` 总体 / 边缘 (m) | `D'` 已训练非线性头* (总体 / 边缘) |
|---|---|---:|---:|---:|---:|---:|---:|
| `42` | `heldout_pooled` | `0.1206 / 0.0976 / 0.2438` | `0.0908 / 0.0664 / 0.2214` | **`-24.72% / -9.18%`** | `0.2892 / 0.3571` | `0.1435 / 0.2752` | `0.0668 / 0.2020` |
| `42` | `heldout_from_B` | `0.1188 / 0.0949 / 0.2545` | `0.0930 / 0.0679 / 0.2354` | **`-21.73% / -7.50%`** | `0.2922 / 0.3737` | `0.1385 / 0.2869` | `0.0663 / 0.2128` |
| `42` | `heldout_from_Dp` | `0.1279 / 0.1062 / 0.2381` | `0.0987 / 0.0749 / 0.2191` | **`-22.87% / -7.97%`** | `0.2862 / 0.3422` | `0.1490 / 0.2644` | `0.0672 / 0.1923` |
| `42` | `LOCO_8fold_macro` | `0.1457 / 0.1246 / 0.2894` | `0.1052 / 0.0819 / 0.2626` | **`-27.79% / -9.26%`** | `0.2782 / 0.3881` | `0.1404 / 0.3059` | `0.0640 / 0.2220` |
| `43` | `heldout_pooled` | `0.1180 / 0.0941 / 0.2581` | `0.0904 / 0.0646 / 0.2418` | **`-23.40% / -6.31%`** | `0.2868 / 0.3847` | `0.1261 / 0.2843` | `0.0647 / 0.2199` |
| `43` | `heldout_from_B` | `0.1262 / 0.1019 / 0.2968` | `0.0985 / 0.0724 / 0.2816` | **`-21.92% / -5.10%`** | `0.2981 / 0.4308` | `0.1273 / 0.3268` | `0.0669 / 0.2553` |
| `43` | `heldout_from_Dp` | `0.1135 / 0.0899 / 0.2322` | `0.0912 / 0.0661 / 0.2169` | **`-19.71% / -6.59%`** | `0.2753 / 0.3497` | `0.1253 / 0.2522` | `0.0626 / 0.1931` |
| `43` | `LOCO_8fold_macro` | `0.1548 / 0.1326 / 0.2996` | `0.1151 / 0.0895 / 0.2779` | **`-25.67% / -7.26%`** | `0.2950 / 0.4113` | `0.1429 / 0.3134` | `0.0728 / 0.2431` |

*\*注：`D'` 已训练非线性 `height_head` 仅作参考并列展示，不混入公共线性探针比较。逐动作分解见 [p3c_t2_probe_per_clip.csv](../artifacts/phase3c/T3_analysis/p3c_t2_probe_per_clip.csv)：在主留出集与 LOCO 上，双种子 `D'` 在 **8/8 动作总体 MAE** 与 **7/7 可评估边缘动作 MAE** 上均低于 `B-D`（`c310` 为纯平地地形，边缘 MAE 未定义并自边缘宏均值中排除）。*

![Phase 3C T2 离线线性/岭回归高程几何探针（Train-8 留出集与 LOCO 8 折；注：面板 B `-5%` 虚线仅对应 C3 合并门槛，单池门禁为严格 `< 0%`）](../artifacts/phase3c/T3_analysis/fig2_t2_ridge_probe_geometry.png)

### 3.2 世界模型成对 `k=1..8` 有效性（相同控制序列与有效掩码）
详见 [t2_wm_validity.json](../artifacts/phase3c/T2_probe_wm/t2_wm_validity.json) 与 [p3c_t2_wm_table.csv](../artifacts/phase3c/T3_analysis/p3c_t2_wm_table.csv)。所有物理量误差直接在物理空间对比；潜变量滚动误差 `latent_loss / lz(k)` 严格标注为**模型内自身方差归一化相对预测误差**，不做跨模型潜坐标距离减法：

| 种子 (iter 4000) | 指标 | `B-D` 合并均值 | `D'` 合并均值 | 合并 Δ% *(未舍入重算)* | `from_B` 池 Δ% | `from_Dp` 池 Δ% | 解读 |
|---|---|---:|---:|---:|---:|---:|---|
| `42` | **`recon_l1` (W1)** | `0.04417` | `0.05400` | **`+22.26%`** | **`+26.26%`** | **`+18.53%`** | 双池一致退化（C2 PASS） |
| `43` | **`recon_l1` (W1)** | `0.04259` | `0.05309` | **`+24.66%`** | **`+27.93%`** | **`+21.69%`** | 双池一致退化（C2 PASS） |
| `42` | `wm_dynamics_loss` (W2) | `0.17040` | `0.19147` | `+12.37%` | `+135.68%` | **`-52.23%`** | 跨池反向（分布依赖） |
| `43` | `wm_dynamics_loss` (W2) | `0.20435` | `0.21158` | `+3.54%` | `+169.25%` | **`-59.66%`** | 跨池反向（分布依赖） |
| `42` | `contact_bce` (W3) | `0.03538` | `0.03803` | `+7.49%` | `+76.51%` | **`-39.41%`** | 跨池反向（分布依赖） |
| `43` | `contact_bce` (W3) | `0.03855` | `0.03867` | `+0.32%` | `+74.96%` | **`-42.68%`** | 跨池反向（分布依赖） |
| `42` | `k=1` / `k=1..8` `pelvis_pos_l2` (mm) | `0.77` / `5.62` | `0.75` / `5.38` | `-2.5%` / `-4.3%` | `+38.83%` *(k1–8)* | `-37.20%` *(k1–8)* | 合并接近，单池反向 |
| `43` | `k=1` / `k=1..8` `pelvis_pos_l2` (mm) | `0.78` / `5.58` | `0.75` / `5.64` | `-4.1%` / `+1.2%` | `+69.14%` *(k1–8)* | `-38.11%` *(k1–8)* | 合并接近，单池反向 |
| `42` | `k=1..8` `joint_q_mae` (rad) / 接触 `F1` | `0.01676` / `0.9634` | `0.01766` / `0.9615` | `+5.40%` / `-0.19%` | — | — | 另 S42 rot `+6.42%`, Brier `+5.64%` |
| `43` | `k=1..8` `joint_q_mae` (rad) / 接触 `F1` | `0.01736` / `0.9585` | `0.01746` / `0.9608` | `+0.59%` / `+0.23%` | — | — | 合并接近，未检验等效性 |
| `42` | 模型内 `latent_loss` (`z_scale`) *(仅并列)* | `0.03133` (`1.82`) | `0.04832` (`0.83`) | *(算术 +54.24%)* | `0.02464 vs 0.05991` | `0.03802 vs 0.03673` | **跨池反向（不构成一致恶化）** |
| `43` | 模型内 `latent_loss` (`z_scale`) *(仅并列)* | `0.03470` (`1.72`) | `0.04790` (`0.96`) | *(算术 +38.05%)* | `0.02725 vs 0.06005` | `0.04215 vs 0.03576` | **跨池反向（不构成一致恶化）** |

![Phase 3C T2 成对世界模型 k=1..8 有效性对比（对称双采集池）](../artifacts/phase3c/T3_analysis/fig3_t2_wm_validity_k1_to_k8.png)

**方法学亮点与诚实边界**：图 3 面板 A 直接证明了对称双采集池设计的决定性价值——在 `from_B` 与 `from_Dp` 两池上，W2（`wm_dynamics_loss`）、W3（`contact_bce`）、`pelvis_pos_l2` 乃至模型内归一化 `latent_loss` 均发生符号翻转（每个样本内的差异均真实存在，体现与策略分布特化相容的强分布依赖性），**唯有 W1（深度重建 `recon_l1`）在双种子、双采集池上一致恶化（`+18.5%–27.9%`）**。合并骨盆位置误差与接触 `F1` 虽接近，但其他物理指标有升有降（如 Seed 42 `pelvis_rot +6.42%`、`joint_q +5.40%`、`Brier +5.64%`），**不宣称动力学等效**。

### 3.3 归档失败回合解剖（纯 CPU，[failure_episode_forensics.md](../artifacts/phase3c/T2_probe_wm/failure_episode_forensics.md)）
Role C（`gemini-4-hydrogen / high`，`task_f185d53af52d`）在全部 30 份归档 `capture.npz`（6 臂 × 5 条件）上完成配对初态核验与逐帧失败定位（纯描述性，不作无控制因果归因）：
- **初态逐位一致**：全部 5 条件下 `B42-D vs D'42` 与 `B43-D vs D'43` 的 `init_qpos`、`init_qvel`、`f_pre[0]` 最大绝对差严格 `0.0`（同条件 `s0_states.npz` 存在处全部逐字节一致）。
- **`c310 (jog_turn)` 安全否决剖解**：`D'42 clean_f0` `0/32` 全部失败于窄相位窗口第 `43–45` 步（中位 `44`，相位 `0.260`，IQR `0.000`），表现为向右转弯时的横向漂移：平均末步骨盆误差 `[+0.108, +0.463, -0.060] m`，中位末步 XY `0.477 m`（均值 `0.476 m`），`right_ankle_roll_link` 率先越过 `0.50 m` 触发 `foot_pos_too_far`（`32/32`）。冻结 `B43-D`（`0/32`, 第 `43–46` 步, 相位 `0.260`, 平均 `pelvis_err_y = +0.494 m`, 触发 `base_xy_too_far`）与冻结高程 `B42-H1024`（`0/32`, 第 `34–37` 步, 相位 `0.207`, 平均 `pelvis_err_y = +0.488 m`, 触发 `base_xy_too_far`）呈现**相似的转向横向漂移模式与不同的触发终止项**；种子 43 上 `D'43` 反向翻转至 `32/32` 完赛。
- **`c62 (climb_58)` 严格成功率裂口剖解**：`D'42 clean_f0` 较 `B42-D` 少胜 `7/32`（`20/32` vs `27/32`）；在 10 回合 `B-D` 独胜中，6 回合由 `left_ankle_roll_link` 触发 `foot_pos_too_far`（5 回合位于相位 `0.550–0.570`，1 回合位于 `0.750`），3 回合在相位 `0.980` 触发 `base_xy_too_far`，1 回合在相位 `0.555` 触发 `base_pos_too_far`。但 `D'42` 胜场中 `20/20` 全为 `strict_success`（`B42-D` 在 `16/32` 回合发生 `left_ankle_roll_link |z_err| > 0.35 m` 违例）；相反，`D'43` 胜场增至 `29/32`（`+8/32`），却有 `25/29` 胜场在首次违例中位相位 `0.585`（IQR `0.580–0.595`）发生 `right_wrist_yaw_link |z_err| > 0.35 m` 导致 `strict_success` 仅 `4/32`。
- **`c621 / c812` `robust` 池化（`n=96`，以下配对 McNemar p 值为探索性描述）**：`c621` `D'` 净增 `+7/96`（s42, 15:8, 探索性 `p=0.210`）与 `+8/96`（s43, 11:3, `p=0.057`）；`c812` 净增 `+9/96`（s42, 11:2, `p=0.022`, 严格仅 `+3/96`）与 `+12/96`（s43, 14:2, `p=0.0042`, 严格 `+12/96`）。`Unseen-4` 仅作 Phase 3B 已冻结上下文引用（`H1024` 仍双种子领先），本阶段未运行或调参。

![Phase 3C T2 归档失败回合轨迹解剖（c310/c62/c621/c812；注：面板 B 标题“Identical Failure Mode”指相似的转向横向漂移方向，各臂具体触发终止项不同）](../artifacts/phase3c/T3_analysis/fig4_t2_failure_forensics_c310_c62.png)

---

## 四、T3 严格预注册裁决、竞争假说综合判别与下一步路线决策

### 4.1 预注册裁决（`phase3c_preregistered_protocol_v1_2`，零事后改阈值）
Role C（`gemini-helium / high`，`task_bbc03cbd7802`，[analyze_phase3c.py](../artifacts/phase3c/scripts/analyze_phase3c.py) + 12 项单测）与 Role D 独立从原始数据逐条复算 27/27 行完全一致（详见 [analysis_summary_p3c.json](../artifacts/phase3c/T3_analysis/analysis_summary_p3c.json) 与 [p3c_decision_matrix.csv](../artifacts/phase3c/T3_analysis/p3c_decision_matrix.csv)）：
- **C1（T1 持续后期梯度主导）= `FAIL`**：`D'42@4000` 合并中位 `R_raw = 4.9134× < 5.0×`（差 `-0.0866×`）；其余 7/8 项 C1 检查均 `PASS`（包括双种子双池 `R_adam_precond = 5.074×–5.785× >= 2.0×`）。
- **C2（T2-WM 成对退化）= `PASS`**（仅由 W1 `recon_l1` 触发：s42 `+22.26%` / s43 `+24.66%` 且双池均 `> 0`；W2/W3 跨池反向未触发）。
- **C3（T2-Probe 几何解码留存）= `PASS`**（双种子 `heldout` 总体 `-24.72% / -23.40%`、边缘 `-9.18% / -6.31%`，合并留出集全面优于双基线约 `≥ 14.94%` 且双池均严格 `D' < B-D`）。
- **有限性与零分母核查（`<= 1e-12`）= `OK`**（0 否决）。
- **正式裁决：`STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`**。
- **反事实诊断权重（明确标注 `counterfactual_diagnostic_only_NOT_proposed`，不提议实施）**：按协议原始比公式 `R_geo_raw = 5.1879× → 1/R = 0.1928 → log-grid 0.2`；诊断对照 `R_geo_adam = 5.3320× → 0.2`，探索性 Conv 层 `9.7363× → 0.1`。

![Phase 3C T3 预注册决策矩阵（Verbatim v1_2）](../artifacts/phase3c/T3_analysis/fig5_t3_preregistered_decision_matrix.png)

### 4.2 三条竞争假说综合对比（`n_train_seeds = 2`，不宣称跨种子显著性或因果证明）
1. **H1（后期梯度/容量竞争）— 与观测相容但为中等量级，非 iter-0 的 `99.7×`**：iter 4000 上 `R_adam_precond = 5.22× / 5.44×`（Conv 原始 `9.55× / 9.93×`），与较小的瞬时重建项 `‖u_recon‖₂`（约 `B-D` 的 `1/5`）及双池一致的 W1 `recon_l1` 抬升（`+22.3% / +24.7%`）同时出现，与竞争假说相容，但不能由冻结快照单独确立因果；且 H1 对双种子高度对称，单独无法解释 `D'42` vs `D'43` 的闭环分岔。
2. **H2（训练重跑与跨种子方差）— 未被识别、无法排除**：`c310 clean_f0` 的相似转向侧漂失败在 `D'42`、`B43-D`、`B42-H1024` 间跨臂镜像出现；单次物理重复对照再次证实原生仿真非逐位确定。在 `n_train_seeds = 2` 与无同配置复跑基准下，H2 训练轨迹方差无法定量识别，也无法做出因果归因。
3. **H3（几何表征改善但未转化为稳定闭环控制增益）— 获得强描述性支持且与 H1 并存**：离线线性探针观测到 `D'` 在 Train-8 留出集（`-23.4% 至 -24.7%` 总体，`-6.3% 至 -9.2%` 边缘）与 8 折 LOCO（`-25.7% 至 -27.8%` 总体）上均能更准确地线性解码局部 `9×7` 高程几何，但闭环 `robust` Train-6 仍呈 `-1.56 / +7.47 pp` 分裂、`c621` 未达 `+12.5 pp`、且 `Unseen-4` 仍双种子落后于 `H1024`。“静态 1 步监督未直接约束多步足端落点动态鲁棒性”可作为待检验假说提出，而非已被本阶段证实的机制。

### 4.3 面向导师交付（规划输入：1 月 16 日训练截止 / 1 月 28 日最终交付）的最佳路径建议
**不自动启动任何新训练或 `seed=44`**（以下日期与预计工时/算力均为规划输入而非实测值）。基于 Phase 0–3C 累计 `83.85 GPU-h` 的可复查证据链，给出以下排序方案供外部总控与导师决策：

| 方案 | 规划预计 GPU / 工时 | 科研与交付价值评估 | 推荐度 |
|---|---:|---|:---:|
| **路线 1（推荐默认）：停止 I-R 调参，整合 Phase 0–3C 完整实证报告 + 可视化/视频演示包** | **`0 GPU-h`** *(假定复用归档素材或纯 CPU 渲染，预计 2–4 天)* | **最高性价比与学术诚实度**：直接闭环导师三项核心要求（诚实限定于 Stage 1 小规模 8 训 + 4 留出动作、`n_train_seeds=2`、Conv2d 深度栈）——（1）Stage 1 ACP 跟踪器在真实 MuJoCo/InstinctMJ 栈上的可复查搭建与因子化边界分析；（2）MBRL 训练改进（**RWIS `α=0.5`** 在 2 训练种子 × 2 模态 × 3 评估种子 `12/12` 单元全正）；（3）高程→深度替换的系统化对照、预注册 I-R 阴性结果及 Phase 3C 完整机制剖解（线性几何解码降误 `-23–25%` 与深度重建代价 `+22–25%` 并存，而物理/潜变量呈分布依赖且闭环增益未稳健闭合）。无新增训练风险，需核验既有视频/图表素材与 CPU 渲染工期。 | **主推荐** |
| **路线 2（可选轻量补强，须外部批准）：基础 Stage 1 ACP+RWIS+Depth 鲁棒性展示与边界分析（零模型改动）** | 规划约 `0.5–1.5 GPU-h`（1–2 天） | 在现有冻结 `B42/B43-H1024` 与 `B42/B43-D` 上补充少量可视化关键帧/视频及深度噪声-视角敏感性演示（不改架构、不训练新权重），丰富答辩演示素材。 | 可选增强 |
| **路线 3（不推荐，仅当导师坚持探索单权重复验且另行立项新预注册）：单一低权重匹配训练** | 规划约 `6.0–6.5 GPU-h`（1–2 天） | 须另行提交独立预注册与审批（反事实诊断参考值见 §4.1，本报告不作权重菜单推荐）；因 H3 显示几何大幅改善仍未闭合 `Unseen-4` 缺口且重跑方差未知，新增收益高度不确定。 | 不推荐 |

---

## 五、资源账本、Orca 多角色凭证与复现性清册

### 5.1 预算账本（[artifacts/phase3c/budget_ledger.json](../artifacts/phase3c/budget_ledger.json)，SHA-256 `7e8b505a…50bb84`）
- **13 条串行 GPU 记录**（5 采集池 `740.724546 s` + 8 检查点诊断 `1,083.103851 s`），无重叠区间，`active_run = null`，`sum_diff_s = 0.0`，`sum_check_passed = true`；Phase 3B 账本（`46cc43a5…40e4`）只读零修改。
- **Phase 3C 实验 GPU**：**`1,823.828397 秒`（`0.506619 卡时`）**；**项目累计实验 GPU**：**`301,864.718729 秒`（`83.851311 卡时`）**。
- **独立服务器租用挂钟（严格分列）**：自 `2027-01-02T13:13:16+08:00` 至末次账本写入计 **`7,576.523599 秒`（`2.104590 小时`）**，`hard_rental_cap_enforced = false`。
- **显存与监控**：13/13 条 `nvidia_smi_status = available`（`peak_smi_mib = 13,335–13,973 MiB`），同时记录设备级 `torch.cuda.mem_get_info`（`23,574 → 11,430–11,510 / 24,081 MiB`）与进程级分配器峰值（`torch_peak_reserved_mib = 6,592–7,210 MiB`, `allocated = 5,872–6,538 MiB`）。

### 5.2 Orca 原生多角色凭证（Run `run_a1409e9d19f1`）

| 阶段 / 任务 | 角色 | 配置模型与档位 | Task / Dispatch ID | 关键产出与结论 |
|---|---|---|---|---|
| T0-C 冻结锁与归档审计 | C | Antigravity `gemini-helium` `high` | `task_2545497953ee` / `ctx_f28b8eb88c05` | [frozen_lock_p3c.md](../artifacts/phase3c/T0_protocol/frozen_lock_p3c.md)（0 错） |
| T2-C-Forensics 失败解剖 | C | Antigravity `gemini-4-hydrogen` `high` | `task_f185d53af52d` / `ctx_65a770b93dad` | [failure_episode_forensics.md](../artifacts/phase3c/T2_probe_wm/failure_episode_forensics.md) |
| T0-B + Fix R2/R3 脚本与单测 | B | Claude Code `deepseek-v4.1-flash[1M]` *(终端启动命令与 TUI 实显 `max` / `auto`，`worker-show` 报 `effort=null`)* | `task_83aff4b6c41e`（首启 `ctx_3dea1d809eab` `fullAccessAsRoot` 失败释放 → `ctx_86ddfbac6eea` 成功），`task_b15d48139f2c` / `ctx_7fb91b65a11e`，`task_91de5eba215f` / `ctx_2b95327c4961` (`term_2ba9`) | 5 脚本 + 35 项 CPU 测试 PASS |
| T2-C-Probe-Prep 探针脚本 | C | Antigravity `gemini-helium` `high` | `task_491d810358cc` / `ctx_ff04b1521dab` | `run_p3c_ridge_probe.py` + 14 项 CPU 测试 PASS |
| T0-D R1 / R2 / R3 GPU 前预审 | D | Codex `gpt-6.3-astra` `medium` | `task_cde63ffb1ccb` / `ctx_f0197ca6871e`，`task_efdfaa5eb58c` / `ctx_763a4a3fb319`，`task_8e0b2fdc5a8b` / `ctx_7b7e3d6a9f05` | 闭环 1 P0 + 6 P1 + 2 P2 → **`GO_GPU`** |
| T1-T2-B-GPU 串行快照与诊断 | B | Claude Code `deepseek-v4.1-flash[1M]` *(同上 `term_2ba9`)* | `task_7da3a8ad1994` / `ctx_450c496ca11a` | 5 池 + 8 检查点全部 `max_abs_diff=0.0`，`0.5066 GPU-h` |
| T3-C 探针、裁决、5 图与清册 | C | Antigravity `gemini-helium` `high` | `task_bbc03cbd7802` / `ctx_fff77a954d10` | **`STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`** + 12 项测试 |
| **T4-Audit-D 独立工程与数据终审** | **D** | **Codex `gpt-6.3-astra` `medium`** | **`task_027964999663` / `ctx_34ff5ba5412d`** | **0 P0，确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`；5 P1 + 4 P2 已全数合入** ([t4_final_audit_d.md](../artifacts/phase3c/T4_review/t4_final_audit_d.md)) |
| **T4-Sci-E 独立科研与决策终审** | **E** | **Codex `gpt-6.3-astra` `medium`** *(原 `claude-opus-5-5` `ctx_bdb47f3450d1` 触限停机后依互备政策启用的全新独立会话)* | **`task_194531580386` / `ctx_f832607cd934`** | **0 P0，确认 `STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE` 获科学支持；6 P1 + 5 W 已全数合入** ([t4_scientific_review_e.md](../artifacts/phase3c/T4_review/t4_scientific_review_e.md)) |

### 5.3 复现命令与无自哈希清册
- 41 项无自哈希清册：[phase3c_artifact_manifest.json](../artifacts/phase3c/T3_analysis/phase3c_artifact_manifest.json)（SHA-256 `5c09118f12350cace12dac6208bb5d8024668ad9fa616bed1fe62aa1fac53fc1`，`self_excluded = true`，总计 `15,736,923 B`）。
- 完整纯文本源码备份见 [configs/phase3c/README.md](../configs/phase3c/README.md)（13 份纯文本脚本/单测/协议，与 `configs/phase3b/instinctmj_phase3b_ir.patch` 共享底层基线锁；不含权重、原始数据集或凭证）。
- **只读校验命令（不覆写已审归档产物）**：
  ```bash
  cd /root/gpufree-data/ACP
  # 校验全部冻结权重、历史基线锁与归档文件完整性（输出至隔离临时目录，不覆写 T0_protocol/frozen_lock_p3c.json）
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python \
    artifacts/phase3c/scripts/verify_frozen_lock_p3c.py --help
  ```
- **纯 CPU 产物重生成命令（须在隔离副本或指定独立输出目录 `--out-dir` 中运行，严禁直接覆写已审计归档目录 `artifacts/phase3c/`）**：
  ```bash
  cd /root/gpufree-data/ACP
  OUT=/tmp/p3c_repro_check && mkdir -p "$OUT"
  # 请先按各脚本 --help 指定独立输出路径，在隔离副本中复跑探针、失败解剖与 T3 裁决，避免覆盖已审计 JSON/CSV/PNG/清单：
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/analyze_p3c_forensics.py --help
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/run_p3c_ridge_probe.py --help
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python artifacts/phase3c/scripts/analyze_phase3c.py --help
  ```
