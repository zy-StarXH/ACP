# ACP Phase 3C 预注册机制诊断协议（零训练）

- **Phase**: `phase3c`（冻结检查点机制诊断与下一阶段决策；**严禁任何策略或世界模型参数更新/训练**）
- **Orca Run**: `run_a1409e9d19f1`
- **Coordinator (Role A)**: Gemini Neon High
- **Preregistered at**: `2027-01-02T13:18:00+08:00`（锁定于任何 Phase 3C GPU 快照采集或 T1/T2 诊断运行之前）
- **Archive Lock**:
  - `ACP` HEAD: `c78af130b1446966e5a1039edf7f65116cef4d03`（`configs/phase3b/` 代码级备份，叠加于 Phase 3B 报告提交 `4e575a577d56079e58ea4552421075d6f5235653` 之上；二者全部保留）
  - `InstinctMJ`: `bfe11a7e8c6200d67b936192b1fa52320a105326` + 既有审定 opt-in I-R 两文件 diff（`config.py` `0f2243fe…`, `runner.py` `9e7d635d…`，**Phase 3C 不修改 `InstinctMJ` 或 `mjlab` 源码**）
  - `mjlab`: `ffdc192d23aea45b60a5193e6dd0dad89f280f95`（干净只读）
  - 数据集：`unitree_g1_parkour_94201b8e`（`863` clips / `815` terrains，`metadata.yaml` SHA-256 `8397b2b1…`）
  - Conda 环境：仅复用 `/root/gpufree-data/ACP/.conda/acp`
  - 历史产物：`Phase 0–3B` 全部权重、日志、账本与报告严格只读零覆写；所有新产物严格隔离于 `artifacts/phase3c/` 与 `experiments/phase3c/`。

---

## 1. 科学范围、架构核实与数据可得性诚实披露

1. **科学边界**：当前证据仅覆盖 Stage 1 小规模 8 训练 + 4 未见动作（`n_train_seeds = 2`），不代表原 ACP 论文 863 动作复现或全深度 Planner。Phase 3B 的 `I-R (w=1.0)` 已按预注册 Gate G1 正式裁决为 `SAFETY_VETO_NO_GO`（Rank 3，`S_CF0_42 = -20.3125 pp`；反事实亦至多 Rank 6 `INCONCLUSIVE_STOP`），属阴性结果而非工程故障；Phase 3B T1 Check 4 的 `99.7×` 梯度比仅测自 iter-0 未训练网络（128 env，仅 seed 42 单批），仅作动机而非因果证明。严禁自动启动 `seed=44`、重跑 `w=1.0`、事后放宽阈值或在未见动作 `Unseen-4` 上调参选权。
2. **共享深度编码器架构核实（关键源码事实）**：
   - 经直接核查 `InstinctMJ/src/instinct_mj/tasks/acp/config/g1/rl_cfg.py` 与冻结 `model_4000.pt` 权重张量，`InstinctMJ` 中的共享深度编码器 `depth_enc` 为 **`AcpDepthEncoderConv2dCfg`**（前馈 2 层 Conv2d `[16, 32], k=3, s=2, p=1` + Linear `1280→128` + ELU + Linear `128→64` + `ParallelLayer` 末层精确 **`nn.ELU(1.0)`**），**不含 GRU/RNN 隐藏状态**（GRU 为相关工作 *Light-Loco-Parkour* 架构）。
   - 本栈的时序状态来源于 8 帧深度历史堆叠 `(8, 20, 30)`（`history_skip_frames=5`, `offsets=[35,30,25,20,15,10,5,0]` + `depth_delay ∈ {0, 1}`，见 2027-01-02 14:10 CST GPU 前勘误修订）、`a_prev`、`ep_step` 以及世界模型多步滚动状态 `(S_t, z_t)`。
   - 经核查 `InstinctMJ/src/instinct_mj/rl/acp/optim.py`，`depth_enc` 全部 8 个参数张量均由 `opt_wm.adam`（fused Adam, `betas=(0.9, 0.999)`, `eps=1e-8`）优化，无 Muon 参数；`wm.net` 的 2 个隐藏层权重（`net.3.weight`, `net.6.weight`）由 Muon 优化，其余 `wm`/`latent_dec`/`height_head` 参数由 Adam 优化。
3. **历史数据可得性诚实披露**：
   - 经核查 `InstinctMJ/src/instinct_mj/rl/acp/runner.py:1466`，训练期 replay buffer **未落盘保存**于 `acp_state_*.pt` 中；
   - 经核查归档 `artifacts/phase{2a,2b,3b}/.../capture.npz`，其仅保存仿真物理轨迹（`qpos, qvel, a_applied, a_prev_pre, xi_dyn_pre, f_pre, clip_id_pre, ref_link_pos, meas_link_pos, dones, bad`），**未保存渲染后的 `20×30` 深度图像帧序列与 `s1` 精确 `9×7` 高程扫描**；
   - 因此：
     - **已有归档 `capture.npz` + `per_episode.csv` + `s0_states.npz`** 将直接用于纯 CPU 的 T2 失败回合解剖（`c310`, `c62`, `c621`, `c812`）；
     - **T1 后期梯度诊断与 T2 冻结表征/WM 有效性诊断** 须在隔离命名空间 `experiments/phase3c/` 下，使用匹配的 1024-env 训练配置、**仅限 8 个训练动作（`Train-8: [636, 310, 621, 812, 45, 831, 846, 62]`，严禁任何未见动作 `[746, 674, 829, 852]`）**，运行极短的零更新冻结采集，将固定输入/状态/动作/深度栈/目标/掩码落盘为公共快照数据集；随后全部 8 个冻结检查点在**逐字节相同的公共落盘张量**上进行对照诊断。

---

## 2. 冻结检查点锁定清单（8 组 model + sidecar）

所有诊断严格针对以下 8 组冻结检查点（`T0-C` 独立重算全量字节数与 SHA-256，并在 T1/T2 执行前后再次校验 SHA-256 零变化）：
- Seed 42：`B42-D @ 2000`, `B42-D @ 4000`, `D'42 @ 2000`, `D'42 @ 4000`
- Seed 43：`B43-D @ 2000`, `B43-D @ 4000`, `D'43 @ 2000`, `D'43 @ 4000`
- 另保留 `B42-H1024 @ 4000`、`B43-H1024 @ 4000` 归档评估轨迹作为失败解剖只读参照。

---

## 3. 公共 Train-Only 冻结快照采集设计（对称分布 + 非确定性重复对照）

为避免“用各自 on-policy 轨迹对比导致状态分布混杂”与“单侧采集器分布偏移”，预注册如下对称公共快照方案：

1. **严格仅限 Train-8 动作**：`train_motion_ids = [636, 310, 621, 812, 45, 831, 846, 62]`，采用经 Role D 审定批准（`APPROVE_VERIFIED_LOSSLESS`）的 `--metadata-cache verified-lossless`（锁定 `metadata.yaml` 原始 SHA-256 `8397b2b1…000d` + 独立双解析规范化 JSON SHA-256 `9df59847…054b` + 每次调用 deepcopy，与 Phase 3B 训练等价，并保留 `--metadata-cache off` 回退），匹配 `1024` 环境训练配置（含真实 `ExactHeightScanner`、`depth_recon_clean=True`、`wm_window=8`、`wm_batch=1024`、`latent_windows=512`、`latent_recon_images=512`、`history_skip_frames=5`、`delayed_frame_ranges=(0,1)`）。全程**零参数/优化器/归一化器更新**（`eval()` 模式且禁用 `pol_norm` 更新、禁用 `wm.in_norm` 更新、禁用 `wm.update_z_stats()`，加载后即时核验所有模块/buffer/优化器/精确 `xi_mean`/`xi_scale` 与磁盘冻结锁一致）。
2. **4 个对称采集池（每种子 2 池，消除采集策略偏移）**：
   - Seed 42 公共池：
     - `pool_s42_from_B`：加载冻结 `B42-D @ 4000`（`seed=4201`），执行 `collect(warmup_steps)` 填满回放缓冲后，用固定采样种子 `batch_seeds = [1001, 1002, 1003, 1004]` 抽取 **4 组完整 `k=8` 匹配窗口批**（每批 `B=1024`, `Bz=512`, `Br=512`）。
     - `pool_s42_from_Dp`：加载冻结 `D'42 @ 4000`（`seed=4202`），同流程用固定采样种子 `batch_seeds = [1001, 1002, 1003, 1004]` 抽取 **4 组完整 `k=8` 匹配窗口批**。
   - Seed 43 公共池：
     - `pool_s43_from_B`：加载冻结 `B43-D @ 4000`（`seed=4301`），同上抽取 **4 组完整 `k=8` 匹配窗口批**。
     - `pool_s43_from_Dp`：加载冻结 `D'43 @ 4000`（`seed=4302`），同上抽取 **4 组完整 `k=8` 匹配窗口批**。
   - **成对评估原则**：
     - `B42-D @ 2000/4000` 与 `D'42 @ 2000/4000` 全部在**完全相同的 8 组落盘批**（4 组 `from_B` + 4 组 `from_Dp`）上评估；
     - `B43-D @ 2000/4000` 与 `D'43 @ 2000/4000` 全部在**完全相同的 8 组落盘批**（4 组 `from_B` + 4 组 `from_Dp`）上评估；
     - 所有指标均同时分列报告 `from_B`、`from_Dp` 与合并 `pooled` 结果，确保结论不依赖采集分布。
3. **落盘张量字段（逐批保存，支持 T1/T2 复现）**：
   - `s (1024,8,59)`, `s1 (1024,8,59)`, `a (1024,8,23)`, `a_prev (1024,8,23)`, `xi_dyn (1024,8,24)`（原始未归一化动力学上下文，各检查点评估时应用自身冻结 `xi_mean/xi_scale`）, `contact (1024,8,9)`, `mask (1024,8)`；
   - `depth0 (1024,8,20,30) uint8`, `depth1 (512,8,8,20,30) uint8`, `recon_in (512,8,20,30) uint8`, `recon_tgt (512,8,20,30) uint8`（按 `uint8` 精确保存以控制磁盘占用，反量化为 `float32 / 255.0` 与 `vision.py::dequantize_depth` 完全一致）；
   - `aux_height_tgt (512,63) float32`（决策对齐 pre-reset `s1` 的无噪 `ExactHeightScanner` `9×7` `tracker_scan(scan(bp1, bR1))`）；
   - 配套元数据：`clip_id (512,)`, `terrain_id (512,)`, `env_id (512,)`, `ep_step (512,)`, `episode_uid (512,)`（用于严格 episode-disjoint 划分）, `depth_delay (512,)`, `done_at_s1 (512,)`；
   - **独立离线线性探针快照数据集（每种子每池额外抽取 1 组无重复样本集，或从全部 4 批 `recon_in` 去重 `(env_id, age)` 对齐样本）**：确保每个 Train-8 动作均覆盖充分的独立回合与时间步，并记录 `episode_uid`（每次 `done` 递增的 `(collector_arm, env_id, local_ep_idx)` 全局唯一标识），严格杜绝同一回合的相邻帧跨 train/test 泄漏。
4. **物理非确定性重复对照（Repeat Control）**：
   - 单独对 `B42-D @ 4000` 以完全相同种子 `seed=4201` 再跑一次 `pool_s42_from_B_rep2`，比较两次采集的 `s`、`depth_frame`、`aux_height_tgt` 与窗口分布差异（如最大绝对差、首次分叉步、汇总统计差），**诚实量化原生 MuJoCo/Warp 物理非确定性，绝不宣称原生仿真逐位一致**；而全部 T1/T2 跨模型对比严格基于**同一份已落盘快照**（0 采集分叉）。

---

## 4. T1 冻结后期梯度诊断规范（零权重/优化器更新）

针对全部 8 个冻结检查点（`B42-D/B43-D/D'42/D'43 × {2000, 4000}`），在各自对应的 8 组固定匹配批上执行纯前向/反向（严禁 `opt_wm.step()`）：

1. **不变量校验**：
   - 执行前后校验磁盘 `model_*.pt` 与 `acp_state_*.pt` SHA-256 逐位不变；
   - 执行前后校验内存中全部参数张量、全部 buffer（`pol_norm`, `wm.in_norm`, `wm.out_norm`, `wm.z_mean/z_std/dz_std`）及 `opt_wm` 状态张量逐位相等（`max_abs_diff == 0.0`）；
   - 验证推理契约：`actor.0.weight.shape == (512, 469)`、`act_inference` 对 `height_head` 调用次数严格为 `0`、全部输出有限（`0` NaN/Inf）。
2. **输入、目标与归一化严格对齐**：
   - 使用实际 `r.encode_depth(x, amp=True)`（含真实 `nn.ELU(1.0)`）与每个检查点自身的冻结 `pol_norm`（`eval()` 模式）及冻结 `xi_mean/xi_scale`；
   - 禁用 `r.wm.update_z_stats()`，使用检查点自身冻结的 `z_mean/z_std/dz_std`；
   - 使用完全一致的决策对齐 pre-reset `s1` 目标 `aux_height_tgt`，`SmoothL1(beta=0.1)` 作用于 `(pred_h - h) / 0.25`。
3. **分项梯度测量（严禁给 `B-D` 编造虚拟辅助头）**：
   - **`B-D`（无辅助头）**：仅测量原始 WM 各项损失（`wm_dynamics_loss`, `contact_bce`, `latent_loss`, `recon_l1`）、`depth_enc` 上 `g_recon` 范数（分总范数 / Conv 层 / MLP Head 层）、验证 `g_depth_enc(wm_dynamics) == 0` 与 `g_depth_enc(latent_loss) == 0`、`wm` 参数上各项梯度范数、全局 `wm_params` 裁剪前范数 `||g_total||` 与裁剪系数 `min(1, 1/||g_total||)`，以及基于其真实保存 `opt_wm.adam` 二阶矩 `v_t`（`step=20000/40000`）的 Adam 预条件步长范数。
   - **`D'`（使用其真实已训练 `height_head`）**：除上述全部 `B-D` 指标外，额外分别计算 `depth_enc` 上的 `g_recon` 与 `g_aux`（同时记录未加权与 `w=1.0` 贡献，此处数值相等），报告：
     - 原始单向梯度范数 `||g_recon||_2`, `||g_aux||_2`（总计及 Conv / MLP 分层）及比值 `R_raw = ||g_aux||_2 / ||g_recon||_2`；
     - 余弦相似度 `cos(g_aux, g_recon)`（含符号分布与分位数）；
     - 裁剪上下文：`||g_total_wm_params||_2`（含与不含 aux）、全局裁剪系数 `c_clip = min(1, 1/||g_total||)`；
     - **分离单向原始梯度与真实 Adam 更新**：利用该检查点 `acp_state_*.pt` 中真实保存的 `opt_wm.adam` `exp_avg_sq (v_t)`、`exp_avg (m_t)` 与 `step (t)`（`beta1=0.9, beta2=0.999, eps=1e-8`），在**不修改优化器**前提下离线计算：
       1. 瞬时二阶矩预条件有效梯度：`u_recon = (c_clip * g_recon) / (sqrt(v_hat) + eps)`、`u_aux = (c_clip * g_aux) / (sqrt(v_hat) + eps)`，报告 `R_adam_precond = ||u_aux||_2 / ||u_recon||_2` 与 `cos(u_aux, u_recon)`；
       2. 含真实动量 `m_t` 的无更新仿真单步增量 `Δθ(recon_only)` vs `Δθ(aux_only)` vs `Δθ(combined)` 及方向夹角 `cos(Δθ_combined, Δθ_recon_only)` / `cos(Δθ_combined, Δθ_aux_only)`；
     - 跨 8 批与分采集池汇总：中位数、IQR、min/max、p10/p25/p50/p75/p90 分位数及正负号计数。明确判断“后期梯度主导/竞争是否在两个训练种子上同时持续存在”。

---

## 5. T2 冻结表征、WM 有效性及失败回合解剖规范

### 5.1 公共低容量线性/岭回归几何探针（纯 CPU 离线拟合，零策略/WM 更新）
- **成对特征提取**：在 T1/T2 GPU 冻结前向阶段，对全部 8 个检查点在各自种子对应的 8 组公共批上（共 `8 × 512 = 4,096` 样本；按 `(pool_name, episode_uid, ep_step)` 精确去重后再对齐，确保 `B-D` 与 `D'` 拥有**完全一致的样本索引集与样本数**，且每个 `(pool_name, clip_id)` 分层具备非空 `fit` 与 `heldout` 回合及满足内层 5 折交叉验证的独立回合覆盖；若覆盖不足则停机披露）提取冻结 `z_recon (N, 64)`（精确 `nn.ELU(1.0)`、各自冻结 `pol_norm`）与对应 `aux_height_tgt (N, 63)` 及 `clip_id / terrain_id / episode_uid`。
- **严格无泄漏划分（仅 Train-8，零接触 Unseen-4）**：
  - **主划分（Stratified Episode-Disjoint Split）**：由 `run_p3c_ridge_probe.py` 作为规范划分（采集脚本中的覆盖检查仅作可行性验证）：在每个 `(pool_name, clip_id)` 分层内，按 `sha256("p3c_split_v1|{pool_name}|{clip_id}|{uid}")` 排序后固定前 `round(0.7 * n_eps)` 回合为 `fit` 集、余下回合为 `heldout` 集（确保同一回合绝不跨越 `fit`/`heldout`，且全部 8 个训练动作在 `fit` 与 `heldout` 中均非空）；
  - **次要划分（Leave-One-Clip-Out / Terrain-Disjoint CV）**：在 8 个训练动作/地形间做 8 折留一动作/地形交叉验证，检验跨地形线性几何解码泛化能力；
  - **统一正则化选择规则**：闭式 Ridge 回归 `α ∈ {1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0}`，在 **`fit` 集内部**按 `episode_uid` 分组 5 折交叉验证选择最小验证 MSE 的 `α*`（各检查点使用完全相同的搜索网格与选参规则，不窥视 `heldout` 集），先标准化 `z`（仅用 `fit` 集均值/标准差），预测归一化目标 `h / 0.25` 并同步换算回物理米单位 `m`。
- **统一基线与输出指标**：
  - 常数零基线（`pred = 0`）与 `fit` 集均值基线（`pred = mean(h_fit)`）；
  - 同步并列报告 `D'` 自身已训练非线性 `height_head(z_recon)` 的 MAE（明确标注为非线性已训练头，不与公共线性探针混淆）；
  - 报告总体 MAE（`m` 与归一化单位）、平坦格 MAE（`flat`，梯度阈值 `< 0.05 m`）、边缘格 MAE（`edge`，`≥ 0.05 m`，沿用 Phase 3B y-major `[7,9]` 定义）、R²，分别列出 `fit` 与 `heldout` 集、按采集池（`from_B` / `from_Dp` / `pooled`）及 **8 个训练动作逐动作表**。

### 5.2 世界模型 `k=1..8` 有效性对照（相同控制序列与有效掩码）
在完全相同的落盘匹配窗口 `(s, a, a_prev, xi_dyn, s1, contact, mask, depth0, depth1, recon_in, recon_tgt)` 上，冻结运行 `B-D` 与 `D'`（2000 & 4000）：
- **严格区分 1 步（`k=1`）与多步开环滚动（`k=1..8`）**；
- **跨模型可比物理指标（严禁跨模型直接比较不同潜在空间坐标 `||z_B - z_D'||`）**：
  1. 深度重建误差：`recon_l1`（归一化 `[0,1]` 深度空间）；
  2. 物理状态预测误差（`k=1` 单步与 `k=1..8` 逐阶及均值）：`pelvis_pos_l2 (m)`、`pelvis_rot_err (rad)`、`lin_vel_l2 (m/s)`、`ang_vel_l2 (rad/s)`、`joint_q_mae (rad)`、`joint_qd_mae (rad/s)`，以及精确 runner 加权 `wm_dynamics_loss` 与末步 `e_last`；
  3. 接触预测误差（`k=1` 与 `k=1..8`）：`contact_bce`、Brier 分数、F1/准确率；
  4. **模型内自洽归一化潜变量滚动误差** `lz(k) = ||Z_hat(k) - z_tgt(k)||^2 / z_scale`（明确标注为**模型内自身方差归一化相对预测误差，不做跨模型潜坐标距离比较**，并列报告 `z_scale` 与 `z_dispersion`）。

### 5.3 归档失败回合解剖（纯 CPU，0 GPU，使用 Phase 2A/2B/3B 既有 `capture.npz`）
- 聚焦 `c310` 与 `c62` 的 `clean_f0 es42` 失败回合（重点剖析 `D'42` `c310` `0/32` vs `B42-D` `32/32`，以及镜像 `D'43` `32/32` vs `B43-D` `0/32`；`c62` `20/32` vs `27/32`），并同步核查 `c621` 与 `c812` 在 `robust` 与 `clean` 下的成对初态与轨迹表现；
- 核验同条件 `s0_states.npz` 逐字节一致，逐帧比较相位进度（`frame_local / num_frames`）、首次偏离帧、躯干与足端跟踪误差、以及终止类型与时机分布；
- 严守无控制不做因果归因原则；`Unseen-4` 仅作 Phase 3B 已冻结上下文引用，不新增未见动作运行或开发调参。

---

## 6. 预注册机制判据与下一步决策树（在观测 T1/T2 结果前锁定）

对比三条竞争假说：**H1（后期梯度/容量竞争）**、**H2（训练轨迹/重跑方差）**、**H3（几何表征改善但动力学/控制未受益或受损）**。

### 决策分支 A：`PROPOSE_SINGLE_LOWER_WEIGHT_CANDIDATE`（仅当以下 4 项在**双训练种子 `42` & `43`** 上**同时**成立时方允许提出；2027-01-02 14:10 CST GPU 前零自由度锁定）
1. **持续后期梯度主导（T1）**：在 iter `2000` 与 iter `4000` 两个节点、双种子 `D'42` & `D'43` 的等权合并 8 组公共批（`pooled = 4 from_B + 4 from_Dp`）上，中位原始梯度比均满足 `R_raw = ||g_aux(w=1)|| / ||g_recon|| >= 5.0` 且中位 Adam 预条件有效步比 `R_adam_precond >= 2.0`（且在 `from_B` 与 `from_Dp` 两采集池中各自中位比均 `>= 2.0` 无跨池反转）。
2. **成对输入下 WM 退化（T2-WM，零自由度同终点判定）**：在 iter `4000` 等权合并 8 组公共配对批上，**双种子须在同一个预定义物理终点上同时恶化**（相对同种子 `B-D`，正值表示 `D'` 误差更高）：
   - 终点 W1：`mean(recon_l1)` 相对变化 `(D' - B) / B >= +5.0%`（双种子同时成立），**或者**
   - 终点 W2：`mean(wm_dynamics_loss)` 相对变化 `(D' - B) / B >= +3.0%`（双种子同时成立），**或者**
   - 终点 W3：`mean(contact_bce)` 相对变化 `(D' - B) / B >= +3.0%`（双种子同时成立）；
   - 且所触发的同一终点在 `from_B` 与 `from_Dp` 两个采集池上方向一致（均 `> 0`，无跨池反转）。
3. **有效几何解码增益留存（T2-Probe，零自由度基线与跨池约束）**：在 iter `4000` 去重配对数据的 `stratified_episode_disjoint_70_30` `heldout` 集（`pooled`）上，双种子均同时满足：
   - `D'` 公共线性/岭回归探针相对同种子 `B-D` 公共探针，**边缘格（edge）MAE** 相对降低 `>= 5.0%`（`(D' - B) / B <= -5.0%`）且 **总体（overall）MAE** 相对降低 `>= 5.0%`；
   - `D'` 公共探针同时优于 `const_zero` 与 `fit_mean` 两个基线至少 `5.0%`（总体与边缘格均成立）；
   - 无跨池反转：`D'` 在 `from_B` 与 `from_Dp` 两池各自的 `heldout` 集上，总体与边缘格 MAE 均低于 `B-D`（`D' < B`）。
4. **固定单一候选权重推导规则与边界条款（零扫描、零未见调参）**：
   - 由 iter `4000` 双种子 `pooled` 中位原始梯度比几何均值 `R_geo = sqrt(med(R_raw_4000_s42) * med(R_raw_4000_s43))` 推导使后期 `aux/recon` 量级回到 `~1×` 的单一固定权重 `w_raw = 1.0 / R_geo`，按对数距离最近邻吸附至清洁网格 `{0.01, 0.02, 0.05, 0.1, 0.2}`（若对数距离严格相等，取较小权重以更保守）；同时对照 `R_adam_precond` 披露差异；
   - **缺失/非有限/零分母规则**：任一必选终点缺失、非有限或基线分母 `<= 1e-12`，直接否决分支 A、进入分支 B 并诚实披露；
   - **认识论边界**：H1 与 H3 可以并存；`n_train_seeds = 2` 与单次物理重复对照无法识别 H2 训练重跑方差或确立因果；分支 A 仅为待外部总控另行审批的下一阶段单权重提案，**绝不在 Phase 3C 自动训练**（沿用同等匹配协议、安全守卫与 G1 门禁，预估 GPU 预算约 `6.0–6.5 GPU-h`）。

### 7.1 GPU 监控回退披露（2027-01-02 14:01 CST 运维异常）
- 2027-01-02 14:01 CST 起宿主机 `/usr/bin/nvidia-smi` 因缺少 `/usr/local/lib/nvidia-gpu-health/nvsmi_wrapper.py` 报错，但 `/dev/nvidia1` 与 PyTorch CUDA 运行时健康（`NVIDIA GeForce RTX 4090`, `23,574 / 24,081 MiB` 空闲）。严格禁止修改或绕过宿主机健康包装脚本；Phase 3C 脚本在 `nvidia-smi` 持续失败时停止轮询，诚实记录 `nvidia_smi_status="unavailable"` 与 `peak_smi_mib=null`，并采用受支持的 `torch.cuda.mem_get_info`（设备级起止空余/总显存）与 `torch.cuda.max_memory_allocated / max_memory_reserved`（进程级峰值）分开记账。

### 决策分支 B：`STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE`（若上述任一条件未在双种子同时成立，或证据指向 H2/H3 不可调和）
- 诚实判定当前证据**不支持**继续在 I-R 权重上投入新训练 GPU（机制证据不充分、跨种子不持续、或几何未改善/动力学无梯度竞争可解路径）；
- 停止 I-R 调参线，向导师与外部总控提交面向 1 月 16 日训练截止与 1 月 28 日最终交付的最高价值路径方案（对比：1. 零新增训练直接沉淀 Phase 0–3C 完整实证报告与可视化演示包；2. 有限算力下针对基础 Stage 1 ACP+RWIS+Depth 鲁棒性/演示/可解释性补强），附明确时间、GPU 成本与学术价值评估。

---

## 7. 资源、账本与质量门禁

- **GPU 预算规划**：预计 T1/T2 冻结快照采集 + 8 检查点诊断合计约 `0.20–0.45 GPU-h`（单卡串行，严格单进程占用 GPU，记录于独立账本 `artifacts/phase3c/budget_ledger.json`，区分实验 GPU 与服务器租用挂钟，Phase 3B 账本只读不动）。
- **独立审查**：
  - T0 协议与诊断脚本须在 GPU 启动前通过 **Role D（Codex `gpt-6.3-astra` `medium`）** 独立预审；
  - 最终全部数据、复现脚本、报告与决策须通过 **Role D（工程与数据终审）** 与 **Role E（Antigravity `claude-opus-5-5` `medium` 科研终审，额度耗尽时与全新独立 Codex 会话互备）** 独立双审。
