# ACP Phase 2B 报告：鲁棒性成因因子化诊断、Seed-43 Matched-1024 跨种子完整 2×2 复验与下一阶段路线决策

**截至 2027-01-01，Phase 2B（Orca Run `run_6ce275a4cc59`，基线提交 `d3cb8fb`，`InstinctMJ` 干净 @ `bfe11a7`，`mjlab` 干净 @ `ffdc192`，Phase 0–2A 只读零修改）已完成全部 T0 协议锁定与探针二轮恢复、T1 冻结 `seed=42` 因子化 clean 消融与 `eval_seed=43` 复评/活体配对 `z` 诊断/T1-e 同分布探针、T2 全新 `seed=43` Matched-1024 完整 4 臂（`A43-H1024 / B43-H1024 / A43-D / B43-D` × 4000 轮 + `eval_2000` + `eval_4000` `robust s42` / `clean_f0 s42` / `robust s43` + M1/M2）、T3 预注册统计分析与 6 张 200 DPI 图表及 8 段含 `20×30` 真实深度画中画 F0 对比视频，并已通过独立双审：`T4-Review-D`（[t4_final_audit.md](../artifacts/phase2b/T4_review/t4_final_audit.md)，Codex `gpt-6.3-astra` `medium`，`task_732daf5a833a` / `ctx_1b96ec9501de`，**`PASS_WITH_NOTES`**，0 P0）与 `T4-Sci-E`（[t4_scientific_review.md](../artifacts/phase2b/T4_review/t4_scientific_review.md)，Antigravity `claude-opus-5-5` `medium`，`task_324258cd5d81` / `ctx_f254d3b8295b`，归档 **`REVISE_REPORT → GO`**、Phase 3 **`GO_WITH_GUARDRAILS`**）；全部 D/E P0/P1/P2/W 修订均已吸纳入本终稿（无需重跑任何实验）。本阶段实验 GPU 实耗 `57,795.75 秒`（`16.0544 卡时`，69 条运行记录 `diff=0.00 s`，`active_run=null`），项目累计实验 GPU `250,449.64 秒`（`69.5693 卡时`）；Phase 2B 服务器租用挂钟自 `2026-12-31 15:12:00+08:00` 至最后一次 GPU 任务结束（`2027-01-01 08:28:37+08:00`）计 `62,197.86 秒`（`17.2772 小时`，与实验 GPU 严格分列；用户已取消租用硬上限，无续费/关机操作）。GPU 空闲（`116 MiB`, `0%`），交外部总控推送与决策下一阶段。**

> **核心结论（诚实科研口径；深度输入仅限跟踪器 Actor，Critic/WM/Planner 保留特权高程与 Stage 1 参考接触目标；`depth_enc` 仅收去噪重构监督；不声称纯传感器因果、全深度策略、完整 ACP 复现或跨种子统计显著）**：
> 1. **鲁棒性成因因子化诊断（T1-a / T1-b，冻结 `seed=42` 权重，`12×32=384` 回合，`eval_seed=42`）**：
>    - **高程臂 `clean_f0` 对照（T1-a）**：`B42-H1024` Train-8 `clean_f0 − robust = +5.47 pp`（`32.81% → 38.28%`，固定权重 95% CI `[+0.78, +10.16] pp`；`A42-H1024` `+1.17 pp`），低于 `14.0 pp` 阈值，即在 `seed=42` 上 `clean_f0` 缺口呈深度倾向（但 `seed=43` 下格局反转，`B43-H1024` 跃升 `+27.73 pp` 至 `58.98%` 而 `B43-D` 仅 `+8.59 pp`，T1-a 前提本身未跨种子复现）。
>    - **因子化 2×2 消融（T1-b，Group S 与 Group P 严格互斥完备）**：在冻结 `seed=42` 权重的**评估期**，证伪“评估期传感器/观测噪声是 `B42-D` `robust → clean_f0` 缺口主因”的假说：`B42-D` 关闭全部 Group S（`sensor_only_clean`，保留物理/执行器/重置 DR 与评估动作噪声 `0.1`）仅恢复 `+1.17 pp`（`27.73% → 28.91%`，占比 **`5.45%`**，95% CI `[-23.41%, +29.03%]`，上界仍远低于 `50%`；Train-6 `3.85%`）；关闭全部 Group P（`physics_only_clean`，**5 级 D435i 噪声与 1 步深度延迟仍开启**）恢复 **`+16.02 pp`**（`27.73% → 43.75%`，占比 **`74.55%`**，95% CI `[+57.69%, +91.80%]`），交互项 `+4.30 pp`（`20.00%`）。**跨栈差中差**：`B42-D − B42-H1024` 在 `robust` 为 `-5.08 pp`、`sensor_only_clean` 扩至 `-7.81 pp`（去传感器噪声对高程帮助大于深度），而在 **`physics_only_clean` 下深度−高程差距消失（`43.75%` vs `43.36%`，`+0.39 pp`）**；深度特有超额缺口 `+16.02 pp` 分解为传感器 `-2.73 pp` + 物理 `+5.47 pp` + 交互 `+13.28 pp`。**预注册编码器干预门禁明确 FAIL**（`5.45% < 50%` 且低于高程 `-65.97 pp`）。**关键机制保留**：（a）本实验仅检验冻结 `seed=42` 检查点的评估期开关，不检验训练期噪声作用，亦尚未在 `seed=43` 验证份额；（b）**Group P 对两模态并非感知中性**——重置位姿（roll/pitch `±0.1 rad`, yaw `±0.2 rad`）/速度扰动与评估动作噪声 `0.1` 会直接改变机身固连相机视角，而重力对齐高程扫描受机身姿态影响较小，因此“关 Group P 即消除差距”同时兼容“动力学/执行器敏感”与“扰动位姿下的前视感知表征不足”，必须先拆分 Group P 子因子方可定因。
> 2. **评估种子稳定性、活体配对 `z`、Pass-2 恢复与 T1-e 探针（T1-c / T1-d / T0 / T1-e）**：
>    - **评估种子变异（T1-c，冻结 `seed=42` 权重，`eval_seed=42` vs `43`；`eval_seed ≠ train_seed`）**：Unseen-4 2×2 交互从 `-17.97 pp`（`es42`）收窄至 `-7.81 pp`（`es43`；深度侧 RWIS 未见差从 `-7.81 pp` 缩至 `-1.56 pp`，仅差 2 回合），**绝对变动 `10.16 pp > 8.0 pp`**。按二项近似单次未见交互评估 SE 约 `5 pp`，`10.16 pp` 约 `1.4` 个差值 SE，完全可由抽样变异解释（但不能排除训练种子方差）。
>    - **活体相机精确配对 `‖z(noisy) − z(clean)‖₂ / ‖z_std_wm‖₂`（T1-d，`n = 2,710` 同状态帧，采自 `B42-D` robust 轨迹）**：`B42-D` 为 **`0.3239`**（纯 5 级噪声 `noisy_d0`）/ **`0.3405`**（含 1 步延迟 `noisy_delayed`；纯 1 步延迟 `0.0874`），`A42-D` 在同批帧上为 `0.3119 / 0.3284`（两臂余弦相似度合跨 `0.9855–0.9875`）。`B42-D` dim 41 的 `|Δz_41| / wm_z_std_41` 均值达 **`48.15×`**（`noisy_d0`）/ **`49.27×`**（`noisy_delayed`），系 **WM 归一化缓存**（`wm_z_std = 0.01743` vs 经验 `1.91464`，约 `110×` 失配）所致；按 Actor 实际消费的经验尺度归一仅 `0.44`，故主要关乎 WM 想象输入而非部署 Actor 抗噪性。同时 `0.32` 尚缺任务相关参照尺度（如同态障碍 `±6 cm` 的 `Δz`）。
>    - **T0 Pass-2 恢复与 T1-e 16 回合/动作同分布探针**：Pass-2 独立补齐 `+6 cm`（`s0` 抬升中位 `hit_z` 误差 `5.34e-7 m`，0 未完成；注意单射线跨态最大跳变 `5.829 m`，中位误差不认证每条射线），排除“邻格可见性”作为主解释，并将 Flat-5 `dz=0` U 型凹陷（`30.0%` vs `37.5–57.5%`）定位到 `sign(dz)` 对应的 `s0` 初态等价类（但地形编辑如何耦合至未改地形动作的 `s0` 尚未定因，且 Elev-7 同样受 `s0` 分类混杂，不能据此断言策略忽视障碍高度）。T1-e **Suite A（`B42-D` 同动作同分布深度交换，FIDELITY PASS）**跨回合交换仅降 `-3.91 pp`（`-5/128` 回合，SE `≈ 5 pp`，与 0 不可区分；`+15` 步滞后 `-0.78 pp`），虽伴随 `‖Δa‖₂ = 0.605`，因基线 Elev-7 仅 `4.46%` 实际主要测得 Flat-5，与 Phase 2A OOD 置白归零（`-18.75 pp`）由 `pol_norm` 外推驱动的假说**一致（未证明）**；**Suite C（`B42-H1024` 碰撞不变纯视觉偏移 Design A，FIDELITY PASS）**验证高程臂 `s0` 逐位一致（`0.0`）且 Elev-7 动作响应 `0.089` vs Flat-5 `0.000`；**Suite B（`B42-D` Design B 相机纯视觉偏移）未通过保真断言（`FIDELITY_FAILED`：`846/852` `s0` 偏移、`height_scanner` 跳变 `5.84 m` 与 Flat-5 `s0_action = 0.545`），严格排除出因果感知结论**。目前**尚无经认证的深度纯视觉感知探针**。
> 3. **Seed-43 全新 4 臂 Matched-1024 前瞻性复验（T2 / T3，`eval_4000`, `12×32`, `eval_seed=42` 主终点，`robust` 与 `clean_f0`、`es42` 与 `es43` 严格分列）**：
>    - **宏观 `robust` 主结果（`seed=43` 前瞻，`es42`）**：`A43-H1024` Train-8 `P1=0.4874 / P2=26.17% / strict=25.78%`（Unseen-4 `0.4503 / 7.03%`）；`B43-H1024` `0.5141 / 31.25% / 28.12%`（Unseen-4 `0.4218 / 7.03%`）；`A43-D` `0.4392 / 20.70% / 20.31%`（Unseen-4 `0.3682 / 3.12%`）；`B43-D` `0.4816 / 23.83% / 22.66%`（Unseen-4 `0.3985 / 1.56%`）。
>    - **深度相对高程差距与 NI 判定**：在预注册主终点（`robust es42`）上，B 臂（`α=0.5`）NI 在两种子与全 8 / 6 动作口径下均 **FAIL**（`seed=43`: Train-8 `-7.42 pp` `[-13.28, -1.56]`、Train-6 `-11.46 pp` `[-19.27, -4.17]`、最差有效动作 `c62 = -31.25 pp`；双种子未加权均值 Train-8 `-6.25 pp`、Train-6 `-8.59 pp`、最差 `c621 = -25.00 pp`）；A 臂 CI 口径亦双种子 FAIL（`A43` Train-8 点估计 `-5.47 pp` 过线但 CI 败，Train-6 双败）。但次评估种子 `es43` 上 B 臂 Train-8 `D − H` 点估计收窄至 `-0.78 pp`（`s42`）/ `-2.74 pp`（`s43`），表明 B 臂缺口幅值对评估抽样敏感；稳健表述为：**深度栈在 2 训练种子 × 2 RWIS × 2 评估种子全部 8/8 单元中均落后于高程栈（`-0.78` 至 `-8.99 pp`，方向一致，`n=2` 仅描述性），主终点 NI 未通过**；跨沟 `621` 在全部 4 个独立训练配对（共享 `es42`）中一致落后 `-18.75` 至 `-28.13 pp`（`clean_f0` 下 8/8 检查点均为 `100%`）。地板约束：在 **`es42` `robust` 与 `clean_f0`** 下，实证全零动作 `{45, 831, 829, 852}`（含预注册描述性动作 `45/829/852` 与排除动作 `831`）全为 `0/32`（`B43-D robust es43` 下 `c45` 有 `1/32` 非严格成功）；M1 `831@f65` 全员 `0/32`（中位失败帧 `f45.5–f50.0`，最大 `f50`；计入 T1-c `B42-H1024 es43` 最大 `f51`）。
>    - **RWIS 训练集方向一致（未预注册该项复现门槛）**：在 `robust` 下，RWIS（`α=0.5`）在全部 8/8 种子×输入栈×评估种子单元中均提高 Train-8 P2（深度 `+3.13`～`+8.99 pp`，均值 `+6.9 pp`；高程 `+0.78`～`+6.25 pp`，均值 `+3.8 pp`；单种子近似 SE 约 `±7 pp`；`clean_f0` 下 `s43` 深度增益仅 `+1.95 pp`）。
>    - **Unseen-4 负向交互 `NOT_REPLICATED`（含地板低功效保留）与决策**：`seed=43` `robust`（`es42`）Unseen-4 交互 `-1.56 pp`（CI `[-8.59, +5.47]`），`D-RWIS = -1.56 pp`（Unseen-4 P1 反升 `+0.0303`）；`es43` 次终点交互 `0.00 pp`；`clean_f0` 下 `D-RWIS = -1.56 pp`（`-14.84 pp` 交互系高程侧 `+13.28 pp` 驱动）。按预注册门槛（`交互 ≤ -6.0 pp` 且 `D-RWIS ≤ -3.0 pp`）均判 **`NOT_REPLICATED`**。**重要统计功效说明**：`seed=43` `robust` 下 `A43-D` 未见仅 `4/128`（`3.125%`）、`B43-D` `2/128`，有效动作仅 `746/674`，`D-RWIS ≤ -3.0 pp` 仅当 `B43-D = 0/128` 才可触发；且 2×2 交互在 6/6 种子×条件单元中均 `≤ 0`（主因高程 RWIS 未见增益未迁移至深度）。因此 `NOT_REPLICATED` **不构成“RWIS 对深度泛化无害”的证明**；按预注册矩阵**保留 `RWIS α=0.5` 作为 Stage 1 共享默认配置**的工程/实验决策成立（决策上关闭、科学上未决）。

---

## 一、核心研究问题与 Phase 2B 预注册结论总览

Phase 2B 围绕导师最终目标（2027-01-28 前交付诚实、可辩护的第三方部分 ACP Stage 1 复现 + MBRL 改进 + 深度替代高程输入研究，不夸大完整 ACP 复现）聚焦三大科学问题，所有门禁与判据在任何 GPU 运行前锁定于 [preregistered_protocol.md](../artifacts/phase2b/T0_protocol/preregistered_protocol.md) 与 [preregistered_protocol.json](../artifacts/phase2b/T0_protocol/preregistered_protocol.json)：

| 研究问题 | 预注册检验规则 | Phase 2B 实测结果（严格区分事后 vs 前瞻） | 判定与边界 |
|---|---|---|---|
| **Q1：哪些扰动解释深度 `clean_f0 − robust`（`+21.48 pp`）增益？** | T1-a: `B42-H1024 clean_f0 − robust ≥ 14 pp`；T1-b: `B42-D` `sensor_only_clean` 恢复占比 `≥ 50%` 且领先 `B42-H1024 ≥ +5 pp` | T1-a 未触发（`+5.47 < 14 pp`，`seed=42` 缺口呈深度倾向）；T1-b 显示深度超额位于物理与交互项而非传感器项：`B42-D` `sensor_only_clean` 仅 `+1.17 pp`（`5.45%`），`physics_only_clean` **`+16.02 pp`（`74.55%`）**且与 `B42-H1024` 齐平（`43.75% vs 43.36%`） | **证伪冻结 `s42` 评估期纯传感器噪声主导假说；编码器门禁 FAIL**（Group P 非感知中性，尚未拆分，待 `s43` 复验） |
| **Q2：RWIS 训练集收益与 Unseen-4 负向交互能否跨训练种子复现？** | T1-c: 冻结权重 `eval_seed` 变动 `> 8 pp` ⇒ 评估变异；T2/T3: `seed=43` 未见交互 `≤ -6 pp` 且 `B43-D − A43-D ≤ -3 pp` | T1-c `es42→es43` 变动 `10.16 pp`（约 `1.4` 差值 SE）；`robust` 训练集 RWIS 在 8/8 单元为正（未预注册门槛）；`s43` Unseen-4 `robust` 交互 `-1.56 pp`（`es43` `0.00 pp`）、`D-RWIS -1.56 pp`（`clean_f0` 亦 `-1.56 pp`） | **Unseen-4 负交互 `NOT_REPLICATED`（地板低功效）→ 决策上保留 `α=0.5`** |
| **Q3：深度输入栈在匹配 1024 尺度下相对高程图的真实差距与下一步改进方向？** | 全 Train-8 与去 `831/846` 6 动作双重 NI 边界：`ΔP2 ≥ -6 pp, ΔP1 ≥ -0.05`, 最差有效动作 `≥ -25 pp`（含 CI 下界） | 主终点 `robust es42` B 臂双种子双口径 FAIL（`s43`: T8 `-7.42 pp`, T6 `-11.46 pp`, `c62 -31.25 pp`）；跨 8/8 单元深度全落后（`-0.78`～`-8.99 pp`）；`c621` 4/4 配对全落后；`es42` 下 `{45,831,829,852}` 全 `0/32` | **主终点 NI FAIL；Phase 3 采用 Opus 5.5 审定的分组门禁路线（先拆 Group P + `s43` 复验，再单选一项匹配干预）** |

---

## 二、T0 证据锁定、Phase 2A 审计对账、Pass-2 `+6 cm` 恢复与独立预审门禁

### 2.1 Phase 2A 只读完整性审计与遗留 T3 任务对账（T0-C1）
详见 [phase2a_audit_and_pass2_feasibility.md](../artifacts/phase2b/T0_audit/phase2a_audit_and_pass2_feasibility.md)：
- **仓库与基线**：主仓 `HEAD = d3cb8fb`，`InstinctMJ` 干净 @ `bfe11a7`，`mjlab` 干净 @ `ffdc192`。Phase 2A 8 个终轮权重/Sidecar 文件字节数与 SHA-256 100% 匹配 [phase2a_report.md](phase2a_report.md) §7.2；Phase 2A 账本 `70` 条记录合计 `51,521.3504 s`（`diff=0.0 s`, `active_run=null`, SHA-256 `aa989e88…`）；6 组 `eval_4000` CSV（4 组 `robust` + 2 组深度 `clean_f0`）均为 `384` 行、`0` 未完成、`eval_seed=42`、`use_metadata_cache=False`，确认只读复用、绝不重跑。
- **遗留 T3 任务对账（无重跑）**：Phase 2A 原 `task_de8a0157f972` / `ctx_d2d1b3c2e962` 在 `2026-12-31 12:29:41` 执行第二轮 `dz_p0p06` 时因欠费停机中断（账本已原子对账为 `interrupted_rental_stop`, `11.62 s`；原 Orca Run `run_db653094ed4f` 受跨会话 `consumer_fenced` 保护未重开）。已在 Phase 2B 审计记录与 `PROJECT_STATE.json` 中完成正式无重跑对账，保留 Phase 2A 首轮完整汇总原样只读。

### 2.2 第二轮 `+6 cm` 深度扫描仪隔离恢复（T0-B + T1-C-LiveZ 审计）
- T0-C1 确认 Phase 2A 磁盘上 4 组已完结第二轮条件目录（`dz_m0p06`, `dz_m0p03`, `dz_p0p00`, `dz_p0p03`）均满足 `status=completed`、`96` 行/`0` 未完成、同一补丁哈希 `b9d7942f…` 且含 `s0_height_scan_hit_z`（`pass2_recovery_feasible = true`）。
- T0-B 通过 [run_phase2b_probe_pass2_recovery.py](../artifacts/phase2b/scripts/run_phase2b_probe_pass2_recovery.py) 将上述 4 组经 SHA-256 核验复制到全新目录 [T0_probe_pass2_recovery/](../artifacts/phase2b/T0_probe_pass2_recovery/arm_b_d_iter4000/family_b_terrain_z/)，仅补跑缺失 `dz_p0p06`（`eval_seed=42`, `8` 回合/动作, `--no-metadata-cache`, `hit_pos_w` 采集，耗时 `584.06 s`），生成带逐条件溯源的 [terrain_probe_pass2_summary.json](../artifacts/phase2b/T0_probe_pass2_recovery/arm_b_d_iter4000/family_b_terrain_z/terrain_probe_pass2_summary.json)，**绝不混用首轮与二轮数据，Phase 2A 34/34 文件 SHA-256/字节/mtime 零变更**。
- **物理有效性 & 机制边界（[pass2_recovery_audit.json](../artifacts/phase2b/T1_cpu_diag/pass2_recovery_audit.json)）**：全部 5 组 `96/96` 完成（`0/480` 未完成），`dz_p0p06` 抬升面 `s0_height_scan_hit_z` 中位位移 **`+0.05999947 m`**（误差 `5.34e-7 m < 1e-5 m`，平地 `0.0 m`；注意跨 `sign(dz)` 状态组单条边缘射线绝对变化可达 `5.829 m`，中位位移不认证每一条单射线）。结合 T0-C1 与 T1-C-LiveZ 对 `s0` 逐位比对，排除了“邻格可见性”作为主解释，并将 `B42-D` Flat-5 `dz=0` U 型凹陷（Pass-2 P2: `55.0% / 57.5% / 30.0% / 37.5% / 45.0%`）定位到 `sign(dz)` 对应的 3 个 `s0` 初态等价类（`{-6,-3}`, `{0}`, `{+3,+6}`；同类内 Flat-5 像素差严格 `0.000000`）。**保留**：地形编辑为何改变未改地形动作的 `s0`（疑似重置/RNG 耦合，与 Suite B 同源）尚未定因；且 Elev-7 的 `s0` 同样随 `sign(dz)` 分裂，故 Elev-7 平坦响应（`7.1% / 7.1% / 5.4% / 8.9% / 3.6%`）同样受 `s0` 混杂，**不能解读为深度策略忽视障碍高度**。

### 2.3 评估变体配置差异锁定、独立代码门禁与 GPU 冒烟验收
- **Group S / Group P 精确正交分解（[eval_variant_config_diff.json](../artifacts/phase2b/T0_protocol/eval_variant_config_diff.json)）**：在 CPU 上验证 `Group S ∩ Group P = ∅`、`Group S ∪ Group P == clean_f0 == native disable_randomization()` 逐位一致，4 变体下深度历史槽数均为 `37`：
  - **Group S（传感器/观测噪声与定位延迟，`sensor_only_clean` 关闭、`physics_only_clean` 保留）**：深度侧含 5 级 D435i 噪声、`randomize_camera_offsets`、深度延迟 `(0,1)→(0,0)`、`odometry` 及策略/规划器观测噪声（`enable_corruption=False`、`contact_targets.noise=0.0`、`planner_height_scan.z_noise_std=0.0`）；高程侧对称关闭 `tracker_height_scan` 噪声、`odometry` 与策略/规划器观测噪声。
  - **Group P（物理/执行器/重置 DR 与评估动作噪声，`physics_only_clean` 关闭、`sensor_only_clean` 保留）**：8 项启动物理/执行器事件（`physics_material`, `torso_added_mass`, `leg_link_mass`, `base_com`, `joint_armature`, `randomize_actuator_gains`, `joint_zero_bias`, `ankle_zero_bias`）、执行器延迟 `delay_max_lag (4→0)`、`reset_robot` 位姿/速度/关节随机化及评估动作噪声 `0.1→0.0`。（注：`joint_zero_bias`/`ankle_zero_bias` 同时影响编码器与目标补偿，归入 Group P 以与 `dr_range_xi_stats` 保持一致；评估动作噪声 `0.1` 并非物理量，而是叠加于策略输出上的扰动。）
- **独立门禁拦截 P0-1 缺陷并复验 `GO`（[t0_independent_review.md](../artifacts/phase2b/T0_protocol/t0_independent_review.md)）**：独立审查员 `T0-Rev-C-Gate`（`gemini-4-hydrogen / high`）在 GPU 启动前发现 `eval_tracker.py` 加载 `params/agent.yaml` 后会在 `runner.setup_training()` 将 `agent["seed"]` 覆写回训练种子；修复 `_Phase2BEvalRunner` 无条件强制锁定 `runner.cfg["seed"] == eval_seed` 后获独立 **`GO`**。同时核验 `config_diff_seed43_ab_and_vs_seed42.json` 确认 4 组 seed-43 训练配置与 Phase 2A seed-42 仅差 `seed (43 vs 42)`、`tag`、`phase`、`orca_run_id` 与路径，并拒绝跨臂或复用 seed-42 权重。
- **9 组 GPU 冒烟实证（[t0_smoke_and_recovery_report.md](../artifacts/phase2b/T0_smoke/t0_smoke_and_recovery_report.md)）**：全部 9 组 `completed`、`validation_ok=true`、`0` 未完成、`variant_snapshot` 零差异；两套 `es43` 冒烟实测 `42→43→43→43`，`clip 636 init_qpos max|diff| = 0.1711`；同步无侵入采集 `2,710` 帧活体配对 `(noisy, clean)` 深度（`paired_noisy_clean_depth.npz`）。

---

## 三、T1 冻结 Seed-42 诊断：因子化 Clean 消融、评估种子稳定性、活体 `z` 与 T1-e 探针

### 3.1 T1-a & T1-b：高程 `clean_f0`、因子化 2×2 消融与跨栈差中差（`12×32=384` 回合，`eval_seed=42`）

详见 [t1_factorized_clean_table.csv](../artifacts/phase2b/T3_analysis/t1_factorized_clean_table.csv) 与 [analysis_summary.json](../artifacts/phase2b/T3_analysis/analysis_summary.json)（直接只读复用 Phase 2A `robust` 与深度 `clean_f0`，零重复运行）：

| 实验臂 | `robust` P1 / P2 (`严`) | `sensor_only_clean` P1 / P2 (`严`) | `physics_only_clean` P1 / P2 (`严`) | `clean_f0` P1 / P2 (`严`) | `Δ_total` (pp) | `Δ_sensor` (pp) | `Δ_physics` (pp) | `Δ_inter` (pp) | `share_sensor` (`95% CI`) | `share_physics` (`95% CI`) | `share_inter` |
|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|
| **`B42-D`** (Train-8) | `0.5113 / 27.73%` (`27.34%`) | `0.5228 / 28.91%` (`28.13%`) | **`0.6386 / 43.75%`** (`40.63%`) | `0.6654 / 49.22%` (`43.36%`) | **`+21.48`** | **`+1.17`** | **`+16.02`** | `+4.30` | **`5.45%`** (`[-23.41, +29.03]%`) | **`74.55%`** (`[+57.69, +91.80]%`) | `20.00%` |
| **`B42-H1024`** (Train-8) | `0.5396 / 32.81%` (`29.69%`) | `0.5655 / 36.72%` (`32.42%`) | **`0.6239 / 43.36%`** (`37.11%`) | `0.5936 / 38.28%` (`35.16%`) | **`+5.47`** | `+3.91` | **`+10.55`** | `-8.98` | `71.43%` (`[-62.50, +190.68]%`)* | `192.86%`* | `-164.29%`* |
| `A42-H1024` (Train-8) | `0.5212 / 29.69%` (`29.30%`) | — | — | `0.5577 / 30.86%` (`27.34%`) | `+1.17` | — | — | — | — | — | — |
| `B42-D` (Unseen-4) | `0.4056 / 2.34%` | `0.4352 / 4.69%` | `0.4457 / 3.91%` | `0.4451 / 13.28%` | `+10.94` | `+2.34` | `+1.56` | **`+7.03`** | `21.43%` | `14.29%` | `64.29%` |
| `B42-H1024` (Unseen-4) | `0.4711 / 16.41%` | `0.4916 / 17.97%` | `0.5378 / 29.69%` | `0.5711 / 31.25%` | `+14.84` | `+1.56` | `+13.28` | `0.00` | `10.53%` | `89.47%` | `0.00%` |
| `A42-H1024` (Unseen-4) | `0.4725 / 6.25%` | — | — | `0.5336 / 24.22%` | `+17.97` | — | — | — | — | — | — |

*\*注：两臂 `share_sensor` 固定权重 bootstrap 95% CI 宽度均 `> 40 pp`（`B42-D` `52.4 pp`，`B42-H1024` 因小分母 `+5.47 pp` 达 `253.2 pp`），按预注册规则标注 `underdetermined=True`；但 `B42-D` CI 上界 `+29.03%`（Train-6 `+27.87%`，点估计 `3.85%`）仍远低于 `50%` 门禁。*

**跨栈差中差（Train-8 P2，`seed=42` B 臂，`B42-D − B42-H1024`）**：

| 评估条件 | `B42-D` | `B42-H1024` | `D − H` (pp) | 机制解读 |
|---|---:|---:|---:|---|
| `robust` (S ON, P ON) | `27.73%` | `32.81%` | **`-5.08`** | 基线耦合栈落差 |
| `sensor_only_clean` (S OFF, P ON) | `28.91%` | `36.72%` | **`-7.81`** | 关传感器噪声对高程帮助大于深度（深度特有传感器超额 `-2.73 pp`） |
| **`physics_only_clean` (S ON, P OFF)** | **`43.75%`** | **`43.36%`** | **`+0.39`** | **全 5 级 D435i 噪声与 1 步延迟仍开启时，深度−高程差距消失**（深度特有物理超额 `+5.47 pp`） |
| `clean_f0` (S OFF, P OFF) | `49.22%` | `38.28%` | `+10.94` | 主要由 `c310` 单动作近确定性分岔驱动（深度特有交互 `+13.28 pp`） |

**精确因果范围**：本结果在冻结 `seed=42` 检查点的评估期，证伪了“评估期传感器噪声/延迟是 `B42-D` `robust→clean_f0` 缺口主因”，且显示 **`seed=42` 的深度−高程落差依赖于 Group P 扰动处于开启状态**（`physics_only_clean` 是比近确定性 `clean_f0` 更稳健的参照条件）。但本结果：（1）不检验训练期传感器噪声的适应效应；（2）尚未在 `seed=43` 验证；（3）**不能将“Group P 主导”等同于“纯动力学/执行器问题而非感知问题”**，因为 Group P 捆绑了物理 DR、执行器延迟、重置位姿/速度与评估动作噪声 `0.1`，其中位姿/速度/动作扰动会改变机身固连相机视角，可能诱发前视深度在扰动位姿下的感知分布偏移。

### 3.2 T1-c：评估种子稳定性（`eval_seed=42` vs `43`，冻结 `seed=42` 权重，`robust` `12×32`）

详见 [t1_eval_seed_stability_table.csv](../artifacts/phase2b/T3_analysis/t1_eval_seed_stability_table.csv)（严格区分 `eval_seed` 与 `train_seed`）：

| 冻结 `seed=42` 臂 | Train-8 P2 (`es42 → es43`, `Δ`) | Unseen-4 P2 (`es42 → es43`, `Δ`) | Train-8 P1 (`es42 → es43`) | Unseen-4 P1 (`es42 → es43`) |
|---|---:|---:|---:|---:|
| `A42-H1024` | `29.69% → 29.30%` (`-0.39 pp`) | `6.25% → 10.94%` (`+4.69 pp`) | `0.5212 → 0.5062` | `0.4725 → 0.5117` |
| `B42-H1024` | `32.81% → 30.08%` (`-2.73 pp`) | `16.41% → 17.19%` (`+0.78 pp`) | `0.5396 → 0.5106` | `0.4711 → 0.4966` |
| `A42-D` | `21.09% → 20.31%` (`-0.78 pp`) | `10.16% → 7.03%` (`-3.13 pp`) | `0.4484 → 0.4359` | `0.4160 → 0.4297` |
| `B42-D` | `27.73% → 29.30%` (`+1.56 pp`) | `2.34% → 5.47%` (`+3.13 pp`) | `0.5113 → 0.5271` | `0.4056 → 0.4012` |

- **Unseen-4 2×2 交互项**：`es42 = -17.97 pp`（T1 bootstrap 95% CI `[-26.56, -8.59]`；T2 复算因 bootstrap 随机流差异上界 `-9.38 pp`，属正常蒙特卡洛波动；`D-RWIS -7.81 pp`）→ `es43 = -7.81 pp`（CI `[-17.19, +1.56]`；`D-RWIS -1.56 pp`，仅差 2 回合），**绝对变动 `10.16 pp > 8.0 pp`**。按二项近似单次未见交互评估 SE 约 `5 pp`，该 `10.16 pp` 变动约 `1.4` 个差值 SE，完全可由评估抽样变异解释（但该阈值触发不等同于显著性检验，亦不能排除训练种子方差）。

![Phase 2B T1 因子化 clean 2×2 分解与 eval_seed=42 vs 43 稳定性](../artifacts/phase2b/T3_analysis/fig1_t1_factorized_and_eval_seed.png)

### 3.3 T1-d（活体配对 `z` 敏感度）与 T1-e（`12×16` 同分布交换 & 纯视觉偏移探针）

- **T1-d 活体配对 `‖z(noisy) − z(clean)‖₂ / ‖z_std_wm‖₂`（[live_paired_z_sensitivity.json](../artifacts/phase2b/T1_cpu_diag/live_paired_z_sensitivity.json)，`n = 2,710` 同状态帧，全部采自 `B42-D` robust 轨迹，`A42-D` 亦在该状态分布上评估）**：
  - Phase 2A `robust` 与 `clean_f0` 在 `t=0` 因重置噪声存在 `init_qpos` 差异（`0/384` 同态匹配），故通过 T0-Smoke 同态采集补足活体配对证据。
  - 精确活体比值：`B42-D` **`0.3239`**（纯 5 级噪声 `noisy_d0`）/ **`0.3405`**（含有效 1 步延迟 `noisy_delayed`；纯 1 步延迟 `clean_delayed` 仅 `0.0874`），`A42-D` 为 `0.3119 / 0.3284`（两臂合计余弦相似度范围 `0.9855–0.9875`）；落在 T0-C1 合成回放上下界（复制填充 `0.147` vs 零填充边界伪影 `0.547`）之间。**尺度与参照保留**：（a）Actor 实际消费原始尺度 `z.detach()`；按在线经验标准差 `clean_emp_z_std` 归一时 `B42-D` 总比值为 `0.3540`，dim 41 仅 `0.438`（`noisy_d0`）/ `0.449`（`noisy_delayed`）；而 `48.15×`（`noisy_d0`）/ `49.27×`（`noisy_delayed`）是指均值 `|Δz_41| / wm_z_std_41`，源于 **WM 归一化缓存** `wm_z_std = 0.01743` 与在线经验 `1.91464` 的约 `110×` 失配（可能源自运行统计陈旧或 G3 `bf16` 编码路径），主要关乎 WM 想象输入而非部署 Actor 抗噪性；（b）`0.32` 尚缺任务相关参照尺度（如同态下障碍 `±6 cm` 或相邻帧引起的 `Δz`），不宜单凭绝对值断言大小。
- **T1-e 16 回合/动作（`192` 回合/条件，`eval_seed=42`）保真校验与结果（[t1e_probes_summary.md](../artifacts/phase2b/T1_evals/t1e_probes/t1e_probes_summary.md)、[t1e_and_pass2_summary_table.csv](../artifacts/phase2b/T3_analysis/t1e_and_pass2_summary_table.csv)）**：
  - **Suite A（`B42-D` 同动作同分布深度交换 — `FIDELITY PASS`）**：真实跨回合深度交换（精确命中 `84.90%`、`16,076/18,936`，回退 `15.10%`）引起配对同态动作变化 `‖Δa‖₂ = 0.6054`，Train-8 P2 变动 `-3.91 pp`（`34→29/128`，即 `-5` 回合；16 回合/动作下抽样 SE 约 `5 pp`，与 0 不可区分；Elev-7 `-0.89 pp`、Flat-5 `-5.00 pp`）；`+15` 步（`0.30 s`）滞后深度（滞后段 `‖Δa‖₂ = 0.3683`）Train-8 P2 变动 `-0.78 pp`（`34→33/128`）。因基线 Elev-7 P2 仅 `4.46%`（`5/112`），该探针主要测得 Flat-5，无法检验障碍几何利用；结果与“Phase 2A OOD 置白归零主要反映 `pol_norm` 外推”的假说**一致（未证明）**，并提示较大 `‖Δa‖₂` 中相当部分对当前可成功动作结局影响甚微。
  - **Suite C（`B42-H1024` 碰撞不变纯视觉障碍偏移 Design A — `FIDELITY PASS`）**：`s0` `qpos/qvel` 在 `dz ∈ {-6, 0, +6} cm` 严格逐位一致（`0.0`），`height_scan_hit_z` 抬升位移 `-0.06000042 / +0.05999947 m`（误差 `<5.4e-7 m`，平地 `0.0`），配对 `s0` `‖Δa‖₂` 在 Elev-7 为 `0.0891 / 0.0881`、Flat-5 严格 `0.0000`；Elev-7 P2 温和变化 `12.50% → 10.71% → 8.93%`（每档差 1–2 回合）。该有效对照仅覆盖高程臂。
  - **Suite B（`B42-D` 相机纯视觉障碍偏移 Design B — `FIDELITY_FAILED`，严格排除出因果感知结论）**：运行时保真断言捕获到 `846/852` 的 `s0` 状态偏移（`max|Δqpos|=0.187012`, `max|Δqvel|=1.020604`）、`829/831/846/852` 的 `height_scanner` 漏检跳变（`max|Δhit_z|=5.840597 m`）以及 Flat-5 在相同相机输入下仍出现 `s0_action = 0.544797`（疑似条件相关 RNG 流偏移，属待验假设）。按协议保留原始文件供后续排障，**严格不做因果感知声明、不消耗 GPU 重跑**。

![Phase 2B 活体配对 z 敏感度与 T1-e 同分布探针诊断](../artifacts/phase2b/T3_analysis/fig5_live_z_and_t1e_probes.png)

---

## 四、T2 / T3：Seed-43 全新 4 臂 Matched-1024 跨种子前瞻性复验

四组 `seed=43` 全新臂（`A43-H1024`, `B43-H1024`, `A43-D`, `B43-D`）按与 Phase 2A 完全匹配的 1024 协议从零初始化训满 4000 轮（`0→2000` + `eval_2000` + M2 → 严格同臂续训 `2000→4000` + `eval_4000_robust_s42` + M2 + `eval_4000_clean_f0_s42` + `eval_4000_robust_s43`），**32/32 GPU 任务 `exitcode=0`、`validation_ok=true`、`0` 未完成、`0` NaN/Inf**（期间 `B43-D` Seg 2 启动前发现 `verify_resume_checkpoint_cpu` 对复合 Muon+Adam `opt_wm` 字典的假阴性，已最小修补并在真实 `model_2000.pt` 上 CPU 复验通过，未改任何超参或阈值）。

### 4.1 双种子宏观结果对照（`seed=42` 事后探索 vs `seed=43` 前瞻检验；`robust` 与 `clean_f0` 严格分列，`eval_seed=42` 主终点）

详见 [t2_macro_2seed_table.csv](../artifacts/phase2b/T3_analysis/t2_macro_2seed_table.csv)（`12×32=384` 回合/臂/条件；所有 4 位小数 P1 均直接对原始进度均值舍入）：

#### 表 A — **`ROBUST` 主条件（Group S ON + Group P ON，`eval_seed=42` PRIMARY）**

| 种子（定位） | 实验臂 | 输入栈 / RWIS | Train-8 `P1 / P2 / strict` | Train-6 *(去 `831/846`)* `P1 / P2 / strict` | Unseen-4 `P1 / P2 / strict` |
|---|---|---|---:|---:|---:|
| `seed=42` *(事后)* | `A42-H1024` | Height / `α=0.0` | `0.5212 / 29.69% / 29.30%` | `0.6106 / 39.58% / 39.06%` | `0.4725 / 6.25% / 6.25%` |
| `seed=42` *(事后)* | `B42-H1024` | Height / `α=0.5` | `0.5396 / 32.81% / 29.69%` | `0.6185 / 42.71% / 39.58%` | `0.4711 / 16.41% / 16.41%` |
| `seed=42` *(事后)* | `A42-D` | Depth / `α=0.0` | `0.4484 / 21.09% / 20.70%` | `0.5145 / 28.12% / 27.60%` | `0.4160 / 10.16% / 10.16%` |
| `seed=42` *(事后)* | `B42-D` | Depth / `α=0.5` | `0.5113 / 27.73% / 27.34%` | `0.5989 / 36.98% / 36.46%` | `0.4056 / 2.34% / 2.34%` |
| **`seed=43` *(前瞻)*** | **`A43-H1024`** | Height / `α=0.0` | **`0.4874 / 26.17% / 25.78%`** | **`0.5606 / 34.38% / 34.38%`** | **`0.4503 / 7.03% / 7.03%`** |
| **`seed=43` *(前瞻)*** | **`B43-H1024`** | Height / `α=0.5` | **`0.5141 / 31.25% / 28.12%`** | **`0.5975 / 41.67% / 37.50%`** | **`0.4218 / 7.03% / 7.03%`** |
| **`seed=43` *(前瞻)*** | **`A43-D`** | Depth / `α=0.0` | **`0.4392 / 20.70% / 20.31%`** | **`0.5026 / 27.60% / 27.08%`** | **`0.3682 / 3.12% / 3.12%`** |
| **`seed=43` *(前瞻)*** | **`B43-D`** | Depth / `α=0.5` | **`0.4816 / 23.83% / 22.66%`** | **`0.5437 / 30.21% / 30.21%`** | **`0.3985 / 1.56% / 1.56%`** |

#### 表 B — **`CLEAN_F0` 严格分列条件（Group S OFF + Group P OFF，`eval_seed=42` PRIMARY，绝不与 `robust` 混评）**

| 种子（定位） | 实验臂 | Train-8 `P1 / P2 / strict` | Train-6 *(去 `831/846`)* `P1 / P2 / strict` | Unseen-4 `P1 / P2 / strict` | `clean_f0 − robust` Train-8 `ΔP2` |
|---|---|---:|---:|---:|---:|
| `seed=42` *(事后)* | `A42-H1024` | `0.5577 / 30.86% / 27.34%` | `0.6508 / 41.15% / 36.46%` | `0.5336 / 24.22% / 24.22%` | `+1.17 pp` |
| `seed=42` *(事后)* | `B42-H1024` | `0.5936 / 38.28% / 35.16%` | `0.6812 / 49.48% / 46.88%` | `0.5711 / 31.25% / 31.25%` | `+5.47 pp` |
| `seed=42` *(事后)* | `A42-D` | `0.5600 / 33.98% / 32.81%` | `0.6540 / 45.31% / 43.75%` | `0.4979 / 15.62% / 15.62%` | `+12.89 pp` |
| `seed=42` *(事后)* | `B42-D` | `0.6654 / 49.22% / 43.36%` | `0.7810 / 64.06% / 57.81%` | `0.4451 / 13.28% / 13.28%` | `+21.48 pp` |
| **`seed=43` *(前瞻)*** | **`A43-H1024`** | `0.5245 / 25.78% / 25.00%` | `0.6017 / 33.33% / 33.33%` | `0.4817 / 9.38% / 9.38%` | `-0.39 pp` |
| **`seed=43` *(前瞻)*** | **`B43-H1024`** | **`0.7313 / 58.98% / 53.91%`** | **`0.8515 / 75.52% / 71.88%`** | **`0.5212 / 22.66% / 22.66%`** | **`+27.73 pp`** |
| **`seed=43` *(前瞻)*** | **`A43-D`** | `0.5580 / 30.47% / 28.52%` | `0.6544 / 40.62% / 38.02%` | `0.4389 / 16.41% / 16.41%` | `+9.77 pp` |
| **`seed=43` *(前瞻)*** | **`B43-D`** | `0.5761 / 32.42% / 32.03%` | `0.6468 / 43.23% / 42.71%` | `0.4892 / 14.84% / 14.84%` | `+8.59 pp` |

*`clean_f0` 近确定性分岔与有效样本量说明*：关闭重置随机化与动作噪声后，多数动作在各检查点呈 `0/32` 或 `32/32`（`seed=42` `B42-D − B42-H1024 = +10.94 pp` 全部由 `c310` `32/32 vs 0/32` 贡献；`seed=43` `-26.56 pp` 中 `-22.27 pp` 由 `c310` `0/32 vs 32/32` 与 `c812` `0/32 vs 25/32` 贡献；注意并未假定仿真严格确定性）。因此 `clean_f0` 有效样本量接近动作数而非 `256` 回合，回合级 bootstrap CI 严重低估不确定性、**不具推断意义**，不可据此作跨模态结论；同时 `seed=43` 的 clean 缺口格局（`B43-H1024 +27.73 pp` vs `B43-D +8.59 pp`）与 `seed=42` 相反，表明 T1-a 的“深度倾向 clean 缺口”前提未跨种子复现，T1-b 份额有待 `seed=43` 验证。

*`seed=43` 中期 `eval_2000` 与次终点 `eval_4000_robust_s43`（[t2_seed43_eval2000_summary.csv](../artifacts/phase2b/T3_analysis/t2_seed43_eval2000_summary.csv)、[t2_seed43_eval_seed_shift_table.csv](../artifacts/phase2b/T3_analysis/t2_seed43_eval_seed_shift_table.csv)）*：
- `eval_2000`（`12×8`, `robust es42`）：`A43-H1024` T8 `1.56%` (`P1=0.3194`)、`B43-H1024` `6.25%` (`0.3375`)、`A43-D` `0.00%` (`0.2587`)、`B43-D` `3.12%` (`0.2936`)，无坍塌。
- `eval_4000_robust_s43`（次终点，严格与 `es42` 分列）：`A43-H1024` T8 `23.83%` / U4 `7.81%`、`B43-H1024` T8 `30.08%` / U4 `8.59%`、`A43-D` T8 `18.36%` / U4 `2.34%`、`B43-D` T8 `27.34%` / U4 `3.12%`（其中 `c45` ep 4 得 `1/32` 非严格成功）；Unseen-4 2×2 交互 **`0.00 pp`**（CI `[-7.81, +7.81]`），相对 `es42` 仅差 `1.56 pp ≤ 8.0 pp`。

### 4.2 非劣效检验（NI：Train-8 与 Train-6 双口径）、跨 8 单元汇总与 Unseen-4 复现判定

详见 [t2_ni_table.csv](../artifacts/phase2b/T3_analysis/t2_ni_table.csv) 与 [t2_interaction_replication_table.csv](../artifacts/phase2b/T3_analysis/t2_interaction_replication_table.csv)（边界：`ΔP2 ≥ -6.0 pp`、`ΔP1 ≥ -0.05`、最差有效动作 `ΔP2 ≥ -25.0 pp`；95% CI 为固定检查点回合级 bootstrap `n_boot=4000`，**不代表跨种子统计显著**；`n=2` 种子仅作描述性未加权均值）：

| 条件 | 种子（定位） | 口径 | 对比 (`D − H1024`) | `ΔP2` pp `[95% CI]` | `ΔP1` `[95% CI]` | 最差有效动作 (pp) | 点估计 / CI 判定 |
|---|---|---|---|---|---|---|:---:|
| `robust` | `s42` *(事后)* | Train-8 | `B` (`α=0.5`) | `-5.08` `[-10.94, +0.40]` | `-0.0282` `[-0.0685, +0.0125]` | `c621` (`-28.12`) | **FAIL / FAIL** |
| `robust` | `s42` *(事后)* | **Train-6** | `B` (`α=0.5`) | `-5.73` `[-13.54, +1.56]` | `-0.0197` `[-0.0726, +0.0342]` | `c621` (`-28.12`) | **FAIL / FAIL** |
| `robust` | **`s43` *(前瞻)*** | Train-8 | **`B` (`α=0.5`)** | **`-7.42`** `[-13.28, -1.56]` | `-0.0325` `[-0.0752, +0.0123]` | **`c62` (`-31.25`)** | **FAIL / FAIL** |
| `robust` | **`s43` *(前瞻)*** | **Train-6** | **`B` (`α=0.5`)** | **`-11.46`** `[-19.27, -4.17]` | **`-0.0538`** `[-0.1132, +0.0019]` | **`c62` (`-31.25`)** | **FAIL / FAIL** |
| `robust` | *2-seed 未加权均值* | T8 / **T6** | `B` (`α=0.5`) | **`-6.25` / `-8.59`** *(描述性)* | `-0.0304` / `-0.0368` *(无池化 CI)* | **`c621` (`-25.00 / -25.00`)** | **FAIL** *(点估计未过)* |
| `robust` | `s42` *(事后)* | T8 / **T6** | `A` (`α=0.0`) | `-8.59` `[-13.67,-3.91]` / `-11.46` `[-17.71,-5.21]` | `-0.0727` `[-0.1102,-0.0337]` / `-0.0961` `[-0.1478,-0.0468]` | `c636` (`-25.00`) | **FAIL / FAIL** |
| `robust` | **`s43` *(前瞻)*** | T8 / **T6** | `A` (`α=0.0`) | `-5.47` `[-10.16,-0.78]` / **`-6.77`** `[-13.02,-0.52]` | `-0.0482` `[-0.0899,-0.0077]` / `-0.0580` `[-0.1113,-0.0060]` | `c621` (`-18.75`) | T8点过CI败 / **T6双FAIL** |
| `robust` | *2-seed 未加权均值* | T8 / **T6** | `A` (`α=0.0`) | **`-7.03` / `-9.11`** *(描述性)* | `-0.0605` / `-0.0770` *(无池化 CI)* | `c621` (`-21.88`) | **FAIL** |
| `clean_f0`* | `s42` *(事后)* | T8 / T6 | `B` (`α=0.5`) | `+10.94` / `+14.58` *(非推断 CI)* | `+0.0717` / `+0.0999` | `c812` (`-9.38`) | PASS *(单种子分岔)* |
| `clean_f0`* | **`s43` *(前瞻)*** | T8 / T6 | **`B` (`α=0.5`)** | **`-26.56` / `-32.29`** *(非推断 CI)* | **`-0.1552` / `-0.2047`** | **`c310` (`-100.00`)** | **FAIL / FAIL** |
| `clean_f0`* | `s42` / `s43` | T8 / T6 | `A` (`α=0.0`) | `+3.12/+4.17` ; `+4.69/+7.29` | `+0.0023/+0.0031` ; `+0.0336/+0.0527` | `0.00 / -6.25` | PASS *(单动作主导)* |

*\*`clean_f0` 完整回合级 bootstrap CI 详见 `t2_ni_table.csv`，因 `clean_f0` 近确定性不作推断解读。*

**`robust` 跨全部 8 单元（2 训练种子 × 2 RWIS × 2 评估种子）Train-8 P2 `D − H` 与 RWIS 汇总**：

| Train-8 P2 (`robust`) | `s42·es42` | `s42·es43` | `s43·es42` | `s43·es43` | 描述性 4 单元格局 |
|---|---:|---:|---:|---:|---|
| **`D − H`（B 臂, `α=0.5`）** | `-5.08 pp` | **`-0.78 pp`** | `-7.42 pp` | **`-2.74 pp`** | 4/4 为负，但 B 臂幅值对评估种子敏感（4–5 pp 波动） |
| **`D − H`（A 臂, `α=0.0`）** | `-8.59 pp` | `-8.99 pp` | `-5.47 pp` | `-5.47 pp` | 4/4 为负，幅值较稳定（`-5.5`～`-9.0 pp`） |
| **RWIS `B − A`（Depth）** | `+6.64 pp` | `+8.99 pp` | `+3.13 pp` | `+8.98 pp` | 4/4 为正（均值 `+6.9 pp`） |
| **RWIS `B − A`（Height）** | `+3.12 pp` | `+0.78 pp` | `+5.08 pp` | `+6.25 pp` | 4/4 为正（均值 `+3.8 pp`） |

**Unseen-4 2×2 交互复现表（门槛：`seed43 交互 ≤ -6.0 pp` 且 `B43-D − A43-D ≤ -3.0 pp`）**：

| 评估条件 | `s42` D-RWIS / H-RWIS / 交互 (pp) | `s43` D-RWIS / H-RWIS / 交互 (pp, `95% CI`) | 2-seed 均值交互 (pp) | 预注册复现判定 |
|---|---|---|---:|:---:|
| **`robust` (`es42` 主终点)** | `-7.81 / +10.16 / -17.97` | **`-1.56 / 0.00 / -1.56`** (`[-8.59, +5.47]`) | `-9.77` | **`NOT_REPLICATED`** *(地板低功效)* |
| **`clean_f0` (`es42` 主终点)** | `-2.34 / +7.03 / -9.38` | **`-1.56 / +13.28 / -14.84`** *(非推断 CI)* | `-12.11` | **`NOT_REPLICATED`** *(D-RWIS `-1.56 > -3.0`；H 增益驱动)* |
| **`robust` (`es43` 次终点)** | *(T1-c: `-1.56 / +6.25 / -7.81`)* | **`+0.78 / +0.78 / 0.00`** (`[-7.81, +7.81]`) | — | **`NOT_REPLICATED`** |

![Phase 2B 双种子 Matched-1024 宏观对比与 Unseen-4 交互复现判定](../artifacts/phase2b/T3_analysis/fig2_two_seed_macro_and_interaction.png)

### 4.3 全部 12 动作双种子逐项对比、失败模式与 M1/M2/RWIS 机制核验

详见 [t2_per_clip_2seed_table.csv](../artifacts/phase2b/T3_analysis/t2_per_clip_2seed_table.csv)、[t2_seed43_failure_classes.csv](../artifacts/phase2b/T3_analysis/t2_seed43_failure_classes.csv)、[t2_seed43_m1_clip831_frame65.csv](../artifacts/phase2b/T3_analysis/t2_seed43_m1_clip831_frame65.csv) 与 [t2_rwis_m2_summary.csv](../artifacts/phase2b/T3_analysis/t2_rwis_m2_summary.csv)：

| 分组 | ID | 动作类型 | `s42 robust es42` P2 (`A-H / B-H / A-D / B-D`) | `s43 robust es42` P2 (`A-H / B-H / A-D / B-D`) | `s43 clean_f0 es42` P2 (`A-H / B-H / A-D / B-D`) | `B43-D robust` 中位失败帧 / 主导终止标志 |
|---|---:|---|---:|---:|---:|---|
| train | `636` | 单沟 | `96.9 / 81.2 / 71.9 / 81.2%` | `87.5 / 78.1 / 71.9 / 75.0%` | `100 / 100 / 100 / 93.8%` | `f102.5` / `foot:7` |
| train | `310` | 180° 慢跑 | `21.9 / 31.2 / 28.1 / 46.9%` | `37.5 / 37.5 / 21.9 / 40.6%` | `0 / 100 / 0 / 0%` | `f37.0` / `base_xy:16` |
| train | **`621`** | **30 cm 跨沟** | **`87.5 / 84.4 / 62.5 / 56.2%`** | **`81.2 / 78.1 / 62.5 / 56.2%`** | **`100 / 100 / 100 / 100%`** | `f50.5` / `base_xy:8, foot:6` |
| train | `812` | 登 50 cm 箱 | `0.0 / 9.4 / 0.0 / 0.0%` | `0.0 / 18.8 / 0.0 / 3.1%` | `0 / 78.1 / 0 / 0%` | `f61.0` / `foot:16, base_xy:10` |
| train | **`45`** | *下箱 (预注册地板描述)* | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` *(es43 B43-D: 3.1%)* | `0 / 0 / 0 / 0%` | `f38.0` / `foot:18, base_xy:14` |
| train | **`831`** | *跳箱 (去 831/846)* | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` | `f47.0` / `base_pos:18, foot:14` |
| train | **`846`** | *翻越 (去 831/846)* | `0.0 / 6.2 / 0.0 / 0.0%` | `3.1 / 0.0 / 0.0 / 9.4%` | `6.2 / 18.8 / 0 / 0%` | `f58.0` / `base_pos:13, foot:10` |
| train | `62` | 攀爬 | `31.2 / 50.0 / 6.2 / 37.5%` | `0.0 / 37.5 / 9.4 / 6.2%` | `0 / 75.0 / 43.8 / 65.6%` | `f73.5` / `foot:16, base_xy:10` |
| unseen | `746` | 双沟 | `3.1 / 50.0 / 15.6 / 6.2%` | `15.6 / 3.1 / 0.0 / 3.1%` | `0 / 0 / 0 / 0%` | `f128.0` / `foot:15, base_xy:11` |
| unseen | `674` | 偏置沟 | `21.9 / 15.6 / 25.0 / 3.1%` | `12.5 / 25.0 / 12.5 / 3.1%` | `37.5 / 90.6 / 65.6 / 59.4%` | `f141.0` / `foot:14, base_pos:11` |
| unseen | **`829`** | *跳上 50 cm (地板描述)* | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` | `f45.0` / `foot:20, base_xy:11` |
| unseen | **`852`** | *跨 0.75 m (地板描述)* | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` | `0 / 0 / 0 / 0%` | `f71.0` / `foot:21, base_xy:11` |

- **跨 4 个独立训练配对（2 种子 × 2 RWIS，共享 `eval_seed=42`）一致复现的深度短板 — 动作 `621`**：`clean_f0` 下全部 8 个检查点均为 **`100%`**（`32/32`），`robust` 下高程亦回落至 `78.1–87.5%`，而深度一致跌至 `56.2–62.5%`（深度特有落差 **`18.75–28.12 pp`**）。这与 T1-b 共同指向深度栈在 **Group P 扰动**（物理 DR、执行器延迟、重置位姿/速度、动作噪声——含潜在扰动位姿下的前视感知偏移，机制待拆分）下的闭环稳健性不足；`c62` 在 `s43` 达 `-31.25 pp` 但未在 `s42`（`-12.5 pp`）复现，故 Phase 3 仍以 `c621` 为唯一复现单动作靶点。
- **M1 `831@f65`、姿态严格差与 RWIS/M2 机制**：
  - M1 `831@f65` 在全部 20 组 M1 统计单元及 `es43` 对照中均为 **`0/32`**（中位终止帧 `f45.5–f50.0`，20 组内最大 `f50`，计入 T1-c `B42-H1024 es43` 最大 `f51`）。
  - 姿态严格差（受小样本存活偏倚限制）：`seed=43` `robust` 下 `B43-H1024` 在 `c812` `6/32` 成仅 `1/32` 严（差 `15.62 pp`），`B43-D` 在 `c846` `3/32` 成 `0/32` 严（差 `9.38 pp`）；`0/32` 存活动作上严格差不可观测而非不存在。
  - **RWIS 与 M2**：`B43-H1024` 与 `B43-D` 均精确执行 **`3,500` 次 RWIS 采样、`1,792,000 / 1,792,000`（50/50）、`fallback=0`**，`bin 7819`（`831 bin-0`）占比从 `5.43% / 5.37%` 翻倍至 `9.57% / 9.69%`；`A43` 两臂 `0` 次 RWIS 调用、`3,584,000` 均匀起点、`3,500` 策略更新、`fallback=0`。离线 M2 `eval_rollout_f0 @ 4000`：`A43-H1024 = 0.0697`、`B43-H1024 = 0.0848`、`A43-D = 0.0763`（`z_err8 = 0.0445`）、`B43-D = 0.0931`（`z_err8 = 0.0687`）。

![Phase 2B 全部 12 动作双种子热图（robust vs clean_f0 严格分列）](../artifacts/phase2b/T3_analysis/fig3_per_clip_paired_deltas.png)

![Phase 2B Seed-43 训练曲线、RWIS 采样与 M2 世界模型误差](../artifacts/phase2b/T3_analysis/fig4_seed43_training_rwis_m2.png)

![Phase 2B Seed-43 robust vs clean_f0 分列、eval_seed 稳定性与 M1 831@f65](../artifacts/phase2b/T3_analysis/fig6_seed43_clean_vs_robust_and_s43_eval.png)

---

## 五、代表性 F0 视频、Seed-43 终轮权重哈希、吞吐显存与预算账本

### 5.1 8 段代表性 F0 对比视频（单回合示意，非统计证据；含 `20×30` 真实深度画中画，全量解码 0 错误）
全部由 CPU `llvmpipe` 渲染于 [videos/](../artifacts/phase2b/T3_analysis/videos/)（总计 `2,431,021 B = 2.32 MiB`，单段 `208–355 KB < 2 MiB`，`init_frame_local == 0`，`114–324` 深度画中画/段，`ffprobe`/`ffmpeg` 零错误，清单见 [videos_manifest.json](../artifacts/phase2b/T3_analysis/videos/videos_manifest.json) 与 [videos_README.md](../artifacts/phase2b/T3_analysis/videos/videos_README.md)）：
- **T1 因子化 clean 单回合示意**：[p2b_t1_factorized_b42d_clip621.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_t1_factorized_b42d_clip621.mp4)（`ep 14`：`robust`/`sensor_only_clean` FAIL vs `physics_only_clean`/`clean_f0` STRICT）、[p2b_t1_factorized_b42d_clip62.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_t1_factorized_b42d_clip62.mp4)（`ep 8`：同模式）。
- **Seed-43 四臂对比（`A43-H1024 / B43-H1024 / A43-D / B43-D`）**：[p2b_s43_clip636_both_succ.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_s43_clip636_both_succ.mp4)、[p2b_s43_clip621_depth_deficit.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_s43_clip621_depth_deficit.mp4)、[p2b_s43_clip62_rwis_climb.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_s43_clip62_rwis_climb.mp4)、[p2b_s43_clip310_jog.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_s43_clip310_jog.mp4)、[p2b_s43_clip746_unseen.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_s43_clip746_unseen.mp4)、[p2b_s43_clip831_floor.mp4](../artifacts/phase2b/T3_analysis/videos/p2b_s43_clip831_floor.mp4)。

### 5.2 Seed-43 四臂 4000 轮终轮权重与 Sidecar SHA-256（已由 T4-Review-D 独立复算，736 张量 0 NaN/Inf）
完整 102 项产物清单见 [phase2b_artifact_manifest.json](../artifacts/phase2b/T3_analysis/phase2b_artifact_manifest.json)：

| 实验臂 | 文件 | 字节数 | SHA-256 | 路径 |
|---|---|---:|---|---|
| `B43-D` | `model_4000.pt` | `6,413,365` | `7075d41211e25727bbf88def78fc1beaa58036dd63f1faadd62b00ad65d10a25` | `experiments/phase2b/arm_b43_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-31_22-42-43_g1AcpDepthTrackV1_supermimic/model_4000.pt` |
| `B43-D` | `acp_state_4000.pt` | `87,081,708` | `68e4f760810315029f3c32d2414fcd39e43552baab90b85ce62d2c96f1968678` | 同上目录 `acp_state_4000.pt`（含 `latent_dec` 8/8 有限） |
| `B43-H1024` | `model_4000.pt` | `5,634,485` | `f9249350cfe56ebbff48ab3e2f2774834e44d06e669ece39e14d0c2748b3d2fb` | `experiments/phase2b/arm_b43_h1024/logs/instinct_rl/g1AcpTrackV1/2027-01-01_01-26-31_g1AcpTrackV1_supermimic/model_4000.pt` |
| `B43-H1024` | `acp_state_4000.pt` | `81,314,132` | `0649fdae690e2be4009f528662372d93b3fc5b11a9299b1bd3dc8c40b6ebfcb4` | 同上目录 `acp_state_4000.pt` |
| `A43-D` | `model_4000.pt` | `6,413,365` | `cd42e18e25e2d6bfb7130f7d588b23a1a18182f36057c03c25fade29d44e91a3` | `experiments/phase2b/arm_a43_d/logs/instinct_rl/g1AcpDepthTrackV1/2027-01-01_04-14-43_g1AcpDepthTrackV1_supermimic/model_4000.pt` |
| `A43-D` | `acp_state_4000.pt` | `87,081,708` | `52a1f9585ed6b7b30637df4223499baf95c03b14f4029b45267854190de9e955` | 同上目录 `acp_state_4000.pt`（含 `latent_dec` 8/8 有限） |
| `A43-H1024` | `model_4000.pt` | `5,634,485` | `431e9b6856a2665c2b3e8dbcd55030b736c61bae7b9db464d27a12f5b6a498d4` | `experiments/phase2b/arm_a43_h1024/logs/instinct_rl/g1AcpTrackV1/2027-01-01_07-00-48_g1AcpTrackV1_supermimic/model_4000.pt` |
| `A43-H1024` | `acp_state_4000.pt` | `81,314,132` | `ab625ceb4a4e2e9e4c94bebef20ce63232b2b46b8a8fca053bd5c89ac42d6944` | 同上目录 `acp_state_4000.pt` |

### 5.3 吞吐显存与独立预算账本（实验 GPU 时长 vs 服务器租用挂钟严格分列）
详见 [t2_seed43_perf_vram_table.csv](../artifacts/phase2b/T3_analysis/t2_seed43_perf_vram_table.csv) 与 [budget_ledger.json](../artifacts/phase2b/budget_ledger.json)（`69` 条运行记录，`sum diff = 0.0 s`, `active_run = null`）：
- **Seed-43 训练稳态速度与 PyTorch 峰值显存**：`B43-D` `0.642 / 0.659 it/s` (`7.61 GiB`)、`A43-D` `0.647 / 0.654 it/s` (`7.61 GiB`)、`B43-H1024` `0.744 / 0.759 it/s` (`4.61 GiB`)、`A43-H1024` `0.743 / 0.756 it/s` (`4.61 GiB`)；与 Phase 2A 一致，零数值异常。
- **GPU 分项账本**（各分项按未舍入精确秒数求和）：T0 9 组冒烟 `6,868.77 s` (`1.9080 h`) + T0 Pass-2 `+6 cm` 恢复 `584.06 s` (`0.1622 h`) + T1 Part1（6 组 clean/因子化）`3,628.49 s` (`1.0079 h`) + T1 Part2（4 组 `es43`）`2,388.32 s` (`0.6634 h`) + T1-e 首试 8 条诚实保留错误记录（`args.outdir` 拼写）`8.03 s` (`0.0022 h`) + T1-e 9 组 16 回合探针 `5,836.68 s` (`1.6213 h`) + T2 Block 1（`B43-D/B43-H1024` 16 项）`19,230.71 s` (`5.3419 h`) + T2 Block 2（`A43-D/A43-H1024` 16 项）`19,250.68 s` (`5.3474 h`) = **Phase 2B 实验 GPU 总计 `57,795.75 秒`（`16.0544 卡时`）**；叠加 Phase 0–2A 历史 `192,653.89 秒`（`53.5150 卡时`）得 **项目累计实验 GPU `250,449.64 秒`（`69.5693 卡时`）**；**Phase 2B 服务器租用挂钟**（`2026-12-31 15:12:00` → `2027-01-01 08:28:37`）单独记为 **`62,197.86 秒`（`17.2772 小时`）**。

---

## 六、Orca 原生多 Agent 调度回执账本（`run_6ce275a4cc59`）

全程严格使用 Orca 原生 Run/Task/Worker/Dispatch（单 GPU 写者 Role B 分 3 个干净轮换终端串行执行；不使用 Sonnet 或 Cursor；独立审查员与实现者严格分离）：

| 任务 | Orca Task / Dispatch | 角色与实测模型 / 档位 | 状态与产出 |
|---|---|---|---|
| 总指挥调度 | Run `run_6ce275a4cc59` | **A 总指挥**：Gemini Neon High | 路线、门禁、账本、报告修订与状态原子维护 |
| `T0-C1-Audit-Diag` | `task_c354273c07c6` / `ctx_cd0b71fe7439` | **C-1**：Antigravity `gemini-helium` `high` (CPU) | Phase 2A 审计、`pass2_recovery_feasible=true`、`sign(dz)` `s0` 分裂发现、CPU 合成 `z` 诊断 |
| `T0-C2-Protocol-Code` | `task_dd8851050ed7` / `ctx_c4014d9c9460` | **C-2**：Antigravity `gemini-helium` `high` (CPU) | 预注册协议 + 全套隔离脚本 + 8/8 CPU 预检 PASS |
| `T0-Rev-C-Gate` (+复验) | `task_d1c8cad9f99f` / `ctx_f30ee73f6cad`；`task_269614069a40` / `ctx_b989bc3b4f2c` | **C-Rev（独立）**：Antigravity `gemini-4-hydrogen` `high` (CPU) | 拦截 P0-1 `eval_seed` 覆盖缺陷 → 修后 CPU 复验 **`GO`** |
| `T0-B-Smoke-Recovery` | `task_dbb3b3b43203` / `ctx_d69796d36af5` *(原结构化启动 `task_01d71a75b728` 因 `fullAccessAsRoot` 释放改终端 `auto`)* | **B-1**：Claude Code `deepseek-v4.1-flash[1M]` `max` (`auto`, `term_8b5daaa2`) | 9 组冒烟 PASS、活体配对 `2,710` 帧采集、Pass-2 `+6 cm` 恢复 PASS |
| `T1-B-Part1-Clean-Factorized` | `task_aefb822270d7` / `ctx_806877bead4a` | **B-1**：同上 | 6 组 `12×32` `clean_f0` & 因子化 clean 评估 PASS |
| `T1-C-LiveZ-Pass2-T1e` | `task_a6f0797c7516` / `ctx_e89900a4d619` | **C**：Antigravity `gemini-helium` `high` (CPU) | 活体配对 `z`（`0.3239/0.3405`）、Pass-2 全量审计 PASS、T1-e CPU 可行性 |
| `T1-C-Prep-T1e-Analysis` | `task_042c8f65dd69` / `ctx_3a8cb3aebc8a` | **C**：Antigravity `gemini-helium` `high` (CPU) | 实现并 CPU 校验 `run_phase2b_t1e_probes.py` 与 `analyze_phase2b.py` |
| `T1e-Rev-C` (+复验) | `task_892bfdbcc56f` / `ctx_09405011b222`；`task_62f6f801a0fd` / `ctx_aa019adca816` | **C-Rev（独立）**：Antigravity `gemini-4-hydrogen` `high` (CPU) | 拦截 2 P0 + 3 P1 → `T1e-C-Fix` (`task_a91f5a6d6cb8` / `ctx_d8081e6e91f1`) 修复后复验 **`GO`** |
| `T1-B-Part2-EvalSeed43` | `task_bbcadb23608d` / `ctx_1e23d1700a60` | **B-1**：同上 | 4 组 `12×32` `eval_seed=43` `robust` 评估 PASS |
| `T1e-B-Probes-16eps` | `task_51f9bbcc62ba` / `ctx_226ea5044d8c` | **B-1**：同上（完成后轮换关闭终端） | 9 组 `12×16` 探针完成（Suite A/C PASS，Suite B `FIDELITY_FAILED` 诚实标记） |
| `T2-B-Block1-B43D-B43H` | `task_a5802fff3c49` / `ctx_53c02b332a15` | **B-2（轮换新终端）**：Claude Code `deepseek-v4.1-flash[1M]` `max` (`auto`, `term_9fd7a4d1`) | `B43-D` & `B43-H1024` 16 项训练/评估/M2 全部 `ok=true`（完成后关闭终端） |
| `T2-B-Block2-A43D-A43H` | `task_6be70c781e80` / `ctx_34b32fe6707d` | **B-3（轮换新终端）**：Claude Code `deepseek-v4.1-flash[1M]` `max` (`auto`, `term_4b7b49ef`) | `A43-D` & `A43-H1024` 16 项训练/评估/M2 全部 `ok=true`（完成后关闭终端） |
| `T3-C1-Full-Analysis-Plots` | `task_1fa64f0e8e9a` / `ctx_aa34581d8d6a` | **C-1**：Antigravity `gemini-helium` `high` (CPU) | 全量 2 种子统计、补充表、102 项清册与 6 张 200 DPI 图表 |
| `T3-C2-F0-Videos` | `task_2ddf42ec73af` / `ctx_acb4fd342217` | **C-2**：Antigravity `gemini-4-hydrogen` `high` (CPU) | 8 段含深度画中画 F0 视频与关键帧渲染、全量解码 0 错误 |
| **`T4-Review-D`** | `task_732daf5a833a` / `ctx_1b96ec9501de` | **D（独立）**：Codex `gpt-6.3-astra` `medium` (CPU) | **`PASS_WITH_NOTES`**（0 P0；全量 32 CSV/102 文件/736 张量/69 账本/6 图/8 视频复算；全部 P1/P2 修订已落入终稿） |
| **`T4-Sci-E`** | `task_324258cd5d81` / `ctx_f254d3b8295b` | **E（独立）**：Antigravity `claude-opus-5-5` `medium` (CPU) | **归档 `REVISE_REPORT → GO`；Phase 3 `GO_WITH_GUARDRAILS`**（完整 250 行审查写毕后于末步回执触达 3p 额度限制；全部 P0/P1/W 修订已落入终稿） |

---

## 七、可复现核心命令、明确局限性与 Phase 3 门禁路线（面向 2027-01-28 目标）

### 7.1 关键可复现命令（均须先 `cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh`）
```bash
# 1. CPU 预检与配置差异锁定
CUDA_VISIBLE_DEVICES="" python artifacts/phase2b/scripts/tests/test_phase2b_cpu.py

# 2. T0 Pass-2 +6 cm 独立恢复（写入独立目标目录，不改 Phase 2A）
python artifacts/phase2b/scripts/run_phase2b_probe_pass2_recovery.py --execute

# 3. T1 因子化 clean 评估示例（使用显式变量与全新输出目录，避免覆盖已归档目录）
B42D_CKPT="experiments/phase2a/arm_b_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-30_23-49-46_g1AcpDepthTrackV1_supermimic/model_4000.pt"
python artifacts/phase2b/scripts/run_phase2b_eval.py \
  --modality depth --arm-id arm_b42_d --train-seed 42 --eval-seed 42 \
  --eval-variant physics_only_clean --episodes 32 --no-metadata-cache \
  --checkpoint "$B42D_CKPT" --out-dir "artifacts/phase2b/repro_examples/b42d_physics_clean_s42" --execute

# 4. T2 Seed-43 训练（Seg 1 -> Seg 2 续训）
python artifacts/phase2b/scripts/run_phase2b_train.py --arm arm_b43_d --mode formal --max-iters 2000 --wm-only-iters 500 --save-interval 1000 --seed 43 --execute
B43D_2000="experiments/phase2b/arm_b43_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-31_21-25-59_g1AcpDepthTrackV1_supermimic/model_2000.pt"
python artifacts/phase2b/scripts/run_phase2b_train.py --arm arm_b43_d --mode formal --max-iters 4000 --wm-only-iters 500 --save-interval 1000 --seed 43 --resume-checkpoint "$B43D_2000" --execute

# 5. T3 全量统计、补充表与 6 图（CPU）
CUDA_VISIBLE_DEVICES="" python artifacts/phase2b/scripts/analyze_phase2b.py --stage full --out-dir artifacts/phase2b/T3_analysis
CUDA_VISIBLE_DEVICES="" python artifacts/phase2b/T3_analysis/build_phase2b_supplements.py
```

### 7.2 明确边界、剩余未知与局限性
1. **`n = 2` 训练种子（42, 43）不足以作跨种子统计显著证明**，且 `clean_f0` 下单动作分岔（`310`/`812`/`746`）跨种子波动剧烈；`B` 臂 `robust` 缺口幅值对评估种子亦敏感（`es42` `-5.1/-7.4 pp` vs `es43` `-0.8/-2.7 pp`）。
2. **Group P 内部 4 类机制尚未拆分**：`physics_only_clean` 捆绑了 8 项物理/执行器 DR、执行器延迟 `delay_max_lag=4`、重置位姿/速度随机化与评估动作噪声 `0.1`，且对前视相机并非感知中性。
3. **本研究对深度在箱体/跳跃/翻越类障碍（`831/45/829/852`）上的能力无信息量**（`es42` 下两栈、两种子、两条件全为 `0/32`，`M1 831@f65` 全员 `0/32`）。
4. **`B42-D` 纯视觉障碍偏移（Suite B Design B）保真失败**，目前尚无经认证的深度纯视觉感知探针；Pass-2 `s0` 状态与地形编辑的 RNG 耦合原因尚未定位。
5. **深度潜变量 dim 41 WM 归一化失配**（`wm_z_std = 0.01743` vs 经验 `1.91464`，约 `110×`）是否影响 WM 想象质量尚未 CPU 核查。
6. **T1-b 仅在 `seed=42` 两臂完成**，`seed=43` 下 clean 缺口格局反转，因子化份额未经跨种子验证。
7. **训练期是否施加与 `robust` 评估相同的动作噪声 `0.1` / `delay_max_lag=4` / 重置范围**尚未在报告中核明；若训练未含评估动作噪声，则 `robust` 缺口部分来自未训练评估扰动。

### 7.3 Phase 3 门禁与可证伪路线建议（采纳 `T4-Sci-E` `GO_WITH_GUARDRAILS`，须外部总控批准后启动）
保持 **`RWIS α=0.5` 为 Stage 1 共享默认**；明确将 `831/45/829/852` 地板突破、RWIS `α` 调参及 2048 尺度划为 **1 月 28 日前范围之外**，严防无止境诊断：
1. **Stage 3-C（零 GPU 预检，约 ≤1 天 CPU）**：
   - `C1`：核查训练配置是否含评估 `action_noise=0.1`、`delay_max_lag=4` 与 `robust` 重置范围；
   - `C2`：从现有 CSV 产出逐动作 T1-b 分解表（核查 `c621` 是否承载主要 Group P 效应）；
   - `C3`：CPU 核查 dim-41 相对 `wm_z_std` 在回放/bf16 路径下是否引发 WM 输入异常；
   - `C4`：计算同态 `±6 cm` 障碍或相邻帧的任务相关 `Δz` 参照尺度。
2. **Stage 3-0（预注册纯评估门禁，估计约 `5.5` 卡时 GPU，约 28 组 `12×32` 评估）**：
   - `E1`：`seed=43` T1-b 复验（`B43-D` / `B43-H1024` 跑 `sensor_only_clean` + `physics_only_clean`，4 组 `≈0.7 h`）；
   - `E2`：**Group P 4 项单子因子消融**（单关动作噪声 0 / 单关执行器延迟 0 / 单关重置随机化 / 单关 8 项物理 DR，覆盖 `B42-D, B43-D, B42-H1024, B43-H1024`，16 组 `≈2.7 h`）；
   - `E3`：第 3 评估种子 `es44`（全部 8 个现有检查点 `robust`，8 组 `≈1.3 h`），使 Phase 3 主终点取 `es42/43/44` 均值。
   - **门禁 G0**：仅当 `seed=43` `physics_only_clean` 下 `B43-D − B43-H1024 ≥ -3.0 pp`（较 robust 缩窄 `≥ +4 pp`）且 `share_S < 50%` 视为 Group P 依赖复现（`G0-A`）；某单一子因子移除后关闭 `≥ 50%` 双种子均值深度−高程缺口且关闭 `≥ 50%` `c621` 缺口则锁定该子因子（`G0-B`）。
3. **Stage 3-1（单一匹配 2 种子训练干预，估计约 `8–15` 卡时 GPU，GPU 硬截止 1 月 16 日）**：
   - 按 G0 结果**仅选一项干预**（并明确标注偏离上游配方）：动作噪声主导 ⇒ **I-A**（对齐训练/想象动作噪声）；执行器延迟或物理 DR 主导 ⇒ **I-D**（仅此时启动延迟/DR 感知想象）；重置位姿主导、弥散或 G0-A 失败 ⇒ **I-R**（`depth_enc` 增加特权 `9×7` 高程辅助预测头，学习对扰动视角鲁棒的重力对齐几何特征，直击 G2）。
   - **门禁 G1（`robust` Train-6，3 评估种子均值）**：**GO** 需 `D′ − D ≥ +5 pp` 且 `c621 ≥ +12.5 pp` 在双种子均成立、Unseen-4 P1 跌幅 `≤ 0.03`、`clean_f0` Train-6 跌幅 `≤ 5 pp`；若双种子 `D′ − D < +2 pp` 则 **NO-GO**，立即停止干预并如实撰写高质量负面机制报告。
4. **Stage 3-2（条件性 `seed=44` 扩展，约 `9.5` 卡时）与 Stage 3-W（1 月 17–28 日写作、双审与交付）**：仅当 G1 为 GO 或单种子模糊且距 1 月 16 日尚余 ≥6 天时补跑 `seed=44`；1 月 21 日冻结文本，确保无论 G1 结果正负均能在 1 月 28 日前交付诚实、可辩护的完整研究成果。
