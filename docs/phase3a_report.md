# ACP Phase 3A 报告：Group P 鲁棒性缺口因子拆解、Seed-43 因子化复验、3 评估种子基线与 Phase 3B 单一匹配干预预注册

**截至 2027-01-01，Phase 3A（Orca Run `run_a676151c3c5e`，冻结基线 `ed9eee2fb32275de3b6794f25a0a712396a770cf`，`InstinctMJ` 干净 @ `bfe11a7`，`mjlab` 干净 @ `ffdc192`，Phase 0–2B 全量证据与账本只读零修改）已完成全部纯评估门禁工作：T0 零 GPU 源码/配置/维度/参照尺度诊断（C1–C4）+ 预注册协议与 4 路 Group P 严格正交拆分脚本 + 独立工程预审 `T0-Preflight-D`（Codex `gpt-6.3-astra` `medium`，3 轮复审 **`GO`**，0 P0/P1/P2）+ 7 组最小 GPU 冒烟（`7/7 PASS`）；T1 E1（`seed=43` T1-b 因子化复验，4 组）、T2 E2（Group P 4 项单因子移除消融，16 组）与 T3 E3（全部 8 个冻结检查点 `eval_seed=44` 鲁棒评估，8 组），共 **28 组正式 `12×32=384` 回合评估（`10,752` 回合，0 未完成，0 错误）**；T4 预注册门禁 G0 判定（G0 算术与分支仅使用 Train-8 与 `c621`，盲于 Unseen-4；C4 混合分组诊断的偏差披露见 §5.1）、竞争假说检验、5 张 200 DPI 视觉核验图表与 `InstinctMJ` 可行性审计；以及独立双终审：`T5-Audit-D`（[t5_final_audit_d.md](../artifacts/phase3a/T5_review/t5_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，`task_b9d864938ca1` / `ctx_edf64c076fd6`，**`PASS_WITH_NOTES`**，0 P0，全部 3 P1 + 3 P2 已修）与独立科研终审 `T5-Sci-E`（[t5_scientific_review_e.md](../artifacts/phase3a/T5_review/t5_scientific_review_e.md)，依 2027-01-01 17:19 CST 用户授权于 Opus `3p-weekly=0` 时启用的全新独立 Codex `gpt-6.3-astra` `medium` 会话，`task_984d0c1b850e` / `ctx_6135870a0d76`，**归档 `REVISE_REPORT → GO`、Phase 3B `GO_WITH_GUARDRAILS`**，全部 3 P0 + 4 P1 + 2 W 已同步落入本终稿与预注册终稿）。本阶段实验 GPU 实耗 `22,232.01 秒`（`6.1756 卡时`，含 7 组冒烟 `1.5177 h` 与 28 组正式评估 `4.6579 h`，35 条记录 `diff = 0.00 s`，`active_run = null`），项目累计实验 GPU `272,681.65 秒`（`75.7449 卡时`）；Phase 3A 服务器租用挂钟单独计为 `24,745.81 秒`（`6.8738 小时`，与实验 GPU 严格分列）。Phase 3A 严守纯评估门禁范围（零训练、零新编码器实现、零 `α` 调参、零 held-out 调优），GPU 空闲（`116 MiB`, `0%`），未经外部批准不启动 Phase 3B 训练。**

> **核心结论（诚实科研口径；深度输入仅限跟踪器 Actor `469-d`，推理期不新增任何特权输入，保留既有 Stage 1 参考接触目标与训练期 Critic/WM/Planner 特权高程组件；`eval_seed=44` 是第 3 评估种子而非第 3 训练种子，`n_train_seeds = 2` 不作跨种子统计显著证明；`clean_f0` 回合级 CI 不具推断意义；不声称完整 ACP 复现）**：
> 1. **T0 零 GPU 诊断打破三项 Phase 2B 疑团（C1–C4）**：
>    - **C1（训练 vs 鲁棒评估对齐）**：训练仿真采集的动作噪声（名义 `0.1` 按 `sm_action_scale / 0.25` 缩放至 `0.1403–0.2190`，L2 `0.8657`）实为鲁棒评估各向同性 `0.1000`（L2 `0.4796`）的 **`1.403×–2.190×`**（均值 `1.788×`），而 WM 想象期 `imagine_action_noise = 0.0`（无裁剪）；全部 8 项物理 DR、`delay_max_lag = 4`、`xi_dim = 110`、重置范围、里程计及 7 级 D435i 相机管线在训练与鲁棒评估间完全一致。（注：E2 评估开关无法检验训练期采集/想象噪声失配作为训练干预的效果。）
>    - **C3（重要纠偏：证伪 Phase 2B dim-41 110× 归一化坍缩）**：发现 Phase 2B T1-d/T4 脚本遗漏了 `ParallelLayer` 末尾追加的 `nn.ELU(alpha=1.0)`（`parallel_layer.py:77-85`，CPU 逐位验证 `max|diff| = 0.0`）。在真实 ELU 输出下，`B42-D` dim 41 实为饱和在 `-0.9922` 的普通饱和单元，`emp_std / wm_z_std = 0.01776 / 0.01743 =` **`1.019×`**（绝非 `48.15× / 110×` 失配）；全部 4 个深度臂均存在 1–2 个 ELU 饱和单元，`bf16` 与 `fp32` 编码差异仅 `0.41%–0.44% ||wm_z_std||₂`，排除了 dim-41 110× 尺度坍缩（饱和本身、罕见右尾 `+8.7–10.8σ` 偏移与想象滚动误差留待描述记录）。
>    - **C4（描述性背景：真实 ELU 下的任务相关 `Δz` 参照尺度；不用于干预选型）**：在既有数据上，活体 D435i 噪声引起的 `B42-D` 潜变量偏移（`0.3046 ||wm_z_std||₂`；`B43-D` `0.2754`）为 20 ms 运动步长（`0.0845–0.0969`）的 `3.14×–3.60×`、Pass-2 3 cm 障碍位移（Elev-7 `0.1030–0.1057` / Elev-nz `0.1202–0.1234`）的 `2.47×–2.96×`、100 ms 运动跨度（`0.3121`）的 `0.98×`、T1-e 12 cm 障碍位移（`qpos/qvel=0`：`0.2610 / 0.3655`）的 `0.83×–1.17×`；Flat-5 阴性对照严格 `0.00e+00`。**重要边界与透明披露**：C4 的 `Elev-7` 含未见动作 `829/852`（`Elev-nz` 含 `829`，`Flat-5` 含 `674/746`），且运动 8 帧噪声比较与静态回填 `s0` 障碍位移分布不同、Pass-2 缺直接 `qpos/qvel` 校验、范数本身不能证明动作敏感度或几何可解码性；故 C4 **严格归入描述性背景，移出干预选型依据**（详见 §5.1）。
>    - **C2（逐动作 T1-b 归因）**：`c621` 是 `B42-D` `physics_only_clean` 深度增益（`+16.02 pp`）的单动作最大项（`+5.47 pp` Train-8，占比 `34.15%`），但**不占多数**（另 `65.85%` 来自 `c62/c310/c636/c812`）；在 `B42` `physics_only_clean` 的 `+5.47 pp` 缺口收窄中，`c621` 贡献 `+3.52 pp`（`64.29%` 真追平），`c310` 因 `B42-H` 下跌 `-31.25 pp` 单独贡献 `+6.64 pp`（`121.43%`），而 `c812/c62` 差距反向扩大。
> 2. **T1 E1 — Seed-43 因子化复验与门禁 G0-A 明确 `FAIL`**：
>    - 在 `seed=43`（`eval_seed=42`，Train-8 P2）上：`B43-D` `robust 23.83% → sensor_only_clean 22.66% (-1.17 pp, share_S = -13.64%) → physics_only_clean 33.98% (+10.16 pp) → clean_f0 32.42% (+8.59 pp)`；而 `B43-H1024` `robust 31.25% → sensor_only_clean 35.55% (+4.30 pp) → physics_only_clean 54.69% (+23.44 pp) → clean_f0 58.98% (+27.73 pp)`。
>    - 关闭 Group P 后，`B43-D − B43-H1024` 差距**并未收窄，反而扩大至 `2.79×`（Train-8: `-7.42 → -20.70 pp`, `narrow = -13.28 pp` `[-20.31, -6.25]`）与 `2.36×`（Train-6: `-11.46 → -27.08 pp`, `narrow = -15.625 pp` `[-24.48, -6.25]`）**。**预注册门禁 G0-A 明确 `FAIL`**（证伪“移除 Group P 可跨种子稳定消除深度差距”；注意 Group P 依赖仍可存在但跨种子方向相反）。
> 3. **T2 E2 — Group P 四路单因子消融与门禁 G0-B 全员 `FAIL`（区分通用鲁棒增益 vs 跨栈收窄 + `s0` 配对约束）**：
>    - 全部 4 项单因子移除均未同时达到 G0-B `≥ 50%` 双重门槛（双种子均值 Train-8 / `c621` 闭合率；`s0` 审计覆及 E2/E3 24 组，不外推至 E1）：
>      - `no_action_noise`（**臂内初态 `s0` `qpos/qvel` 逐位相等 `0.0/0.0`，后续 RNG/轨迹未验**）：Train-8 **`46.88%`**（`narrow +2.93 pp`，距 50% 仅差 `512` 回合中的 1 个净成功）、`c621` **`6.25%`** → **FAIL**；
>      - `no_actuator_delay`（**臂内初态 `s0` 逐位相等 `0.0/0.0`，后续 RNG/轨迹未验**）：Train-8 **`46.88%`**（`narrow +2.93 pp`）、`c621` **`37.50%`** → **FAIL**；
>      - `no_reset_rand`（**`s0` 未配对，因果声明受限**）：Train-8 **`12.50%`**（通用鲁棒增益 `Δ_D +11.72` vs `Δ_H +10.94 pp`，`s42 +130.8%` vs `s43 -68.4%`）、`c621` **`68.75%`** → **FAIL**；
>      - `no_physics_dr`（**`s0` 未配对，因果声明受限**）：Train-8 **`15.62%`**（通用鲁棒增益 `Δ_D +6.64` vs `Δ_H +5.66 pp`，`s42 +61.5%` vs `s43 -15.8%`）、`c621` **`100.00%`** → **FAIL**。
>    - **多动作缺口格局**：`c621` 并非唯一短板；`c621`（`-25.00 pp`）、`c62`（`-21.88 pp`）与 `c812`（`-12.50 pp`）共同分担深度缺口，且在 `B43` 3 评估种子均值上 `c62`（`-18.75 pp`）与 `c812`（`-18.75 pp`）均超过 `c621`（`-13.54 pp`）。
> 4. **T3 E3 — 3 评估种子（`es42/43/44`）鲁棒基线（`n_train_seeds = 2`）**：
>    - 跨 2 训练种子 × 2 RWIS × 3 评估种子共 12 个单元，`RWIS α=0.5` 在 12/12 单元均提升 Train-8（深度 3 评估种子均值 `+9.11 pp (s42) / +6.64 pp (s43)`），持续支持维持 `α=0.5` 共享默认。
>    - 3 评估种子均值 `B` 臂（`α=0.5`）深度−高程差：**`B42` Train-6 `+0.00 pp`（`227/576 vs 227/576`；Train-6 三次评估：`es42 -5.73, es43 +2.08, es44 +3.65`；Train-8 `-2.08 pp`）**，而 **`B43` Train-6 `-8.33 pp`（`195/576 vs 243/576`；Train-6 三次点估计均为负：`es42 -11.46, es43 -4.17` [条件 95% CI `-11.98, +4.17`]`, es44 -9.38`，三次均值未过 `-6.0 pp` NI 点估计门槛；Train-8 `-5.73 pp`，最差有效动作 `c812/c62 = -18.75 pp`）**。
> 5. **Phase 3B 单一匹配干预预注册建议：`GO_WITH_GUARDRAILS (I-R)`（仅凭训练动作与架构论证；训练期特权 `9×7` 高程辅助头，推理期不新增 Actor 输入，严格匹配续训、安全否决优先与早停）**：
>    - **盲性透明披露**：G0 算术与分支（`G0-A FAIL` / `G0-B FAIL` → `ASSESS_I-R_OR_NO_GO`）**仅使用 Train-8 与 `c621`**；初版书面理由曾引用含未见动作的 C4 混合指标，现予公开披露并将 C4 移作描述性背景，**独立地仅凭训练动作实证（`B43` 关闭 Group P 后在 `c812/c62` 仍大幅落后，双种子在 `c621/c62/c812` 上鲁棒全负）与网络架构（`depth_enc` 缺乏直接局部高程监督）**将 **I-R** 论证为合理的待验假说（`plausible testable hypothesis`，不作唯一因果宣称）。
>    - **锁定工程合同（已吸纳 `T5-Audit-D` 与 `T5-Sci-E` 全部护栏）**：在 `setup_training()` 内（`self.ac` 外）为 `z_recon = encode_depth(recon_in, amp=True)` 挂载 `HeightScanAuxHead(64→128→63)`（`16,447` 参数，`opt_wm` + sidecar 持久化），以固定 `SmoothL1Loss(beta=0.1, reduction="mean")` 在 `(pred_h - h_tgt) / 0.25`（`aux_height_weight = 1.0`）上监督 **1 步前瞻无噪 `s1` `9×7` `tracker_height_scan`**；**`h_tgt` 计算与有限性校验置于 CUDA Graph 捕获之外**并通过静态图输入缓冲区喂入，推理期 Actor 严格保持 **`469-d`（不新增任何推理输入，保留既有参考接触目标与训练期特权组件）**。
>    - **匹配训练、完备评估矩阵、安全优先判定与预算**：全新双种子深度臂 `D′42 / D′43` 严格匹配归档 **`0→2000 → 同臂续训 → 4000`** 流程（隔离头部初始化 RNG、对齐预热/WM-only/优化器/回放重填）；锁定 **10 组终轮评估**（每种子 `robust es42/43/44` + 描述性 `physics_only_clean es42` + `clean_f0 es42`，若对齐中点再加 2 组 `eval_2000`，不做中期选模）；全流程（含 15 轮冒烟、续训与全量评估）估计 **`5.5–8.5 GPU-h`（视实测冒烟吞吐与 1 月 16 日截止期而定，受 `≤ 9.0 GPU-h` Stage 3-1 上限约束）**；采用完备**安全否决优先**的 G1 判定优先级（双种子 `< +2 pp` 止步；任意安全违规即 `SAFETY_VETO_NO_GO`；双种子全过且安全无损方为 `G1_GO`）。**未经外部验收批准严禁启动 Phase 3B 训练。**

---

## 一、T0 零 GPU 诊断与预注册协议锁定（C1–C4 + `T0-Preflight-D` 3 轮门禁 + 7 组冒烟）

### 1.1 C1–C4 零 GPU 源码、权重与潜变量审计总表
全部诊断严格在 `CUDA_VISIBLE_DEVICES=""` 下基于真实 `InstinctMJ` (`bfe11a7`) 源码、8 组冻结 iter-4000 权重与既有 NPZ/CSV 产出，详见 [T0_cpu_diag/](../artifacts/phase3a/T0_cpu_diag/)：

| 诊断项 | 核心实证结果 | 机制边界与对 Phase 3 的意义 |
|---|---|---|
| **C1：训练 vs 鲁棒评估对齐** ([c1_train_vs_eval_audit.md](../artifacts/phase3a/T0_cpu_diag/c1_train_vs_eval_audit.md)) | 训练仿真采集按 `0.1 × sm_action_scale / 0.25` 施加各向异性动作噪声（`0.1403–0.2190`，L2 `0.8657`），为鲁棒评估各向同性 `0.1000`（L2 `0.4796`）的 **`1.403×–2.190×`**；WM 想象 `imagine_action_noise = 0.0`（无裁剪）；8 项物理 DR、`delay_max_lag=4`、`xi_dim=110`、重置范围、里程计与 7 级 D435i 相机管线 18/18 一致；`ac.std` 全员为未更新的 `1.0` | 排除“评估动作噪声 `0.1` 是未训练扰动”的猜想；证实采集与想象存在真实噪声失配（注：E2 评估开关仅测评估期动作噪声，不检验训练期想象注入作为训练干预） |
| **C2：逐动作 T1-b 归因** ([c2_per_clip_t1b_report.md](../artifacts/phase3a/T0_cpu_diag/c2_per_clip_t1b_report.md)) | `c621` 占 `B42-D` `physics_only_clean` 深度增益（`+16.02 pp`）的 **`34.15%`**（`+5.47 pp`，非多数，另 `65.85%` 来自 `c62/c310/c636/c812`）；在 `B42` `physics_only_clean` 的 `+5.47 pp` 缺口收窄中，`c621` 贡献 `+3.52 pp`（`64.29%` 真追平），`c310` 因 `B42-H` 下跌 `-31.25 pp` 贡献 `+6.64 pp`（`121.43%`），`c812`（`-3.52 pp`）与 `c62`（`-1.17 pp`）反向拉大差距 | 严格区分了 `c621` 对深度绝对增益（`+5.47 pp`）与对跨栈收窄（`+3.52 pp`）的贡献，避免单看 `B42` 宏观数受 `c310` 分岔误导 |
| **C3：dim-41 与 `bf16` 审计** ([c3_dim41_wm_audit.md](../artifacts/phase3a/T0_cpu_diag/c3_dim41_wm_audit.md)) | **重大纠偏**：`ParallelLayer` 在 `Conv2dHeadModel` 末尾附加 `nn.ELU(alpha=1.0)`（`parallel_layer.py:77-85`，`max\|diff\|=0.0`），Phase 2B T1-d/T4 遗漏该层。真实 ELU 下，`B42-D` dim 41 `wm_z_std=0.01743` vs `emp_std=0.01776`（**`1.019×`**，饱和神经元）；4 深度臂各有 1–2 个 ELU 饱和单元，`bf16` vs `fp32` 差仅 `0.41%–0.44% \|\|wm_z_std\|\|₂` | 证伪 110× 尺度坍缩与 `bf16` 爆炸；饱和现象、罕见右尾 `+8.7–10.8σ` 偏移与想象滚动误差留待描述性记录 |
| **C4：描述性参照尺度 `Δz`** *(不用于选型)* ([c4_task_delta_z_scale.md](../artifacts/phase3a/T0_cpu_diag/c4_task_delta_z_scale.md)) | 真实 ELU 下 `B42-D` 活体 D435i 噪声 `0.3046 \|\|wm_z_std\|\|₂`（`B43-D 0.2754`）为 20 ms 步长（`0.0845–0.0969`）的 `3.14×–3.60×`、Pass-2 3 cm 位移（`0.1030–0.1234`）的 `2.47×–2.96×`、100 ms 步长（`0.3121`）的 `0.98×`、T1-e 12 cm 位移（`qpos/qvel=0`：`0.2610/0.3655`）的 `0.83×–1.17×`；Flat-5 全 `0.00e+00` | **严格描述性背景**：`Elev-7` 含未见 `829/852`（`Elev-nz` 含 `829`，`Flat-5` 含 `674/746`），动/静帧分布不同、Pass-2 缺 `qpos/qvel`、范数不代表动作敏感度或几何可解码性，**不作为 Phase 3B 选型依据** |

### 1.2 冻结检查点锁定、4 路 Group P 正交拆分与 `T0-Preflight-D` 3 轮门禁
- **冻结输入与只读锁（[frozen_checkpoints_and_baselines.json](../artifacts/phase3a/T0_protocol/frozen_checkpoints_and_baselines.json)）**：全部 8 个 `model_4000.pt` + 8 个 `acp_state_4000.pt`（Phase 2A 4 臂 + Phase 2B 4 臂）、28 组复用 `eval_4000` 基线 CSV（各 `384` 行、0 未完成）、数据集 `metadata.yaml`（`815` 地形，SHA-256 `8397b2b1…000d`）、`eval_tracker.py`（SHA-256 `9a562aa5…46e`）与 Phase 2B 账本（SHA-256 `d5eaa355…e2e`）均 100% 校验锁定。
- **锁定动作集（与 Phase 2B 逐位一致）**：Train-8 `[636, 310, 621, 812, 45, 831, 846, 62]`（始终报告）；Train-6（去 `831/846`）`[636, 310, 621, 812, 45, 62]`（敏感性与 Phase 3B G1 主终点）；Unseen-4 `[746, 674, 829, 852]`（盲于 G0 算术与分支）；地板描述性动作 `[45, 829, 852]`（永不静默剔除，按端点各自成员剔除地板后构成最差有效动作检验集；`831` 与 `846` 为锁定的 Train-6 排除集，其中 `831` 实证同处近零地板）。
- **4 路 Group P 正交拆分与 `T0-Preflight-D` 独立门禁（[eval_variant_config_diff_p3a.json](../artifacts/phase3a/T0_protocol/eval_variant_config_diff_p3a.json)、[t0_preflight_audit_d.md](../artifacts/phase3a/T0_protocol/t0_preflight_audit_d.md)）**：CPU 验证 `no_action_noise`（1 键）、`no_actuator_delay`（1 键）、`no_reset_rand`（3 键）与 `no_physics_dr`（8 键）两两互斥且并集精确等于全部 13 项 Group P 键，且完全不触动 Group S。独立工程审计员 `T0-Preflight-D`（Codex `gpt-6.3-astra` `medium`）经 3 轮审查拦截并验证修复了全部 P0/P1/P2，于第 3 轮签发 **`GO`（0 P0/P1/P2，12/12 CPU 测试通过）**。
- **7 组最小 GPU 冒烟（[smoke_summary.md](../artifacts/phase3a/T0_smoke/smoke_summary.md)）**：`2` 动作（`636, 621`）× `2` 回合 × 7 组全过（`7/7 PASS`，`1.5177 GPU-h`），实证 `no_actuator_delay` 与 `no_physics_dr` 的 `xi_mean/xi_scale` 逐位精确还原、`eval_seed=44` 5/5 阶段覆盖生效且 `s0` 异于 `es42`，并实证 `s0` 初态规律（`no_action_noise`/`no_actuator_delay` 臂内 `0.0/0.0`，`no_reset_rand`/`no_physics_dr` 偏移）。

---

## 二、T1 E1：Seed-43 因子化复验与门禁 G0-A 判定（`12×32`, `eval_seed=42`）

详见 [e1_factorized_2seed_table.csv](../artifacts/phase3a/T4_analysis/e1_factorized_2seed_table.csv)（严格固定检查点分层 bootstrap 95% CI，`n_boot=4000`；`clean_f0` 回合级 CI 不具推断意义；**分母守卫**：`share_S` 要求 `Δ_total ≥ 5.0 pp`，`closure` 要求基准缺口 `-g(robust) ≥ 2.0 pp`，否则标 `UNDEFINED / AMBIGUOUS` 绝不判通过）：

| 训练种子与集合 | 实验臂 | `robust` P2 | `sensor_only_clean` P2 | `physics_only_clean` P2 | `clean_f0` P2 | `g(robust)` | `g(phys_clean)` | `narrow(phys_clean)` `[95% CI]` | `closure(phys_clean)` | `share_S(D)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`seed=42` Train-8** | `B42-D / H` | `27.73 / 32.81` | `28.91 / 36.72` | `43.75 / 43.36` | `49.22 / 38.28` | `-5.08 pp` | `+0.39 pp` | `+5.47 pp` `[-1.56, +12.50]` | `+107.69%` | `+5.45%` |
| **`seed=43` Train-8 (G0-A)** | **`B43-D / H`** | **`23.83 / 31.25`** | **`22.66 / 35.55`** | **`33.98 / 54.69`** | **`32.42 / 58.98`** | **`-7.42 pp`** | **`-20.70 pp`** | **`-13.28 pp`** `[-20.31, -6.25]` | **`-178.95%`** | **`-13.64%`** |
| `seed=42` Train-6 | `B42-D / H` | `36.98 / 42.71` | `38.02 / 46.35` | `58.33 / 56.77` | `64.06 / 49.48` | `-5.73 pp` | `+1.56 pp` | `+7.29 pp` `[-2.08, +17.19]` | `+127.27%` | `+3.85%` |
| **`seed=43` Train-6** | **`B43-D / H`** | **`30.21 / 41.67`** | **`29.69 / 47.40`** | **`44.79 / 71.88`** | **`43.23 / 75.52`** | **`-11.46 pp`** | **`-27.08 pp`** | **`-15.625 pp`** `[-24.48, -6.25]` | **`-136.36%`** | **`-4.00%`** |
| `seed=43` Unseen-4 *(描述)* | `B43-D / H` | `1.56 / 7.03` | `1.56 / 11.72` | `5.47 / 22.66` | `14.84 / 22.66` | `-5.47 pp` | `-17.19 pp` | `-11.72 pp` | `-214.29%` | `0.00%` |

- **Gate G0-A 严格判定（`seed=43`, Train-8, `es42`）**：**`FAIL`**。
  1. $g(\text{physics\_only\_clean}) = -20.703125\text{ pp} < -3.0\text{ pp}$ → **FAIL**；
  2. $\text{narrow}(\text{physics\_only\_clean}) = -13.28125\text{ pp} < +4.0\text{ pp}$ → **FAIL**；
  3. $\text{share}_S(B43\text{-D}) = -1.171875 / +8.59375 = -13.64\% < 50\%$（分母 $+8.59375 \ge 5.0\text{ pp}$ 有效，`DEFINED`）→ 仅此子项通过；评估期去传感器噪声对深度在双种子上**无一致增益**（`+1.17 / -1.17 pp`，条件 CI 均跨零），且在双种子均扩大 `D−H` 差距（`-2.73 / -5.47 pp`）。
- **核心科学解读**：关闭 Group P 后，`B43-D` 仅增 `+10.16 pp`（Train-6 `+14.58 pp` `[+8.85, +20.83]`），而 `B43-H1024` 跃升 **`+23.44 pp`**（Train-6 `+30.21 pp`），`B43` 差距扩大至 **`2.79×`（Train-8）与 `2.36×`（Train-6）**；且 `B42` 的 `+5.47 pp` 收窄其条件 95% CI 亦跨零（`[-1.56, +12.50]`）。逐动作显示 `B43 physics_only_clean` 下尽管 `c621` 双双达 `100%`，但 `c812`（`-87.50 pp`）、`c62`（`-40.62 pp`）与 `c310`（`-34.38 pp`）上深度大幅落后。G0-A 拒绝了“关闭 Group P 可稳定挽救深度差距”的假说（Group P 依赖仍可很强，但跨种子方向相反）。

![Phase 3A T1 E1 双种子因子化 clean 复验与 Gate G0-A 判定](../artifacts/phase3a/T4_analysis/fig1_e1_t1b_2seed_replication.png)
*注：图 1C 中 `clean_f0` 的误差棒仅作可视化展示，因 `clean_f0` 近确定性单动作分岔，回合级 bootstrap CI 不具推断意义。*

---

## 三、T2 E2：Group P 四路单因子消融、门禁 G0-B 与多动作归因（`16` 组，`eval_seed=42`）

详见 [e2_group_p_split_macro_table.csv](../artifacts/phase3a/T4_analysis/e2_group_p_split_macro_table.csv)、[e2_group_p_split_per_clip_table.csv](../artifacts/phase3a/T4_analysis/e2_group_p_split_per_clip_table.csv)、[e2_failure_modes_table.csv](../artifacts/phase3a/T4_analysis/e2_failure_modes_table.csv) 与 [s0_pairing_audit.csv](../artifacts/phase3a/T4_analysis/s0_pairing_audit.csv)（**分母守卫**：闭合率要求基准缺口 `-g(robust) ≥ 2.0 pp`，如 `c636` 基准缺口 `1.5625 pp < 2.0 pp` 标 `UNDEFINED`；`s0_pairing_audit.csv` 24 行覆及 E2/E3，不外推至 E1）：

### 3.1 宏观双种子分解：通用鲁棒增益（`Δ_D, Δ_H`）vs 跨栈缺口收窄（`narrow / closure`）

| 移除子因子（臂内初态 `s0` 审计） | 集合 | `s42 Δ_D / Δ_H` (pp) | `s43 Δ_D / Δ_H` (pp) | 双种子均值 `Δ_D / Δ_H` | 双种子均值 `narrow` | `s42 / s43 / 双种子闭合率` | Gate G0-B |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`no_action_noise`** *(初态 `qpos/qvel` 相等 `0.0/0.0`，后续 RNG 未验)* | Train-8 | `+2.34 / +0.00` | `+4.30 / +0.78` | `+3.32 / +0.39` | **`+2.93 pp`** | `46.2% / 47.4% / 46.88%` | **FAIL** |
| **`no_action_noise`** *(初态相等)* | `c621` | `+15.62 / +6.25` | `-6.25 / +0.00` | `+4.69 / +3.12` | `+1.56 pp` | `33.3% / -28.6% / 6.25%` | **FAIL** |
| **`no_actuator_delay`** *(初态 `qpos/qvel` 相等 `0.0/0.0`，后续 RNG 未验)* | Train-8 | `+3.91 / +1.95` | `+3.12 / -0.78` | `+3.52 / +0.59` | **`+2.93 pp`** | `38.5% / 52.6% / 46.88%` | **FAIL** |
| **`no_actuator_delay`** *(初态相等)* | `c621` | `+21.88 / +6.25` | `+3.12 / +0.00` | `+12.50 / +3.12` | `+9.38 pp` | `55.6% / 14.3% / 37.50%` | **FAIL** |
| **`no_reset_rand`** *(未配对 `Δqpos=0.10`, 因果受限)* | Train-8 | `+12.11 / +5.47` | `+11.33 / +16.41` | **`+11.72 / +10.94`** | `+0.78 pp` | `130.8% / -68.4% / 12.50%` | **FAIL** |
| **`no_reset_rand`** *(未配对)* | `c621` | `+34.38 / +15.62` | `+37.50 / +21.88` | `+35.94 / +18.75` | `+17.19 pp` | `66.7% / 71.4% / 68.75%` | **FAIL** |
| **`no_physics_dr`** *(未配对 `Δqpos=0.20`, 因果受限)* | Train-8 | `+7.03 / +3.91` | `+6.25 / +7.42` | **`+6.64 / +5.66`** | `+0.98 pp` | `61.5% / -15.8% / 15.62%` | **FAIL** |
| **`no_physics_dr`** *(未配对)* | `c621` | `+34.38 / +3.12` | `+18.75 / +0.00` | `+26.56 / +1.56` | `+25.00 pp` | `111.1% / 85.7% / 100.00%` | **FAIL** |

*敏感性参考（Train-6 双种子闭合率，不能替代预注册 Train-8 门槛）*：`no_action_noise 39.39%`、`no_actuator_delay 54.55%`（但 `c621` 仅 `37.50%` 且 Train-8 `46.88%`）、`no_reset_rand 21.21%`、`no_physics_dr 27.27%`。**重要机制与分支说明**：`no_reset_rand`（`+11.72` vs `+10.94 pp`）与 `no_physics_dr`（`+6.64` vs `+5.66 pp`）在宏观上主要带来**通用鲁棒增益**且跨种子收窄变号，但对特定动作 `c621` 仍分别带来 `68.75% / 100.00%` 闭合；`no_action_noise` 与 `no_actuator_delay` 仅距 Train-8 50% 门槛差 `512` 合并回合中的 1 个净成功（`46.875%`），但 `c621` 远不及格（`6.25% / 37.50%`）。四项未过联合门槛仅表示**按预注册分支排除 `I-A` 与 `I-D`**，不声称这些因子零因果效应（尤其对初态未配对项）。

![Phase 3A T2 E2 Group P 四路单因子消融：通用鲁棒增益 vs 跨栈缺口闭合](../artifacts/phase3a/T4_analysis/fig2_e2_group_p_split_macro_and_c621.png)

### 3.2 逐动作归因、严格成功率与失败模式（否定“`c621` 独占缺口”叙事）
- **多动作共享缺口**：尽管在 `robust es42` 净 Train-8 缺口（`-6.25 pp`）上 `c621` 的加权贡献（`-25.00 / 8 = -3.125 pp`）因 `c310` 正向抵消（`+1.172 pp`）而名义占 `50.0%`，但 `c62`（`-21.88 pp`，加权 `-2.734 pp`，`43.75%`）与 `c812`（`-12.50 pp`，加权 `-1.563 pp`，`25.0%`）同样构成核心短板；在 `B43` 3 评估种子均值上，`c62`（`-18.75 pp`）与 `c812`（`-18.75 pp`）均超过 `c621`（`-13.54 pp`）。动作 `45` 在 `no_action_noise` 下收窄 `0.00 pp`（`no_actuator_delay` 为 `+1.56 pp`）；地板集合 `{45, 829, 852}` 与 Train-6 排除集 `{831, 846}` 明确分列（其中 `831` 实证同处 `0/32` 地板）。
- **失败模式与严格差（池化描述）**：深度臂几乎无非严格漂移（`P2 − strict` 在 `B42-D / B43-D robust` 仅 `0.39 / 1.17 pp`，低于高程 `3.12 / 3.12 pp`）。按每臂全量 256 个 Train-8 回合统计（复合终止标志可重叠），深度失败以 `foot_pos_too_far`（`33.6% / 35.2%`）、`base_xy_too_far`（`19.9% / 25.4%`）与 `base_pos_too_far`（`16.8% / 19.1%`）为主，两深度臂 Train-8 池化失败中位帧均为 **`48`（`0.96 s`）**（注：系全 8 动作池化中位数，不直接推断单动作或特定障碍阶段时序）。

![Phase 3A T2 E2 全部 12 动作热图与严格成功率/进度分解](../artifacts/phase3a/T4_analysis/fig3_e2_per_clip_heatmap_and_failure_modes.png)

---

## 四、T3 E3：全部 8 个冻结检查点 `eval_seed=44` 评估与 3 评估种子鲁棒基线

详见 [e3_three_eval_seed_macro_table.csv](../artifacts/phase3a/T4_analysis/e3_three_eval_seed_macro_table.csv) 与 [e3_three_eval_seed_ni_table.csv](../artifacts/phase3a/T4_analysis/e3_three_eval_seed_ni_table.csv)（**显式边界：`eval_seed=44` 为第 3 评估种子，非第 3 训练种子，`n_train_seeds = 2` 不作跨种子统计显著证明**；8 组 `es44` 实证异于 `es42` 且同模态内 4 臂初态逐位相等）：

| 训练种子 | 对比配对 (`D − H`) | 动作集 | `es42` (pp) | `es43` (pp) | `es44` (pp) | **3 评估种子均值 `ΔP2` (pp)** | 均值 `Δstrict` (pp) | 均值 `ΔP1` | 最差有效动作 *(去地板 `{45}`)* | NI 点估计 |
|---|---|---|---|---:|---:|---:|---:|---:|---|:---:|
| `42` | **`B` (`α=0.5`)** | **Train-6** | `-5.73` | `+2.08` | `+3.65` | **`+0.00`** (`227/576 vs 227/576`) | `+2.43` | `+0.0254` | `c621` (`-9.38 pp`) | 点过 *(非统计证明)* |
| `42` | **`B` (`α=0.5`)** | **Train-8** | `-5.08` | `-0.78` | `-0.39` | **`-2.08`** | `+1.82` | `-0.0020` | `c846` (`-16.67 pp`, 双侧 0 严格) | 点过 *(非统计证明)* |
| `42` | `A` (`α=0.0`) | Train-6 / T8 | `-11.46 / -8.59` | `-11.98 / -8.98` | `-9.90 / -7.42` | `-11.11 / -8.33` | `-10.24 / -7.68` | `-0.0838 / -0.0641` | `c636` (`-26.04 pp`) | **FAIL** |
| **`43`** | **`B` (`α=0.5`)** | **Train-6** | **`-11.46`** | **`-4.17`** `[-11.98,+4.17]` | **`-9.38`** | **`-8.33`** (`195/576 vs 243/576`) | **`-4.86`** | **`-0.0361`** | **`c812/c62` (`-18.75 pp`)** | **FAIL** |
| **`43`** | **`B` (`α=0.5`)** | **Train-8** | `-7.42` | `-2.73` | `-7.03` | **`-5.73`** | `-3.65` | `-0.0246` | `c812/c62` (`-18.75 pp`) | 点过 *(T6 FAIL)* |
| `43` | `A` (`α=0.0`) | Train-6 / T8 | `-6.77 / -5.47` | `-5.73 / -5.47` | `-5.21 / -4.30` | `-5.90 / -5.08` | `-6.25 / -4.69` | `-0.0469 / -0.0415` | `c621` (`-20.83 pp`) | 点过 *(单种子 CI 败)* |

- **3 评估种子关键发现**：（1）RWIS 在 12/12 单元全正（深度 3 评估种子 Train-8 均值增益 `s42 +9.11 pp`、`s43 +6.64 pp`；Train-6 `+11.98 / +7.99 pp`），维持 `RWIS α=0.5` 默认决策；（2）`B42` Train-6 均值 `+0.00 pp` 系 `c310`（`+20.83 pp`）等正向增益抵消 `c621/c62/c812` 负差所致，`B43` Train-6 三次点估计均为负（`es43` 为 `-4.17 pp`，条件 95% CI `[-11.98, +4.17]`，三次均值 `-8.33 pp` 未过 `-6.0 pp`）；四项 B 臂点估计仅 `B43 Train-6` 未过，但既不构成联合 NI 通过，亦不代表跨种子一致缺口；（3）描述性 Unseen-4 3 评估种子均值（不用于选型）：`B42-D 3.91%` vs `B42-H1024 16.41%`（交互 `-9.90 pp`）；`B43-D 2.60%` vs `B43-H1024 8.59%`（交互 `-0.52 pp`）。

![Phase 3A T3 E3 3 评估种子鲁棒基线与跨栈 NI 对比](../artifacts/phase3a/T4_analysis/fig4_e3_three_eval_seed_stability.png)

![Phase 3A T0 C1/C4 诊断摘要与 E2 初态 s0 配对矩阵](../artifacts/phase3a/T4_analysis/fig5_t0_cpu_and_s0_pairing_summary.png)

---

## 五、竞争假说甄别、盲性披露与 Phase 3B 单一匹配干预预注册（`GO_WITH_GUARDRAILS`: I-R）

完整中英文预注册协议与源码溯源见 [phase3b_intervention_preregistration.md](../artifacts/phase3a/T4_analysis/phase3b_intervention_preregistration.md) 与 [phase3b_intervention_preregistration.json](../artifacts/phase3a/T4_analysis/phase3b_intervention_preregistration.json)（已全部吸收 `T5-Audit-D` 3 P1 + 3 P2 与 `T5-Sci-E` 3 P0 + 4 P1 + 2 W 修订）：

### 5.1 盲性偏差透明披露与竞争假说判决
- **盲性透明披露（`T5-Sci-E` P0-1）**：G0 门禁算术与分支（`G0-A FAIL` / `G0-B FAIL` → `ASSESS_I-R_OR_NO_GO`）**仅使用了 Train-8 与 `c621`**，未受任何 held-out 指标影响；但初版书面选型理由曾引用 C4 的 `2.5–3.0×` 混合分组诊断（`Elev-7` 含未见动作 `829/852`，`Elev-nz` 含 `829`，`Flat-5` 含 `674/746`）。现公开披露该偏差，将 C4 移作描述性背景，并**独立地仅凭训练动作实证与网络架构**论证 I-R 候选（保留原始记录不作事后完全盲性宣称）。
- **竞争假说综合判决**：

| 假说 | 核心证据 | 判决 |
|---|---|---|
| (a) 评估期 D435i 传感器噪声主导 | `E1` `share_S = +5.45% (s42) / -13.64% (s43)`；去噪对深度无一致增益且双种子扩大 `D−H` | **证伪（非评估期主因）** |
| (b) 评估动作噪声（`I-A` 分支） | `C1` 训练采集噪声反高于评估 `1.4–2.2×`；`E2` `no_action_noise` 闭合 `46.88%` T8 / `6.25%` `c621` | **按预注册 G0-B 排除分支** |
| (c) 执行器延迟（`I-D` 延迟分支） | `E2` `no_actuator_delay` 闭合 `46.88%` T8 / `37.50%` `c621` | **按预注册 G0-B 排除分支** |
| (d) 重置位姿随机化 | `E2` `no_reset_rand`（初态未配对）带来通用增益 `+11.72/+10.94 pp`，T8 闭合 `12.50%`（`c621` `68.75%`） | **按预注册 G0-B 排除分支（通用增益）** |
| (e) 8 项物理 DR（`I-D` DR 分支） | `E2` `no_physics_dr`（初态未配对）`c621` `100%` 但 T8 仅 `15.62%`（`s43` 扩大 `-15.8%`） | **按预注册 G0-B 排除分支** |
| (f) dim-41 110× 坍缩 / `bf16` | `C3` 真实 ELU 下 `emp/wm = 1.019×`，`bf16` 差仅 `0.41%–0.44%` | **证伪 110× 尺度坍缩** |
| **(g) `depth_enc` 缺乏局部几何监督（`I-R` 候选）** | **仅凭训练动作与架构**：(1) `runner.py:960-982` 中 `z0/z_tgt` 均 detached，`depth_enc` 仅借可微清洁深度重建 `z_recon` 获得直接梯度（无直接局部高程目标）；(2) 关 Group P 后 `B43-D` 仍在 `c812/c62` 上大幅落后高程（`-87.5 / -40.6 pp`，Train-8 `-20.70 pp`）；(3) 双种子在 `c621/c62/c812` 上鲁棒全负。（注：视野遮挡、视角偏移、策略学习、特权 WM 上下文、动力学误差与训练方差仍为竞争解释；I-R 成功仅证明该训练包有效，失败亦不穷尽表征问题。） | **合理的待验假说（`plausible testable hypothesis`）→ `GO_WITH_GUARDRAILS (I-R)`** |

### 5.2 锁定的 Phase 3B I-R 精确工程合同、匹配对照、完备安全优先门禁与预算
- **决策与偏离标注**：**`GO_WITH_GUARDRAILS (I-R)`**（对上游 `InstinctMJ bfe11a7` 的显式 opt-in 训练期扩展，默认 `aux_height_weight = 0.0` 保持向后兼容；**未经外部批准不启动，完整训练以冒烟通过为前提**；若匹配、安全或预算无法保障则直接转 `NO-GO` 撰写 1 月 28 日机制未决报告）。
- **锁定网络、时序、损失与 CUDA-Graph 安全设计（吸纳 `T5-Audit-D` P1-2 & `T5-Sci-E` P1-4）**：
  - **网络与推理纯净性**：在 `setup_training()` 内（`self.ac` 外，隔离初始化 RNG）新增 `HeightScanAuxHead = Sequential(Linear(64,128), ELU(), Linear(128,63))`（**`16,447` 参数**，`65.8 KB`），仅加入 `self.wm_modules` / `self.opt_wm` 并随 `acp_state_*.pt` 存取。`self.ac.actor` 严格保持 **`469-d`（`405 + 64 z`）**，**推理期不新增任何 Actor 输入**（保留既有参考接触目标与训练期特权组件）。
  - **锁定 1 步前瞻 `s1` 目标（不做时序扫描）**：在 1 步延迟深度下，决策态 `s1` 处可见图像栈止于 `s0`，预测 `s1` 无噪 `9×7` `tracker_scan(scan(bp1, bR1))` 与决策使用时刻对齐（延迟 0 时退化为同帧），复用可微 `z_recon = self.encode_depth(recon_in, amp=True)`，`0 B` 额外回放缓存（每 10 批 WM `957,440` 射线 vs 想象 `6,127,616` 射线）。
  - **锁定唯一损失与捕获安全**：`L_aux = F.smooth_l1_loss(pred_h / 0.25, h_tgt / 0.25, beta=0.1, reduction="mean")`（`2.5 cm` 平滑过渡），`aux_height_weight = 1.0`。**关键捕获护栏**：`h_tgt` 的固定形状 detached 计算与有限性校验**必须在 CUDA Graph 捕获之外**完成并通过静态图输入缓冲区传入（严禁在捕获内调用引起主机同步的 `assert torch.isfinite(h_tgt).all()`）。
- **匹配训练与 10 组终轮评估矩阵（`T5-Sci-E` P0-2）**：
  - 全新双种子深度臂 `D′42 / D′43` 严格匹配归档 **`0→2000 → 同臂续训 → 4000`** 流程（一致预热、`wm_only_iters=500`、优化器/归一化器状态与回放重填，验证与 `B4x-D` 相同的初始权重与更新前采样；高程管道不变故直接对照冻结 `B42/B43-D` 与 `B42/B43-H1024`）。
  - 锁定 **10 组终轮评估**（每种子 `robust es42/43/44` + 描述性 `physics_only_clean es42` + `clean_f0 es42`），若对齐中点再加 2 组 `eval_2000`（严禁依据中期结果选模）；报告 `Train-6`、`Train-8`、**`Train-6` 去 `c621`**、逐动作、严格成功率与 `P1`（不增新门禁）。
- **G1 余量校准与完备安全优先判定优先级（`T5-Sci-E` P0-3；全按未舍入胜局数比对；早停在双种子终评后裁决）**：
  - **基线余量**：`B42-D` Train-6 `227/576`（过线需 `≥ 256/576 = 44.44%`，余量 `60.59 pp`），`c621` `63/96`（需 `≥ 75/96 = 78.125%`，余量 `34.375 pp`）；`B43-D` Train-6 `195/576`（需 `≥ 224/576 = 38.89%`，余量 `66.15 pp`），`c621` `59/96`（需 `≥ 71/96 = 73.96%`，余量 `38.54 pp`）；每种子需净增 `≥ +29` Train-6 与 `≥ +12` `c621`（止步区 `≤ +11`）。
  - **完备判定优先级（无遗漏状态）**：
    1. 数据不完整 ⇒ **`NO_VERDICT`**；
    2. 双种子 Train-6（`robust` 3 评估种子均值）均 `D′ − D < +2.0 pp` ⇒ **`G1_NO_GO_STOP`**（同时记录所有安全违规）；
    3. 任一种子触及安全违规（`unseen_4` `robust` 3 评估种子均值 `P1` 跌幅 `> 0.03` **或** `clean_f0 es42` Train-6 跌幅 `> 5.0 pp` vs `B4x-D`）⇒ **`SAFETY_VETO_NO_GO`**（否决推进）；
    4. 安全无损且双种子均过 `Train-6 ≥ +5.0 pp` 与 `c621 ≥ +12.5 pp` ⇒ **`G1_GO`**；
    5. 安全无损、恰一种子全过且另一种子 Train-6 ∈ `[+2.0, +5.0) pp` ⇒ **`AMBIGUOUS_INTERMEDIATE`**（仅在另行批准且距 1 月 16 日 ≥ 6 天时可触发三臂 `seed=44` 核验）；
    6. 其余一切情形（含正负异号如 `+6/+1`、双种子均在 `[+2,+5)`、或双种子 `≥ +5` 但缺 `c621`）⇒ **`INCONCLUSIVE_STOP`**（禁止调参扫描，停止干预）。
  - **独立更严格 NI 判据（`D′ − B_H1024`，描述性 `n_train=2`）**：双种子 `robust` 3 评估种子均值在 **Train-6 与 Train-8** 均 `ΔP2 ≥ -6.0 pp`、`ΔP1 ≥ -0.05`，且各自去地板 `{45, 829, 852}` 后的最差有效动作（Train-6 `{636,310,621,812,62}`；Train-8 `{636,310,621,812,831,846,62}`）均 `≥ -25.0 pp`，并按动作×评估种子分层报告条件 CI。
- **预算与条件 `seed=44`**：基于 `B42-D`（`1.849 h`）/`B43-D`（`1.830 h`）实测，Stage 3-1 全流程（含 15 轮冒烟、2 次分段续训与 10–12 次评估）基准 `~5.7–6.0 h`、含冗余估计 **`5.5–8.5 GPU-h`**（须纳入 **`≤ 9.0 GPU-h`** 上限，视实测冒烟吞吐与 1 月 16 日截止期而定）。条件 `seed=44` 位于 9 h 上限之外，须另行批准且同时训全三臂（`B44-H1024, B44-D, D′44` ≈ `8.5–9.5 GPU-h`），仅单独汇报结果与全过计数，不替代原 2/2 裁决或挽救失败。

### 5.3 Phase 3B 启动前必过检查清单（吸纳 `T5-Sci-E` P1-4）
1. **CPU 单测**：`aux_height_weight=0.0` 逐位一致；`reconstruct_depth1_stack` 覆盖 `delay=0/1`、终态预重置 `s1`、重置填充、ring wrap、crop 顺序与扫描仪对齐；`aux_height_weight=1.0` 对 `depth_enc`/`height_head` 梯度非零且对 `ac.actor` 严格为零；推理签名 `469-d` 零泄漏；sidecar 续训往返一致。
2. **GPU 15 轮冒烟（`1024` 环境）**：实证实际触发 WM 更新并单独检验策略推理；实证 CUDA Graph 捕获与输入变化重放的数值一致、有限梯度/损失、实测吞吐与 PyTorch/`nvidia-smi` 峰值显存（参照 `7.61 GiB / 15.34 GiB`，不匹配或预测超预算即停）；固定 eager 冒烟批记录加权重建 vs 辅助梯度的范数与余弦、裁剪前总范数、`z` 离散度及平地 vs 边缘高程误差对照常值预测器（仅作机理解释，严禁据此调参）。

---

## 六、预算账本、Orca 原生多 Agent 回执与双独立终审总结

### 6.1 GPU 与服务器租用账本（[budget_ledger.json](../artifacts/phase3a/budget_ledger.json)，35 条记录 `diff = 0.00 s`，`active_run = null`）
- **Phase 3A 实验 GPU 分项**：T0 7 组冒烟 `5,463.61 s` (`1.5177 h`) + Block 1（E1 4 组 + E2 s42 8 组）`7,192.88 s` (`1.9980 h`) + Block 2（E2 s43 8 组）`4,781.74 s` (`1.3283 h`) + Block 3（E3 es44 8 组）`4,793.78 s` (`1.3316 h`) = **Phase 3A 实验 GPU 总计 `22,232.01 秒`（`6.1756 卡时`）**。
- **项目累计实验 GPU**：Phase 0–2B `250,449.64 s` + Phase 3A `22,232.01 s` = **`272,681.65 秒`（`75.7449 卡时`）**。
- **Phase 3A 服务器租用挂钟（严格分列，非 GPU 实验时长）**：自 `2027-01-01T09:37:27+08:00` 至 Block 3 结束计 **`24,745.81 秒`（`6.8738 小时`）**。

### 6.2 Orca 原生多 Agent 调度回执账本（`run_a676151c3c5e`）
| 任务 | Orca Task / Dispatch | 角色与实测模型 / 档位 | 状态与产出 |
|---|---|---|---|
| 总指挥调度 | Run `run_a676151c3c5e` | **A 总指挥**：Gemini Neon High | 协议门禁、Orca 调度、视觉核验、双审吸纳与归档提交 |
| `T0-C1` | `task_3dfcae51be83` / `ctx_d347319c94e6` | **C-1**：Antigravity `gemini-helium` `high` (CPU) | C1 对齐审计、C3 真实 ELU dim-41 纠偏、C4 描述性 `Δz` 尺度 |
| `T0-C2` | `task_a034f98e8c47` / `ctx_1a9ed267bf52` | **C-2**：Antigravity `gemini-4-hydrogen` `high` (CPU) | C2 逐动作 T1-b 归因与 8 权重/28 基线完整性锁定 |
| `T0-C3` (+2 轮修复) | `task_1e641946521c` / `ctx_f97ac0fff315`；`task_42c7de39a678` / `ctx_d41c94de9031`；`task_0765b93ae048` / `ctx_a5324b3a7bf0` | **C-3**：Antigravity `gemini-helium` `high` (CPU) | 预注册协议、8 变体隔离脚本、4 路 Group P 证明与 12/12 CPU 测试 |
| **`T0-Preflight-D`** (3 轮) | `task_919e3425fe0a` / `ctx_7733776853d7`；`task_475ba8994f80` / `ctx_20e974ae75b5`；`task_8027e2014909` / `ctx_d7da4592032f` | **D（独立）**：Codex `gpt-6.3-astra` `medium` (CPU) | 拦截并复验 P0-1/P0-2/P1/P2 → 第 3 轮 **`GO`（0 P0/P1/P2）** |
| `T0-B-Smoke` | `task_686c5408f58c` / `ctx_3c8ddb181557` | **B-1**：Claude Code `deepseek-v4.1-flash[1M]` `max` (`auto`, `term_7cb024f8`) | 7/7 GPU 冒烟 PASS（`xi` 还原、`es44`、`s0` 配对实证） |
| `T1-E1 & T2-E2 Block1` | `task_3ed4a5d69499` / `ctx_5df4ead963fa` | **B-1**：同上（完成后轮换） | 12/12 正式 `12×32` 评估 PASS（E1 4 组 + E2 s42 8 组） |
| `T2-E2 Block2` | `task_7622c32c935f` / `ctx_462fcaf61958` | **B-2（轮换新终端）**：Claude Code `deepseek-v4.1-flash[1M]` `max` (`auto`, `term_221a5e27`) | 8/8 正式 `12×32` 评估 PASS（E2 s43 8 组） |
| `T3-E3 Block3` | `task_271b684378b9` / `ctx_09c37c2f74c7` | **B-2**：同上 | 8/8 正式 `12×32` 评估 PASS（全部 8 冻结臂 `es44`） |
| `T4-C` (预建+全量+2 轮修) | `task_f804f710c329` / `ctx_9a50c3375256`；`task_49a691d50d25` / `ctx_6fdb63471f68`；`task_2878487d5a52` / `ctx_63b698949210`；`task_a56d84465331` / `ctx_007f328e8298` | **C**：Antigravity `gemini-4-hydrogen` `high` (CPU) | `analyze_phase3a.py`（7/7 单测）、全量统计、5 张 200 DPI 图、18 项清册与 Phase 3B I-R 预注册终稿 |
| **`T5-Audit-D`** | `task_b9d864938ca1` / `ctx_edf64c076fd6` | **D（独立）**：Codex `gpt-6.3-astra` `medium` (CPU) | **`PASS_WITH_NOTES`**（0 P0；全量 28 组/24 基线/7,516 字段/35 账本/5 图/I-R 源码复算；3 P1 + 3 P2 已修） |
| **`T5-Sci-E`** | `task_984d0c1b850e` / `ctx_6135870a0d76` | **E（独立全新会话，17:19 CST 授权回退）**：Codex `gpt-6.3-astra` `medium` (CPU，Opus `3p-weekly=0`，未用 Sonnet) | **归档 `REVISE_REPORT → GO`；Phase 3B `GO_WITH_GUARDRAILS`**（全部 3 P0 + 4 P1 + 2 W 已吸纳落入本终稿与预注册终稿） |
