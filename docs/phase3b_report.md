# ACP Phase 3B 报告：I-R 训练期高程辅助监督单一匹配干预验证（`D'42 / D'43`）与安全否决裁决

**截至 2027-01-02 12:58（北京时间），Phase 3B（Orca Run `run_36ec99387dd9`，冻结基线 `443b941f732a410d452961f48f37e07f6d9ab7ec`，`InstinctMJ` 基线 `bfe11a7` + 仅 2 处 opt-in 最小源码变更，`mjlab` 干净 @ `ffdc192`，Phase 0–3A 全部历史产物与账本只读零修改）已完成锁定协议 [phase3b_intervention_preregistration.md](../artifacts/phase3a/T4_analysis/phase3b_intervention_preregistration.md) 下的全部阶段：T0 冻结锁复核、极小 opt-in I-R 实现、四套 CPU 单元测试（139 项测试定义）与 Role D 5 轮独立代码审计 **`GO_SMOKE`**；T1 GPU 冒烟套件（含 1024-env 匹配/15 轮 WM-only/续训门禁与 128-env 探针，经 v2–v4 拦截修复后 v5 全部 **7/7 门禁 `PASS`**）；T2 双训练种子 `D'42`（`arm_dp42_d`）与 `D'43`（`arm_dp43_d`）严格匹配归档 `0→2000 → 中点日志 eval_2000 → 同臂续训 2000→4000` 串行正式训练；T3 全部 **10 组正式 `12×32=384` 回合评估（`3,840` 回合，0 未完成，0 错误）**；T4 纯 CPU 独立统计裁决、5 张 200 DPI 目视核验图表与无自哈希清册；以及独立双终审：`T5-Audit-D`（[t5_final_audit_d.md](../artifacts/phase3b/T5_review/t5_final_audit_d.md)，Codex `gpt-6.3-astra` `medium`，`task_0af4652bb52f` / `ctx_562e360dcdfc`，**0 P0，独立复算全部 34 份 CSV/权重/账本/清册确认 Rank 3 `SAFETY_VETO_NO_GO`**，全部 4 P1 + 2 P2 文本/披露修订已合入本终稿）与 `T5-Sci-E`（[t5_scientific_review_e.md](../artifacts/phase3b/T5_review/t5_scientific_review_e.md)，Antigravity `claude-opus-5-5` `medium`，`task_578b72b4fe36` / `ctx_96704c3f3467`，**`REVISE_REPORT → 归档 GO`**，确认 G1 裁决、预注册忠实度与相关工作护栏无误，全部 2 P0 + 9 P1 + 12 W 科学严谨性修订已合入本终稿）。本阶段 48 条账本记录（`diff = 0.000000 s`，`active_run = null`）实耗实验 GPU **`27,359.24 秒`（`7.5998 卡时` < `9.0 卡时` Stage 3-1 规划检查线）**，项目累计实验 GPU **`300,040.89 秒`（`83.3447 卡时`）**；服务器租用挂钟单独计为 **`68,496.17 秒`（`19.0267 小时`，至末次记账刷新）**，与实验 GPU 严格分列。总指挥于归档时点（2027-01-02 12:58 CST）实测 GPU 空闲（0 计算进程），本轮未启动 `seed=44` 或任何下一阶段实验，未执行 `git push` 或关机。**

> **核心裁决与诚实科研边界（严守预注册门禁、不事后改阈值、不夸大因果或推广范围）**：
> 1. **Gate G1 正式预注册裁决：`SAFETY_VETO_NO_GO`（仅由优先级第 3 级 `S_CF0_42` 触发；`seed=44` 不具备资格，严禁自动启动）**：
>    - 第 1 级完整性门禁通过（`integrity_ok = true`：22/22 冻结基线 CSV、12/12 Phase 3B CSV、账本与 T1 v5 冒烟诊断 0 错）。
>    - 第 2 级双种子止步（`Train-6 < +2.0 pp`，整数化 `≤ +11/576`）未触发：仅种子 42 满足 `< +2.0 pp` 标志（`T6_STOP_LT2 = true`，`-9/576 = -1.5625 pp`），而种子 43 为 `+43/576 = +7.4653 pp`（`T6_STOP_LT2 = false`）；Rank 2 须双种子同时满足。
>    - **第 3 级安全否决直接触发**：`S_CF0_42`（`D'42` 在 `clean_f0 es42` 上 `Train-6` 胜场 vs `B42-D`）仅获 **`84/192`（`43.7500%`）**，较 `B42-D` **`123/192`（`64.0625%`）**净降 **`-39/192`（`-20.3125 pp`）**，低于 `≥ -5.0 pp` 安全下限（整数化允许的最小变动为 `≥ -9/192 = -4.6875 pp`，即至少 `114` 胜）；其余三项安全守卫通过（`S_U4_42 = +0.038809`, `S_U4_43 = +0.008430`, `S_CF0_43 = +56/192 = +29.1667 pp`）。
>    - **反事实稳健性**：正式裁决仅由第 3 级 `S_CF0_42` 触发；反事实地，即便忽略 `S_CF0_42` 安全守卫，双种子在 `c621`（`robust` 3 评估种子池化，`/96`）均未达 `≥ +12/96`（`+12.5 pp`）门槛（`D'42: +7/96 = +7.2917 pp`、`D'43: +8/96 = +8.3333 pp`），故双种子均无 `full_pass`，按优先级规则亦至多落入第 6 级 **`INCONCLUSIVE_STOP`**——即“停止推进当前 `I-R (w=1.0)`”的结论并不依赖于单一安全守卫。
> 2. **独立更严格 NI 核查（`D' − H1024`，描述性 `n_train_seeds = 2` 点估计检验，在 `SAFETY_VETO_NO_GO` 下无决策效力）**：
>    - 按预注册，NI 仅在 `G1_GO` 下具决策意义；此处仅作描述性并列报告。在 3 评估种子均值（`es42/43/44` 池化）上，两训练种子点估计均满足 `ΔP2 ≥ -6.0 pp`、`ΔP1 ≥ -0.05` 且去地板 `{45, 829, 852}` 后最差有效动作 `ΔP2 ≥ -25.0 pp`：`D'42` `Train-6 -1.56 pp`（95% 评估 CI 下界 `-5.90 pp` 紧贴 `-6.0 pp` 边界）/ `Train-8 -2.08 pp`（最差 `c62 = -16.67 pp`）；`D'43` `Train-6 -0.87 pp` / `Train-8 +0.52 pp`（最差 `c812 = -6.25 pp`）。
>    - **关键上下文约束**：不可将此点估计解读为“I-R 证明深度追平高程”。第一，**种子 42 的 NI 点估计过关在 I-R 之前即已存在**（冻结基线 `B42-D` 在 `Train-6` 与 `B42-H1024` 持平 `+0.00 pp`、Train-8 `-2.08 pp` 均已过关），`D'42` 反而偏离 `H1024`（`-1.56 / -2.08 pp`），且单切片 `D'42 es44` 上 `c62` 跌至 `-31.25 pp`（未过单切片 NI）；第二，仅种子 43 的点估计差距缩小（`Train-6: -8.33 → -0.87 pp`，仅回合级 CI，不代表跨训练种子显著性），且无法排除训练重跑方差；第三，描述性 `Unseen-4` 上 `H1024` 仍双种子领先（`s42: 16.41% vs 10.68%`；`s43: 8.59% vs 2.34%`）。
> 3. **描述性逐动作格局与竞争假说（不作未验证因果归因）**：
>    - 在全部 8 个非地板有效动作（`636, 310, 621, 812, 846, 62, 746, 674`）中，有 4 个在双种子上方向为正（独立对称零假设下期望 `2/8`，`P(≥4/8) ≈ 0.11`，属事后描述观察而非已证实规律）：`c621 gap_30cm`（`+7.29 / +8.33 pp`，未达 `+12.5 pp` 门槛，回合级 CI 均含 0；两 clean 条件与 `B-D` 同为 `100%` 天花板、无增益信息）、`c812 box_50cm`（`+9.38 / +12.50 pp`，其中 s42 严格成功率仅 `2.08% → 5.21%`）、`c846 vault_over`（`+9.38 / +5.21 pp`，但全臂 `strict_success = 0.00%`）以及描述性未见动作 `c746 dbl_gap`（`+14.58 / +3.13 pp`；另一未见动作 `c674` 为 `+12.50 / -5.21 pp` 跨种子分裂）。其余几何与运动学动作（`c62 climb_58`、 `c636 gap_49cm`、`c310 jog_turn`）均呈跨种子正负分裂。
>    - 在机制层面，**初始化时刻（iter-0，128 env，仅 seed 42 单批、未训练网络）**的 Check 4 探针测得辅助项对共享深度编码器的梯度范数（`0.2532`）约为深度重建项（`0.00254`）的 **`99.7×`**（余弦 `-0.0339`；主导编码器梯度方向，在 Adam 与全局裁剪下不等同于 `99.7×` 更新幅度；训练中后期比例未测）；完整 4000 轮训练末，双种子 `wm/recon` 较 `B-D` 分别抬升 `+0.008318 / +0.007218`（`0.045425 / 0.046004` vs `0.037107 / 0.038786`），`wm/latent` 亦高约 20%（`0.0263 / 0.0273` vs `0.0216 / 0.0229`）。上述现象与容量重分配假说（H1）相容，但 H1 属跨种子对称机制，单独无法解释 `D'42` vs `D'43` 的反对称结果，亦无法在 `n_train_seeds = 2` 下与 T1 Check 1 所揭示的同配置训练重跑方差（H2）区分。安全否决系由 `D'42 clean_f0` Train-6 净减 39 胜（`c310` `-32/32` + `c62` `-7/32`）触发。
> 4. **范围与相关工作诚实定位（严格遵循 2027-01-01 补充护栏 [user_addendum_related_work.md](../artifacts/phase3b/T0_protocol/user_addendum_related_work.md)）**：
>    - 本阶段仅在既有小规模 Stage 1（8 训练 + 4 未见动作、`n_train_seeds = 2`、4000 轮、1024 环境）上验证单一干预 I-R，**不是**完整 863 动作 ACP 复现，也**不是** Stage 2/3 或全深度 Planner。推理期 Actor 严格保持 **`469-d`（`405 + 64`）**、`height_head_forward_calls = 0`（零新增推理高程输入），同时诚实披露训练期使用了特权 `9×7` 高程监督以及既有 Stage 1 参考接触目标、特权 Critic/WM/Planner 组件。
>    - 相关工作 *Light-Loco-Parkour: Versatile Perceptive Whole-Body Locomotion via Multi-Skill Distillation*（§VI Eq. 13，https://arxiv.org/html/2608.02653v1#S6）已在 recurrent depth policy 的 GRU latent 上采用训练期高程辅助预测头并于部署时移除（其 Table V 未单独消融该辅助损失，且属不同机器人与 DAgger/PPO 管线）；本文**仅将其作为相关工作背景引用，不作为 I-R 选型或有效性的依据**。Phase 3B I-R 的贡献定位为：**在 `InstinctMJ`/RWIS MBRL 跟踪器框架下，对 `s0 → s1` 1 步前瞻（在 `delay = 1` 分支下与决策步对齐）几何监督所做的严格匹配对照实验**，而非发明高程辅助损失。
>    - Phase 3A C3 已在真实末层 `nn.ELU(1.0)` 下证伪 Phase 2B 遗漏 ELU 导致的 dim-41 `110×` 尺度异常（真实 `emp_std / wm_z_std = 1.019×`），本报告**绝不复用该旧解释**。

---

## 一、T0 锁定干预实现、冻结锁复核、CPU 单元测试与 5 轮独立代码预审

### 1.1 冻结仓库锁与零历史篡改验证（`T0-C`）
Role C（`gemini-helium` `high`，`task_a4a2216eca9b` / `ctx_2404b4eaf891`）在纯 CPU 下独立核验了全部输入基线（[provenance_and_frozen_lock.json](../artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.json)、[provenance_and_frozen_lock.md](../artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.md)）：
- **三仓库基线锁**：`ACP` `443b941f732a410d452961f48f37e07f6d9ab7ec`、`InstinctMJ` `bfe11a7e8c6200d67b936192b1fa52320a105326`、`mjlab` `ffdc192d23aea45b60a5193e6dd0dad89f280f95`（全程只读未动）。
- **22/22 冻结对照 CSV 与 6/6 对照权重/sidecar 锁**：`B42-D`、`B43-D`、`B42-H1024`、`B43-H1024` 的 `robust es42/43/44`、`physics_only_clean es42`、`clean_f0 es42` 及 `B42-D`/`B43-D` 中点 `eval_2000` 均 0 未完成、0 非有限数；深度 Actor 输入宽度确认为 `469-d`（vs 高程 `468-d`）；历史累计实验 GPU 基线精确锁为 **`272,681.648093 s`（`75.744902 GPU-h`，`diff = 0.0 s`）**。
- **Pre-Impl 独立工程审计（`T0-D`）**：Role D（Codex `gpt-6.3-astra` `medium`，`task_b472ed7a72f6` / `ctx_a1276c98d41c`，[t0_protocol_and_design_audit_d.md](../artifacts/phase3b/T0_protocol/t0_protocol_and_design_audit_d.md)）复核全部 18 项历史归档哈希并审定 **`READY_FOR_IMPL`**，明确要求双种子对齐中点 `eval_2000`（`12×8` 仅日志）、两层头部均挂入 fused Adam、`opt_wm` 全量恢复检查与评估期 sidecar 完整恢复验证。

### 1.2 I-R 极小 opt-in 源码实现（仅改 `InstinctMJ` 2 个文件）
Role B（Claude Code + `deepseek-v4.1-flash[1M]`）在 `InstinctMJ` 中仅修改 2 个文件（`+115 / -5` 行），默认 `aux_height_weight = 0.0` 时在已测试的 CPU 关闭路径用例下与基线 `bfe11a7` 逐位等价：

| 文件 | 改动摘要 | 锁定 SHA-256 |
|---|---|---|
| `InstinctMJ/src/instinct_mj/rl/acp/config.py` | 新增 `aux_height_weight: float = 0.0` 配置项（`+5` 行） | `0f2243fe0d547b2c357facfde5e97ffde5698674e7288b40a8d47189f9e5268c` |
| `InstinctMJ/src/instinct_mj/rl/acp/runner.py` | `HeightScanAuxHead(64→128→ELU→63)`（`16,447` 参数，`self.ac` 外，CPU 隔离 RNG 初始化）；挂载至 `wm_modules` 与 `opt_wm`（fused Adam，新增 4 个参数张量，Adam 状态共 32 项 + 2 Muon 项）；从 `z_recon = encode_depth(recon_in, amp=True)` 经 `SmoothL1(beta=0.1, reduction="mean")` 监督 `(pred_h - h_tgt) / 0.25`；无噪 1 步前瞻 `s1` `9×7` `tracker_scan(scan(bp1, bR1))` 在 CUDA Graph **捕获外**计算并校验有限性后写入静态缓冲；模型与 `acp_state_*.pt` sidecar 分别保存，加载前预检 `height_head` 和 `latent_dec`（高程模式下规范化 `aux_height_weight=0.0`），测试覆盖往返与拒载 | `9e7d635d85774c1ade220a9fee7a36926115121dd3338c4c6ae0515ce7f1cd7a` |

全部实验控制、账本、深度挂钩、冒烟、训练、评估与独立统计脚本严格隔离于 `artifacts/phase3b/scripts/`（[budget_ledger_p3b.py](../artifacts/phase3b/scripts/budget_ledger_p3b.py)、[phase3b_depth_hook.py](../artifacts/phase3b/scripts/hook/phase3b_depth_hook.py)、[run_phase3b_smoke.py](../artifacts/phase3b/scripts/run_phase3b_smoke.py)、[run_phase3b_train.py](../artifacts/phase3b/scripts/run_phase3b_train.py)、[run_phase3b_eval.py](../artifacts/phase3b/scripts/run_phase3b_eval.py)、[analyze_phase3b.py](../artifacts/phase3b/scripts/analyze_phase3b.py)）。配置对比 [config_diff_ir_vs_archived.json](../artifacts/phase3b/T0_protocol/config_diff_ir_vs_archived.json) 证实 `D'42 / D'43` 相对归档 `B42-D / B43-D` 仅 `aux_height_weight` 由 `0.0 → 1.0` 变化。

### 1.3 四套纯 CPU 单元测试与 5 轮独立代码审计（`GO_SMOKE`）
- **CPU 单元测试（共 139 项测试定义，历史记录均在 `CUDA_VISIBLE_DEVICES=""` 下 100% 通过，0 GPU）**：
  - [test_phase3b_ir_cpu_suite.py](../artifacts/phase3b/scripts/tests/test_phase3b_ir_cpu_suite.py)（Role C 独立编写，`24/24 PASS`）：关闭/高程 CPU 逐位等价、隔离 RNG、16,447 参数与优化器成员、解析 SmoothL1 值与梯度、真实缓冲/裁剪/偏移对齐、NaN/Inf 熔断、模型与 sidecar 分别保存及加载前预检 `height_head`/`latent_dec` 往返与拒载、推理零调用。
  - [test_phase3b_ir_cpu.py](../artifacts/phase3b/scripts/tests/test_phase3b_ir_cpu.py)（Role B 编写，`22/22 PASS`）。
  - [test_phase3b_wrappers_cpu.py](../artifacts/phase3b/scripts/tests/test_phase3b_wrappers_cpu.py)（Role B 编写并随 5 轮审计及 T1 诊断扩展至 `81/81 PASS`）：账本 flock、整进程组 `ESRCH` 回收与 `REAP_UNVERIFIED` 挂起、预算复核、Check-1 逐子步物理追踪与回放、Check-3 图状态深拷贝。
  - [test_analyze_phase3b.py](../artifacts/phase3b/scripts/tests/test_analyze_phase3b.py)（Role C 独立编写，`12/12 PASS`）：22 组冻结基线精确复现、G1 全部 6 级优先级边界、NI 地板排除、`xi`/metadata 强制 `NO_VERDICT` 与无自哈希清册。
- **5 轮独立工程代码审计（Role D，Codex `gpt-6.3-astra` `medium`）**：历经 [t0_d_code_audit.md](../artifacts/phase3b/T0_protocol/t0_d_code_audit.md) → `r2` → `r3` → `r4` → [t0_d_code_reaudit_r5.md](../artifacts/phase3b/T0_protocol/t0_d_code_reaudit_r5.md)（`task_d76186182c28` / `ctx_b0b4e272aff2`），逐项闭环 13 项 P0/P1/P2（含整进程组回收、未验证槽位拒覆写、复数/空张量拦截、真实 `bins` 相等校验、规范 `T3_eval` 发现与 `xi` 强检等），最终签发 **`GO_SMOKE`（0 P0/P1）**。

---

## 二、T1 GPU 冒烟套件实证（1024-Env 门禁 + 128-Env 探针；含 v1–v4 透明记录与 v5 7/7 PASS）

本着过程可复查原则，完整记录 T1 冒烟的全部 5 次尝试（每次均独立记账，所有历史失败目录均保留只读；**审计披露**：前 32 条冒烟子项均按 `end_epoch − start_epoch` 准确计时，但 `run_phase3b_smoke.py:4808–4811` 在收尾时误将 `start_iso` 标签写成结束时刻，不影响任何耗时汇总，原记录原样保留）：
1. **`t1_smoke_v1`（拒启，`0 s`）**：因 `PROJECT_STATE.json` 仍为 Phase 3A `COMPLETED`，账本安全锁正确拒绝占用 GPU；由总指挥 A 原子切换至 Phase 3B `RUNNING` 后重跑。
2. **`t1_smoke_v2`（`347.44 s`，Check 1 失败）**：`pre_setup`/`post_setup`/`post_reset` 逐位一致，但 64 步 `collect` 内发生分叉。经 Role D 独立根因诊断（[t1_d_parity_diagnosis.md](../artifacts/phase3b/T1_smoke/t1_d_parity_diagnosis.md)）及 3 轮 Check-1 重构审计（[t1_d_check1_audit_r3.md](../artifacts/phase3b/T1_smoke/t1_d_check1_audit_r3.md) → `GO_SMOKE_V3`），新增逐子步 `sim.step` 前后追踪（含 `qacc_warmstart_pre`）、同配置重复对照 `aux0_rep2`、独立采样隔离与 64 步同输入回放。
3. **`t1_smoke_v3`（`1,451.41 s`，Check 1 & 2a 通过，Check 2b 报错）**：`probe` 探针模式设置 `cuda_graph_wm=False` 但沿用 `cuda_graph_policy=True` 触发 `ACPRunner.check_policy_graph_options()`；仅对 `probe` 配置修复并经 Role D 审定 `GO_SMOKE_V4`（[t1_d_probe_audit.md](../artifacts/phase3b/T1_smoke/t1_d_probe_audit.md)），`formal`/`smoke` 锁保持 100% 不变。
4. **`t1_smoke_v4`（`1,812.96 s`，Checks 1/2a/2b/2c 通过，Check 3 失败）**：Call 1 图与 eager 一致（`4.1e-6 < 1e-5`），但未在 Call 2–6 前将参考副本 `e` 同步回 `g` 的步前状态导致 cuDNN 反向 `atomicAdd` 漂移累积。修复为仅在每步前将 `e` 精确同步至 `g`（`atol=0.0`，不碰 `g` 且不放宽 `1e-5/1e-4` 容差），经 Role D 审定 `GO_SMOKE_V5`（[t1_d_graph_sync_audit.md](../artifacts/phase3b/T1_smoke/t1_d_graph_sync_audit.md)）。
5. **`t1_smoke_v5`（`2,103.75 s` 记账 / `2,106.67 s` 总墙钟，[t1_smoke_report.json](../artifacts/phase3b/T1_smoke/run_t1_smoke_v5/t1_smoke_report.json) SHA-256 `0d0d3b66…244913`，全部 7/7 门禁 `PASS`）**：

| 门禁项（环境规模） | 实测结果 | 关键量化证据与诚实表述 |
|---|---|---|
| **Check 1：1024-Env 匹配对照（s42 & s43）** | **`PASS`** | 分支 `controlled_parity_pass_with_repeated_raw_physics_split`（`literal_native_parity = false`，**不宣称原生 GPU 64 步逐位一致**）：`pre_setup`/`post_setup`/`post_reset`/`t=0` 及 `substep 0 pre`（含 `qacc_warmstart_pre`）逐位一致，首次分叉位于 `step 0 raw_physics substep 0 post` 并在 `aux0_rep2` 同配置重复对照中复现；采样隔离 `ok=true`；64 步同输入回放全等；稳态单步 WM 增量耗时池化 **`+2.8352 ms/step`**（s42 `2.9798 ms` / s43 `2.6906 ms`） |
| **Check 2a：1024-Env 15 轮 WM-only** | **`PASS`** | `150/150` WM 步（0 跳过、0 策略更新、150 有限校验），`ac.actor` 变化 `0` 参数，`depth_enc/latent_dec/height_head` 更新 `178,012 / 98,227 / 16,447` 参数；CUDA Graph 捕获 **`1` 次**（call 4）、重放 `146` 次、回退 `0`；PyTorch 峰值 `6.2466 GiB`（`nvidia-smi` `13,441 MiB`） |
| **Check 2b：推理契约探针（128-Env）** | **`PASS`** | `act_inference` Actor 输入 `469-d`（输出 `23-d`），`height_head_forward_calls = 0`，随机扰动 `height_head` 权重前后动作逐位一致（SHA-256 `b48444dc…861a6`） |
| **Check 2c：真实 CUDA `ExactHeightScanner` 探针（128-Env）** | **`PASS`** | `cuda:0` 实测 `805` 姿态（`512` 常规 + `293` 终止，含 `401` 边缘姿态 / `5,718` 边缘栅格），`mdp` vs 直接裁剪/索引裁剪/自检/`offset=0.5` 最大绝对误差 **`0.0 <= 1e-5 m`** |
| **Check 3：CUDA Graph vs Eager 探针（128-Env，7 步单步重同步对比）** | **`PASS`** | 7 步单步步前重同步对比输出 `max_abs = 0.0`，全部 7×181 状态/梯度/优化器张量 `max_abs <= 7.004e-7 < 1e-5`（0 失败），`num_captures = 1`，Call 7 仅改静态目标缓冲验证通过 |
| **Check 4：固定 Eager 批诊断探针（128-Env，iter-0 未训练网络）** | **`PASS`** | **iter-0（warmup 后、任何参数更新前）、`128` 环境、仅 seed 42、单一固定批、未训练网络（无 `aux=0` 对照）；仅解释、不门控**：`enc_grad_recon = 0.002539` vs `enc_grad_aux = 0.253173`（`99.7×`），`cosine = -0.03388`，`total_wm_pre_clip = 32.297`，`z_dispersion = 0.06808`，未训练 `k=1..8` 误差单调上升 `[0.0860..0.4132]`；未训练平坦格 MAE `0.2398` vs `const0 0.2457`（28,708 格），边缘格 `0.5183` vs `0.5146`（3,548 格） |
| **Check 5：1024-Env 独立进程 Sidecar 续训 `15→16`** | **`PASS`** | `bins_exact_match = true`（7,973 bins），10/10 新 WM 更新有限，PyTorch `6.3140 GiB`（`nvidia-smi` `13,379 MiB`），全量预算预测 `7.3690 h`（含 25% 后续冗余 `8.8143 h < 9.0 h`） |

---

## 三、T2 双训练种子串行匹配正式训练（`D'42` & `D'43`）与中点日志

严格匹配冻结 `B42-D / B43-D`（1024 envs, `wm_batch=1024`, `wm_batches=10`, `pi_batch=1024`, `wm_only_iters=500`, `RWIS α=0.5`, `0→2000 → eval_2000 → 同臂续训 2000→4000`），全程 0 告警、0 跳过 WM 步、0 RWIS 回退、每段 CUDA Graph 仅捕获 1 次（详表见 [arm_dp42_d_completion_report.md](../artifacts/phase3b/T2_train/arm_dp42_d_completion_report.md)、[arm_dp43_d_completion_report.md](../artifacts/phase3b/T2_train/arm_dp43_d_completion_report.md) 及 [frozen_checkpoints_p3b.json](../artifacts/phase3b/T2_train/frozen_checkpoints_p3b.json)）：

| 训练臂与段 | 墙钟 (s) | WM / Policy 步数 | Graph 捕获 / 回退 | 峰值显存 (PyTorch / `nvidia-smi`) | 段末 `wm/loss` / `wm/recon` / `wm/aux_height` | 冻结权重与 Sidecar SHA-256（字节数） |
|---|---:|---|---:|---|---|---|
| `D'42` Seg 1 (`0→2000`) | `3,605.72` | `20,000 / 1,500` | `1 / 0` | `7.6101 GiB` / *(Seg 1 未采样)* | `0.0801 / 0.0476 / 0.2843` | `model_2000.pt` `d242a0f8…4a8930e` (`6,413,365 B`)<br>`acp_state_2000.pt` `05c79244…45dc5965` (`87,283,772 B`) |
| `D'42` Seg 2 (`2000→4000`) | `3,581.75` | `20,000 / 2,000` | `1 / 0` | `7.5405 GiB` / `15,741 MiB` | `0.0482 / 0.0454 / 0.2288` | `model_4000.pt` `653e3747…c9a3f888` (`6,413,365 B`)<br>`acp_state_4000.pt` `ba3bf2d9…e7e250f` (`87,283,964 B`) |
| `D'43` Seg 1 (`0→2000`) | `3,591.75` | `20,000 / 1,500` | `1 / 0` | `7.6102 GiB` / `15,723 MiB` | `0.0804 / 0.0473 / 0.2920` | `model_2000.pt` `f04b5415…dd4eb15b3` (`6,413,365 B`)<br>`acp_state_2000.pt` `a68b162b…48668a8c` (`87,283,772 B`) |
| `D'43` Seg 2 (`2000→4000`) | `3,573.73` | `20,000 / 2,000` | `1 / 0` | `7.5626 GiB` / `15,729 MiB` | `0.0497 / 0.0460 / 0.2411` | `model_4000.pt` `2bd3b72b…2a63ef5d7` (`6,413,365 B`)<br>`acp_state_4000.pt` `3eedd2d3…ed62e6e15` (`87,283,964 B`) |

- **权重结构与续训完整性实证**：全部 4 个 `model_*.pt` 均严格为 **`6,413,365` 字节**（与归档 `B42-D / B43-D` 等长，与 `self.ac` 零新增参数的代码核查相符，注：文件等长本身不单独构成结构等价证明）；`acp_state_4000.pt` 为 `87,283,964` 字节（比 `B-D` 的 `87,081,708` 多 `202,256 B`，包含 `height_head` `16,447×3×4 = 197,364 B` FP32 参数与两阶 Adam 动量矩及序列化开销）。两臂续训均验证 `height_head_restored_equal=true`、`bins_exact_match=true`（7,973 bins）、`opt_wm` Adam 计步由 `20,000 → 40,000`（32 Adam 状态项 + 2 Muon 项，全部有限）。显存峰值（`7.61 GiB` / `15,723–15,741 MiB`）与历史 `B42-D`（`7.61 GiB / 15,707 MiB`）基本一致。
- **独立日志中点 `eval_2000`（`robust es42`, `12×8=96` 回合；严格隔离，不参与 G1/NI 或早停选模）**：详见 [phase3b_midpoint_eval_2000_logging_only.csv](../artifacts/phase3b/T4_analysis/phase3b_midpoint_eval_2000_logging_only.csv)。四臂在 iter 2000 均处早期爬坡期：`Train-6`（`/48`）为 `B42-D 1/48 (2.08%)` vs `D'42 2/48 (4.17%)`、`B43-D 2/48 (4.17%)` vs `D'43 1/48 (2.08%)`；`Train-8`（`/64`）为 `1/64` vs `2/64` 及 `2/64` vs `1/64`；`Unseen-4`（`/32`）四臂全为 `0/32`。

![Phase 3B I-R 训练曲线对比（D'42 / D'43 vs 冻结 B42-D / B43-D，0→2000→4000）](../artifacts/phase3b/T4_analysis/fig1_training_curves_wm_aux.png)

---

## 四、T3/T4 正式评估结果、预注册 Gate G1 裁决与独立 NI 核查

T3 全部 10 组正式 `eval_4000`（`12×32=384` 回合/组，共 `3,840` 回合，详见 [t3_b1_dp42_evals_report.md](../artifacts/phase3b/T3_eval/t3_b1_dp42_evals_report.md) 与 [t3_b2_dp43_evals_report.md](../artifacts/phase3b/T3_eval/t3_b2_dp43_evals_report.md)）全部满足：`exit=0`、`0` 未完成、全部数值有限、`use_metadata_cache=false`、5 阶段 `observed_seed` 全等、`height_head_restored=true`、`opt_wm_restored=true`、`aux_merge_verified=true`、`opt_wm_adam_count=32` / `step=40000.0`、`height_head_forward_calls=0`、`actor_in_features=469`、`physics_only_clean` 与 `clean_f0` 上 `xi_restored_from_sidecar=true`。**审计披露**：评估 `s0_states.npz` 哈希以磁盘实测及 `capture_meta.json`、`output_validation.json` 为准（两臂同变体 `s0_states.npz` 均逐字节一致）；因 `run_phase3b_eval.py:2131 / 3221` 键名不匹配（`s0_states_sha256` vs `s0_states_npz_sha256`），12 份 `eval_run_record.json` 中对应字段均为空（`null`），不影响 `s0` 校验，原记录原样保留。

### 4.1 预注册 Gate G1 严格裁决（`D' vs 冻结同种子 D`，未四舍五入精确胜场）
Role C 纯 CPU 独立裁决（[analysis_summary_p3b.json](../artifacts/phase3b/T4_analysis/analysis_summary_p3b.json)、[t4_c_full_analysis_report.md](../artifacts/phase3b/T4_analysis/t4_c_full_analysis_report.md)）与 Role D 独立复算一致，严格按优先级 1→6 执行：

| G1 指标 / 守卫 | 锁定门槛（整数化胜场） | `D'42 vs B42-D` | `D'43 vs B43-D` | 2 种子均值 |
|---|---|---:|---:|---:|
| **`C_T6`**（`Train-6` `robust` 3 评估种子池化，`/576`） | `≥ +5.0 pp`（整数化 `≥ +29/576 = +5.0347 pp`） | `218 vs 227`（`-9/576`, `-1.5625 pp`）→ **`False`** | `238 vs 195`（`+43/576`, `+7.4653 pp`）→ **`True`** | `+17/576`（`+2.9514 pp`） |
| **`C_621`**（`c621` `robust` 3 评估种子池化，`/96`） | `≥ +12.5 pp`（整数化 `≥ +12/96 = +12.5000 pp`） | `70 vs 63`（`+7/96`, `+7.2917 pp`）→ **`False`** | `67 vs 59`（`+8/96`, `+8.3333 pp`）→ **`False`** | `+7.5/96`（`+7.8125 pp`） |
| **`S_U4`**（`Unseen-4` `robust` 3 评估种子池化 `ΔP1`，`/384`） | `ΔP1 ≥ -0.03` | `0.440288 vs 0.401479`（`+0.038809`）→ **`True`** | `0.414351 vs 0.405921`（`+0.008430`）→ **`True`** | `+0.023620` |
| **`S_CF0`**（`clean_f0 es42` `Train-6`，`/192`） | `≥ -5.0 pp`（整数化 `≥ -9/192 = -4.6875 pp`） | `84 vs 123`（`-39/192`, **`-20.3125 pp`**）→ **`False`** | `139 vs 83`（`+56/192`, `+29.1667 pp`）→ **`True`** | `+8.5/192`（`+4.4271 pp`） |
| `T6_STOP_LT2` | `< +2.0 pp`（整数化 `≤ +11/576 = +1.9097 pp`） | `True`（`-9/576`） | `False`（`+43/576`） | — |
| `full_pass` | `C_T6 ∧ C_621 ∧ S_U4 ∧ S_CF0` | **`False`** | **`False`** | — |

- **优先级 1→6 轨迹**：Rank 1 完整性通过 → Rank 2 双种子同时 `< +2 pp` 未触发（仅种子 42 满足）→ **Rank 3 安全否决触发（`S_CF0_42 = False`）→ 终判 `SAFETY_VETO_NO_GO`**，`seed44_eligible_if_separately_authorized = false`，`auto_start_seed44 = false`。反事实地，即便忽略安全守卫，因双种子均无 `full_pass`（`C_621` 双败），裁决将为第 6 级 `INCONCLUSIVE_STOP`。

![Phase 3B Gate G1 正式裁决（主终点与安全守卫边界）](../artifacts/phase3b/T4_analysis/fig2_g1_primary_and_safety_margins.png)
*注：面板 C 中 `-20.31` 数值标签与左下角图例框存在轻微视觉贴近，精确胜场与百分比详见 §4.1 表格。*

### 4.2 独立更严格 NI 核查（`D' vs 冻结 H1024`，描述性点估计检验）
> **认识论标签**：`n_train_seeds=2_descriptive_point_estimate_check_NOT_cross_seed_significance`。按预注册，NI 仅在 `G1_GO` 下具决策意义；在 `SAFETY_VETO_NO_GO` 下本节仅供描述性参考、无决策效力。表中分层 bootstrap 95% CI（`n_boot=4000`）仅刻画固定检查点评估回合方差，不代表跨训练种子显著性。且种子 42 的 NI 点估计过关在 I-R 之前即已由冻结基线 `B42-D` 满足（`B42-D` Train-6 `+0.00 pp`、Train-8 `-2.08 pp`），`D'42` 反而相对 `H1024` 回落。

| 种子对照 | 动作集 | 切片 | `D' / H1024` 胜场 | `ΔP2` (pp) `[95% 评估 CI]` | `ΔP1` `[95% 评估 CI]` | 最差有效动作 *(去 `{45,829,852}`)* | 点估计过关 |
|---|---|---|---:|---:|---:|---:|:---:|
| `D'42 vs B42-H1024` | `Train-6` | `3seed_mean` (`/576`) | `218 / 227` | `-1.56` `[-5.90, +2.78]` | `+0.0050` `[-0.0278, +0.0367]` | `c62`: `-16.67 pp` | `True` *(es44 `c62 -31.25` 败)* |
| `D'42 vs B42-H1024` | `Train-8` | `3seed_mean` (`/768`) | `228 / 244` | `-2.08` `[-5.47, +1.30]` | `-0.0020` `[-0.0272, +0.0246]` | `c62`: `-16.67 pp` | `True` *(es44 `c62 -31.25` 败)* |
| `D'43 vs B43-H1024` | `Train-6` | `3seed_mean` (`/576`) | `238 / 243` | `-0.87` `[-5.56, +3.82]` | `+0.0180` `[-0.0165, +0.0533]` | `c812`: `-6.25 pp` | `True` *(es42/43/44 全过)* |
| `D'43 vs B43-H1024` | `Train-8` | `3seed_mean` (`/768`) | `248 / 244` | `+0.52` `[-2.99, +4.17]` | `+0.0240` `[-0.0030, +0.0506]` | `c812`: `-6.25 pp` | `True` *(es42/43/44 全过)* |

![Phase 3B 描述性 NI 对比（D' vs 冻结 H1024，跨 es42/43/44）](../artifacts/phase3b/T4_analysis/fig3_ni_comparison_es42_43_44.png)
*注：面板 B 仅展示 3 评估种子均值（描述性点估计，非群体 NI，在 `SAFETY_VETO_NO_GO` 下无决策效力）；`D'42 es44` 单切片最差有效动作 `c62 = -31.25 pp` 未过 `-25.0 pp` 阈值。*

### 4.3 全子集并列报告（`robust` 3 评估池化、`physics_only_clean` 与非推断 `clean_f0`）
完整数值见 [phase3b_dp_vs_d_table.csv](../artifacts/phase3b/T4_analysis/phase3b_dp_vs_d_table.csv)、[phase3b_macro_table.csv](../artifacts/phase3b/T4_analysis/phase3b_macro_table.csv) 与 [phase3b_per_clip_table.csv](../artifacts/phase3b/T4_analysis/phase3b_per_clip_table.csv)：

| 训练种子 | 条件 | 动作集 (`n`) | `B-D` P2% (Strict%) / P1 | `D'` P2% (Strict%) / P1 | `H1024` P2% (Strict%) / P1 | `D' − D` `ΔP2` pp `[95% CI]` | `D' − D` `ΔStrict` pp | `D' − D` `ΔP1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `42` | `robust` (3 评) | `Train-6` (`576`) | `39.41 (39.06) / 0.6172` | `37.85 (36.11) / 0.5968` | `39.41 (36.63) / 0.5918` | `-1.56` `[-5.90, +2.78]` | `-2.95` | `-0.0204` |
| `42` | `robust` (3 评) | `Train-8` (`768`) | `29.69 (29.30) / 0.5262` | `29.69 (27.08) / 0.5263` | `31.77 (27.47) / 0.5283` | `0.00` `[-3.52, +3.39]` | `-2.21` | `+0.0001` |
| `42` | `robust` (3 评) | `Train-6 去 c621` (`480`) | `34.17 (33.75) / 0.5830` | `30.83 (28.75) / 0.5522` | `32.29 (28.96) / 0.5430` | `-3.33` `[-7.71, +1.25]` | `-5.00` | `-0.0308` |
| `42` | `robust` (3 评) | `c621` (`96`) | `65.63 (65.63) / 0.7880` | `72.92 (72.92) / 0.8195` | `75.00 (75.00) / 0.8356` | `+7.29` `[-5.21, +19.79]` | `+7.29` | `+0.0316` |
| `42` | `robust` (3 评) | `Unseen-4` (`384`) | `3.91 (3.91) / 0.4015` | `10.68 (10.42) / 0.4403` | `16.41 (16.41) / 0.4813` | `+6.77` `[+3.39, +10.16]` | `+6.51` | `+0.0388` |
| `42` | `phys_clean` | `Train-6 / T8 / U4` | `58.33 / 43.75 / 3.91` | `50.52 / 45.70 / 18.75` | `56.77 / 43.36 / 29.69` | `-7.81 / +1.95 / +14.84` | `-7.29 / -5.47 / +14.84` | `-0.0646 / +0.0108 / +0.0604` |
| `42` | `clean_f0` *(非推断)* | `Train-6 / T8 / U4` | `64.06 / 49.22 / 13.28` | `43.75 / 44.14 / 1.56` | `49.48 / 38.28 / 31.25` | **`-20.31`** `/ -5.08 / -11.72` | `-14.06 / -10.55 / -11.72` | `-0.1379 / -0.0315 / +0.0184` |
| `43` | `robust` (3 评) | `Train-6` (`576`) | `33.85 (32.99) / 0.5624` | `41.32 (39.41) / 0.6166` | `42.19 (37.85) / 0.5985` | `+7.47` `[+2.78, +11.81]` | `+6.42` | `+0.0542` |
| `43` | `robust` (3 评) | `Train-8` (`768`) | `26.04 (24.74) / 0.4930` | `32.29 (29.56) / 0.5416` | `31.77 (28.39) / 0.5176` | `+6.25` `[+2.73, +9.77]` | `+4.82` | `+0.0486` |
| `43` | `robust` (3 评) | `Train-6 去 c621` (`480`) | `28.33 (27.29) / 0.5285` | `35.63 (33.33) / 0.5861` | `35.63 (30.42) / 0.5577` | `+7.29` `[+2.71, +12.08]` | `+6.04` | `+0.0575` |
| `43` | `robust` (3 评) | `c621` (`96`) | `61.46 (61.46) / 0.7319` | `69.79 (69.79) / 0.7692` | `75.00 (75.00) / 0.8026` | `+8.33` `[-5.21, +21.88]` | `+8.33` | `+0.0373` |
| `43` | `robust` (3 评) | `Unseen-4` (`384`) | `2.60 (2.60) / 0.4059` | `2.34 (2.08) / 0.4144` | `8.59 (8.33) / 0.4215` | `-0.26` `[-2.34, +1.82]` | `-0.52` | `+0.0084` |
| `43` | `phys_clean` | `Train-6 / T8 / U4` | `44.79 / 33.98 / 5.47` | `65.63 / 60.16 / 6.25` | `71.88 / 54.69 / 22.66` | `+20.83 / +26.17 / +0.78` | `+11.98 / +8.98 / +0.00` | `+0.1378 / +0.1636 / -0.0368` |
| `43` | `clean_f0` *(非推断)* | `Train-6 / T8 / U4` | `43.23 / 32.42 / 14.84` | `72.40 / 66.02 / 9.38` | `75.52 / 58.98 / 22.66` | **`+29.17`** `/ +33.59 / -5.47` | `+16.67 / +12.50 / -5.47` | `+0.2075 / +0.2146 / -0.0260` |

![Phase 3B 逐动作 12 动作热图（D'−D 与 D'−H1024）及 Clean 条件拆解](../artifacts/phase3b/T4_analysis/fig4_per_clip_heatmap_and_clean_breakdown.png)
*注：面板 C 为双种子均值，**掩盖了逐种子 `S_CF0` 否决**（`D'42 -20.31 pp` vs `D'43 +29.17 pp`）；`clean_f0` 为非推断条件；逐种子值详见 §4.3 表格。*

### 4.4 逐动作模式与失败原因剖解
1. **双种子方向一致（描述性、未达预注册门槛、回合级 CI 含 0）与跨种子分裂动作**：在 8 个非地板有效动作（`636, 310, 621, 812, 846, 62, 746, 674`）中，4 个在双种子上方向为正（独立对称零假设下期望 `2/8`，`P(≥4/8) ≈ 0.11`）：训练动作 `c621 gap_30cm`（`s42 +7.29 pp`, `s43 +8.33 pp`，两 clean 条件与 `B-D` 同为 `100%` 天花板、无增益信息）、`c812 box_50cm`（`s42 +9.38 pp`, `s43 +12.50 pp`，其中 s42 严格成功率 `2.08% → 5.21%`）、`c846 vault_over`（`+9.38 / +5.21 pp`，须注明 `c846` 在全部 6 个臂上 `strict_success = 0.00%`，`D'` 臂在两 clean 条件下跃升至 `62.5%–93.75%` 全属非严格接触胜场），以及描述性未见动作 `c746 dbl_gap`（`s42 +14.58 pp`, `s43 +3.13 pp`；另一未见动作 `c674` 为 `+12.50 / -5.21 pp` 分裂）。另外 3 个训练动作——包括几何障碍动作 `c62 climb_58`（`-8.33 / +16.67 pp`）、`c636 gap_49cm`（`-3.13 / +4.17 pp`）以及 `c310 jog_turn`（`-12.50 / +4.17 pp`）——均呈跨种子正负分裂。
2. **`S_CF0_42` 安全否决的精确归因（`c310` 确定性翻转 + `c62` 回落）**：在 `clean_f0 es42` 上，`D'42` 相对 `B42-D` 净丢 `39/192`（`-20.3125 pp`），精确分解为 **`c310 jog_turn` 丢 `32/32`（`0.00%` vs `B42-D 100.00%`，单独占 `-16.67 pp`）** + **`c62 climb_58` 丢 `7/32`（`62.50%` vs `84.375%`，`-3.65 pp`）**（其余 4 个 Train-6 动作胜场全等：`c636`/`c621` `32/32`、`c812`/`c45` `0/32`）。在 `D'42 clean_f0` Train-6 192 回合中，失败标志包含 `32` 次 `base_pos_too_far|foot_pos_too_far` 与 `40` 次仅 `foot_pos_too_far`（含复合标志合计 `72/192 = 37.50%` vs `B42-D 5/192 = 2.60%`；单看 `c310` 本身为 `32/32` 仅 `foot_pos_too_far` 失败），另含 `33` 次仅 `base_pos_too_far` 与仅 `3` 次 `base_xy_too_far`。耐人寻味的是，冻结高程臂 `B42-H1024` 在 `c310 clean_f0` 与 `physics_only_clean` 上同样为 `0.00%`，而种子 43 恰好镜像翻转（`B43-D` 在 `c310 clean_f0` 为 `0.00%`，`D'43` 与 `B43-H1024` 均为 `100.00%`）。按预注册纪律绝不事后豁免 `S_CF0_42`；同时需注明：`clean_f0` 近确定性，`S_CF0` 的 192 回合有效信息量约为 6 个动作级结果，单动作翻转即移动 `16.67 pp`——此为预注册守卫的属性，不构成豁免理由，留待未来协议设计参考（且 `D'42` 在 `robust` 上 `c310` 亦降 `-12.50 pp`、`c62` 亦降 `-8.33 pp`）。

---

## 五、机制诊断、竞争假说分析与相关工作定位

![Phase 3B T1 Check 4 机制诊断（iter-0 / 128 env / 仅 seed 42 / 未训练网络 / 无 aux=0 对照；仅解释用）](../artifacts/phase3b/T4_analysis/fig5_t1_smoke_mechanism_and_grads.png)
*注：图 5 全部数据源自 T1 v5 Check 4（`iter-0` warmup 后任何参数更新前、`128` 环境、仅 seed 42 单批、**未训练网络**、无 `aux=0` 对照），不能外推为 iter-4000 训练后表征属性。面板 A 采用线性纵轴，`0.0025` vs `0.2532` 在 `32.297` 总范数尺度下被压缩，精确数值见面板数字标注与 §2 表格。*

### 5.1 机制诊断与三条竞争假说
结合 `fig1`（4000 轮训练曲线）、`fig4`（逐动作分岔）与 `fig5`（iter-0 未训练批诊断），给出三条诚实的竞争假说（在当前 `n_train_seeds = 2` 与单权重 `w = 1.0` 下尚无法唯一判别）：
1. **假说 H1（初始化梯度主导与训练期重建代价相容，但单独无法解释跨种子反对称分岔）**：在**初始化时刻（iter-0，128 env，仅 seed 42 单批、未训练网络）**，辅助项对共享深度编码器的梯度范数（`0.2532`）约为深度重建项（`0.00254`）的 **`99.7×`**（余弦 `-0.0339`），主导编码器梯度方向（在 Adam 逐参数二阶矩归一化与全局裁剪 `32.3` 下不等同于 `99.7×` 更新幅度，且训练中后期比例未测）；完整 4000 轮训练后，双种子 `wm/recon` 较基线 `B-D` 分别抬升 `+0.008318 / +0.007218`（`0.045425 / 0.046004` vs `0.037107 / 0.038786`），`wm/latent` 亦高约 20%（`0.0263 / 0.0273` vs `0.0216 / 0.0229`）。上述现象与编码器梯度/容量重分配相容，但尚无探针证明策略相关表征受损；更重要的是，H1 对两训练种子完全对称（两臂 `wm/recon` 代价几乎重叠），单独无法解释 `D'42`（Train-6 `-1.56 pp`）与 `D'43`（`+7.47 pp`）的反对称结果，至多作为背景因素与训练轨迹方差交互。
2. **假说 H2（未测量的同配置训练重跑方差与跨种子方差）**：**T1 Check 1 直接表明，即便完全相同配置的重跑（`aux0` vs `aux0_rep2`）也在第 0 步原始物理子步即发生分叉**；因此“同种子匹配”仅共享初始化、并不配对后续 4000 轮的训练轨迹噪声。每个 `D' − D` 对比均包含未经测量的完整训练重跑方差（尚无 `B4x-D` 同配置复跑基准）。参照已有跨种子基线差（`B42-D` vs `B43-D` Train-6 差 `5.56 pp`，`c310 clean_f0` 在冻结臂间亦呈 `0% ↔ 100%` 翻转），`S_CF0_42`、`c310` 翻转及 `D'43` Train-6 增益均不能排除为训练重跑方差。
3. **假说 H3（单步 `z_recon` 静态高程监督的理论上限 — 尚待训练后权重检验）**：I-R 仅在 `s0` 的深度潜变量上监督 1 步（`20 ms`）静态局部高度图，未直接约束多步想象滚动误差或动力学-接触延迟下的足端落点鲁棒性（在 `robust` Train-6/8 中失败仍以 `foot_pos_too_far` 与 `base_xy_too_far` 为主，而在 `D'42 clean_f0` Train-6 中以 `base_pos_too_far` 与 `foot_pos_too_far` 为主）。**须明确指出**：T1 Check 4 的 `k=1..8` 单调滚动误差（`0.086..0.413`）与边缘栅格 MAE（`0.518` vs `const0 0.515`）均测自 iter-0 **未训练网络**且无 `aux=0` 对照，不能用于评估 H3；H3 须在训练完成的 `model_4000.pt` 上开展 `D'` vs `B-D` 的滚动误差与线性扫描可解码性对照探针方可检验。

### 5.2 相关工作定位与纠偏延续（遵循 [user_addendum_related_work.md](../artifacts/phase3b/T0_protocol/user_addendum_related_work.md)）
- **相关工作引用（仅作背景语境，绝不作为选型或有效性证据）**：*Light-Loco-Parkour: Versatile Perceptive Whole-Body Locomotion via Multi-Skill Distillation*（§VI Eq. 13，https://arxiv.org/html/2608.02653v1#S6）在 recurrent depth policy 的 GRU latent 上附加训练期特权 height-scan 辅助预测头并在测试部署时移除该头；但其 Table V **并未单独消融该辅助损失**，且属于不同的机器人平台与 DAgger/PPO 蒸馏管线。
- **Phase 3B I-R 准确学术定位**：本工作并不宣称发明“训练期高程辅助头”或实现跨栈等效，也不声称推理期无任何特权依赖（诚实披露训练期高程监督及 Stage 1 既有参考接触目标/特权 Critic/WM/Planner 组件）；本工作的贡献是**在 `InstinctMJ`/RWIS MBRL 跟踪器中，对 `s0 → s1` 1 步前瞻（在 `delay = 1` 分支下与决策步对齐）几何监督头完成了一次代码锁死、匹配续训、预注册门禁、零推理增量（Actor 严格 `469-d`）的严格对照实证检验**，并诚实报告其在 `w = 1.0` 下的 `SAFETY_VETO_NO_GO` 预注册阴性结果与竞争假说分析。
- **Phase 3A C3 纠偏延续**：Phase 3A C3 已在真实 `ParallelLayer` 末层 `nn.ELU(1.0)` 下证伪 Phase 2B 遗漏 ELU 导致的 dim-41 `110×` 异常（真实 `emp_std / wm_z_std = 1.019×`），本报告全程不复用该旧解释。

---

## 六、预算账本（实验 GPU vs 服务器租用挂钟严格分列）与 Orca 多角色清册

### 6.1 完整实验 GPU 账本与独立服务器租用挂钟（[budget_ledger.json](../artifacts/phase3b/budget_ledger.json)）
- **账本一致性**：共 `48` 条无重叠区间记录，`active_run = null`，各条由 epoch 复算累加 `27,359.242238 s` 与账本汇总字段差值严格 **`0.000000 s`**；历史只读基线 [artifacts/phase3a/budget_ledger.json](../artifacts/phase3a/budget_ledger.json)（SHA-256 `b857260d…125f`）零修改。前 32 条冒烟子项按 epoch 差准确计时，其 `start_iso` 标签误填为结束时间（已披露并保留原件）。

| 阶段 / 子任务 | 账本条数 | 实耗实验 GPU (s) | 实耗实验 GPU (h) | 说明 |
|---|---:|---:|---:|---|
| T1 冒烟 v2（Check 1 失败） | 2 | `347.443364` | `0.096512` | 暴露原生 GPU 物理步非确定性 |
| T1 冒烟 v3（Check 2b 失败） | 8 | `1,451.414736` | `0.403171` | Check 1 & 2a 过；暴露 probe `cuda_graph_policy` |
| T1 冒烟 v4（Check 3 失败） | 10 | `1,812.959072` | `0.503600` | Check 1–2c 过；暴露 eager 副本步间重同步 |
| **T1 冒烟 v5（7/7 PASS）** | **12** | **`2,103.745459`** | **`0.584374`** | 全部 7 项冒烟门禁完整通过 |
| T2 `D'42` 正式训练（Seg1 + Seg2） | 2 | `7,187.465986` | `1.996518` | `3,605.72 s` + `3,581.75 s` |
| T2 `D'42` 中点 `eval_2000` (`12×8`) | 1 | `585.682890` | `0.162690` | 仅日志 |
| T2 `D'43` 正式训练（Seg1 + Seg2） | 2 | `7,165.472886` | `1.990409` | `3,591.75 s` + `3,573.73 s` |
| T2 `D'43` 中点 `eval_2000` (`12×8`) | 1 | `587.141841` | `0.163095` | 仅日志 |
| T3 `D'42` 5 项正式 `eval_4000` (`12×32`) | 5 | `3,068.956515` | `0.852488` | `robust es42/43/44` + `phys_clean` + `clean_f0` |
| T3 `D'43` 5 项正式 `eval_4000` (`12×32`) | 5 | `3,048.959489` | `0.846933` | `robust es42/43/44` + `phys_clean` + `clean_f0` |
| **Phase 3B 实验 GPU 合计** | **48** | **`27,359.242238`** | **`7.599790`** | **低于 `9.0 GPU-h` Stage 3-1 规划检查线（`exceeded=false`）** |
| 历史 Phase 0–3A 累计实验 GPU | — | `272,681.648093` | `75.744902` | Phase 0–3A 只读基线 |
| **项目累计实验 GPU 总计** | — | **`300,040.890331`** | **`83.344692`** | 实验 GPU 累计总量 |
| **独立服务器租用挂钟（单独分列）** | — | **`68,496.165879`** | **`19.026713`** | 自 `2027-01-01T17:37:00+08:00` 至末次记账刷新（末条记录结束 epoch 为 `68,496.162556 s`，早 `0.003324 s`）；旧 20h 租用上限已作废不强制 |

### 6.2 Orca 原生多角色调度与独立审查凭证（Run `run_36ec99387dd9`）
所有任务均通过 Orca 原生 `Run / Task / Worker / Dispatch` 派发并核验配置模型、档位与实现/审查分离（共 39 条派发：37 条前置 + 2 条 T5 双独立终审）：

| 阶段 / 任务 | 角色 | 配置模型与档位 | Task / Dispatch ID | 产出 / 结论 |
|---|---|---|---|---|
| T0-C 冻结锁复核 | C | Antigravity `gemini-helium` `high` | `task_a4a2216eca9b` / `ctx_2404b4eaf891` | [provenance_and_frozen_lock.md](../artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.md) |
| T0-D 实现前工程预审 | D | Codex `gpt-6.3-astra` `medium` | `task_b472ed7a72f6` / `ctx_a1276c98d41c` | **`READY_FOR_IMPL`** ([t0_protocol_and_design_audit_d.md](../artifacts/phase3b/T0_protocol/t0_protocol_and_design_audit_d.md)) |
| T0-B I-R 实现与 4 轮审计修复 | B | Claude Code `deepseek-v4.1-flash[1M]` `max` | `task_868c257eaf30`..`task_896a15d43151` (`term_23c5`/`term_fdb5`) | `InstinctMJ` 2 处 diff + 全部隔离脚本 + `t0_b_*_report.md` |
| T0-C CPU 单测与独立分析管线 | C | Antigravity `gemini-helium` / `gemini-4-hydrogen` `high` | `task_43c9c808b2a8`, `task_15c2f802c7e0`, `task_daf3e443f7f4`, `task_4fe848e8fb9b`, `task_59209b9f1637` | 24/24 IR 单测 + 12/12 分析器单测（0 GPU） |
| T0-D 5 轮代码审计 | D | Codex `gpt-6.3-astra` `medium` | `task_34821240bc29` → `task_d76186182c28` (`ctx_b0b4e272aff2`) | 5 轮闭环 13 项发现 → **`GO_SMOKE`** |
| T1 冒烟诊断、Check-1/Probe/Graph 审计与 v5 执行 | B + D | B: `deepseek-v4.1-flash[1M]` `max`; D: `gpt-6.3-astra` `medium` | D: `task_fb734500ef96`..`task_17c810f05449`; B: `task_a0c1d1e14368` (`ctx_bc4b7ba6b6fa`) | `GO_SMOKE_V3/V4/V5` → **`t1_smoke_v5` 7/7 PASS** |
| T2-B1 / T2-B2 串行正式训练 | B | Claude Code `deepseek-v4.1-flash[1M]` `max` | `task_9c2d8e73d254` (`ctx_8e067542aedc`), `task_cfab66c7e589` (`ctx_94e1838d1235`) | `D'42` & `D'43` `0→2000→4000` + `eval_2000` 全成 |
| T3-B1 / T3-B2 10 项正式评估 | B | Claude Code `deepseek-v4.1-flash[1M]` `max` | `task_e5b077e1f255` (`ctx_2fd31becc101`), `task_b4e41839d012` (`ctx_cdf40d04cd36`) | 10×384 = 3,840 回合 0 未完成，全部不变量通过 |
| T4-C 全量统计、绘图与清册 | C | Antigravity `gemini-4-hydrogen` `high` | `task_2dc9e5473806` / `ctx_9ab051500c4a` | **`SAFETY_VETO_NO_GO`** + 5 图 + 无自哈希清册 |
| **T5-Audit-D 独立工程与数据终审** | **D** | **Codex `gpt-6.3-astra` `medium`** | **`task_0af4652bb52f` / `ctx_562e360dcdfc`** | **0 P0，确认 Rank 3 `SAFETY_VETO_NO_GO`；全部 4 P1 + 2 P2 已合入** ([t5_final_audit_d.md](../artifacts/phase3b/T5_review/t5_final_audit_d.md)) |
| **T5-Sci-E 独立科研终审** | **E** | **Antigravity `claude-opus-5-5` `medium`** | **`task_578b72b4fe36` / `ctx_96704c3f3467`** | **`REVISE_REPORT → 归档 GO`；全部 2 P0 + 9 P1 + 12 W 已合入** ([t5_scientific_review_e.md](../artifacts/phase3b/T5_review/t5_scientific_review_e.md)) |

---

## 七、导师科研目标进展对照与后续可选路径（不自动启动下一阶段）

### 7.1 对照导师三项核心任务与时间节点（距 1 月 16 日训练截止余 14 天 / 距 1 月 28 日最终交付余 26 天）
1. **参考 ACP 复现（阶段进展；尚未达到原论文定量对等）**：已完成 Stage 1 跟踪器在真实 MuJoCo/InstinctMJ 栈上的可复查搭建与多评估种子/因子化评估闭环（小规模 8 训练 + 4 未见动作，`robust` Train-8 绝对成功率约 `26%–32%`）；**尚未建立与原 ACP 论文报告跟踪性能的定量对等**，亦未扩展至全 863 动作或 Stage 2/3。
2. **MBRL 改进训练（双训练种子方向一致的正向证据）**：在 `n_train_seeds = 2` 下，Phase 1B–3A（详见 Phase 3A `e3_*` 表）于 2 训练种子 × 2 模态 × 3 评估种子共 `12/12` 评估单元上均观察到 **`RWIS α = 0.5`** 方向一致的正向增益（Phase 3A 3 评估种子深度 Train-8 均值 `+9.11 / +6.64 pp`）。
3. **从高程改深度（深度−高程差距尚未在未见动作闭合；I-R 归档为预注册阴性结果）**：Phase 2A/2B 建立 matched-1024 双种子深度 vs 高程基线；Phase 3A 证伪 dim-41 110× 误判并排除单一 Group P 因子归因；Phase 3B 完成单一匹配干预 I-R（`w = 1.0`）的严格对照检验：按预注册 G1 判为 **`SAFETY_VETO_NO_GO`**（Rank 3，`S_CF0_42` 触发；反事实地，即便无该否决亦因双种子均未达 `C_621` 而至多为 Rank 6 `INCONCLUSIVE_STOP`）。描述性上，`c621`/`c812` 双种子方向为正但未达门槛且回合级 CI 含 0，未见动作 `Unseen-4` 上 `H1024` 仍双种子领先（`c746`/`c674` `D' − H1024` 介于 `-4.2` 至 `-18.8 pp`）；初始化时刻编码器梯度以辅助项为主（`99.7×`）与训练期 `wm/recon` 抬升 `+0.0083 / +0.0072` 与 H1 相容，但在 `n_train_seeds = 2` 下无法与训练重跑方差（H2）区分。该结果作为一次预注册阴性结果归档。

### 7.2 面向外部总控与导师的后续可选方案（距 1 月 16 日余 14 天；所有方案均须经外部批准，严禁自动启动）
- **方案 A（推荐默认稳健归档路径 — 零新增训练 GPU；须经外部总控/导师批准后执行）**：接受 Phase 3B `SAFETY_VETO_NO_GO` 裁决，不再对当前 `I-R (w = 1.0)` 追加 `seed=44` 或反复调参；直接将 Phase 0–3B 完整可复查证据链（Stage 1 复现 → RWIS 跨种子改进 → 深度/高程对照与因子化归因 → I-R 预注册对照与阴性结果机制分析）整合为 1 月 28 日最终交付报告与展示材料。
- **方案 A+（可选零训练既有权重诊断 — 仅在外部授权后执行，低 GPU 评估成本）**：不启动任何新训练，直接利用现有冻结 `B4x-D` 与 `D'4x` 的 `model_2000/4000.pt` + `acp_state_*.pt` 测量：（1）训练中后期（iter 2000 / 4000）编码器辅助 vs 重建梯度范数比与余弦；（2）从 `z` 线性探针解码 `9×7` 高程扫描的 MAE 对照（直接检验 H1/H3 表征假说）；（3）iter-4000 下 `D'` vs `B-D` 的 `k=1..8` 潜变量滚动误差对照（直接检验 H3）。
- **方案 B（仅当外部另行立项新预注册与预算审批时）**：不再重复 `w = 1.0`。须注意，在 iter-0 未训练固定批上 `w = 0.01` 约对应 `1.00×` 梯度比、`w = 0.05` 约对应 `4.99×`，且训练中后期梯度比未知、在 Adam 下范数匹配亦未必最优；若在 1 月 16 日前推进新训练，应先以方案 A+ 实测 iter-2000/4000 梯度比，再针对**单一新权重**（双种子匹配训练+评估约 `6 GPU-h`；若扫 2 权重×2 种子则属权重扫描，需 `11–12 GPU-h > 9.0 h` 规划线及多重性控制）提交全新独立预注册。

### 7.3 适用于所有方案的硬性约束
- 不在 `SAFETY_VETO_NO_GO` 下启动 `seed=44`；
- 不事后放宽 `S_CF0`、`C_621` 或任何预注册门禁阈值；
- 不在 1 月 16 日截止期前仓促扩张至全 863 动作或 Stage 2/3；
- 未经外部总控/用户明确指令，不执行 `git push`、关机、续费或新租机器。
