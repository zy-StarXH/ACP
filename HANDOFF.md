# ACP 新会话交接

**截至 2027-01-01 09:15（北京时间），Phase 2B（鲁棒性因子化归因 + Seed-43 完整四臂 Matched-1024 跨种子复验 + 下一阶段门禁决策，Orca Run `run_6ce275a4cc59`）已全部完成并通过 T4 独立双审：`T4-Review-D`（Codex `gpt-6.3-astra` `medium`，`PASS_WITH_NOTES`，0 P0）与 `T4-Sci-E`（Opus 5.5 `medium`，归档 `REVISE_REPORT → GO`、Phase 3 `GO_WITH_GUARDRAILS`）。全部 P0/P1/P2/W 修订已落入终稿 [docs/phase2b_report.md](docs/phase2b_report.md)（SHA-256 `56c2563c…ab71`）。当前状态 `COMPLETED`，GPU 空闲（`116 MiB`, `0%`, 0 计算进程），仅完成安全本地 Git 提交，未 `git push`、未关机、未启动 Phase 3，交外部总控验收与推送。**

## Phase 2B 核心结论与证据

详见中文总报告 [docs/phase2b_report.md](docs/phase2b_report.md)，所有新产出严格隔离在 `artifacts/phase2b/` 与 `experiments/phase2b/`（Phase 0–2A 及 `artifacts/phase2a/budget_ledger.json` 只读未动，`InstinctMJ` 干净 @ `bfe11a7`，`mjlab` 干净 @ `ffdc192`）：

1. **T0 协议锁定、Phase 2A 对账与 Pass-2 `+6 cm` 隔离恢复**：
   - 预注册锁定 [preregistered_protocol.md](artifacts/phase2b/T0_protocol/preregistered_protocol.md) 与正交/完备的 Group S (`|S|=10` 深度 / `6` 高程) × Group P (`|P|=13`) 配置差分；独立 CPU 审查拦截并修复 P0-1 `eval_seed` 覆盖缺陷并经 `9/9` GPU 冒烟实证；形式对账 Phase 2A 丢失任务 `task_de8a0157f972`（未重跑 Phase 2A）。
   - 隔离恢复缺失的 Pass-2 `+6 cm` 条件（`hit_z` 抬升中位误差 `5.34e-7 m`，`0/480` 未完成，不与 Pass-1 混算），并发现 Family B `s0` 初态按 `sign(dz)` 分裂。
2. **T1 冻结 `seed=42` 机制诊断（`12×32=384` 回合/组）**：
   - **T1a 高程 `clean_f0`**：`B42-H1024` `32.81% → 38.28%`（`+5.47 pp < 14 pp`，未触发通用扰动阈值）；`A42-H1024` `29.69% → 30.86%`（`+1.17 pp`）。
   - **T1b 2×2 因子化 clean**：`B42-D` `robust 27.73% → sensor_only_clean 28.91% (+1.17 pp, 5.45%, CI [-23.41%, +29.03%]) → physics_only_clean 43.75% (+16.02 pp, 74.55%, CI [+57.69%, +91.80%]) → clean_f0 49.22% (+21.48 pp, 交互 +4.30 pp = 20.00%)`；`B42-H1024` `32.81% → 36.72% (+3.91 pp, 71.43%) → 43.36% (+10.55 pp, 192.86%) → 38.28% (+5.47 pp, 交互 -8.98 pp)`。
   - **关键洞见与边界**：在全量 D435i 噪声 + 1 步延迟开启的 `physics_only_clean` 下，`B42-D` 已与 `B42-H1024` 持平（`43.75% vs 43.36%`），**编码器门禁 FAIL**（`5.45% << 50%`）；但须谨慎界定：Group P 捆绑了 8 项物理 DR + 执行器延迟 + 重置位姿/速度随机化 + 评估动作噪声 `0.1`，对前视相机并非感知中性（影响头部视角与轨迹偏离），且仅在单种子验证。
   - **T1c `eval_seed=43`**：冻结 seed-42 Unseen-4 交互由 `-17.97 pp (es42)` 变为 `-7.81 pp (es43)`（`|Δ|=10.16 pp > 8 pp`），证实高评估方差。
   - **T1d 活体配对 `z`（`2,710` 帧）**：`B42-D` `‖z(noisy)−z(clean)‖₂/‖z_std_wm‖₂ = 0.3239 (d0) / 0.3405 (delayed)`（`A42-D` `0.3119 / 0.3284`），并发现潜变量 **dim 41 存在 ~`110×` WM 归一化坍缩**（`wm_z_std=0.01743` vs 经验 `1.91464`）。
   - **T1e `12×16` 因果探针**：Suite A（`B42-D` 同动作深度互换，cross `ΔP2=-3.91 pp`, `‖Δa‖₂=0.6054`）与 Suite C（`B42-H1024` Design A 纯视觉偏移，`0` `s0` 偏移）PASS；Suite B（`B42-D` Design B）**`FIDELITY_FAILED`**（`846/852` `s0` 偏移、`height_scanner` 泄漏 `5.84 m`、Flat-5 动作偏移 `0.545`），诚实排除，不做深度纯视觉因果宣称。
3. **T2/T3 全新 `seed=43` 四臂 Matched-1024 前瞻性复验（`eval_4000`, `12×32`, 0 未完成、0 NaN/Inf）**：
   - **`robust` (`eval_seed=42` PRIMARY)**：`A43-H1024` T8 `0.4874 / 26.17% / 25.78%`（U4 `0.4503 / 7.03%`）；`B43-H1024` T8 `0.5141 / 31.25% / 28.12%`（U4 `0.4218 / 7.03%`）；`A43-D` T8 `0.4392 / 20.70% / 20.31%`（U4 `0.3682 / 3.12%`）；`B43-D` T8 `0.4816 / 23.83% / 22.66%`（U4 `0.3985 / 1.56%`）。
   - **`clean_f0` (`eval_seed=42` 严格分列)**：`A43-H1024 25.78%`, `B43-H1024 58.98%`, `A43-D 30.47%`, `B43-D 32.42%`。
   - **`robust` (`eval_seed=43` SECONDARY)**：`A43-H1024 23.83%`（U4 `7.81%`）, `B43-H1024 30.08%`（`8.59%`）, `A43-D 18.36%`（`2.34%`）, `B43-D 27.34%`（`3.12%`；`c45` `1/32` 非严格成功）。
   - **非劣效（NI）FAIL**：`B43-D − B43-H1024` `robust es42` Train-8 `-7.42 pp` / Train-6（去 `831/846`）`-11.46 pp` / 最差 `c62 -31.25 pp`；双种子均值 Train-8 `-6.25 pp` / Train-6 `-8.59 pp` / 最差 `c621 -25.00 pp`。跨全部 8/8 `robust` 单元（种子×RWIS×评估种子）深度全为负差（`-0.78` 至 `-8.99 pp`），且 `c621` 在 4/4 独立训练对全落后（`-18.75` 至 `-28.12 pp`）却在 `clean_f0` 全员 `100%`。
   - **RWIS 与 Unseen-4 复现**：RWIS 在 8/8 `robust` Train-8 单元全正（深度均 `+6.9 pp`、高程 `+3.8 pp`）；Unseen-4 负向交互 **NOT_REPLICATED**（`s43 robust es42`: 交互 `-1.56 pp`, `D-RWIS -1.56 pp`; `es43` `0.00 pp`; `clean_f0` `D-RWIS -1.56 pp`, 交互 `-14.84 pp` 由高程 `+13.28 pp` 驱动）——受低地板限制，按预注册维持 **`RWIS α=0.5` 为 Stage 1 共享默认**。
   - **RWIS / M1 / 媒体**：`B43-D` 与 `B43-H1024` 均精确 `3,500` 次 RWIS、`1,792,000 / 1,792,000`、`fallback=0`；`M1 831@f65` 全员 `0/32`；6 张 200 DPI 图表（[T3_analysis/](artifacts/phase2b/T3_analysis/)）+ 8 段含深度画中画 F0 视频（`2.32 MiB`, 0 错误，[videos_manifest.json](artifacts/phase2b/T3_analysis/videos/videos_manifest.json)）。

## Seed-43 终轮权重、独立审查与预算账本

- **四臂终轮权重 SHA-256**（736 张量全有限，详见报告 §5.2）：
  - `B43-D`: `model_4000.pt` `7075d412…0a25` + `acp_state_4000.pt` `68e4f760…678`（含 `latent_dec` 8/8）
  - `B43-H1024`: `model_4000.pt` `f9249350…d2fb` + `acp_state_4000.pt` `0649fdae…fcb4`
  - `A43-D`: `model_4000.pt` `cd42e18e…91a3` + `acp_state_4000.pt` `52a1f958…955`（含 `latent_dec` 8/8）
  - `A43-H1024`: `model_4000.pt` `431e9b68…98d4` + `acp_state_4000.pt` `ab625ceb…6944`
- **双独立审查**：
  - `T4-Review-D`（[t4_final_audit.md](artifacts/phase2b/T4_review/t4_final_audit.md)）：**`PASS_WITH_NOTES`**（0 P0，全量 32 CSV / 102 清册 / 736 张量 / 69 账本 / 6 图 / 8 视频复算，全部 5 P1 + 3 P2 已改）。
  - `T4-Sci-E`（[t4_scientific_review.md](artifacts/phase2b/T4_review/t4_scientific_review.md)）：归档 **`REVISE_REPORT → GO`**（全部 P0-1..3 / P1-1..10 / W1..W5 已改），Phase 3 **`GO_WITH_GUARDRAILS`**。
- **GPU 与租用账本**（[artifacts/phase2b/budget_ledger.json](artifacts/phase2b/budget_ledger.json)，69 条运行记录 `diff=0.00 s`，`active_run=null`）：
  - Phase 2B 实验 GPU：**`57,795.75 秒`（`16.0544 卡时`）**（含 T1-e 首试 8 条诚实错误记录 `8.03 s`）
  - 项目累计实验 GPU：**`250,449.64 秒`（`69.5693 卡时`）**
  - Phase 2B 服务器租用挂钟（`2026-12-31 15:12:00` → `2027-01-01 08:28:37`）：**`62,197.86 秒`（`17.2772 小时`）**（与实验 GPU 严格分列）
- **硬件与进程**：RTX 4090 空闲（`116 MiB`, `0%`, 0 计算进程）；Orca Run `run_6ce275a4cc59` 全部 20 项任务已结项。

## 下一步建议（交外部总控验收与决策，严禁擅自启动 Phase 3 或推送）
按 `T4-Sci-E`（`GO_WITH_GUARDRAILS`）面向 **2027-01-28 终期目标** 推进收敛式 Phase 3（保持 `RWIS α=0.5` 共享默认，明确将 `831/45/829/852` 地板突破、RWIS 调参和 2048 尺度划出范围）：
1. **Stage 3-C（零 GPU CPU 预检，≤1 天）**：核查训练期是否含评估 `action_noise=0.1` / `delay_max_lag=4` / 重置范围、从现有 CSV 出逐动作 T1-b 表、核查 dim-41 相对 `wm_z_std` 影响与任务相关 `Δz` 参照尺度。
2. **Stage 3-0（预注册纯评估门禁，~`5.5` 卡时 GPU）**：`seed=43` T1-b 复验（4 组）+ **Group P 4 项单子因子消融**（单关动作噪声 / 执行器延迟 / 重置随机化 / 8 项物理 DR，16 组）+ 第 3 评估种子 `es44`（8 组）。
3. **Stage 3-1（单一匹配 2 种子训练干预，~`8–15` 卡时，GPU 硬截止 1 月 16 日）**：按门禁 G0 仅选一项干预——动作噪声主导 ⇒ **I-A**；延迟/物理 DR 主导 ⇒ **I-D**；重置位姿/弥散/G0-A 失败 ⇒ **I-R**（`depth_enc` 增加特权 `9×7` 高程辅助预测头直击 G2）。满足 G1（`robust` Train-6 3 评估种子均值 `D′−D ≥ +5 pp` 且 `c621 ≥ +12.5 pp` 双种子成立）则 **GO**，双种子 `< +2 pp` 则立即 **NO-GO** 转入诚实负面机制报告写作，1 月 21 日冻结文本、1 月 28 日交付。
