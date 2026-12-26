# ACP 新会话交接

**截至 2026-12-26 22:58（北京时间），Phase 1C（`seed=43` RWIS 跨随机种子复验）已全部完成并通过独立数据审计（`PASS_WITH_NOTES`）与独立科研审查（`GO with guardrails`），当前状态 `COMPLETED`，GPU 已空闲，等待用户明确批准 Phase 2（深度图对照）。**

## Phase 1C 核心结论与证据

详见中文总报告 [docs/phase1c_report.md](docs/phase1c_report.md)，所有原始证据严格隔离在 `artifacts/phase1c/` 与 `experiments/phase1c/`（Phase 1B 只读未动）：

1. **Seed 43 完整复验通过既定胜出标准，跨两种子方向一致，但幅度收窄且高动态阈值动作存在分岔**（4000 轮，2048 环境，`12×32 = 384` 回合/组，固定 `eval_seed=42`，0 未完成）：
   - **Seed 43 Train-8（A43 → B43）**：`P1` **`0.5333 → 0.5862`（`+0.0529`）**、`P2` **`0.3398 → 0.3984`（`+5.86 pp`，`87/256 → 102/256`）**、`strict` **`0.3086 → 0.3438`（`+3.52 pp`）**；8/8 训练动作成功率不退化（最差 `0.00 pp`），通过选项 B 胜出标准（选项 A `≥ +6.0 pp` 差 1 回合）。
   - **Seed 43 Unseen-4**：`P2 = strict` **`0.0313 → 0.0703`（`+3.91 pp`）**（`746/674` 平均 `+7.81 pp`），但 `P1` 下降 **`0.4723 → 0.4179`（`-0.0544`）**。
   - **跨两种子四组汇总（`A42/B42/A43/B43`）**：Train-8 两种子均值 **`ΔP1 = +0.1097`**（范围 `[+0.0529, +0.1666]`）、**`ΔP2 = +14.45 pp`**（范围 `[+5.86, +23.05] pp`）、**`Δstrict = +4.49 pp`**；Unseen-4 `ΔP2 = +9.38 pp`（方向一致），`ΔP1` 混合（`+0.0153 / -0.0544`）。
   - **逐动作复现分化**：稳定受益于 **`812`**（两轮 B 组均 `15/32 = 46.9%`）、**`62`**（`+18.8 / +6.3 pp`）及未见 `746/674` 成功率；但 B43 中 **`831` 仍为 `0/32`**（全死于第 42–51 帧），**`846` 仅 `2/32`**（vs seed 42 的 `18/32` 与 `17/32`）；`45`/`829`/`852` 两组仍未解。
2. **机制与动作质量验证**：
   - **RWIS 执行无误**：精确 50/50 切分（`3,584,000 / 3,584,000`，`fallback=0`），`831` bin-0 动作内想象起点占比从 `32.06%` 升至 **`56.93%`（`+24.87 pp`）**（与 seed 42 的 `31.57% → 56.40%` 几乎一致）；`831` 未突破最可能源于 RWIS 仅重加权回放池已有状态、在 4000 轮下遇陡峭起跳阈值分岔。
   - **动作质量（`812/831/846`）**：非严格成功子集接触一致性 `0.943–0.986`、骨盆 XY 中位 `0.164–0.302 m`，超限主要由上肢手部（`L_Hand/R_Hand` `0.42–0.63 m`）主导，但 `846` 翻越手部偏差较大（`maxdev` 中位 `0.542–0.727 m`）可能涉及不同撑手策略，且 `812` B43 有 2 例 `R_Knee` 超限。
   - **工程专项**：评估/M2 无损 `metadata.yaml` 缓存因 MuJoCo Warp step-0 `1.4e-6` 浮点非确定性未过 `1e-6` 逐回合一致门槛，按规默认关闭保持协议完全一致；历史 `solver iterations limit reached` 警告审计定性为 `LOW_INSTABILITY_RISK_KNOWN_SOLVER_CAP`（0 预热后 NaN/Inf、0 `bad` 状态，不改物理求解配置）。
3. **双独立审查与视频**：
   - `T4-Review-C`（[t4_final_audit.md](artifacts/phase1c/T4_review/t4_final_audit.md)）：**`PASS_WITH_NOTES`**，9/9 类核验通过、0 阻塞差异（账本/M2/哈希差 `0.000e+00`，8/8 视频零错误解码）。
   - `T4-Sci-E`（[t4_scientific_review.md](artifacts/phase1c/T4_review/t4_scientific_review.md)，Opus 5.5 Medium）：**`GO with guardrails`**（方向复现、幅度未复现，认可冻结 RWIS `α=0.5` 推进 Phase 2 并给出非劣效与共同终点护栏）。
   - 8 段 Seed-43 三画面 MP4 + 8 张关键帧拼图：[videos_manifest.json](artifacts/phase1c/T4_analysis/videos/videos_manifest.json)。

## 权重、预算与运行状态

- **A43 终轮权重**：`experiments/phase1c/arm_a/logs/instinct_rl/g1AcpTrackV1/2026-12-26_15-46-33_g1AcpTrackV1_supermimic/model_4000.pt`（sha256 `25626e8b…5031`）+ `acp_state_4000.pt`（sha256 `71be9d30…4408`）
- **B43 终轮权重**：`experiments/phase1c/arm_b/logs/instinct_rl/g1AcpTrackV1/2026-12-26_19-23-31_g1AcpTrackV1_supermimic/model_4000.pt`（sha256 `4ce229b0…dc27`）+ `acp_state_4000.pt`（sha256 `79cae4e3…d277`）
- **代码版本**：`InstinctMJ` @ `bfe11a7`（干净）、`mjlab` @ `ffdc192`（干净）。
- **GPU 与租用账本**（[artifacts/phase1c/budget_ledger.json](artifacts/phase1c/budget_ledger.json)）：
  - Phase 1C 实际 GPU：**`25,151.89 秒`（`6.9866 卡时`）**（14 次运行全部入账，`active_run=null`）
  - 阶段服务器租用挂钟时长：自 `13:17:17` 至归档约 **`9.7 小时`**（GPU 阶段结束时 `8.0166 小时`；容器自 `12:26:20` 开机起约 `10.5 小时`）
  - 项目累计实验 GPU：**`141,132.54 秒`（`39.2035 卡时`）**（实验时间累计，不等于 GPUFree 平台真实余额）。
- **硬件与进程**：RTX 4090 空闲（`73 MiB`，0 计算进程）；Orca Run `run_85483f5e9645` 全部任务已结束归档。

## 下一步建议（等待用户明确批准）
- **推荐启动 Phase 2（深度图 Tracker 受控对照）**：冻结 `ReturnBins + RWIS (α=0.5)` 为 Stage 1 基线，在相同 8+4 动作与地形上仅替换外感知输入（高程图→深度图），优先按 `T4-Sci-E` 护栏在 `seed=42/43` 双种子配对已有 `B42/B43`（协议哈希校验通过前提下），采用非劣效标准并同步监测 `strict_success`、下肢/手部 `maxdev` 及外感知消融/地形高度扰动探针。
