# ACP 新会话交接

**截至 2026-12-31 14:06（北京时间），Phase 2A（Stage 1 头部深度相机输入栈 × RWIS `matched-1024` 2×2 受控对照）已全部完成并通过 T4 独立双审（`T4-Review-D` Codex `gpt-6.3-astra` `medium` `PASS_WITH_NOTES`；`T4-Sci-E` Opus 5.5 `medium` 归档 `REVISE_REPORT → GO`、Phase 2B `GO_WITH_GUARDRAILS`），全部 P1/W1–W15 修订已落入终稿 [docs/phase2a_report.md](docs/phase2a_report.md)。当前状态 `COMPLETED`，GPU 空闲（`112 MiB`, `0%`, 0 计算进程），仅执行安全本地 Git 提交，未 `git push`、未关机，交外部总控推送并决策 Phase 2B。**

## Phase 2A 核心结论与证据

详见中文总报告 [docs/phase2a_report.md](docs/phase2a_report.md)，所有原始证据严格隔离在 `artifacts/phase2a/` 与 `experiments/phase2a/`（Phase 0–1C 只读未动，`InstinctMJ` 干净 @ `bfe11a7`，`mjlab` 干净 @ `ffdc192`）：

1. **2048 显存边界实测与 Matched-1024 完整 2×2 协议**：
   - 在 24 GiB RTX 4090 上，测试的两种 2048 环境深度配置（`cuda_graph_policy=True` 与 `False`）均于第 6 轮在 `wp_cuda_graph_launch` OOM（`cgp=False` 峰值 **`24,069 MiB = 23.505 GiB`**）。
   - 采用 **Matched-1024**（`num_envs=wm_batch=pi_batch=1024, wm_batches=10, utd=0.2, latent_windows=latent_recon_images=512`，设备显存深度约 `15.35 GiB` / 高程约 `12.27 GiB`）并新建 `A42-H1024 / B42-H1024` 配对控制，4 臂均从零跑满 4000 轮（`seed=42`, `eval_seed=42`, `--no-metadata-cache`, 0 未完成、0 NaN/Inf）。
   - 历史 2048 `B42`（`52.34%`）vs 新训 1024 `B42-H1024`（`32.81%`）相差 `-19.53 pp`（而 `A42-H1024 − A42 = +0.39 pp`），反映尺度/批量、RNG 流与高分岔动作回归的混合，严禁跨尺度直接比较。
2. **Matched-1024 2×2 终评（`eval_4000`, `12×32=384` 回合/组, `robust` F0；单种子耦合输入栈对比）**：
   - **宏观结果**：`A42-H1024` Train-8 `P1=0.5212 / P2=29.69% / strict=29.30%`（Unseen-4 `P1=0.4725 / P2=6.25%`）；`B42-H1024` Train-8 `0.5396 / 32.81% / 29.69%`（Unseen-4 `0.4711 / 16.41%`）；`A42-D` Train-8 `0.4484 / 21.09% / 20.70%`（Unseen-4 `0.4160 / 10.16%`）；`B42-D` Train-8 `0.5113 / 27.73% / 27.34%`（Unseen-4 `0.4056 / 2.34%`）。
   - **探索性非劣效（Depth − Height）双臂均 FAIL**：`B42-D − B42-H1024` Train-8 `ΔP1=-0.0282`（CI 下界 `-0.0690`）、`ΔP2=-5.08 pp`（CI 下界 `-10.94 pp` 越界；去 `831/846` 6 动作 `-5.73 pp`，再去 `45` 5 动作 `-6.88 pp`）且跨沟 `621` 单动作 **`-28.12 pp < -25.0 pp`**；`A42-D − A42-H1024` 为 `ΔP1=-0.0727 / ΔP2=-8.59 pp`。此外 `831/45/829/852` 四臂全 `0/32`，结论仅覆盖沟/慢跑/攀爬类动作。
   - **RWIS 效应与 Unseen-4 交互**：RWIS 提升深度 Train-8 **`+0.0629 P1 / +6.64 pp P2 / +6.64 pp strict`**，但在 `robust` Unseen-4 出现 `-17.97 pp` 单种子负向交互（`-23` 回合中 `-18` 来自 `746`，主因高程 RWIS `1→16/32`；深度侧 `-10` 回合中 `7` 个在 `674`）。在分列 `clean_f0` 下深度 RWIS 的 Train-8 增益扩至 `+15.23 pp` 而 Unseen-4 差缩至 **`-2.34 pp`**，更指向扰动脆弱性或单种子方差。
   - **严格分列 `clean_f0`（缺失高程对照）**：`B42-D` `27.73% → 49.22%`（`+21.48 pp`），`A42-D` `21.09% → 33.98%`（`+12.89 pp`）；因未跑高程 `clean_f0` 且同时关物理/动作 DR，不可断言深度特有或仅归因于 D435i 噪声/延迟。
3. **机制核验与固定权重 F0 探针**：
   - **RWIS**：`B42-D` 与 `B42-H1024` 均精确执行 `3,500` 次 RWIS 采样、`1,792,000 / 1,792,000`（50/50）、`fallback=0`；`A42` 两臂 `0` 次 RWIS 采样（策略更新仍均为 `3,500` 次）。M1 `831@f65` 四臂全 `0/32`。M2 `train_wm_batch_seg2` 与 `eval_rollout_f0` 严格分列。
   - **T3 Family A（明确标注 OOD 诊断）**：`B42-D` `baseline_intact` `18.75%` → `ood_spatial_flip` `6.25%` (`‖Δa‖₂=0.91`)、`ood_blank_mid` `3.13%` (`1.50`)、`ood_blank_far` **`0.00%`** (`1.57`)；Unseen-4 P1 置远不变（`40.65% vs 40.60%`）。
   - **T3 Family B（物理同步 `±3/6 cm`，815 地形编译误差 `≤1.28e-15 m`，高程扫描仪实测误差 `<7e-7 m`）**：`B42-H1024` 呈单调趋势（Train-8 P2 `43.75% → 39.06% → 37.50% → 35.94% → 32.81%`，但不单独隔离感知）；`B42-D` 采用完整一致首轮汇总（不混第 2 轮），Flat-5 波动剧烈，受 8 回合共享种子混沌滚动影响大。
4. **双独立审查与媒体**：
   - `T4-Review-D`（[t4_final_audit.md](artifacts/phase2a/T4_review/t4_final_audit.md)）：**`PASS_WITH_NOTES`**，8/8 类全量独立复算，0 P0，全部 4 项 P1 与 2 项 P2 已处理。
   - `T4-Sci-E`（[t4_scientific_review.md](artifacts/phase2a/T4_review/t4_scientific_review.md)）：归档 **`REVISE_REPORT → GO`**（W1–W15 全部落实），Phase 2B **`GO_WITH_GUARDRAILS`**。
   - 7 张 200 DPI 图表（[T4_analysis/](artifacts/phase2a/T4_analysis/)）+ 10 段含 `20×30` 深度画中画 F0 视频（`1.99 MiB`, 0 错误，[videos_manifest.json](artifacts/phase2a/T4_analysis/videos/videos_manifest.json)）。

## 终轮权重、预算账本与运行状态

- **四臂终轮权重 SHA-256**（736 张量全有限，详见报告 §7.2）：
  - `B42-D`: `model_4000.pt` `c522475f…70b5` + `acp_state_4000.pt` `0eddede7…1041`（含 `latent_dec` 8/8）
  - `A42-D`: `model_4000.pt` `cac1f511…8ff1` + `acp_state_4000.pt` `f5bb9209…2cbd`（含 `latent_dec` 8/8）
  - `B42-H1024`: `model_4000.pt` `18d20cd6…cb3f` + `acp_state_4000.pt` `e99ea993…60b7`
  - `A42-H1024`: `model_4000.pt` `7a38dd45…c317` + `acp_state_4000.pt` `a2032f1b…1465`
- **GPU 与租用账本**（[artifacts/phase2a/budget_ledger.json](artifacts/phase2a/budget_ledger.json)，70 条运行记录 `diff=0.00 s`，`active_run=null`）：
  - Phase 2A 实验 GPU：**`51,521.35 秒`（`14.3115 卡时`）**
  - 项目累计实验 GPU：**`192,653.89 秒`（`53.5150 卡时`）**（历史累计，不等于平台余额）
  - Phase 2A 服务器租用挂钟（`12-30 19:31:00` → `12-31 13:44:04`）：**`65,584.19 秒`（`18.2178 小时`）**（用户 12-30 21:37 取消旧 20h 硬截断并完成续费）
- **硬件与进程**：RTX 4090 空闲（`112 MiB`, `0%`, 0 计算进程）；Orca Run `run_db653094ed4f` 全部任务已结束。

## 下一步建议（交外部总控决策，不擅自启动）
按 `T4-Sci-E` 分层方案推进 **Phase 2B**：
1. **Tier 0（廉价纯评估/CPU 诊断，2–4 卡时，最优先）**：高程臂 `clean_f0`、因子化“仅关传感器 vs 仅关物理 DR”消融、`eval_seed=43` 4 臂复评、CPU `‖z(noisy)−z(clean)‖/z_std` 与 Flat-5 step-0 跨 `dz` 像素差。
2. **Tier 1（约 9.3 卡时）**：`seed=43` 完整 **4 臂**（`A43-H1024 / B43-H1024 / A43-D / B43-D`）Matched-1024 跨种子复验（四臂统一 `robust + clean_f0`，预注册去 `831/846` 6 动作主终点与 Unseen-4 复现门禁）。
3. **Tier 2（仅当 Tier 0-b 通过门禁）**：针对 G2 的 `depth_enc` 训练信号干预（WM 潜在梯度回传 / 特权高程辅助头 / 想象带噪 `z`）。
