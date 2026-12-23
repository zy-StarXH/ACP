# D 配对证据独立复核（CPU 只读）

- 任务 `task_b8f9cde7b6da` / `ctx_0f3f78a6867b`；对象：B 的 `arm_base`（noise 0.1）/ `arm_noise0`（noise 0）采集，H0 `model_30000.pt`。
- 只读 H0 与 B 证据；未用 GPU、未重跑评估或训练、未改原件/状态/Git；只写 `artifacts/phase1_diagnosis/D/pair/`。PROJECT_STATE 为 RUNNING。

## 结论
1. **采集确实在 reset 之前**（源码+实测）。`on_post_step` 插在 `vec.step` 之后、`done` 处理与 `reset_cohort` 之前；`auto_reset=False` 时 `ManagerBasedRlEnv.step` 不调用 `_reset_idx`。实测：`qpos` 骨盆与评估器 FK 骨盆差 0.0，`pelvis_err` = `qpos − 参考骨盆` 差 0.0，且用这些捕获值复算的终止判据与环境标记**逐步全等**（见 2）。如果采到的是 reset 后状态，这一点不可能成立。
2. **阈值直接验证**（两臂全部活动步，base 9,791 / noise0 9,499）：
   | 判据 | 源码 | 复算 vs 环境标记 | 最近未触发 / 最小触发值 |
   |---|---|---|---|
   | 脚 3D > 0.5 m（踝 roll 链） | `feet_far_from_ref` | 31/31、32/32，不一致 0 | 0.49978 / 0.50061 m |
   | 骨盆 \|Δz\| > 0.25 m | `pos_far_from_ref(height_only)` | 11/11、9/9，不一致 0 | 0.24676 / 0.25022 m |
   | 骨盆 XY > 0.5 m | `pos_xy_far_from_ref` | 两臂均从未触发（最大 0.477 / 0.343 m） | — |

   首次越线与首次标记都在同一步（滞后 0 步）。终止用的参考 `reference_frame` 在物理子步里按时间插值推进，评估器用 `motion.current_frame()`（取整帧）加 FK，两者在全部步上的判定一致。
3. **重叠标记**：base 在首次完成时有 3 个回合多项同时触发（2 个 `骨盆z+脚`，1 个 `骨盆z+倾斜+脚`），noise0 有 1 个；`dataset_exhausted` 与失败项同时触发的为 0。`eval_tracker` 的 `cause` 按项累加，所以各原因之和大于回合数（base 43 > 39 个失败回合），这是设计如此，不是重复计数错误。
4. **非干预差异与因果边界**：34 个 `init_*` 数组（含 CPU/CUDA RNG 状态）全部逐位相等；第 0 步 `obs`、`a_pre`、`a_eps` 逐位相等，`qpos` 从第 0 步起分叉（这是干预本身）。首个 reset 数量差异在**第 47 步**（6 vs 7）；在共同活动的 env 上，`a_eps` 和观测噪声从**第 49 步**起不同（历史项从第 50 步起）。噪声项在第 1–5 步出现的 ≤1e-6 差异，是"实际值 − 无噪值"相减时的浮点误差，不是随机流分叉。`contact_targets` 在第 22 步的差异来自有效掩码变化，属于干预的下游效应。机制：完成的 env 会被重置成 batch[0] 动作陪跑，reset 次数不同改变了全局 CUDA RNG 的消耗量。**因果上可干净归因的只占 24.9% 的共同 env-步（2,342/9,416），完全落在分叉前的只有 831 的 8 个回合**。唯一翻转的 env23（418 ep7）在 noise0 第 297 步失败、base 第 576 步完成，都远在第 49 步之后，因此**不能把这次翻转归因于动作噪声**。
5. **动作时序**：`a_applied == clamp(a_pre + noise·eps, ±20)`，差 0；第 t+1 步观测的 `last_action` 最新槽等于 `a_applied[t]`，差 0；`init_obs_policy == obs_policy[0]`。延迟语义沿用 B 的实测（lag 0–3 当前目标 100%，lag 4 上一步 99.53%），本轮未复测。
6. **估计位姿与实收目标**：用捕获的 `qpos` 历史（6 个控制步、按延迟线性插值，四元数做符号对齐后 lerp）加上漂移，**独立重建估计位姿**，再变换 `target_w_pos`。得到的结果与 `target_b_pos` 最大差 3.95e-5 m（约 7,960 个 env-步）。观测第 t 步的目标切片减去 t−1 步的无噪目标：有效项在 ±0.1 以内（最大 0.09999），无效项严格为 0；`raw_contact_targets[t] == target_b_pos[t-1]`，差 0。**注意索引约定**：`target_*[t]`、`qpos[t]` 都是步进 t 之后的量，对应的是 `obs_policy[t+1]`；同一索引直接相比会得到 0.86–0.95 m 的假差异。
7. **同状态 Actor**：直接从 checkpoint 读 normalizer（eps 0.01，与 B 采集逐位相同）和 MLP（ELU），在 CPU float64 上复算 19,290 个状态，与 `a_pre` 最大差 0.0038、相关系数 0.99999995（GPU TF32 舍入量级），与 B 一致。
8. **高程 scan 方向/原点：未发现实现疑点**。用录制的无噪 `raw_tracker_height_scan`，以数据集原语 `geoms.yaml`（tile 中心 = 参考原点，轴对齐 box 按 tile 裁剪）构建 MuJoCo C 模型，用 `mj_ray`（不走 warp）重建估计位姿、只取偏航、17×11 网格 0.1 m、起点高 5 m、竖直向下、最大 10 m、编码 `est_z − hit_z − 0.5`、按源码规则填补未命中。复核 1,660 帧 × 63 格（每个 env 取首段回合的若干帧）：**最大误差 4.2e-7 m**；其中 743 帧有超过 5 cm 的结构，块内未命中 0 个。负对照：x 镜像和改成 x 优先顺序时，帧最大误差中位数 0.458 m（98–99% 的帧超过 1 cm），所以方向、y 优先顺序、原点和偏航都得到确认。改用真实位姿时中位数 0.433 m（71–72% 的帧超过 1 cm）：50–100 ms 的里程计延迟加上 ≤5 cm 漂移，会让台阶边缘在 actor 的 scan 里错位约 1–2 格。这是 Table S2 的设计，不是 bug，但这是 829/831 这类跳跃动作的合理可疑因素。录制里只有无噪 scan，没有 GPU 的原始 `hit_pos`；`retry_shift` 第二次投射的路径因为块内 0 个未命中，在本数据中**没有被覆盖到**。

## 评估代码是否需要修复
- **评分不需要修复**：采集时机、阈值、参考时间、首次完成计分和多原因计数都与环境一致。
- 可选的诊断改进（不影响评分）：一是动作噪声改用独立的 `torch.Generator`；二是在配对分析里只把第一次 reset 数量分叉之前的步记为"纯干预"。观测噪声和 reset 抽样共用 mjlab 的全局 RNG，彻底解耦需要改上游，本轮不建议。
- 已知但与本六条动作无关的问题：`clip_family` 回退导致 get_up 的 z 门控没有生效（见 `D/report.md`）。

## 复现
```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
cd artifacts/phase1_diagnosis/D/pair
P=/root/gpufree-data/ACP/.conda/acp/bin/python
CUDA_VISIBLE_DEVICES="" $P scripts/check_capture.py   > evidence/check_capture.log 2>&1   # A/B/C/D、阈值、重叠、配对分叉、目标
CUDA_VISIBLE_DEVICES="" $P scripts/check_actor.py     > evidence/check_actor.log 2>&1     # 同状态 actor
CUDA_VISIBLE_DEVICES="" $P scripts/check_scan_rays.py > evidence/check_scan_rays.log 2>&1 # mj_ray 独立 scan + 负对照
CUDA_VISIBLE_DEVICES="" $P scripts/causal_window.py   > evidence/causal_window.log 2>&1   # 因果窗口
```
证据：`D/pair/evidence/{check_capture,check_actor,check_scan_rays,causal_window}.json` 及同名 `.log`。输入（只读）：`B/arm_{base,noise0}/capture.npz`、`capture_meta.json`、`model_30000.pt`、`datasets/raw/unitree_g1_parkour_94201b8e/{metadata.yaml,terrains/**/*.geoms.yaml}`。
