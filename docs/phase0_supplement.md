# Phase 0 补充验收｜Stage 1 高程图

**状态**　补充验收通过，已停止。512 环境、4 个真实配对地形完成 30 轮，含 22 次有效策略更新。可在授权后从 512 环境起步，首次全量初始化仍需观察。未启动正式训练。

## 1　源码与训练流程

以下路径相对 `InstinctMJ/src/instinct_mj/`，基线 a79a540，项目兼容版本 d83202f，mjlab ffdc192。任务 ID 为 `Instinct-ACP-Track-G1-v1`。

| 环节 | 路径与关键入口 |
|---|---|
| 数据与训练 | `scripts/acp/train_on_dataset.py` 读取 ACP_DATASET，转到 `scripts/instinct_rl/train.py` 的 main → launch_training → run_train |
| 注册与环境 | `tasks/acp/config/g1/__init__.py` 注册，`acp_tracking_cfg.py` 的 G1AcpTrackV1EnvCfg、make_scene_cfg，`tasks/acp/acp_env_cfg.py` 组装仿真与奖励 |
| 算法 | `tasks/acp/config/g1/rl_cfg.py` 的 g1_acp_track_instinct_rl_cfg、G1AcpTrackRunnerCfg 继承 `rl/acp/config.py` 的 ACPRunnerCfg |
| 模型 | `rl/supermimic/networks.py` 的 WorldModel、Critic，`rl/acp/optim.py` 的 MuonAdam |
| 训练与恢复 | `rl/acp/runner.py` 的 ACPRunner.setup_training、learn、save、load、_load_sidecar |
| 回放与评估 | `scripts/instinct_rl/play.py` 的 run_play 和 `scripts/acp/eval_tracker.py` 的 main |

Stage 1 训练的是 Tracker。数据给出身体各部位下一次应该接触的位置，Tracker 每 20 毫秒输出 23 个关节的目标偏移，动作缩放 0.25。后续 Planner 要学习选择接触目标，Stage 1 直接读取参考目标，不更新 Planner。

```mermaid
flowchart TD
    A[动作、地形、接触标签] --> B[重置 G1 并生成参考目标]
    B --> C[历史状态与动作、高程图、接触和目标]
    C --> D[Actor 输出 23 维动作]
    D --> E[MuJoCo Warp 前进 4 个物理步]
    E --> F[collect 写入真实状态、动作、接触与终止标记]
    F --> G[回放池采样完整 8 步窗口]
    G --> H[wm_update 预测状态变化与接触]
    H --> I[多步误差和接触损失反传更新世界模型]
    I --> J{世界模型独训结束}
    J -->|否| C
    J -->|是| K[从回放池选择起点]
    K --> L[Actor 与世界模型向前想象 32 步]
    L --> M[计算跟踪奖励、软终止和末状态价值]
    M --> N[跨步反传更新 Actor]
    M --> O[拟合回报目标更新 Critic]
    N --> P[记录指标并按间隔保存双文件]
    O --> P
    P --> C
```

Actor 的 468 维输入分为 375 维本体历史（角速度、重力投影、关节角、关节速度、上一动作，各 5 帧）、63 个局部高程值、27 个接触坐标和 3 个目标量。重力投影是姿态信息。环境另有 561 维 planner 及 353 维 critic 观测。实际价值网络用 `rl/acp/mdp.py::ACPMDP.critic_features` 另构特权特征，不能将 353 直接当作网络输入宽度。

`collect` 将真实仿真经验写入 ACPReplayBuffer。世界模型按当前状态、动作、地形和动力学条件预测 58 个状态增量与 9 个接触 logits。训练比较多步预测与真实轨迹，用分组加权误差和接触二元交叉熵更新。找不到完整窗口就继续采集，不计有效迭代。

`_imagine` 在世界模型中推演未来，`ACPMDP.reward` 衡量骨盆、关节、身体姿态和接触跟踪并扣除控制代价。`_policy_step` 用软终止概率衰减未来奖励，加上 Critic 的末状态估值，最小化负回报。普通 PPO 常用采样优势和裁剪概率比更新策略，这里通过可微预测轨迹把未来得分的梯度传回 Actor。Critic 再拟合想象回报目标。

## 2　仓库默认值（源码及 CLI 帮助）

| 参数 | 默认值及含义 |
|---|---|
| num_envs / max_iterations / seed | 4096 / 30000 / 42 |
| lr / pi_lr_scale | 恒定 0.0002 / 1.0，隐藏层部分权重用 Muon，其他用 Adam 或 AdamW |
| num_steps_per_env | None，按 replay_ratio=16 动态分配。每轮平均 10240 个真实环境转换，4096 环境交替采 2 或 3 步，512 环境采 20 步 |
| buffer_steps | 1000 个向量步，容量为 1000 × 环境数；无统一 replay_buffer_size |
| warmup_steps / wm_only_iters | 启动时先采 64 步，前 500 次有效迭代只更新世界模型 |
| wm_batch / wm_window / wm_batches | 每批 2048 个 8 步窗口，每轮 10 批，无统一 batch_size |
| pi_batch / horizon / policy_updates_per_iter | 2048 个想象起点，32 步，每轮 1 次策略更新 |
| critic_epochs / critic_minibatches | 5 / 4，gamma=0.99，lam=0.95 |
| save_interval / log_interval / evaluation_interval | 每 1000 轮及结尾保存，每 10 轮记日志；没有内置周期评估 |
| Actor | 468 → 512 → 256 → 128 → 23，ELU |
| Critic | Runner 独立价值网络，隐藏层 256 → 128，LayerNorm + GELU，输出标量 |
| WorldModel | 3 层各 2048，LayerNorm + GELU，高程图版本无图像潜变量 |
| timestep / decimation / episode_length_s | 0.005 秒，物理 200 Hz；每 4 步控制一次，50 Hz；10 秒上限即 500 控制步 |
| 加速设置 | compile、compile_policy、cuda_graph_wm、cuda_graph_policy 默认全部启用 |

采集公式来自 setup_training 与 learn。每个向量步对应的更新次数为 N × 16 / (10 × 2048 × 8)，其倒数决定每轮的向量步。想象步不计入真实仿真吞吐。

## 3　断点语义（源码）

`model_N.pt` 包含 ActorCritic、策略优化器、观测归一化和迭代号。独立训练的价值网络、世界模型及各自优化器、仿真步数、耗时、动力学编码、动作名及适用的起点统计存入 `acp_state_N.pt`。`load` 先读主文件，训练初始化时 `_load_sidecar` 校验轮次和编码。两个文件须配套，保留同一目录和命名。恢复同阶段时 restart_iteration=False，max_iterations 是目标总轮数。回放池、当前物理场景及完整随机数状态未保存，恢复时会重新采集预热，不能要求逐步复现中断前的随机轨迹。

## 4　Phase 1 命令备查（只展示，未执行）

下列命令从项目根目录运行，先在同一个 shell 准备环境。训练与评估入口支持 ACP_DATASET，回放入口直接使用默认数据目录，需核对项目内已有的软链接。使用进程级 HOME 隔离缓存。仅在获得 Phase 1 指令并确认全量加载资源后使用。下方以 512 环境为例，训练与续训二选一。

```bash
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
export ACP_DATASET="$PROJECT_ROOT/datasets/raw/unitree_g1_parkour_94201b8e"
TASK=Instinct-ACP-Track-G1-v1
ROOTLOG="$PROJECT_ROOT/logs/instinct_rl/g1AcpTrackV1"
TRAIN=(python -m instinct_mj.scripts.acp.train_on_dataset "$TASK" --num-envs 512 --agent.seed 42 --agent.max-iterations 30000 --agent.save-interval 1000)
# 正式新开
HOME="$PROJECT_ROOT/tmp/home" "${TRAIN[@]}"
# 已有正式运行的后续操作，RUN 和 N 改为实际目录和轮次
RUN="$ROOTLOG/实际运行目录名"
N=1000
CKPT="$RUN/model_$N.pt"
# 续训
test -f "$CKPT" && test -f "$RUN/acp_state_$N.pt" &&
  HOME="$PROJECT_ROOT/tmp/home" "${TRAIN[@]}" --agent.resume True \
    --agent.load-run "$(python -c 'import re,sys;print("^"+re.escape(sys.argv[1])+"$")' "${RUN##*/}")" \
    --agent.load-checkpoint "^model_${N}[.]pt$"
# 离屏回放
test "$(readlink -f tmp/home/Datasets/acp/acp_motions_v1_50hz)" = "$ACP_DATASET" &&
  HOME="$PROJECT_ROOT/tmp/home" instinct-play "$TASK" --checkpoint-file "$CKPT" --viewer none --num-envs 1 --max-steps 400 --video True --video-dir "$RUN/videos/play_$N"
# 逐片段评估
HOME="$PROJECT_ROOT/tmp/home" python -m instinct_mj.scripts.acp.eval_tracker "$CKPT" --task "$TASK" --mode robust --episodes 8 --num-envs 128 --max-steps 2500 --out "$RUN/robust_$N.json"
# 以下在单独终端观察
tensorboard --logdir "$ROOTLOG" --host 127.0.0.1 --port 6006
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 2
```

三个入口的 --help 均在屏蔽 GPU 的进程中核过，原始输出保存在 `artifacts/phase0_supplement/*.help`。评估脚本默认上限 1500 控制步约 30 秒，建议 2500 步以覆盖最长 42.56 秒的参考片段。固定测试动作集合、种子、每条 8 次、噪声与 robust 阈值，按动作等权统计，并分组报告成功率与最终位置误差。paper 模式关掉多项扰动，实际终止规则见下节。

## 5　数据采样、评价和遗留问题

[源码行号与函数索引](../artifacts/phase0_supplement/source_C.md) · [CPU 配置核对](../artifacts/phase0_supplement/defaults.json)

默认目录是 `~/Datasets/acp/acp_motions_v1_50hz`。指向原包时读取全部 863 条动作，没有独立训练、验证、测试划分。“全部可抽到”不等于一次训练必然覆盖每条。每个地形按元数据顺序占一个 29 × 18 米的块，815 行逻辑索引折叠为 23 × 36 的布局，动作按 terrain_id 找原点。生成器的 difficulty 用于索引，没有由易到难的地形课程。

训练中 `tasks/acp/mdp/reset_bins.py::ReturnBins` 将动作切成约 1 秒的小段，按各段概率之和更新片段权重。约 50% 均匀探索，40% 偏向低回报段，10% 保留历史关注度。长动作有更多小段。没有额外的人工难度表。各环境独立有放回抽动作，在该动作内按分段概率取起点。真实环境奖励指导起点采样，Actor 和 Critic 主要根据想象奖励学习。

- **接触**　`tasks/acp/mdp/rewards.py::measured_contact_flags` 看 4 个物理子步中竖直力绝对值是否超过 1 N。标签项权重 5。相对和全局位置项权重分别为 2、1，尺度均为 1 米，后者仅在参考速度超过 0.1 m/s 时生效。若九处位置误差都为 1 cm，位置因子 exp(−9×0.01²) 约 0.9991。此前测的是碰撞面距离，不等于这九处连杆误差。厘米级差异不会直接触发该项硬判罚，可能改变实际触地时刻和力。躯干违规另要求接触力超过 1 N 且参考间隙超过 5 cm。无需改奖励。
- **重力补偿**　兼容版 mjlab 不再为 body_gravcomp 触发 FIXED 重算。写该字段的 virtualize_articulation 未进入 Stage 1 事件表，策略观测、奖励和世界模型均未直接读取它。保留实现。
- **末帧**　上游 motion_interpolate_bilinear 的时间跨度取 N−1 个间隔。前期复测 813 条少末帧，保留帧时间索引正确。ACPRunner.collect 到最后有效帧就截断，按片段结束记账，想象中则固定参考末帧。未看到把少一帧直接判成摔倒的路径。保留实现。

**公平比较**　跟踪训练集只能衡量已见动作表现。固定任务版本、同一批动作、每条从头开始、重置噪声和评估条件，按动作等权汇总并按类别分组。记录每批种子与评估次数，脚本没有独立的 --seed 参数。robust 模式默认末端水平误差小于 0.5 米、全程最大小于 1 米，起身动作还要求末端高度误差小于 0.1 米。paper 模式关闭随机化和动作延迟，但当前 main 和 disable_randomization 并未按说明移除水平、足部及接触终止。报告中需注明版本与实际规则。

## 6　实测结果与范围

2026-12-21，Orca 的 Claude Code / DeepSeek V4.1 Flash Max（ctx_605c57d8235c）独占 GPU 执行。Cursor / Grok 4.7 High（ctx_713988886174）核对采样和遗留项。Codex 核对源码、CLI、事件、监控及两对权重。未改算法。两次有效运行均退出 0，含失败尝试和准备约 766 秒，预算 7200 秒。

| 设置 | 仓库 | 冒烟 | 正式建议及原因 |
|---|---|---|---|
| 数据 | 原包 815 地形、863 动作 | E10 的 88、118、570、706 各配原动作和接触 | 原包，首次监测场景构建和 LegalStarts 内存 |
| 环境 / seed | 4096 / 42 | 512 / 42，环境 seed 从 None 指定 42 | 512 / 42，沿用已验证配置，保留 4–6 GiB 显存 |
| 总轮数 | 30000 | 23 → 30 | 30000 作为预算上限，1000 轮先看效果 |
| 初始采集 / 世界模型独训 | 64 / 500 | 64 / 8 | 64 / 500，恢复原始学习节奏 |
| 保存 / 日志间隔 | 1000 / 10 | 23、30 轮末保存 / 1 | 1000 / 10，兼顾恢复与开销 |
| 评估 | 无自动评估 | 无 | 1000 轮后每 5000 轮单独 robust 评估，避免抢占 GPU |

测试通过 ACP_DATASET 指向 tmp/e10_paired_subset，复用真实元数据视图。全量构建此前有元数据重复解析及 400135 帧起点计算开销，按本次范围未重跑。没有删改原包。网络、学习率、奖励、批量、时域、编译、两套 CUDA Graph 和 exact_scan 均保留。没有试 1024，短测中主要时间用于仿真采集，利用率不足以判断全量场景下的最优并行数。

![实测曲线](../artifacts/phase0_supplement/metrics.png)

图由 scripts/supplement_metrics.py 读取两份 TensorBoard 事件、训练探针和监控生成。浅色区为独训，虚线为换进程。右上是每轮真实仿真每环境步平均奖励，不含初始填池。右下为首进程整卡显存。短测仅证明能学习和更新，不能证明收敛。

- PID 21487 先独训 8 轮，再做 15 次策略更新。PID 27690 从 23 轮继续到 30。两次各预采 32768 步，合计 372736 个真实环境转换。续训 70 次窗口采样全部非空，状态形状 [2048,8,59]。7 次想象起点采样各 2048 条。Python 想象钩子触发 3 次普通执行和 1 次捕获，其后由 CUDA 图回放。
- 300 次世界模型更新。第 1、23、30 轮末批 loss 为 10.7656、0.5604、0.4718。续训价值损失从 0.03728 到 0.02791，想象奖励从 1.9102 到 1.9358。22 次策略更新均记录有限梯度和非零参数变化，Actor、Critic 每轮最小变化 L2 分别为 0.0561、0.4394。
- 交叉核验第 23 与 30 轮文件，仅比较 weight 和 bias，排除归一化计数。Actor、Critic、世界模型变化 L2 分别为 0.3934、1.7367、4.8131。对应优化器计步分别为 15→22、300→440、230→300。恢复初始时三个网络、三个优化器和策略归一化共七组与磁盘最大差值均为 0。起点统计已读回。属于带优化器的续训，回放池和随机轨迹不会原样延续。
- 两次失败均在训练前。探针改在 setup_training 后挂载，目录匹配改用首尾锚定正则。首进程汇总键错误，由原日志、事件和检查点重建 JSON。旧探针错取键显示 nan，核对原生 runner 行和事件后确认 30 轮世界模型 loss 全有限。原件保留，续训使用修复版。

## 7　性能与预算

| 实测项 | 首进程 | 续训 |
|---|---:|---:|
| 环境、包装、Runner 和 setup 合计，不含导入 | 9.76 s | 8.74 s |
| 预采集 | 46.03 s | 10.98 s |
| 首次世界模型更新，含编译 | 177.14 s | 9.20 s |
| 首次策略更新，含编译 | 299.19 s | 54.35 s |
| learn 墙钟 | 573.65 s | 92.73 s |

第 2–8 轮独训平均 1.803 秒。按事件写入时间差统计第 13–23、28–30 轮共 14 个区间，均值 1.8974 秒，约 5397 个真实环境步/秒。比探针分段计时约 1.87 秒略长，包含日志等开销。24 个稳定期监控点平均利用率 44.5%，平均显存 8411 MiB，整卡采样峰值 8436 / 24564 MiB，主进程 RSS 高水位 5.36 GiB，不含编译子进程。约每秒采样，短峰值可能遗漏。

按前 500 轮 × 1.803 秒，其余 × 1.8974 秒推算。假定全量仍能维持四地形的速度，冷启动另加约 9 分钟。未计全量建图、额外评估、保存和意外重启。

| 轮数 | 1000 | 5000 | 10000 | 20000 | 30000 |
|---|---:|---:|---:|---:|---:|
| 512 环境等速推算（小时） | 0.51 | 2.62 | 5.26 | 10.53 | 15.80 |

默认 4096 环境同为 30000 轮，每轮平均转换数相同。若每轮速度也相同则约 15.8 小时，未实测该配置的可用性与速度。全量场景、并行度、缓存和碰撞复杂度都能改变结果。应在正式首批稳定后重算。

**磁盘**　数据盘当前可用约 37 GiB。主文件 5.37 MiB，配套状态 77.24 MiB，共 82.61 MiB。按此次大小每千轮一对，30 对约 2.42 GiB，全量起点统计可能增大。两次事件文件合计 80636 字节，每 10 轮写一次约 8 MiB。监控记录控制台稳定期约 26 kB/s，按相同详细程度约 1.38 GiB。预留日志 2 GiB，训练默认不录视频，若每次录 1 分钟、4 Mbps，7 次约 210 MB。单次预算先留 5 GiB 并另保留 5 GiB 余量，暂不扩盘。建议成对保留最新三份、每 5000 轮和最佳评估轮，未执行清理。

**正式启动前**　没有发现必须修改算法的问题。首次全量启动要确认场景能建成、真实回放窗口有效、剩余显存充足。持续看 wm/loss、wm/err_8step、接触 BCE、梯度、有效更新数、提前终止率、回合长度、真实与想象奖励差距、robust 成功率与末端误差。出现非有限值或持续跳轮先停查。禁止从这次四地形冒烟权重直接接续正式实验。

[核算结果](../artifacts/phase0_supplement/metrics.json) · [执行记录与命令](../artifacts/phase0_supplement/smoke_test/README.md) · [首进程日志](../artifacts/phase0_supplement/smoke_test/run1_train.log) · [续训日志](../artifacts/phase0_supplement/smoke_test/run2_resume_train.log) · [恢复比对](../artifacts/phase0_supplement/smoke_test/run2_resume_result.json)

配置、事件与双文件在 experiments/phase0_supplement/smoke_test/{run1,run2_resume}/。从项目根加载 scripts/setup_project_env.sh 后依次运行 python scripts/supplement_metrics.py 和 python scripts/supplement_pdf.py 可离线核验并生成报告。Phase 0 补充验收已完成，等待 Phase 1 指令。
