# H0 高程图 Stage 1 Tracker 实验记录

**进行中。** 实验编号 `H0_S1_HeightMap_Seed42`。目标是建立 InstinctMJ ACP + SuperMimic 高程图对照基线。未复现原作者 PPO 结果。任务为 `Instinct-ACP-Track-G1-v1`，仅训练 G1 的 23 维控制策略、价值网络和世界模型。

## 基线与方法

InstinctMJ 原版 a79a540，兼容版 d83202f。mjlab 原版 447b0ed，兼容版 ffdc192。兼容差异和环境清单在 `artifacts/phase1/provenance/`。训练方法及代码位置见[源码核对](phase0_supplement.md)。计划从头训练 30000 轮，独训世界模型 500 轮。性能测试的预热与权重不用于正式训练。

```mermaid
flowchart LR
  A[动作和地形] --> B[ReturnBins 选起点]
  B --> C[接触目标和高程图]
  C --> D[Tracker 输出关节目标]
  D --> E[GPU 仿真]
  E --> F[回放池]
  F --> G[对照仿真更新世界模型]
  G --> H[联合阶段想象 32 步]
  H --> I[估计回报并更新 Critic 与 Actor]
  I --> D
  E --> B
```

## 评估协议

[固定集合](../artifacts/phase1/eval/fixed_seed42.json)和[全量清单](../artifacts/phase1/eval/pairings_863.json)均属于已见动作。静态核对 863 条动作对应 815 个地形。固定集合从 28 类中选取 55 条，jumping/gaps 只有 1 条。每条计划评估 8 次，先逐动作计算再等权汇总。每个检查点用同一固定清单，另报最终全量结果。

独立包装器在环境初始化前设置 seed 42，保留 robust 噪声和终止规则。CPU 检查通过，GPU 轨迹不保证逐步完全一致。[复现性证据](../artifacts/phase1/eval/reproducibility.json)与[评估命令](../artifacts/phase1/eval/commands.sh)已归档。

上游 clip_family 按英文前缀识别类别。本包 107 种分组名全部回退到 stepping。源码中训练端用它汇总采样统计，评估端不会为起身类触发额外高度门槛。保留原版评分，另按元数据目录汇总 28 类。原生 JSON 只在 family 层汇总末端水平误差中位数和终止原因，无法从这些汇总值还原对应的分类统计。提前终止不能直接解释为摔倒。

评估尚未执行，以上为清单及源码检查结果。详见[评估协议](../artifacts/phase1/eval/report.md)。
