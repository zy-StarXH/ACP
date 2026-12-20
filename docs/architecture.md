# 从参考动作到 G1 仿真

[ACP](https://arxiv.org/abs/2610.31608) 关注机器人应该在什么时候、用身体的哪些部位接触地形。以匍匐为例，脚、膝盖和手可以同时支撑身体。参考数据给出了这些接触的时间和位置。模拟器还能计算机器人实际碰到的物体。两组信息需要分开检查。

```mermaid
flowchart TD
    A[metadata.yaml 选择动作和地形] --> B[动作 NPZ 每秒 50 帧]
    A --> C[同名 contacts.npz]
    A --> D[网格和解析几何]
    B --> E[AcpTerrainMotion 重排关节]
    C --> F[AcpReferenceContacts 读取接触标签]
    D --> G[mjlab 搭建 G1 场景]
    E --> H[ACP 参考命令和观测]
    F --> H
    G --> H
    H --> I[验收脚本检查观测并给定测试动作]
    I --> J[MuJoCo Warp 在 GPU 推进物理状态]
    J --> G
```

## 怎样区分三个结果

1. 文件检查验证 863 条动作能与接触文件和地形配对。数据的 23 个关节角加上骨盆位置和四元数，共 30 个位置分量。控制动作维度要另从仿真环境读取。
2. 参考回放使用数据里已经记录的姿态或位置。下面是地形 716 上的骨盆和接触点，来自 diagonal_01，生成脚本为 `scripts/data_e09_video.py`。它展示接触标签随时间变化，无法证明控制器学会了匍匐。

![真实数据的接触轨迹图](../artifacts/phase0/videos/e09_preview.png)

[查看接触点视频](../artifacts/phase0/videos/e09_terrain_contacts.mp4)

3. 联合测试要让真实 ACP 配置读取这些文件，再执行 reset 和 step。只有模拟器状态实际变化、设备正确且观测和动作数值正常，才有证据表明这条链路跑通。

## 后续研究边界

[InstinctMJ 的 acp 分支](https://github.com/project-instinct/InstinctMJ/tree/acp) 已经提供高程图和深度任务以及结合 [SuperMimic](https://arxiv.org/abs/2610.28480) 的实现。高程图描述附近地面高度，深度图描述相机到可见表面的距离。Phase 0 不启动学习，也不对模型效果作结论。
