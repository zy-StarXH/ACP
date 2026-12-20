# ACP-MBRL-Depth｜Phase 0 实证报告

2026 年 12 月 20 日 · 北京交通大学本科生入组考核 · Phase 0 验收完成

**结论**　单张 RTX 4090 能在四个真实配对地形上运行 InstinctMJ ACP 的高程图和深度图 Stage 1 环境。两种环境各运行 4 个并行 G1、100 个控制步。独立审查又选了另外四个地形，各跑 8 个并行 G1、60 步。已具备小规模环境调试条件。尚未验证全量动态场景、训练循环或长期稳定性，未启动训练。

## 验收记录

| 编号 | 实测结果 | 状态 | 证据与限制 |
|---|---|---|---|
| E01 | 4090，24564 MiB，容器 14 核配额和 50 GiB 内存 | 通过 | [服务器记录](../artifacts/phase0/environment/server.log) |
| E02 | 项目 Conda 前缀，Python 3.11.18，pip check 无冲突 | 通过 | [环境记录](../artifacts/phase0/environment/env_verify.txt) |
| E03 | CUDA 矩阵乘法与参考值最大绝对差 1.144×10⁻⁵ | 通过 | [GPU 计算](../artifacts/phase0/gpu/gpu_check.txt) |
| E04 | CUDA 上 G1 完成 400 物理步，共 2 秒 | 通过 | [状态变化](../artifacts/phase0/gpu/mujoco_warp_g1_step.txt)，未训练的机器人会跌倒 |
| E05 | 31 个注册任务中有 10 个 ACP 配置，含两类输入各三个阶段及四个 Play 配置 | 通过 | [名称及配置](../artifacts/phase0/environment/acp_configs.txt)，未运行后两阶段 |
| E06 | 3426 个文件，缺失和清单不符均为 0 | 通过 | [统计](../artifacts/phase0/dataset/e06_stats.json) |
| E07 | CPU 加载 863 条真实动作，399322 个保留时刻接触索引无偏移 | 通过 | [字段与误差](../artifacts/phase0/dataset/e07_runtime.json)，813 条动作未保留末帧，末帧对应的标签不参与这些采样 |
| E08 | EGL 输出 5 张 ACP G1 图及 1 张 mjlab 环境图 | 通过 | [渲染记录](../artifacts/phase0/renders/render_report.txt) |
| E09 | 地形 716 上的 G1 匍匐回放，134 帧 | 通过 | [相机参数](../artifacts/phase0/videos/e09_clear.json)，参考姿态回放 |
| E10 | 高程图 18/18，深度图 23/23 | 通过 | [高程图](../artifacts/phase0/integration/e10_track.txt) · [深度图](../artifacts/phase0/integration/e10_depth_track.txt)，真实子集 |
| E11 | 源码、数据、环境和主要缓存均在独立数据盘，系统盘已用前后均约 6.4 GiB | 通过（有例外） | [路径检查](../artifacts/phase0/environment/storage.log)，两份 XML 例外见下文 |
| E12 | 新终端识别已有环境和数据，模拟暂停、完成后均停止 | 通过（模拟） | [恢复日志](../artifacts/phase0/environment/resume.log)，未实际耗尽额度或触发外部 Bot |

## 环境与复现

工作目录为 `/root/gpufree-data/ACP`，数据盘容量约 49 GiB，部署后剩余约 38 GiB。NVIDIA 驱动 580.126.09，系统 nvcc 12.8，PyTorch 2.15.0+cu132 使用随包运行库，三者版本含义不同。PyTorch 负责张量计算，MuJoCo Core 和 MuJoCo Warp 4.0.1 配合 Warp 1.20.0 推进物理状态，mjlab 组织场景与传感器，InstinctMJ 定义 ACP 任务，instinct_rl 1.0.2 提供强化学习接口。

```bash
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
python scripts/check_resume.py
```

[环境部署](environment.md) · [Conda 导出](../artifacts/phase0/environment/conda_env.yml) · [pip 清单](../artifacts/phase0/environment/pip_freeze.txt) · [项目架构](architecture.md) · [联合测试复现](integration.md)

![E01–E04 日志可视化](../artifacts/phase0/gpu/phase0_logs.png)

这张图由 `python scripts/phase0_log_plot.py` 读取表中 E01–E04 日志生成。骨盆从约 0.78 米降到 0.096 米，显示 G1 在测试控制下倒地。

## 数据与真实运行

[BotWorld 原始资产](https://botworld.enkeebot.com/asset/94201b8e-0cba-4bfb-86d0-95f1a5c3f291) 位于 `datasets/raw/unitree_g1_parkour_94201b8e`，文件合计 96,318,593 字节。863 条动作共 400135 帧，50 Hz，约 133 分钟。每条动作关联一个接触文件和一个地形，共 815 个不同地形。机器人用骨盆位置、朝向和 23 个关节角确定姿态，用 9 个身体部位的接触标签确定下一次接触目标。页面标注 CC0，包内注明再分发待确认，仅限本项目本地使用。

![G1 初始姿态](../artifacts/phase0/renders/g1_acp_front34_default.png)

上图由 `scripts/env_render_g1.py` 使用 InstinctMJ 的 G1 模型生成，证明模型可离屏渲染。它没有测试平衡策略。

![真实动作与地形](../artifacts/phase0/videos/e09_clear_keyframes.png)

[13.4 秒回放](../artifacts/phase0/videos/e09_clear.mp4) · [原始不透明视角](../artifacts/phase0/videos/e09_g1_egl.mp4) · [接触点图](../artifacts/phase0/dataset/e09_hand_foot_contacts.png) · [数据统计图](../artifacts/phase0/dataset/e09_stats.png)

上图由 `scripts/data_e09_clear.py` 回放 diagonal_01。横梁与侧轨以 0.25 的 alpha 显示，彩球标示手脚接触标签。详见[数据说明](dataset.md)。这段回放与下表的物理测试使用不同片段。

| Stage 1 实测 | 高程图 | 深度图 |
|---|---:|---:|
| 策略输入 | 468 维 | 字典，展平共 5205 维 |
| 控制动作 | 23 维 | 23 维 |
| 100 步内结束并重置的次数 | 24 | 19 |
| 显存增量 | 310 MiB | 312 MiB |

固定种子 42，抽取地形 88、118、570、706 及对应动作和接触文件，共 653 帧。两类环境均检查初始、部分重置和自动重置后的配对。深度张量形状为 [4, 8, 20, 30]，即每个机器人保存 8 张 20×30 的深度图，数值在 0 到 1 之间且随时间变化。显存增量不能用作训练显存预算。

## 关键问题与限制

- [InstinctMJ acp](https://github.com/project-instinct/InstinctMJ/tree/acp) 已提供基于 [ACP](https://arxiv.org/abs/2610.31608) 的任务、深度输入和结合 [SuperMimic](https://arxiv.org/abs/2610.28480) 的实现。本阶段的贡献是部署、兼容修复与验证。
- 官方 mjlab 1.6.1 标签依赖 MuJoCo 3.11。改用上游 447b0ed（标记 1.6.0），恢复自定义场景和执行器延迟接口，适配事件字段重算。InstinctMJ 以 a79a540 为基线，修复运动学关节类型键。最终兼容提交分别为 ffdc192、d83202f。[补丁重放检查](../logs/patch_verify.log)通过。
- 项目运行库路径解决了主机 cuDNN 冲突和深度相机动态库加载问题。初次数据检查在系统用户缓存生成两份共 59761 字节的 XML。脚本现已改用项目内进程缓存，未清理系统目录。
- 112 条动作显式采用不同碰撞配置，702 条未记录该参数。沿用仓库允许差异的设置。完整训练前仍需评估接触标注与实际碰撞的一致性。
- 全量动态构建涉及重复解析和大批初始碰撞检查。未完成 815 个地形同时加载后的连续步进，未评估学习效果。

## 独立审查与训练准备

[独立审查记录](../artifacts/phase0/review/review.md) · [高程图复测](../artifacts/phase0/review/d06_env_probe_track.json) · [深度图复测](../artifacts/phase0/review/d06_env_probe_depth.json) · [补丁重放](../artifacts/phase0/review/d08_patch_replay.txt)

Codex 负责调度、复核和归档。Claude Code 的 DeepSeek V4.1 Flash Max 负责环境与联合测试，Cursor Grok 4.7 High 负责数据及回放。独立审查由 Cursor Opus 5.5 High 开始，按用户指定改用 Medium 完成。

首次审查脚本读取了未配置的传感器字段，产生 [d04 错误](../artifacts/phase0/review/d04_env_probe_track.json)。复测使用 ACP 的 measured_contact_flags，从真实接触力历史判断接触，保留了原始失败记录。独立复测采用种子 7 和地形 716、2、6、189，40 轮重置覆盖该子集全部 6 条动作。高程图 10/10 项、深度图 12/12 项通过。原生运动学链与 MuJoCo 在 2410 帧、14 个连杆上的位置最大误差约 2.5×10⁻⁷ 米。审查员检查了原有渲染证据，未重复渲染。

**Stage 1 完整训练尚未就绪。** 默认高程图 4096 环境、深度图 2048 环境下的资源需求未实测。训练循环、权重保存恢复与 Stage 2/3 执行也未验证。以下两点需在正式训练前评估。

- [60 条动作的碰撞体对照](../artifacts/phase0/review/d05_collision_label.json)显示，简化碰撞体下膝、肘、手的标注接触距离中位数约 0.5–1.4 厘米。这会影响判断身体是否真正碰到地形，需要量化它对接触奖励的影响。
- mjlab 现在按字段推导重算方式。兼容改动后 body_gravcomp 不再触发 FIXED 重算，保留此行为差异供训练前回归检查。

## 初学者总结

我们把机器人、动作、地形和接触标签放进同一个仿真环境，确认显卡能推动机器人运动，也能输出变化的深度图。视频里机器人按记录好的姿态匍匐，展示了学习目标。真正的控制测试中，机器人还会跌倒并重置。这一阶段验证了数据能读、仿真能跑，机器人还没有通过训练学会动作。

## 给学长的进度汇报

学长好，Phase 0 的环境和数据准备已经完成。我在单张 4090 上跑通了 InstinctMJ 的 ACP 高程图和深度图环境，读取了 863 条动作，核对了 815 个地形和接触标签，也做了 G1 匍匐回放。两套环境在真实数据子集上都通过了独立复测。目前还没开始训练，正式训练前需要验证全量场景的资源占用，以及膝、肘和手的接触偏差。
