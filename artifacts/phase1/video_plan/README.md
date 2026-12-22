# Phase 1 被动采集与离线视频准备

日期：2026-12-22（Asia/Shanghai）
角色：C
范围：只做 CPU 脚本与静态核验。未启动评估、仿真、训练或 CUDA；未改上游 `eval_tracker.py`、评估队列、环境、`PROJECT_STATE.json`；未提交；未生成假轨迹或假视频。

正式训练仍在进行。评估与采集须等训练正常退出、GPU 空闲后由 A 另行调度。

## 1. 默认行为

`scripts/p1eval_select.py --execute` 仍先做原来的 seed 42 包装，再调用上游 `eval_tracker.main()`。

未设置 `P1CAPTURE=1` 时：

- 不导入采集钩子；
- 不改 `eval_tracker.main`；
- 无采集模式与现在的串行队列命令兼容。

`scripts/p1robust_queue.py` **不会**自动打开采集。本准备没有改队列。若要在已有 8 次串行 robust 评估里顺便记录，A 需要在对应评估进程环境中显式加入下面的变量。

## 2. 如何启用

统计（8 次评估都适用：fixed 1000/5000/10000/15000/20000/25000/30000，以及最后一次 full 30000）：

```bash
export P1CAPTURE=1
# 可选：export P1CAPTURE_DIR=/path/to/capture_dir
# 默认写到 <--out>.capture/
```

紧凑轨迹只在同时满足时记录：

- `P1CAPTURE=1`
- `P1CAPTURE_TRAJ=1`
- cohort=`fixed`
- checkpoint 轮次为 1000、15000 或 30000

full 即使打开 `P1CAPTURE_TRAJ` 也只写逐回合统计。

建议目录约定（渲染脚本按此读取）：

```text
<capture-root>/fixed_1000/{episodes.json,manifest.json,traj/*.npz}
<capture-root>/fixed_15000/...
<capture-root>/fixed_30000/...
<capture-root>/fixed_5000/episodes.json
...
<capture-root>/full_30000/episodes.json
```

若沿用队列默认 `--out artifacts/phase1/eval_queue/results/<step>/robust_<cohort>_seed42.json`，未设 `P1CAPTURE_DIR` 时采集目录是该 JSON 路径加 `.capture`。渲染前可把三次 traj 采集目录整理成上面的 `fixed_<iter>` 布局，或给每次评估单独指定 `P1CAPTURE_DIR`。

队列当前 `_child_env` 会复制环境再覆盖队列自己的变量。若 A 在启动 `p1robust_queue.py --execute` 的 shell 里 export 了 `P1CAPTURE=1`，子进程能继承；这仍需 A 明确决定，本次没有改队列代码。

## 3. 采集内容

每次评估的 `episodes.json` 逐条记录 55×8 或 863×8 个首回合：

- `steps`：该环境第一次结束时的真实控制步；未完成则记到 `--max-steps`
- `outcome`：`survive`（正常完成）、`early_terminated`（提前终止）、`unfinished`（步数用尽仍未结束）
- `reasons`：当时已触发的终止项，含 `nonfinite`；未完成记 `max_steps`
- `final_xy`、`max_xy`、`maxdev`
- `survive` / `success` / `strict_success`：直接使用评估器已经算好的同一批判定位，不另改阈值

提前终止沿用上游含义，不能直接当成摔倒。

轨迹文件按 `motion_index` 存放，含该动作 8 个 episode 的：

- 原始 `qpos`（nq=30）以及等价的根位置、根四元数、23 关节
- 真实参考全局帧、片段内帧、地形原点
- 截到各自第一次结束（含 reset 后的起始姿态）

逐步只在 GPU 上按评估步号写入预分配缓冲，不在每步做 `.cpu()` / `.item()` / `nonzero()`。回合结束才把该环境切片拷回 CPU。按固定集帧数上界，三轮轨迹原始体积约 0.078 GiB，低于 1 GiB。参考动作渲染时从数据集 npz 读取，不重复保存。

## 4. 安全性

内存补丁只在 `eval_tracker.main` 的固定锚点插入被动读取。`artifacts/phase1/video_plan/source/` 保留原件和 diff。去掉 `# P1CAPTURE_BEGIN/END` 块后与原 `main` 源码完全一致。上游文件哈希保持 `9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e`。

采集不做这些事：

- 额外随机数、reset、step
- 改模型、数据、噪声、终止、阈值或评分
- 全局 tracer

补丁在替换 `main` 之前做 strip 校验，失败则拒绝启动采集包装。采集内部异常会记入 `manifest.json` 的 `errors`，尽量不打断已经开始的正式评估；是否采用该次采集由 A 根据 `complete` 与 `errors` 决定。

`P1CAPTURE` 默认关闭，因此当前 B 队列干跑与后续无采集执行路径保持原样。

## 5. 离线视频

`scripts/p1video.py` 独立于评估进程。复用 Phase 0 的 `g1_acp_23dof_simplified.xml`、mesh 目录和 `terrain_*.geoms.yaml` 装箱方式。并排四格：Reference / 1000 / 15000 / 30000。同一动作、同一 episode、同一相机、同一播放速度。相机跟随参考骨盆，距离 2.5、俯仰 -12、方位为参考 yaw+80，与 Phase 0 一致。默认源 50 fps、stride 5、视频 10 fps。

画面标注动作名、地形编号、轮次、成功/失败；提前终止加 `EARLY STOP`，未完成加 `UNFINISHED`。策略提前结束后只冻结该回合最后一帧真实姿态，不补造后续动作。缺少真实采集文件时拒绝写视频。

本次 `--check` 只在 CPU 编译了一份 G1+地形模型，没有 `mj_step`，没有 EGL 出图，没有写 mp4。

真实采集完成后：

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
python scripts/p1video.py --check --capture-root <capture-root>
python scripts/p1video.py --render --capture-root <capture-root> \
  --clip <motion_name> --episode 0 --out artifacts/phase1/video_plan/videos/<clip>_ep0.mp4
```

先根据 `episodes.json` 挑选成功和失败案例，再渲染。不要在没有采集文件时调用 `--render`。

## 6. CPU 核验命令

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
export CUDA_VISIBLE_DEVICES=""
python scripts/p1eval_select.py --check
python scripts/p1capture.py --check
python scripts/p1video.py --check
```

结果：

- `artifacts/phase1/video_plan/static_verify.json`
- `artifacts/phase1/video_plan/capture_plan.json`
- `artifacts/phase1/video_plan/size_budget.json`
- `artifacts/phase1/video_plan/video_static_verify.json`
- `artifacts/phase1/video_plan/source/`

## 7. 留给后续

1. 等 30000 轮训练正常退出并由 A 调度串行评估。
2. 若要顺便采集，由 A 决定是否在评估进程加入 `P1CAPTURE=1`，以及是否对 fixed 1000/15000/30000 加 `P1CAPTURE_TRAJ=1`。
3. 采集完成后先核 `episodes.json` 条数与上游 JSON 的 survive/success，再挑选案例渲染。
4. 本次没有真实策略轨迹，因此还不能出对比视频。
