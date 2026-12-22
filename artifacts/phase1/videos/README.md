# Phase 1 真实对比视频

日期：2026-12-22（Asia/Shanghai）
角色：C
范围：只用已结束的 robust 评估采集，离线 EGL 渲染。未重跑评估或训练，未改 `PROJECT_STATE.json` 或 Git。

## 数据来源

轨迹来自：

- `artifacts/phase1/eval_queue/results/01_fixed_1000/robust_fixed_seed42.json.capture`
- `artifacts/phase1/eval_queue/results/04_fixed_15000/robust_fixed_seed42.json.capture`
- `artifacts/phase1/eval_queue/results/07_fixed_30000/robust_fixed_seed42.json.capture`

`01_fixed_1000` 原始 `validation.json` 仍为 cache 记录失败；补充校验 `artifacts/phase1/eval_queue/supplemental/01_fixed_1000/supplemental_validation.json` 为 `ok=true`，440 回合全部提前终止。本任务没有重跑该组。

## 核验

`python scripts/p1video.py --verify-results` 通过，详见 `capture_verify.json`。

- 源动作与控制步均为 50 Hz。视频 stride 5、10 fps，四格同一播放速度。
- 采集 `nq=30`，23 个关节名与数据集、渲染 G1 一致。
- 策略 `qpos` 是场景世界坐标。渲染减去该回合记录的地形原点，与数据集参考同一地形坐标系。
- 所选案例起始根位置相对参考第 0 帧的最大误差 0.045 m。
- 参考帧从片段内第 0 帧开始。`survive` 的步数达到 `frames-1`；提前终止步数更短，画面冻结最后一帧真实姿态并标 `EARLY STOP`。
- 成功/失败与 `episodes.json` 一致。标签含 outcome、步数、末端/最大水平误差和终止原因。

## 案例

固定 55 条里，30000 轮成功只出现在部分类别。行走、楼梯、障碍、攀爬、跳跃、起身在该固定集上 30000 轮仍全部失败，视频按失败案例记录，没有改成功定义。

| 文件 | 类别 | 动作 | episode | 1000 | 15000 | 30000 |
|---|---|---|---:|---|---|---|
| `descent_success_ep4.mp4` | 下台阶 | `box_down__zc2_s1_000398` | 4 | 失败/提前终止 | 成功 | 成功 |
| `descent_fail_ep0.mp4` | 下台阶 | `box_down__zc2_s1_000398` | 0 | 失败 | 失败 | 失败 |
| `crawl_success_ep0.mp4` | 匍匐 | `sideways_03` | 0 | 失败 | 成功 | 成功 |
| `gap_success_ep1.mp4` | 窄沟 | `gap_single_38` | 1 | 失败 | 成功 | 成功 |
| `jump_fail_ep0.mp4` | 跳跃 | `jump_on_50cm_R_002__A416` | 0 | 失败 | 失败 | 失败 |
| `obstacle_fail_ep0.mp4` | 障碍 | `neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A542` | 0 | 失败 | 失败 | 失败 |
| `stairs_fail_ep0.mp4` | 楼梯 | `BEI_Going_Up_Stairs_Steps_00002` | 0 | 失败 | 失败 | 失败 |
| `walk_fail_ep0.mp4` | 行走 | `paired_stones__BG-Normal-Walking-00435_m06` | 0 | 失败 | 失败 | 失败 |
| `climb_fail_ep0.mp4` | 攀爬 | `run_left_45_1.0s_step0s` | 0 | 失败 | 失败 | 失败 |
| `getup_fail_ep0.mp4` | 起身 | `flat_parkour__EEI_Kip_Up_00019` | 0 | 失败 | 失败 | 失败 |

每段四格从左到右：Reference / 1000 / 15000 / 30000。相机跟随参考骨盆，距离 2.5、俯仰 -12、方位为参考 yaw+80。关键帧在 `keyframes/`。

## 抽查

抽查了下台阶成功/失败末帧、匍匐中后段、窄沟末帧、跳跃、障碍、楼梯、行走、攀爬、起身关键帧。画面有机器人和对应地形，四格同视角。成功格标 SUCCESS 与误差，失败格标 FAIL、EARLY STOP 和原因。匍匐起始帧机器人被低矮结构挡住，中后段可见侧向匍匐。

## 命令

见 `commands.sh`。
