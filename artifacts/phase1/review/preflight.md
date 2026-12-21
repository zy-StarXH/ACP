# Phase 1 正式训练前独立复核（D，只读，CPU）

复核时间：2026-12-21T16:36+08:00。只读复核，没有使用 GPU，没有训练、安装、改代码或改状态。本文件是唯一输出。

## 结论

没有发现阻塞项，也没有发现改动原算法的地方。全量 benchmark 的原始日志可以复算出报告里的数字。done_ids 补丁只修复上游统计代码的崩溃。metadata 缓存是无损的，只影响场景构建。configs/p1train.md 里的正式命令除 `--num-envs 2048` 外都等于上游默认值。

需要写进最终报告的可比性问题有一个：上游 Stage 1 推荐 4096 个环境，本次用 2048。每轮的样本量和更新次数不变，但重放比例、缓冲区覆盖的轮数和每个环境的推进速度都变了。所以结果不能当作论文或上游默认配置的复现，要标成“2048 环境配置”。

## 正式训练状态：只有计划，尚未运行

16:36:26 检查时：没有 GPU 计算进程，没有 `train_on_dataset` 或 `p1train` 进程。`experiments/phase1/H0_S1_HeightMap_Seed42/` 是空目录，`scripts/p1train*` 不存在，`artifacts/phase1/train` 不存在，`checkpoints/` 为空。PROJECT_STATE 是 RUNNING，`active_processes=[]`。下文对正式训练的判断只针对配置计划。

## 1. 全量 benchmark 原始数据

- 三次最终运行（512 PID 112858，1024 PID 114846，2048 PID 116795）都 exit 0，34 轮，`dataset_validation.json` 都是 ok=true：863 条动作、815 块地形、815 个 geoms 文件，7929 个地形 geom，HOME 为 tmp/home，数据路径是全量包。
- 我从 `envN_train.log` 的 `phases it` 行独立重算了 it 13–34（22 轮）的稳态单轮时间，结果是 3125.7 / 2643.3 / 2391.0 ms，对应 0.3199 / 0.3783 / 0.4182 it/s，与 bench_report 完全一致。it 9 以后没有 nan 或 inf。
- 三次运行的 `params/agent.yaml` 相同，`env.yaml` 只有 num_envs 不同。运行时代码快照只有 InstinctMJ 的一处 diff，就是 done_ids 那一行。ACP 仓库在 87be0b5，没有改动。
- 每轮环境步数在三种 N 下都是 10240。原因是 `utd = N·16/(10·2048·8)`，每轮向量步数等于 10240/N。比较的是同样的工作量，只是并行度不同，可比。
- 限制：计时是在 `profile_phases=True` 下测的，每段都有同步，所以是吞吐的下界。三档同样受影响，排序不变。
- 两处证据小瑕疵，不影响结论：`envN_hooks/metadata_cache_verification.json` 停在首次加载时的快照（hits=0），实际命中数要看日志里的 `cache_hits=814`。summary 里 1024 的 GPU 利用率 min=0、显存 min=139 MiB，说明稳态窗口带进了少量构建或空闲采样，只影响 GPU 平均值，不影响同步计时。

## 2. done_ids 补丁

- 上游 a79a540 的 runner.py:820 写的是 `done_ids = ... if any_done else None`，同一循环里其他三处也都按 `is not None` 判断。只有 :871 的统计行写成 `len(done_ids) > 0`，没有环境结束时会抛 TypeError。git blame 确认 :820 是上游原代码。
- 补丁只改这一行，下面三行只往 `stats` 里追加 ep_len、term、done 这类日志统计。不影响缓冲区、奖励、重置、WM 或策略更新。有环境结束时，分支行为和原来逐字相同。
- 已提交为 InstinctMJ bfe11a7（基于 d83202f），工作树干净。bench 快照里的 diff 和这次提交一致。
- 风险（低，溯源）：InstinctMJ 不受主仓库跟踪，PROJECT_STATE 的 `git_commits` 只记到 `InstinctMJ_e10=d83202f`，没有 bfe11a7。正式训练开始前应补记，否则别人复现时会拿到会崩溃的版本。
- 说明：日志里的 ep_len、term、done 只在有环境结束的步上取值，这和上游的写法一致。它们只是监控量，不能当成逐步平均。

## 3. metadata 缓存

- 实现在 `scripts/p1bench_hook/sitecustomize.py:176-245`。代理只拦截文件名是 `metadata.yaml` 的 `safe_load`，缓存键是路径、大小和 mtime。首次加载用原版 PyYAML 解析两次，比较规范化后的 SHA-256；之后每次命中都返回 `deepcopy`，调用方即使修改返回值也不会污染缓存。三次运行的 raw SHA-256 都是 8397b2b1…，canonical 都是 9df59847…。
- 它只作用于 `mesh_terrains` 里每块地形重复读取 metadata 的那一步，不消耗 RNG，不碰训练逻辑，所以无损。双解析检查本质上是确定性自检，不是和未缓存运行做端到端对比；但 PyYAML 对同一文件的解析是确定的，这里没有实质风险。
- 风险（低）：这个 hook 不止有缓存，还包装了 `CapturedUpdate.__call__`、`wm_update` 和 `policy_update`。如果正式训练直接设置 `P1BENCH_EVIDENCE_DIR` 整套复用，30000 轮会累积约 33 万条 `capture_events` 和 wm 计时，列表不会被清理，每次更新还会多出 isfinite 小核。这些不改算法，但会多占内存、增加少量开销，日志也会和原版不同。建议正式训练只启用缓存，或者在报告里写明启用了哪些 wrapper。

## 4. 选择 2048

- 2048 在三档里最快：稳态 0.4182 it/s，比 1024 快 10.6%。显存峰值 21,250 / 24,564 MiB（86.5%），余量约 3.3 GiB。
- 4096 没有测。按 512→1024 增加 3.26 GiB、1024→2048 增加 6.45 GiB 线性外推，4096 大约需要 34 GiB，超过 24 GiB。所以在这张卡上 2048 是可行的最大档，这个选择合理。
- 可比性（中）：上游 README 写 “Stage 1: 4096 envs”，配置里 `G1AcpTrackV1EnvCfg` 的 num_envs=4096，config.py 也注明 “utd 0.4 at 4096 envs, 0.2 at 2048”。2048 下每轮的 10240 环境步、10 次 WM 更新和 1 次策略更新不变，30000 轮的总样本和总梯度步也和 4096 相同。变化的是：
  - utd 从 0.4 降到 0.2，每轮向量步从 2.5 变成 5；
  - 缓冲区固定 1000 个向量步，容量从 4.096M 条转移减半到 2.048M 条，覆盖最近约 200 轮的数据，4096 是约 400 轮；
  - 每个环境每轮推进的步数加倍，同一时刻的并行 episode 和重置样本减半。
  这些都不是算法或超参改动，但会影响学习动态，结果不能直接和上游 4096 的结果对比。
- 风险（中低）：显存余量只在 34 轮短测里验证过，30000 轮下的长程碎片和每 1000 轮保存的显存峰值都没测。训练期间不能同卡跑评估或渲染视频，PROJECT_STATE 的 limitations 已经写了这一条。

## 5. configs/p1train.md 和默认配置的对比（计划）

| 项 | 计划 | 上游默认 | 判断 |
|---|---|---|---|
| num_envs | 2048 | 4096 | 偏离，见第 4 节 |
| seed | 42 | 42（rl/config.py:99） | 相同 |
| max_iterations | 30000 | 30000 | 相同 |
| wm_only_iters | 500 | 500 | 相同 |
| save_interval / log_interval | 1000 / 10 | 1000 / 10 | 相同 |
| profile_phases、compile、CUDA Graph | 默认 | False、开、开 | 相同 |
| episode_start | 默认 | bins（ReturnSampler） | bench 的 env.yaml 已确认是 bins；`[schedule] utd=0.2000` |

- `train_on_dataset.py` 只替换 motion buffer 的 path 和 metadata_yaml，其余配置与 `instinct-train` 相同。上游 docstring 提到的 `scripts/acp/run_stage1.sh` 在仓库里不存在；它说的 clip-end 语义和 reset bins 在当前默认里已经生效（runner.py:813 和 :426），不缺选项。
- 提醒：计划要求在首次策略更新前后记录权重变化和梯度有限性。上游从 `it >= 500` 开始更新策略，也就是第 501 个日志轮。这类被动采样不能消耗 torch、numpy 或 random 的随机数，也不能多做环境步或前向反向，否则会打乱 seed 42 的随机流，或者改变训练。写日志之外如果每轮都做同步，会拖慢吞吐。这部分只能等 B 的实现出来后再复核。
- 预算：PROJECT_STATE 记录已用 1728 s。按 bench 下界估算，500×2.28 s + 29500×2.39 s ≈ 19.9 h，再加编译、保存、评估和视频，在 36 GPU 小时内余量充足。磁盘剩 37 GiB，30 对检查点约 2.6 GB；内存剩 469 GiB，单进程 RSS 峰值约 7.5 GB。

## 6. 评估包装器和 robust 规则

- `scripts/p1eval_select.py` 和 `p1eval_seed.py` 只做三件事：用 `PYTHONHASHSEED` 重启一次；给 random、NumPy、torch 播种；把 `cfg.seed` 设为 42，再按片段名过滤。它们不修改上游文件。`ROBUST_ARGV` 里传入的阈值 0.5、1.0、0.1、0.35 和上游默认一致，唯一改动是 `--max-steps 2500`，用来覆盖最长 42.54 s 的片段，默认 1500 步只有 30 s。我重跑了 `--check`：55 条命中，没有缺失、多余或重复，带点号的名字也被正确转义。
- `eval_tracker.py` 在导入时读取 `ACP_DATASET`（:31-34）。包装器在 import 之前设置了这个变量，所以评估用的是全量数据包，没有回退到默认路径。
- robust 判定逐行对照 eval_tracker.py:120-171，与 report.md 描述一致：
  - survive：首次结束来自 dataset_exhausted 或 time_out，并且不是 reset_terminated、状态有限；
  - success：在 survive 基础上，结束时水平误差 < 0.5 m，全程最大水平误差 < 1.0 m；get_up 片段另加 |z| < 0.1 m；
  - strict：再加九个接触连杆最大高度偏差 < 0.35 m；
  - 超时未结束的成员计入分母，算失败。
- 可比性问题，都是上游行为，不是包装器引入的：
  1. robust 模式沿用训练用的随机化和全部训练终止条件（包括接触和水平终止），比论文的 paper 模式严格。成功率不能直接和论文数字对比。
  2. 107 个 group 经 `clip_family` 全部归到 stepping，get_up 高度条件一次都不会触发。14 条 `ground_recovery` 片段只按水平误差判定。训练中 `clip_family` 只用于监控（runner.py:342 和 :1564），不影响训练。
  3. 训练的 episode 上限是 10 s，评估跑完整片段（最长 42.5 s）。长片段的成功率包含外推成分，这是上游设计。
  4. MuJoCo Warp 不是完全确定的，确定性算法也没有打开。同一 seed 只能保证播种一致，不能保证逐位复现。
  5. 原生 JSON 不保存 seed、阈值和类别。要靠包装器写的 `.seed.json` 和 `p1eval_aggregate.py` 生成的 28 类表一起归档。

## 建议（不阻塞）

1. 在 PROJECT_STATE 和最终报告里补记 InstinctMJ bfe11a7，并写明 2048 与上游 4096 的差异。
2. 正式训练只启用 metadata 缓存，或者明确记录启用了哪些 bench wrapper。
3. 诊断采样不能消耗随机数或多做环境步。正式训练期间不要在同一张卡上跑评估或视频。
