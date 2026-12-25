# A831_S1_HeightMap_Seed42 训练完成报告（B）

## 结论
- 单次授权、从零 3000 轮训练正常完成：`exit=0`，`passive_final.status="completed"`，`error=None`，`budget_stop=None`。
- 启动 `2026-12-23T21:53:15+08:00`，结束 `2026-12-23T23:55:33+08:00`，GPU 墙钟（含初始化/编译/训练）`7338.6 s`（`budget.json`），远低于 9360 s 硬限与 8100 s 软停阈值；剩余 2021.4 s，扣除 1200 s 评估预留后仍余 821.4 s。无 SIGINT/硬杀兜底，无 ALERT。
- GPU 已空（74 MiB / 0%），训练/启动器/监控进程全部退出，train.lock 与 monitor.lock 均释放；未启动评估，未做其他训练，未改 H0/上游/PROJECT_STATE/Git。

## 配置与锁定
- 命令：原 H0 CLI（`--num-envs 2048 --device cuda:0 --agent.seed 42 --agent.max-iterations 3000 --agent.wm-only-iters 500 --agent.save-interval 1000 --agent.log-interval 10`）；启动前 `artifacts/A831/A/check_release.py` RC0（11 个源码哈希与预检一致，7 项预检通过，dry-run 命令一致，实验目录不存在）。
- `config_runtime_check.ok=true`：环境配置与 H0 逐项一致（diff 0）；agent 仅允许 `max_iterations=3000` 与被 runner pop 的 `/policy/class_name` 缺失，`runner.ac=ActorCritic`。`A831_COUNTERS=1`。
- 元数据无损缓存：863 动作 / 815 地形 / 7973 区间，hits=814 misses=1，lossless=true，raw sha 与 H0 一致。
- 预采样（setup reset 2048 env）：全部 clip 831；四区间 bin_p=[0.25,0.25,0.25,0.25]，区间外 0；写回 weight[831]=1.0 其余和 0；分桶 0-19:213、20-39:211、40-49:99、50+·:1525、frame0:10、prep 0–26 含 26:289。bins 挂接前两次初始 reset 各 2048 env 全 831（帧 0..212，合法帧吸附 moved=0）；静态合法性测量遍历 863 clips / 399322 frames 并验证 assignments/start/origins/权重恢复。

## 训练里程碑与计数
- 真实曝光：3001 collect 调用、15064 步、30,851,072 个环境转换，逐帧/clip 统计全为 831（与 H0 `sim_steps` 相同量级）。
- 重置：687,124 次，全 831；四区间 bin 次数 {7819:358665, 7820:133129, 7821:94408, 7822:100922}；分桶 0-19:143505、20-39:143573、40-49:71587、50+:328459、frame0:7234、prep 0–26 含 26:193877；连续执行至 45 帧按起点分桶（state/step 口径）：0-19 99352/112301、20-39 93696/112982、40-49 42712/35650、50+ 0/0、frame0 4065/4566、prep 0–26 含 26 136986/156395。
- WM 有效 8 步窗口：61,440,000 个（窗口步数 491,520,000），起点全 831；按起点分桶 0-19:3,709,270、20-39:9,786,556、40-49:1,834,200、50+:46,109,974、frame0:17,678、prep 0–26 含 26:6,667,881。
- 32 步想象起点：5,120,000 个（2500 次策略更新 × 2048），全 831；分桶 0-19:245,321、20-39:712,912、40-49:398,291、50+:3,763,476、frame0:1,236、prep 0–26 含 26:442,180。
- 更新：WM 30,000/30,000 成功（skipped=0），策略 2,500 次；首 WM 更新（runner it 0/log_it 1）权重变化 8,466,470 元素、delta_l2 0.0558、输出/梯度有限；首策略更新（runner it 500/log_it 501）起点 2048 全 831，actor 变化 396,553 元素 delta_l2 0.0968、critic 变化 175,358 元素 delta_l2 0.9103，返回值/梯度有限；未出现连续无窗口。
- 指标均值：WM loss 0.04196、e8 0.05741、contact BCE 0.49886；policy loss -15.822、value loss 0.3096、imag reward 9.0396。33 个 stats 文件全部 `all_clip_ids_831=true`；日志扫描无 Traceback/RuntimeError/FATAL/非有限模拟状态/设备断言。
- 配套权重（model / acp_state 均校验存在且大小 5,634,485 / 81,313,940 B）：
  - 1000: model sha `51a748091af2c2caeeb8ad104059e7c36a285444ce2c98943ff3017e4a71b1a6`, sidecar sha `57655915143a38f1409e523080661fda82e303a22981c4c66dd505006147b881`
  - 2000: model sha `3371b31241447a9ba6b37f7032258b05b087df0df22366f6859e3fc4de9f5528`, sidecar sha `e7fd422c43ac340d61c6ce379c9845ffc616dc217c31755f4f033d5c3d8ff0f9`
  - 3000: model sha `5484a09d541131622e5826aa470bc7af5969e901a5e70e6098cb575f8f426bc1`, sidecar sha `f2a3a1541adb55ad35c90f4fd88ea0de2e77035346f9675b6d4a1c3a98a51c78`

## 监控、通知与事故
- 通知（notify_log.jsonl，全部 `sent=True`）：pre_sampling_ready、warmup_complete、first_wm_update、first_policy_update_501、checkpoint_1000、checkpoint_2000、checkpoint_3000、training_completed_3000。因 Orca 提示 `run_cabe7fa23821 stopped at its usage limit; Orca continues at 1:04 AM`，这些 handoff 为排队投递。
- 事故：被审 `monitor_a831.py` 的 `poll()` 返回值取反，导致 launcher 启动的原 monitor 128201 在 21:53:15 立即退出；未改任何已审源码（四文件哈希与预检一致），在 `run/interim_monitor.py` 启动 wrapper 129297 接管，正常完成状态监控、预算、通知并随训练退出；详见 `run/monitor_incident.json`。建议 A/D 在训练结束后复核并修补 `monitor_a831.py`（并补 poll 循环测试）。

## 后续
- 等待 A 核实并另行派发评估（E 入口）；本任务未运行评估。证据文件：`artifacts/A831/B/run/completion_report.json`、`run/budget.json`、`run/passive/*`、`experiments/phase1/A831_S1_HeightMap_Seed42/`。
