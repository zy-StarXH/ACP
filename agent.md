# 项目概览

[新会话入口](HANDOFF.md) · 2026-12-25 交接核验完成，项目已停止，后续以用户新授权为准。

ACP G1，Conda、mjlab、MuJoCo Warp，单卡 4090。
## 需求清单
Phase 0 的 E01–E12，真实数据和独立审查，不训练。
## 进度追踪
见 PROGRESS.md 与 PROJECT_STATE.json。
## 关键决策
固定上游提交，使用项目内独立前缀和 Orca 终端。
## 问题记录
mjlab 标签依赖与 ACP 锁不一致，需定位兼容源码。
## 会话快照
首次启动，恢复入口见 AGENTS.md。

已启动 Run run_50383b8131ee。Cursor 原版需进程级 CURSOR_AGENT_GROK_HANDOFF=1 防止转到未登录客户端，已确认 High 和 Run Everything。B 与 C 的 Dispatch 见 PROJECT_STATE.json。

E06 通过。A 独立复算 3426 个本地 SHA-256 与下载清单一致，所有文件 MD5 与远端 ETag 一致，见 artifacts/phase0/dataset/etag_check.json。SHA-256 为下载时本地生成。E09 只有接触轨迹，E07 和真实 G1 回放待 B 环境就绪。

## 环境检查点

InstinctMJ 兼容提交 8cb720f，mjlab 447b0ed。E02–E05、E08、E11、E12 已验收。B 与 C 的第二轮分别执行 E10 和 E07/E09。恢复时先加载 scripts/setup_project_env.sh（已包含项目 cuDNN 路径）并运行 python scripts/check_resume.py，复核 Orca 状态。

E07 全量 CPU 检查通过，使用 MuJoCo 正向运动学。原生 PK 建链失败交 B 修复，需 E10 复核。E09 真实 EGL 回放完成，C 补充低角度视图。

低机位 E09 复核完成，入口 docs/dataset.md。E10 临时探针可构造环境，尚待小样本地形配对与连续步进验证。D 任务说明在 configs/D.md。

E10 通过配对真实子集，原生 PK 建链已复测通过。D 使用 Cursor Opus 5.5 High 在 ctx_247dafaf4096 独立审查。

按用户要求，Opus 后续使用 Medium。High 已退出，审查由 ctx_fe2adb9afee1 接续。

## Phase 0 最终快照
E01–E12 在约定范围内通过，D 用另一组 4 个地形独立复测通过，审查结论见 artifacts/phase0/review/review.md。E11 留存两个系统缓存 XML，E12 仅模拟暂停。完整训练前需要全量动态压测、碰撞偏差评估及重算行为检查。最终入口 docs/phase0_report.md。状态 COMPLETED，等待用户安排，禁止自动训练。

交付文件 reports/ACP_Phase0.pdf 共 5 页，使用 scripts/phase0_pdf.py、系统 Cairo 和 Noto Sans CJK SC 生成。已用 PDFium 逐页检查文字与配图。研究阶段保持 COMPLETED。

## Phase 0 补充验证（2026-12-21）
用户追加授权高程图短时真实训练及跨进程续训，禁止正式训练。仍属于 Phase 0。B ctx_605c57d8235c 独占 GPU，全部 GPU 操作累计不超 7200 秒。C ctx_713988886174 仅静态分析。检查 logs/workers/SmokeB.log、experiments/phase0_supplement 和现有进程后恢复，禁止重复运行。旧状态已备份在 artifacts/phase0_supplement/prior_state.json。

补充 S01/S02 已核实，paper 模式与 robust 模式配置均保留八个终止项。已要求 B 将仅世界模型预热缩短至非零而非跳过。

## 补充验收最终快照
短训与跨进程续训均已结束，未进入 Phase 1。以 docs/phase0_supplement.md、reports/ACP_Phase0_Supplement.pdf 和 PROJECT_STATE.json 为准。B 完成 512 环境、4 对真实数据的 23+7 轮，C 检查源码，A 用 scripts/supplement_metrics.py 核算 22 次策略更新和恢复。原首进程探针键名错误，采用原生事件和重建文件。旧会话的全量压力测试和几何普查已按用户要求推迟。下次先读 AGENTS.md、PROGRESS.md、PROJECT_STATE.json，禁止自动续跑。正式训练另起目录，不复用冒烟权重。尚未验证全量建图资源与长期表现。

## Phase 1 启动
用户授权一次 H0_S1_HeightMap_Seed42。基线 ce2343a。Orca run_cabe7fa23821，B 以 Auto Mode 重派，C 准备固定评估集。不得由 A 接手 Worker 任务。先核对 PROJECT_STATE.json、Orca 状态、日志、PID 和权重再推进，禁止重复启动。版本快照在 artifacts/phase1/provenance。

### 评估集检查点
已核对 863 个动作文件、接触侧车、地形与几何文件，配对 ID 与原始 metadata 一致，固定集合 55 条覆盖 28 类。上游 clip_family 仅匹配英文前缀，现包 107 组均回退 stepping。Runner 用于监控分组，robust 不触发 get_up 高度条件。保留上游口径，按目录另报类别。C 接续评估可复现性核查。B 仍负责全量测试。

评估准备已完成。必须走 scripts/p1eval_select.py --execute 才会注入评估种子。原生 JSON 不能提供分目录的末端误差中位数和终止原因。尚无正式评估分数。见 docs/phase1_report.md。

全量三档通过，正式选择 2048，表见 docs/phase1_report.md。InstinctMJ bfe11a7 修复 None 回合统计。B ctx_bce4d9f9b3fc 已接正式启动任务，D ctx_7fc9f53ea859 只读预审。不重复派发，先检查 P1Train.log、PID 和 GPU，训练结束后串行评估。

D 的配置预审通过，仅覆盖计划。InstinctMJ_phase1 已核对 bfe11a7。replay_ratio=16 不变，utd=0.2。B 收到被动诊断不额外消耗 RNG 的约束。下一检查点是实际 PID、配置、监控代码和首批 WM 更新，禁止重复启动。

正式训练已启动 PID 130622，监督 130615，监控 132344。严禁重复启动。恢复读 artifacts/phase1/train/{launch_meta,status}.json、passive/ 和正式 train.log。B ctx_994f871f49ea 正在准备仅通知的后台脚本。保留求解器和线搜索上限告警，监控 JSON 空值修复没有中断训练。

节点 A 完成，501 轮策略与独立价值网络均有实际更新。通知器重启为 133845，501 handoff 已送达，已保留 Orca 终端。Claude Code ECONNRESET 未影响训练。下一节点 1000 双文件核验。

B 通知器任务已结束，训练与两项后台监控继续。已复核 PID 133845 由 PID 1 托管，轮询推进至至少 660 轮，501 通知已送达。勿关闭保留的 Orca Worker 终端。通知器状态见 artifacts/phase1/train/notify_state.json。

节点 B 已过。首对检查点的 CPU 核验见 artifacts/phase1/train/audit_1000.json，后续使用 python scripts/p1audit.py 5000 等。C ctx_d363fe09c31f 正在生成千轮曲线。训练连续运行，下一次训练里程碑 5000，评估延后。

C 千轮曲线验收完成，TensorBoard 10 个序列逐点一致，见 artifacts/phase1/curves/1000。训练继续，等待第5000轮通知。

5000 轮双文件已通过 scripts/p1audit.py 及监控哈希比对。训练进程保持 PID 130622。原 Cursor Grok 4.7 High ctx_45d53ff94a8f 正在出图。等待 10000 轮核验，关注价值损失与接触 BCE。训练期间不并行评估。

5000 轮图表已验收，十列事件及 40 个奖励点与原始记录一致。下一节点为第 10000 轮。

第10000轮 CPU 核验通过，累计 102531072 次交互，10 对权重齐全。C ctx_665311d5ae81 更新曲线。下一节点 15000，保留同口径近400轮对比，避免并发 GPU。

万轮图表已验收，scripts/p1verify_curves.py 可核验与打包。下一里程碑 15000。监控和训练持续运行。

第 15000 轮已核验，训练过半，保留 15 对权重。C ctx_9b411fe8ae78 在 CPU 更新曲线。节点 E 继续单进程训练至 30000，下一检查点 20000。

15000 轮曲线已验收，十列事件和 119 个仿真奖励采样通过。第15000轮双文件重新计算 SHA-256 与 audit_15000.json 一致。继续至 20000 轮。

20000 轮 CPU 核验通过，20 对权重齐全。C ctx_07af5e838c22 更新曲线。下一节点 25000，评估和视频仍等待训练进程结束。

第20000轮曲线已核验，权重与监控 SHA-256 一致。下一节点 25000，训练和通知进程保持运行。

25000 轮检查点和图表通过。B ctx_42fb2b3ba5d4 仅准备串行评估脚本与 CPU dry-run。训练 PID 130622，必须确认 30000 正常退出、最终检查点齐全后再派原 B 跑 GPU 评估。固定集七个节点及最终全量，视频另行安排。

B 队列 CPU 预检通过，训练退出前不运行。C 使用同模型 Cursor Grok 4.7 High 新终端 ctx_d5ead17074f6 只做采集及可视化脚本。核验后再安排 B 在训练退出后跑队列。最终 30000 轮权重以固定集和全量分别评估。

C ctx_d5ead17074f6 采集与视频准备完成。A 已复核 CPU 编译和队列路由。训练退出并验收后由原 B 串行执行 P1CAPTURE=1 P1CAPTURE_TRAJ=1 python -u scripts/p1robust_queue.py --execute，不设置共享 P1CAPTURE_DIR。首组核验 manifest、逐动作结果和轨迹，C 后续按独立目录映射渲染。未启动评估。

2026-12-22 12:20:25 训练正常结束，最终双文件哈希、更新数与30组文件核验通过。禁止重启训练。原 B ctx_a3e8b5b22ad9 串行评估及被动采集，原 C ctx_dc9ead6968be CPU 最终曲线。恢复先查队列进程和结果，禁止重复启动。收尾奖励用 reward_learn_end.json，仅累计口径。

最终曲线和 H0_30000.zip 已复核。真实奖励曲线末点 29900，退出后显存 139 MiB 不纳入训练统计。B 预检已通过，等待原队列通知。

12:26:35 原 B 后台启动 8 组串行 robust 队列 PID 196626。首组子进程 196630，seed 42、model_1000.pt、轨迹开关与无损缓存已核实。恢复先读 artifacts/phase1/eval_queue/queue_state.json、queue_run.log 及当前组 eval.log，不重复启动。

12:34:39 队列196626停止，首组 exit0，校验失败。缓存日志 PID198368 不同于评估 PID196630。已发 msg_33090b3d8066 由原B处理并串行恢复。A核对440条轨迹及上游评分一致，保留原件。不要把 failed=False 单独当成通过，illegal_reset_contact 有一例未正常完成且 failed=False。

首组缓存覆盖已修复，补充核验通过，最终缓存命中数未知。保留01，12:42:44 仅续跑02–08。队列200303，通知200778，查 artifacts/phase1/eval_queue/queue_state.json 和 queue_run_02_08.log。B 任务完成仅指修复和启动。最终汇总须结合 supplemental/01_fixed_1000/supplemental_validation.json，勿重复跑01。

2026-12-22 13:39:05 续跑七组 exit 0。通知器汇总误报，A 使用 scripts/p1summary.py 核对全 9984 回合，固定最高 73/440，全量 825/6904。C 渲染，D 复核，B 离线修复通知。无需再运行 GPU 评估。

## Phase 1 最终快照

H0_S1_HeightMap_Seed42 已完成。入口 docs/phase1_report.md 与 reports/ACP_Phase1.pdf。7 个固定检查点中第 30000 轮得分最高，73/440。最终全量 825/6904，提前终止 88.05%。保留成对权重、报告、十段真实视频及证据包。首组补充验收与通知器离线修复通过，独立复核通过。后续优先排查前几秒脚部偏差。暂缓 Stage 2，等待新授权，禁止自动重跑。

## Phase 1 诊断启动

新分支 diagnosis/h0-first-deviation。H0 权重不变，禁止训练。本轮额外 GPU 3 小时内仅 B 串行。锁定 831/208/67/829/636/418。固定集 829 ep0 首次明显偏离54帧，65步终止。入口 docs/phase1_diagnosis.md 与 artifacts/phase1_diagnosis/。B负责小配对，C查几何，D审查。恢复先查 Orca 任务和进程，不重复执行。

固定集829共8次均在终止时右踝低约48–50cm，首次越线各异。只采用C/keyframes_exact原帧图，当前接触标签与未来目标有区别。C后续ctx_eb8f9bad2749核查可见性，B独占GPU，D复核中。

829 ep0 地形实际高45.81cm，真姿态下右脚目标0帧起有效、左脚18帧起有效。C/targets 为未来目标图，尚需B实收观测校验。

D CPU审查完成，A复核质心重算与起身判分上界。负对照2.686是全部随机化，单独COM为0.08394。保留项目内Warp缓存。B独占GPU配对，未授权新训练。

B base 进程 33397 于 15:44:47 进入初始化，已核对 H0 双哈希。C ctx_d20f69c42a9c 准备配对分析。恢复先查 B/arm_*/run_meta.json 与 B/budget.json，勿重复启动。两组单批48环境，不能当作历史128环境原回合。

C 合成第6帧仅用于校验脚本。已要求修正不同结束时间造成的偏差和接触无预测正例时的计分。两组采集均完整后再唤醒 C。

C 已完成共同观察段和接触指标合成回归。真实采集待齐，按 ctx_d20f69c42a9c 唤醒。B base 初始化仍读 metadata.yaml，保持原进程。

两臂已完成共1197.94秒，9/48与8/48。A核实第47步重置不同，第49步活跃随机流分叉。两条跳跃右踝目标始终非零。B已有轨迹WM预测、C逐帧分析、D独立审查在进行。

A 已按实际触发部位回溯到持续偏离起点，831 第45帧在随机流分叉前双组均有明显整体高度不足，见 A/terminal_run.csv。

C配对轨迹完成，已要求核实右膝46个正例及关节指令。208共同对照改取265帧，final_run.py 完整回归通过。

C关节报告和D配对审查完成。A/knee.py实测831准备及829抬脚的下发目标偏低，不能称漏发。仅831全部8对在采样分叉前。尚待B开环。

## 2026-12-23 诊断完成
A、B、C、D 交付已验收。CPU 复核 2344 条开环预测，39 次失败中 10 次提前 32 步低估至风险 0.5 以下，主要集中于 418。没发现需修改控制或评分的证据。报告 docs/phase1_diagnosis.md，包 artifacts/phase1_diagnosis/ACP_H0_Diagnosis.zip。累计新增 1197.94 GPU 秒，未训练。等待用户授权，禁止自动重启。

## A831 启动核验
用户仅授权 A831 一次从零训练与小评估。见 docs/experiment_A831.md 及 PROJECT_STATE.json。B 独占 GPU，E 为其 CPU 助手，C 复算历史，D Opus 5.6 Medium 复核。B 断线后原模型恢复。CPU 验收后启动，预算含评估共 9360 秒。首重置会覆盖原始权重，四区间限定必须贯穿写回和自举。Grok 耗尽时按最新指令将 C 工作交给 DeepSeek。

A831 历史复算完成。H0 第3000轮总转换30,851,072。B自动审查曾多次无可用响应，关注原终端；C可在评估后唤醒，D等待B实现。尚未启动GPU。

旧B在自动审查无响应后已关闭，未动GPU。替代B为ctx_e0e7a2fbe213，同模型Auto。E并行准备评估脚本。

E 评估入口准备完成，A 确认 --plan 两个 H0 节点就绪。使用逐节点预算管理。B 独占 GPU，等待采样实现后送 D 复核。

B采样首版CPU验证已通过，A发现SIGINT不会主动保存，已派B补充，D并行独立复核。以0–26帧为准备段前。GPU仍未启动。

D已复现首版误拒绝及无窗口计数不增长，针对性修复通过。旧版证据被A/check_release.py拒绝，待B全套预检和预算保存测试，无GPU任务。

A831 已完成唯一一次训练，三对权重哈希一致，7338.60秒。原监控提前退出，独立脚本接管。B串行评估，C分析，D审查。恢复前检查 B/eval 和预算，禁止重训。

D训练验收通过。8次通知rc0但额度耗尽，项目未按约定暂停。已恢复，E离线修补。C合成测试完成，B评估结束唤醒C和D。

评估监督 PID 13807，12月25日14:40:42起，含启动开销最多2021秒，账本 artifacts/A831/B/eval/eval_sequence_ledger.json。

E 离线补丁和回归已通过，保留训练运行版本，SIGINT 暂停入口仍欠完整轮存档实测。A1000/A2000 评估已验证，均0/8，其余节点运行中。C开始分析实测捕获。

A1000和A2000真实评估及轨迹初版已存档，A3000进行中。两节点均0/8，支撑改善但骨盆升幅远低于参考。

A831 五组各8回合已完成，D复算一致。3000轮3/8，严格2/8，其他节点0/8。C补充几何核验与图表，A汇总。累计8493.58秒，额度异常已记录，禁止自动重跑。

实验 A831 已完成并停止，结果待确认。3/8 完整、2/8 严格，6/8 双踝投影不越界且连续支撑5帧，3 cm余量下7/8。累计本次2.36卡时。见 docs/experiment_A831.md 和 artifacts/A831/ACP_A831.zip。等待用户新授权。
