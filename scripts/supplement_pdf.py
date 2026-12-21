"""Build the offline Chinese Phase 0 report with system Cairo and Noto CJK."""
import ctypes as ct
from pathlib import Path

root = Path(__file__).resolve().parents[1]
assets = root / "artifacts/phase0_supplement"
out = root / "reports/ACP_Phase0_Supplement.pdf"
lib = ct.CDLL("libcairo.so.2")
P, D, I, S = ct.c_void_p, ct.c_double, ct.c_int, ct.c_char_p


def cairo(name, returns, *args):
    fn = getattr(lib, "cairo_" + name)
    fn.restype, fn.argtypes = returns, args
    return fn


pdf = cairo("pdf_surface_create", P, S, D, D)(bytes(out), 595, 842)
cairo("pdf_surface_set_metadata", None, P, I, S)(pdf, 0, "ACP | Phase 0 补充验收报告".encode())
ctx = cairo("create", P, P)(pdf)
navy, teal, grey, light = "142E45", "00766C", "476074", "EDF4F6"


def call(name, types=(), *args):
    cairo(name, None, P, *types)(ctx, *args)


def ink(color):
    call("set_source_rgb", [D]*3, *(int(color[j:j+2], 16)/255 for j in (0, 2, 4)))


def rect(x, y, w, h, col):
    ink(col)
    call("rectangle", [D]*4, x, y, w, h)
    call("fill")


def txt(x, y, text, size=11, col=navy, bold=False, width=511):
    ink(col)
    call("select_font_face", [S, I, I], b"Noto Sans CJK SC", 0, int(bold))
    call("set_font_size", [D], size)
    ext = (D*6)()
    call("text_extents", [S, ct.POINTER(D)], text.encode(), ext)
    if ext[4] > width:
        assert ext[4] < width*1.21, text
        call("set_font_size", [D], size*width/ext[4])
    call("move_to", [D, D], x, y)
    call("show_text", [S], text.encode())


def lines(y, *rows):
    for i, row in enumerate(rows):
        txt(42, y+i*19, row, 11, grey)


def pic(path, x, y, w):
    surface = cairo("image_surface_create_from_png", P, S)(bytes(assets/path))
    assert cairo("surface_status", I, P)(surface) == 0
    scale = w / cairo("image_surface_get_width", I, P)(surface)
    call("save")
    call("translate", [D, D], x, y)
    call("scale", [D, D], scale, scale)
    call("set_source_surface", [P, D, D], surface, 0, 0)
    call("paint")
    call("restore")
    cairo("surface_destroy", None, P)(surface)


def page(n, section, title):
    if n > 1:
        call("show_page")
    rect(0, 0, 595, 842, "FFFFFF")
    rect(42, 31, 5, 13, teal)
    txt(55, 42, "ACP   /   MBRL + DEPTH      •      PHASE 0", 10, teal, True)
    txt(435, 42, section, 10, grey, width=118)
    txt(42, 91, title, 24, navy, True)
    rect(42, 794, 511, 1, "CFDDE2")
    txt(42, 814, "北京交通大学    /    人形机器人强化学习入组考核                                       2026.12.21", 9, grey)
    txt(519, 814, f"0{n} / 06", 9, teal, True)


def head(y, text):
    txt(42, y, text, 14, teal, True)


def table(y, widths, rows, h=29):
    for i, row in enumerate(rows):
        rect(42, y+i*h, 511, h, navy if not i else (light if i%2 else "F8FAFB"))
        x = 42
        for j, (cell, width) in enumerate(zip(row, widths)):
            txt(x+9, y+i*h+h/2+3.7, cell, 10, "FFFFFF" if not i else navy, not i or not j, width-16)
            x += width


page(1, "01    /    决策摘要", "Stage 1 高程图训练链路通过短测")
txt(42, 126, "单卡 RTX 4090 · G1 · 512 个并行环境 · seed 42", 14, teal, True)
lines(155, "已验证从采集真实仿真经验到模型更新、停进程和续训的完整路径。正式训练尚未启动。",
      "建议获得授权后从 512 环境开始。全量场景的初始化和资源占用仍需在首次启动时确认。")
table(200, [139, 167, 205], [
    ("验收项", "实际结果", "对下一阶段的意义"),
    ("世界模型", "300 次更新", "能够学习短期状态与接触变化"),
    ("控制策略", "15 + 7 次连续更新", "已越过独训阶段，有真实梯度"),
    ("价值网络", "440 次优化器步进", "参与想象回报估计并更新"),
    ("跨进程续训", "第 23 轮恢复至第 30 轮", "七组状态载入时最大差值为 0"),
    ("稳定期", "1.90 秒 / 轮", "每秒约 5397 个真实环境转换"),
    ("显存采样峰值", "8436 / 24564 MiB", "四地形场景未出现显存不足"),
], 31)
head(455, "这次测到了什么")
lines(481, "使用 Instinct-ACP-Track-G1-v1 和原始 ACPRunner.learn，真实动作、地形与接触一一配对。",
      "沿用 E10 的地形 88、118、570、706。全量元数据有重复解析开销，起点计算涉及 400135 帧。",
      "按本次范围只用四个配对样本走通训练流程。没有修改原始数据、奖励、网络和训练算法。",
      "含失败尝试约用 766 秒，预算 7200 秒。两个有效进程均正常退出，没有启动深度训练。")
head(589, "如何使用结果")
lines(615, "512 是已验证的起点。没有比较其他并行数，也没有验证全量 815 个地形的峰值显存。",
      "按当前速度，30000 轮约 15.8 小时，另计冷启动、全量建图和评估。当前磁盘可用约 37 GiB。",
      "短测只验证训练管线。第 30 轮日志的平均回合长度为 14.2 步，不能据此声称已学会运动。")
rect(42, 690, 511, 79, light)
txt(55, 712, "证据位置   /   /root/gpufree-data/ACP", 11, teal, True)
txt(55, 734, "docs/phase0_supplement.md     ·     artifacts/phase0_supplement/smoke_test/", 10)
txt(55, 753, "Orca   /   Claude Code + DeepSeek Flash 执行    ·    Cursor + Grok 核查采样    ·    Codex 复核", 10)

page(2, "02    /    源码分析", "机器人如何从仿真经验中学习")
lines(124, "Stage 1 的 Tracker 跟随数据给出的接触目标。后续 Planner 负责选目标，这里不训练 Planner。",
      "Actor 每 20 毫秒输出 23 个关节目标偏移，缩放 0.25。MuJoCo Warp 每次推进四个物理步。")
for i, (label, desc) in enumerate([
    ("01   参考目标", "动作、地形与接触标签 → 按回报选片段 → 重置 G1"),
    ("02   真实采集", "历史状态 375 + 高程 63 + 接触 27 + 目标 3 → Actor → 仿真"),
    ("03   写入与采样", "collect 写入回放池 → 采样 2048 组完整的 8 步窗口"),
    ("04   学预测", "wm_update 预测 58 个状态增量与 9 个接触分数 → 误差反传"),
    ("05   预热判断", "独训期回到采集。结束后从回放池选择 2048 个想象起点"),
    ("06   想象轨迹", "Actor 与世界模型向前推演 32 步 → 跟踪奖励、软终止与末值"),
    ("07   更新与循环", "回传梯度更新 Actor → Critic 拟合回报 → 定期保存 → 返回采集"),
]):
    y = 165 + i*35
    rect(42, y, 114, 32, teal if i < 4 else navy)
    rect(156, y, 397, 32, light)
    txt(53, y+21, label, 11, "FFFFFF", True)
    txt(167, y+21, desc, 10.5, navy, width=377)
head(444, "为什么要让机器人先预测未来")
lines(469, "世界模型把自己的多步预测和仿真结果对照，用状态误差和接触分类损失纠正预测。",
      "想象时，策略尝试动作，模型预测下一步。骨盆、关节、姿态、接触跟踪和控制代价决定得分。",
      "Critic 估计推演结束后还能拿到多少分。未来得分的梯度沿预测轨迹传回策略。",
      "普通 PPO 通常用采样优势和裁剪概率比更新策略，这条路径直接利用可微的动力学预测。")
head(573, "源码定位    /    InstinctMJ · d83202f    /    mjlab · ffdc192")
lines(599, "相对 InstinctMJ/src/instinct_mj/，开源基线 a79a540。详细函数与 Mermaid 图见 Markdown。",
      "scripts/acp/train_on_dataset.py → scripts/instinct_rl/train.py 的 run_train",
      "tasks/acp/config/g1/ 下 acp_tracking_cfg.py 组装场景，rl_cfg.py 选择训练配置",
      "rl/acp/config.py 定义 ACPRunnerCfg，rl/supermimic/networks.py 定义预测与价值网络",
      "rl/acp/runner.py 的 learn、collect、wm_update、_imagine、_policy_step、save 和 load",
      "rl/acp/mdp.py 的 reward、critic_features 与 tasks/acp/mdp/reset_bins.py 的 ReturnBins",
      "scripts/instinct_rl/play.py 的 run_play 和 scripts/acp/eval_tracker.py 的 main")

page(3, "03    /    默认与调整", "哪些设置改变了，哪些沿用原值")
table(120, [164, 178, 169], [
    ("源码参数", "默认值", "冒烟实际设置"),
    ("num_envs / seed", "4096 / 42", "512 / 42，环境也指定 42"),
    ("max_iterations", "30000", "23，恢复后目标为 30"),
    ("save_interval / log_interval", "1000 / 10，无定期评估", "23 和 30 轮末保存 / 1"),
    ("warmup_steps / wm_only_iters", "64 / 500", "64 / 8，保留独训"),
    ("lr / pi_lr_scale", "0.0002 / 1.0", "不变，Muon 与 Adam 系列"),
    ("num_steps_per_env", "None，动态 2 或 3 步", "动态 20 步，replay_ratio 16"),
    ("buffer_steps", "1000 个向量步", "1000 × 512 个转换"),
    ("wm_batch / window / batches", "2048 / 8 / 10", "不变，无统一 batch_size"),
    ("pi_batch / horizon / 每轮更新", "2048 / 32 / 1", "不变，保留编译与 CUDA 图"),
    ("critic_epochs / minibatches", "5 / 4", "不变，折扣 0.99，λ 0.95"),
    ("Actor / Critic 隐藏层", "512、256、128 / 256、128", "ELU / LayerNorm + GELU"),
    ("世界模型隐藏层", "3 层各 2048", "LayerNorm + GELU"),
    ("观测 / 动作", "468、561、353 / 23", "价值网络另构特权特征"),
    ("物理 / 控制 / 最长回合", "200 Hz / 50 Hz / 10 秒", "不变，最多 500 控制步"),
], 23)
head(495, "数据如何抽取")
lines(520, "全量入口读取 863 条动作和 815 块地形，按元数据索引铺进 23 × 36 布局，每块 29 × 18 米。",
      "没有独立测试集或显式地形难度课程。ReturnBins 按约 1 秒分段，长动作有更多段。",
      "约 50% 均匀探索、40% 偏向低回报、10% 保留历史关注度。先抽动作，再抽片段起点。")
head(599, "遗留问题    /    源码核查未发现必须修改算法的阻塞项")
lines(625, "接触位置奖励尺度为 1 米。0.5–1.4 厘米碰撞间隙可能影响触地时机，不直接触发位置硬判罚。",
      "接触看竖直力是否超过 1 N。躯干违规另看参考间隙是否超过 5 厘米。保留奖励实现。",
      "body_gravcomp 不再触发 FIXED 重算，但对应事件未启用。观测、奖励和世界模型未直接读取。",
      "813 条少一帧源于插值时间跨度按 N−1 计算。末有效帧作为片段结束，保留帧接触索引一致。",
      "以上复用上次审查和本次源码核对，没有开展全量几何误差实验。")
page(4, "04    /    训练实测", "更新确实发生在预热之后")
pic("metrics.png", 42, 109, 511)
txt(42, 393, "实测日志可视化    /    浅色区为世界模型独训，虚线为重启。右上为仿真奖励，右下为首进程显存。", 10, grey)
txt(42, 411, "scripts/supplement_metrics.py 读取事件、探针与监控，输出 artifacts/phase0_supplement/metrics.png", 9, grey)
head(442, "原始训练日志节选    /    两个不同进程")
rect(42, 456, 511, 65, navy)
for i, (run, n) in enumerate([("run1", 23), ("run2_resume", 30)]):
    log = (assets / "smoke_test" / (run + "_train.log")).read_text()
    row = next(line for line in log.splitlines() if line.startswith(f"it {n} |"))
    txt(52, 480+i*23, row.split(" | ep_len")[0], 10, "FFFFFF", width=491)
lines(545, "第 1 轮世界模型损失为 10.7656。第 9 轮起策略连续更新 22 次，梯度有限，单次参数变化",
      "L2 最小值为 Actor 0.0561、Critic 0.4394。曲线有波动，不能据此推断全量任务表现。",
      "两次共采集 372736 个真实转换。续训 70 次窗口采样均非空，状态张量为 [2048, 8, 59]。",
      "7 次想象采样每次 2048 个起点，前 3 次普通执行，第 4 次捕获，后 3 次由 CUDA 图回放。")
head(642, "冷启动与稳定期需分开看")
table(657, [112, 96, 94, 105, 104], [
    ("耗时 / 秒", "构建与设置", "采集 64 步", "首次模型更新", "首次策略更新"),
    ("首进程", "9.76", "46.03", "177.14", "299.19"),
    ("续训进程", "8.74", "10.98", "9.20", "54.35"),
], 26)
txt(42, 757, "首次更新含编译。第 2–8 轮独训均值 1.803 秒，第 13–23、28–30 轮按事件时间差平均 1.8974 秒。", 10, grey)

page(5, "05    /    恢复与资源", "重启后，哪些状态得到了保留")
lines(124, "PID 21487 完成第 23 轮后保存并退出。PID 27690 读入同一轮两个文件，继续 7 轮再保存。",
      "载入时三个网络、三个优化器及策略归一化与磁盘逐项相同。重新训练后，权重再次改变。")
table(164, [130, 116, 130, 135], [
    ("模块", "恢复最大差值", "优化器计步", "23 → 30 轮变化 L2"),
    ("Actor", "0", "15 → 22", "0.3934"),
    ("Critic", "0", "300 → 440", "1.7367"),
    ("世界模型", "0", "230 → 300", "4.8131"),
], 27)
lines(298, "变化量只比较 weight 和 bias，排除归一化计数。model_N.pt 存策略、优化器、归一化及轮次。",
      "acp_state_N.pt 存独立价值网络、世界模型、对应优化器、步数、动力学编码与起点统计等。",
      "必须成对保留。回放池、当前物理状态和完整随机数状态未保存，重启后重新采集 32768 步。",
      "可延续学习进度，无法逐步重放原随机轨迹。max_iterations 指目标总轮数。")
head(397, "复测中处理的三个问题")
lines(424, "探针安装早于回放池创建，改到 setup_training 后。续训误匹配同前缀目录，改用精确正则。",
      "首进程汇总键错误，JSON 由原日志、事件和权重重建。旧探针误显 nan，核对原生训练行和",
      "事件后确认 30 轮模型损失均有限。独训前八轮没有策略值。原件与失败记录均保留。")
head(504, "资源实测与单次训练磁盘估算")
lines(532, "稳定期 24 个监控点平均 GPU 利用率 44.5%，平均显存 8411 MiB，采样峰值 8436 MiB。",
      "主进程常驻内存高水位 5.36 GiB，不含编译子进程。约每秒采样，可能漏掉短峰值。",
      "实测主文件 5.37 MiB、配套状态 77.24 MiB。每千轮存一对共 30 对，按本次大小约 2.42 GiB。",
      "全量起点统计可能更大。控制台约 26 kB/s，等速约 1.38 GiB。默认日志间隔下事件约 8 MiB。",
      "默认训练不录视频。若 7 次各录 1 分钟、4 Mbps，约 210 MB。先留 5 GiB，另留 5 GiB 余量。",
      "当前可用约 37 GiB，暂不扩容。建议保留最新三对、每 5000 轮与评估最佳的一对，未清理。")
rect(42, 673, 511, 92, light)
txt(55, 697, "证据索引    /    artifacts/phase0_supplement/", 11, teal, True)
txt(55, 718, "metrics.json    ·    smoke_test/run1_result_reconstructed.json    ·    smoke_test/run2_resume_result.json", 9)
txt(55, 742, "配置与双文件    /    experiments/phase0_supplement/smoke_test/ 下的 run1 与 run2_resume", 10)

page(6, "06    /    后续建议", "先用 512 环境，首批稳定后重算预算")
lines(121, "建议 seed 42，保留原网络、学习率、奖励、64 步初采与 500 轮独训。每 10 轮记日志，",
      "每 1000 轮保存，先看第 1000 轮，再每 5000 轮单独评估。保留 4–6 GiB 显存余量。")
table(159, [111, 80, 80, 80, 80, 80], [
    ("迭代数", "1000", "5000", "10000", "20000", "30000"),
    ("等速推算 / 小时", "0.51", "2.62", "5.26", "10.53", "15.80"),
], 26)
lines(236, "前 500 轮按 1.803 秒，其余按 1.8974 秒。冷启动另加约 9 分钟。未含全量建图、评估和保存。",
      "默认 4096 环境每轮平均转换数相同，只有同速时才是 15.8 小时。规模与碰撞会改变速度。",
      "观察回放采样、8 步误差、接触损失、梯度、终止率、回合长度、仿真和想象奖励差距。",
      "robust 固定动作与噪声，每条 8 次，等权报成功率与末端误差。已见动作分数不能代表泛化。")
head(335, "命令备查    /    尚未执行，正式启动须另获授权")
txt(42, 359, "以下为 Bash 命令。新建和续训二选一。替换正式运行目录名及轮次，勿使用短测权重。", 10, grey)
md = (root / "docs/phase0_supplement.md").read_text()
commands = md.split("```bash\n")[1].split("```")[0].splitlines()
rect(42, 374, 511, 378, light)
y = 391
for cmd in commands:
    while len(cmd) > 97:
        end = cmd.rfind(" ", 0, 97)
        assert end > 0
        txt(51, y, cmd[:end] + " \\", 8.5, navy, width=493)
        cmd = "  " + cmd[end+1:]
        y += 12
    txt(51, y, cmd, 8.5, teal if cmd.startswith("#") else navy, width=493)
    y += 12
assert y <= 763, y
txt(42, 775, "逐行复制请用 docs/phase0_supplement.md。发生非有限值或持续跳轮时暂停检查。", 10, grey)
call("show_page")
cairo("destroy", None, P)(ctx)
cairo("surface_finish", None, P)(pdf)
assert cairo("surface_status", I, P)(pdf) == 0
cairo("surface_destroy", None, P)(pdf)
print(out, out.stat().st_size)
