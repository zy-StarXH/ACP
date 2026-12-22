"""Build the offline Chinese Phase 1 report with system Cairo and Noto CJK."""
import ctypes as ct
from pathlib import Path

root = Path(__file__).resolve().parents[1]
assets = root / "artifacts/phase1"
out = root / "reports/ACP_Phase1.pdf"
lib = ct.CDLL("libcairo.so.2")
P, D, I, S = ct.c_void_p, ct.c_double, ct.c_int, ct.c_char_p


def cairo(name, returns, *args):
    fn = getattr(lib, "cairo_" + name)
    fn.restype, fn.argtypes = returns, args
    return fn


pdf = cairo("pdf_surface_create", P, S, D, D)(bytes(out), 595, 842)
cairo("pdf_surface_set_metadata", None, P, I, S)(pdf, 0, "ACP | Phase 1 高程图 Tracker".encode())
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
    txt(55, 42, "ACP   /   MBRL + DEPTH      •      PHASE 1", 10, teal, True)
    txt(435, 42, section, 10, grey, width=118)
    txt(42, 91, title, 24, navy, True)
    rect(42, 794, 511, 1, "CFDDE2")
    txt(42, 814, "北京交通大学    /    人形机器人强化学习入组考核                                       2026.12.22", 9, grey)
    txt(519, 814, f"0{n} / 07", 9, teal, True)


def head(y, text):
    txt(42, y, text, 14, teal, True)


def table(y, widths, rows, h=29):
    for i, row in enumerate(rows):
        rect(42, y+i*h, 511, h, navy if not i else (light if i%2 else "F8FAFB"))
        x = 42
        for j, (cell, width) in enumerate(zip(row, widths)):
            txt(x+9, y+i*h+h/2+3.7, cell, 10, "FFFFFF" if not i else navy, not i or not j, width-16)
            x += width


import csv


curves = "curves/30000/"
page(1,"01    /    结论","全身跟踪策略能完成部分动作")
txt(42,125,"H0_S1_HeightMap_Seed42    /    Unitree G1    /    RTX 4090",13,teal,True)
for i,(val,label) in enumerate([("11.95%","全量成功率"),("825 / 6904","成功回合"),("19.67 h","单卡训练用时")]):
    x=42+i*173
    rect(x,148,165,76,light)
    txt(x+12,182,val,21,navy,True)
    txt(x+12,207,label,11,grey)
lines(254,"训练按计划完成 30,000 轮。最终策略能在部分踏点和低矮通道上跟踪动作，",
      "但 863 条已见动作中，671 条在八次尝试中均未成功。暂缓进入 Stage 2。",
      "本实验建立第三方 ACP + SuperMimic 高程图基线，尚未证明达到原作者 PPO 水平。")
head(338,"同一批 55 条动作上，后期改善幅度很小")
pic("summary/fixed.png",42,353,511)
lines(550,"固定集覆盖 28 类，每条重复 8 次。第 30000 轮成功 73 次，第 25000 轮成功 72 次。",
      "只多成功一次，无法据此断言后者明显更差。全量评估仅在最终权重上执行。",
      "固定集和全量集均来自训练数据，结果不能代表未见地形上的泛化能力。")
head(642,"最值得排查的失败信号")
lines(670,"全量评估中，3905 个回合触发脚部位置偏差过大，1827 个触发躯干位置偏差过大。",
      "同一回合可同时触发多项。建议先对齐脚部轨迹、接触时刻与地形，再判断偏差来源。",
      "数据来源为独立 robust 评估的逐回合记录与原生评分，合计 9984 回合。")

page(2,"02    /    方法","机器人怎样学习跟踪参考动作")
lines(127,"参考动作提供身体姿态和接触目标，高程图描述周围地形。策略输出 23 维关节控制量。",
      "世界模型学习动作会怎样改变机器人状态，再用预测轨迹帮助策略比较不同动作的回报。")
for i,(a,b) in enumerate([("01   选起点","ReturnBins 采样动作片段，在配对地形上初始化 G1。"),
                          ("02   真仿真","Tracker 输出动作，MuJoCo Warp 推进，真实转换写入回放池。"),
                          ("03   预测","世界模型从回放窗口学习状态变化和接触，前 500 轮只训练它。"),
                          ("04   想象","从第 501 轮起，策略在世界模型中向前展开 32 步。"),
                          ("05   更新","Critic 估计回报，Actor 改进动作，再回到仿真采样。")]):
    y=172+i*38
    rect(42,y,511,34,light)
    txt(51,y+22,a,11,teal,True)
    txt(153,y+22,b,10,navy,width=390)
head(391,"正式配置    /    Instinct-ACP-Track-G1-v1")
table(408,[166,345],[
    ("项目","实际配置"),
    ("训练数据","863 条动作，815 块地形，9 个接触部位"),
    ("采集","2048 环境，seed 42，每轮 10240 个转换"),
    ("回放","比例 16，容量 1000 向量步，初始填充 64 步"),
    ("世界模型","批量 2048，窗口 8，每轮更新 10 次"),
    ("策略与价值","批量 2048，每轮策略更新 1 次，价值网络 5 × 4 次"),
    ("优化","学习率 0.0002，策略倍率 1，折扣 0.99，λ 0.95"),
    ("记录","每 10 轮记日志，每 1000 轮保存配套权重")],27)
lines(655,"全量短测 512 / 1024 / 2048 环境分别耗时 3.126 / 2.643 / 2.391 秒每轮。",
      "选择最快的 2048 环境。相比默认 4096，每轮平均转换数相同，回放池容量减半。",
      "世界模型更新 300000 次，策略 29500 次，价值网络 590000 次。仿真转换 307331072 次。",
      "入口 train_on_dataset，训练循环 ACPRunner.learn，评估 eval_tracker.main。")

page(3,"03    /    训练","预测误差降低，控制表现仍有限")
pic(curves+"wm.png",42,114,256)
pic(curves+"actor_critic.png",309,114,244)
pic(curves+"episode.png",309,233,244)
pic(curves+"reward.png",42,364,511)
lines(606,"第 1000 至 30000 轮，世界模型损失从 0.1169 降至 0.0466，八步误差从 0.1424 降至 0.0561。",
      "末轮训练回合平均 83.9 步，训练起点由采样器选择。独立评估从片段开头开始。",
      "真实奖励累计每步均值 0.17398，曲线最后采样在 29900 轮，最终均值取自退出记录。",
      "想象奖励末值 9.089。两种奖励的累计方式不同，不能直接比较大小。")
txt(42,750,"来源    TensorBoard、监控快照与训练收尾记录，保留原始采样点。",10,grey)

page(4,"04    /    评估","完整动作的通过率与稳定性")
scores=list(csv.DictReader((assets/"summary/scores.csv").open()))
rows=[("集合 / 轮数","成功回合","成功率","严格成功","平均步数","接触一致")]
for r in scores:
    pct=lambda k:f"{float(r[k]):.2%}"
    rows.append((" / ".join(r["group"].split("_")[1:]),r["successes"]+"/"+r["episodes"],pct("success"),pct("strict_success"),f"{float(r['mean_steps']):.1f}",pct("label_agreement")))
table(116,[109,88,75,81,79,79],rows)
head(414,"评分规则与误差")
lines(444,"使用 robust 模式，每条 8 次，128 环境，种子 42，动作噪声 0.1，保留随机重置。",
      "从动作开头开始，须正常结束、末端水平偏差小于 0.5 米、全程最大偏差小于 1 米。",
      "数据包的分组名在上游统一映射为 stepping，起身额外高度门槛未触发。",
      "全量正常完成率 11.95%，提前终止率 88.05%，无未完成回合。不能由此推断摔倒率。",
      "末端水平误差中位数 21.5 厘米，全程最大水平误差中位数 25.8 厘米。",
      "接触开始时位置误差中位数 13.2 厘米，90 分位 29.3 厘米。提前结束会缩短统计区间。")
head(592,"如何理解完成率和接触一致率")
lines(622,"躯干水平偏差的终止阈值也是 0.5 米，本次完成与成功逐回合一致。固定集非法初始接触",
      "共 9 次，均计失败，梯子片段每组第 2 步触发一次。全量无此类终止。",
      "接触一致率包括双方均未接触的时刻。全量仅 35 条动作八次全部成功，未测跨种子波动。")
txt(42,745,"独立审查已复核全部评分。续跑通知误报已离线修复，2 个正例通过、56 个反例被拒绝。",10,grey)

page(5,"05    /    动作类别","踏点表现较好，翻越与跳跃困难")
pic("summary/categories.png",42,111,511)
lines(654,"按数据目录分 28 类。精确踏步跨间隙 89.42%，托盘踏步 60.71%，低姿匍匐 38.26%。",
      "翻越 140 条动作全部失败。攀爬 49 条仅成功 1 回合。13 类没有成功回合。",
      "精确踏步跨间隙和跳跃跨间隙是不同类别，后者只有一条动作，不能代表所有跳跃。",
      "虚线标记全量动作等权均值。各类别样本数差异较大，固定集与全量排序可能不同。")

page(6,"06    /    仿真回放","同一条下台阶动作，两次不同结局")
lines(124,"地形 94   /   box_down__zc2_s1_000398   /   每行从左到右为参考、1000、15000、30000 轮。",
      "从真实评估轨迹离线渲染，采用同一相机。提前结束后保持最后一帧，画面标记终止。")
head(179,"回合 4   /   最终策略完成 99 步")
pic("videos/keyframes/descent_success_ep4_k2.png",42,193,511)
pic("videos/keyframes/descent_success_ep4_k4.png",42,295,511)
lines(415,"上图为片段中段和末段。早期策略第 26 步躯干位置超限，后两个检查点完成动作。")
head(460,"回合 0   /   最终策略第 98 步触发脚部偏差超限")
pic("videos/keyframes/descent_fail_ep0_k2.png",42,474,511)
pic("videos/keyframes/descent_fail_ep0_k4.png",42,576,511)
lines(699,"第 15000 轮策略第 35 步失败。最终策略坚持得更久，但仍未通过原始判据。",
      "视频以 10 帧/秒播放，终止时刻以逐步日志为准。两例展示波动，不代表总体频率。")

page(7,"07    /    复现与限制","保留基线，暂缓进入规划器训练")
pic(curves+"gpu_speed.png",42,113,511)
lines(349,"训练自 2026 年 12 月 21 日 16:40 至次日 12:20。最后千轮平均 2.336 秒/轮。",
      "第 1000 轮起至退出前的 227 个监控样本中，GPU 平均利用率 89.9%，显存中位 21332 MiB。",
      "末点 139 MiB 采于退出后。含性能测试和评估共约 21.23 单卡小时，不含离线渲染。")
head(432,"复现入口")
lines(459,"项目根目录加载 scripts/setup_project_env.sh。训练和评估使用同一 Conda 环境。",
      "InstinctMJ 从 a79a540 到 d83202f，另以 bfe11a7 修复空终止统计。mjlab 从 447b0ed 到 ffdc192。",
      "具体命令见 artifacts/phase1/train/launch_meta.json 和 eval_queue 下两段启动记录。",
      "实验目录 experiments/phase1/H0_S1_HeightMap_Seed42。保留 30 组配套文件。",
      "最佳与最终均为 model_30000.pt + acp_state_30000.pt。实际参数在同目录 params 下。",
      "脚本 scripts/p1summary.py 逐动作复核评分。首组缓存日志被汇总进程覆盖，原始评分保留，",
      "补充核验通过。后七组全部正常退出，通知器误报没有导致重测。")
head(623,"下一项研究决策")
lines(650,"全量失败时间中位数 3.56 秒，6079 个失败回合中有 6066 个在 10 秒内结束。",
      "训练回合上限不足以解释低分。优先排查前几秒脚部偏差，求解器警告的影响尚未确定。",
      "后续若比较深度输入或世界模型改动，应沿用相同动作、地形、控制频率与评分规则。",
      "未启动新训练、深度图改造或 Stage 2。")
call("show_page")
cairo("destroy", None, P)(ctx)
cairo("surface_finish", None, P)(pdf)
assert cairo("surface_status", I, P)(pdf) == 0
cairo("surface_destroy", None, P)(pdf)
print(out, out.stat().st_size)
