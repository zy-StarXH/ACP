"""Build the offline Chinese Phase 0 report with system Cairo and Noto CJK."""
import ctypes as ct
from pathlib import Path

root = Path(__file__).resolve().parents[1]
assets = root / "artifacts/phase0"
out = root / "reports/ACP_Phase0.pdf"
lib = ct.CDLL("libcairo.so.2")
P, D, I, S = ct.c_void_p, ct.c_double, ct.c_int, ct.c_char_p


def cairo(name, returns, *args):
    fn = getattr(lib, "cairo_" + name)
    fn.restype, fn.argtypes = returns, args
    return fn


pdf = cairo("pdf_surface_create", P, S, D, D)(bytes(out), 595, 842)
cairo("pdf_surface_set_metadata", None, P, I, S)(pdf, 0, "ACP | Phase 0 环境与数据验收报告".encode())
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
    txt(42, 814, "北京交通大学    /    人形机器人强化学习入组考核                                       2026.12.20", 9, grey)
    txt(519, 814, f"0{n} / 05", 9, teal, True)


def head(y, text):
    txt(42, y, text, 14, teal, True)


def table(y, widths, rows, h=29):
    for i, row in enumerate(rows):
        rect(42, y+i*h, 511, h, navy if not i else (light if i%2 else "F8FAFB"))
        x = 42
        for j, (cell, width) in enumerate(zip(row, widths)):
            txt(x+9, y+i*h+h/2+3.7, cell, 10, "FFFFFF" if not i else navy, not i or not j, width-16)
            x += width


page(1, "01    /    阶段结论", "G1 人形机器人仿真与数据验收")
txt(42, 122, "小规模环境验收通过。完整 Stage 1 训练条件仍需验证。", 14, teal, True)
pic("renders/g1_acp_front34_default.png", 42, 146, 331)
rect(381, 146, 172, 248, navy)
for i, (v, label) in enumerate([("863", "条参考动作"), ("815", "个配对地形"), ("400,135", "帧原始动作数据")]):
    txt(399, 188+i*76, v, 23, "FFFFFF", True)
    txt(400, 209+i*76, label, 10, "A8E4DF")
txt(42, 416, "图 1    G1 初始姿态   /   MuJoCo EGL 离屏渲染，使用 InstinctMJ 的 G1 模型。", 9, grey)
head(457, "本阶段验证了什么")
lines(484, "在单张 RTX 4090 上，高程图和深度图两种 Stage 1 环境都能读取真实动作、地形与",
      "接触标签，重置机器人并连续推进物理状态。独立审查另选了四个地形，复测结果一致。",
      "全部动作均已读取。两轮 GPU 联合测试合计覆盖 8 个不同地形，尚未在全量场景下训练。")
table(551, [151, 180, 180], [("测试条件", "工程验收", "独立复测"), ("每种输入的并行规模", "4 个环境 × 100 步", "8 个环境 × 60 步"),
    ("高程图检查", "18 / 18 通过", "10 / 10 通过"), ("深度图检查", "23 / 23 通过", "12 / 12 通过"),
    ("真实数据子集", "4 个地形，4 条动作", "另 4 个地形，6 条动作")])
lines(733, "两轮测试使用不同的检查项与随机种子。检查通过数反映工程链路是否正常，",
      "机器人学会运动的程度尚未评估。项目已停在 Phase 0，未启动正式训练。")

page(2, "02    /    验收清单", "十二项检查与运行环境")
table(119, [126, 290, 95], [
    ("编号与检查项", "实测结果", "结论"),
    ("E01   服务器", "RTX 4090，24564 MiB，容器 14 核、50 GiB", "通过"),
    ("E02   Conda", "Python 3.11.18，pip check 无冲突", "通过"),
    ("E03   GPU 计算", "矩阵乘法最大绝对误差 0.00001144", "通过"),
    ("E04   GPU 物理", "400 个物理步，共 2 秒，状态数值有限", "通过"),
    ("E05   任务注册", "31 个任务中有 10 个 ACP 配置，均可加载", "通过"),
    ("E06   数据完整性", "3,426 个文件，缺失或校验不符均为 0", "通过"),
    ("E07   原始加载器", "读取 863 条动作，保留时刻的接触索引无偏移", "通过"),
    ("E08   G1 渲染", "5 张 ACP G1 姿态图及 1 张 mjlab 环境图", "通过"),
    ("E09   参考回放", "地形 716 上的匍匐回放，134 帧，13.4 秒", "通过"),
    ("E10   联合测试", "两种输入均完成重置、步进及观测检查", "子集通过"),
    ("E11   存储位置", "项目内容集中在数据盘，另有两份 XML 缓存", "有例外"),
    ("E12   恢复能力", "新终端复用环境和数据，暂停及完成状态均停止", "模拟通过")], 30)
head(549, "环境版本")
lines(576, "NVIDIA 驱动 580.126.09，系统 CUDA Toolkit 12.8，PyTorch 2.15.0+cu132。",
      "MuJoCo Core 与 MuJoCo Warp 均为 4.0.1，Warp 1.20.0，mjlab 1.6.0，instinct_rl 1.0.2。",
      "Conda 环境位于 /root/gpufree-data/ACP/.conda/acp，可从新终端复用。")
head(662, "存储和恢复边界")
lines(689, "独立数据盘约 49 GiB，验收结束剩余约 38 GiB。系统盘前后已用均约 6.4 GiB。",
      "早期运行在 /root/.cache/instinct_mj 留下两份 XML，共 59,761 字节。后续写入已重定向，",
      "原文件保留。恢复检查未故意耗尽真实额度，也未触发外部 Bot。")
txt(42, 773, "证据目录    artifacts/phase0/environment/    ·    artifacts/phase0/gpu/", 9, grey)

page(3, "03    /    数据与动作", "机器人从哪些数据中学习")
lines(122, "BotWorld 的 Unitree_G1_Parkour_Dataset 共 96.3 MB，采样率 50 Hz，总时长约 133 分钟。",
      "每条动作记录骨盆位置、朝向和 23 个关节角，并关联地形与 9 个身体部位的接触标签。")
pic("dataset/e09_stats.png", 42, 158, 511)
txt(42, 427, "图 2    从左到右依次为动作时长分布、各身体部位的接触帧数和 28 个类别的动作数量。", 9, grey)
head(464, "参考动作   /   地形 716 · 斜向匍匐")
pic("videos/e09_clear_keyframes.png", 42, 481, 511)
txt(42, 691, "图 3    同一条动作的八个时刻。横梁和侧轨以 0.25 的 alpha 显示，便于观察机器人姿态。", 9, grey)
lines(720, "蓝、橙、绿、红依次标出左脚、右脚、左手、右手的参考接触位置。画面来自真实参考姿态",
      "的 MuJoCo 回放。模型尚未训练，不能据此判断机器人已能自主完成匍匐。")
txt(42, 773, "来源    diagonal_01.npz    /    scripts/data_e09_clear.py    /    scripts/data_e09_mujoco.py", 9, grey)

page(4, "04    /    仿真结果", "参考接触与实际物理步进")
pic("dataset/e09_hand_foot_contacts.png", 42, 114, 511)
txt(42, 345, "图 4    左图为骨盆轨迹及手脚接触位置，右图为同一段匍匐动作的接触时序。", 9, grey)
lines(374, "上游插值使 813 条动作少了最后一帧。对保留的 399,322 个采样时刻逐一核对，接触索引",
      "错位为 0。少掉的末帧没有进入对应的动作缓冲。")
pic("gpu/phase0_logs.png", 42, 420, 511)
txt(42, 714, "图 5    E01–E04 实测日志可视化。圆点表示日志记录的时刻，曲线连接相邻采样点。", 9, grey)
lines(744, "在测试控制下，骨盆高度从约 0.78 米降至 0.096 米。这个变化说明机器人倒地，仿真持续",
      "推进。实际接触通过传感器受力历史判断，参考标签则描述动作中预期的接触。")

page(5, "05    /    独立审查", "离完整 Stage 1 训练还有多远")
head(129, "两条输入管线均已跑通")
table(149, [179, 166, 166], [("工程测试指标", "高程图", "深度图"), ("策略观测维度", "468", "展平后 5,205"),
    ("控制动作维度", "23", "23"), ("100 步内结束并重置", "24 次", "19 次"), ("显存增量（非训练峰值）", "310 MiB", "312 MiB")], 27)
lines(309, "深度输入为每个机器人连续 8 张 20 × 30 图像，数值在 0 到 1 之间并随时间变化。",
      "独立复测在 cuda:0 上运行。对照 2,410 帧、14 个连杆，原生运动学与 MuJoCo 的位置",
      "最大误差约 0.00000025 米。首次探针误读未配置字段，改用 ACP 的接触力判定后通过。")
head(391, "正式训练前的三个问题")
lines(418, "01   尚未同时加载全部 815 个地形并连续步进。高程图默认 4,096 个环境、深度图默认",
      "       2,048 个环境，显存、内存和吞吐量仍需测量。",
      "02   60 条动作抽样显示，简化碰撞体下膝、肘、手的标注接触距离中位数约 0.5–1.4 厘米。",
      "       需要评估这对奖励的影响，以及重力补偿字段重算方式的差异。",
      "03   本阶段未测试训练循环、模型权重保存恢复和后续阶段的策略运行。")
head(544, "协作记录与复现入口")
lines(571, "Codex 负责调度与复核，DeepSeek V4.1 Flash Max 负责环境和联合测试，Cursor Grok 4.7",
      "High 负责数据与回放。Cursor Opus 5.5 High 完成首批审查，Medium 接续并提交结论。",
      "InstinctMJ 与 mjlab 的兼容提交分别为 d83202f、ffdc192。补丁独立重放与源码一致。")
rect(42, 634, 511, 111, light)
txt(56, 658, "项目根目录    /root/gpufree-data/ACP", 11, teal, True)
for i, row in enumerate(["完整报告    docs/phase0_report.md       独立审查    artifacts/phase0/review/review.md",
                         "参考视频    artifacts/phase0/videos/e09_clear.mp4       本 PDF 已嵌入关键帧",
                         "数据包内标明再分发授权待确认。报告供项目内部交流，未附原始数据集。"]):
    txt(56, 682+i*22, row, 10, navy, width=480)
txt(42, 773, "项目状态    COMPLETED     /     Phase 0 到此结束，未启动训练。", 10, teal, True)

call("show_page")
cairo("destroy", None, P)(ctx)
cairo("surface_finish", None, P)(pdf)
assert cairo("surface_status", I, P)(pdf) == 0
cairo("surface_destroy", None, P)(pdf)
print(out, out.stat().st_size)
