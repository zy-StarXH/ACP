"""Visualize actual E01–E04 logs, without generating simulation frames."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

base = Path(__file__).resolve().parents[1] / "artifacts/phase0"
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
server = (base / "environment/server.log").read_text()
env = (base / "environment/env_verify.txt").read_text()
gpu = (base / "gpu/gpu_check.txt").read_text()
sim = (base / "gpu/mujoco_warp_g1_step.txt").read_text()
card, memory, driver, _ = re.search(r"^NVIDIA GeForce .+$", server, re.M)[0].split(", ")
python = re.search(r"python: (\S+)", env)[1]
torch = re.search(r"torch (\S+)", gpu)[1]
error = re.search(r"max_abs_diff=(\S+)", gpu)[1]
samples = re.findall(r"step\s+\d+ t=([.\d]+) base_pos=\[[^,]+, [^,]+, ([.\d-]+)\].*?nacon=(\d+)", sim)
time, height, contacts = zip(*[tuple(map(float, row)) for row in samples])
fig = plt.figure(figsize=(12, 6.4), facecolor="#f3f6fa")
def label(x, y, value, size=14, color="#132e48"):
    fig.text(x, y, value, fontproperties=font, fontsize=size, color=color)

label(.06, .89, "G1 物理步进验证", 24)
label(.70, .90, "Phase 0   /   E01–E04   日志可视化", 13, "#126a71")
label(.06, .80, f"{card}   ·   {memory}   ·   驱动 {driver}")
label(.06, .73, f"Conda   Python {python}   ·   Torch {torch}   ·   GPU 矩阵乘法最大绝对误差 {error}", 13)
for x, values, title, color in [
    (.07, height, "骨盆高度（米）", "#075d91"),
    (.57, contacts, "仿真接触数（nacon）", "#007b6c"),
]:
    label(x, .62, title, 15, color)
    ax = fig.add_axes([x, .24, .37, .33])
    ax.plot(time, values, "o-", color=color, lw=2, ms=5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("仿真时间（秒）", fontproperties=font)
    ax.grid(axis="y", alpha=.25)
    ax.spines[:].set_visible(False)
label(.06, .075, "圆点为日志采样值。测试控制下 G1 倒地，位置与接触数随时间变化。此图不衡量平衡策略。", 13)
fig.savefig(base / "gpu/phase0_logs.png", dpi=140)
