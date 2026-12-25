"""D：A831 五组评估的独立 CPU 复核。只读 B/eval 与数据集，结果打印到标准输出。

参考骨盆直接取自数据集原始 npz，盒子几何取自 terrain yaml；不使用 B/C 的派生结果。
"""
import json
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("/root/gpufree-data/ACP")
EV = ROOT / "artifacts/A831/B/eval"
DS = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
CLIP = "box_jump_on_180_001__A361"
NODES = ["A831_1000", "A831_2000", "A831_3000", "H0_3000", "H0_30000"]
PEL, LF, RF = 2, 3, 4
HOLD = 5

ref = np.load(DS / f"motions/jumping/onto_platform/{CLIP}.npz")
con = np.load(DS / f"motions/jumping/onto_platform/{CLIP}.contacts.npz")
doc = yaml.safe_load((DS / "terrains/jumping/onto_platform/terrain_1045.geoms.yaml").read_text())
geoms = doc if isinstance(doc, list) else next(v for v in doc.values() if isinstance(v, list))
box = max(geoms, key=lambda g: g["pos"][2] + g["size"][2])
TOP = box["pos"][2] + box["size"][2]
w, x, y, z_ = box["quat"]
YAW = math.atan2(2 * (w * z_ + x * y), 1 - 2 * (y * y + z_ * z_))


def in_box(p, tol=0.0):
    d = p[..., :2] - np.array(box["pos"][:2])
    c, s = math.cos(YAW), math.sin(YAW)
    lx, ly = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    return (abs(lx) <= box["size"][0] + tol) & (abs(ly) <= box["size"][1] + tol)


def tilt(q):
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1)))


def runs(flag):
    out, s = [], None
    for i, v in enumerate(list(flag) + [False]):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1))
            s = None
    return out


print("盒子 top/half/yaw", round(TOP, 4), box["size"], round(math.degrees(YAW), 2))
rf = con["contact_flag"].astype(bool)
print("参考双脚箱顶首帧", [int(next(f for f in range(45, 218) if rf[f, i])) for i in (LF, RF)],
      "末帧骨盆高", round(float(ref["base_pos_w"][217, 2]), 3))

for n in NODES:
    z = np.load(EV / n / "capture.npz")
    off = json.loads((EV / n / "robust_eval.json").read_text())
    meta = json.loads((EV / n / "capture_meta.json").read_text())
    terms = meta["contact"]["termination_terms"]
    O = z["init_origin"].astype(np.float64)
    act = z["active"].astype(bool)
    sc, maxxys, ons = [], [], []
    agree = tot = 0
    ref_err = xy_err = dev_err = flag_bad = 0
    print(f"\n== {n}")
    for e in range(8):
        T = int(act[:, e].sum())
        assert act[:T, e].all() and z["dones"][T - 1, e] and not z["dones"][: T - 1, e].any()
        fr = np.arange(1, T + 1).clip(max=217)
        fr = z["frame_local1"][:T, e]
        assert (np.diff(fr) >= 0).all() and fr[0] == 1
        P = z["qpos"][:T, e, :3] - O[e]
        R = ref["base_pos_w"][fr]
        xy = np.linalg.norm((P - R)[:, :2], axis=1)
        xy_err = max(xy_err, abs(xy - z["xy"][:T, e]).max())
        L, RL = z["meas_link_pos"][:T, e] - O[e], z["ref_link_pos"][:T, e] - O[e]
        ref_err = max(ref_err, abs(RL[:, PEL] - R).max(), abs(L[:, PEL] - P).max())
        dev = abs(L[..., 2] - RL[..., 2]).max()
        dev_err = max(dev_err, abs(dev - z["maxdev_run"][T - 1, e]))
        fh = z["acp_force_history"][:T, e]
        fz = abs(fh[..., 2]).max(-1)
        c = fz > 1.0
        flag_bad += int((c != (z["meas_flag"][:T, e] > 0.5)).sum())
        fl = rf[fr]
        agree += int((c == fl).sum())
        tot += c.size
        prev = np.vstack([np.zeros((1, 9), bool), c[:-1]])
        ons.append(np.linalg.norm(L - RL, axis=-1)[c & ~prev])
        tf = z["term_flags"][T - 1, e]
        fired = [t for t, v in zip(terms, tf) if v]
        failed = bool(z["reset_terminated"][T - 1, e] or z["bad"][T - 1, e])
        reached = bool({"dataset_exhausted", "time_out"} & set(fired)) and not failed
        suc = reached and xy[-1] < 0.5 and xy.max() < 1.0
        sc.append((reached, suc, suc and dev < 0.35))
        maxxys.append(xy.max())
        # 真上箱：双脚同时受力，且踝在箱顶高度、水平在盒内；有接触点时接触点也须在箱顶
        cp = z["cp_pos"][:T, e] - O[e]
        fnd = z["cp_found"][:T, e] > 0.5
        on = np.zeros((T, 2), bool)
        for j, b in enumerate((LF, RF)):
            geo = (L[:, b, 2] > TOP - 0.02) & (L[:, b, 2] < TOP + 0.15) & in_box(L[:, b], 0.03)
            cpk = ~fnd[:, b] | ((abs(cp[:, b, 2] - TOP) < 0.05) & in_box(cp[:, b], 0.03))
            on[:, j] = c[:, b] & geo & cpk
        both = on.all(1)
        stab = [r for r in runs(both) if r[1] - r[0] + 1 >= HOLD]
        air = [r for r in runs(~c[:, LF] & ~c[:, RF]) if fr[r[0]] >= 30]
        lair = max(air, key=lambda r: r[1] - r[0]) if air else None
        nonfoot = sorted({terms_b for k, terms_b in enumerate(meta["contact"]["contact_links"])
                          if k not in (LF, RF) and c[:, k].any()})
        fd = np.linalg.norm(L[-1, [LF, RF]] - RL[-1, [LF, RF]], axis=-1)
        g = lambda f: L[f - 1, PEL, 2] if T >= f else np.nan
        print(f"ep{e} 末帧{fr[-1]} {'+'.join(fired)} S{int(reached)}{int(suc)}{int(suc and dev < 0.35)} "
              f"xy末/最大 {xy[-1]:.3f}/{xy.max():.3f} dev {dev:.3f} | 升45-32 {100 * (g(45) - g(32)):.1f}cm "
              f"腾空 {(int(fr[lair[0]]), int(fr[lair[1]])) if lair else None} "
              f"稳上箱首帧 {int(fr[stab[0][0]]) if stab else None} 双脚箱顶帧 {int(both.sum())} "
              f"末10帧双脚在箱 {int(both[-10:].sum())} 末脚高 {L[-1, LF, 2]:.2f}/{L[-1, RF, 2]:.2f} "
              f"脚误差 {fd[0]:.2f}/{fd[1]:.2f} 骨盆高末 {P[-1, 2]:.2f}(参考{R[-1, 2]:.2f}) 倾角 {tilt(z['qpos'][T - 1, e, 3:7]):.0f} "
              f"骨盆误差dxyz {np.round(P[-1] - R[-1], 2).tolist()} 非脚接触 {nonfoot} 峰Fz {fz[:, [LF, RF]].max():.0f}")
        if n == "A831_3000":
            for f in (50, 55, 59, 60, 65, 70, 75, 80, 90, 120, 160, 200):
                if f <= T:
                    i = f - 1
                    print(f"    f{f} xy {xy[i]:.2f} dz {P[i, 2] - R[i, 2]:+.2f} tilt {tilt(z['qpos'][i, e, 3:7]):.0f} "
                          f"踝z {L[i, LF, 2]:.2f}/{L[i, RF, 2]:.2f} on {on[i].astype(int).tolist()} fz {fz[i, LF]:.0f}/{fz[i, RF]:.0f}")
    s = np.array(sc, float).mean(0)
    o = np.sort(np.concatenate(ons))
    row = off["clips"][0]
    mine = dict(survive=s[0], success=s[1], strict_success=s[2], label_agreement=agree / tot,
                max_xy_median=float(np.sort(maxxys)[3]), onset_err_median=float(o[(len(o) - 1) // 2]),
                onset_err_p90=float(np.quantile(o, 0.9)), onsets=len(o))
    print("自算/官方", {k: (round(v, 5), round(row[k], 5)) for k, v in mine.items()})
    print(f"最大差 参考骨盆 {ref_err:.2e} xy {xy_err:.2e} dev {dev_err:.2e}；力标记不一致 {flag_bad}；"
          f"脚受力却无cp_found {int(((z['meas_flag'][..., [LF, RF]] > .5) & (z['cp_found'][..., [LF, RF]] < .5))[act].sum())}"
          f"/{int((z['meas_flag'][..., [LF, RF]] > .5)[act].sum())}")
    ov = z["overflow"][act]
    print("求解器迭代上限环境步", int((ov & 512 > 0).sum()), "线搜索上限", int((ov & 1024 > 0).sum()),
          "容量溢出", int((ov & 511 > 0).sum()), "总", int(act.sum()))

print("\n== 用量")
s = json.loads((EV / "sequence_summary.json").read_text())
wall = sum(a["wall_actual_s"] for a in s["attempts"])
print("节点墙钟和", round(wall, 2), "整段", round(s["elapsed_s"], 2), "累计", round(s["prior_gpu_used_s"] + s["elapsed_s"], 2),
      "剩余", round(9360 - s["prior_gpu_used_s"] - s["elapsed_s"], 2))
