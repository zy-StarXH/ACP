"""D 只读核对 A831 训练证据。用法: python train_check.py > train_check.txt（CPU）"""
import json, glob, hashlib, torch, numpy as np, os
ROOT = "/root/gpufree-data/ACP/"; P = ROOT + "artifacts/A831/B/run/passive/"
RUN = glob.glob(ROOT + "experiments/phase1/A831_S1_HeightMap_Seed42/logs/instinct_rl/*/*/")[0]
H0 = glob.glob(ROOT + "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/*/*/")[0]
def arrs(d):
    return {"tr": np.array(d["real_exposure"]["collect_transitions_by_frame_exact"]), "st": np.array(d["resets"]["bins_reset_starts_by_frame_exact"]),
            "s45": np.array(d["resets"]["reached45_state_by_start_exact"]), "p45": np.array(d["resets"]["reached45_step_by_start_exact"]),
            "wm": np.array(d["wm_windows"]["windows_by_frame_exact"]), "im": np.array(d["imagination"]["starts_by_frame_exact"])}
print("== 逐份统计的守恒关系")
fs = sorted(glob.glob(P + "stats_0*.json")); prev = None
for f in fs:
    d = json.load(open(f)); a = arrs(d); u = d["updates"]; tr, st = a["tr"], a["st"]
    c = {"sum=N*steps": tr.sum() == 2048 * d["real_exposure"]["collect_steps"], "sum(s45)=tr[45]": a["s45"].sum() == tr[45], "sum(p45)=tr[44]": a["p45"].sum() == tr[44],
         "flow tr[f]<=st[f]+tr[f-1]": bool((tr[1:] <= st[1:] + tr[:-1]).all() and tr[0] <= st[0]),
         "s45<=p45<=st(start<45)": bool((a["s45"][:45] <= a["p45"][:45]).all() and (a["p45"][:45] <= st[:45]).all()), "none after 45": a["s45"][46:].sum() + a["p45"][45:].sum() == 0,
         "wm=2048*ok": a["wm"].sum() == 2048 * u["wm_updates_ok"], "im=2048*pi": a["im"].sum() == 2048 * u["policy_updates"], "ids": d["checks"]["all_clip_ids_831"],
         "monotone": prev is None or all((a[k] >= prev[k]).all() for k in a)}
    bad = [k for k, v in c.items() if not v]; prev = a
    if bad: print(os.path.basename(f), "FAIL", bad)
print(len(fs), "份检查完毕")
A = {i: arrs(json.load(open(P + f"stats_{i:06d}.json"))) for i in (500, 1000, 2000, 3000)}
F = arrs(json.load(open(P + "stats_latest.json"))); d = json.load(open(P + "stats_latest.json"))
print("latest reason", d["reason"], "same as 3000 (transitions)", d["real_exposure"]["env_transitions_total"], A[3000]["tr"].sum())
print("ids:", {k: (d[s][k]) for s, k in (("real_exposure", "collect_clip_ids"), ("resets", "bins_reset_clip_ids"), ("wm_windows", "window_clip_ids_start"), ("imagination", "start_clip_ids"))})
seg = {"0-19": (0, 20), "20-39": (20, 40), "40-44": (40, 45), "45": (45, 46), "46-49": (46, 50), "50+": (50, 217), "frame0": (0, 1), "0-26": (0, 27)}
def table(a, name):
    print("==", name)
    for s, (l, h) in seg.items():
        x = {k: int(v[l:h].sum()) for k, v in a.items()}; print(f"{s:7s}", x, "s45/st %.4f p45/st %.4f" % (x["s45"] / max(x["st"], 1), x["p45"] / max(x["st"], 1)))
table(F, "全程");
for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 3000)):
    table({k: A[hi][k] - (A[lo][k] if lo else 0) for k in F}, f"轮 {lo}-{hi} 增量")
last = {k: A[3000][k] - A[2000][k] for k in F}
surv = last["tr"][1:] / np.maximum(last["st"][1:] + last["tr"][:-1], 1)
print("末 1000 轮逐帧存活率最低 12 帧:", [(int(i + 1), round(float(surv[i]), 3)) for i in np.argsort(surv)[:12]])
print("到达量 tr:", {f: int(last["tr"][f]) for f in (0, 20, 26, 40, 45, 50, 60, 70, 80, 100, 150, 200, 215)})
print("exposure frame<=45 share", F["tr"][:46].sum() / F["tr"].sum())
print("== 独立来源：上游保存的 sidecar / 模型")
prevm = None
for i in (1000, 2000, 3000):
    m = torch.load(RUN + f"model_{i}.pt", map_location="cpu", weights_only=False); s = torch.load(RUN + f"acp_state_{i}.pt", map_location="cpu", weights_only=False)
    c = s["return_count"]; e = s["return_effort"]; nz = c.nonzero().squeeze(-1).tolist(); g = s["bin_G"]
    out = torch.ones(len(c), dtype=torch.bool); out[7819:7823] = False
    print(i, "iter", m["iter"], s["iteration"], "sim_steps", s["sim_steps"], "wall", round(s["wall_time"]), "count nonzero bins", nz, c[7819:7823].tolist(), "clip", s["bin_clip"][nz].unique().tolist(), "effort outside", float(e[out].sum()), "V831", [round(x, 3) for x in g[7819:7823].tolist()], "V outside unique", g[out].unique().tolist()[:3], "name", s["motion_names"][831], len(s["motion_names"]))
    fin = all(torch.isfinite(v).all() for sd in (m["model_state_dict"], s["wm"], s["critic"]) for v in sd.values() if torch.is_tensor(v) and v.dtype.is_floating_point)
    def steps(o):
        r = set()
        def w(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "step": r.add(float(v))
                    else: w(v)
            elif isinstance(x, (list, tuple)): [w(v) for v in x]
        w(o); return sorted(r)
    nm = {k: v for k, v in m["policy_normalizer_state_dict"].items() if v.numel() == 1}
    print("   finite", fin, "opt steps pi/wm/v", steps(m["optimizer_state_dict"]), steps(s["opt_wm"]), steps(s["opt_v"]), "norm", {k: float(v) for k, v in nm.items()}, "wm norm", {k: float(v) for k, v in s["wm"].items() if "count" in k or "until" in k})
    cur = {"ac": m["model_state_dict"], "wm": s["wm"], "critic": s["critic"]}
    if prevm: print("   与前一存档差 L2", {k: round(float(sum(((cur[k][n].double() - prevm[k][n].double()) ** 2).sum() for n in cur[k] if cur[k][n].dtype.is_floating_point and "norm.count" not in n) ** .5), 3) for k in cur})
    prevm = cur
    print("   sha", hashlib.sha256(open(RUN + f"model_{i}.pt", "rb").read()).hexdigest()[:16], hashlib.sha256(open(RUN + f"acp_state_{i}.pt", "rb").read()).hexdigest()[:16])
h = torch.load(H0 + "acp_state_3000.pt", map_location="cpu", weights_only=False)
print("H0@3000 对照: count nonzero bins", int((h["return_count"] > 0).sum()), "sim_steps", h["sim_steps"])
print("== 起点归属的精确核对（起点由重置时间算出，到达按 f-ep_step 归属，两者来源不同）")
print("起点 38..45: 重置", F["st"][38:46].tolist()); print("            p45 ", F["p45"][38:46].tolist()); print("            s45 ", F["s45"][38:46].tolist())
print("tr[0], st[0]", int(F["tr"][0]), int(F["st"][0]), "| 含第 45 帧为起始状态的 WM 窗口(起点 38..45)", int(F["wm"][38:46].sum()))
print("已结束片段数", int(F["st"].sum()) - 2048, "平均长度约", round(float(F["tr"].sum() / (F["st"].sum() - 1024)), 2))
sg = lambda a: "准备段内起点(0-26) p45/st %.4f s45/st %.4f" % (a["p45"][:27].sum() / a["st"][:27].sum(), a["s45"][:27].sum() / a["st"][:27].sum())
print("全程", sg(F), "| 末 1000 轮", sg(last))
c = 1.0; o = {}
for f in range(46, 101):
    c *= last["tr"][f] / (last["st"][f] + last["tr"][f - 1]); o[f] = round(float(c), 3)
print("末 1000 轮，混合人群从第 45 帧起逐帧存活率连乘:", {f: o[f] for f in (47, 48, 49, 50, 52, 55, 60, 70, 100)})
print("== 监控轮询")
L = [json.loads(l) for l in open(ROOT + "artifacts/A831/B/run/monitor.jsonl")]
t = np.array([x["ts"] for x in L]); g = np.diff(t); print("条数", len(L), "首条后空档 %.1f s" % g[0], "接管首条", L[1]["ts_iso"], L[1]["last_it"], L[1]["passive_present"]["pre_sampling"], "此后最大间隔 %.1f s" % g[1:].max(), "errors", max(len(x["errors_recent"]) for x in L), "paused", any(x["budget"]["paused"] for x in L))
