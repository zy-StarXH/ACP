"""D：初态/扰动配对、接触力量纲、文件哈希与用量的补充核对（CPU 只读）。"""
import hashlib, json, re
from datetime import datetime
from pathlib import Path
import numpy as np
R = Path("/root/gpufree-data/ACP"); EV = R/"artifacts/A831/B/eval"
N = ["A831_1000","A831_2000","A831_3000","H0_3000","H0_30000"]
Z = {n: dict(np.load(EV/n/"capture.npz")) for n in N}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
G = {"A831 三档": N[:3], "H0 两档": N[3:], "A831 对 H0": [N[2], N[3]]}
for g, ns in G.items():
    a = Z[ns[0]]
    ik = [k for k in a if k.startswith("init_")]
    print(g, "不同的初态字段:", [k for k in ik if any(not np.array_equal(a[k], Z[n][k]) for n in ns[1:])])
    for n in ns[1:]:
        b = Z[n]; m = min(len(a["active"]), len(b["active"])); both = a["active"][:m] & b["active"][:m]
        out = {}
        for k in ("odo_drift","odo_delay","xi_dyn","actuator_lags_all","encoder_bias"):
            d = (a[k][:m] != b[k][:m]).reshape(m, 8, -1).any(-1) & both
            out[k] = int(d.sum())
        fd = lambda k, tol: next((t+1 for t in range(m) if (np.abs(a[k][t]-b[k][t]) > tol).any()), None)
        print("  ", ns[0], n, "共同存活步", int(both.sum()), "逐回合参数不同步数", out,
              "首个不同步: 动作噪声", fd("a_eps", 0), "关节观测噪声", fd("noise_joint_pos", 1e-5), "高度", fd("noise_tracker_height_scan", 1e-5), "目标", fd("noise_goal_command", 1e-4))
print("静态随机化五组相同", all(np.array_equal(Z[N[0]]["xi_static"], Z[n]["xi_static"]) for n in N))
O = Z[N[0]]["init_origin"]
for n in ("A831_3000","H0_3000"):
    z = Z[n]; print(n, "初始根偏移 xy(m)", np.round(np.linalg.norm((z["init_qpos"]-0)[:, :2]-z["init_ref_p"][:, :2],axis=1),3).tolist(), "关节偏差RMS", round(float((z["init_qpos"][:,7:]-z["init_ref_q"]).std()),4), "速度std", round(float(z["init_qvel"].std()),3), "漂移", np.round(np.linalg.norm(z["init_odo_drift"][:,:2],axis=1),3).tolist())
z = Z["A831_3000"]
for e in (3,5,6):
    f = np.abs(z["acp_force_history"][150:216, e][..., 2][:, [3,4]]).sum(1)
    d = np.abs(z["meas_link_pos"][:, e, :, 2]-z["ref_link_pos"][:, e, :, 2]); t, l = np.unravel_index(d.argmax(), d.shape)
    print("ep", e, "静立双脚|Fz|均值", round(float(f.mean()),1), "N；最大高度偏差 帧", t+1, "部位", l, round(float(d.max()),3))
h = z["acp_force_history"]; print("子步历史跨控制步重复", bool(np.array_equal(h[1:, :, 3, 0], h[:-1, :, 3, 3])), "Fz 符号 min/max", float(h[...,2].min()), float(h[...,2].max()))
for n in N:
    r = json.loads((EV/n/"run_meta.json").read_text()); c = json.loads((EV/n/"capture_meta.json").read_text())
    print(n, "权重", sha(r["checkpoint"])==c["extra"]["checkpoint_sha256"], "sidecar", sha(r["acp_state"])==c["extra"]["acp_state_sha256"], "capture", sha(EV/n/"capture.npz")==c["npz_sha256"], "iter目录", Path(r["checkpoint"]).name, Path(r["checkpoint"]).parts[6])
L = (EV/"logs/orchestrator.log").read_text(); ts = [datetime.fromisoformat(re.sub(r"(\d\d)(\d\d)$", r"\1:\2", t)) for t in re.findall(r"^\[(.*?)\]", L, re.M)]
print("日志首末间隔", (ts[-1]-ts[0]).total_seconds())
