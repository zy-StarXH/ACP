#!/usr/bin/env python3
"""Same-state actor check on CPU: normalizer + MLP from model_30000.pt (not from B's capture) on the captured obs_policy vs a_pre."""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/gpufree-data/ACP")
B = ROOT / "artifacts/phase1_diagnosis/B"
OUT = ROOT / "artifacts/phase1_diagnosis/D/pair/evidence"
CKPT = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/model_30000.pt"
EPS = 0.01  # instinct_rl EmpiricalNormalization default (agent.yaml gives no kwargs)

torch.set_num_threads(2)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd, ns = ck["model_state_dict"], ck["policy_normalizer_state_dict"]
mean, std = ns["_mean"].double(), ns["_std"].double()
W = [(sd[f"actor.{i}.weight"].double(), sd[f"actor.{i}.bias"].double()) for i in (0, 2, 4, 6)]


def actor(x):
    h = (x - mean) / (std + EPS)
    for k, (w, b) in enumerate(W):
        h = h @ w.T + b
        if k < 3:
            h = torch.nn.functional.elu(h)
    return h


res = {}
for arm in ("base", "noise0"):
    z = np.load(B / f"arm_{arm}/capture.npz")
    act = z["active"]
    obs = torch.from_numpy(z["obs_policy"][act]).double()
    a_pre = torch.from_numpy(z["a_pre"][act]).double()
    a = actor(obs)
    d = (a - a_pre).abs()
    raw = {k: z[f"raw_{k}"][act] for k in ("tracker_height_scan",)}
    res[arm] = {
        "n_states": int(obs.shape[0]),
        "normalizer_equal_capture": bool(np.array_equal(z["normalizer_mean"], ns["_mean"].numpy()) and np.array_equal(z["normalizer_std"], ns["_std"].numpy())),
        "max_abs": float(d.max()), "mean_abs": float(d.mean()), "p99_abs": float(torch.quantile(d.flatten()[:: max(1, d.numel() // 200000)], 0.99)),
        "corr": float(np.corrcoef(a.flatten().numpy(), a_pre.flatten().numpy())[0, 1]),
    }
    print(arm, res[arm], flush=True)
res["ckpt_iter"] = int(ck["iter"])
res["normalizer_count"] = float(ns["count"])
(OUT / "check_actor.json").write_text(json.dumps(res, indent=1) + "\n")
