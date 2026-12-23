#!/usr/bin/env python3
"""CPU-only check: saved model_30000.pt actor + normalizer reproduce captured eval actions.

Loads the checkpoint read-only with weights_only=True; no GPU, no training, no updates.
For every active captured step, normalizes obs_policy with the checkpoint normalizer
(mean/std/eps from the capture metadata) and runs the 468->512->256->128->23 ELU actor.
Also builds a noise-free policy observation for cells with 5 contiguous active steps
(from the captured deterministic raw terms) and reports the action shift from noise.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import torch

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
CKPT = Path("/root/gpufree-data/ACP/experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/model_30000.pt")


def actor_forward(sd, x):
    y = x
    for idx, relu in ((0, True), (2, True), (4, True), (6, False)):
        w = sd[f"actor.{idx}.weight"].float()
        b = sd[f"actor.{idx}.bias"].float()
        y = y @ w.T + b
        if relu:
            y = torch.nn.functional.elu(y)
    return y


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    msd = ck["model_state_dict"]
    nsd = ck["policy_normalizer_state_dict"]
    out = {"checkpoint": str(CKPT), "checkpoint_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
           "iteration": ck.get("iter"), "actor_layers": {k: list(v.shape) for k, v in msd.items() if k.startswith("actor.")},
           "arms": {}}
    for arm in ("base", "noise0"):
        d = B_DIR / f"arm_{arm}"
        if not (d / "capture.npz").is_file():
            continue
        meta = json.loads((d / "capture_meta.json").read_text())
        z = np.load(d / "capture.npz", allow_pickle=False)
        eps = float(meta["normalizer"]["eps"])
        mean = torch.from_numpy(nsd["_mean"].float().numpy())
        std = torch.from_numpy(nsd["_std"].float().numpy())
        act = z["active"].astype(bool)
        T, N = act.shape
        obs = z["obs_policy"][act].astype(np.float32)
        a_pre = z["a_pre"][act].astype(np.float32)
        x = (torch.from_numpy(obs) - mean) / (std + eps)
        with torch.no_grad():
            pred = actor_forward(msd, x).numpy()
        diff = np.abs(pred - a_pre)
        corr = float(np.corrcoef(pred.reshape(-1), a_pre.reshape(-1))[0, 1])
        arm_out = {
            "active_cells": int(act.sum()),
            "normalizer_mean_sha256": meta["normalizer"]["mean_sha256"],
            "normalizer_std_sha256": meta["normalizer"]["std_sha256"],
            "eps": eps,
            "action_abs_max_capture": float(np.abs(a_pre).max()),
            "cpu_actor_repro_max_abs_diff": float(diff.max()),
            "cpu_actor_repro_mean_abs_diff": float(diff.mean()),
            "cpu_actor_repro_p99_abs_diff": float(np.quantile(diff, 0.99)),
            "cpu_actor_repro_corr": corr,
            "note": "GPU actor ran with allow_tf32=True; CPU fp32 differs by TF32 rounding only if max diff ~1e-3 or less",
        }
        # noise-free reconstruction for t>=4 with 5 contiguous active steps
        layout = meta["observations"]["layout"]
        idx_t, idx_e = np.where(act)
        good = []
        for t, e in zip(idx_t, idx_e):
            if t >= 4 and act[t - 4 : t + 1, e].all():
                good.append((t, e))
        if good:
            good_t = np.array([g[0] for g in good])
            good_e = np.array([g[1] for g in good])
            pieces = []
            noise_pieces = []
            for r in layout:
                term = r["term"]; hist = r["history_length"]; raw = z[f"raw_{term}"]
                if hist == 5:
                    cols = [raw[good_t - k, good_e] for k in (4, 3, 2, 1, 0)]
                    pieces.append(np.concatenate(cols, axis=1))
                    nz = z.get(f"noise_{term}")
                    if nz is not None:
                        noise_pieces.append(np.concatenate([nz[good_t - k, good_e] for k in (4, 3, 2, 1, 0)], axis=1))
                    else:
                        noise_pieces.append(np.zeros((len(good), 5 * r["feature_dim"]), dtype=np.float32))
                else:
                    pieces.append(raw[good_t, good_e])
                    nz = z.get(f"noise_{term}")
                    noise_pieces.append(nz[good_t, good_e] if nz is not None else np.zeros((len(good), r["feature_dim"]), dtype=np.float32))
            obs_clean = np.concatenate(pieces, axis=1).astype(np.float32)
            obs_noise = np.concatenate(noise_pieces, axis=1).astype(np.float32)
            obs_at = z["obs_policy"][good_t, good_e].astype(np.float32)
            obs_minus_noise = obs_at - obs_noise
            recon_ok = float(np.abs(obs_minus_noise - obs_clean).max())
            x_clean = (torch.from_numpy(obs_clean) - mean) / (std + eps)
            with torch.no_grad():
                pred_clean = actor_forward(msd, x_clean).numpy()
            noisy_a = z["a_pre"][good_t, good_e].astype(np.float32)
            arm_out["noisefree_reconstruction"] = {
                "cells": len(good),
                "noisefree_obs_vs_obs_minus_applied_noise_max_abs": recon_ok,
                "action_shift_clean_minus_noisy_mean_abs": float(np.abs(pred_clean - noisy_a).mean()),
                "action_shift_clean_minus_noisy_max_abs": float(np.abs(pred_clean - noisy_a).max()),
                "action_shift_clean_minus_noisy_per_dim_rms": np.sqrt(((pred_clean - noisy_a) ** 2).mean(0)).astype(float).tolist(),
            }
        out["arms"][arm] = arm_out
    (B_DIR / "evidence" / "verify_actor_cpu.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
