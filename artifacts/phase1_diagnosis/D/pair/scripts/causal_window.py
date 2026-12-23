#!/usr/bin/env python3
"""Causal window of the pair: per env, the first completion step in each arm vs the first non-intervention RNG divergence."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
B = ROOT / "artifacts/phase1_diagnosis/B"
OUT = ROOT / "artifacts/phase1_diagnosis/D/pair/evidence"
RESET_DIV, EPS_DIV = 47, 49  # check_capture.json: first reset-count difference / first a_eps or obs-noise difference on common envs

za = np.load(B / "arm_base/capture.npz")
zb = np.load(B / "arm_noise0/capture.npz")
clip = za["env_clip_global"]


def first_done(z):
    fd = z["first_done_active"]
    return np.array([int(np.flatnonzero(fd[:, n])[0]) if fd[:, n].any() else -1 for n in range(fd.shape[1])])


da, db = first_done(za), first_done(zb)
rows = []
for n in range(len(clip)):
    end = min(da[n], db[n])
    rows.append({"env": n, "motion_id": int(clip[n]), "done_base": int(da[n]), "done_noise0": int(db[n]), "both_end_before_rng_div": bool(max(da[n], db[n]) < EPS_DIV),
                 "common_steps": int(end + 1), "common_steps_before_div": int(min(end + 1, EPS_DIV))})
res = {
    "envs_fully_before_rng_divergence": int(sum(r["both_end_before_rng_div"] for r in rows)),
    "per_motion_fully_clean": {str(k): int(sum(r["both_end_before_rng_div"] for r in rows if r["motion_id"] == k)) for k in sorted(set(clip.tolist()))},
    "common_env_steps": int(sum(r["common_steps"] for r in rows)),
    "common_env_steps_before_divergence": int(sum(r["common_steps_before_div"] for r in rows)),
    "env23": rows[23],
    "first_done_step_min_any_arm": int(min(da.min(), db.min())),
}
res["frac_common_steps_clean"] = res["common_env_steps_before_divergence"] / res["common_env_steps"]
print(json.dumps(res, indent=1))
(OUT / "causal_window.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1) + "\n")
