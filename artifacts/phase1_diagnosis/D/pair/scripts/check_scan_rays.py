#!/usr/bin/env python3
"""Independent CPU ray check of the recorded noise-free tracker scan (B capture raw_tracker_height_scan).

Geometry: the dataset terrain primitives (<terrain>.geoms.yaml, tile-centre frame, axis-aligned boxes clipped to the tile) in a
MuJoCo C model, rays by mujoco.mj_ray (not mujoco_warp). Pose: the estimated pelvis pose rebuilt from the captured qpos history
(odometry delay interpolation over the 6-entry control-step history + drift), yaw-only alignment, 17 x 11 grid at 0.1 m,
origins 5 m above the estimated pelvis, straight down, max distance 10 m. Encoding: est_z - hit_z - 0.5, misses filled as in
observations.fill_scan_misses; the tracker block is rows 2:9 (y) x cols 4:13 (x), y-major.
"""
import json
import re
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path("/root/gpufree-data/ACP")
B = ROOT / "artifacts/phase1_diagnosis/B"
OUT = ROOT / "artifacts/phase1_diagnosis/D/pair/evidence"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
TILE = (29.0, 18.0)
NX, NY = 17, 11
RAY_OFFSET, MAX_DIST, OFFSET = 5.0, 10.0, 0.5
MISS_H = MAX_DIST - RAY_OFFSET - OFFSET
TYPES = {"box": (mujoco.mjtGeom.mjGEOM_BOX, 3), "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, 2), "capsule": (mujoco.mjtGeom.mjGEOM_CAPSULE, 2)}

xs = np.arange(-0.8, 0.8 + 0.05, 0.1, dtype=np.float32)
ys = np.arange(-0.5, 0.5 + 0.05, 0.1, dtype=np.float32)
gx, gy = np.meshgrid(xs, ys, indexing="xy")  # (NY, NX): y outer, x inner
OFFS = np.stack([gx.flatten(), gy.flatten()], -1).astype(np.float64)
assert OFFS.shape[0] == NX * NY


def terrain_model(terrain_id: int):
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    entry = next(t for t in meta["terrains"] if t["terrain_id"] == terrain_id) if "terrains" in meta else None
    if entry is None:
        txt = (DATA / "metadata.yaml").read_text()
        m = re.search(r"- terrain_id: %d\n  terrain_file: (.*)\n  terrain_geoms: (.*)\n" % terrain_id, txt)
        entry = {"terrain_geoms": m.group(2).strip()}
    entries = yaml.safe_load((DATA / entry["terrain_geoms"]).read_text())
    spec = mujoco.MjSpec()
    half = np.array(TILE) / 2
    n = 0
    for e in entries:
        kind = e["type"]
        mj_type, ns = TYPES[kind]
        pos = np.asarray(e["pos"], float)
        quat = np.asarray(e.get("quat", [1, 0, 0, 0]), float)
        quat /= np.linalg.norm(quat)
        size = np.asarray(e["size"], float)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        rot = rot.reshape(3, 3)
        if kind == "box" and np.allclose(rot, np.eye(3), atol=1e-6):
            lo, hi = pos[:2] - size[:2], pos[:2] + size[:2]
            if np.any(hi <= -half) or np.any(lo >= half):
                continue
            lo, hi = np.maximum(lo, -half), np.minimum(hi, half)
            pos[:2], size[:2] = (lo + hi) / 2, (hi - lo) / 2
        spec.worldbody.add_geom(type=mj_type, size=np.pad(size, (0, 3 - ns)).tolist(), pos=pos.tolist(), quat=quat.tolist(), group=0)
        n += 1
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, n


def cast(m, d, origins):
    geomid = np.zeros(1, np.int32)
    out = np.empty(len(origins))
    vec = np.array([0.0, 0.0, -1.0])
    grp = np.array([1, 0, 0, 0, 0, 0], np.uint8)
    for i, p in enumerate(origins):
        dist = mujoco.mj_ray(m, d, p, vec, grp, 1, -1, geomid)
        out[i] = dist if (dist >= 0 and dist <= MAX_DIST) else -1.0
    return out


def fill_misses(h, miss):
    h = h.copy()
    pad_v = np.pad(~miss, 1).astype(float)
    pad_one = np.pad(np.ones_like(miss, float), 1)
    pad_h = np.pad(np.where(miss, 1e6, h), 1, constant_values=1e6)
    out = h.copy()
    for i in range(NY):
        for j in range(NX):
            if not miss[i, j]:
                continue
            nb = pad_one[i:i + 3, j:j + 3].sum() - 1
            vn = pad_v[i:i + 3, j:j + 3].sum() - (0 if miss[i, j] else 1)
            if vn >= 0.75 * nb:
                out[i, j] = pad_h[i:i + 3, j:j + 3].min()
            else:
                out[i, j] = MISS_H
    return out


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def est_pose(z, t, n):
    qp = z["qpos"]
    hist = np.stack([qp[t - 1 - k, n, :7] if t - 1 - k >= 0 else z["init_qpos"][n, :7] for k in range(6)])
    delay = z["odo_delay"][t - 1, n] if t > 0 else z["init_odo_delay"][n]
    drift = z["odo_drift"][t - 1, n] if t > 0 else z["init_odo_drift"][n]
    lag = min(max(delay / 0.02, 0.0), 5.0)
    lo = int(np.floor(lag)); hi = min(lo + 1, 5); fr = lag - lo
    pos = (1 - fr) * hist[lo, :3] + fr * hist[hi, :3] + drift
    q0, q1 = hist[lo, 3:], hist[hi, 3:]
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - fr) * q0 + fr * q1
    return pos.astype(np.float64), q / np.linalg.norm(q)


def main():
    meta_ds = yaml.safe_load((DATA / "metadata.yaml").read_text())
    motions = meta_ds["motion_files"]
    rng = np.random.default_rng(0)
    res = {}
    for arm in ("base", "noise0"):
        z = np.load(B / f"arm_{arm}/capture.npz")
        act, fd = z["active"], z["first_done_active"]
        T, N = act.shape
        clip = z["env_clip_global"]
        models = {}
        org_check = []
        errs, per_clip, examples, stats = [], {}, [], {}
        for n in range(N):
            k = int(clip[n])
            tid = int(motions[k]["terrain_id"])
            if tid not in models:
                models[tid] = terrain_model(tid)
            m, d, ngeom = models[tid]
            done = np.flatnonzero(fd[:, n])
            end = done[0] if len(done) else T - 1
            steps = np.flatnonzero(act[: end + 1, n])
            steps = steps[steps >= 1]
            pick = np.unique(np.concatenate([steps[:3], steps[-3:], rng.choice(steps, size=min(12, len(steps)), replace=False)]))
            origin = z["origin0"][pick[0], n].astype(np.float64)
            org_check.append(float(np.abs(z["origin0"][steps, n] - origin).max()))
            for t in pick:
                pos, q = est_pose(z, t, n)
                rec = z["raw_tracker_height_scan"][t, n].astype(np.float64)

                def scan(pos, yaw, offs=OFFS):
                    c, s = np.cos(yaw), np.sin(yaw)
                    R = np.array([[c, -s], [s, c]])
                    o = np.zeros((NX * NY, 3))
                    o[:, :2] = pos[:2] + offs @ R.T - origin[:2]
                    o[:, 2] = pos[2] + RAY_OFFSET - origin[2]
                    dist = cast(m, d, o)
                    miss = (dist < 0).reshape(NY, NX)
                    hit_z = o[:, 2] - np.clip(dist, 0, None)
                    h = (pos[2] - origin[2]) - hit_z - OFFSET
                    return fill_misses(h.reshape(NY, NX), miss), miss

                h, miss = scan(pos, yaw_of(q))
                trk = h[2:9, 4:13].flatten()
                e = np.abs(trk - rec)
                rng_rec = float(rec.max() - rec.min())
                stats.setdefault("rec_range", []).append(rng_rec)
                stats.setdefault("miss_cells_block", []).append(int(miss[2:9, 4:13].sum()))
                if rng_rec > 0.05:  # negative controls only where the scan has structure
                    hm, _ = scan(pos, yaw_of(q), OFFS * np.array([-1.0, 1.0]))
                    stats.setdefault("neg_mirror_x", []).append(float(np.abs(hm[2:9, 4:13].flatten() - rec).max()))
                    stats.setdefault("neg_x_major_order", []).append(float(np.abs(h[2:9, 4:13].flatten(order="F") - rec).max()))
                    qt = z["qpos"][t - 1, n, 3:7].astype(np.float64)
                    ht, _ = scan(z["qpos"][t - 1, n, :3].astype(np.float64), yaw_of(qt))
                    # true pose: encode with the estimated z so only the ray xy / yaw change
                    stats.setdefault("neg_true_pose_xy_yaw", []).append(float(np.abs(ht[2:9, 4:13].flatten() + (pos[2] - z["qpos"][t - 1, n, 2]) - rec).max()))
                    stats.setdefault("pos_structured", []).append(float(e.max()))
                errs.append(e.max())
                per_clip.setdefault(k, []).append(e.max())
                if len(examples) < 6 and e.max() > 0.02:
                    examples.append({"env": int(n), "step": int(t), "clip": k, "max_abs": float(e.max()), "n_bad_cells": int((e > 0.02).sum()), "misses_in_block": int(miss[2:9, 4:13].sum())})
        errs = np.array(errs)
        res[arm] = {
            "frames_checked": int(errs.size), "cells_per_frame": 63,
            "max_abs_m": float(errs.max()), "p50_frame_max_m": float(np.median(errs)), "p95_frame_max_m": float(np.quantile(errs, 0.95)),
            "frac_frames_max_below_1mm": float((errs < 1e-3).mean()), "frac_frames_max_below_1cm": float((errs < 1e-2).mean()),
            "per_clip_frame_max_p50_max": {str(k): [float(np.median(v)), float(np.max(v))] for k, v in per_clip.items()},
            "origin0_constant_within_episode_max": float(max(org_check)),
            "examples_gt_2cm": examples,
            "terrain_geoms": {str(t): v[2] for t, v in models.items()},
            "recorded_block_range_m_p50_max": [float(np.median(stats["rec_range"])), float(np.max(stats["rec_range"]))],
            "frames_with_structure_gt5cm": len(stats.get("pos_structured", [])),
            "miss_cells_in_block_total": int(np.sum(stats["miss_cells_block"])),
            "structured_frames_err_max": float(np.max(stats["pos_structured"])) if stats.get("pos_structured") else None,
            "neg_controls_median_of_frame_max_m": {k: float(np.median(stats[k])) for k in ("neg_mirror_x", "neg_x_major_order", "neg_true_pose_xy_yaw") if stats.get(k)},
            "neg_controls_frac_frames_gt1cm": {k: float((np.array(stats[k]) > 0.01).mean()) for k in ("neg_mirror_x", "neg_x_major_order", "neg_true_pose_xy_yaw") if stats.get(k)},
        }
        print(arm, json.dumps(res[arm], indent=1), flush=True)
    (OUT / "check_scan_rays.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
