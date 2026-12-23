#!/usr/bin/env python3
"""CPU paired trajectory analysis for Phase-1 diagnosis arms base and noise0.

Reads B capture.npz only after both arms are complete. Aligns by motion_id and
episode ordinal. Does not assume seed pairing succeeded. Does not recompute
official scores or RNG pairing. Writes only under artifacts/phase1_diagnosis/C/paired/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "disable")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/phase1_diagnosis/C/paired"
B_DIR = ROOT / "artifacts/phase1_diagnosis/B"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
PAIRINGS = ROOT / "artifacts/phase1/eval/pairings_863.json"
STATE = ROOT / "PROJECT_STATE.json"

ARMS = ("base", "noise0")
MOTION_IDS = (67, 208, 418, 636, 829, 831)
CAUSAL_MOTIONS = (829, 831, 208, 67)
EPISODES = 8
N_ENV = 48
FPS = 50.0
DEV_M = 0.10
DEV_RUN = 3
LIFT_M = 0.05
FOOT_L = 3
FOOT_R = 4
PELVIS = 2
CONTACT_LINKS = (
    "left_knee_link",
    "right_knee_link",
    "pelvis",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
CONTACT_BODIES = (
    "left_knee",
    "right_knee",
    "pelvis",
    "left_foot",
    "right_foot",
    "left_elbow",
    "right_elbow",
    "left_hand",
    "right_hand",
)

REQUIRED_STATIC = (
    "env_clip_global",
    "init_qpos",
    "init_qvel",
    "init_obs_policy",
    "init_motion_id",
    "init_frame",
    "init_frame_local",
    "init_origin",
    "init_ref_link_pos",
    "init_meas_link_pos",
    "init_ref_flag",
    "init_meas_flag",
    "init_target_b_pos",
    "init_target_b_valid",
    "init_target_w_pos",
    "init_target_exists",
    "init_next_onset_frame",
)
REQUIRED_STEP = (
    "active",
    "a_pre",
    "a_eps",
    "a_applied",
    "qpos",
    "qvel",
    "obs_policy",
    "f0",
    "origin0",
    "f1",
    "origin1",
    "frame_local1",
    "motion_id",
    "ref_link_pos",
    "meas_link_pos",
    "ref_flag",
    "meas_flag",
    "pelvis_err",
    "link_err9",
    "target_b_pos",
    "target_b_valid",
    "target_w_pos",
    "target_exists",
    "next_onset_frame",
    "joint_pos_target",
    "processed_action",
    "ctrl",
    "term_flags",
    "dones",
    "first_done_active",
    "raw_contact_targets",
    "noise_contact_targets",
    "raw_tracker_height_scan",
    "cp_found",
    "cp_pos",
    "cp_force",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not math.isfinite(v) else v
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(jsonable(payload), ensure_ascii=False, indent=1) + "\n")


def gate_state() -> dict:
    st = json.loads(STATE.read_text())
    status = st.get("status")
    if status in ("PAUSING", "PAUSED_QUOTA", "PAUSED_USER") or st.get("pause_reason") in (
        "PAUSED_QUOTA",
        "PAUSED_USER",
    ):
        raise SystemExit(f"paused: status={status!r} pause_reason={st.get('pause_reason')!r}")
    if st.get("quota_exhausted_agent"):
        raise SystemExit(f"quota exhausted: {st.get('quota_exhausted_agent')}")
    return {
        "status": status,
        "phase": st.get("phase"),
        "diagnosis_gpu_s": st.get("diagnosis_gpu_s"),
        "diagnosis_gpu_limit_s": st.get("diagnosis_gpu_limit_s"),
        "quota_exhausted_agent": st.get("quota_exhausted_agent"),
    }


def disk_free_gib() -> float:
    st = os.statvfs(str(ROOT))
    return st.f_bavail * st.f_frsize / (1024**3)


def arm_paths(arm: str, b_dir: Path) -> dict[str, Path]:
    d = b_dir / f"arm_{arm}"
    return {
        "dir": d,
        "npz": d / "capture.npz",
        "meta": d / "capture_meta.json",
        "run_meta": d / "run_meta.json",
        "eval": d / "robust_eval.json",
    }


def check_arm_ready(arm: str, b_dir: Path) -> dict:
    """Completeness gate. Does not load capture arrays."""
    p = arm_paths(arm, b_dir)
    info = {
        "arm": arm,
        "dir_exists": p["dir"].is_dir(),
        "npz_exists": p["npz"].is_file(),
        "meta_exists": p["meta"].is_file(),
        "run_meta_exists": p["run_meta"].is_file(),
        "eval_exists": p["eval"].is_file(),
        "ready": False,
        "reasons": [],
    }
    if not info["dir_exists"]:
        info["reasons"].append("arm directory missing")
        return info
    if not info["npz_exists"]:
        info["reasons"].append("capture.npz missing")
    if not info["meta_exists"]:
        info["reasons"].append("capture_meta.json missing")
    if not info["eval_exists"]:
        info["reasons"].append("robust_eval.json missing")
    if info["run_meta_exists"]:
        run_meta = json.loads(p["run_meta"].read_text())
        info["run_status"] = run_meta.get("status")
        if run_meta.get("status") in (None, "starting", "running"):
            info["reasons"].append(f"run_meta status={run_meta.get('status')!r}")
    else:
        info["reasons"].append("run_meta.json missing")
    if not info["npz_exists"] or not info["meta_exists"]:
        return info
    meta = json.loads(p["meta"].read_text())
    info["steps_used"] = meta.get("steps_used")
    info["npz_bytes_meta"] = meta.get("npz_bytes")
    info["npz_sha256_meta"] = meta.get("npz_sha256")
    info["meta_errors"] = meta.get("errors") or []
    size = p["npz"].stat().st_size
    info["npz_bytes_disk"] = size
    if not isinstance(meta.get("steps_used"), int) or meta["steps_used"] <= 0:
        info["reasons"].append("steps_used missing or not positive")
    if meta.get("npz_bytes") != size:
        info["reasons"].append(f"npz size mismatch disk={size} meta={meta.get('npz_bytes')}")
    shapes = meta.get("array_shapes") or {}
    missing = [k for k in REQUIRED_STATIC + REQUIRED_STEP if k not in shapes]
    info["missing_required_keys"] = missing
    if missing:
        info["reasons"].append("required keys absent from capture_meta.array_shapes")
    if meta.get("npz_sha256"):
        digest = sha256_file(p["npz"])
        info["npz_sha256_disk"] = digest
        if digest != meta["npz_sha256"]:
            info["reasons"].append("npz sha256 mismatch")
    else:
        info["reasons"].append("npz_sha256 missing")
    if info["meta_errors"]:
        info["reasons"].append(f"capture errors={len(info['meta_errors'])}")
    info["ready"] = not info["reasons"]
    return info


def check_ready(b_dir: Path) -> dict:
    arms = {arm: check_arm_ready(arm, b_dir) for arm in ARMS}
    return {
        "ready": all(v["ready"] for v in arms.values()),
        "arms": arms,
        "note": "capture arrays are not loaded until both arms are complete",
    }


def load_arm(arm: str, b_dir: Path) -> dict:
    p = arm_paths(arm, b_dir)
    meta = json.loads(p["meta"].read_text())
    with np.load(p["npz"], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    missing = [k for k in REQUIRED_STATIC + REQUIRED_STEP if k not in arrays]
    return {"arm": arm, "meta": meta, "arrays": arrays, "missing": missing, "paths": {k: str(v) for k, v in p.items()}}


def clip_table() -> dict[int, dict]:
    payload = json.loads(PAIRINGS.read_text())
    out = {}
    for row in payload["clips"]:
        mid = int(row["motion_id"])
        if mid in MOTION_IDS:
            out[mid] = row
    if set(out) != set(MOTION_IDS):
        raise SystemExit(f"pairings missing locked motions: {sorted(set(MOTION_IDS) - set(out))}")
    return out


def load_boxes(rel: str) -> list[dict]:
    entries = yaml.safe_load((DATA / rel).read_text()) or []
    boxes = []
    for entry in entries:
        if entry.get("type") != "box":
            continue
        size = [float(v) for v in entry["size"]]
        pos = [float(v) for v in entry["pos"]]
        quat = [float(v) for v in entry.get("quat", [1.0, 0.0, 0.0, 0.0])]
        top = pos[2] + size[2]
        boxes.append({"pos": pos, "size": size, "quat": quat, "top": top, "obstacle": top > 0.05})
    return boxes


def yaw_of_quat(quat) -> float:
    w, x, y, z = [float(v) for v in quat]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def point_in_box_xy(xy, box, margin=0.04) -> bool:
    yaw = yaw_of_quat(box["quat"])
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx = float(xy[0]) - box["pos"][0]
    dy = float(xy[1]) - box["pos"][1]
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= box["size"][0] + margin and abs(ly) <= box["size"][1] + margin


def terrain_under(xy, boxes: list[dict], z: float | None = None) -> dict:
    hits = [b for b in boxes if point_in_box_xy(xy, b)]
    if not hits:
        return {"hit": False, "top": None, "obstacle": False, "missing_terrain_hit": True}
    # Overlapping ground and obstacle boxes share XY. Pick the box whose vertical span contains z.
    chosen = None
    if z is not None:
        containing = []
        for b in hits:
            bottom = b["pos"][2] - b["size"][2]
            if bottom - 0.04 <= float(z) <= b["top"] + 0.04:
                containing.append(b)
        if containing:
            chosen = max(containing, key=lambda b: b["top"] if b["obstacle"] and float(z) > 0.05 else -b["top"])
    if chosen is None:
        chosen = min(hits, key=lambda b: abs(b["top"] - (0.0 if z is None else float(z))))
    return {
        "hit": True,
        "top": float(chosen["top"]),
        "obstacle": bool(chosen["obstacle"] and (z is None or float(z) > 0.05)),
        "missing_terrain_hit": False,
    }


def first_run(mask: np.ndarray, run: int) -> int | None:
    count = 0
    for i, flag in enumerate(mask):
        count = count + 1 if bool(flag) else 0
        if count >= run:
            return i - run + 1
    return None


def first_true(mask: np.ndarray) -> int | None:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def env_episode_map(arrays: dict) -> list[dict]:
    motion = np.asarray(arrays["init_motion_id"]).astype(np.int64)
    rows = []
    for mid in sorted(set(int(x) for x in motion.tolist())):
        envs = [int(i) for i in np.flatnonzero(motion == mid)]
        for ep, env in enumerate(envs):
            rows.append({"env": env, "motion_id": int(mid), "episode": ep})
    return rows


def link_errors(ref: np.ndarray, meas: np.ndarray) -> dict[str, np.ndarray]:
    delta = meas - ref
    return {
        "d": delta,
        "xyz3": np.linalg.norm(delta, axis=-1),
        "xy": np.linalg.norm(delta[..., :2], axis=-1),
        "z": delta[..., 2],
    }


def obs_term_slice(meta: dict, name: str) -> tuple[int, int, int] | None:
    layout = ((meta.get("observations") or {}).get("layout")) or []
    for row in layout:
        if row.get("term") == name:
            start = int(row["start"])
            stop = int(row["stop"])
            feat = int(row["feature_dim"])
            hist = int(row.get("history_length") or 0)
            newest_start = stop - feat if hist > 0 else start
            return newest_start, stop, feat
    return None


def series_for_env(arm: dict, env: int, boxes: list[dict]) -> dict:
    a = arm["arrays"]
    missing = set(arm["missing"])
    T = int(a["active"].shape[0]) if "active" in a else 0
    active = np.asarray(a["active"][:, env]).astype(bool) if "active" in a else np.zeros(T, dtype=bool)
    # Valid post-step frames: action taken while the cohort env was still active.
    # Include the terminating step; qpos is pre-reset. Drop later reset-along frames.
    valid_steps = np.flatnonzero(active)
    n_post = int(valid_steps[-1] + 1) if len(valid_steps) else 0
    if n_post and not bool(active[:n_post].all()):
        # active should stay true until first completion; if holes exist, cut at first hole
        hole = first_true(~active[:n_post])
        if hole is not None:
            n_post = hole
    frames = 1 + n_post  # init + post steps

    def take_init(name, shape_tail):
        if name not in a:
            return None
        return np.asarray(a[name][env])

    init_ref = take_init("init_ref_link_pos", (9, 3))
    init_meas = take_init("init_meas_link_pos", (9, 3))
    origin = np.asarray(a["init_origin"][env], dtype=np.float64) if "init_origin" in a else None

    ref = np.full((frames, 9, 3), np.nan)
    meas = np.full((frames, 9, 3), np.nan)
    ref_flag = np.full((frames, 9), np.nan)
    meas_flag = np.full((frames, 9), np.nan)
    if init_ref is not None:
        ref[0] = init_ref
    if init_meas is not None:
        meas[0] = init_meas
    if "init_ref_flag" in a:
        ref_flag[0] = np.asarray(a["init_ref_flag"][env]).astype(np.float64)
    if "init_meas_flag" in a:
        meas_flag[0] = np.asarray(a["init_meas_flag"][env]).astype(np.float64)
    if n_post and "ref_link_pos" in a:
        ref[1:] = a["ref_link_pos"][:n_post, env]
    if n_post and "meas_link_pos" in a:
        meas[1:] = a["meas_link_pos"][:n_post, env]
    if n_post and "ref_flag" in a:
        ref_flag[1:] = np.asarray(a["ref_flag"][:n_post, env]).astype(np.float64)
    if n_post and "meas_flag" in a:
        meas_flag[1:] = np.asarray(a["meas_flag"][:n_post, env]).astype(np.float64)

    err = link_errors(ref, meas)
    over = (err["xyz3"][:, FOOT_L] > DEV_M) | (err["xyz3"][:, FOOT_R] > DEV_M) | (err["xyz3"][:, PELVIS] > DEV_M)
    first_dev = first_run(over, DEV_RUN)
    init_over = bool(over[0]) if frames else False

    # lift from ankle z, using init as baseline
    def lift_stats(link_i: int) -> dict:
        z_ref = ref[:, link_i, 2]
        z_meas = meas[:, link_i, 2]
        ref_rise = first_true(z_ref >= (z_ref[0] + LIFT_M)) if np.isfinite(z_ref[0]) else None
        meas_rise = first_true(z_meas >= (z_meas[0] + LIFT_M)) if np.isfinite(z_meas[0]) else None
        ref_off = None
        meas_off = None
        if frames > 1 and np.isfinite(ref_flag[0, link_i]):
            prev = ref_flag[:, link_i] > 0.5
            off = (~prev[1:]) & prev[:-1]
            ref_off = int(np.flatnonzero(off)[0] + 1) if off.any() else None
        if frames > 1 and np.isfinite(meas_flag[0, link_i]):
            prev = meas_flag[:, link_i] > 0.5
            off = (~prev[1:]) & prev[:-1]
            meas_off = int(np.flatnonzero(off)[0] + 1) if off.any() else None
        return {
            "ref_contact_off_frame": ref_off,
            "meas_contact_off_frame": meas_off,
            "ref_rise_5cm_frame": ref_rise,
            "meas_rise_5cm_frame": meas_rise,
            "ref_peak_z": float(np.nanmax(z_ref)) if np.isfinite(z_ref).any() else None,
            "meas_peak_z": float(np.nanmax(z_meas)) if np.isfinite(z_meas).any() else None,
            "ref_peak_frame": int(np.nanargmax(z_ref)) if np.isfinite(z_ref).any() else None,
            "meas_peak_frame": int(np.nanargmax(z_meas)) if np.isfinite(z_meas).any() else None,
        }

    # obstacle contact on post-step frames, terrain frame = world - origin
    obst = {"left": None, "right": None}
    terrain_rows = []
    if origin is not None and n_post and "cp_found" in a and "cp_pos" in a:
        for t in range(n_post):
            frame = t + 1
            for side, li in (("left", FOOT_L), ("right", FOOT_R)):
                found = float(a["cp_found"][t, env, li]) > 0.5
                pos_w = np.asarray(a["cp_pos"][t, env, li], dtype=np.float64)
                pos = pos_w - origin
                terr = terrain_under(pos[:2], boxes, float(pos[2])) if found else {"hit": False, "top": None, "obstacle": False}
                ankle = meas[frame, li] - origin
                ankle_terr = terrain_under(ankle[:2], boxes, float(ankle[2]))
                hit_obst = bool(found and terr.get("obstacle") and pos[2] > 0.05)
                if hit_obst and obst[side] is None:
                    obst[side] = frame
                if t == 0 or hit_obst or frame == first_dev:
                    terrain_rows.append(
                        {
                            "frame": frame,
                            "side": side,
                            "cp_found": found,
                            "cp_terrain": pos.tolist() if found else None,
                            "terrain_top": terr.get("top"),
                            "obstacle_contact": hit_obst,
                            "ankle_terrain_top": ankle_terr.get("top"),
                            "ankle_over_obstacle": bool(ankle_terr.get("obstacle")),
                        }
                    )

    # termination on last valid post step
    term = {"frame": None, "names": [], "missing": "term_flags" not in a}
    term_names = ((arm["meta"].get("contact") or {}).get("termination_terms")) or []
    if n_post and "term_flags" in a:
        flags = np.asarray(a["term_flags"][n_post - 1, env]).astype(bool)
        names = [term_names[i] if i < len(term_names) else f"term_{i}" for i, f in enumerate(flags) if f]
        term = {
            "frame": n_post,  # post-step frame index in init+post numbering
            "control_step": n_post - 1,
            "names": names,
            "dones": bool(a["dones"][n_post - 1, env]) if "dones" in a else None,
            "first_done_active": bool(a["first_done_active"][n_post - 1, env]) if "first_done_active" in a else None,
            "missing": False,
        }

    # joint response on valid post steps
    joint = {"missing": True}
    if n_post and "qpos" in a and "joint_pos_target" in a:
        q = np.asarray(a["qpos"][:n_post, env, 7:], dtype=np.float64)
        tgt = np.asarray(a["joint_pos_target"][:n_post, env], dtype=np.float64)
        n = min(q.shape[1], tgt.shape[1])
        err_j = tgt[:, :n] - q[:, :n]
        joint = {
            "missing": False,
            "rmse": float(np.sqrt(np.mean(err_j**2))),
            "max_abs": float(np.max(np.abs(err_j))),
            "per_step_rmse": np.sqrt(np.mean(err_j**2, axis=1)),
        }

    # received targets: newest contact_targets slot vs raw/noise, pre-action
    recv = {"missing": True}
    sl = obs_term_slice(arm["meta"], "contact_targets")
    if n_post and sl and "obs_policy" in a and "raw_contact_targets" in a and "noise_contact_targets" in a:
        ns, ne, feat = sl
        received = np.asarray(a["obs_policy"][:n_post, env, ns:ne], dtype=np.float64)
        raw = np.asarray(a["raw_contact_targets"][:n_post, env], dtype=np.float64)
        noise = np.asarray(a["noise_contact_targets"][:n_post, env], dtype=np.float64)
        recv = {
            "missing": False,
            "feature_dim": feat,
            "received_l2_mean": float(np.mean(np.linalg.norm(received.reshape(n_post, -1), axis=1))),
            "raw_l2_mean": float(np.mean(np.linalg.norm(raw.reshape(n_post, -1), axis=1))),
            "noise_abs_mean": float(np.mean(np.abs(noise))),
            "noise_abs_max": float(np.max(np.abs(noise))),
            "received": received,
            "raw": raw,
            "noise": noise,
        }

    scan = {"missing": "raw_tracker_height_scan" not in a}
    if n_post and "raw_tracker_height_scan" in a:
        sc = np.asarray(a["raw_tracker_height_scan"][:n_post, env], dtype=np.float64)
        scan = {
            "missing": False,
            "dim": int(sc.shape[-1]),
            "mean": float(np.mean(sc)),
            "min": float(np.min(sc)),
            "max": float(np.max(sc)),
        }

    return {
        "env": env,
        "n_post": n_post,
        "frames": frames,
        "origin": None if origin is None else origin.tolist(),
        "ref": ref,
        "meas": meas,
        "ref_flag": ref_flag,
        "meas_flag": meas_flag,
        "err": err,
        "over": over,
        "first_dev": first_dev,
        "init_over_10cm": init_over,
        "init_left_3d": float(err["xyz3"][0, FOOT_L]),
        "init_right_3d": float(err["xyz3"][0, FOOT_R]),
        "init_pelvis_3d": float(err["xyz3"][0, PELVIS]),
        "lift_left": lift_stats(FOOT_L),
        "lift_right": lift_stats(FOOT_R),
        "obstacle_contact_frame": obst,
        "terrain_samples": terrain_rows,
        "term": term,
        "joint": joint,
        "recv": recv,
        "scan": scan,
        "max_left_3d": float(np.nanmax(err["xyz3"][:, FOOT_L])),
        "max_right_3d": float(np.nanmax(err["xyz3"][:, FOOT_R])),
        "max_pelvis_3d": float(np.nanmax(err["xyz3"][:, PELVIS])),
        "missing_fields": sorted(missing),
    }


def window_stats(series: dict, n_frames: int) -> dict:
    """Deviation and max error on frames [0, n_frames). Unobserved crossing is censored."""
    n = int(max(0, min(n_frames, series["frames"])))
    if n <= 0:
        return {
            "n_frames": 0,
            "first_dev": None,
            "censored": True,
            "censor_frame": None,
            "max_left_3d": None,
            "max_right_3d": None,
            "max_pelvis_3d": None,
            "max_foot_3d": None,
        }
    over = np.asarray(series["over"][:n], dtype=bool)
    first_dev = first_run(over, DEV_RUN)
    err = series["err"]["xyz3"][:n]
    max_left = float(np.nanmax(err[:, FOOT_L]))
    max_right = float(np.nanmax(err[:, FOOT_R]))
    max_pelvis = float(np.nanmax(err[:, PELVIS]))
    return {
        "n_frames": n,
        "first_dev": first_dev,
        "censored": first_dev is None,
        "censor_frame": None if first_dev is not None else n - 1,
        "max_left_3d": max_left,
        "max_right_3d": max_right,
        "max_pelvis_3d": max_pelvis,
        "max_foot_3d": max(max_left, max_right),
    }


def contact_prf(ref_flag: np.ndarray, meas_flag: np.ndarray, *, init_meas_available: bool) -> list[dict]:
    """Contact PRF on the supplied window.

    The initial frame is dropped when measured init contact is absent.
    Reference positives with no predicted contact: precision undefined, F1 = 0.
    No reference positive: keep FP and do not score precision/recall/F1.
    """
    ref_flag = np.asarray(ref_flag)
    meas_flag = np.asarray(meas_flag)
    if ref_flag.shape[0] and not init_meas_available:
        ref_flag = ref_flag[1:]
        meas_flag = meas_flag[1:]
    rows = []
    for i, body in enumerate(CONTACT_BODIES):
        if ref_flag.shape[0] == 0:
            ref = np.zeros(0, dtype=bool)
            meas = np.zeros(0, dtype=bool)
        else:
            ok = np.isfinite(ref_flag[:, i]) & np.isfinite(meas_flag[:, i])
            ref = ref_flag[ok, i] > 0.5
            meas = meas_flag[ok, i] > 0.5
        pos = int(ref.sum())
        pred = int(meas.sum())
        tp = int(np.sum(meas & ref))
        fp = int(np.sum(meas & ~ref))
        fn = int(np.sum(~meas & ref))
        tn = int(np.sum(~meas & ~ref))
        if pos == 0:
            rows.append(
                {
                    "body": body,
                    "link": CONTACT_LINKS[i],
                    "positives": 0,
                    "predicted": pred,
                    "no_positive": True,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "note": "reference has no positive contact; FP retained; precision/recall/F1 not scored",
                }
            )
            continue
        precision = (tp / (tp + fp)) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if pred == 0:
            f1 = 0.0
        elif precision is None or (precision + recall) == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        rows.append(
            {
                "body": body,
                "link": CONTACT_LINKS[i],
                "positives": pos,
                "predicted": pred,
                "no_positive": False,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "note": "predictions empty; precision undefined; F1=0" if pred == 0 else "",
            }
        )
    return rows


def pair_label(base_w: dict, noise_w: dict) -> str:
    """Compare noise0 with base on the common window only.

    A missing crossing is censored. Early end without a crossing is not better.
    """
    if base_w["censored"] or noise_w["censored"]:
        if base_w["censored"] and noise_w["censored"]:
            # Same observation window, neither crossed: compare max error only.
            b = base_w["max_foot_3d"]
            n = noise_w["max_foot_3d"]
            if b is None or n is None:
                return "censored"
            if n < b - 0.01:
                return "improve"
            if n > b + 0.01:
                return "degrade"
            return "unchanged"
        return "censored"
    if int(noise_w["first_dev"]) > int(base_w["first_dev"]):
        return "improve"
    if int(noise_w["first_dev"]) < int(base_w["first_dev"]):
        return "degrade"
    b = base_w["max_foot_3d"]
    n = noise_w["max_foot_3d"]
    if n < b - 0.01:
        return "improve"
    if n > b + 0.01:
        return "degrade"
    return "unchanged"


def causal_events(series: dict, arm_arrays: dict, env: int) -> dict:
    """First frame of each event on the init+post timeline. Pre-action events use control step t -> frame t+1."""
    frames = series["frames"]
    n_post = series["n_post"]
    err = series["err"]
    events = {}
    events["init_any_3d_gt_10cm"] = 0 if series["init_over_10cm"] else None
    events["first_single_frame_gt_10cm"] = first_true(series["over"])
    events["first_deviation_3frame"] = series["first_dev"]
    events["ref_right_lift_5cm"] = series["lift_right"]["ref_rise_5cm_frame"]
    events["meas_right_lift_5cm"] = series["lift_right"]["meas_rise_5cm_frame"]
    events["ref_left_lift_5cm"] = series["lift_left"]["ref_rise_5cm_frame"]
    events["meas_left_lift_5cm"] = series["lift_left"]["meas_rise_5cm_frame"]
    events["ref_right_contact_off"] = series["lift_right"]["ref_contact_off_frame"]
    events["meas_right_contact_off"] = series["lift_right"]["meas_contact_off_frame"]
    events["obstacle_contact_right"] = series["obstacle_contact_frame"]["right"]
    events["obstacle_contact_left"] = series["obstacle_contact_frame"]["left"]
    # contact mismatch on post frames, mapped to frame=t+1; init is frame 0
    mism = np.zeros(frames, dtype=bool)
    if frames:
        mism[:] = np.any((series["ref_flag"] > 0.5) != (series["meas_flag"] > 0.5), axis=1)
        mism &= np.isfinite(series["ref_flag"]).all(axis=1)
        # Init measured flags are all zero in this capture, so frame 0 is not a measured contact.
        if not np.any(series["meas_flag"][0] > 0.5):
            mism[0] = False
    events["first_contact_mismatch"] = first_true(mism)
    # received target noise / joint tracking, pre-action step t affects post frame t+1
    if not series["recv"]["missing"] and n_post:
        noise_mag = np.max(np.abs(series["recv"]["noise"]), axis=1)
        hit = first_true(noise_mag > 1e-6)
        events["first_received_target_noise"] = None if hit is None else hit + 1
    else:
        events["first_received_target_noise"] = None
        events["received_target_missing"] = True
    if not series["joint"]["missing"] and n_post:
        hit = first_true(series["joint"]["per_step_rmse"] > 0.15)
        events["first_joint_rmse_gt_0p15"] = None if hit is None else hit + 1
    else:
        events["first_joint_rmse_gt_0p15"] = None
        events["joint_missing"] = True
    events["termination_frame"] = series["term"].get("frame")
    # order among events that occurred at or before first deviation, else all observed
    limit = series["first_dev"] if series["first_dev"] is not None else frames - 1
    ordered = []
    for name, fr in events.items():
        if name.endswith("_missing") or fr is None:
            continue
        if int(fr) <= int(limit):
            ordered.append((int(fr), name))
    ordered.sort()
    events["order_until_first_deviation"] = [{"frame": fr, "event": name} for fr, name in ordered]
    return events


def write_frame_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def fmt(v):
    if v is None:
        return "MISSING"
    if isinstance(v, float) and not math.isfinite(v):
        return "MISSING"
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return "MISSING" if not math.isfinite(fv) else f"{fv:.6g}"
    if isinstance(v, (np.integer,)):
        return str(int(v))
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    return v


def analyze(b_dir: Path, out: Path) -> dict:
    gate = gate_state()
    free = disk_free_gib()
    if free < 5.0:
        raise SystemExit(f"disk free {free:.2f} GiB < 5 GiB")
    ready = check_ready(b_dir)
    write_json(out / "ready_check.json", ready)
    if not ready["ready"]:
        raise SystemExit("captures incomplete; refusing to read capture.npz arrays")

    clips = clip_table()
    boxes = {mid: load_boxes(clips[mid]["terrain_geoms"]) for mid in MOTION_IDS}
    arms = {arm: load_arm(arm, b_dir) for arm in ARMS}
    maps = {arm: env_episode_map(arms[arm]["arrays"]) for arm in ARMS}

    # index (motion, episode) -> env; pairing is by this key, not by seed
    index = {arm: {(r["motion_id"], r["episode"]): r["env"] for r in maps[arm]} for arm in ARMS}
    missing_pairs = []
    for mid in MOTION_IDS:
        for ep in range(EPISODES):
            if (mid, ep) not in index["base"] or (mid, ep) not in index["noise0"]:
                missing_pairs.append({"motion_id": mid, "episode": ep})

    series = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for row in maps[arm]:
            mid = row["motion_id"]
            if mid not in boxes:
                continue
            series[arm][(mid, row["episode"])] = series_for_env(arms[arm], row["env"], boxes[mid])
            series[arm][(mid, row["episode"])]["env"] = row["env"]
            series[arm][(mid, row["episode"])]["motion_id"] = mid
            series[arm][(mid, row["episode"])]["episode"] = row["episode"]

    frame_fields = [
        "arm",
        "motion_id",
        "episode",
        "env",
        "frame",
        "control_step",
        "sample_kind",
        "ref_frame_local",
        "common_valid",
        "pre_obs_available",
        "post_state_available",
        "ref_pelvis_x",
        "ref_pelvis_y",
        "ref_pelvis_z",
        "meas_pelvis_x",
        "meas_pelvis_y",
        "meas_pelvis_z",
        "ref_left_x",
        "ref_left_y",
        "ref_left_z",
        "meas_left_x",
        "meas_left_y",
        "meas_left_z",
        "ref_right_x",
        "ref_right_y",
        "ref_right_z",
        "meas_right_x",
        "meas_right_y",
        "meas_right_z",
        "pelvis_3d",
        "left_3d",
        "right_3d",
        "pelvis_xy",
        "left_xy",
        "right_xy",
        "pelvis_dz",
        "left_dz",
        "right_dz",
        "over_10cm",
        "ref_flag_left",
        "ref_flag_right",
        "meas_flag_left",
        "meas_flag_right",
        "target_b_valid_left",
        "target_b_valid_right",
        "target_exists_left",
        "target_exists_right",
        "next_onset_left",
        "next_onset_right",
        "recv_contact_noise_abs_max",
        "joint_rmse",
        "a_applied_l2",
        "height_scan_mean",
        "term_any",
        "missing",
    ]
    frame_rows = []
    episode_rows = []
    contact_rows = []
    causal = {str(mid): [] for mid in CAUSAL_MOTIONS}
    init_pair = []

    for mid in MOTION_IDS:
        for ep in range(EPISODES):
            key = (mid, ep)
            if key not in series["base"] or key not in series["noise0"]:
                episode_rows.append(
                    {
                        "motion_id": mid,
                        "episode": ep,
                        "status": "MISSING_PAIR",
                        "missing": "one arm lacks this motion/episode",
                    }
                )
                continue
            sb = series["base"][key]
            sn = series["noise0"][key]
            # init fingerprint, trajectory side only
            b_arr = arms["base"]["arrays"]
            n_arr = arms["noise0"]["arrays"]
            be, ne = sb["env"], sn["env"]
            init_diff = {}
            for name in ("init_qpos", "init_qvel", "init_obs_policy", "init_origin", "init_meas_link_pos"):
                if name in b_arr and name in n_arr:
                    d = np.max(np.abs(np.asarray(b_arr[name][be], dtype=np.float64) - np.asarray(n_arr[name][ne], dtype=np.float64)))
                    init_diff[name] = float(d)
                else:
                    init_diff[name] = "MISSING"
            init_pair.append(
                {
                    "motion_id": mid,
                    "episode": ep,
                    "base_env": be,
                    "noise0_env": ne,
                    "env_index_equal": be == ne,
                    "init_max_abs": init_diff,
                    "note": "fingerprint only; official pairing and RNG tests belong to B",
                }
            )

            # common valid frames: init always; post frame f=t+1 if both arms have that post step
            common_post = min(sb["n_post"], sn["n_post"])
            for arm, s in (("base", sb), ("noise0", sn)):
                a = arms[arm]["arrays"]
                env = s["env"]
                origin = np.asarray(s["origin"], dtype=np.float64) if s["origin"] is not None else np.zeros(3)
                for frame in range(s["frames"]):
                    common = frame == 0 or frame <= common_post
                    row = {k: "MISSING" for k in frame_fields}
                    row.update(
                        {
                            "arm": arm,
                            "motion_id": mid,
                            "episode": ep,
                            "env": env,
                            "frame": frame,
                            "control_step": -1 if frame == 0 else frame - 1,
                            "sample_kind": "init_pre_action" if frame == 0 else "post_step_pre_reset",
                            "common_valid": int(common),
                            "pre_obs_available": 0 if frame == 0 else 1,
                            "post_state_available": 1,
                            "missing": "",
                        }
                    )
                    miss = []
                    if frame == 0:
                        row["ref_frame_local"] = fmt(a["init_frame_local"][env]) if "init_frame_local" in a else "MISSING"
                    else:
                        t = frame - 1
                        row["ref_frame_local"] = fmt(a["frame_local1"][t, env]) if "frame_local1" in a else "MISSING"
                        if "obs_policy" not in a:
                            miss.append("obs_policy")
                            row["pre_obs_available"] = 0
                    ref = s["ref"][frame] - origin
                    meas = s["meas"][frame] - origin
                    for name, src, idx in (
                        ("pelvis", ref, PELVIS),
                        ("left", ref, FOOT_L),
                        ("right", ref, FOOT_R),
                    ):
                        row[f"ref_{name}_x"], row[f"ref_{name}_y"], row[f"ref_{name}_z"] = (fmt(src[idx, 0]), fmt(src[idx, 1]), fmt(src[idx, 2]))
                    for name, src, idx in (
                        ("pelvis", meas, PELVIS),
                        ("left", meas, FOOT_L),
                        ("right", meas, FOOT_R),
                    ):
                        row[f"meas_{name}_x"], row[f"meas_{name}_y"], row[f"meas_{name}_z"] = (fmt(src[idx, 0]), fmt(src[idx, 1]), fmt(src[idx, 2]))
                    row["pelvis_3d"] = fmt(s["err"]["xyz3"][frame, PELVIS])
                    row["left_3d"] = fmt(s["err"]["xyz3"][frame, FOOT_L])
                    row["right_3d"] = fmt(s["err"]["xyz3"][frame, FOOT_R])
                    row["pelvis_xy"] = fmt(s["err"]["xy"][frame, PELVIS])
                    row["left_xy"] = fmt(s["err"]["xy"][frame, FOOT_L])
                    row["right_xy"] = fmt(s["err"]["xy"][frame, FOOT_R])
                    row["pelvis_dz"] = fmt(s["err"]["z"][frame, PELVIS])
                    row["left_dz"] = fmt(s["err"]["z"][frame, FOOT_L])
                    row["right_dz"] = fmt(s["err"]["z"][frame, FOOT_R])
                    row["over_10cm"] = int(bool(s["over"][frame]))
                    row["ref_flag_left"] = fmt(s["ref_flag"][frame, FOOT_L])
                    row["ref_flag_right"] = fmt(s["ref_flag"][frame, FOOT_R])
                    row["meas_flag_left"] = fmt(s["meas_flag"][frame, FOOT_L])
                    row["meas_flag_right"] = fmt(s["meas_flag"][frame, FOOT_R])
                    if frame == 0:
                        for src, dst_l, dst_r, arrname in (
                            ("init_target_b_valid", "target_b_valid_left", "target_b_valid_right", a),
                            ("init_target_exists", "target_exists_left", "target_exists_right", a),
                            ("init_next_onset_frame", "next_onset_left", "next_onset_right", a),
                        ):
                            if src in a:
                                row[dst_l] = fmt(a[src][env, FOOT_L])
                                row[dst_r] = fmt(a[src][env, FOOT_R])
                            else:
                                miss.append(src)
                        row["recv_contact_noise_abs_max"] = "MISSING"
                        row["joint_rmse"] = "MISSING"
                        row["a_applied_l2"] = "MISSING"
                        row["height_scan_mean"] = "MISSING"
                        row["term_any"] = 0
                    else:
                        t = frame - 1
                        if "target_b_valid" in a:
                            row["target_b_valid_left"] = fmt(a["target_b_valid"][t, env, FOOT_L])
                            row["target_b_valid_right"] = fmt(a["target_b_valid"][t, env, FOOT_R])
                        else:
                            miss.append("target_b_valid")
                        if "target_exists" in a:
                            row["target_exists_left"] = fmt(a["target_exists"][t, env, FOOT_L])
                            row["target_exists_right"] = fmt(a["target_exists"][t, env, FOOT_R])
                        else:
                            miss.append("target_exists")
                        if "next_onset_frame" in a:
                            row["next_onset_left"] = fmt(a["next_onset_frame"][t, env, FOOT_L])
                            row["next_onset_right"] = fmt(a["next_onset_frame"][t, env, FOOT_R])
                        else:
                            miss.append("next_onset_frame")
                        if not s["recv"]["missing"]:
                            row["recv_contact_noise_abs_max"] = fmt(float(np.max(np.abs(s["recv"]["noise"][t]))))
                        else:
                            miss.append("received_contact_targets")
                        if not s["joint"]["missing"]:
                            row["joint_rmse"] = fmt(float(s["joint"]["per_step_rmse"][t]))
                        else:
                            miss.append("joint_response")
                        if "a_applied" in a:
                            row["a_applied_l2"] = fmt(float(np.linalg.norm(a["a_applied"][t, env])))
                        else:
                            miss.append("a_applied")
                        if "raw_tracker_height_scan" in a:
                            row["height_scan_mean"] = fmt(float(np.mean(a["raw_tracker_height_scan"][t, env])))
                        else:
                            miss.append("raw_tracker_height_scan")
                        if "term_flags" in a:
                            row["term_any"] = int(bool(np.asarray(a["term_flags"][t, env]).any()))
                        else:
                            miss.append("term_flags")
                    row["missing"] = "|".join(miss)
                    frame_rows.append(row)

            common_frames = 1 + common_post
            win = {
                "base": window_stats(sb, common_frames),
                "noise0": window_stats(sn, common_frames),
            }
            label = pair_label(win["base"], win["noise0"])
            for arm, s in (("base", sb), ("noise0", sn)):
                # Batch-begin contact flags are identically zero, so the init frame has no measured contact.
                init_meas_available = bool(s["frames"] and np.isfinite(s["meas_flag"][0]).all() and np.any(s["meas_flag"][0] > 0.5))
                prf = contact_prf(
                    s["ref_flag"][:common_frames],
                    s["meas_flag"][:common_frames],
                    init_meas_available=init_meas_available,
                )
                for item in prf:
                    contact_rows.append({"arm": arm, "motion_id": mid, "episode": ep, **item})
                w = win[arm]
                episode_rows.append(
                    {
                        "arm": arm,
                        "motion_id": mid,
                        "motion_name": clips[mid]["motion_name"],
                        "episode": ep,
                        "env": s["env"],
                        "n_post": s["n_post"],
                        "common_post": common_post,
                        "common_frames": common_frames,
                        "init_over_10cm": int(s["init_over_10cm"]),
                        "init_left_3d": s["init_left_3d"],
                        "init_right_3d": s["init_right_3d"],
                        "init_pelvis_3d": s["init_pelvis_3d"],
                        "first_dev_frame": s["first_dev"] if s["first_dev"] is not None else "NONE",
                        "first_dev_time_s": None if s["first_dev"] is None else s["first_dev"] / FPS,
                        "common_first_dev_frame": w["first_dev"] if w["first_dev"] is not None else "CENSORED",
                        "common_censored": int(w["censored"]),
                        "common_censor_frame": w["censor_frame"],
                        "max_left_3d": s["max_left_3d"],
                        "max_right_3d": s["max_right_3d"],
                        "max_pelvis_3d": s["max_pelvis_3d"],
                        "common_max_left_3d": w["max_left_3d"],
                        "common_max_right_3d": w["max_right_3d"],
                        "common_max_pelvis_3d": w["max_pelvis_3d"],
                        "ref_right_contact_off": "NONE" if s["lift_right"]["ref_contact_off_frame"] is None else s["lift_right"]["ref_contact_off_frame"],
                        "meas_right_contact_off": "NONE" if s["lift_right"]["meas_contact_off_frame"] is None else s["lift_right"]["meas_contact_off_frame"],
                        "ref_right_rise_5cm": "NONE" if s["lift_right"]["ref_rise_5cm_frame"] is None else s["lift_right"]["ref_rise_5cm_frame"],
                        "meas_right_rise_5cm": "NONE" if s["lift_right"]["meas_rise_5cm_frame"] is None else s["lift_right"]["meas_rise_5cm_frame"],
                        "ref_right_peak_z": s["lift_right"]["ref_peak_z"],
                        "meas_right_peak_z": s["lift_right"]["meas_peak_z"],
                        "ref_left_rise_5cm": "NONE" if s["lift_left"]["ref_rise_5cm_frame"] is None else s["lift_left"]["ref_rise_5cm_frame"],
                        "meas_left_rise_5cm": "NONE" if s["lift_left"]["meas_rise_5cm_frame"] is None else s["lift_left"]["meas_rise_5cm_frame"],
                        "obstacle_contact_left": "NONE" if s["obstacle_contact_frame"]["left"] is None else s["obstacle_contact_frame"]["left"],
                        "obstacle_contact_right": "NONE" if s["obstacle_contact_frame"]["right"] is None else s["obstacle_contact_frame"]["right"],
                        "joint_rmse": None if s["joint"]["missing"] else s["joint"]["rmse"],
                        "recv_noise_abs_mean": None if s["recv"]["missing"] else s["recv"]["noise_abs_mean"],
                        "height_scan_missing": int(s["scan"]["missing"]),
                        "term_frame": s["term"].get("frame"),
                        "term_names": "|".join(s["term"].get("names") or []),
                        "noise0_vs_base": label if arm == "noise0" else "",
                        "missing_fields": "|".join(s["missing_fields"]),
                    }
                )
            if mid in CAUSAL_MOTIONS:
                causal[str(mid)].append(
                    {
                        "episode": ep,
                        "base": causal_events(sb, arms["base"]["arrays"], sb["env"]),
                        "noise0": causal_events(sn, arms["noise0"]["arrays"], sn["env"]),
                        "noise0_vs_base": label,
                    }
                )

    # per-motion summary
    motion_rows = []
    for mid in MOTION_IDS:
        labels = [r["noise0_vs_base"] for r in episode_rows if r.get("motion_id") == mid and r.get("arm") == "noise0"]
        counts = {k: labels.count(k) for k in ("improve", "degrade", "unchanged", "censored")}
        decided = counts["improve"] + counts["degrade"] + counts["unchanged"]
        if decided == 0:
            verdict = "censored"
        elif counts["improve"] > counts["degrade"] and counts["improve"] > counts["unchanged"] and counts["improve"] > counts["censored"]:
            verdict = "improve"
        elif counts["degrade"] > counts["improve"] and counts["degrade"] > counts["unchanged"] and counts["degrade"] > counts["censored"]:
            verdict = "degrade"
        elif counts["improve"] == 0 and counts["degrade"] == 0 and counts["censored"] == 0:
            verdict = "unchanged"
        else:
            verdict = "mixed"
        def med(arm, field):
            vals = []
            for r in episode_rows:
                if r.get("motion_id") == mid and r.get("arm") == arm and r.get(field) not in (None, "NONE", "CENSORED", "MISSING"):
                    vals.append(float(r[field]))
            return None if not vals else float(np.median(vals))
        motion_rows.append(
            {
                "motion_id": mid,
                "motion_name": clips[mid]["motion_name"],
                "n_improve": counts["improve"],
                "n_degrade": counts["degrade"],
                "n_unchanged": counts["unchanged"],
                "n_censored": counts["censored"],
                "verdict_noise0_vs_base": verdict,
                "median_common_first_dev_base": med("base", "common_first_dev_frame"),
                "median_common_first_dev_noise0": med("noise0", "common_first_dev_frame"),
                "median_common_max_right_3d_base": med("base", "common_max_right_3d"),
                "median_common_max_right_3d_noise0": med("noise0", "common_max_right_3d"),
                "rule": "common window only; unobserved crossing is censored and early end is not better; later observed crossing wins; tie uses common max foot 3d with 1cm margin",
            }
        )

    # aggregate contact metrics per arm/motion/body, separating no-positive episodes
    contact_summary = []
    for arm in ARMS:
        for mid in MOTION_IDS:
            for body in CONTACT_BODIES:
                rows = [r for r in contact_rows if r["arm"] == arm and r["motion_id"] == mid and r["body"] == body]
                scored = [r for r in rows if not r["no_positive"]]
                nopos = [r for r in rows if r["no_positive"]]
                contact_summary.append(
                    {
                        "arm": arm,
                        "motion_id": mid,
                        "body": body,
                        "episodes_scored": len(scored),
                        "episodes_no_positive": len(nopos),
                        "fp_no_positive": int(sum(r["fp"] for r in nopos)),
                        "precision_median": None if not any(r["precision"] is not None for r in scored) else float(np.median([r["precision"] for r in scored if r["precision"] is not None])),
                        "recall_median": None if not any(r["recall"] is not None for r in scored) else float(np.median([r["recall"] for r in scored if r["recall"] is not None])),
                        "f1_median": None if not any(r["f1"] is not None for r in scored) else float(np.median([r["f1"] for r in scored if r["f1"] is not None])),
                    }
                )

    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot_paths = []
    for mid in MOTION_IDS:
        key = (mid, 0)
        if key not in series["base"] or key not in series["noise0"]:
            continue
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for arm, color in (("base", "C0"), ("noise0", "C1")):
            s = series[arm][key]
            t = np.arange(s["frames"]) / FPS
            axes[0].plot(t, s["err"]["xyz3"][:, FOOT_R], color=color, label=f"{arm} right")
            axes[1].plot(t, s["err"]["xyz3"][:, FOOT_L], color=color, label=f"{arm} left")
            axes[2].plot(t, s["meas"][:, FOOT_R, 2], color=color, label=f"{arm} right z")
        s0 = series["base"][key]
        t0 = np.arange(s0["frames"]) / FPS
        axes[2].plot(t0, s0["ref"][:, FOOT_R, 2], "k--", label="ref right z")
        for ax, title in zip(axes, ("right foot 3D error m", "left foot 3D error m", "right ankle z m")):
            ax.axhline(DEV_M, color="0.5", lw=0.8) if "error" in title else None
            ax.set_ylabel(title)
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, alpha=0.3)
        axes[2].set_xlabel("time s; frame 0 is init, later frames are post-step pre-reset")
        fig.suptitle(f"motion {mid} episode 0")
        fig.tight_layout()
        path = plots / f"m{mid:04d}_ep0_feet.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        plot_paths.append(str(path.relative_to(out)))

        if mid in CAUSAL_MOTIONS:
            fig, ax = plt.subplots(figsize=(9, 4))
            for arm, color in (("base", "C0"), ("noise0", "C1")):
                s = series[arm][key]
                t = np.arange(s["frames"]) / FPS
                ax.plot(t, s["err"]["xyz3"][:, PELVIS], color=color, label=f"{arm} pelvis")
                if s["first_dev"] is not None:
                    ax.axvline(s["first_dev"] / FPS, color=color, ls=":", label=f"{arm} first dev {s['first_dev']}")
            ax.axhline(DEV_M, color="0.4", lw=0.8)
            ax.set_xlabel("time s")
            ax.set_ylabel("pelvis 3D error m")
            ax.set_title(f"motion {mid} ep0 pelvis and first deviation")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            path = plots / f"m{mid:04d}_ep0_pelvis.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            plot_paths.append(str(path.relative_to(out)))

    write_frame_csv(out / "frames.csv.gz", frame_rows, frame_fields)
    ep_fields = sorted({k for r in episode_rows for k in r})
    with (out / "episodes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ep_fields, extrasaction="ignore")
        w.writeheader()
        for r in episode_rows:
            w.writerow({k: fmt(r.get(k)) for k in ep_fields})
    with (out / "motions.csv").open("w", newline="") as fh:
        fields = list(motion_rows[0].keys()) if motion_rows else ["motion_id"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in motion_rows:
            w.writerow({k: fmt(r.get(k)) for k in fields})
    write_json(out / "contact_metrics.json", {"per_episode": contact_rows, "summary": contact_summary})
    write_json(out / "init_pair_fingerprints.json", init_pair)
    write_json(out / "causal_order.json", causal)
    write_json(
        out / "missing_pairs.json",
        {"missing_pairs": missing_pairs, "base_missing_fields": arms["base"]["missing"], "noise0_missing_fields": arms["noise0"]["missing"]},
    )

    summary = {
        "gate": gate,
        "disk_free_gib": free,
        "ready": ready,
        "n_frame_rows": len(frame_rows),
        "n_episode_rows": len(episode_rows),
        "motions": motion_rows,
        "plots": plot_paths,
        "pairing_policy": "aligned by motion_id and episode ordinal from init_motion_id; seed is not treated as proof of pairing",
        "score_policy": "official scores and RNG pairing are left to B",
        "deviation_rule": "foot or pelvis 3D > 0.10 m for 3 consecutive frames; frame 0 is init; later frames are post-step pre-reset",
        "common_segment": "init plus post-step frames present in both arms; crossing and max error for pairing use this window; unobserved crossing is censored",
    }
    write_json(out / "summary.json", summary)
    write_report(out, summary, causal, arms)
    return summary


def _median_event(rows: list[dict], arm: str, name: str):
    vals = []
    for item in rows:
        fr = (item.get(arm) or {}).get(name)
        if fr is not None:
            vals.append(int(fr))
    if not vals:
        return None
    return float(np.median(vals))


def write_report(out: Path, summary: dict, causal: dict, arms: dict) -> None:
    lines = [
        "# Phase 1 诊断：六条动作配对轨迹",
        "",
        "角色 C。只读 B 的 capture。未训练，未占 GPU，未改原始评分、状态或 Git。",
        "对齐键是 `init_motion_id` 加同动作内回合序号。seed 42 不作为配对成功的证据。原始评分和随机流检验以 B 为准。",
        "",
        "## 结论",
        "",
        "B 核实：第 47 步首次出现重置调度分叉，第 49 步共同活跃帧上的采样开始不同。控制步 47 及以后只描述轨迹，不作严格因果推断。",
        "帧号：帧 0 是初始状态，控制步 t 的步进后状态记为帧 t+1。因此第 47 步对应帧 48。",
        "",
        "| motion | 改善 | 退化 | 无变化 | 删失 | 判定 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["motions"]:
        lines.append(
            f"| {row['motion_id']} | {row['n_improve']} | {row['n_degrade']} | {row['n_unchanged']} | {row['n_censored']} | {row['verdict_noise0_vs_base']} |"
        )
    lines += [
        "",
        "配对比较只用共同有效段上的首次连续 3 帧越线和最大脚误差。共同段内没有观察到越线时记为删失，提前结束不判为更优。",
        "",
        "## 关键失败的指令响应与事件顺序",
        "",
        "下列中位数来自各回合共同段之前的事件帧。若第一偏离落在帧 48 及以后，该顺序只作描述。",
        "",
    ]
    for mid in CAUSAL_MOTIONS:
        rows = causal.get(str(mid)) or []
        lines.append(f"### {mid}")
        if not rows:
            lines.append("无配对回合。")
            lines.append("")
            continue
        for arm in ARMS:
            dev = _median_event(rows, arm, "first_deviation_3frame")
            lift = _median_event(rows, arm, "meas_right_lift_5cm")
            ref_lift = _median_event(rows, arm, "ref_right_lift_5cm")
            joint = _median_event(rows, arm, "first_joint_rmse_gt_0p15")
            contact = _median_event(rows, arm, "first_contact_mismatch")
            term = _median_event(rows, arm, "termination_frame")
            late = dev is not None and dev >= 48
            lines.append(
                f"- {arm}: 第一偏离中位帧 {dev}，参考右脚抬起中位帧 {ref_lift}，实测右脚抬起中位帧 {lift}，"
                f"关节 RMSE>0.15 中位帧 {joint}，接触不一致中位帧 {contact}，终止中位帧 {term}。"
                + (" 第一偏离在第 47 步之后，顺序只描述。" if late else " 第一偏离不晚于第 47 步，顺序限于该步之前。")
            )
        lines.append("")
    lines += [
        "## 口径",
        "",
        "动作前观测与步进后、reset 前状态分开记录。共同有效段截止到任一侧离开本回合。初始帧若已超过 10 cm，单独记为初始偏差。",
        "接触指标排除无实测初态的第 0 帧。参考有正例但预测全空时，精确率未定义，F1 为 0。参考无正例时保留假阳性，不计算精确率、召回率和 F1。",
        "",
        "## 缺失",
        "",
        f"base 缺字段：{arms['base']['missing'] or '无'}",
        f"noise0 缺字段：{arms['noise0']['missing'] or '无'}",
        "",
        "## 复现",
        "",
        "见 `commands.sh`。逐帧表 `frames.csv.gz`，逐回合表 `episodes.csv`，逐动作表 `motions.csv`，接触指标 `contact_metrics.json`，事件顺序 `causal_order.json`。",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def _toy_series(n_frames: int, cross_at: int | None, max_err: float = 0.02) -> dict:
    err = np.full((n_frames, 9), max_err, dtype=np.float64)
    over = np.zeros(n_frames, dtype=bool)
    if cross_at is not None:
        over[cross_at : cross_at + DEV_RUN] = True
        err[cross_at : cross_at + DEV_RUN, FOOT_R] = 0.20
    return {
        "frames": n_frames,
        "over": over,
        "err": {"xyz3": err},
    }


def regression_tests() -> dict:
    """Synthetic checks for common-window censoring and contact PRF edge cases."""
    # Full segment of the long arm crosses at frame 8. Common window ends at frame 5.
    long_arm = _toy_series(12, cross_at=8, max_err=0.04)
    short_arm = _toy_series(6, cross_at=None, max_err=0.03)
    common = 6
    w_long = window_stats(long_arm, common)
    w_short = window_stats(short_arm, common)
    if not w_long["censored"] or not w_short["censored"]:
        raise SystemExit(f"common window should censor both arms: {w_long} {w_short}")
    if window_stats(long_arm, long_arm["frames"])["first_dev"] != 8:
        raise SystemExit("full-segment crossing of the long arm should remain frame 8")
    # Early end without a crossing must not be labeled better than a later observed crossing
    # when the comparison is wrongly taken on unequal full segments. On the common window both
    # are censored, so the label cannot be improve for the short arm.
    label_common = pair_label(w_long, w_short)
    if label_common == "improve":
        raise SystemExit("censored short arm was judged better")
    # If the short arm is compared as noise0 against a base that crossed inside the common window,
    # the censored arm is not better.
    base_cross = window_stats(_toy_series(8, cross_at=3, max_err=0.05), 8)
    noise_cens = window_stats(_toy_series(8, cross_at=None, max_err=0.02), 8)
    if pair_label(base_cross, noise_cens) != "censored":
        raise SystemExit(f"censored noise0 must not win: {pair_label(base_cross, noise_cens)}")
    # Later observed crossing on the same window is improve.
    early = window_stats(_toy_series(10, cross_at=3), 10)
    late = window_stats(_toy_series(10, cross_at=6), 10)
    if pair_label(early, late) != "improve" or pair_label(late, early) != "degrade":
        raise SystemExit("observed later crossing should improve")

    ref = np.zeros((4, 9), dtype=np.float64)
    meas = np.zeros((4, 9), dtype=np.float64)
    ref[1:, FOOT_R] = 1.0
    # predictions all empty, reference has positives
    rows = contact_prf(ref, meas, init_meas_available=True)
    right = next(r for r in rows if r["body"] == "right_foot")
    if right["precision"] is not None or right["f1"] != 0.0 or right["recall"] != 0.0:
        raise SystemExit(f"empty prediction PRF mismatch: {right}")
    # no reference positive, predictions present: keep FP, do not score
    ref0 = np.zeros((4, 9), dtype=np.float64)
    meas0 = np.zeros((4, 9), dtype=np.float64)
    meas0[:, FOOT_L] = 1.0
    left = next(r for r in contact_prf(ref0, meas0, init_meas_available=True) if r["body"] == "left_foot")
    if not left["no_positive"] or left["fp"] != 4 or left["f1"] is not None:
        raise SystemExit(f"no-positive FP not retained: {left}")
    # missing measured init: frame 0 excluded, so an init-only false positive disappears
    ref_i = np.zeros((3, 9), dtype=np.float64)
    meas_i = np.zeros((3, 9), dtype=np.float64)
    meas_i[0, FOOT_L] = 1.0
    left_i = next(r for r in contact_prf(ref_i, meas_i, init_meas_available=False) if r["body"] == "left_foot")
    if left_i["fp"] != 0:
        raise SystemExit(f"unmeasured init frame was counted: {left_i}")
    left_keep = next(r for r in contact_prf(ref_i, meas_i, init_meas_available=True) if r["body"] == "left_foot")
    if left_keep["fp"] != 1:
        raise SystemExit(f"measured init frame should keep FP: {left_keep}")
    return {
        "ok": True,
        "common_label": label_common,
        "empty_pred_f1": right["f1"],
        "no_positive_fp": left["fp"],
        "init_excluded_fp": left_i["fp"],
    }


def self_test(out: Path) -> None:
    """Build tiny synthetic captures and run the analysis without touching B files."""
    tmp = out / "selftest_b"
    if tmp.exists():
        for p in sorted(tmp.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()
    rng = np.random.default_rng(0)
    T = 12
    clips = clip_table()
    # env layout: 6 motions x 8, motion order as MOTION_IDS
    motion = np.repeat(np.array(MOTION_IDS, dtype=np.int64), EPISODES)
    for arm, noise in (("base", 0.1), ("noise0", 0.0)):
        d = tmp / f"arm_{arm}"
        d.mkdir(parents=True)
        arrays = {}
        arrays["init_motion_id"] = motion.copy()
        arrays["env_clip_global"] = motion.copy()
        arrays["init_qpos"] = rng.normal(size=(N_ENV, 30)).astype(np.float32)
        arrays["init_qvel"] = rng.normal(size=(N_ENV, 29)).astype(np.float32)
        arrays["init_obs_policy"] = rng.normal(size=(N_ENV, 468)).astype(np.float32)
        arrays["init_frame"] = np.zeros(N_ENV, dtype=np.int64)
        arrays["init_frame_local"] = np.zeros(N_ENV, dtype=np.int64)
        arrays["init_origin"] = np.zeros((N_ENV, 3), dtype=np.float32)
        ref0 = np.zeros((N_ENV, 9, 3), dtype=np.float32)
        ref0[:, :, 2] = 0.04
        meas0 = ref0.copy()
        meas0[:, FOOT_R, 0] += 0.02
        arrays["init_ref_link_pos"] = ref0
        arrays["init_meas_link_pos"] = meas0
        arrays["init_ref_flag"] = np.ones((N_ENV, 9), dtype=bool)
        arrays["init_meas_flag"] = np.ones((N_ENV, 9), dtype=np.float32)
        arrays["init_target_b_pos"] = np.zeros((N_ENV, 9, 3), dtype=np.float32)
        arrays["init_target_b_valid"] = np.ones((N_ENV, 9), dtype=bool)
        arrays["init_target_w_pos"] = np.zeros((N_ENV, 9, 3), dtype=np.float32)
        arrays["init_target_exists"] = np.ones((N_ENV, 9), dtype=bool)
        arrays["init_next_onset_frame"] = np.full((N_ENV, 9), 5, dtype=np.int32)
        active = np.ones((T, N_ENV), dtype=bool)
        # end each episode at step 9
        active[10:] = False
        arrays["active"] = active
        arrays["a_pre"] = rng.normal(size=(T, N_ENV, 23)).astype(np.float32)
        arrays["a_eps"] = rng.normal(size=(T, N_ENV, 23)).astype(np.float32)
        arrays["a_applied"] = arrays["a_pre"] + noise * arrays["a_eps"]
        arrays["qpos"] = np.zeros((T, N_ENV, 30), dtype=np.float32)
        arrays["qvel"] = np.zeros((T, N_ENV, 29), dtype=np.float32)
        arrays["obs_policy"] = rng.normal(size=(T, N_ENV, 468)).astype(np.float32)
        arrays["f0"] = np.zeros((T, N_ENV), dtype=np.int64)
        arrays["origin0"] = np.zeros((T, N_ENV, 3), dtype=np.float32)
        arrays["f1"] = np.arange(1, T + 1, dtype=np.int64)[:, None].repeat(N_ENV, axis=1)
        arrays["origin1"] = np.zeros((T, N_ENV, 3), dtype=np.float32)
        arrays["frame_local1"] = arrays["f1"].copy()
        arrays["motion_id"] = np.repeat(motion[None, :], T, axis=0)
        ref = np.zeros((T, N_ENV, 9, 3), dtype=np.float32)
        ref[:, :, :, 2] = 0.04
        # reference right foot rises after step 4
        ref[4:, :, FOOT_R, 2] = 0.20
        meas = ref.copy()
        # measured right foot stays low and drifts past 10 cm from frame corresponding to post step 6
        meas[5:, :, FOOT_R, 2] = 0.04
        meas[5:, :, FOOT_R, 0] = 0.12
        arrays["ref_link_pos"] = ref
        arrays["meas_link_pos"] = meas
        arrays["ref_flag"] = np.ones((T, N_ENV, 9), dtype=bool)
        arrays["ref_flag"][4:, :, FOOT_R] = False
        arrays["meas_flag"] = np.ones((T, N_ENV, 9), dtype=np.float32)
        arrays["pelvis_err"] = np.zeros((T, N_ENV, 3), dtype=np.float32)
        arrays["link_err9"] = np.linalg.norm(meas - ref, axis=-1).astype(np.float32)
        arrays["target_b_pos"] = np.zeros((T, N_ENV, 9, 3), dtype=np.float32)
        arrays["target_b_valid"] = np.ones((T, N_ENV, 9), dtype=bool)
        arrays["target_w_pos"] = np.zeros((T, N_ENV, 9, 3), dtype=np.float32)
        arrays["target_exists"] = np.ones((T, N_ENV, 9), dtype=bool)
        arrays["next_onset_frame"] = np.full((T, N_ENV, 9), 8, dtype=np.int32)
        arrays["joint_pos_target"] = np.zeros((T, N_ENV, 23), dtype=np.float32)
        arrays["processed_action"] = arrays["a_applied"].copy()
        arrays["ctrl"] = np.zeros((T, N_ENV, 46), dtype=np.float32)
        arrays["term_flags"] = np.zeros((T, N_ENV, 2), dtype=bool)
        arrays["term_flags"][9, :, 0] = True
        arrays["dones"] = np.zeros((T, N_ENV), dtype=bool)
        arrays["dones"][9] = True
        arrays["first_done_active"] = np.zeros((T, N_ENV), dtype=bool)
        arrays["first_done_active"][9] = True
        arrays["raw_contact_targets"] = np.zeros((T, N_ENV, 27), dtype=np.float32)
        arrays["noise_contact_targets"] = np.zeros((T, N_ENV, 27), dtype=np.float32)
        if noise:
            arrays["noise_contact_targets"][:] = 0.01
        arrays["raw_tracker_height_scan"] = np.zeros((T, N_ENV, 63), dtype=np.float32)
        arrays["cp_found"] = np.zeros((T, N_ENV, 9), dtype=np.float32)
        arrays["cp_pos"] = np.zeros((T, N_ENV, 9, 3), dtype=np.float32)
        arrays["cp_force"] = np.zeros((T, N_ENV, 9, 3), dtype=np.float32)
        np.savez(d / "capture.npz", **arrays)
        meta = {
            "arm": arm,
            "steps_used": T,
            "errors": [],
            "npz_sha256": sha256_file(d / "capture.npz"),
            "npz_bytes": (d / "capture.npz").stat().st_size,
            "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
            "observations": {
                "layout": [
                    {"term": "contact_targets", "start": 400, "stop": 427, "feature_dim": 27, "history_length": 1},
                    {"term": "tracker_height_scan", "start": 300, "stop": 363, "feature_dim": 63, "history_length": 1},
                ]
            },
            "contact": {"termination_terms": ["foot_pos_too_far", "time_out"], "contact_links": list(CONTACT_LINKS)},
        }
        (d / "capture_meta.json").write_text(json.dumps(meta) + "\n")
        (d / "run_meta.json").write_text(json.dumps({"status": "finished", "arm": arm}) + "\n")
        (d / "robust_eval.json").write_text("{}\n")
    ready = check_ready(tmp)
    if not ready["ready"]:
        raise SystemExit(f"self-test ready check failed: {ready}")
    st_out = out / "selftest_out"
    st_out.mkdir(parents=True, exist_ok=True)
    summary = analyze(tmp, st_out)
    # synthetic right-foot error exceeds 10 cm from post step 5, which is frame 6; 3-frame run starts at frame 6
    ep = None
    with (st_out / "episodes.csv").open() as fh:
        for row in csv.DictReader(fh):
            if row["arm"] == "base" and row["motion_id"] == "829" and row["episode"] == "0":
                ep = row
                break
    if ep is None or ep["first_dev_frame"] != "6":
        raise SystemExit(f"self-test first deviation mismatch: {ep}")
    if ep.get("common_first_dev_frame") != "6" or ep.get("common_censored") not in ("0", "False"):
        raise SystemExit(f"self-test common-window deviation mismatch: {ep}")
    reg = regression_tests()
    write_json(
        out / "selftest_result.json",
        {
            "ok": True,
            "first_dev_frame": ep["first_dev_frame"],
            "common_first_dev_frame": ep["common_first_dev_frame"],
            "n_frame_rows": summary["n_frame_rows"],
            "regression": reg,
        },
    )
    print("self-test ok", ep["first_dev_frame"], summary["n_frame_rows"], reg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-ready", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--b-dir", default=str(B_DIR))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        self_test(out)
        return
    ready = check_ready(Path(args.b_dir))
    write_json(out / "ready_check.json", ready)
    if args.check_ready or not ready["ready"]:
        print(json.dumps(jsonable(ready), ensure_ascii=False, indent=1))
        if not ready["ready"]:
            raise SystemExit(2)
        return
    summary = analyze(Path(args.b_dir), out)
    print(json.dumps({"ok": True, "n_frame_rows": summary["n_frame_rows"], "motions": summary["motions"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
