#!/usr/bin/env python3
"""CPU analysis of A831 node evaluations for motion 831.

Reads B eval captures only after a node is complete. Writes only under
artifacts/A831/C/analysis/. Common valid frames only; missing frames are not padded.
Official clip scores stay in robust_eval.json. Per-episode success and strict
success are recomputed from the capture with the eval_tracker robust rules and
checked against those official rates.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/A831/C/analysis"
EVAL_ROOT = ROOT / "artifacts/A831/B/eval"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
MOTION_FILE = DATA / "motions/jumping/onto_platform/box_jump_on_180_001__A361.npz"
CONTACT_FILE = DATA / "motions/jumping/onto_platform/box_jump_on_180_001__A361.contacts.npz"
TERRAIN_FILE = DATA / "terrains/jumping/onto_platform/terrain_1045.geoms.yaml"
STATE = ROOT / "PROJECT_STATE.json"

NODES = ("A831_1000", "A831_2000", "A831_3000", "H0_3000", "H0_30000")
DEFAULT_NODES = ("A831_1000", "A831_2000", "A831_3000", "H0_3000", "H0_30000")
MOTION_ID = 831
EPISODES = 8
FPS = 50.0
PHYSICS_DT = 0.005
LEFT = 3
RIGHT = 4
PELVIS = 2
LEFT_KNEE = 3
RIGHT_KNEE = 9
XY_END = 0.5
XY_MAX = 1.0
STRICT_EPS = 0.35
FORCE_N = 1.0
LAND_HOLD = 5
BOX_Z_TOL = 0.05
KEY_FRAMES = (32, 40, 45, 59)
PAUSE = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}

REQUIRED = (
    "init_motion_id",
    "init_frame_local",
    "init_origin",
    "init_qpos",
    "init_qvel",
    "init_ref_link_pos",
    "init_meas_link_pos",
    "init_ref_flag",
    "init_meas_flag",
    "init_ref_q",
    "active",
    "qpos",
    "qvel",
    "dones",
    "term_flags",
    "reset_terminated",
    "bad",
    "first_done_active",
    "ref_link_pos",
    "meas_link_pos",
    "ref_flag",
    "meas_flag",
    "acp_force_history",
    "cp_found",
    "cp_pos",
    "joint_pos_target",
    "ctrl",
    "xy",
    "maxxy_run",
    "maxdev_run",
    "frame_local1",
)


def check_state() -> None:
    state = json.loads(STATE.read_text())
    if state.get("status") in PAUSE or state.get("pause_reason") or state.get("quota_exhausted_agent"):
        raise SystemExit("paused or quota exhausted")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_csv_gz(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def yaw_of(quat) -> float:
    w, x, y, z = [float(v) for v in quat]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_boxes() -> tuple[dict, dict]:
    import yaml

    entries = yaml.safe_load(TERRAIN_FILE.read_text())
    boxes = []
    for entry in entries:
        box = {
            "size": [float(v) for v in entry["size"]],
            "pos": [float(v) for v in entry["pos"]],
            "quat": [float(v) for v in entry.get("quat", [1, 0, 0, 0])],
        }
        box["top"] = box["pos"][2] + box["size"][2]
        box["yaw"] = yaw_of(box["quat"])
        boxes.append(box)
    ground = min(boxes, key=lambda item: item["top"])
    obstacle = max(boxes, key=lambda item: item["top"])
    return ground, obstacle


def in_box_xy(x: float, y: float, box: dict) -> bool:
    dx = x - box["pos"][0]
    dy = y - box["pos"][1]
    c = math.cos(-box["yaw"])
    s = math.sin(-box["yaw"])
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= box["size"][0] + 1e-9 and abs(ly) <= box["size"][1] + 1e-9


def node_ready(node: str, eval_root: Path) -> dict:
    folder = eval_root / node
    info = {"node": node, "dir": str(folder), "ready": False, "reasons": []}
    if not folder.is_dir():
        info["reasons"].append("missing_dir")
        return info
    for name in ("capture.npz", "capture_meta.json", "robust_eval.json", "output_validation.json"):
        if not (folder / name).is_file():
            info["reasons"].append(f"missing_{name}")
    if info["reasons"]:
        return info
    validation = json.loads((folder / "output_validation.json").read_text())
    if validation.get("ok") is not True:
        info["reasons"].append("output_validation_not_ok")
        return info
    info["ready"] = True
    return info


def readiness(eval_root: Path, nodes: tuple[str, ...]) -> dict:
    rows = [node_ready(node, eval_root) for node in nodes]
    return {
        "eval_root": str(eval_root),
        "nodes": rows,
        "ready_nodes": [row["node"] for row in rows if row["ready"]],
        "missing_nodes": [row["node"] for row in rows if not row["ready"]],
        "any_ready": any(row["ready"] for row in rows),
    }


def ctrl_index(meta: dict) -> list[int]:
    names = meta["model"]["actuator_names"]
    ids = meta["model"]["actuator_ctrl_ids"]
    joint_names = list(meta["model"]["robot_joint_names"])
    loc = {}
    for group_names, ctrl_ids in zip(names, ids):
        group_names = list(group_names)
        ctrl_ids = [int(v) for v in ctrl_ids]
        for name, cid in zip(group_names, ctrl_ids[: len(group_names)]):
            loc[name] = cid
    return [loc[name] for name in joint_names]


class Capture:
    def __init__(self, folder: Path):
        self.folder = folder
        self.meta = json.loads((folder / "capture_meta.json").read_text())
        self.eval = json.loads((folder / "robust_eval.json").read_text())
        self.z = np.load(folder / "capture.npz")
        missing = [key for key in REQUIRED if key not in self.z.files]
        if missing:
            raise SystemExit(f"{folder} missing capture keys {missing}")
        self.term_names = list(self.meta["contact"]["termination_terms"])
        self.ctrl_ids = ctrl_index(self.meta)
        self.physics_dt = float(self.meta["runner"].get("physics_dt", PHYSICS_DT))
        motion_ids = np.asarray(self.z["init_motion_id"])
        if motion_ids.shape[0] != EPISODES or not np.all(motion_ids == MOTION_ID):
            raise SystemExit(f"{folder} is not 8 envs of motion 831")
        if not np.all(np.asarray(self.z["init_frame_local"]) == 0):
            raise SystemExit(f"{folder} did not start at phase 0")

    def origin(self, env: int) -> np.ndarray:
        return np.asarray(self.z["init_origin"][env], dtype=np.float64)

    def valid_frames(self, env: int) -> list[int]:
        frames = [0]
        steps = int(self.z["active"].shape[0])
        for t in range(steps):
            if not bool(self.z["active"][t, env]):
                break
            frames.append(t + 1)
            if bool(self.z["dones"][t, env]) or bool(self.z["first_done_active"][t, env]):
                break
        return frames

    def frame_state(self, env: int, frame: int) -> dict:
        origin = self.origin(env)
        if frame == 0:
            ref_link = np.asarray(self.z["init_ref_link_pos"][env], dtype=np.float64) - origin
            meas_link = np.asarray(self.z["init_meas_link_pos"][env], dtype=np.float64) - origin
            ref_flag = np.asarray(self.z["init_ref_flag"][env])
            meas_flag = np.asarray(self.z["init_meas_flag"][env])
            qpos = np.asarray(self.z["init_qpos"][env], dtype=np.float64)
            qvel = np.asarray(self.z["init_qvel"][env], dtype=np.float64)
            local = int(self.z["init_frame_local"][env])
            force = None
            found = None
            cp = None
            target = None
            ctrl = None
            term = None
        else:
            t = frame - 1
            ref_link = np.asarray(self.z["ref_link_pos"][t, env], dtype=np.float64) - origin
            meas_link = np.asarray(self.z["meas_link_pos"][t, env], dtype=np.float64) - origin
            ref_flag = np.asarray(self.z["ref_flag"][t, env])
            meas_flag = np.asarray(self.z["meas_flag"][t, env])
            qpos = np.asarray(self.z["qpos"][t, env], dtype=np.float64).copy()
            qpos[0:3] -= origin
            qvel = np.asarray(self.z["qvel"][t, env], dtype=np.float64)
            local = int(self.z["frame_local1"][t, env])
            force = np.asarray(self.z["acp_force_history"][t, env], dtype=np.float64)
            found = np.asarray(self.z["cp_found"][t, env], dtype=np.float64)
            cp = np.asarray(self.z["cp_pos"][t, env], dtype=np.float64) - origin
            target = np.asarray(self.z["joint_pos_target"][t, env], dtype=np.float64)
            ctrl = np.asarray(self.z["ctrl"][t, env], dtype=np.float64)
            term = np.asarray(self.z["term_flags"][t, env])
        return {
            "ref_link": ref_link,
            "meas_link": meas_link,
            "ref_flag": ref_flag,
            "meas_flag": meas_flag,
            "qpos": qpos,
            "qvel": qvel,
            "local": local,
            "force": force,
            "found": found,
            "cp": cp,
            "target": target,
            "ctrl": ctrl,
            "term": term,
        }


def foot_force(state: dict, body: int) -> float | None:
    if state["force"] is None:
        return None
    return float(np.max(np.abs(state["force"][body, :, 2])))


def foot_impulse(state: dict, body: int, dt: float) -> float | None:
    """Vertical support impulse. Contact Fz is negative in this capture, so use magnitude."""
    if state["force"] is None:
        return None
    return float(np.sum(np.abs(state["force"][body, :, 2])) * dt)


def on_box(state: dict, body: int, obstacle: dict) -> bool:
    if state["force"] is None:
        return False
    if float(state["meas_flag"][body]) < 0.5:
        return False
    if state["found"] is not None and float(state["found"][body]) > 0.5:
        pos = state["cp"][body]
        return abs(float(pos[2]) - obstacle["top"]) <= BOX_Z_TOL and in_box_xy(float(pos[0]), float(pos[1]), obstacle)
    ankle_z = float(state["meas_link"][body, 2])
    return (obstacle["top"] - 0.02) <= ankle_z <= (obstacle["top"] + 0.20)


def longest_run(flags: list[bool]) -> tuple[int, int | None, int | None]:
    best = 0
    best_start = None
    best_end = None
    start = None
    for i, flag in enumerate(flags):
        if flag:
            if start is None:
                start = i
            length = i - start + 1
            if length > best:
                best = length
                best_start = start
                best_end = i
        else:
            start = None
    return best, best_start, best_end


def recompute_score(cap: Capture, env: int, frames: list[int]) -> dict:
    if len(frames) < 2:
        return {
            "survive": 0,
            "success": 0,
            "strict_success": 0,
            "term_step": "NONE",
            "term_frame": "NONE",
            "term_reasons": "unfinished",
            "final_xy": "NONE",
            "max_xy": "NONE",
            "maxdev": "NONE",
        }
    term_frame = frames[-1]
    t = term_frame - 1
    failed = bool(cap.z["reset_terminated"][t, env]) or bool(cap.z["bad"][t, env])
    names = cap.term_names
    flags = {name: bool(cap.z["term_flags"][t, env, i]) for i, name in enumerate(names)}
    reached = (flags.get("dataset_exhausted", False) or flags.get("time_out", False)) and not failed
    final_xy = float(cap.z["xy"][t, env])
    max_xy = float(cap.z["maxxy_run"][t, env])
    maxdev = float(cap.z["maxdev_run"][t, env])
    progress = final_xy < XY_END and max_xy < XY_MAX
    survive = int(reached)
    success = int(reached and progress)
    strict = int(success and maxdev < STRICT_EPS)
    reasons = [name for name, fired in flags.items() if fired]
    if bool(cap.z["bad"][t, env]):
        reasons.append("nonfinite")
    if not reasons:
        reasons = ["NONE"]
    return {
        "survive": survive,
        "success": success,
        "strict_success": strict,
        "term_step": t,
        "term_frame": term_frame,
        "term_reasons": "|".join(reasons),
        "final_xy": f"{final_xy:.6f}",
        "max_xy": f"{max_xy:.6f}",
        "maxdev": f"{maxdev:.6f}",
    }


def official_clip(eval_json: dict) -> dict:
    clips = [row for row in eval_json.get("clips", []) if row.get("clip") == "box_jump_on_180_001__A361"]
    if len(clips) != 1:
        return {"success": None, "strict_success": None, "survive": None, "episodes": None}
    row = clips[0]
    return {
        "success": row.get("success"),
        "strict_success": row.get("strict_success"),
        "survive": row.get("survive"),
        "episodes": row.get("episodes"),
        "unfinished": row.get("unfinished"),
    }


def knee_values(cap: Capture, state: dict, ref_q: np.ndarray, joint: int) -> dict:
    ref = float(ref_q[state["local"], joint])
    meas = float(state["qpos"][7 + joint])
    if state["target"] is None:
        return {"ref": ref, "target": None, "ctrl": None, "meas": meas}
    return {
        "ref": ref,
        "target": float(state["target"][joint]),
        "ctrl": float(state["ctrl"][cap.ctrl_ids[joint]]),
        "meas": meas,
    }


def fmt(value) -> str:
    if value is None:
        return "NONE"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def analyze_node(node: str, folder: Path, out_dir: Path, ref_q: np.ndarray, obstacle: dict) -> dict:
    cap = Capture(folder)
    episode_rows = []
    frame_rows = []
    scores = []
    for env in range(EPISODES):
        frames = cap.valid_frames(env)
        score = recompute_score(cap, env, frames)
        scores.append(score)
        states = {frame: cap.frame_state(env, frame) for frame in frames}
        valid_set = set(frames)

        def window_count(lo: int, hi: int, pred) -> tuple[int, int, int]:
            observed = [frame for frame in range(lo, hi + 1) if frame in valid_set]
            hits = sum(1 for frame in observed if pred(states[frame]))
            complete = int(len(observed) == (hi - lo + 1))
            return hits, len(observed), complete

        both_force = lambda st: float(st["meas_flag"][LEFT]) >= 0.5 and float(st["meas_flag"][RIGHT]) >= 0.5
        both_ref = lambda st: int(st["ref_flag"][LEFT]) == 1 and int(st["ref_flag"][RIGHT]) == 1
        none_force = lambda st: float(st["meas_flag"][LEFT]) < 0.5 and float(st["meas_flag"][RIGHT]) < 0.5
        none_ref = lambda st: int(st["ref_flag"][LEFT]) == 0 and int(st["ref_flag"][RIGHT]) == 0

        ds_hits, ds_obs, ds_complete = window_count(27, 39, both_force)
        ds_ref, _, _ = window_count(27, 39, both_ref)
        air_hits, air_obs, air_complete = window_count(41, 45, none_force)
        air_ref, _, _ = window_count(41, 45, none_ref)

        if 32 in valid_set and 45 in valid_set:
            pelvis_rise = float(states[45]["meas_link"][PELVIS, 2] - states[32]["meas_link"][PELVIS, 2])
            pelvis_rise_ref = float(states[45]["ref_link"][PELVIS, 2] - states[32]["ref_link"][PELVIS, 2])
        else:
            pelvis_rise = None
            pelvis_rise_ref = None

        # Frame 0 measured contact is unmeasured zeros; flight starts at frame 1.
        flight_frames = [frame for frame in frames if frame >= 1]
        flight_flags = [none_force(states[frame]) for frame in flight_frames]
        flight_len, flight_i0, flight_i1 = longest_run(flight_flags)
        flight_start = flight_frames[flight_i0] if flight_i0 is not None else None
        flight_end = flight_frames[flight_i1] if flight_i1 is not None else None

        land_frame = None
        stable = 0
        if flight_end is not None:
            run = 0
            run_start = None
            for frame in frames:
                if frame <= flight_end:
                    continue
                both_on = on_box(states[frame], LEFT, obstacle) and on_box(states[frame], RIGHT, obstacle)
                if both_on:
                    if run == 0:
                        run_start = frame
                    run += 1
                    if run >= LAND_HOLD:
                        land_frame = run_start
                        stable = 1
                        break
                else:
                    run = 0
                    run_start = None

        impulse_l = 0.0
        impulse_r = 0.0
        peak_l = 0.0
        peak_r = 0.0
        force_match = 1
        force_frames = 0
        vz_peak = None
        for frame in frames:
            st = states[frame]
            if frame >= 1:
                fz_l = foot_force(st, LEFT)
                fz_r = foot_force(st, RIGHT)
                pred_l = int(fz_l > FORCE_N)
                pred_r = int(fz_r > FORCE_N)
                if (pred_l, pred_r) != (int(float(st["meas_flag"][LEFT]) >= 0.5), int(float(st["meas_flag"][RIGHT]) >= 0.5)):
                    force_match = 0
                force_frames += 1
                impulse_l += foot_impulse(st, LEFT, cap.physics_dt) or 0.0
                impulse_r += foot_impulse(st, RIGHT, cap.physics_dt) or 0.0
                peak_l = max(peak_l, fz_l or 0.0)
                peak_r = max(peak_r, fz_r or 0.0)
            vz = float(st["qvel"][2])
            vz_peak = vz if vz_peak is None else max(vz_peak, vz)
            left_knee = knee_values(cap, st, ref_q, LEFT_KNEE)
            right_knee = knee_values(cap, st, ref_q, RIGHT_KNEE)
            frame_rows.append(
                {
                    "node": node,
                    "episode": env,
                    "env": env,
                    "frame": frame,
                    "time_s": f"{frame / FPS:.2f}",
                    "ref_frame_local": st["local"],
                    "valid": 1,
                    "ref_flag_left": int(st["ref_flag"][LEFT]),
                    "ref_flag_right": int(st["ref_flag"][RIGHT]),
                    "meas_flag_left": int(float(st["meas_flag"][LEFT]) >= 0.5),
                    "meas_flag_right": int(float(st["meas_flag"][RIGHT]) >= 0.5),
                    "fz_left_n": fmt(foot_force(st, LEFT)),
                    "fz_right_n": fmt(foot_force(st, RIGHT)),
                    "impulse_left_ns": fmt(foot_impulse(st, LEFT, cap.physics_dt)),
                    "impulse_right_ns": fmt(foot_impulse(st, RIGHT, cap.physics_dt)),
                    "cp_found_left": fmt(None if st["found"] is None else float(st["found"][LEFT])),
                    "cp_found_right": fmt(None if st["found"] is None else float(st["found"][RIGHT])),
                    "ref_pelvis_z": f"{float(st['ref_link'][PELVIS, 2]):.6f}",
                    "meas_pelvis_z": f"{float(st['meas_link'][PELVIS, 2]):.6f}",
                    "meas_pelvis_vz": f"{float(st['qvel'][2]):.6f}",
                    "ref_left_z": f"{float(st['ref_link'][LEFT, 2]):.6f}",
                    "ref_right_z": f"{float(st['ref_link'][RIGHT, 2]):.6f}",
                    "meas_left_x": f"{float(st['meas_link'][LEFT, 0]):.6f}",
                    "meas_left_y": f"{float(st['meas_link'][LEFT, 1]):.6f}",
                    "meas_left_z": f"{float(st['meas_link'][LEFT, 2]):.6f}",
                    "meas_right_x": f"{float(st['meas_link'][RIGHT, 0]):.6f}",
                    "meas_right_y": f"{float(st['meas_link'][RIGHT, 1]):.6f}",
                    "meas_right_z": f"{float(st['meas_link'][RIGHT, 2]):.6f}",
                    "left_on_box": int(on_box(st, LEFT, obstacle)) if frame >= 1 else 0,
                    "right_on_box": int(on_box(st, RIGHT, obstacle)) if frame >= 1 else 0,
                    "left_knee_ref": f"{left_knee['ref']:.6f}",
                    "left_knee_target": fmt(left_knee["target"]),
                    "left_knee_ctrl": fmt(left_knee["ctrl"]),
                    "left_knee_meas": f"{left_knee['meas']:.6f}",
                    "right_knee_ref": f"{right_knee['ref']:.6f}",
                    "right_knee_target": fmt(right_knee["target"]),
                    "right_knee_ctrl": fmt(right_knee["ctrl"]),
                    "right_knee_meas": f"{right_knee['meas']:.6f}",
                }
            )

        def knee_at(frame: int, joint: int, key: str) -> str:
            if frame not in valid_set:
                return "NONE"
            return fmt(knee_values(cap, states[frame], ref_q, joint)[key])

        def foot_at(frame: int, body: int, axis: int) -> str:
            if frame not in valid_set:
                return "NONE"
            return f"{float(states[frame]['meas_link'][body, axis]):.6f}"

        episode_rows.append(
            {
                "node": node,
                "episode": env,
                "env": env,
                "n_valid_frames": len(frames),
                "first_frame": frames[0],
                "last_frame": frames[-1],
                "padded": 0,
                "survive": score["survive"],
                "success": score["success"],
                "strict_success": score["strict_success"],
                "term_step": score["term_step"],
                "term_frame": score["term_frame"],
                "term_reasons": score["term_reasons"],
                "final_xy": score["final_xy"],
                "max_xy": score["max_xy"],
                "maxdev": score["maxdev"],
                "double_support_force_27_39": ds_hits,
                "double_support_ref_27_39": ds_ref,
                "window_27_39_observed": ds_obs,
                "window_27_39_complete": ds_complete,
                "pelvis_rise_f45_minus_f32_m": fmt(pelvis_rise),
                "pelvis_rise_ref_f45_minus_f32_m": fmt(pelvis_rise_ref),
                "double_air_force_41_45": air_hits,
                "double_air_ref_41_45": air_ref,
                "window_41_45_observed": air_obs,
                "window_41_45_complete": air_complete,
                "flight_frames": flight_len,
                "flight_start": fmt(flight_start),
                "flight_end": fmt(flight_end),
                "stable_box_landing": stable,
                "stable_box_landing_frame": fmt(land_frame),
                "impulse_left_ns": f"{impulse_l:.6f}",
                "impulse_right_ns": f"{impulse_r:.6f}",
                "peak_fz_left_n": f"{peak_l:.6f}",
                "peak_fz_right_n": f"{peak_r:.6f}",
                "force_flag_match": force_match,
                "force_frames_checked": force_frames,
                "pelvis_vz_peak": fmt(vz_peak),
                "pelvis_vz_f32": fmt(None if 32 not in valid_set else float(states[32]["qvel"][2])),
                "pelvis_vz_f45": fmt(None if 45 not in valid_set else float(states[45]["qvel"][2])),
                "right_knee_ref_f32": knee_at(32, RIGHT_KNEE, "ref"),
                "right_knee_target_f32": knee_at(32, RIGHT_KNEE, "target"),
                "right_knee_meas_f32": knee_at(32, RIGHT_KNEE, "meas"),
                "left_knee_ref_f32": knee_at(32, LEFT_KNEE, "ref"),
                "left_knee_target_f32": knee_at(32, LEFT_KNEE, "target"),
                "left_knee_meas_f32": knee_at(32, LEFT_KNEE, "meas"),
                "meas_left_z_f45": foot_at(45, LEFT, 2),
                "meas_right_z_f45": foot_at(45, RIGHT, 2),
                "meas_left_y_f45": foot_at(45, LEFT, 1),
                "meas_right_y_f45": foot_at(45, RIGHT, 1),
            }
        )

    official = official_clip(cap.eval)
    recomputed = {
        "survive": sum(row["survive"] for row in scores) / EPISODES,
        "success": sum(row["success"] for row in scores) / EPISODES,
        "strict_success": sum(row["strict_success"] for row in scores) / EPISODES,
    }
    score_match = (
        official["success"] is not None
        and abs(float(official["success"]) - recomputed["success"]) < 1e-6
        and abs(float(official["strict_success"]) - recomputed["strict_success"]) < 1e-6
        and abs(float(official["survive"]) - recomputed["survive"]) < 1e-6
    )
    node_dir = out_dir / "nodes" / node
    write_csv(node_dir / "episodes.csv", episode_rows, list(episode_rows[0].keys()))
    write_csv_gz(node_dir / "frames.csv.gz", frame_rows, list(frame_rows[0].keys()))
    summary = {
        "node": node,
        "official": official,
        "recomputed": recomputed,
        "score_match": score_match,
        "episodes": episode_rows,
        "n_frame_rows": len(frame_rows),
        "padded": 0,
    }
    (node_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return {"capture": cap, "summary": summary, "frames": frame_rows, "episodes": episode_rows}


def common_valid(results: dict[str, dict]) -> dict[int, list[int]]:
    common = {}
    for env in range(EPISODES):
        sets = []
        for payload in results.values():
            frames = [int(row["frame"]) for row in payload["frames"] if int(row["episode"]) == env]
            sets.append(set(frames))
        common[env] = sorted(set.intersection(*sets)) if sets else []
    return common


def plot_curves(results: dict[str, dict], ref_q_unused, out_dir: Path, motion, contacts) -> None:
    curve_dir = out_dir / "curves"
    curve_dir.mkdir(parents=True, exist_ok=True)
    ref_z = np.asarray(motion["base_pos_w"][:, 2], dtype=np.float64)
    ref_knee = np.asarray(motion["joint_pos"][:, RIGHT_KNEE], dtype=np.float64)
    ref_flag = np.asarray(contacts["contact_flag"])
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    t_ref = np.arange(len(ref_z)) / FPS
    axes[0].plot(t_ref, ref_z, color="black", label="reference")
    axes[1].plot(t_ref, ref_knee, color="black", label="reference")
    both_ref = (ref_flag[:, 3] & ref_flag[:, 4]).astype(float)
    axes[2].plot(t_ref, both_ref, color="black", label="reference marker")
    for node, payload in results.items():
        rows = [row for row in payload["frames"] if int(row["episode"]) == 0]
        t = [int(row["frame"]) / FPS for row in rows]
        axes[0].plot(t, [float(row["meas_pelvis_z"]) for row in rows], label=node)
        axes[1].plot(t, [float(row["right_knee_meas"]) for row in rows], label=node)
        both = [
            1.0 if int(row["meas_flag_left"]) and int(row["meas_flag_right"]) else 0.0
            for row in rows
        ]
        axes[2].plot(t, both, label=f"{node} force")
    axes[0].set_ylabel("pelvis z m")
    axes[1].set_ylabel("right knee rad")
    axes[2].set_ylabel("both feet contact")
    axes[2].set_xlabel("time s")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(curve_dir / "ep0_pelvis_knee_contact.png", dpi=120)
    plt.close(fig)


def render_keyframes(results: dict[str, dict], out_dir: Path, motion) -> dict:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    import mujoco
    import yaml
    from OpenGL import GL
    from PIL import Image, ImageDraw, ImageFont

    spec = mujoco.MjSpec.from_file(str(DATA / "robot/g1_acp_23dof_simplified.xml"))
    spec.meshdir = str(DATA / "robot/meshes")
    terrain = spec.worldbody.add_body(name="terrain")
    enum = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
    for entry in yaml.safe_load(TERRAIN_FILE.read_text()):
        size = [float(v) for v in entry["size"]]
        size = (size + [0.0, 0.0, 0.0])[:3]
        terrain.add_geom(
            type=enum[entry["type"]],
            size=size,
            pos=[float(v) for v in entry["pos"]],
            quat=[float(v) for v in entry.get("quat", [1, 0, 0, 0])],
            rgba=[0.62, 0.64, 0.68, 1.0],
            group=0,
        )
    model = spec.compile()
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=360, width=480)
    renderer.update_scene(data)
    ctx = renderer._gl_context
    if hasattr(ctx, "make_current"):
        ctx.make_current()
    gl_renderer = GL.glGetString(GL.GL_RENDERER)
    gl_renderer = gl_renderer.decode() if isinstance(gl_renderer, bytes) else str(gl_renderer)
    if "llvmpipe" not in gl_renderer and "softpipe" not in gl_renderer and "swrast" not in gl_renderer:
        renderer.close()
        raise SystemExit(f"refusing non-software GL renderer: {gl_renderer}")

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 16) if Path(font_path).is_file() else ImageFont.load_default()
    key_dir = out_dir / "keyframes"
    key_dir.mkdir(parents=True, exist_ok=True)
    records = []

    def pose_image(qpos_local: np.ndarray, title: str, lookat: np.ndarray, azimuth: float):
        q = np.zeros(model.nq)
        q[:] = qpos_local[: model.nq]
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = lookat
        camera.distance = 2.6
        camera.elevation = -12.0
        camera.azimuth = azimuth
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        canvas = Image.fromarray(image).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((4, 4, 300, 32), fill=(255, 255, 255))
        draw.text((10, 8), title, fill=(0, 0, 0), font=font)
        return np.asarray(canvas)

    # Episode 0 only, same camera locked to the reference pelvis.
    for frame in KEY_FRAMES:
        local = frame
        if local >= motion["base_pos_w"].shape[0]:
            continue
        ref_q = np.zeros(model.nq)
        ref_q[0:3] = motion["base_pos_w"][local]
        ref_q[3:7] = motion["base_quat_w"][local]
        ref_q[7:] = motion["joint_pos"][local]
        lookat = np.asarray(motion["base_pos_w"][local], dtype=np.float64)
        azimuth = math.degrees(yaw_of(motion["base_quat_w"][local])) + 90.0
        panels = [("reference", pose_image(ref_q, f"ref f{frame}", lookat, azimuth))]
        for node, payload in results.items():
            cap = payload["capture"]
            frames = cap.valid_frames(0)
            if frame not in frames:
                records.append({"frame": frame, "node": node, "status": "MISSING"})
                continue
            state = cap.frame_state(0, frame)
            panels.append((node, pose_image(state["qpos"], f"{node} f{frame}", lookat, azimuth)))
            records.append({"frame": frame, "node": node, "status": "OK"})
        width = panels[0][1].shape[1]
        height = panels[0][1].shape[0]
        sheet = np.zeros((height, width * len(panels), 3), dtype=np.uint8)
        for i, (_, image) in enumerate(panels):
            sheet[:, i * width : (i + 1) * width] = image
        Image.fromarray(sheet).save(key_dir / f"ep0_f{frame:03d}.png")
    renderer.close()
    meta = {"gl_renderer": gl_renderer, "frames": list(KEY_FRAMES), "records": records, "camera": "locked to reference pelvis"}
    (key_dir / "keyframes.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def run_analysis(eval_root: Path, out_dir: Path, nodes: tuple[str, ...], render: bool) -> dict:
    check_state()
    ready = readiness(eval_root, nodes)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "readiness.json").write_text(json.dumps(ready, indent=2) + "\n")
    if not ready["ready_nodes"]:
        return {"ok": False, "reason": "no_ready_nodes", "readiness": ready}
    motion = np.load(MOTION_FILE)
    contacts = np.load(CONTACT_FILE)
    ref_q = np.asarray(motion["joint_pos"], dtype=np.float64)
    _, obstacle = load_boxes()
    results = {}
    for node in ready["ready_nodes"]:
        results[node] = analyze_node(node, eval_root / node, out_dir, ref_q, obstacle)
    common = common_valid(results)
    common_rows = []
    for env, frames in common.items():
        common_rows.append(
            {
                "episode": env,
                "n_common_frames": len(frames),
                "first_frame": frames[0] if frames else "NONE",
                "last_frame": frames[-1] if frames else "NONE",
                "padded": 0,
                "frames": " ".join(str(frame) for frame in frames),
            }
        )
    write_csv(out_dir / "common_frames.csv", common_rows, list(common_rows[0].keys()))
    plot_curves(results, ref_q, out_dir, motion, contacts)
    key_meta = None
    if render:
        key_meta = render_keyframes(results, out_dir, motion)
    summary = {
        "ready_nodes": ready["ready_nodes"],
        "missing_nodes": ready["missing_nodes"],
        "score_match": {node: results[node]["summary"]["score_match"] for node in results},
        "official": {node: results[node]["summary"]["official"] for node in results},
        "recomputed": {node: results[node]["summary"]["recomputed"] for node in results},
        "common_frames": {str(env): len(frames) for env, frames in common.items()},
        "padded": 0,
        "keyframes": None if key_meta is None else key_meta["gl_renderer"],
        "definitions": {
            "valid_frame": "frame 0 plus post-step frames while the episode is active, including the terminal pre-reset frame",
            "padding": "absent frames are omitted, not filled",
            "double_support": "both feet meas_flag, |Fz|>1N; reference marker counted separately",
            "flight": "longest consecutive valid frames from frame 1 with both feet force flags off",
            "stable_box_landing": f"after that flight, both feet on obstacle top for {LAND_HOLD} consecutive valid frames",
            "impulse": "sum of substep |Fz| times physics_dt; captured contact Fz is negative",
            "success_strict": "recomputed from capture with robust xy_end 0.5, xy_max 1.0, strict_eps 0.35; official rates remain robust_eval.json",
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return {"ok": True, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", default=str(EVAL_ROOT))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--nodes", default=",".join(DEFAULT_NODES))
    parser.add_argument("--check-ready", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    nodes = tuple(item for item in args.nodes.split(",") if item)
    eval_root = Path(args.eval_root)
    out_dir = Path(args.out)
    if args.check_ready:
        check_state()
        ready = readiness(eval_root, nodes)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "readiness.json").write_text(json.dumps(ready, indent=2) + "\n")
        print(json.dumps(ready, indent=2))
        return
    result = run_analysis(eval_root, out_dir, nodes, render=not args.no_render)
    print(json.dumps({k: result[k] for k in result if k != "summary"}, indent=2))
    if not result.get("ok"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
