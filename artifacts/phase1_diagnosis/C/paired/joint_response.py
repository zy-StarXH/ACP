#!/usr/bin/env python3
"""Per-frame hip/knee/ankle command and response from existing paired captures.

CPU only. Reads B capture.npz and dataset reference joints. Writes under C/paired/.
Frame 0 is the initial state and has no step command. Later frames are post-step
pre-reset. The command of control step t is stored on frame t+1.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/phase1_diagnosis/C/paired"
B_DIR = ROOT / "artifacts/phase1_diagnosis/B"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
PAIRINGS = ROOT / "artifacts/phase1/eval/pairings_863.json"

JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
# Reference right-foot 5 cm rise frames from the paired trajectory report.
NECK = {829: 52, 831: 40}
MOTIONS = (67, 208, 418, 636, 829, 831)


def clip_files() -> dict[int, str]:
    payload = json.loads(PAIRINGS.read_text())
    return {int(r["motion_id"]): r["motion_file"] for r in payload["clips"] if int(r["motion_id"]) in MOTIONS}


def load_ref(motion_file: str, joint_names: list[str]) -> np.ndarray:
    with np.load(DATA / motion_file) as z:
        names = [str(n) for n in z["joint_names"].tolist()]
        q = np.asarray(z["joint_pos"], dtype=np.float64)
    if names != joint_names:
        raise SystemExit(f"joint order mismatch in {motion_file}")
    return q


def ctrl_position_index(meta: dict, joint_names: list[str]) -> list[int]:
    """Map each robot joint to the actuator position ctrl index."""
    names = meta["model"]["actuator_names"]
    ids = meta["model"]["actuator_ctrl_ids"]
    loc = {}
    for group_names, ctrl_ids in zip(names, ids):
        group_names = list(group_names)
        ctrl_ids = [int(v) for v in ctrl_ids]
        if len(ctrl_ids) < len(group_names):
            raise SystemExit("actuator ctrl ids shorter than joint names")
        # Position targets occupy the first len(group) ctrl slots of the group.
        for name, cid in zip(group_names, ctrl_ids[: len(group_names)]):
            loc[name] = cid
    missing = [n for n in joint_names if n not in loc]
    if missing:
        raise SystemExit(f"ctrl map missing {missing}")
    return [loc[n] for n in joint_names]


def episode_map(motion_ids: np.ndarray) -> dict[int, tuple[int, int]]:
    out = {}
    for mid in sorted(set(int(x) for x in motion_ids.tolist())):
        envs = [int(i) for i in np.flatnonzero(motion_ids == mid)]
        for ep, env in enumerate(envs):
            out[env] = (mid, ep)
    return out


def active_len(active_col: np.ndarray) -> int:
    idx = np.flatnonzero(active_col.astype(bool))
    if len(idx) == 0:
        return 0
    n = int(idx[-1] + 1)
    hole = np.flatnonzero(~active_col[:n].astype(bool))
    return int(hole[0]) if len(hole) else n


def main() -> None:
    files = clip_files()
    out_csv = OUT / "joints_hip_knee_ankle.csv.gz"
    fields = [
        "arm",
        "motion_id",
        "episode",
        "env",
        "frame",
        "control_step",
        "sample_kind",
        "ref_frame_local",
        "lag_max",
        "command_available",
    ]
    for jn in JOINTS:
        short = jn.replace("_joint", "")
        fields += [f"{short}_ref", f"{short}_target", f"{short}_ctrl", f"{short}_meas", f"{short}_target_minus_ref", f"{short}_meas_minus_target"]

    checks = {"arms": {}, "neck": {}}
    rows_written = 0
    with gzip.open(out_csv, "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for arm in ("base", "noise0"):
            meta = json.loads((B_DIR / f"arm_{arm}" / "capture_meta.json").read_text())
            joint_names = list(meta["model"]["robot_joint_names"])
            action_names = list(meta["model"]["action_target_names"])
            if joint_names != action_names or joint_names[:12] != list(JOINTS):
                raise SystemExit(f"{arm}: joint order mismatch")
            ctrl_idx = ctrl_position_index(meta, joint_names)
            refs = {mid: load_ref(files[mid], joint_names) for mid in MOTIONS}
            cap = np.load(B_DIR / f"arm_{arm}" / "capture.npz")
            emap = episode_map(cap["init_motion_id"])
            # ctrl map check on a lag-0 step if any, else skip
            lag0_err = None
            for t in range(min(5, cap["ctrl"].shape[0])):
                lags = cap["actuator_lags_all"][t]
                envs = np.flatnonzero(np.max(lags, axis=1) == 0)
                if len(envs):
                    env = int(envs[0])
                    pred = cap["ctrl"][t, env, ctrl_idx]
                    lag0_err = float(np.max(np.abs(pred - cap["joint_pos_target"][t, env])))
                    break
            checks["arms"][arm] = {
                "joint_names_match_action": True,
                "hip_knee_ankle_are_first_12": True,
                "ctrl_position_index": ctrl_idx,
                "lag0_ctrl_vs_target_max_abs": lag0_err,
                "qpos_joint_slice": "qpos[:, 7:30] matches robot_joint_names",
            }
            for env, (mid, ep) in emap.items():
                n_post = active_len(cap["active"][:, env])
                ref_q = refs[mid]
                # frame 0
                row = {k: "" for k in fields}
                row.update(
                    {
                        "arm": arm,
                        "motion_id": mid,
                        "episode": ep,
                        "env": env,
                        "frame": 0,
                        "control_step": -1,
                        "sample_kind": "init_pre_action",
                        "ref_frame_local": int(cap["init_frame_local"][env]),
                        "lag_max": "MISSING",
                        "command_available": 0,
                    }
                )
                ref = cap["init_ref_q"][env]
                meas = cap["init_qpos"][env, 7:]
                for i, jn in enumerate(JOINTS):
                    short = jn.replace("_joint", "")
                    row[f"{short}_ref"] = f"{float(ref[i]):.6g}"
                    row[f"{short}_target"] = "MISSING"
                    row[f"{short}_ctrl"] = "MISSING"
                    row[f"{short}_meas"] = f"{float(meas[i]):.6g}"
                    row[f"{short}_target_minus_ref"] = "MISSING"
                    row[f"{short}_meas_minus_target"] = "MISSING"
                writer.writerow(row)
                rows_written += 1
                for t in range(n_post):
                    local = int(cap["frame_local1"][t, env])
                    if local < 0 or local >= len(ref_q):
                        ref = np.full(23, np.nan)
                    else:
                        ref = ref_q[local]
                    target = cap["joint_pos_target"][t, env]
                    meas = cap["qpos"][t, env, 7:]
                    ctrl = cap["ctrl"][t, env, ctrl_idx]
                    lag = cap["actuator_lags_all"][t, env]
                    row = {
                        "arm": arm,
                        "motion_id": mid,
                        "episode": ep,
                        "env": env,
                        "frame": t + 1,
                        "control_step": t,
                        "sample_kind": "post_step_pre_reset",
                        "ref_frame_local": local,
                        "lag_max": int(np.max(lag)),
                        "command_available": 1,
                    }
                    for i, jn in enumerate(JOINTS):
                        short = jn.replace("_joint", "")
                        row[f"{short}_ref"] = f"{float(ref[i]):.6g}"
                        row[f"{short}_target"] = f"{float(target[i]):.6g}"
                        row[f"{short}_ctrl"] = f"{float(ctrl[i]):.6g}"
                        row[f"{short}_meas"] = f"{float(meas[i]):.6g}"
                        row[f"{short}_target_minus_ref"] = f"{float(target[i] - ref[i]):.6g}"
                        row[f"{short}_meas_minus_target"] = f"{float(meas[i] - target[i]):.6g}"
                    writer.writerow(row)
                    rows_written += 1

            # neck comparison, episode 0 and median over 8 episodes, base and noise0
            for mid, neck in NECK.items():
                key = f"{arm}_{mid}"
                checks["neck"][key] = summarize_neck(cap, emap, refs[mid], mid, neck, ctrl_idx)

    (OUT / "joint_order_check.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"rows": rows_written, "csv": str(out_csv)}, ensure_ascii=False))


def summarize_neck(cap, emap, ref_q, mid, neck, ctrl_idx) -> dict:
    """Compare reference, issued target, delayed ctrl, and measured joints around the neck frame."""
    focus = {
        "right_hip_pitch_joint": 6,
        "right_knee_joint": 9,
        "right_ankle_pitch_joint": 10,
        "left_knee_joint": 3,
    }
    episodes = []
    for env, (m, ep) in emap.items():
        if m != mid:
            continue
        n_post = active_len(cap["active"][:, env])
        item = {"episode": ep, "env": env, "n_post": n_post, "joints": {}}
        for name, ji in focus.items():
            samples = {}
            for label, frame in (("before", max(1, neck - 4)), ("neck", neck), ("after", min(n_post, neck + 4))):
                if frame < 1 or frame > n_post:
                    samples[label] = {"missing": True, "frame": frame}
                    continue
                t = frame - 1
                local = int(cap["frame_local1"][t, env])
                ref = float(ref_q[local, ji]) if 0 <= local < len(ref_q) else None
                target = float(cap["joint_pos_target"][t, env, ji])
                meas = float(cap["qpos"][t, env, ji + 7])
                ctrl = float(cap["ctrl"][t, env, ctrl_idx[ji]])
                samples[label] = {
                    "frame": frame,
                    "ref": ref,
                    "target": target,
                    "ctrl": ctrl,
                    "meas": meas,
                    "target_minus_ref": None if ref is None else target - ref,
                    "meas_minus_target": meas - target,
                    "meas_minus_ctrl": meas - ctrl,
                }
            item["joints"][name] = samples
        episodes.append(item)

    # Decision at the neck frame, right knee and right hip pitch.
    decisions = []
    for item in episodes:
        knee = item["joints"]["right_knee_joint"].get("neck") or {}
        hip = item["joints"]["right_hip_pitch_joint"].get("neck") or {}
        if knee.get("missing") or hip.get("missing") or knee.get("ref") is None:
            decisions.append({"episode": item["episode"], "label": "无法识别", "reason": "颈点帧不在该回合有效段"})
            continue
        # Command gap: issued target stays far from the reference change.
        knee_cmd = abs(knee["target_minus_ref"])
        hip_cmd = abs(hip["target_minus_ref"])
        knee_track = abs(knee["meas_minus_target"])
        hip_track = abs(hip["meas_minus_target"])
        if knee_cmd > 0.25 or hip_cmd > 0.25:
            label = "没下令"
            reason = "颈点处指令相对参考的差距大于 0.25 rad，实测更接近指令而不是参考"
        elif knee_track > 0.15 or hip_track > 0.15:
            label = "执行跟不上"
            reason = "指令已靠近参考，但实测相对指令的差距大于 0.15 rad"
        else:
            label = "指令与实测都接近参考"
            reason = "颈点处指令和实测相对参考的差距都不大"
        decisions.append(
            {
                "episode": item["episode"],
                "label": label,
                "reason": reason,
                "knee_target_minus_ref": knee["target_minus_ref"],
                "knee_meas_minus_target": knee["meas_minus_target"],
                "hip_target_minus_ref": hip["target_minus_ref"],
                "hip_meas_minus_target": hip["meas_minus_target"],
                "neck_frame": neck,
            }
        )
    return {"neck_frame": neck, "neck_definition": "参考右脚抬起 5 cm 的帧", "episodes": episodes, "decisions": decisions}


if __name__ == "__main__":
    main()
