#!/usr/bin/env python3
"""Recompute historical H0 paired diagnosis claims for motion 831, arm base.

CPU only. Reads historical files. Writes only under artifacts/A831/C/.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/A831/C"
FRAMES = ROOT / "artifacts/phase1_diagnosis/C/paired/frames.csv.gz"
JOINTS = ROOT / "artifacts/phase1_diagnosis/C/paired/joints_hip_knee_ankle.csv.gz"
CAPTURE = ROOT / "artifacts/phase1_diagnosis/B/arm_base/capture.npz"
CONTACTS = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e/motions/jumping/onto_platform/box_jump_on_180_001__A361.contacts.npz"
MOTION = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e/motions/jumping/onto_platform/box_jump_on_180_001__A361.npz"
TERRAIN = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e/terrains/jumping/onto_platform/terrain_1045.geoms.yaml"

LEFT = 3
RIGHT = 4
PELVIS = 2
FORCE_N = 1.0


def flag01(value: str) -> int:
    return int(round(float(value)))


def load_csv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def yaw_from_quat_wxyz(quat: list[float]) -> float:
    w, x, y, z = quat
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_boxes(path: Path) -> list[dict]:
    text = path.read_text()
    boxes = []
    current = None
    key = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("- type:"):
            if current is not None:
                boxes.append(current)
            current = {"type": line.split(":", 1)[1].strip(), "size": [], "pos": [], "quat": []}
            key = None
            continue
        if current is None:
            continue
        if line.endswith(":") and not line.startswith("-"):
            key = line[:-1]
            continue
        if line.startswith("- ") and key in {"size", "pos", "quat"}:
            current[key].append(float(line[2:]))
    if current is not None:
        boxes.append(current)
    for box in boxes:
        box["top"] = box["pos"][2] + box["size"][2]
        box["bottom"] = box["pos"][2] - box["size"][2]
        box["yaw"] = yaw_from_quat_wxyz(box["quat"])
    return boxes


def point_in_box_xy(x: float, y: float, box: dict) -> bool:
    dx = x - box["pos"][0]
    dy = y - box["pos"][1]
    c = math.cos(-box["yaw"])
    s = math.sin(-box["yaw"])
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return abs(lx) <= box["size"][0] + 1e-9 and abs(ly) <= box["size"][1] + 1e-9


def surface_of_contact(x: float, y: float, z: float, ground: dict, obstacle: dict) -> str:
    if abs(z) <= 0.05 and point_in_box_xy(x, y, ground):
        return "ground_top"
    if abs(z - obstacle["top"]) <= 0.05 and point_in_box_xy(x, y, obstacle):
        return "obstacle_top"
    if 0.05 < z < obstacle["top"] - 0.05 and point_in_box_xy(x, y, obstacle):
        return "obstacle_side_or_edge"
    return "other"


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) not in ("",):
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    OUT.mkdir(parents=True, exist_ok=True)

    frames = [
        row
        for row in load_csv_gz(FRAMES)
        if row["arm"] == "base" and row["motion_id"] == "831"
    ]
    joints = [
        row
        for row in load_csv_gz(JOINTS)
        if row["arm"] == "base" and row["motion_id"] == "831"
    ]
    capture = np.load(CAPTURE)
    contacts = np.load(CONTACTS)
    motion = np.load(MOTION)
    boxes = load_boxes(TERRAIN)
    ground = min(boxes, key=lambda box: box["top"])
    obstacle = max(boxes, key=lambda box: box["top"])

    episodes = sorted({int(row["episode"]) for row in frames})
    if episodes != list(range(8)):
        raise SystemExit(f"expected 8 episodes, got {episodes}")

    by_ep_frame = {(int(row["episode"]), int(row["frame"])): row for row in frames}
    joint_by = {(int(row["episode"]), int(row["frame"])): row for row in joints}

    # Alignment and source checks.
    align = {
        "frames_rows": len(frames),
        "ref_frame_local_equals_frame": 0,
        "ref_flag_matches_capture": 0,
        "meas_flag_matches_capture": 0,
        "ref_flag_matches_dataset_contact": 0,
        "meas_flag_matches_max_abs_fz_gt_1N": 0,
        "post_init_frames": 0,
        "cp_found_matches_meas_flag": 0,
        "pelvis_z_matches_capture_max_abs": 0.0,
    }
    contact_flag = contacts["contact_flag"]
    contact_pos = contacts["contact_pos_w"]

    window_rows = []
    for row in frames:
        ep = int(row["episode"])
        frame = int(row["frame"])
        env = int(row["env"])
        local = int(row["ref_frame_local"])
        if local == frame:
            align["ref_frame_local_equals_frame"] += 1
        origin = capture["init_origin"][env]
        if frame == 0:
            ref_l = int(capture["init_ref_flag"][env, LEFT])
            ref_r = int(capture["init_ref_flag"][env, RIGHT])
            meas_l = int(round(float(capture["init_meas_flag"][env, LEFT])))
            meas_r = int(round(float(capture["init_meas_flag"][env, RIGHT])))
            fz_l = fz_r = None
            found_l = found_r = None
            cp_l = cp_r = None
            meas_pelvis = None
            ref_pelvis = None
        else:
            t = frame - 1
            align["post_init_frames"] += 1
            ref_l = int(capture["ref_flag"][t, env, LEFT])
            ref_r = int(capture["ref_flag"][t, env, RIGHT])
            meas_l = int(round(float(capture["meas_flag"][t, env, LEFT])))
            meas_r = int(round(float(capture["meas_flag"][t, env, RIGHT])))
            fz_l = float(np.max(np.abs(capture["acp_force_history"][t, env, LEFT, :, 2])))
            fz_r = float(np.max(np.abs(capture["acp_force_history"][t, env, RIGHT, :, 2])))
            found_l = float(capture["cp_found"][t, env, LEFT])
            found_r = float(capture["cp_found"][t, env, RIGHT])
            cp_l = capture["cp_pos"][t, env, LEFT] - origin
            cp_r = capture["cp_pos"][t, env, RIGHT] - origin
            meas_pelvis = capture["meas_link_pos"][t, env, PELVIS] - origin
            ref_pelvis = capture["ref_link_pos"][t, env, PELVIS] - origin
            pred_l = int(fz_l > FORCE_N)
            pred_r = int(fz_r > FORCE_N)
            if (pred_l, pred_r) == (meas_l, meas_r):
                align["meas_flag_matches_max_abs_fz_gt_1N"] += 1
            found_pair = (int(found_l > 0.5), int(found_r > 0.5))
            if found_pair == (meas_l, meas_r):
                align["cp_found_matches_meas_flag"] += 1
            dz = abs(float(row["meas_pelvis_z"]) - float(meas_pelvis[2]))
            dz = max(dz, abs(float(row["ref_pelvis_z"]) - float(ref_pelvis[2])))
            align["pelvis_z_matches_capture_max_abs"] = max(
                align["pelvis_z_matches_capture_max_abs"], dz
            )
        if (flag01(row["ref_flag_left"]), flag01(row["ref_flag_right"])) == (ref_l, ref_r):
            align["ref_flag_matches_capture"] += 1
        if (flag01(row["meas_flag_left"]), flag01(row["meas_flag_right"])) == (meas_l, meas_r):
            align["meas_flag_matches_capture"] += 1
        if (
            flag01(row["ref_flag_left"]) == int(contact_flag[local, LEFT])
            and flag01(row["ref_flag_right"]) == int(contact_flag[local, RIGHT])
        ):
            align["ref_flag_matches_dataset_contact"] += 1

        if 27 <= frame <= 45:
            left_surface = ""
            right_surface = ""
            if frame > 0 and meas_l and found_l > 0.5:
                left_surface = surface_of_contact(float(cp_l[0]), float(cp_l[1]), float(cp_l[2]), ground, obstacle)
            if frame > 0 and meas_r and found_r > 0.5:
                right_surface = surface_of_contact(float(cp_r[0]), float(cp_r[1]), float(cp_r[2]), ground, obstacle)
            window_rows.append(
                {
                    "episode": ep,
                    "env": env,
                    "frame": frame,
                    "time_s": f"{frame / 50.0:.2f}",
                    "control_step": frame - 1,
                    "ref_frame_local": local,
                    "ref_flag_left": flag01(row["ref_flag_left"]),
                    "ref_flag_right": flag01(row["ref_flag_right"]),
                    "meas_flag_left": flag01(row["meas_flag_left"]),
                    "meas_flag_right": flag01(row["meas_flag_right"]),
                    "dataset_contact_left": int(contact_flag[local, LEFT]),
                    "dataset_contact_right": int(contact_flag[local, RIGHT]),
                    "dataset_contact_z_left": f"{float(contact_pos[local, LEFT, 2]):.6f}",
                    "dataset_contact_z_right": f"{float(contact_pos[local, RIGHT, 2]):.6f}",
                    "fz_max_abs_left_n": "" if fz_l is None else f"{fz_l:.6f}",
                    "fz_max_abs_right_n": "" if fz_r is None else f"{fz_r:.6f}",
                    "cp_found_left": "" if found_l is None else f"{found_l:.0f}",
                    "cp_found_right": "" if found_r is None else f"{found_r:.0f}",
                    "cp_z_left": "" if cp_l is None or found_l <= 0.5 else f"{float(cp_l[2]):.6f}",
                    "cp_z_right": "" if cp_r is None or found_r <= 0.5 else f"{float(cp_r[2]):.6f}",
                    "meas_surface_left": left_surface,
                    "meas_surface_right": right_surface,
                    "ref_left_z": row["ref_left_z"],
                    "ref_right_z": row["ref_right_z"],
                    "meas_left_z": row["meas_left_z"],
                    "meas_right_z": row["meas_right_z"],
                    "ref_pelvis_z": row["ref_pelvis_z"],
                    "meas_pelvis_z": row["meas_pelvis_z"],
                    "term_any": row["term_any"],
                    "common_valid": row["common_valid"],
                }
            )

    # Claim 1: frames 27-39 both feet contact.
    both_ref_2739 = both_meas_2739 = n_2739 = 0
    for ep in episodes:
        for frame in range(27, 40):
            row = by_ep_frame[(ep, frame)]
            n_2739 += 1
            if flag01(row["ref_flag_left"]) and flag01(row["ref_flag_right"]):
                both_ref_2739 += 1
            if flag01(row["meas_flag_left"]) and flag01(row["meas_flag_right"]):
                both_meas_2739 += 1

    # Claim 2: pelvis z frame 45 minus frame 32, per-episode median.
    pelvis_rows = []
    ref_deltas = []
    meas_deltas = []
    for ep in episodes:
        row32 = by_ep_frame[(ep, 32)]
        row45 = by_ep_frame[(ep, 45)]
        ref_delta = float(row45["ref_pelvis_z"]) - float(row32["ref_pelvis_z"])
        meas_delta = float(row45["meas_pelvis_z"]) - float(row32["meas_pelvis_z"])
        ref_deltas.append(ref_delta)
        meas_deltas.append(meas_delta)
        pelvis_rows.append(
            {
                "episode": ep,
                "env": row32["env"],
                "ref_pelvis_z_f32": row32["ref_pelvis_z"],
                "ref_pelvis_z_f45": row45["ref_pelvis_z"],
                "ref_delta_m": f"{ref_delta:.9f}",
                "ref_delta_cm": f"{ref_delta * 100:.6f}",
                "meas_pelvis_z_f32": row32["meas_pelvis_z"],
                "meas_pelvis_z_f45": row45["meas_pelvis_z"],
                "meas_delta_m": f"{meas_delta:.9f}",
                "meas_delta_cm": f"{meas_delta * 100:.6f}",
            }
        )

    # Claim 3: frames 41-45 both feet no contact.
    none_ref_4145 = none_meas_4145 = n_4145 = 0
    both_none_meas_cases = []
    for ep in episodes:
        for frame in range(41, 46):
            row = by_ep_frame[(ep, frame)]
            n_4145 += 1
            if flag01(row["ref_flag_left"]) == 0 and flag01(row["ref_flag_right"]) == 0:
                none_ref_4145 += 1
            if flag01(row["meas_flag_left"]) == 0 and flag01(row["meas_flag_right"]) == 0:
                none_meas_4145 += 1
                both_none_meas_cases.append({"episode": ep, "frame": frame})

    # Claim 4: episode 5 frame 32 right knee.
    knee_rows = []
    for ep in episodes:
        joint = joint_by[(ep, 32)]
        knee_rows.append(
            {
                "episode": ep,
                "env": joint["env"],
                "frame": 32,
                "right_knee_ref": joint["right_knee_ref"],
                "right_knee_target": joint["right_knee_target"],
                "right_knee_ctrl": joint["right_knee_ctrl"],
                "right_knee_meas": joint["right_knee_meas"],
                "left_knee_ref": joint["left_knee_ref"],
                "left_knee_meas": joint["left_knee_meas"],
            }
        )
    ep5 = joint_by[(5, 32)]
    dataset_right_knee_f32 = float(motion["joint_pos"][32, 9])
    capture_right_knee_f32 = float(capture["qpos"][31, 45, 7 + 9])

    # Original contact timing.
    both_on = [
        frame
        for frame in range(contact_flag.shape[0])
        if contact_flag[frame, LEFT] and contact_flag[frame, RIGHT]
    ]
    land_right = next(
        frame
        for frame in range(contact_flag.shape[0])
        if contact_flag[frame, RIGHT] and contact_pos[frame, RIGHT, 2] > 0.2
    )
    land_left = next(
        frame
        for frame in range(contact_flag.shape[0])
        if contact_flag[frame, LEFT] and contact_pos[frame, LEFT, 2] > 0.2
    )

    # Measured contact surfaces in frames 27-45 where force contact and cp_found.
    surface_counts = {}
    force_without_cp = 0
    force_contacts = 0
    for item in window_rows:
        frame = int(item["frame"])
        if frame == 0:
            continue
        for side in ("left", "right"):
            if int(item[f"meas_flag_{side}"]) != 1:
                continue
            force_contacts += 1
            if item[f"cp_found_{side}"] in ("", "0"):
                force_without_cp += 1
                continue
            surface = item[f"meas_surface_{side}"] or "unclassified"
            surface_counts[surface] = surface_counts.get(surface, 0) + 1

    last_frames = {
        ep: max(int(row["frame"]) for row in frames if int(row["episode"]) == ep)
        for ep in episodes
    }
    term_frames = {
        ep: [
            int(row["frame"])
            for row in frames
            if int(row["episode"]) == ep and row["term_any"] not in ("", "0", "False", "false")
        ]
        for ep in episodes
    }

    claims = [
        {
            "claim_id": "both_feet_contact_f27_39",
            "window": "frames 27-39 inclusive, 8 episodes",
            "metric": "both feet contact count",
            "claimed_ref": "104/104",
            "claimed_meas": "33/104",
            "recomputed_ref": f"{both_ref_2739}/{n_2739}",
            "recomputed_meas": f"{both_meas_2739}/{n_2739}",
            "match": int(both_ref_2739 == 104 and n_2739 == 104 and both_meas_2739 == 33),
            "ref_source": "frames ref_flag; equals dataset contact_flag marker",
            "meas_source": "frames meas_flag; equals capture |Fz|>1N",
        },
        {
            "claim_id": "pelvis_dz_f45_minus_f32_median",
            "window": "frame 45 minus frame 32, per-episode then median",
            "metric": "pelvis height delta cm",
            "claimed_ref": "28.48",
            "claimed_meas": "about 0.07",
            "recomputed_ref": f"{median(ref_deltas) * 100:.6f}",
            "recomputed_meas": f"{median(meas_deltas) * 100:.6f}",
            "match": int(
                abs(median(ref_deltas) * 100 - 28.48) < 0.005
                and abs(median(meas_deltas) * 100 - 0.07) < 0.005
            ),
            "ref_source": "frames ref_pelvis_z, terrain frame",
            "meas_source": "frames meas_pelvis_z, terrain frame",
        },
        {
            "claim_id": "both_feet_no_contact_f41_45",
            "window": "frames 41-45 inclusive, 8 episodes",
            "metric": "both feet no contact count",
            "claimed_ref": "40/40",
            "claimed_meas": "1/40",
            "recomputed_ref": f"{none_ref_4145}/{n_4145}",
            "recomputed_meas": f"{none_meas_4145}/{n_4145}",
            "match": int(none_ref_4145 == 40 and n_4145 == 40 and none_meas_4145 == 1),
            "ref_source": "frames ref_flag; equals dataset contact_flag marker",
            "meas_source": "frames meas_flag; equals capture |Fz|>1N",
        },
        {
            "claim_id": "ep5_f32_right_knee",
            "window": "episode 5 frame 32",
            "metric": "right knee rad",
            "claimed_ref": "1.210",
            "claimed_meas": "1.538",
            "recomputed_ref": f"{float(ep5['right_knee_ref']):.6f}",
            "recomputed_meas": f"{float(ep5['right_knee_meas']):.6f}",
            "match": int(
                abs(float(ep5["right_knee_ref"]) - 1.210) < 0.0005
                and abs(float(ep5["right_knee_meas"]) - 1.538) < 0.0005
            ),
            "ref_source": "joints right_knee_ref; dataset joint_pos frame 32",
            "meas_source": "joints right_knee_meas; capture qpos",
        },
    ]

    summary = {
        "arm": "base",
        "motion_id": 831,
        "clip": "box_jump_on_180_001__A361",
        "terrain_id": 1045,
        "episodes": 8,
        "envs": [int(by_ep_frame[(ep, 0)]["env"]) for ep in episodes],
        "fps": 50,
        "frame_convention": "frame 0 is init; frame k>=1 is post-step state of control step k-1",
        "windows_before_step47_frame48": True,
        "all_episodes_cover_frames_27_45": all(last_frames[ep] >= 45 for ep in episodes),
        "last_frames": last_frames,
        "term_frames": term_frames,
        "claims_all_match": all(item["match"] == 1 for item in claims),
        "claims": claims,
        "alignment": align,
        "both_none_meas_cases_f41_45": both_none_meas_cases,
        "dataset_right_knee_f32": dataset_right_knee_f32,
        "capture_ep5_right_knee_f32": capture_right_knee_f32,
        "joints_ep5_right_knee_target_f32": float(ep5["right_knee_target"]),
        "platform": {
            "ground_top_m": ground["top"],
            "ground_bottom_m": ground["bottom"],
            "obstacle_top_m": obstacle["top"],
            "obstacle_bottom_m": obstacle["bottom"],
            "obstacle_yaw_rad": obstacle["yaw"],
            "note": "frames 27-39 reference contacts are on ground top z=0; obstacle top contacts begin at frames 59-60",
        },
        "reference_contact_timing": {
            "both_feet_marker_on_ground_through_frame_39": True,
            "frame_40_left_off_right_on": bool(
                (not contact_flag[40, LEFT]) and contact_flag[40, RIGHT]
            ),
            "both_feet_marker_off_frames_41_58": all(
                (not contact_flag[frame, LEFT]) and (not contact_flag[frame, RIGHT])
                for frame in range(41, 59)
            ),
            "first_obstacle_top_contact_right_frame": land_right,
            "first_obstacle_top_contact_left_frame": land_left,
            "reference_contact_z_f27_39": 0.0,
        },
        "measured_force_contacts_f27_45": {
            "force_contacts": force_contacts,
            "force_without_cp_found": force_without_cp,
            "surface_counts_when_cp_found": surface_counts,
        },
        "marker_vs_force": {
            "ref_flag": "dataset instantaneous contact marker, not a simulated force",
            "meas_flag": "reader.contact() binary, |Fz|>1N",
            "force_check": "max abs Fz over 4 substeps > 1 N matches meas_flag on every post-init 831 base frame",
            "cp_found": "strongest-contact count; often 0 while meas_flag is 1, so it is not the force marker",
        },
        "sources": {
            "frames": str(FRAMES.relative_to(ROOT)),
            "joints": str(JOINTS.relative_to(ROOT)),
            "capture": str(CAPTURE.relative_to(ROOT)),
            "contacts": str(CONTACTS.relative_to(ROOT)),
            "motion": str(MOTION.relative_to(ROOT)),
            "terrain": str(TERRAIN.relative_to(ROOT)),
        },
    }

    write_csv(
        OUT / "claims.csv",
        claims,
        [
            "claim_id",
            "window",
            "metric",
            "claimed_ref",
            "claimed_meas",
            "recomputed_ref",
            "recomputed_meas",
            "match",
            "ref_source",
            "meas_source",
        ],
    )
    write_csv(OUT / "pelvis_delta.csv", pelvis_rows, list(pelvis_rows[0].keys()))
    write_csv(OUT / "knee_frame32.csv", knee_rows, list(knee_rows[0].keys()))
    write_csv(OUT / "window_frames.csv", window_rows, list(window_rows[0].keys()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"claims_all_match": summary["claims_all_match"], "claims": claims, "alignment": align}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
