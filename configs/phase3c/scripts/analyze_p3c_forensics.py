#!/usr/bin/env python3
"""Pure-CPU forensic trajectory & statistical analysis on archived Phase 2A/2B/3A/3B captures.

Role C — Task T2-C-Forensics.
Strictly read-only on all historical artifacts/experiments/code; writes only to:
  - artifacts/phase3c/T2_probe_wm/failure_episode_forensics.json
  - artifacts/phase3c/T2_probe_wm/failure_episode_forensics.md

Epistemic scope: Purely descriptive forensic localization of WHERE and HOW trajectories
diverge and fail on paired starting states. Makes NO causal attribution to auxiliary
gradient competition without controlled intervention.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

ACP_ROOT = Path("/root/gpufree-data/ACP")
LOCK_PATH = ACP_ROOT / "artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.json"
P3B_EVAL_DIR = ACP_ROOT / "artifacts/phase3b/T3_eval"
OUT_JSON = ACP_ROOT / "artifacts/phase3c/T2_probe_wm/failure_episode_forensics.json"
OUT_MD = ACP_ROOT / "artifacts/phase3c/T2_probe_wm/failure_episode_forensics.md"

ARMS_ORDER = ["B42-D", "D'42", "B42-H1024", "B43-D", "D'43", "B43-H1024"]
CONDITIONS = [
    "clean_f0_es42",
    "physics_only_clean_es42",
    "robust_es42",
    "robust_es43",
    "robust_es44",
]
ROBUST_CONDS = ["robust_es42", "robust_es43", "robust_es44"]

TARGET_CLIPS = {
    310: {"name": "rec_bones_jog_ff_loop_180_R_001__A067", "short": "c310 (jog_turn)", "num_frames": 169},
    62: {"name": "climb_58_04", "short": "c62 (climb_58)", "num_frames": 200},
    621: {"name": "multiterrain__gap_30cm_011_upright", "short": "c621 (gap_30cm)", "num_frames": 240},
    812: {"name": "come_up_50cm_box_R_001__A249", "short": "c812 (box_50cm)", "num_frames": 190},
}
UNSEEN_CLIPS = [674, 746, 829, 852]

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
FEET_IDX = (3, 4)
FOOT_POS_THRESH = 0.50
BASE_XY_THRESH = 0.50
BASE_Z_THRESH = 0.25
STRICT_Z_THRESH = 0.35
ACT_DIV_THRESH = 1e-4
QPOS_DIV_THRESH = 1e-2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, (np.floating, np.integer)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numpy scalar at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{i}]")


def summarize_dist(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def resolve_archive_paths() -> dict[tuple[str, str], dict[str, Any]]:
    with open(LOCK_PATH) as f:
        lock = json.load(f)

    archives: dict[tuple[str, str], dict[str, Any]] = {}
    for _, v in lock["comparator_baseline_csvs"].items():
        if v["eval_variant"] == "robust_midpoint_2000":
            continue
        cond = f"{v['eval_variant']}_es{v['eval_seed']}"
        arm = v["arm"]
        d = (ACP_ROOT / v["csv_path"]).parent
        archives[(arm, cond)] = {
            "arm": arm,
            "condition": cond,
            "dir": str(d),
            "rel_dir": str(d.relative_to(ACP_ROOT)),
            "csv_path": str(d / "per_episode.csv"),
            "capture_path": str(d / "capture.npz"),
            "capture_meta_path": str(d / "capture_meta.json"),
            "s0_path": str(d / "s0_states.npz") if (d / "s0_states.npz").exists() else None,
        }

    for arm, sub in [("D'42", "arm_dp42_d"), ("D'43", "arm_dp43_d")]:
        for cond in CONDITIONS:
            d = P3B_EVAL_DIR / sub / cond
            archives[(arm, cond)] = {
                "arm": arm,
                "condition": cond,
                "dir": str(d),
                "rel_dir": str(d.relative_to(ACP_ROOT)),
                "csv_path": str(d / "per_episode.csv"),
                "capture_path": str(d / "capture.npz"),
                "capture_meta_path": str(d / "capture_meta.json"),
                "s0_path": str(d / "s0_states.npz") if (d / "s0_states.npz").exists() else None,
            }

    assert len(archives) == 30, f"Expected 30 archives, got {len(archives)}"
    return archives


def load_csv_by_clip(csv_path: str) -> dict[int, list[dict[str, Any]]]:
    by_clip: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            mid = int(r["motion_id"])
            by_clip[mid].append(
                {
                    "motion_id": mid,
                    "episode": int(r["episode"]),
                    "frames_survived": int(r["frames_survived"]),
                    "num_frames_runtime": int(r["num_frames_runtime"]),
                    "progress": float(r["progress"]),
                    "survive": int(r["survive"]),
                    "success": int(r["success"]),
                    "strict_success": int(r["strict_success"]),
                    "label_agreement": float(r["label_agreement"]),
                    "max_xy": float(r["max_xy"]),
                    "termination_reason": r["termination_reason"],
                    "unfinished": int(r["unfinished"]),
                }
            )
    for mid in by_clip:
        by_clip[mid].sort(key=lambda x: x["episode"])
    return by_clip


def load_capture_aligned(cap_path: str) -> tuple[dict[str, np.ndarray], dict[tuple[int, int], int]]:
    npz = np.load(cap_path, allow_pickle=True)
    arrays = {k: npz[k] for k in npz.files}
    keymap = {
        (int(m), int(e)): i
        for i, (m, e) in enumerate(zip(arrays["episode_motion_id"], arrays["episode_index"]))
    }
    return arrays, keymap


def verify_initial_states(
    archives: dict[tuple[str, str], dict[str, Any]],
    caps: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[tuple[int, int], int]]],
) -> dict[str, Any]:
    inventory = {}
    for (arm, cond), info in sorted(archives.items()):
        s0p = Path(info["s0_path"]) if info["s0_path"] else None
        inventory[f"{arm}__{cond}"] = {
            "arm": arm,
            "condition": cond,
            "rel_dir": info["rel_dir"],
            "has_s0_states_npz": s0p is not None,
            "s0_states_sha256": sha256_file(s0p) if s0p else None,
            "s0_states_bytes": int(s0p.stat().st_size) if s0p else None,
            "per_episode_csv_sha256": sha256_file(Path(info["csv_path"])),
            "capture_npz_bytes": int(Path(info["capture_path"]).stat().st_size),
        }

    paired_checks = {}
    for cond in CONDITIONS:
        paired_checks[cond] = {}
        pairs = [
            ("B42-D_vs_D'42", "B42-D", "D'42"),
            ("B43-D_vs_D'43", "B43-D", "D'43"),
            ("B42-H1024_vs_D'42", "B42-H1024", "D'42"),
            ("B43-H1024_vs_D'43", "B43-H1024", "D'43"),
        ]
        for label, a1, a2 in pairs:
            i1, i2 = archives[(a1, cond)], archives[(a2, cond)]
            c1, km1 = caps[(a1, cond)]
            c2, km2 = caps[(a2, cond)]
            keys = sorted(km1.keys())
            assert keys == sorted(km2.keys()) and len(keys) == 384
            idx1 = np.array([km1[k] for k in keys])
            idx2 = np.array([km2[k] for k in keys])

            s1_sha = inventory[f"{a1}__{cond}"]["s0_states_sha256"]
            s2_sha = inventory[f"{a2}__{cond}"]["s0_states_sha256"]
            s0_both_present = (s1_sha is not None) and (s2_sha is not None)
            s0_sha_identical = bool(s0_both_present and (s1_sha == s2_sha))

            init_qpos_diff = float(np.max(np.abs(c1["init_qpos"][idx1] - c2["init_qpos"][idx2])))
            init_qvel_diff = float(np.max(np.abs(c1["init_qvel"][idx1] - c2["init_qvel"][idx2])))
            init_frame_diff = int(np.max(np.abs(c1["init_frame"][idx1] - c2["init_frame"][idx2])))
            init_origin_diff = float(np.max(np.abs(c1["init_origin"][idx1] - c2["init_origin"][idx2])))
            f_pre0_diff = int(np.max(np.abs(c1["f_pre"][0, idx1] - c2["f_pre"][0, idx2])))
            post_step0_qpos_diff = float(np.max(np.abs(c1["qpos"][0, idx1] - c2["qpos"][0, idx2])))
            post_step0_qvel_diff = float(np.max(np.abs(c1["qvel"][0, idx1] - c2["qvel"][0, idx2])))

            per_target_clip = {}
            for mid in TARGET_CLIPS:
                ckeys = [k for k in keys if k[0] == mid]
                ci1 = np.array([km1[k] for k in ckeys])
                ci2 = np.array([km2[k] for k in ckeys])
                per_target_clip[str(mid)] = {
                    "init_qpos_max_abs_diff": float(np.max(np.abs(c1["init_qpos"][ci1] - c2["init_qpos"][ci2]))),
                    "init_qvel_max_abs_diff": float(np.max(np.abs(c1["init_qvel"][ci1] - c2["init_qvel"][ci2]))),
                    "f_pre0_max_abs_diff": int(np.max(np.abs(c1["f_pre"][0, ci1] - c2["f_pre"][0, ci2]))),
                    "post_step0_qpos_max_abs_diff": float(np.max(np.abs(c1["qpos"][0, ci1] - c2["qpos"][0, ci2]))),
                }

            paired_checks[cond][label] = {
                "arm_a": a1,
                "arm_b": a2,
                "s0_both_present": s0_both_present,
                "s0_sha256_a": s1_sha,
                "s0_sha256_b": s2_sha,
                "s0_sha256_identical": s0_sha_identical,
                "capture_init_qpos_max_abs_diff": init_qpos_diff,
                "capture_init_qvel_max_abs_diff": init_qvel_diff,
                "capture_init_frame_max_abs_diff": init_frame_diff,
                "capture_init_origin_max_abs_diff": init_origin_diff,
                "capture_f_pre0_max_abs_diff": f_pre0_diff,
                "capture_post_step0_qpos_max_abs_diff": post_step0_qpos_diff,
                "capture_post_step0_qvel_max_abs_diff": post_step0_qvel_diff,
                "paired_initial_state_exact_match": bool(
                    init_qpos_diff == 0.0 and init_qvel_diff == 0.0 and f_pre0_diff == 0 and init_origin_diff == 0.0
                ),
                "per_target_clip": per_target_clip,
            }
    return {"inventory": inventory, "paired_checks": paired_checks}


def summarize_clip_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    succ = sum(r["success"] for r in rows)
    strict = sum(r["strict_success"] for r in rows)
    surv = sum(r["survive"] for r in rows)
    prog = [r["progress"] for r in rows]
    surv_ratio = [r["frames_survived"] / r["num_frames_runtime"] for r in rows]
    failed_prog = [r["progress"] for r in rows if r["success"] == 0]
    failed_surv_ratio = [r["frames_survived"] / r["num_frames_runtime"] for r in rows if r["success"] == 0]
    reasons = Counter(r["termination_reason"] for r in rows)
    marginal_flags: Counter[str] = Counter()
    single_vs_compound = {"single_or_exhausted": 0, "compound": 0}
    for r in rows:
        parts = r["termination_reason"].split("|")
        for p in parts:
            marginal_flags[p] += 1
        if len(parts) > 1:
            single_vs_compound["compound"] += 1
        else:
            single_vs_compound["single_or_exhausted"] += 1
    return {
        "n": n,
        "survive_count": surv,
        "success_count": succ,
        "strict_success_count": strict,
        "success_rate": float(succ / n),
        "strict_success_rate": float(strict / n),
        "progress": summarize_dist(prog),
        "frames_survived_ratio": summarize_dist(surv_ratio),
        "failed_only_progress": summarize_dist(failed_prog),
        "failed_only_frames_survived_ratio": summarize_dist(failed_surv_ratio),
        "termination_reasons_exact": dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        "termination_flags_marginal": dict(sorted(marginal_flags.items(), key=lambda kv: (-kv[1], kv[0]))),
        "single_vs_compound_counts": single_vs_compound,
    }


def paired_outcome_summary(rows_b: list[dict[str, Any]], rows_dp: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(rows_b) == len(rows_dp)
    both_succ = dp_only = bd_only = both_fail = 0
    both_strict = dp_strict_only = bd_strict_only = both_not_strict = 0
    reason_shifts: Counter[str] = Counter()
    delta_prog = []
    for rb, rd in zip(rows_b, rows_dp):
        assert rb["episode"] == rd["episode"] and rb["motion_id"] == rd["motion_id"]
        sb, sd = rb["success"], rd["success"]
        if sb and sd:
            both_succ += 1
        elif sd and not sb:
            dp_only += 1
        elif sb and not sd:
            bd_only += 1
        else:
            both_fail += 1

        stb, std = rb["strict_success"], rd["strict_success"]
        if stb and std:
            both_strict += 1
        elif std and not stb:
            dp_strict_only += 1
        elif stb and not std:
            bd_strict_only += 1
        else:
            both_not_strict += 1

        reason_shifts[f"{rb['termination_reason']} -> {rd['termination_reason']}"] += 1
        delta_prog.append(rd["progress"] - rb["progress"])

    disc = dp_only + bd_only
    mcnemar_p = float(binomtest(min(dp_only, bd_only), n=disc, p=0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    disc_strict = dp_strict_only + bd_strict_only
    mcnemar_strict_p = (
        float(binomtest(min(dp_strict_only, bd_strict_only), n=disc_strict, p=0.5, alternative="two-sided").pvalue)
        if disc_strict > 0
        else 1.0
    )
    return {
        "n_pairs": len(rows_b),
        "success_contingency": {
            "both_success": both_succ,
            "dp_only_win": dp_only,
            "bd_only_win": bd_only,
            "both_fail": both_fail,
            "delta_wins": dp_only - bd_only,
            "mcnemar_exact_p": mcnemar_p,
        },
        "strict_contingency": {
            "both_strict": both_strict,
            "dp_strict_only": dp_strict_only,
            "bd_strict_only": bd_strict_only,
            "both_not_strict": both_not_strict,
            "delta_strict_wins": dp_strict_only - bd_strict_only,
            "mcnemar_exact_p": mcnemar_strict_p,
        },
        "delta_progress": summarize_dist(delta_prog),
        "termination_reason_shifts": dict(sorted(reason_shifts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def extract_clip_trajectory(
    cap: dict[str, np.ndarray],
    km: dict[tuple[int, int], int],
    motion_id: int,
    num_frames_runtime: int,
) -> dict[str, Any]:
    cols = np.array([km[(motion_id, ep)] for ep in range(32)], dtype=np.int64)
    L = cap["episode_frames_survived"][cols].astype(np.int64)
    meas = cap["meas_link_pos"][:, cols]  # (T, 32, 9, 3)
    ref = cap["ref_link_pos"][:, cols]    # (T, 32, 9, 3)
    link_err_3d = np.linalg.norm(meas - ref, axis=-1)  # (T, 32, 9)
    link_err_z = np.abs(meas[..., 2] - ref[..., 2])    # (T, 32, 9)
    pelvis_err = cap["pelvis_err"][:, cols]            # (T, 32, 3)
    pelvis_l2 = np.linalg.norm(pelvis_err, axis=-1)    # (T, 32)
    xy = cap["xy"][:, cols]                            # (T, 32)
    maxxy_run = cap["maxxy_run"][:, cols]              # (T, 32)
    maxdev_run = cap["maxdev_run"][:, cols]            # (T, 32)
    qpos = cap["qpos"][:, cols]                        # (T, 32, 30)
    qvel = cap["qvel"][:, cols]                        # (T, 32, 29)
    a_app = cap["a_applied"][:, cols]                  # (T, 32, 23)
    f_pre = cap["f_pre"][:, cols]                      # (T, 32)
    fl_pre = cap["frame_local_pre"][:, cols]           # (T, 32)
    fl1 = cap["frame_local1"][:, cols]                 # (T, 32)
    term_flags = cap["term_flags"][:, cols]            # (T, 32, 8)
    init_qpos = cap["init_qpos"][cols]                 # (32, 30)
    init_qvel = cap["init_qvel"][cols]                 # (32, 29)

    per_ep = []
    for i in range(32):
        li = int(L[i])
        t_last = li - 1
        # Verify maxdev_run consistency with link_err_z
        max_z_computed = float(link_err_z[:li, i].max())
        maxdev_term = float(maxdev_run[t_last, i])
        assert abs(max_z_computed - maxdev_term) < 1e-4, (
            f"maxdev mismatch motion={motion_id} ep={i}: {max_z_computed} vs {maxdev_term}"
        )

        # Peak and terminal link errors
        peak_3d = link_err_3d[:li, i].max(axis=0)
        term_3d = link_err_3d[t_last, i]
        peak_z = link_err_z[:li, i].max(axis=0)
        term_z = link_err_z[t_last, i]

        # Threshold crossings
        # 1) foot_pos_too_far (>0.50m on left/right ankle_roll_link)
        foot_3d = link_err_3d[:li, i, FEET_IDX]  # (li, 2)
        foot_max = foot_3d.max(axis=1)
        foot_cross = np.where(foot_max > FOOT_POS_THRESH)[0]
        if len(foot_cross) > 0:
            tf = int(foot_cross[0])
            which_foot = CONTACT_LINKS[FEET_IDX[int(np.argmax(foot_3d[tf]))]]
            foot_cross_info = {
                "step_t": tf,
                "frame_local1": int(fl1[tf, i]),
                "phase_progress": float((tf + 1) / num_frames_runtime),
                "link": which_foot,
                "left_err_m": float(foot_3d[tf, 0]),
                "right_err_m": float(foot_3d[tf, 1]),
            }
        else:
            foot_cross_info = None

        # 2) base_xy_too_far (>0.50m)
        xy_cross = np.where(xy[:li, i] > BASE_XY_THRESH)[0]
        xy_cross_info = (
            {
                "step_t": int(xy_cross[0]),
                "frame_local1": int(fl1[int(xy_cross[0]), i]),
                "phase_progress": float((int(xy_cross[0]) + 1) / num_frames_runtime),
                "xy_m": float(xy[int(xy_cross[0]), i]),
            }
            if len(xy_cross) > 0
            else None
        )

        # 3) base_pos_too_far (|pelvis_err_z| > 0.25m)
        bz_cross = np.where(np.abs(pelvis_err[:li, i, 2]) > BASE_Z_THRESH)[0]
        bz_cross_info = (
            {
                "step_t": int(bz_cross[0]),
                "frame_local1": int(fl1[int(bz_cross[0]), i]),
                "phase_progress": float((int(bz_cross[0]) + 1) / num_frames_runtime),
                "pelvis_err_z_m": float(pelvis_err[int(bz_cross[0]), i, 2]),
            }
            if len(bz_cross) > 0
            else None
        )

        # 4) strict_eps (>0.35m |z_err| on any of the 9 contact links)
        z_max_t = link_err_z[:li, i].max(axis=1)
        strict_cross = np.where(z_max_t > STRICT_Z_THRESH)[0]
        if len(strict_cross) > 0:
            ts = int(strict_cross[0])
            link_idx = int(np.argmax(link_err_z[ts, i]))
            strict_cross_info = {
                "step_t": ts,
                "frame_local1": int(fl1[ts, i]),
                "phase_progress": float((ts + 1) / num_frames_runtime),
                "link": CONTACT_LINKS[link_idx],
                "abs_z_err_m": float(link_err_z[ts, i, link_idx]),
            }
        else:
            strict_cross_info = None

        per_ep.append(
            {
                "episode": i,
                "frames_survived": li,
                "phase_progress": float(li / num_frames_runtime),
                "peak_pelvis_err_l2": float(pelvis_l2[:li, i].max()),
                "peak_pelvis_err_abs_xyz": [float(np.abs(pelvis_err[:li, i, d]).max()) for d in range(3)],
                "terminal_pelvis_err_l2": float(pelvis_l2[t_last, i]),
                "terminal_pelvis_err_xyz": [float(pelvis_err[t_last, i, d]) for d in range(3)],
                "peak_xy": float(maxxy_run[t_last, i]),
                "terminal_xy": float(xy[t_last, i]),
                "maxdev_run": maxdev_term,
                "peak_link_err_3d": {CONTACT_LINKS[j]: float(peak_3d[j]) for j in range(9)},
                "terminal_link_err_3d": {CONTACT_LINKS[j]: float(term_3d[j]) for j in range(9)},
                "peak_link_err_z": {CONTACT_LINKS[j]: float(peak_z[j]) for j in range(9)},
                "terminal_link_err_z": {CONTACT_LINKS[j]: float(term_z[j]) for j in range(9)},
                "peak_worst_link_3d": CONTACT_LINKS[int(np.argmax(peak_3d))],
                "terminal_worst_link_3d": CONTACT_LINKS[int(np.argmax(term_3d))],
                "peak_worst_link_z": CONTACT_LINKS[int(np.argmax(peak_z))],
                "foot_cross_050": foot_cross_info,
                "base_xy_cross_050": xy_cross_info,
                "base_z_cross_025": bz_cross_info,
                "strict_z_cross_035": strict_cross_info,
            }
        )

    return {
        "raw": {
            "L": L,
            "qpos": qpos,
            "qvel": qvel,
            "a_app": a_app,
            "f_pre": f_pre,
            "fl_pre": fl_pre,
            "fl1": fl1,
            "init_qpos": init_qpos,
            "init_qvel": init_qvel,
        },
        "per_ep": per_ep,
    }


def analyze_paired_trajectories(
    traj_b: dict[str, Any],
    traj_dp: dict[str, Any],
    rows_b: list[dict[str, Any]],
    rows_dp: list[dict[str, Any]],
    num_frames_runtime: int,
) -> dict[str, Any]:
    rb, rd = traj_b["raw"], traj_dp["raw"]
    paired_eps = []
    act_div_steps = []
    qpos_div_steps = []
    step0_act_inf = []
    step0_act_l2 = []

    for i in range(32):
        init_q_diff = float(np.max(np.abs(rd["init_qpos"][i] - rb["init_qpos"][i])))
        init_v_diff = float(np.max(np.abs(rd["init_qvel"][i] - rb["init_qvel"][i])))
        f0_diff = int(abs(int(rd["f_pre"][0, i]) - int(rb["f_pre"][0, i])))

        Lc = min(int(rb["L"][i]), int(rd["L"][i]))
        da = np.max(np.abs(rd["a_app"][:Lc, i] - rb["a_app"][:Lc, i]), axis=-1)
        dq = np.max(np.abs(rd["qpos"][:Lc, i] - rb["qpos"][:Lc, i]), axis=-1)

        s0_inf = float(da[0])
        s0_l2 = float(np.linalg.norm(rd["a_app"][0, i] - rb["a_app"][0, i]))
        step0_act_inf.append(s0_inf)
        step0_act_l2.append(s0_l2)

        act_hits = np.where(da > ACT_DIV_THRESH)[0]
        if len(act_hits) > 0:
            ta = int(act_hits[0])
            act_div = {
                "step_t": ta,
                "frame_local_pre": int(rd["fl_pre"][ta, i]),
                "phase_progress": float(ta / num_frames_runtime),
                "linf_diff": float(da[ta]),
            }
            act_div_steps.append(ta)
        else:
            act_div = None

        qpos_hits = np.where(dq > QPOS_DIV_THRESH)[0]
        if len(qpos_hits) > 0:
            tq = int(qpos_hits[0])
            qpos_div = {
                "step_t": tq,
                "frame_local1": int(rd["fl1"][tq, i]),
                "phase_progress": float((tq + 1) / num_frames_runtime),
                "linf_diff": float(dq[tq]),
            }
            qpos_div_steps.append(tq)
        else:
            qpos_div = None

        ep_b = traj_b["per_ep"][i]
        ep_d = traj_dp["per_ep"][i]
        paired_eps.append(
            {
                "episode": i,
                "init_qpos_max_abs_diff": init_q_diff,
                "init_qvel_max_abs_diff": init_v_diff,
                "f_pre0_diff": f0_diff,
                "common_active_steps": Lc,
                "step0_action_linf_diff": s0_inf,
                "step0_action_l2_diff": s0_l2,
                "first_action_div_1e4": act_div,
                "first_qpos_div_1e2": qpos_div,
                "b_arm": {
                    "success": rows_b[i]["success"],
                    "strict_success": rows_b[i]["strict_success"],
                    "termination_reason": rows_b[i]["termination_reason"],
                    "frames_survived": ep_b["frames_survived"],
                    "progress": rows_b[i]["progress"],
                    "peak_xy": ep_b["peak_xy"],
                    "terminal_xy": ep_b["terminal_xy"],
                    "maxdev_run": ep_b["maxdev_run"],
                    "terminal_pelvis_err_xyz": ep_b["terminal_pelvis_err_xyz"],
                    "terminal_worst_link_3d": ep_b["terminal_worst_link_3d"],
                    "foot_cross_050": ep_b["foot_cross_050"],
                    "strict_z_cross_035": ep_b["strict_z_cross_035"],
                },
                "dp_arm": {
                    "success": rows_dp[i]["success"],
                    "strict_success": rows_dp[i]["strict_success"],
                    "termination_reason": rows_dp[i]["termination_reason"],
                    "frames_survived": ep_d["frames_survived"],
                    "progress": rows_dp[i]["progress"],
                    "peak_xy": ep_d["peak_xy"],
                    "terminal_xy": ep_d["terminal_xy"],
                    "maxdev_run": ep_d["maxdev_run"],
                    "terminal_pelvis_err_xyz": ep_d["terminal_pelvis_err_xyz"],
                    "terminal_worst_link_3d": ep_d["terminal_worst_link_3d"],
                    "foot_cross_050": ep_d["foot_cross_050"],
                    "strict_z_cross_035": ep_d["strict_z_cross_035"],
                },
            }
        )

    return {
        "aggregate": {
            "step0_action_linf_diff": summarize_dist(step0_act_inf),
            "step0_action_l2_diff": summarize_dist(step0_act_l2),
            "first_action_div_step_t": summarize_dist(act_div_steps),
            "first_qpos_div_step_t": summarize_dist(qpos_div_steps),
            "first_qpos_div_phase_progress": summarize_dist([(t + 1) / num_frames_runtime for t in qpos_div_steps]),
        },
        "episodes": paired_eps,
    }


def summarize_arm_clip_trajectories(traj: dict[str, Any]) -> dict[str, Any]:
    eps = traj["per_ep"]
    peak_xy = [e["peak_xy"] for e in eps]
    term_xy = [e["terminal_xy"] for e in eps]
    maxdev = [e["maxdev_run"] for e in eps]
    term_pelvis_l2 = [e["terminal_pelvis_err_l2"] for e in eps]
    peak_pelvis_l2 = [e["peak_pelvis_err_l2"] for e in eps]
    term_px = [e["terminal_pelvis_err_xyz"][0] for e in eps]
    term_py = [e["terminal_pelvis_err_xyz"][1] for e in eps]
    term_pz = [e["terminal_pelvis_err_xyz"][2] for e in eps]
    peak_links_3d = {ln: summarize_dist([e["peak_link_err_3d"][ln] for e in eps]) for ln in CONTACT_LINKS}
    term_links_3d = {ln: summarize_dist([e["terminal_link_err_3d"][ln] for e in eps]) for ln in CONTACT_LINKS}
    peak_links_z = {ln: summarize_dist([e["peak_link_err_z"][ln] for e in eps]) for ln in CONTACT_LINKS}

    foot_links = Counter(e["foot_cross_050"]["link"] for e in eps if e["foot_cross_050"] is not None)
    foot_steps = [e["foot_cross_050"]["step_t"] for e in eps if e["foot_cross_050"] is not None]
    foot_prog = [e["foot_cross_050"]["phase_progress"] for e in eps if e["foot_cross_050"] is not None]
    strict_links = Counter(e["strict_z_cross_035"]["link"] for e in eps if e["strict_z_cross_035"] is not None)
    strict_prog = [e["strict_z_cross_035"]["phase_progress"] for e in eps if e["strict_z_cross_035"] is not None]

    return {
        "peak_xy": summarize_dist(peak_xy),
        "terminal_xy": summarize_dist(term_xy),
        "maxdev_run": summarize_dist(maxdev),
        "peak_pelvis_err_l2": summarize_dist(peak_pelvis_l2),
        "terminal_pelvis_err_l2": summarize_dist(term_pelvis_l2),
        "terminal_pelvis_err_signed_xyz": {
            "x": summarize_dist(term_px),
            "y": summarize_dist(term_py),
            "z": summarize_dist(term_pz),
        },
        "peak_worst_link_3d_counts": dict(Counter(e["peak_worst_link_3d"] for e in eps)),
        "terminal_worst_link_3d_counts": dict(Counter(e["terminal_worst_link_3d"] for e in eps)),
        "peak_worst_link_z_counts": dict(Counter(e["peak_worst_link_z"] for e in eps)),
        "peak_link_err_3d": peak_links_3d,
        "terminal_link_err_3d": term_links_3d,
        "peak_link_err_z": peak_links_z,
        "foot_pos_too_far_crossing": {
            "count": int(sum(foot_links.values())),
            "link_counts": dict(foot_links),
            "step_t": summarize_dist(foot_steps),
            "phase_progress": summarize_dist(foot_prog),
        },
        "strict_eps_035_crossing": {
            "count": int(sum(strict_links.values())),
            "first_breach_link_counts": dict(strict_links),
            "phase_progress": summarize_dist(strict_prog),
        },
    }


def compute_unseen4_readonly_context(csv_cache: dict[tuple[str, str], dict[int, list[dict[str, Any]]]]) -> dict[str, Any]:
    out = {}
    for cond in CONDITIONS:
        out[cond] = {}
        for arm in ["B42-D", "D'42", "B43-D", "D'43"]:
            rows = [r for mid in UNSEEN_CLIPS for r in csv_cache[(arm, cond)][mid]]
            out[cond][arm] = {
                "n": len(rows),
                "success_count": sum(r["success"] for r in rows),
                "strict_success_count": sum(r["strict_success"] for r in rows),
                "progress_mean": float(np.mean([r["progress"] for r in rows])),
            }
    return out


def main() -> None:
    archives = resolve_archive_paths()
    csv_cache: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = {}
    caps: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[tuple[int, int], int]]] = {}
    for k, info in archives.items():
        csv_cache[k] = load_csv_by_clip(info["csv_path"])
        caps[k] = load_capture_aligned(info["capture_path"])

    # 1. Verify paired starting states
    s0_verification = verify_initial_states(archives, caps)

    # 2. Per-clip, per-condition, per-arm summaries + paired comparisons (including pooled robust)
    clip_condition_stats: dict[str, Any] = {}
    for mid, cmeta in TARGET_CLIPS.items():
        ckey = f"c{mid}"
        clip_condition_stats[ckey] = {"motion_id": mid, "meta": cmeta, "conditions": {}}
        for cond in CONDITIONS:
            arm_summaries = {
                arm: summarize_clip_rows(csv_cache[(arm, cond)][mid])
                for arm in ARMS_ORDER
            }
            paired = {
                "seed42_D'_vs_B-D": paired_outcome_summary(
                    csv_cache[("B42-D", cond)][mid], csv_cache[("D'42", cond)][mid]
                ),
                "seed43_D'_vs_B-D": paired_outcome_summary(
                    csv_cache[("B43-D", cond)][mid], csv_cache[("D'43", cond)][mid]
                ),
            }
            clip_condition_stats[ckey]["conditions"][cond] = {
                "arms": arm_summaries,
                "paired": paired,
            }
        # Pooled robust (es42 + es43 + es44 -> 96 episodes per arm)
        pooled_arms = {}
        for arm in ARMS_ORDER:
            pooled_rows = [r for cond in ROBUST_CONDS for r in csv_cache[(arm, cond)][mid]]
            pooled_arms[arm] = summarize_clip_rows(pooled_rows)
        pooled_paired = {}
        for label, b_arm, dp_arm in [
            ("seed42_D'_vs_B-D", "B42-D", "D'42"),
            ("seed43_D'_vs_B-D", "B43-D", "D'43"),
        ]:
            b_rows = [r for cond in ROBUST_CONDS for r in csv_cache[(b_arm, cond)][mid]]
            dp_rows = [r for cond in ROBUST_CONDS for r in csv_cache[(dp_arm, cond)][mid]]
            pooled_paired[label] = paired_outcome_summary(b_rows, dp_rows)
        clip_condition_stats[ckey]["conditions"]["robust_pooled_es42_43_44"] = {
            "arms": pooled_arms,
            "paired": pooled_paired,
        }

    # 3. Frame-by-frame trajectory & link-error forensics for target clips & conditions
    trajectory_forensics: dict[str, Any] = {}
    for mid, cmeta in TARGET_CLIPS.items():
        ckey = f"c{mid}"
        nframes = cmeta["num_frames"]
        trajectory_forensics[ckey] = {}
        for cond in CONDITIONS:
            arm_trajs = {
                arm: extract_clip_trajectory(caps[(arm, cond)][0], caps[(arm, cond)][1], mid, nframes)
                for arm in ARMS_ORDER
            }
            arm_traj_summary = {
                arm: summarize_arm_clip_trajectories(arm_trajs[arm])
                for arm in ARMS_ORDER
            }
            paired_traj = {
                "seed42_D'_vs_B-D": analyze_paired_trajectories(
                    arm_trajs["B42-D"],
                    arm_trajs["D'42"],
                    csv_cache[("B42-D", cond)][mid],
                    csv_cache[("D'42", cond)][mid],
                    nframes,
                ),
                "seed43_D'_vs_B-D": analyze_paired_trajectories(
                    arm_trajs["B43-D"],
                    arm_trajs["D'43"],
                    csv_cache[("B43-D", cond)][mid],
                    csv_cache[("D'43", cond)][mid],
                    nframes,
                ),
            }
            trajectory_forensics[ckey][cond] = {
                "arm_summaries": arm_traj_summary,
                "paired_trajectories": paired_traj,
            }

    # 4. Discordant episode deep-dives for c62 (clean_f0 & robust) and c310 (clean_f0 & physics_only_clean)
    c62_discordant = {}
    for cond in ["clean_f0_es42", "physics_only_clean_es42", "robust_es42", "robust_es43", "robust_es44"]:
        c62_discordant[cond] = {}
        for pair_label, b_arm, dp_arm in [
            ("seed42_D'_vs_B-D", "B42-D", "D'42"),
            ("seed43_D'_vs_B-D", "B43-D", "D'43"),
        ]:
            pt = trajectory_forensics["c62"][cond]["paired_trajectories"][pair_label]["episodes"]
            bd_only = [e for e in pt if e["b_arm"]["success"] == 1 and e["dp_arm"]["success"] == 0]
            dp_only = [e for e in pt if e["dp_arm"]["success"] == 1 and e["b_arm"]["success"] == 0]
            both_succ_strict_lost = [
                e
                for e in pt
                if e["b_arm"]["success"] == 1
                and e["dp_arm"]["success"] == 1
                and e["b_arm"]["strict_success"] == 1
                and e["dp_arm"]["strict_success"] == 0
            ]
            both_succ_strict_gained = [
                e
                for e in pt
                if e["b_arm"]["success"] == 1
                and e["dp_arm"]["success"] == 1
                and e["b_arm"]["strict_success"] == 0
                and e["dp_arm"]["strict_success"] == 1
            ]
            c62_discordant[cond][pair_label] = {
                "bd_only_win_episodes": bd_only,
                "dp_only_win_episodes": dp_only,
                "both_success_strict_lost_episodes": both_succ_strict_lost,
                "both_success_strict_gained_episodes": both_succ_strict_gained,
            }

    # Check D'43 c62 clean_f0 strict_success loss across ALL 29 succeeding episodes
    dp43_c62_strict_loss = [
        e
        for e in trajectory_forensics["c62"]["clean_f0_es42"]["paired_trajectories"]["seed43_D'_vs_B-D"]["episodes"]
        if e["dp_arm"]["success"] == 1 and e["dp_arm"]["strict_success"] == 0
    ]

    unseen4_ctx = compute_unseen4_readonly_context(csv_cache)

    report = {
        "schema_version": "phase3c_t2_forensics_v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "epistemic_scope_note": (
            "Purely descriptive forensic localization on archived Phase 2A/2B/3A/3B evaluation captures. "
            "NO causal attribution to auxiliary gradient competition without controlled intervention."
        ),
        "constants": {
            "contact_links": list(CONTACT_LINKS),
            "feet_links": [CONTACT_LINKS[i] for i in FEET_IDX],
            "thresholds": {
                "foot_pos_too_far_3d_m": FOOT_POS_THRESH,
                "base_xy_too_far_m": BASE_XY_THRESH,
                "base_pos_too_far_z_m": BASE_Z_THRESH,
                "strict_eps_z_m": STRICT_Z_THRESH,
                "first_action_div_linf": ACT_DIV_THRESH,
                "first_qpos_div_linf": QPOS_DIV_THRESH,
            },
        },
        "s0_verification": s0_verification,
        "clip_condition_stats": clip_condition_stats,
        "trajectory_forensics": trajectory_forensics,
        "c62_discordant_analysis": c62_discordant,
        "dp43_c62_clean_f0_strict_loss_episodes": dp43_c62_strict_loss,
        "unseen4_readonly_context": unseen4_ctx,
    }

    assert_all_finite(report)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    md_text = build_markdown_report(report)
    with open(OUT_MD, "w") as f:
        f.write(md_text)

    print(f"Wrote {OUT_JSON} (sha256={sha256_file(OUT_JSON)}, bytes={OUT_JSON.stat().st_size})")
    print(f"Wrote {OUT_MD} (sha256={sha256_file(OUT_MD)}, bytes={OUT_MD.stat().st_size})")


def _fmt_reasons(d: dict[str, int]) -> str:
    return ", ".join(f"`{k}`: {v}" for k, v in d.items())


def build_markdown_report(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append

    add("# Phase 3C Task T2-C-Forensics: Pure-CPU Failure-Episode Forensic Review")
    add("")
    add(f"- **Generated at**: {rep['generated_at']}")
    add("- **Epistemic Scope**: Purely descriptive forensic localization of WHERE and HOW trajectories diverge and fail on paired starting states across archived Phase 2A/2B/3A/3B captures. **NO causal attribution to auxiliary gradient competition is made without controlled intervention.**")
    add("- **Verified finite**: All computed metrics passed finiteness assertions (0 NaN / 0 Inf).")
    add("")

    # Section 1: Initial State Verification
    add("## 1. Paired Starting State Verification (`s0_states.npz` & `capture.npz`)")
    add("")
    add("In `capture.npz`, `init_qpos`, `init_qvel`, `init_frame`, `init_origin`, and `f_pre[0]` record the exact pre-step-0 reset state, whereas `qpos[0]` and `qvel[0]` record the post-step-0 state after the first policy action is applied.")
    add("")
    add("| Condition | Pair | `s0_states.npz` Present (A / B) | `s0_states.npz` SHA-256 Match | `init_qpos` Max Diff | `init_qvel` Max Diff | `f_pre[0]` Max Diff | Post-Step-0 `qpos[0]` Max Diff |")
    add("|---|---|---|---|---:|---:|---:|---:|")
    inv = rep["s0_verification"]["inventory"]
    for cond in CONDITIONS:
        for pair_label in ["B42-D_vs_D'42", "B43-D_vs_D'43", "B42-H1024_vs_D'42", "B43-H1024_vs_D'43"]:
            p = rep["s0_verification"]["paired_checks"][cond][pair_label]
            a1, a2 = p["arm_a"], p["arm_b"]
            p1 = "yes" if inv[f"{a1}__{cond}"]["has_s0_states_npz"] else "no"
            p2 = "yes" if inv[f"{a2}__{cond}"]["has_s0_states_npz"] else "no"
            sha_m = "byte-identical" if p["s0_sha256_identical"] else ("differs" if p["s0_both_present"] else "N/A (missing on Phase 2A/2B)")
            add(
                f"| `{cond}` | `{pair_label}` | {p1} / {p2} | {sha_m} | "
                f"{p['capture_init_qpos_max_abs_diff']:.1e} | {p['capture_init_qvel_max_abs_diff']:.1e} | "
                f"{p['capture_f_pre0_max_abs_diff']} | {p['capture_post_step0_qpos_max_abs_diff']:.4f} |"
            )
    add("")
    add("**Key check**: Across all 5 conditions and all 384 paired episodes, `B42-D` vs `D'42` and `B43-D` vs `D'43` start from **exact bit-identical** `init_qpos`, `init_qvel`, `init_origin`, and `f_pre[0]` (`max_abs_diff = 0.0`), with byte-identical `s0_states.npz` wherever both archives recorded it (`robust_es44` for both seeds, `physics_only_clean_es42` for seed 43). `B42/43-H1024` also match `init_qpos`/`init_qvel`/`f_pre[0]` to `0.0` under `clean_f0_es42` and `physics_only_clean_es42`, whereas under `robust_es42/43/44` (where reset randomization is active and heightmap vs depth pipelines differ in camera setup) `H1024` differs by `0.20` in `init_qpos` and `1.4-1.5` in `init_qvel` (while still matching `f_pre[0]` to `0`).")
    add("")

    # Section 2: Clip Outcomes & Phase Progress Table
    add("## 2. Diagnostic Clips Overview (`c310`, `c62`, `c621`, `c812`)")
    add("")
    for mid in [310, 62, 621, 812]:
        ckey = f"c{mid}"
        cinfo = rep["clip_condition_stats"][ckey]
        add(f"### {cinfo['meta']['short']} — `{cinfo['meta']['name']}` (`num_frames_runtime = {cinfo['meta']['num_frames']}`)")
        add("")
        add("| Condition | Arm | Succ | Strict | Prog Mean | Prog Med (IQR) | Exact Termination Reasons (Single vs Compound) |")
        add("|---|---|---:|---:|---:|---:|---|")
        conds_to_show = CONDITIONS + (["robust_pooled_es42_43_44"] if mid in (62, 621, 812) else [])
        for cond in conds_to_show:
            cd = cinfo["conditions"][cond]
            for arm in ARMS_ORDER:
                s = cd["arms"][arm]
                p = s["progress"]
                add(
                    f"| `{cond}` | `{arm}` | {s['success_count']}/{s['n']} | {s['strict_success_count']}/{s['n']} | "
                    f"{p['mean']:.3f} | {p['median']:.3f} ({p['iqr']:.3f}) | {_fmt_reasons(s['termination_reasons_exact'])} |"
                )
        add("")
        add("**Paired Episode Deltas (`D'` vs `B-D`)**:")
        add("")
        add("| Condition | Pair | Both Succ | `D'` Only | `B-D` Only | Both Fail | Delta Wins (McNemar p) | Delta Strict | Mean Delta Prog |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for cond in conds_to_show:
            for pl in ["seed42_D'_vs_B-D", "seed43_D'_vs_B-D"]:
                pr = cinfo["conditions"][cond]["paired"][pl]
                sc = pr["success_contingency"]
                stc = pr["strict_contingency"]
                add(
                    f"| `{cond}` | `{pl}` | {sc['both_success']} | {sc['dp_only_win']} | {sc['bd_only_win']} | {sc['both_fail']} | "
                    f"{sc['delta_wins']:+d} (p={sc['mcnemar_exact_p']:.4g}) | {stc['delta_strict_wins']:+d} | {pr['delta_progress']['mean']:+.3f} |"
                )
        add("")

    # Section 3: Deep Trajectory Forensics on c310 clean_f0 & physics_only_clean
    add("## 3. Forensic Deep-Dive: `c310` (`jog_turn`) Safety-Veto Divergence (`clean_f0 es42` & `physics_only_clean es42`)")
    add("")
    for cond in ["clean_f0_es42", "physics_only_clean_es42"]:
        add(f"### `c310` under `{cond}`")
        add("")
        add("| Arm | Succ | Frames Survived Med [Min, Max] | Terminal XY Med | Terminal Pelvis Err [x, y, z] Mean | Peak Worst 3D Link (Counts) | `foot_pos_too_far` Crossing (Step / Phase / Link) |")
        add("|---|---:|---|---:|---|---|---|")
        for arm in ARMS_ORDER:
            cs = rep["clip_condition_stats"]["c310"]["conditions"][cond]["arms"][arm]
            ts = rep["trajectory_forensics"]["c310"][cond]["arm_summaries"][arm]
            fr_q = cs["frames_survived_ratio"]
            nfr = 169
            fmin = round(fr_q["min"] * nfr)
            fmed = round(fr_q["median"] * nfr)
            fmax = round(fr_q["max"] * nfr)
            px = ts["terminal_pelvis_err_signed_xyz"]["x"]["mean"]
            py = ts["terminal_pelvis_err_signed_xyz"]["y"]["mean"]
            pz = ts["terminal_pelvis_err_signed_xyz"]["z"]["mean"]
            fc = ts["foot_pos_too_far_crossing"]
            fc_str = (
                f"{fc['count']}/32 @ step {fc['step_t']['median']:.0f} (phase {fc['phase_progress']['median']:.3f}, {fc['link_counts']})"
                if fc["count"] > 0
                else "0/32"
            )
            add(
                f"| `{arm}` | {cs['success_count']}/32 | {fmed} [{fmin}, {fmax}] | {ts['terminal_xy']['median']:.3f} m | "
                f"[{px:+.3f}, {py:+.3f}, {pz:+.3f}] | {ts['peak_worst_link_3d_counts']} | {fc_str} |"
            )
        add("")
        for pl in ["seed42_D'_vs_B-D", "seed43_D'_vs_B-D"]:
            agg = rep["trajectory_forensics"]["c310"][cond]["paired_trajectories"][pl]["aggregate"]
            add(
                f"- **{pl}** paired divergence from identical `s0` (`init_qpos/qvel diff = 0.0`): "
                f"step-0 action `||Δa_0||_inf` median = **{agg['step0_action_linf_diff']['median']:.4f}** "
                f"(range [{agg['step0_action_linf_diff']['min']:.4f}, {agg['step0_action_linf_diff']['max']:.4f}]); "
                f"first action divergence (`>1e-4`) occurs at **step `t={agg['first_action_div_step_t']['median']:.0f}`**; "
                f"first `qpos` divergence (`||Δqpos||_inf > 1e-2`) occurs at **step `t={agg['first_qpos_div_step_t']['median']:.0f}`** "
                f"(IQR [{agg['first_qpos_div_step_t']['q25']:.0f}, {agg['first_qpos_div_step_t']['q75']:.0f}], phase progress **{agg['first_qpos_div_phase_progress']['median']:.3f}**)."
            )
        add("")

    add("**Forensic interpretation of `c310 clean_f0`**:")
    add("- All 32/32 episodes of `D'42` fail in a single tightly clustered phase window: `frames_survived` in **[43, 45]** (median 44, phase progress `0.260`, IQR `0.000`).")
    add("- At failure, `D'42` exhibits a lateral/yaw-turn pelvis drift of `pelvis_err = [+0.108, +0.463, -0.060]` m (`terminal_xy = 0.477` m median, just under the `0.50` m `base_xy_too_far` cutoff), while `right_ankle_roll_link` crosses `0.50` m (`mean = 0.502` m, crossing at step `t=43..44`, phase `0.260..0.266`) and triggers `foot_pos_too_far` in 32/32 episodes.")
    add("- Crucially, `B43-D` (0/32) and `B42-H1024` (0/32) exhibit the **exact same** lateral drift failure mode on `c310 clean_f0`: `B43-D` fails at `frames_survived` in **[43, 46]** (median 44, phase `0.260`) with `pelvis_err = [+0.098, +0.494, -0.057]` m (`terminal_xy = 0.503` m, crossing `base_xy_too_far` 1 step before `right_ankle_roll_link` hits `0.50` m), and `B42-H1024` fails at **[34, 37]** (median 35, phase `0.207`) with `pelvis_err = [+0.120, +0.488, +0.026]` m (`base_xy_too_far`).")
    add("- Meanwhile, `D'43`, `B42-D`, and `B43-H1024` clear the turn cleanly (32/32 `strict_success`) with `maxdev_run` staying below `0.15` m.")
    add("")

    # Section 4: Deep Trajectory Forensics on c62
    add("## 4. Forensic Deep-Dive: `c62` (`climb_58`) Paired Discordant Episodes & Strict-Success Gap")
    add("")
    add("### `c62` under `clean_f0_es42` — Why `D'42` lost 7/32 while `D'43` gained +8/32 `success` but dropped 25/29 `strict_success`")
    add("")
    add("| Arm | Succ | Strict | Peak Worst 3D Link (Counts) | `strict_eps` (`|z_err|>0.35`) First-Breach Link (Counts) | `strict` Breach Phase Med |")
    add("|---|---:|---:|---|---|---:|")
    for arm in ARMS_ORDER:
        cs = rep["clip_condition_stats"]["c62"]["conditions"]["clean_f0_es42"]["arms"][arm]
        ts = rep["trajectory_forensics"]["c62"]["clean_f0_es42"]["arm_summaries"][arm]
        sc = ts["strict_eps_035_crossing"]
        sprog = f"{sc['phase_progress']['median']:.3f}" if sc["count"] > 0 else "N/A"
        add(
            f"| `{arm}` | {cs['success_count']}/32 | {cs['strict_success_count']}/32 | {ts['peak_worst_link_3d_counts']} | "
            f"{sc['count']}/32: {sc['first_breach_link_counts']} | {sprog} |"
        )
    add("")

    # Discordant lists for c62 clean_f0
    d42_c62 = rep["c62_discordant_analysis"]["clean_f0_es42"]["seed42_D'_vs_B-D"]
    d43_c62 = rep["c62_discordant_analysis"]["clean_f0_es42"]["seed43_D'_vs_B-D"]
    add(f"- **Seed 42 (`B42-D` vs `D'42`) discordant episodes on `c62 clean_f0`**:")
    add(f"  - `B42-D` wins / `D'42` fails (**{len(d42_c62['bd_only_win_episodes'])}** eps): " +
        ", ".join(
            f"ep{e['episode']} (`{e['dp_arm']['termination_reason']}` @ f={e['dp_arm']['frames_survived']}, prog={e['dp_arm']['progress']:.3f}, worst={e['dp_arm']['terminal_worst_link_3d']})"
            for e in d42_c62["bd_only_win_episodes"]
        )
    )
    add(f"  - `D'42` wins / `B42-D` fails (**{len(d42_c62['dp_only_win_episodes'])}** eps): " +
        ", ".join(
            f"ep{e['episode']} (B failed `{e['b_arm']['termination_reason']}` @ f={e['b_arm']['frames_survived']}, prog={e['b_arm']['progress']:.3f})"
            for e in d42_c62["dp_only_win_episodes"]
        )
    )
    add(f"  - Note on `strict_success`: Among episodes where BOTH succeeded, `D'42` actually **gained** `strict_success` on **{len(d42_c62['both_success_strict_gained_episodes'])}** episodes (`B42-D` breached `|z_err| > 0.35` m at `left_ankle_roll_link` in 16/32 episodes around median phase 0.405, including 12 succeeding episodes, whereas `D'42` had 0/32 breaches and 20/20 strict among its 20 succeeding episodes).")
    add("")
    add(f"- **Seed 43 (`B43-D` vs `D'43`) discordant episodes on `c62 clean_f0`**:")
    add(f"  - `D'43` wins / `B43-D` fails (**{len(d43_c62['dp_only_win_episodes'])}** eps): " +
        ", ".join(
            f"ep{e['episode']} (B failed `{e['b_arm']['termination_reason']}` @ f={e['b_arm']['frames_survived']}, prog={e['b_arm']['progress']:.3f})"
            for e in d43_c62["dp_only_win_episodes"]
        )
    )
    add(f"  - `B43-D` wins / `D'43` fails (**{len(d43_c62['bd_only_win_episodes'])}** eps): " +
        ", ".join(
            f"ep{e['episode']} (D' failed `{e['dp_arm']['termination_reason']}` @ f={e['dp_arm']['frames_survived']}, prog={e['dp_arm']['progress']:.3f})"
            for e in d43_c62["bd_only_win_episodes"]
        )
    )
    dp43_strict_links = Counter(
        e["dp_arm"]["strict_z_cross_035"]["link"]
        for e in rep["dp43_c62_clean_f0_strict_loss_episodes"]
        if e["dp_arm"]["strict_z_cross_035"] is not None
    )
    dp43_strict_phases = [
        e["dp_arm"]["strict_z_cross_035"]["phase_progress"]
        for e in rep["dp43_c62_clean_f0_strict_loss_episodes"]
        if e["dp_arm"]["strict_z_cross_035"] is not None
    ]
    add(
        f"  - **Why `D'43` got 29/32 `success` but only 4/32 `strict_success` on `c62 clean_f0`**: "
        f"25/29 succeeding episodes breached `|z_err| > 0.35` m without triggering a termination! "
        f"First-breach links across those 25 episodes: **{dict(dp43_strict_links)}** at median phase progress **{np.median(dp43_strict_phases):.3f}** "
        f"(IQR [{np.percentile(dp43_strict_phases, 25):.3f}, {np.percentile(dp43_strict_phases, 75):.3f}], i.e. steps ~114-120 during the climb-up arm reach), "
        f"where the upper-body elbow/wrist height diverges >0.35 m while feet and pelvis stay within termination bounds."
    )
    add("")

    # c62 under robust
    add("### `c62` under `robust` (es42 / es43 / es44)")
    add("")
    for cond in ROBUST_CONDS:
        for pl in ["seed42_D'_vs_B-D", "seed43_D'_vs_B-D"]:
            dc = rep["c62_discordant_analysis"][cond][pl]
            pr = rep["clip_condition_stats"]["c62"]["conditions"][cond]["paired"][pl]["success_contingency"]
            add(
                f"- `{cond}` `{pl}`: Both succ={pr['both_success']}, `D'`-only={pr['dp_only_win']}, `B-D`-only={pr['bd_only_win']}, "
                f"Both fail={pr['both_fail']} (`delta={pr['delta_wins']:+d}`)."
            )
    add("")

    # Section 5: Geometric Obstacles c621 & c812
    add("## 5. Key Geometric Obstacles (`c621 gap_30cm` & `c812 box_50cm`)")
    add("")
    for mid in [621, 812]:
        ckey = f"c{mid}"
        cinfo = rep["clip_condition_stats"][ckey]
        add(f"### {cinfo['meta']['short']}")
        add("")
        add("| Condition | Arm | Succ | Strict | Failed-Only Prog Med (IQR) | Failed-Only Prog [Min, Max] | Dominant Failure Flags |")
        add("|---|---|---:|---:|---|---|---|")
        for cond in ["clean_f0_es42", "physics_only_clean_es42", "robust_pooled_es42_43_44"]:
            cd = cinfo["conditions"][cond]
            for arm in ARMS_ORDER:
                s = cd["arms"][arm]
                fp = s["failed_only_progress"]
                fp_med = f"{fp['median']:.3f} ({fp['iqr']:.3f})" if fp["n"] > 0 else "N/A (0 fail)"
                fp_rng = f"[{fp['min']:.3f}, {fp['max']:.3f}]" if fp["n"] > 0 else "N/A"
                fails_only = {k: v for k, v in s["termination_reasons_exact"].items() if k != "dataset_exhausted"}
                add(
                    f"| `{cond}` | `{arm}` | {s['success_count']}/{s['n']} | {s['strict_success_count']}/{s['n']} | "
                    f"{fp_med} | {fp_rng} | {_fmt_reasons(fails_only) if fails_only else 'none'} |"
                )
        add("")
    add("**Geometric obstacle summary**:")
    add("- **`c621` (`gap_30cm`)**: Under `clean_f0_es42` and `physics_only_clean_es42`, all 6 arms achieve 32/32 `strict_success`. Under pooled `robust` (96 eps/arm), `D'42` (70/96 vs `B42-D` 63/96, +7 paired wins, p=0.21) and `D'43` (67/96 vs `B43-D` 59/96, +8 paired wins, p=0.057) both show positive deltas with fewer `foot_pos_too_far` terminations (`B42-D` 21 -> `D'42` 8; `B43-D` 18 -> `D'43` 16), while failed episodes concentrate around median phase `0.175-0.242` (gap approach/takeoff).")
    add("- **`c812` (`box_50cm`)**: Under pooled `robust`, both seeds gain (`B42-D` 2/96 -> `D'42` 11/96, p=0.022; `B43-D` 5/96 -> `D'43` 17/96, p=0.0042). Under `clean_f0_es42`, `B42-D` and `D'42` both fail 32/32 tightly at `progress` median `0.332` and `0.311` (`base_pos_too_far` on 28/32 and 32/32, i.e., pelvis height failure at box mount), whereas `D'43` clears 14/32 (`B43-D` 0/32) and shifts remaining failures later to median `0.566` (`base_xy_too_far`).")
    add("")

    # Section 6: Unseen-4 Read-Only Context
    add("## 6. Read-Only Context: Frozen Phase 3B Unseen-4 (`674, 746, 829, 852`, 128 eps/run)")
    add("")
    u = rep["unseen4_readonly_context"]
    u_c42_b = u["clean_f0_es42"]["B42-D"]["success_count"]
    u_c42_d = u["clean_f0_es42"]["D'42"]["success_count"]
    u_c43_b = u["clean_f0_es42"]["B43-D"]["success_count"]
    u_c43_d = u["clean_f0_es42"]["D'43"]["success_count"]
    u_r42_b = sum(u[c]["B42-D"]["success_count"] for c in ROBUST_CONDS)
    u_r42_d = sum(u[c]["D'42"]["success_count"] for c in ROBUST_CONDS)
    u_r43_b = sum(u[c]["B43-D"]["success_count"] for c in ROBUST_CONDS)
    u_r43_d = sum(u[c]["D'43"]["success_count"] for c in ROBUST_CONDS)
    add(
        f"- **1-line read-only context (no tuning on unseen)**: On Unseen-4 pooled (`128` eps per run), "
        f"`clean_f0 es42` gives `B42-D` {u_c42_b}/128 vs `D'42` {u_c42_d}/128 and "
        f"`B43-D` {u_c43_b}/128 vs `D'43` {u_c43_d}/128; "
        f"under `robust es42/43/44` (`384` eps/arm), `B42-D` gets "
        f"{u_r42_b}/384 vs `D'42` {u_r42_d}/384, and "
        f"`B43-D` gets {u_r43_b}/384 vs `D'43` {u_r43_d}/384."
    )
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
