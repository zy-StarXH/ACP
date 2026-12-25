#!/usr/bin/env python3
"""CPU self-test for analyze_a831.py. Synthetic fixture is not an evaluation result."""
from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/A831/C/analysis"
SELF = OUT / "selftest"
FIXTURE = SELF / "fixture_NOT_EVAL"
HIST_META = ROOT / "artifacts/phase1_diagnosis/B/arm_base/capture_meta.json"
MOTION = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e/motions/jumping/onto_platform/box_jump_on_180_001__A361.npz"

import importlib.util

spec = importlib.util.spec_from_file_location("analyze_a831", OUT / "analyze_a831.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def meta_template() -> dict:
    meta = json.loads(HIST_META.read_text())
    meta["runner"]["num_envs"] = 8
    meta["runner"]["episodes"] = 8
    meta["runner"]["clip_regex"] = "^(?:box_jump_on_180_001__A361)$"
    return meta


def build_fixture(node_dir: Path) -> None:
    if node_dir.exists():
        shutil.rmtree(node_dir)
    node_dir.mkdir(parents=True)
    motion = np.load(MOTION)
    n = 8
    # Control steps 0..69 produce frames 1..70. Episode 1 ends at frame 35.
    steps = 70
    origin = np.zeros((n, 3), dtype=np.float32)
    init_qpos = np.zeros((n, 30), dtype=np.float32)
    init_qpos[:, 2] = 0.70
    init_qpos[:, 3] = 1.0
    init_qpos[:, 7:] = motion["joint_pos"][0]
    init_qvel = np.zeros((n, 29), dtype=np.float32)
    init_ref_link = np.zeros((n, 9, 3), dtype=np.float32)
    init_meas_link = np.zeros((n, 9, 3), dtype=np.float32)
    init_ref_link[:, 2, 2] = 0.70
    init_meas_link[:, 2, 2] = 0.70
    init_ref_flag = np.zeros((n, 9), dtype=bool)
    init_ref_flag[:, 3] = True
    init_ref_flag[:, 4] = True
    init_meas_flag = np.zeros((n, 9), dtype=np.float32)

    active = np.zeros((steps, n), dtype=bool)
    dones = np.zeros((steps, n), dtype=bool)
    first_done = np.zeros((steps, n), dtype=bool)
    reset_terminated = np.zeros((steps, n), dtype=bool)
    bad = np.zeros((steps, n), dtype=bool)
    term = np.zeros((steps, n, 8), dtype=bool)
    qpos = np.zeros((steps, n, 30), dtype=np.float32)
    qvel = np.zeros((steps, n, 29), dtype=np.float32)
    ref_link = np.zeros((steps, n, 9, 3), dtype=np.float32)
    meas_link = np.zeros((steps, n, 9, 3), dtype=np.float32)
    ref_flag = np.zeros((steps, n, 9), dtype=bool)
    meas_flag = np.zeros((steps, n, 9), dtype=np.float32)
    force = np.zeros((steps, n, 9, 4, 3), dtype=np.float32)
    found = np.zeros((steps, n, 9), dtype=np.float32)
    cp = np.zeros((steps, n, 9, 3), dtype=np.float32)
    target = np.zeros((steps, n, 23), dtype=np.float32)
    ctrl = np.zeros((steps, n, 46), dtype=np.float32)
    xy = np.zeros((steps, n), dtype=np.float32)
    maxxy = np.zeros((steps, n), dtype=np.float32)
    maxdev = np.zeros((steps, n), dtype=np.float32)
    frame_local1 = np.zeros((steps, n), dtype=np.int64)

    # term order from historical meta
    # time_out, dataset_exhausted, illegal_reset_contact, base_pos_too_far,
    # base_pg_too_far, base_xy_too_far, foot_pos_too_far, contact_violation
    end_frame = {env: 70 for env in range(n)}
    end_frame[1] = 35

    for env in range(n):
        last = end_frame[env]
        for frame in range(1, last + 1):
            t = frame - 1
            active[t, env] = True
            frame_local1[t, env] = frame
            # reference pelvis rises after frame 32
            ref_z = 0.70 if frame <= 32 else 0.70 + 0.28 * min(1.0, (frame - 32) / 13.0)
            ref_link[t, env, 2, 2] = ref_z
            meas_z = 0.70 if env != 0 else (0.70 if frame <= 32 else 0.70 + 0.28 * min(1.0, (frame - 32) / 13.0))
            if env == 2:
                meas_z = 0.70
            meas_link[t, env, 2, 2] = meas_z
            qpos[t, env, 2] = meas_z
            qpos[t, env, 3] = 1.0
            qpos[t, env, 7:] = motion["joint_pos"][min(frame, motion["joint_pos"].shape[0] - 1)]
            qvel[t, env, 2] = 0.0 if frame < 40 else 0.4
            target[t, env] = qpos[t, env, 7:]
            # feet
            meas_link[t, env, 3] = [0.10, 0.05, 0.04]
            meas_link[t, env, 4] = [-0.10, 0.05, 0.04]
            ref_link[t, env, 3] = [0.10, 0.05, 0.04]
            ref_link[t, env, 4] = [-0.10, 0.05, 0.04]

            both_support = 27 <= frame <= 39
            airborne = 41 <= frame <= 58
            landing = frame >= 59
            if both_support or frame < 27 or (frame == 40):
                # episode 0 keeps both feet down through 39; others drop right foot
                left_on = True
                right_on = True if env == 0 or frame < 27 else False
                if frame == 40:
                    left_on = False
                    right_on = True
            elif airborne:
                left_on = False
                right_on = False
                meas_link[t, env, 3, 2] = 0.30
                meas_link[t, env, 4, 2] = 0.30
            elif landing and env == 0:
                left_on = True
                right_on = True
                meas_link[t, env, 3] = [0.08, -0.38, 0.47]
                meas_link[t, env, 4] = [-0.16, -0.42, 0.47]
            else:
                left_on = True
                right_on = False

            if env == 1 and frame >= 30:
                left_on = True
                right_on = True

            for body, on, pos in (
                (3, left_on, meas_link[t, env, 3]),
                (4, right_on, meas_link[t, env, 4]),
            ):
                if on:
                    meas_flag[t, env, body] = 1.0
                    force[t, env, body, :, 2] = 50.0
                    found[t, env, body] = 1.0
                    cp[t, env, body] = pos
                    if landing and env == 0 and frame >= 59:
                        cp[t, env, body, 2] = 0.433084
                    else:
                        cp[t, env, body, 2] = 0.0
            # reference markers follow the historical 831 pattern
            if frame <= 39:
                ref_flag[t, env, 3] = True
                ref_flag[t, env, 4] = True
            elif frame == 40:
                ref_flag[t, env, 4] = True
            elif frame >= 59:
                ref_flag[t, env, 3] = True
                ref_flag[t, env, 4] = True

            xy[t, env] = 0.1
            maxxy[t, env] = 0.2
            maxdev[t, env] = 0.2 if env == 0 else 0.5

        t_end = last - 1
        dones[t_end, env] = True
        first_done[t_end, env] = True
        if env == 0:
            term[t_end, env, 1] = True  # dataset_exhausted, survive and success and strict
            reset_terminated[t_end, env] = False
        else:
            term[t_end, env, 6] = True  # foot_pos_too_far
            reset_terminated[t_end, env] = True

    np.savez(
        node_dir / "capture.npz",
        init_motion_id=np.full(n, 831, dtype=np.int64),
        init_frame_local=np.zeros(n, dtype=np.int64),
        init_origin=origin,
        init_qpos=init_qpos,
        init_qvel=init_qvel,
        init_ref_link_pos=init_ref_link,
        init_meas_link_pos=init_meas_link,
        init_ref_flag=init_ref_flag,
        init_meas_flag=init_meas_flag,
        init_ref_q=np.asarray(motion["joint_pos"][0], dtype=np.float32)[None, :].repeat(n, axis=0),
        active=active,
        qpos=qpos,
        qvel=qvel,
        dones=dones,
        term_flags=term,
        reset_terminated=reset_terminated,
        bad=bad,
        first_done_active=first_done,
        ref_link_pos=ref_link,
        meas_link_pos=meas_link,
        ref_flag=ref_flag,
        meas_flag=meas_flag,
        acp_force_history=force,
        cp_found=found,
        cp_pos=cp,
        joint_pos_target=target,
        ctrl=ctrl,
        xy=xy,
        maxxy_run=maxxy,
        maxdev_run=maxdev,
        frame_local1=frame_local1,
    )
    (node_dir / "capture_meta.json").write_text(json.dumps(meta_template()))
    (node_dir / "output_validation.json").write_text(json.dumps({"ok": True, "fixture": "NOT_EVAL"}))
    (node_dir / "robust_eval.json").write_text(
        json.dumps(
            {
                "clips": [
                    {
                        "clip": "box_jump_on_180_001__A361",
                        "episodes": 8,
                        "unfinished": 0,
                        "survive": 1 / 8,
                        "success": 1 / 8,
                        "strict_success": 1 / 8,
                    }
                ]
            }
        )
    )


def read_episodes(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    SELF.mkdir(parents=True, exist_ok=True)
    eval_root = FIXTURE / "eval"
    node = "A831_1000"
    node_b = "H0_30000"
    build_fixture(eval_root / node)
    build_fixture(eval_root / node_b)
    out_dir = SELF / "out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    result = analyze.run_analysis(eval_root, out_dir, (node, node_b), render=True)
    if not result.get("ok"):
        raise SystemExit(f"analysis failed: {result}")
    rows = read_episodes(out_dir / "nodes" / node / "episodes.csv")
    by_ep = {int(row["episode"]): row for row in rows}
    errors = []

    ep0 = by_ep[0]
    if ep0["success"] != "1" or ep0["strict_success"] != "1" or ep0["survive"] != "1":
        errors.append(f"ep0 score {ep0['success']} {ep0['strict_success']} {ep0['survive']}")
    if ep0["double_support_force_27_39"] != "13" or ep0["window_27_39_complete"] != "1":
        errors.append(f"ep0 double support {ep0['double_support_force_27_39']}")
    if abs(float(ep0["pelvis_rise_f45_minus_f32_m"]) - 0.28) > 1e-4:
        errors.append(f"ep0 pelvis rise {ep0['pelvis_rise_f45_minus_f32_m']}")
    if ep0["double_air_force_41_45"] != "5":
        errors.append(f"ep0 air {ep0['double_air_force_41_45']}")
    if int(ep0["flight_frames"]) < 18:
        errors.append(f"ep0 flight {ep0['flight_frames']}")
    if ep0["stable_box_landing"] != "1" or ep0["stable_box_landing_frame"] != "59":
        errors.append(f"ep0 landing {ep0['stable_box_landing']} {ep0['stable_box_landing_frame']}")
    if ep0.get("stable_box_landing_original") != "1" or ep0.get("landing_xy_changed") != "0":
        errors.append(
            f"ep0 original landing {ep0.get('stable_box_landing_original')} changed {ep0.get('landing_xy_changed')}"
        )
    if ep0["force_flag_match"] != "1":
        errors.append("ep0 force flag mismatch")
    if ep0["padded"] != "0":
        errors.append("ep0 padded")

    ep1 = by_ep[1]
    if ep1["last_frame"] != "35" or ep1["window_27_39_complete"] != "0":
        errors.append(f"ep1 window completeness {ep1['last_frame']} {ep1['window_27_39_complete']}")
    if ep1["window_27_39_observed"] != "9":
        errors.append(f"ep1 observed {ep1['window_27_39_observed']}")
    if ep1["pelvis_rise_f45_minus_f32_m"] != "NONE":
        errors.append("ep1 pelvis rise was padded")
    if ep1["window_41_45_observed"] != "0" or ep1["double_air_force_41_45"] != "0":
        errors.append("ep1 air window padded")
    if ep1["success"] != "0":
        errors.append("ep1 should fail")

    # frames file must not contain padded frames past termination
    import gzip

    with gzip.open(out_dir / "nodes" / node / "frames.csv.gz", "rt") as handle:
        frames = list(csv.DictReader(handle))
    ep1_frames = [int(row["frame"]) for row in frames if row["episode"] == "1"]
    if ep1_frames != list(range(0, 36)):
        errors.append(f"ep1 frames {ep1_frames[:3]}..{ep1_frames[-3:]} n={len(ep1_frames)}")
    if any(row["frame"] == "45" and row["episode"] == "1" for row in frames):
        errors.append("ep1 frame 45 present")

    summary = json.loads((out_dir / "summary.json").read_text())
    if summary["score_match"][node] is not True or summary["score_match"][node_b] is not True:
        errors.append("official score mismatch")
    common = list(csv.DictReader((out_dir / "common_frames.csv").open()))
    ep1_common = next(row for row in common if row["episode"] == "1")
    if ep1_common["last_frame"] != "35" or ep1_common["padded"] != "0":
        errors.append(f"common frames padded or wrong: {ep1_common}")
    key = out_dir / "keyframes" / "ep0_f032.png"
    if not key.is_file():
        errors.append("missing keyframe")
    curve = out_dir / "curves" / "ep0_pelvis_knee_contact.png"
    if not curve.is_file():
        errors.append("missing curve")

    # Readiness is recorded only. Real eval may already be complete; the fixture stays separate.
    real = analyze.readiness(ROOT / "artifacts/A831/B/eval", analyze.NODES)

    payload = {
        "ok": not errors,
        "errors": errors,
        "fixture": str(eval_root),
        "fixture_is_eval": False,
        "real_eval_ready": real["any_ready"],
        "ep0": {k: ep0[k] for k in (
            "success",
            "strict_success",
            "double_support_force_27_39",
            "pelvis_rise_f45_minus_f32_m",
            "double_air_force_41_45",
            "flight_frames",
            "stable_box_landing_frame",
        )},
        "ep1_no_padding": {
            "last_frame": ep1["last_frame"],
            "window_27_39_observed": ep1["window_27_39_observed"],
            "pelvis_rise": ep1["pelvis_rise_f45_minus_f32_m"],
        },
        "keyframe": str(key),
        "curve": str(curve),
    }
    (SELF / "selftest_result.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
