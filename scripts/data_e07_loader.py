#!/usr/bin/env python3
"""E07: compare the dataset with the repository TerrainMotion loader contract.

The project environment does not have mjlab, mujoco, or instinct_mj installed.
This script records that import failure and checks the arrays the loader reads:
joint order, world coordinates, fps, and finite values. It does not construct
AcpTerrainMotion.
"""

from __future__ import annotations

import json
import re
import traceback
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("/root/gpufree-data/ACP")
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
OUT = ROOT / "artifacts/phase0/dataset/e07_loader.json"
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
MOTION_KEYS = ("framerate", "joint_names", "joint_pos", "base_pos_w", "base_quat_w")
CONTACT_KEYS = ("framerate", "body_names", "contact_flag", "contact_pos_w")


def hinge_names(xml_text: str) -> list[str]:
    names = re.findall(r'<joint name="([^"]+)"', xml_text)
    return [name for name in names if name != "floating_base_joint"]


def try_import() -> dict:
    try:
        import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as cfg  # type: ignore

        return {
            "ok": True,
            "module": "instinct_mj.tasks.acp.config.g1.acp_tracking_cfg",
            "has_acp_terrain_motion": hasattr(cfg, "AcpTerrainMotion"),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "module": "instinct_mj.tasks.acp.config.g1.acp_tracking_cfg",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(limit=4),
        }


def main() -> None:
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text())
    if state.get("status") in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
        raise SystemExit(f"paused: {state.get('status')}")
    source_bodies = re.search(
        r'CONTACT_BODIES = \((.*?)\)',
        (ROOT / "InstinctMJ/src/instinct_mj/rl/acp/planner.py").read_text(),
        re.S,
    )
    source_tuple = tuple(re.findall(r'"([^"]+)"', source_bodies.group(1))) if source_bodies else ()
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    bundled_xml = (DATA / meta["robot_model"]).read_text()
    repo_xml = (ROOT / "InstinctMJ/src/instinct_mj/assets/resources/acp_g1/g1_29dof.xml").read_text()
    bundled_hinges = hinge_names(bundled_xml)
    repo_hinges = hinge_names(repo_xml)
    import_result = try_import()

    problems = []
    fps = {}
    joint_orders = {}
    body_orders = {}
    link_orders = {}
    max_quat_err = 0.0
    nonfinite = []
    shape_errors = []
    missing_keys = []
    params_clips = 0
    params_simplified = {}
    params_wrists = {}
    reorder_identity_vs_bundle = True
    clips = 0
    for item in meta["motion_files"]:
        clips += 1
        motion_path = DATA / item["motion_file"]
        side_path = DATA / (item["motion_file"][:-4] + ".contacts.npz")
        with np.load(motion_path, allow_pickle=True) as motion:
            absent = [key for key in MOTION_KEYS if key not in motion.files]
            if absent:
                missing_keys.append({"file": item["motion_file"], "missing": absent})
                continue
            names = [str(x) for x in motion["joint_names"].tolist()]
            rate = int(motion["framerate"])
            pos = np.asarray(motion["joint_pos"])
            base = np.asarray(motion["base_pos_w"])
            quat = np.asarray(motion["base_quat_w"])
        joint_orders[tuple(names)] = joint_orders.get(tuple(names), 0) + 1
        fps[rate] = fps.get(rate, 0) + 1
        if names != bundled_hinges:
            reorder_identity_vs_bundle = False
        if pos.ndim != 2 or pos.shape[1] != len(names) or base.shape != (pos.shape[0], 3) or quat.shape != (pos.shape[0], 4):
            shape_errors.append(item["motion_file"])
        if not (np.isfinite(pos).all() and np.isfinite(base).all() and np.isfinite(quat).all()):
            nonfinite.append(item["motion_file"])
        else:
            max_quat_err = max(max_quat_err, float(np.max(np.abs(np.linalg.norm(quat, axis=1) - 1.0))))
        if not side_path.is_file():
            problems.append(f"missing sidecar {side_path.name}")
            continue
        with np.load(side_path, allow_pickle=True) as side:
            absent = [key for key in CONTACT_KEYS if key not in side.files]
            if absent:
                missing_keys.append({"file": side_path.name, "missing": absent})
                continue
            if "params" in side.files:
                params_clips += 1
                parsed = json.loads(str(side["params"].item()))
                flag = str(parsed.get("simplified_collision"))
                wrist = str(parsed.get("articulated_wrists"))
                params_simplified[flag] = params_simplified.get(flag, 0) + 1
                params_wrists[wrist] = params_wrists.get(wrist, 0) + 1
            bodies = [str(x) for x in side["body_names"].tolist()]
            links = [str(x) for x in side["link_names"].tolist()] if "link_names" in side.files else None
            flag = np.asarray(side["contact_flag"])
            cpos = np.asarray(side["contact_pos_w"])
            body_orders[tuple(bodies)] = body_orders.get(tuple(bodies), 0) + 1
            if links is not None:
                link_orders[tuple(links)] = link_orders.get(tuple(links), 0) + 1
            if int(side["framerate"]) != rate or flag.shape[0] != pos.shape[0] or flag.shape[1] != len(bodies):
                shape_errors.append(side_path.name)
            if cpos.shape[:2] != flag.shape or cpos.shape[2] != 3:
                shape_errors.append(side_path.name + ":contact_pos_w")
            if not np.isfinite(cpos).all():
                nonfinite.append(side_path.name)

    file_order = list(next(iter(joint_orders))) if len(joint_orders) == 1 else None
    body_order = list(next(iter(body_orders))) if len(body_orders) == 1 else None
    link_order = list(next(iter(link_orders))) if len(link_orders) == 1 else None
    if source_tuple != CONTACT_BODIES:
        problems.append("planner.py CONTACT_BODIES differs from the expected nine-body order")
    if body_order != list(CONTACT_BODIES):
        problems.append("sidecar body_names differ from CONTACT_BODIES")
    if link_order != list(CONTACT_LINKS):
        problems.append("sidecar link_names differ from CONTACT_LINKS")
    if file_order != bundled_hinges:
        problems.append("joint_names differ from the bundled 23-dof XML hinge order")
    if bundled_hinges != repo_hinges:
        problems.append("bundled XML hinge order differs from InstinctMJ g1_29dof.xml")
    if fps != {50: clips}:
        problems.append(f"framerate counts are {fps}, loader target is 50")
    if int(meta.get("framerate_hz", -1)) != 50:
        problems.append("metadata framerate_hz is not 50")
    if nonfinite:
        problems.append(f"nonfinite arrays: {len(nonfinite)}")
    if shape_errors:
        problems.append(f"shape mismatches: {len(shape_errors)}")
    if missing_keys:
        problems.append(f"missing loader keys: {len(missing_keys)}")
    if max_quat_err > 1e-3:
        problems.append(f"base_quat_w is not unit length, max abs error {max_quat_err}")

    report = {
        "executed_loader": False,
        "import_attempt": import_result,
        "loader": {
            "class": "AcpTerrainMotion",
            "module": "instinct_mj.tasks.acp.config.g1.acp_tracking_cfg",
            "reader": "AmassMotion._read_retargetted_motion_file",
            "reason_not_executed": "mjlab, mujoco, and instinct_mj are not installed; .conda/acp/bin/python is absent. Constructing the loader needs the articulation joint order and forward kinematics.",
            "reorder": "joint_pos columns are indexed by joint_names.index(sim_name) for sim_joint_names = entity.joint_names, assigned in MotionReferenceManager from the MJCF articulation.",
            "reorder_executed": False,
            "file_order_matches_bundled_xml_hinges": file_order == bundled_hinges,
            "file_order_matches_repo_g1_29dof_hinges": file_order == repo_hinges,
            "identity_permutation_if_sim_order_matches_xml": reorder_identity_vs_bundle and file_order == bundled_hinges,
        },
        "coordinates": {
            "base_pos_w": "pelvis world position, meters, z up, as dataset README and the qpos columns 0-2",
            "base_quat_w": "pelvis world orientation, unit quaternion wxyz, qpos columns 3-6",
            "joint_pos": "23 hinge angles, radians, qpos columns 7-29",
            "contact_pos_w": "world contact point, meters, read when contact_flag is true",
            "base_link": meta.get("base_link"),
        },
        "fps": {
            "metadata_framerate_hz": meta.get("framerate_hz"),
            "file_framerate_counts": {str(k): v for k, v in fps.items()},
            "loader_target_hz": 50,
            "command_frame_interval_s": 0.02,
        },
        "finite": {
            "clips": clips,
            "nonfinite_files": nonfinite[:30],
            "nonfinite_count": len(nonfinite),
            "max_abs_quat_norm_error": max_quat_err,
            "shape_error_count": len(shape_errors),
            "missing_key_count": len(missing_keys),
        },
        "names": {
            "joint_names": file_order,
            "bundled_xml_hinges": bundled_hinges,
            "repo_xml_hinges": repo_hinges,
            "body_names": body_order,
            "contact_bodies_source": list(source_tuple),
            "link_names": link_order,
            "contact_links_expected": list(CONTACT_LINKS),
            "joint_order_variants": len(joint_orders),
            "body_order_variants": len(body_orders),
        },
        "sidecar_params_field_clips": params_clips,
        "sidecar_params_simplified_collision": params_simplified,
        "sidecar_params_articulated_wrists": params_wrists,
        "sidecar_params_note": "AcpReferenceContacts checks params only when the field exists. Clips without it skip the simplified_collision and articulated_wrists comparison. The v1 env defaults to simplified_collision=True and allow_label_collision_mismatch=True, so a stored False is accepted with a notice rather than a hard error.",
        "problems": problems,
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"import_ok": import_result["ok"], "problems": len(problems), "clips": clips, "quat_err": max_quat_err}, ensure_ascii=False))
    for item in problems:
        print("PROBLEM", item)


if __name__ == "__main__":
    main()
