#!/usr/bin/env python3
"""E07: load the dataset with the real AcpTerrainMotion class.

Constructs mjlab's ACP G1 entity for the simulation joint order, then loads
every clip through AcpTerrainMotion on CPU. The stock pytorch-kinematics
callback raises KeyError on MuJoCo 4 hinge types, so forward kinematics uses
MuJoCo on the same compiled G1. Contact sidecars are read with the task's
contacts_sidecar_path. This does not train and does not write PROJECT_STATE.
"""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/root/gpufree-data/ACP")
os.environ["HOME"] = str(ROOT / "tmp" / "home")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
Path(os.environ["HOME"]).mkdir(parents=True, exist_ok=True)

import mujoco
import numpy as np
import torch
import yaml
from mjlab.entity import Entity

import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_cfg
from instinct_mj.motion_reference.motion_reference_manager import MotionReferenceManager
from instinct_mj.rl.acp.planner import CONTACT_BODIES, CONTACT_LINKS, TRACKED_LINKS
from instinct_mj.tasks.acp.mdp.commands import AcpReferenceContacts, contacts_sidecar_path

DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
OUT = ROOT / "artifacts/phase0/dataset/e07_runtime.json"


class _Data:
    def __init__(self, limits: torch.Tensor) -> None:
        self.joint_pos_limits = limits


class _View:
    def __init__(self, names: tuple[str, ...], limits: torch.Tensor) -> None:
        self.joint_names = names
        self.num_joints = len(names)
        self.data = _Data(limits)


def joint_limits(model: mujoco.MjModel, names: tuple[str, ...]) -> torch.Tensor:
    rows = []
    for name in names:
        joint_id = model.joint(name).id
        if model.jnt_limited[joint_id]:
            rows.append(model.jnt_range[joint_id].tolist())
        else:
            rows.append([-float("inf"), float("inf")])
    return torch.tensor(rows, dtype=torch.float32).unsqueeze(0)


def mujoco_fk(model: mujoco.MjModel, names: tuple[str, ...]):
    data = mujoco.MjData(model)
    addresses = [int(np.asarray(model.joint(name).qposadr).reshape(-1)[0]) for name in names]
    body_ids = [model.body(name).id for name in TRACKED_LINKS]
    root = int(model.jnt_qposadr[0])

    def forward(joint_pos: torch.Tensor) -> torch.Tensor:
        values = joint_pos.detach().cpu().numpy()
        out = np.empty((values.shape[0], len(body_ids), 7), np.float32)
        for index, joints in enumerate(values):
            data.qpos[:] = 0.0
            data.qpos[root + 3] = 1.0
            data.qpos[addresses] = joints
            mujoco.mj_kinematics(model, data)
            out[index, :, :3] = data.xpos[body_ids]
            out[index, :, 3:] = data.xquat[body_ids]
        return torch.from_numpy(out)

    data.qpos[:] = 0.0
    data.qpos[root + 3] = 1.0
    mujoco.mj_kinematics(model, data)
    pelvis = data.xpos[model.body("pelvis").id].copy()
    return forward, pelvis


def try_pytorch_kinematics(names: list[str]) -> dict:
    manager = MotionReferenceManager.__new__(MotionReferenceManager)
    manager.cfg = acp_cfg.motion_reference_cfg
    manager.device = torch.device("cpu")
    manager.sim_joint_names = list(names)
    manager._num_joints = len(names)
    try:
        manager._initialize_robot_kinematics()
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(limit=6),
        }
    return {"ok": True, "pk_joints": list(manager._robot_kinematics_chain.get_joint_parameter_names())}


def main() -> None:
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text())
    if state.get("status") in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
        raise SystemExit(f"paused: {state.get('status')}")
    torch.set_num_threads(4)
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    terrains = {int(item["terrain_id"]): item for item in meta["terrains"]}
    entity = Entity(acp_cfg.G1_CFG)
    sim_names = tuple(entity.joint_names)
    model = entity.compile()
    limits = joint_limits(model, sim_names)
    fk, pelvis_at_zero = mujoco_fk(model, sim_names)
    pk = try_pytorch_kinematics(list(sim_names))

    buffer_cfg = acp_cfg.TerrainMotionCfg()
    buffer_cfg.path = str(DATA)
    buffer_cfg.metadata_yaml = str(DATA / "metadata.yaml")
    buffer_cfg.buffer_device = "cpu"
    motion = acp_cfg.AcpTerrainMotion(
        buffer_cfg,
        articulation_view=_View(sim_names, limits),
        link_of_interests=list(TRACKED_LINKS),
        forward_kinematics_func=fk,
        device=torch.device("cpu"),
    )
    print(f"loading {motion.num_trajectories} clips", flush=True)
    motion.enable_trajectories(None)
    sequences = motion._all_motion_sequences
    problems: list[str] = []
    max_joint = 0.0
    max_base = 0.0
    max_quat = 0.0
    max_quat_norm = 0.0
    shortened_by_one = 0
    nonfinite = 0
    contact_nonfinite = 0
    fps_bad = 0
    shape_bad = 0
    terrain_bad = 0
    order_identity = True
    params_simplified: dict[str, int] = {}
    checked = 0
    sampled_frames = 0
    frame_mismatches = 0
    for index, path in enumerate(motion._all_motion_files):
        length = int(sequences.buffer_length[index])
        with np.load(path, allow_pickle=True) as raw:
            file_names = [str(name) for name in raw["joint_names"].tolist()]
            file_joint = np.asarray(raw["joint_pos"], dtype=np.float64)
            file_base = np.asarray(raw["base_pos_w"], dtype=np.float64)
            file_quat = np.asarray(raw["base_quat_w"], dtype=np.float64)
            rate = int(raw["framerate"])
        if file_names != list(sim_names):
            order_identity = False
        order = [file_names.index(name) for name in sim_names]
        source_length = int(file_joint.shape[0])
        loaded_joint = sequences.joint_pos[index].detach().cpu().numpy()
        loaded_base = sequences.base_pos_w[index].detach().cpu().numpy()
        loaded_quat = sequences.base_quat_w[index].detach().cpu().numpy()
        loaded_links = sequences.link_pos_w[index].detach().cpu().numpy()
        if loaded_joint.shape != (length, len(sim_names)) or loaded_base.shape != (length, 3) or loaded_quat.shape != (length, 4) or loaded_links.shape != (length, len(TRACKED_LINKS), 3):
            shape_bad += 1
        if source_length == length + 1:
            shortened_by_one += 1
            file_joint = file_joint[:-1]
            file_base = file_base[:-1]
            file_quat = file_quat[:-1]
        elif source_length != length:
            shape_bad += 1
        if rate != 50 or int(sequences.framerate[index]) != 50:
            fps_bad += 1
        if not (np.isfinite(loaded_joint).all() and np.isfinite(loaded_base).all() and np.isfinite(loaded_quat).all() and np.isfinite(loaded_links).all()):
            nonfinite += 1
        max_joint = max(max_joint, float(np.max(np.abs(loaded_joint - file_joint[:, order]))))
        max_base = max(max_base, float(np.max(np.abs(loaded_base - file_base))))
        same = np.max(np.abs(loaded_quat - file_quat), axis=1)
        flipped = np.max(np.abs(loaded_quat + file_quat), axis=1)
        max_quat = max(max_quat, float(np.minimum(same, flipped).max()))
        max_quat_norm = max(max_quat_norm, float(np.max(np.abs(np.linalg.norm(loaded_quat, axis=1) - 1.0))))
        terrain_id = int(motion._all_motion_terrain_ids[index])
        terrain = terrains.get(terrain_id)
        if terrain is None or not (DATA / terrain["terrain_file"]).is_file() or not (DATA / terrain["terrain_geoms"]).is_file():
            terrain_bad += 1
        sidecar = contacts_sidecar_path(path)
        with np.load(sidecar, allow_pickle=True) as side:
            bodies = [str(name) for name in side["body_names"].tolist()]
            links = [str(name) for name in side["link_names"].tolist()] if "link_names" in side.files else []
            flag = np.asarray(side["contact_flag"])
            pos = np.asarray(side["contact_pos_w"])
            if bodies != list(CONTACT_BODIES) or links != list(CONTACT_LINKS):
                problems.append(f"contact names {sidecar}")
            if int(side["framerate"]) != rate or flag.shape != (source_length, 9) or pos.shape != (source_length, 9, 3):
                shape_bad += 1
            # Exercise the repository's indexing rule at all retained sample times.
            timeline = SimpleNamespace(
                motion_ids=torch.zeros(length, dtype=torch.long),
                motion_time=torch.arange(length, dtype=torch.float32) / rate,
                table_fps=torch.tensor([float(side["framerate"])]),
                table_num_frames=torch.tensor([len(flag)]),
            )
            indices = AcpReferenceContacts.frame_index.fget(timeline)
            frame_mismatches += int((indices != torch.arange(length)).sum())
            sampled_frames += length
            if not np.isfinite(pos).all():
                contact_nonfinite += 1
            if "params" in side.files:
                parsed = json.loads(str(side["params"].item()))
                key = str(parsed.get("simplified_collision"))
                params_simplified[key] = params_simplified.get(key, 0) + 1
        checked += 1
        if checked % 200 == 0:
            print(f"checked {checked}", flush=True)
    if frame_mismatches:
        problems.append(f"contact frame mismatches: {frame_mismatches}")
    if shape_bad:
        problems.append(f"shape mismatches: {shape_bad}")
    if fps_bad:
        problems.append(f"fps mismatches: {fps_bad}")
    if nonfinite:
        problems.append(f"nonfinite motion buffers: {nonfinite}")
    if contact_nonfinite:
        problems.append(f"nonfinite contact positions: {contact_nonfinite}")
    if terrain_bad:
        problems.append(f"terrain mismatches: {terrain_bad}")
    if max_joint > 2e-4 or max_base > 1e-4 or max_quat > 1e-3:
        problems.append(f"loaded values differ from files: joint {max_joint} base {max_base} quat {max_quat}")
    if max_quat_norm > 1e-3:
        problems.append(f"quaternion norm error {max_quat_norm}")
    if list(motion.sim_joint_names) != list(sim_names):
        problems.append("loader sim_joint_names differ from the mjlab entity")
    if not np.allclose(pelvis_at_zero, 0.0, atol=1e-6):
        problems.append(f"zero free joint did not put the pelvis at the origin: {pelvis_at_zero.tolist()}")
    report = {
        "class": "AcpTerrainMotion",
        "clips_loaded": checked,
        "sampled_frames": sampled_frames,
        "contact_index_mismatches_at_sample_times": frame_mismatches,
        "device": "cpu",
        "sim_joint_names": list(motion.sim_joint_names),
        "file_order_is_sim_order": order_identity,
        "tracked_links": list(TRACKED_LINKS),
        "contact_bodies": list(CONTACT_BODIES),
        "shapes": {
            "joint_pos": [None, len(sim_names)],
            "base_pos_w": [None, 3],
            "base_quat_w": [None, 4],
            "link_pos_w": [None, len(TRACKED_LINKS), 3],
            "contact_flag": [None, 9],
            "contact_pos_w": [None, 9, 3],
        },
        "coordinates": {
            "base_pos_w": "meters, world, z up; loaded values match the npz",
            "base_quat_w": "unit quaternion wxyz; loaded values match the npz",
            "joint_pos": "radians, reordered to mjlab Entity.joint_names",
            "link_pos_w": "MuJoCo FK of the compiled ACP G1, then composed with base_pos_w and base_quat_w by AcpTerrainMotion",
            "pelvis_xyz_at_zero_free_joint": pelvis_at_zero.tolist(),
        },
        "errors_against_files": {
            "max_abs_joint_pos": max_joint,
            "max_abs_base_pos_w": max_base,
            "max_abs_base_quat_w_up_to_sign": max_quat,
            "max_abs_quat_norm_error": max_quat_norm,
        },
        "finite_failures": nonfinite + contact_nonfinite,
        "terrain_mismatches": terrain_bad,
        "fps_mismatches": fps_bad,
        "interpolated_length": "motion_interpolate_bilinear keeps ceil((N-1)/source_fps*target_fps) frames, floating point rounding can retain the last frame",
        "clips_shortened_by_one": shortened_by_one,
        "pytorch_kinematics": pk,
        "fk": "mujoco.mj_kinematics on Entity.compile() of G1_CFG (independent of the separate PK probe)",
        "sidecar_params_simplified_collision": params_simplified,
        "problems": problems,
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"clips": checked, "problems": len(problems), "max_joint": max_joint, "pk_ok": pk["ok"]}, ensure_ascii=False))
    for item in problems:
        print("PROBLEM", item)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
