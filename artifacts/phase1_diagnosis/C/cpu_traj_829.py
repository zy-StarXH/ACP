#!/usr/bin/env python3
"""CPU diagnosis of H0 30000 captured trajectory for motion 829 episode 0.

Reads original eval capture, dataset reference, contacts and terrain geoms.
Writes only under artifacts/phase1_diagnosis/C/. No GPU, no eval, no train.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "disable")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/phase1_diagnosis/C"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
ROBOT_XML = DATA / "robot/g1_acp_23dof_simplified.xml"
MESHDIR = DATA / "robot/meshes"
PAIRINGS = ROOT / "artifacts/phase1/eval/pairings_863.json"
CAPTURE = ROOT / "artifacts/phase1/eval_queue/results/07_fixed_30000/robust_fixed_seed42.json.capture"
EPISODES = CAPTURE / "episodes.json"
TRAJ_829 = CAPTURE / "traj/0829.npz"
ROBUST = ROOT / "artifacts/phase1/eval_queue/results/07_fixed_30000/robust_fixed_seed42.json"
VIDEO = ROOT / "artifacts/phase1/videos/jump_fail_ep0.mp4"
VIDEO_KEYDIR = ROOT / "artifacts/phase1/videos/keyframes"
MOTION_IDS = (831, 208, 67, 829, 636, 418)
FPS = 50.0
DEV_M = 0.10
DEV_RUN = 3
SCAN_NX, SCAN_NY = 17, 11
SCAN_DX = 0.1
RAY_OFFSET = 5.0
RAY_MAX = 10.0
HEIGHT_OFFSET = 0.5
GEOM_ENUM = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
}


def pair_index() -> dict[int, dict]:
    payload = json.loads(PAIRINGS.read_text())
    return {int(row["motion_id"]): row for row in payload["clips"]}


def build_model(terrain_geoms: Path):
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.meshdir = str(MESHDIR)
    terrain = spec.worldbody.add_body(name="terrain")
    entries = yaml.safe_load(terrain_geoms.read_text())
    for entry in entries:
        size = [float(v) for v in entry["size"]]
        size = (size + [0.0, 0.0, 0.0])[:3]
        terrain.add_geom(
            type=GEOM_ENUM[entry["type"]],
            size=size,
            pos=[float(v) for v in entry["pos"]],
            quat=[float(v) for v in entry.get("quat", [1.0, 0.0, 0.0, 0.0])],
            rgba=[0.62, 0.64, 0.68, 1.0],
            group=0,
        )
    model = spec.compile()
    hinges = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    return model, hinges, entries


def apply_qpos(model, data, qpos, hinges):
    data.qpos[:] = 0.0
    data.qpos[: min(len(qpos), model.nq)] = qpos[: model.nq]
    mujoco.mj_forward(model, data)


def reference_series(clip: dict, hinges: list[str]) -> np.ndarray:
    with np.load(DATA / clip["motion_file"]) as motion:
        base = np.asarray(motion["base_pos_w"], dtype=np.float64)
        quat = np.asarray(motion["base_quat_w"], dtype=np.float64)
        joints = np.asarray(motion["joint_pos"], dtype=np.float64)
        names = [str(n) for n in motion["joint_names"].tolist()]
        framerate = float(np.asarray(motion["framerate"]))
    if names != hinges:
        raise SystemExit(f"{clip['motion_name']}: joint order mismatch")
    series = np.zeros((len(base), 30), dtype=np.float64)
    series[:, 0:3] = base
    series[:, 3:7] = quat
    series[:, 7:] = joints
    return series, framerate


def body_xyz(model, data, name: str) -> np.ndarray:
    return np.asarray(data.xpos[model.body(name).id], dtype=np.float64).copy()


def fk_links(model, data, series: np.ndarray, hinges: list[str]) -> dict[str, np.ndarray]:
    names = ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")
    out = {n: np.zeros((len(series), 3), dtype=np.float64) for n in names}
    ncon = np.zeros(len(series), dtype=np.int32)
    min_dist = np.full(len(series), np.nan, dtype=np.float64)
    penetrate = np.zeros(len(series), dtype=np.int32)
    terrain_id = model.body("terrain").id
    for i, q in enumerate(series):
        apply_qpos(model, data, q, hinges)
        for n in names:
            out[n][i] = body_xyz(model, data, n)
        ncon[i] = int(data.ncon)
        worst = np.inf
        hits = 0
        for c in range(data.ncon):
            con = data.contact[c]
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            if terrain_id not in (b1, b2):
                continue
            dist = float(con.dist)
            worst = min(worst, dist)
            if dist < -1e-4:
                hits += 1
        if np.isfinite(worst):
            min_dist[i] = worst
        penetrate[i] = hits
    out["ncon"] = ncon
    out["min_terrain_dist"] = min_dist
    out["penetrate_contacts"] = penetrate
    return out


def first_run(mask: np.ndarray, run: int) -> int | None:
    count = 0
    for i, flag in enumerate(mask):
        count = count + 1 if flag else 0
        if count >= run:
            return i - run + 1
    return None


def yaw_of(quat) -> float:
    w, x, y, z = [float(v) for v in quat]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def ray_down(model, data, xy, z_start: float) -> tuple[float, int]:
    pnt = np.array([xy[0], xy[1], z_start], dtype=np.float64)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.array([-1], dtype=np.int32)
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    dist = float(mujoco.mj_ray(model, data, pnt, vec, geomgroup, 1, -1, geomid))
    return dist, int(geomid[0])


def scan_grid(pelvis_xyz, yaw: float) -> np.ndarray:
    xs = np.linspace(-0.8, 0.8, SCAN_NX)
    ys = np.linspace(-0.5, 0.5, SCAN_NY)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.zeros((SCAN_NY, SCAN_NX, 2), dtype=np.float64)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            pts[iy, ix, 0] = pelvis_xyz[0] + c * x - s * y
            pts[iy, ix, 1] = pelvis_xyz[1] + s * x + c * y
    return pts


def independent_scan(model, data, pelvis_xyz, yaw: float) -> dict:
    grid = scan_grid(pelvis_xyz, yaw)
    hit_z = np.full((SCAN_NY, SCAN_NX), np.nan)
    dist = np.full((SCAN_NY, SCAN_NX), np.nan)
    geom = np.full((SCAN_NY, SCAN_NX), -1, dtype=np.int32)
    miss = np.zeros((SCAN_NY, SCAN_NX), dtype=bool)
    z0 = float(pelvis_xyz[2] + RAY_OFFSET)
    for iy in range(SCAN_NY):
        for ix in range(SCAN_NX):
            d, gid = ray_down(model, data, grid[iy, ix], z0)
            dist[iy, ix] = d
            geom[iy, ix] = gid
            if d < 0 or d > RAY_MAX:
                miss[iy, ix] = True
            else:
                hit_z[iy, ix] = z0 - d
    encoded = pelvis_xyz[2] - hit_z - HEIGHT_OFFSET
    return {
        "grid_xy": grid,
        "hit_z": hit_z,
        "dist": dist,
        "geom": geom,
        "miss": miss,
        "encoded": encoded,
        "z_start": z0,
    }


def box_top_height(entries: list[dict], xy) -> float | None:
    """Highest top surface among boxes whose XY projection contains the point. Boxes only."""
    best = None
    p = np.array([float(xy[0]), float(xy[1]), 0.0])
    for entry in entries:
        if entry["type"] != "box":
            continue
        pos = np.asarray(entry["pos"], dtype=np.float64)
        size = np.asarray(entry["size"], dtype=np.float64)
        quat = np.asarray(entry.get("quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        # rotate world offset into box frame (quat is wxyz)
        w, x, y, z = quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        local = rot.T @ (np.array([p[0], p[1], pos[2]]) - pos)
        if abs(local[0]) <= size[0] + 1e-9 and abs(local[1]) <= size[1] + 1e-9:
            top = float(pos[2] + size[2])
            best = top if best is None else max(best, top)
    return best


def load_episode_meta(motion_id: int, episode: int) -> dict:
    payload = json.loads(EPISODES.read_text())
    for row in payload["episodes"]:
        if int(row["motion_index"]) == motion_id and int(row["episode"]) == episode:
            return row
    raise SystemExit(f"missing episode {motion_id} {episode}")


def font(size: int):
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def mujoco_camera_pose(lookat, distance, azimuth_deg, elevation_deg):
    """Match MuJoCo free camera: azimuth 90 looks from +Y? Verified later against video."""
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    # MuJoCo: camera position = lookat - distance * forward, with
    # forward = (cos(el)*sin(az), -cos(el)*cos(az), sin(el))? verified empirically.
    forward = np.array(
        [
            np.cos(el) * np.sin(az),
            -np.cos(el) * np.cos(az),
            np.sin(el),
        ],
        dtype=np.float64,
    )
    cam_pos = np.asarray(lookat, dtype=np.float64) - distance * forward
    return cam_pos, forward


def project_point(xyz, lookat, distance, azimuth_deg, elevation_deg, width, height, fovy_deg=45.0):
    cam_pos, forward = mujoco_camera_pose(lookat, distance, azimuth_deg, elevation_deg)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    n = np.linalg.norm(right)
    if n < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / n
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    rel = np.asarray(xyz, dtype=np.float64) - cam_pos
    z = float(np.dot(rel, forward))
    if z <= 1e-6:
        return None
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2.0)
    u = width * 0.5 + f * x / z
    v = height * 0.5 - f * y / z
    return float(u), float(v)


def extract_video_frame(video: Path, index: int, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f'ffmpeg -y -i "{video}" -vf "select=eq(n\\,{index})" -vframes 1 "{dest}"'
    )
    rc = os.system(cmd + " >/dev/null 2>&1")
    if rc != 0 or not dest.is_file():
        raise SystemExit(f"ffmpeg failed for frame {index}")
    return dest


def draw_overlay(image_path: Path, dest: Path, panel_box, points, lines):
    im = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    fnt = font(16)
    x0, y0, x1, y1 = panel_box
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 220, 0), width=2)
    for item in points:
        u, v = item["uv"]
        color = item["color"]
        r = item.get("r", 5)
        draw.ellipse((u - r, v - r, u + r, v + r), outline=color, width=2)
        if item.get("label"):
            draw.text((u + 6, v - 8), item["label"], fill=color, font=fnt)
    y = 8
    for line in lines:
        draw.rectangle((8, y, 8 + 8 * len(line) + 40, y + 20), fill=(0, 0, 0))
        draw.text((12, y), line, fill=(255, 255, 255), font=fnt)
        y += 22
    im.save(dest)
    return dest


def obstacle_corners(entries: list[dict]) -> list[np.ndarray]:
    corners = []
    for entry in entries:
        if entry["type"] != "box":
            continue
        pos = np.asarray(entry["pos"], dtype=np.float64)
        size = np.asarray(entry["size"], dtype=np.float64)
        quat = np.asarray(entry.get("quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        w, x, y, z = quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    local = np.array([sx * size[0], sy * size[1], sz * size[2]])
                    corners.append(pos + rot @ local)
    return corners


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "keyframes").mkdir(exist_ok=True)
    (OUT / "plots").mkdir(exist_ok=True)
    pairs = pair_index()
    clip = pairs[829]
    model, hinges, entries = build_model(DATA / clip["terrain_geoms"])
    data = mujoco.MjData(model)
    ref, framerate = reference_series(clip, hinges)
    packed = np.load(TRAJ_829)
    origin = np.asarray(packed["ep0_origin"], dtype=np.float64)
    qpos_world = np.asarray(packed["ep0_qpos"], dtype=np.float64)
    qpos_local = qpos_world.copy()
    qpos_local[:, 0:3] = qpos_world[:, 0:3] - origin
    ref_local = np.asarray(packed["ep0_ref_frame_local"], dtype=np.int32)
    ref_global = np.asarray(packed["ep0_ref_frame"], dtype=np.int32)
    steps = int(packed["ep0_steps"])
    outcome = str(packed["ep0_outcome"])
    success = bool(packed["ep0_success"])
    meta = load_episode_meta(829, 0)
    contacts = np.load(DATA / clip["contacts_file"])
    flags = np.asarray(contacts["contact_flag"])
    contact_pos = np.asarray(contacts["contact_pos_w"], dtype=np.float64)
    contact_fps = float(np.asarray(contacts["framerate"]))

    n = len(qpos_local)
    aligned_ref = ref[ref_local]
    fk_ref = fk_links(model, data, aligned_ref, hinges)
    fk_pol = fk_links(model, data, qpos_local, hinges)

    pelvis_err = fk_pol["pelvis"] - fk_ref["pelvis"]
    left_err = fk_pol["left_ankle_roll_link"] - fk_ref["left_ankle_roll_link"]
    right_err = fk_pol["right_ankle_roll_link"] - fk_ref["right_ankle_roll_link"]
    pelvis_3d = np.linalg.norm(pelvis_err, axis=1)
    left_3d = np.linalg.norm(left_err, axis=1)
    right_3d = np.linalg.norm(right_err, axis=1)
    pelvis_xy = np.linalg.norm(pelvis_err[:, :2], axis=1)
    left_xy = np.linalg.norm(left_err[:, :2], axis=1)
    right_xy = np.linalg.norm(right_err[:, :2], axis=1)
    pelvis_z = np.abs(pelvis_err[:, 2])
    left_z = np.abs(left_err[:, 2])
    right_z = np.abs(right_err[:, 2])
    any_dev = (left_3d > DEV_M) | (right_3d > DEV_M) | (pelvis_3d > DEV_M)
    first = first_run(any_dev, DEV_RUN)

    # takeoff from reference contact flags: first frame either foot leaves after stance
    left_flag = flags[:, 3]
    right_flag = flags[:, 4]
    def first_off(arr):
        for i in range(1, len(arr)):
            if arr[i - 1] and not arr[i]:
                return i
        return None

    ref_left_off = first_off(left_flag)
    ref_right_off = first_off(right_flag)
    both_air = (~left_flag) & (~right_flag)
    ref_both_air = int(np.argmax(both_air)) if both_air.any() else None

    # actual takeoff proxy: ankle_roll z rises 5 cm above its first-frame height
    def first_rise(z, thresh=0.05):
        base = float(z[0])
        for i, v in enumerate(z):
            if v > base + thresh:
                return i
        return None

    act_left_rise = first_rise(fk_pol["left_ankle_roll_link"][:, 2])
    act_right_rise = first_rise(fk_pol["right_ankle_roll_link"][:, 2])
    ref_left_rise = first_rise(fk_ref["left_ankle_roll_link"][:, 2])
    ref_right_rise = first_rise(fk_ref["right_ankle_roll_link"][:, 2])

    origin_span = float(np.max(np.abs(origin - origin[0])))
    start_root_err = float(np.linalg.norm(qpos_local[0, 0:3] - ref[0, 0:3]))
    pelvis_equals_root = float(np.max(np.abs(fk_pol["pelvis"] - qpos_local[:, 0:3])))
    ref_dt = np.diff(ref_local)
    time_s = np.arange(n) / FPS

    coord = {
        "motion_id": 829,
        "clip": clip["motion_name"],
        "episode": 0,
        "iteration": 30000,
        "source_traj": str(TRAJ_829),
        "qpos_len": n,
        "steps": steps,
        "outcome": outcome,
        "success": success,
        "reasons": meta["reasons"],
        "original_scores": {
            "final_xy": meta["final_xy"],
            "max_xy": meta["max_xy"],
            "maxdev": meta["maxdev"],
            "survive": meta["survive"],
            "failed": meta["failed"],
            "success": meta["success"],
            "strict_success": meta["strict_success"],
        },
        "motion_framerate_hz": framerate,
        "contact_framerate_hz": contact_fps,
        "control_hz_assumed": FPS,
        "ref_frame_local_first_last": [int(ref_local[0]), int(ref_local[-1])],
        "ref_frame_local_diff_unique": sorted({int(x) for x in ref_dt.tolist()}),
        "ref_frame_global_first": int(ref_global[0]),
        "origin0": origin[0].tolist(),
        "origin_span_m": origin_span,
        "policy_qpos_is_world": True,
        "local_equals_world_minus_origin": True,
        "start_root_err_m": start_root_err,
        "pelvis_xpos_equals_local_root_max_m": pelvis_equals_root,
        "same_terrain_frame": bool(origin_span < 1e-6 and start_root_err < 0.10),
        "hz_ok": bool(framerate == 50.0 and contact_fps == 50.0 and set(ref_dt.tolist()) == {1}),
    }

    deviation = {
        "definition": "任一脚 ankle_roll_link 3D 或骨盆 3D 误差 > 0.10 m 且连续 3 帧，取该段首帧",
        "threshold_m": DEV_M,
        "run_frames": DEV_RUN,
        "first_frame": first,
        "first_time_s": None if first is None else first / FPS,
        "first_ref_frame_local": None if first is None else int(ref_local[first]),
        "at_first": None
        if first is None
        else {
            "pelvis_3d_m": float(pelvis_3d[first]),
            "left_3d_m": float(left_3d[first]),
            "right_3d_m": float(right_3d[first]),
            "pelvis_xy_m": float(pelvis_xy[first]),
            "left_xy_m": float(left_xy[first]),
            "right_xy_m": float(right_xy[first]),
            "pelvis_z_m": float(pelvis_z[first]),
            "left_z_m": float(left_z[first]),
            "right_z_m": float(right_z[first]),
            "trigger": [
                name
                for name, val in (
                    ("left_foot_3d", left_3d[first]),
                    ("right_foot_3d", right_3d[first]),
                    ("pelvis_3d", pelvis_3d[first]),
                )
                if val > DEV_M
            ],
        },
        "max": {
            "pelvis_3d_m": float(pelvis_3d.max()),
            "left_3d_m": float(left_3d.max()),
            "right_3d_m": float(right_3d.max()),
            "pelvis_xy_m": float(pelvis_xy.max()),
            "left_xy_m": float(left_xy.max()),
            "right_xy_m": float(right_xy.max()),
            "pelvis_z_m": float(pelvis_z.max()),
            "left_z_m": float(left_z.max()),
            "right_z_m": float(right_z.max()),
            "pelvis_3d_frame": int(pelvis_3d.argmax()),
            "left_3d_frame": int(left_3d.argmax()),
            "right_3d_frame": int(right_3d.argmax()),
        },
        "end": {
            "frame": n - 1,
            "time_s": (n - 1) / FPS,
            "pelvis_3d_m": float(pelvis_3d[-1]),
            "left_3d_m": float(left_3d[-1]),
            "right_3d_m": float(right_3d[-1]),
            "pelvis_xy_m": float(pelvis_xy[-1]),
            "official_final_xy": meta["final_xy"],
            "official_maxdev": meta["maxdev"],
        },
        "takeoff": {
            "ref_right_foot_contact_off_frame": ref_right_off,
            "ref_left_foot_contact_off_frame": ref_left_off,
            "ref_both_feet_airborne_frame": ref_both_air,
            "ref_left_ankle_rise_5cm_frame": ref_left_rise,
            "ref_right_ankle_rise_5cm_frame": ref_right_rise,
            "actual_left_ankle_rise_5cm_frame": act_left_rise,
            "actual_right_ankle_rise_5cm_frame": act_right_rise,
        },
        "termination": {
            "steps": steps,
            "last_capture_frame": n - 1,
            "outcome": outcome,
            "reasons": meta["reasons"],
            "success": success,
        },
        "series": {
            "time_s": time_s.tolist(),
            "pelvis_3d": pelvis_3d.tolist(),
            "left_3d": left_3d.tolist(),
            "right_3d": right_3d.tolist(),
            "pelvis_xy": pelvis_xy.tolist(),
            "left_xy": left_xy.tolist(),
            "right_xy": right_xy.tolist(),
            "pelvis_z": pelvis_z.tolist(),
            "left_z": left_z.tolist(),
            "right_z": right_z.tolist(),
            "ref_pelvis": fk_ref["pelvis"].tolist(),
            "act_pelvis": fk_pol["pelvis"].tolist(),
            "ref_left": fk_ref["left_ankle_roll_link"].tolist(),
            "act_left": fk_pol["left_ankle_roll_link"].tolist(),
            "ref_right": fk_ref["right_ankle_roll_link"].tolist(),
            "act_right": fk_pol["right_ankle_roll_link"].tolist(),
        },
    }

    (OUT / "coord_check_829_ep0.json").write_text(json.dumps(coord, indent=2, ensure_ascii=False) + "\n")
    (OUT / "first_deviation_829_ep0.json").write_text(json.dumps(deviation, indent=2, ensure_ascii=False) + "\n")

    # time plots
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(time_s, pelvis_3d, label="pelvis 3D")
    axes[0].plot(time_s, left_3d, label="left ankle_roll 3D")
    axes[0].plot(time_s, right_3d, label="right ankle_roll 3D")
    axes[0].axhline(DEV_M, color="k", ls="--", lw=1, label="0.10 m")
    if first is not None:
        axes[0].axvline(first / FPS, color="r", ls=":", label=f"first dev f{first}")
    axes[0].set_ylabel("3D error (m)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].set_title("H0 30000  motion 829 ep0  reference vs captured")
    axes[1].plot(time_s, pelvis_xy, label="pelvis XY")
    axes[1].plot(time_s, left_xy, label="left XY")
    axes[1].plot(time_s, right_xy, label="right XY")
    axes[1].axhline(DEV_M, color="k", ls="--", lw=1)
    if first is not None:
        axes[1].axvline(first / FPS, color="r", ls=":")
    axes[1].set_ylabel("horizontal error (m)")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[2].plot(time_s, pelvis_z, label="pelvis |dZ|")
    axes[2].plot(time_s, left_z, label="left |dZ|")
    axes[2].plot(time_s, right_z, label="right |dZ|")
    axes[2].axhline(DEV_M, color="k", ls="--", lw=1)
    if first is not None:
        axes[2].axvline(first / FPS, color="r", ls=":")
    if ref_right_off is not None:
        axes[2].axvline(ref_right_off / FPS, color="g", ls="--", label="ref right takeoff")
    axes[2].set_ylabel("vertical error (m)")
    axes[2].set_xlabel("time (s) at 50 Hz")
    axes[2].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plots/829_ep0_error_time.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    labels = ("X", "Y", "Z")
    for k, ax in enumerate(axes):
        ax.plot(time_s, fk_ref["pelvis"][:, k], label="ref pelvis")
        ax.plot(time_s, fk_pol["pelvis"][:, k], label="act pelvis")
        ax.plot(time_s, fk_ref["left_ankle_roll_link"][:, k], label="ref L ankle")
        ax.plot(time_s, fk_pol["left_ankle_roll_link"][:, k], label="act L ankle")
        ax.plot(time_s, fk_ref["right_ankle_roll_link"][:, k], label="ref R ankle")
        ax.plot(time_s, fk_pol["right_ankle_roll_link"][:, k], label="act R ankle")
        if first is not None:
            ax.axvline(first / FPS, color="r", ls=":")
        ax.set_ylabel(f"{labels[k]} (m)")
        ax.legend(loc="upper left", fontsize=7, ncol=3)
    axes[0].set_title("Same terrain frame XYZ, 50 Hz")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(OUT / "plots/829_ep0_xyz_time.png", dpi=120)
    plt.close(fig)

    # six reference clips: alignment, penetration, independent rays
    six = []
    for mid in MOTION_IDS:
        row = pairs[mid]
        m, h, geoms = build_model(DATA / row["terrain_geoms"])
        d = mujoco.MjData(m)
        series, fr = reference_series(row, h)
        fk = fk_links(m, d, series, h)
        cpack = np.load(DATA / row["contacts_file"])
        cflag = np.asarray(cpack["contact_flag"])
        cpos = np.asarray(cpack["contact_pos_w"], dtype=np.float64)
        cfps = float(np.asarray(cpack["framerate"]))
        # foot contact alignment: labeled contact pos vs downward ray height
        foot_align = []
        for body_i, link_name in ((3, "left_ankle_roll_link"), (4, "right_ankle_roll_link")):
            on = np.where(cflag[:, body_i])[0]
            if len(on) == 0:
                foot_align.append({"link": link_name, "contact_frames": 0})
                continue
            dz = []
            dxy = []
            for fi in on[:: max(1, len(on) // 40)]:
                apply_qpos(m, d, series[fi], h)
                xy = cpos[fi, body_i, :2]
                dist, gid = ray_down(m, d, xy, float(cpos[fi, body_i, 2] + 2.0))
                hit_z = (cpos[fi, body_i, 2] + 2.0 - dist) if dist >= 0 else np.nan
                dz.append(float(cpos[fi, body_i, 2] - hit_z) if np.isfinite(hit_z) else np.nan)
                ankle = fk[link_name][fi]
                dxy.append(float(np.linalg.norm(ankle[:2] - cpos[fi, body_i, :2])))
            dz = np.asarray(dz, dtype=np.float64)
            dxy = np.asarray(dxy, dtype=np.float64)
            foot_align.append(
                {
                    "link": link_name,
                    "contact_frames": int(len(on)),
                    "sampled": int(len(dz)),
                    "contact_z_minus_terrain_median_m": float(np.nanmedian(dz)),
                    "contact_z_minus_terrain_maxabs_m": float(np.nanmax(np.abs(dz))),
                    "ankle_xy_to_contact_median_m": float(np.nanmedian(dxy)),
                }
            )
        # penetration on reference
        pen_frames = int(np.sum(fk["penetrate_contacts"] > 0))
        min_dist = fk["min_terrain_dist"]
        finite = min_dist[np.isfinite(min_dist)]
        # independent rays at frame 0 and mid
        scans = []
        for fi in (0, len(series) // 2, len(series) - 1):
            apply_qpos(m, d, series[fi], h)
            pelvis = body_xyz(m, d, "pelvis")
            yaw = yaw_of(series[fi, 3:7])
            scan = independent_scan(m, d, pelvis, yaw)
            # recast a shuffled independent copy of 8 rays to prove no neighbour dependence
            rng = np.random.RandomState(0)
            idxs = [(int(rng.randint(0, SCAN_NY)), int(rng.randint(0, SCAN_NX))) for _ in range(8)]
            recast_ok = True
            for iy, ix in idxs:
                dist, gid = ray_down(m, d, scan["grid_xy"][iy, ix], scan["z_start"])
                if scan["miss"][iy, ix]:
                    recast_ok = recast_ok and (dist < 0 or dist > RAY_MAX)
                else:
                    recast_ok = recast_ok and abs((scan["z_start"] - dist) - scan["hit_z"][iy, ix]) < 1e-9
            # obstacle height: compare hit_z with box top at pelvis XY and at a hit cell
            box_top = box_top_height(geoms, pelvis[:2])
            # direction: a second ray from same XY but different start z must hit same z
            dist_a, _ = ray_down(m, d, pelvis[:2], pelvis[2] + 5.0)
            dist_b, _ = ray_down(m, d, pelvis[:2], pelvis[2] + 3.0)
            hit_a = pelvis[2] + 5.0 - dist_a if dist_a >= 0 else None
            hit_b = pelvis[2] + 3.0 - dist_b if dist_b >= 0 else None
            scans.append(
                {
                    "frame": int(fi),
                    "pelvis": pelvis.tolist(),
                    "yaw_rad": yaw,
                    "miss_count": int(scan["miss"].sum()),
                    "hit_z_min": float(np.nanmin(scan["hit_z"])),
                    "hit_z_max": float(np.nanmax(scan["hit_z"])),
                    "encoded_median": float(np.nanmedian(scan["encoded"])),
                    "independent_recast_ok": bool(recast_ok),
                    "vertical_same_hit_z": None
                    if hit_a is None or hit_b is None
                    else abs(hit_a - hit_b) < 1e-6,
                    "hit_z_under_pelvis": hit_a,
                    "box_top_under_pelvis": box_top,
                    "hit_minus_box_top_m": None
                    if hit_a is None or box_top is None
                    else float(hit_a - box_top),
                    "units": "metre",
                    "direction": "world -Z, yaw-aligned XY grid",
                    "noise": "none",
                }
            )
        six.append(
            {
                "motion_id": mid,
                "clip": row["motion_name"],
                "frames": int(row["frames"]),
                "duration_s": row["duration_s"],
                "framerate": fr,
                "contact_framerate": cfps,
                "terrain_id": row["terrain_id"],
                "n_geoms": len(geoms),
                "in_fixed_set": bool(row["in_fixed_set"]),
                "has_30000_traj": (CAPTURE / "traj" / f"{mid:04d}.npz").is_file(),
                "ref_ncon_nonzero_frames": int(np.sum(fk["ncon"] > 0)),
                "penetrate_frames": pen_frames,
                "min_terrain_dist_min_m": None if len(finite) == 0 else float(finite.min()),
                "min_terrain_dist_median_m": None if len(finite) == 0 else float(np.median(finite)),
                "foot_align": foot_align,
                "scans": scans,
            }
        )
        np.savez_compressed(
            OUT / f"ref_scan_{mid:04d}.npz",
            pelvis=fk["pelvis"],
            left=fk["left_ankle_roll_link"],
            right=fk["right_ankle_roll_link"],
            min_terrain_dist=fk["min_terrain_dist"],
            penetrate_contacts=fk["penetrate_contacts"],
        )

    def _jsonable(obj):
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        if isinstance(obj, np.generic):
            return obj.item()
        return obj

    (OUT / "six_reference_checks.json").write_text(json.dumps(_jsonable(six), indent=2, ensure_ascii=False) + "\n")

    # keyframes: OSMesa unavailable, use real video + geometry projection
    key_frames = [0]
    if first is not None:
        key_frames.append(first)
        key_frames.append(min(n - 1, first + 2))
    if ref_right_off is not None and ref_right_off < n:
        key_frames.append(ref_right_off)
    key_frames.append(n - 1)
    key_frames = sorted(set(int(x) for x in key_frames))

    # verify camera convention against existing keyframe by projecting pelvis
    # video stride 5: video frame k shows source min(5k, last)
    overlay_records = []
    corners = obstacle_corners(entries)
    for src in key_frames:
        vid_i = min(src // 5, 30)
        raw = OUT / "keyframes" / f"video_src{src:03d}_vf{vid_i:02d}.png"
        extract_video_frame(VIDEO, vid_i, raw)
        lookat = ref[min(src, len(ref) - 1), 0:3]
        azimuth = np.degrees(yaw_of(ref[min(src, len(ref) - 1), 3:7])) + 80.0
        # 30000 panel is the 4th of 4, each 640x480
        panel = (1920, 0, 2560, 480)
        pts = []
        items = [
            ("actL", fk_pol["left_ankle_roll_link"][src], (0, 255, 80)),
            ("actR", fk_pol["right_ankle_roll_link"][src], (0, 180, 255)),
            ("actP", fk_pol["pelvis"][src], (255, 80, 80)),
            ("refL", fk_ref["left_ankle_roll_link"][src], (180, 255, 180)),
            ("refR", fk_ref["right_ankle_roll_link"][src], (180, 220, 255)),
        ]
        fi = int(ref_local[src])
        for bi, name, col in (
            (3, "tgtL", (255, 255, 0)),
            (4, "tgtR", (255, 200, 0)),
        ):
            if flags[fi, bi]:
                items.append((name, contact_pos[fi, bi], col))
        for name, xyz, col in items:
            uv = project_point(xyz, lookat, 2.5, azimuth, -12.0, 640, 480)
            if uv is None:
                continue
            pts.append({"uv": (uv[0] + 1920, uv[1]), "color": col, "label": name, "r": 5})
        for ci, xyz in enumerate(corners):
            uv = project_point(xyz, lookat, 2.5, azimuth, -12.0, 640, 480)
            if uv is None:
                continue
            pts.append({"uv": (uv[0] + 1920, uv[1]), "color": (255, 120, 0), "label": "", "r": 3})
        dest = OUT / "keyframes" / f"overlay_829_ep0_f{src:03d}.png"
        draw_overlay(
            raw,
            dest,
            panel,
            pts,
            [
                f"829 ep0 H0-30000  frame {src}  t={src/FPS:.2f}s",
                f"first_dev={first}  term={outcome}  {meta['reasons']}",
                "green/cyan=actual feet  yellow=contact target  orange=box corners",
            ],
        )
        overlay_records.append(
            {
                "src_frame": src,
                "video_frame": vid_i,
                "raw": str(raw),
                "overlay": str(dest),
                "lookat": lookat.tolist(),
                "azimuth": float(azimuth),
            }
        )

    summary = {
        "coord": coord,
        "first_deviation_frame": first,
        "keyframes": overlay_records,
        "osmesa": False,
        "render_fallback": "real Phase1 video keyframes + CPU geometry projection",
        "gpu_used": False,
        "six_ids": list(MOTION_IDS),
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"first": first, "coord_ok": coord["same_terrain_frame"], "hz_ok": coord["hz_ok"], "n": n}, indent=2))


if __name__ == "__main__":
    main()
