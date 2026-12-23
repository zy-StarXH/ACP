#!/usr/bin/env python3
"""Rebuild ACP next-contact targets for H0 30000 motion 829 episode 0.

Follows InstinctMJ commands.py table construction and targets(). CPU only.
Writes only under artifacts/phase1_diagnosis/C/targets/.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MUJOCO_GL"] = "egl"
os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/root/gpufree-data/ACP")
OUT = ROOT / "artifacts/phase1_diagnosis/C/targets"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
CLIP_MOTION = DATA / "motions/jumping/onto_platform/jump_on_50cm_R_002__A416.npz"
CLIP_CONTACTS = DATA / "motions/jumping/onto_platform/jump_on_50cm_R_002__A416.contacts.npz"
CLIP_GEOMS = DATA / "terrains/jumping/onto_platform/terrain_1043.geoms.yaml"
CAPTURE = ROOT / "artifacts/phase1/eval_queue/results/07_fixed_30000/robust_fixed_seed42.json.capture/traj/0829.npz"
H0_ENV = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params/env.yaml"
LOOKAHEAD_S = 1.5
FOOTPRINT_X = 0.8
FOOTPRINT_Y = 0.5
FEET = (("left_foot", 3, "left_ankle_roll_link"), ("right_foot", 4, "right_ankle_roll_link"))
BODIES = (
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


def yaw_of(quat) -> float:
    w, x, y, z = [float(v) for v in quat]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def to_base_yaw(point, base_pos, yaw) -> np.ndarray:
    delta = np.asarray(point, dtype=np.float64) - np.asarray(base_pos, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1], delta[2]], dtype=np.float64)


def build_tables(flag: np.ndarray, pos: np.ndarray, fps: float, lookahead_s: float):
    """Match commands.py lines 237-246. Onset is strictly after t. First frame is never an onset."""
    t_len, n_body = flag.shape
    horizon = int(lookahead_s * float(fps) + 1e-6)
    onset = flag & ~np.concatenate((np.ones((1, n_body), dtype=bool), flag[:-1]), axis=0)
    frames = np.arange(t_len)[:, None].repeat(n_body, axis=1)
    onset_idx = np.where(onset, frames, t_len + horizon + 1)
    after = np.concatenate((onset_idx[1:], np.full((1, n_body), t_len + horizon + 1, dtype=onset_idx.dtype)), axis=0)
    next_onset = np.flip(np.minimum.accumulate(np.flip(after, axis=0), axis=0), axis=0)
    valid = (next_onset < t_len) & (next_onset - frames <= horizon)
    gathered = pos[np.clip(next_onset, 0, t_len - 1), np.arange(n_body)[None, :]]
    return horizon, onset, next_onset, valid, gathered


def build_model():
    spec = mujoco.MjSpec.from_file(str(DATA / "robot/g1_acp_23dof_simplified.xml"))
    spec.meshdir = str(DATA / "robot/meshes")
    terrain = spec.worldbody.add_body(name="terrain")
    enum = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}
    for entry in yaml.safe_load(CLIP_GEOMS.read_text()):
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
    return model


def add_sphere(scene, pos, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("scene geom buffer full")
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def font(size=16):
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def wrap_line(line, fnt, width):
    words = line.split(" ")
    rows, cur = [], ""
    for word in words:
        trial = word if not cur else cur + " " + word
        if fnt.getlength(trial) <= width:
            cur = trial
        else:
            if cur:
                rows.append(cur)
            cur = word
    if cur:
        rows.append(cur)
    return rows or [""]


def caption(image, lines):
    src = Image.fromarray(image).convert("RGB")
    fnt = font(15)
    wrapped = []
    for line in lines:
        wrapped.extend(wrap_line(line, fnt, src.width - 16))
    bar_h = 18 * len(wrapped) + 12
    canvas = Image.new("RGB", (src.width, src.height + bar_h), (18, 18, 18))
    canvas.paste(src, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = src.height + 6
    for line in wrapped:
        draw.text((8, y), line, fill=(240, 240, 240), font=fnt)
        y += 18
    return np.asarray(canvas)


def render_pose(model, data, renderer, camera, qpos, markers):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    for pos, radius, rgba in markers:
        add_sphere(renderer.scene, pos, radius, rgba)
    return renderer.render()


def first_true(mask) -> int | None:
    idx = np.flatnonzero(mask)
    return None if len(idx) == 0 else int(idx[0])


def main():
    from OpenGL import GL

    OUT.mkdir(parents=True, exist_ok=True)
    env = yaml.safe_load(H0_ENV.read_text())
    cmd = env["commands"]["acp_reference_contacts"]
    noise = env["observations"]["policy"]["terms"]["contact_targets"]["params"]["noise"]
    if float(cmd["lookahead_s"]) != LOOKAHEAD_S or float(cmd["footprint_x"]) != FOOTPRINT_X or float(cmd["footprint_y"]) != FOOTPRINT_Y:
        raise SystemExit(f"H0 contact config differs: {cmd}")

    contacts = np.load(CLIP_CONTACTS)
    flag = np.asarray(contacts["contact_flag"], dtype=bool)
    pos = np.asarray(contacts["contact_pos_w"], dtype=np.float64)
    fps = float(np.asarray(contacts["framerate"]))
    horizon, onset, next_onset, look_valid, next_pos = build_tables(flag, pos, fps, LOOKAHEAD_S)

    motion = np.load(CLIP_MOTION)
    packed = np.load(CAPTURE)
    origin = np.asarray(packed["ep0_origin"], dtype=np.float64)
    q_local = np.asarray(packed["ep0_qpos"], dtype=np.float64).copy()
    q_local[:, 0:3] -= origin
    ref_local = np.asarray(packed["ep0_ref_frame_local"], dtype=np.int32)
    n = len(q_local)

    rows = []
    foot_state = {name: {"ref_fp": [], "act_fp": []} for name, _, _ in FEET}
    for i in range(n):
        t = int(ref_local[i])
        ref_pos = np.asarray(motion["base_pos_w"][t], dtype=np.float64)
        ref_yaw = yaw_of(motion["base_quat_w"][t])
        act_pos = q_local[i, 0:3]
        act_yaw = yaw_of(q_local[i, 3:7])
        for name, body, _link in FEET:
            look = bool(look_valid[t, body])
            world = next_pos[t, body] if look else np.full(3, np.nan)
            ref_b = to_base_yaw(world, ref_pos, ref_yaw) if look else np.full(3, np.nan)
            act_b = to_base_yaw(world, act_pos, act_yaw) if look else np.full(3, np.nan)
            ref_fp = bool(look and abs(ref_b[0]) <= FOOTPRINT_X and abs(ref_b[1]) <= FOOTPRINT_Y)
            act_fp = bool(look and abs(act_b[0]) <= FOOTPRINT_X and abs(act_b[1]) <= FOOTPRINT_Y)
            foot_state[name]["ref_fp"].append(ref_fp)
            foot_state[name]["act_fp"].append(act_fp)
            rows.append(
                {
                    "capture_frame": i,
                    "ref_frame": t,
                    "time_s": i / 50.0,
                    "body": name,
                    "current_flag": bool(flag[t, body]),
                    "current_label_x": float(pos[t, body, 0]) if flag[t, body] else "",
                    "current_label_y": float(pos[t, body, 1]) if flag[t, body] else "",
                    "current_label_z": float(pos[t, body, 2]) if flag[t, body] else "",
                    "next_onset_frame": int(next_onset[t, body]) if look else "",
                    "lookahead_valid": look,
                    "next_world_x": float(world[0]) if look else "",
                    "next_world_y": float(world[1]) if look else "",
                    "next_world_z": float(world[2]) if look else "",
                    "ref_yaw_x": float(ref_b[0]) if look else "",
                    "ref_yaw_y": float(ref_b[1]) if look else "",
                    "ref_footprint_valid": ref_fp,
                    "act_yaw_x": float(act_b[0]) if look else "",
                    "act_yaw_y": float(act_b[1]) if look else "",
                    "act_footprint_valid": act_fp,
                    "eval_world_note": "terrain frame; eval world = this point + origin [319,279,0]",
                }
            )

    csv_path = OUT / "targets_829_ep0.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "motion_id": 829,
        "episode": 0,
        "source_commands": "InstinctMJ/src/instinct_mj/tasks/acp/mdp/commands.py:237-246 and targets()",
        "h0_env": str(H0_ENV),
        "lookahead_s": LOOKAHEAD_S,
        "horizon_frames": horizon,
        "fps": fps,
        "footprint_x": FOOTPRINT_X,
        "footprint_y": FOOTPRINT_Y,
        "actor_observation": {
            "func": "contact_targets",
            "pose": "estimated odometry pose, delayed and drifted",
            "noise": noise,
            "noise_on": "valid yaw-frame entries only, uniform [-noise, noise]",
        },
        "cannot_recover_from_qpos": [
            "odometry estimated pelvis position and yaw, including delay and drift",
            "contact target uniform noise of 0.1 m on valid entries",
        ],
        "world_point_definition": "contact_pos_w at the next onset frame, terrain frame; independent of robot pose",
        "footprint_depends_on_pose": True,
        "onsets": {name: np.flatnonzero(onset[:, body]).tolist() for name, body, _ in FEET},
        "first_lookahead_frame": {},
        "first_footprint_frame": {},
        "frames_54_65": {},
    }
    for name, body, _ in FEET:
        look_mask = look_valid[ref_local, body]
        summary["first_lookahead_frame"][name] = first_true(look_mask)
        summary["first_footprint_frame"][name] = {
            "reference_pose": first_true(np.asarray(foot_state[name]["ref_fp"])),
            "actual_true_pose": first_true(np.asarray(foot_state[name]["act_fp"])),
        }
    for frame in (54, 65):
        summary["frames_54_65"][str(frame)] = [row for row in rows if row["capture_frame"] == frame]

    # render
    model = build_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    renderer.update_scene(data)
    ctx = renderer._gl_context
    if hasattr(ctx, "make_current"):
        ctx.make_current()
    gl_renderer = GL.glGetString(GL.GL_RENDERER)
    gl_renderer = gl_renderer.decode() if isinstance(gl_renderer, bytes) else str(gl_renderer)
    if "llvmpipe" not in gl_renderer and "softpipe" not in gl_renderer:
        renderer.close()
        raise SystemExit(f"refusing non-software renderer {gl_renderer}")

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.5
    camera.elevation = -12.0
    renders = []
    for frame in (54, 65):
        t = int(ref_local[frame])
        ref_q = np.zeros(model.nq)
        ref_q[0:3] = motion["base_pos_w"][t]
        ref_q[3:7] = motion["base_quat_w"][t]
        ref_q[7:] = motion["joint_pos"][t]
        act_q = q_local[frame]
        camera.lookat[:] = ref_q[0:3]
        camera.azimuth = float(np.degrees(yaw_of(ref_q[3:7])) + 80.0)
        markers = []
        # current instantaneous labels, small
        if flag[t, 3]:
            markers.append((pos[t, 3], 0.016, (1.0, 0.92, 0.15, 1.0)))
        if flag[t, 4]:
            markers.append((pos[t, 4], 0.016, (1.0, 0.55, 0.05, 1.0)))
        # next footfall targets, larger, only if lookahead valid
        if look_valid[t, 3]:
            markers.append((next_pos[t, 3], 0.035, (0.95, 0.2, 0.85, 1.0)))
        if look_valid[t, 4]:
            markers.append((next_pos[t, 4], 0.035, (0.2, 0.95, 0.95, 1.0)))
        img_ref = render_pose(model, data, renderer, camera, ref_q, markers)
        img_act = render_pose(model, data, renderer, camera, act_q, markers)
        row_l = next(r for r in rows if r["capture_frame"] == frame and r["body"] == "left_foot")
        row_r = next(r for r in rows if r["capture_frame"] == frame and r["body"] == "right_foot")
        lines = [
            f"frame {frame}: small yellow = current left label; large magenta = next left target; large cyan = next right target",
            f"L current={row_l['current_flag']} next onset {row_l['next_onset_frame']} lookahead={row_l['lookahead_valid']} footprint ref/act={row_l['ref_footprint_valid']}/{row_l['act_footprint_valid']}",
            f"R current={row_r['current_flag']} next onset {row_r['next_onset_frame']} lookahead={row_r['lookahead_valid']} footprint ref/act={row_r['ref_footprint_valid']}/{row_r['act_footprint_valid']}",
            "Right current label is absent when the right flag is false. Markers are noise-free world points.",
            "Actor pose is estimated odometry plus 0.1 m noise. Neither can be recovered from captured qpos.",
        ]
        left = caption(img_ref, [f"Reference pose  frame {frame}"] + lines)
        right = caption(img_act, [f"H0 30000 actual true pose  frame {frame}"] + lines)
        height = max(left.shape[0], right.shape[0])
        def pad(img):
            if img.shape[0] == height:
                return img
            out = np.full((height, img.shape[1], 3), 18, dtype=img.dtype)
            out[: img.shape[0]] = img
            return out
        pair = np.concatenate([pad(left), pad(right)], axis=1)
        path = OUT / f"pair_f{frame:03d}.png"
        Image.fromarray(pair).save(path)
        renders.append(str(path))
    renderer.close()
    summary["gl_renderer"] = gl_renderer
    summary["renders"] = renders
    summary["table"] = str(csv_path)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("horizon_frames", "onsets", "first_lookahead_frame", "first_footprint_frame", "gl_renderer")}, indent=2))


if __name__ == "__main__":
    main()
