#!/usr/bin/env python3
"""Exact-frame CPU MuJoCo keyframes for motion 829 episode 0.

Uses Mesa llvmpipe software EGL. Does not use the GPU. Markers are added with
mjv_initGeom after the scene camera is updated, so feet, contact targets and
the captured pose share one camera matrix.
"""
from __future__ import annotations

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
OUT = ROOT / "artifacts/phase1_diagnosis/C"
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
CAPTURE = ROOT / "artifacts/phase1/eval_queue/results/07_fixed_30000/robust_fixed_seed42.json.capture/traj/0829.npz"
PAIR = json.loads((ROOT / "artifacts/phase1/eval/pairings_863.json").read_text())
CLIP = next(row for row in PAIR["clips"] if int(row["motion_id"]) == 829)
FRAMES = (0, 48, 54, 65)


def font(size=18):
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def yaw_of(quat) -> float:
    w, x, y, z = [float(v) for v in quat]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def build_model():
    spec = mujoco.MjSpec.from_file(str(DATA / "robot/g1_acp_23dof_simplified.xml"))
    spec.meshdir = str(DATA / "robot/meshes")
    terrain = spec.worldbody.add_body(name="terrain")
    enum = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }
    entries = yaml.safe_load((DATA / CLIP["terrain_geoms"]).read_text())
    for entry in entries:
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
    return model, entries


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


def body_pos(model, data, name):
    return np.asarray(data.xpos[model.body(name).id], dtype=np.float64).copy()


def render_pose(model, data, renderer, camera, qpos, markers):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    scene = renderer.scene
    for pos, radius, rgba in markers:
        add_sphere(scene, pos, radius, rgba)
    return renderer.render()


def label(image, lines):
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    fnt = font(16)
    y = 8
    for line in lines:
        draw.rectangle((6, y, 6 + 9 * len(line) + 24, y + 20), fill=(0, 0, 0))
        draw.text((10, y), line, fill=(255, 255, 255), font=fnt)
        y += 22
    return np.asarray(canvas)


def main():
    from OpenGL import GL

    out_dir = OUT / "keyframes_exact"
    out_dir.mkdir(parents=True, exist_ok=True)
    model, entries = build_model()
    data = mujoco.MjData(model)
    motion = np.load(DATA / CLIP["motion_file"])
    contacts = np.load(DATA / CLIP["contacts_file"])
    flags = np.asarray(contacts["contact_flag"])
    cpos = np.asarray(contacts["contact_pos_w"], dtype=np.float64)
    packed = np.load(CAPTURE)
    origin = np.asarray(packed["ep0_origin"], dtype=np.float64)
    q_world = np.asarray(packed["ep0_qpos"], dtype=np.float64)
    q_local = q_world.copy()
    q_local[:, 0:3] -= origin
    ref_local = np.asarray(packed["ep0_ref_frame_local"], dtype=np.int32)

    renderer = mujoco.Renderer(model, height=480, width=640)
    renderer.update_scene(data)
    ctx = renderer._gl_context
    if hasattr(ctx, "make_current"):
        ctx.make_current()
    gl_renderer = GL.glGetString(GL.GL_RENDERER)
    gl_renderer = gl_renderer.decode() if isinstance(gl_renderer, bytes) else str(gl_renderer)
    if "llvmpipe" not in gl_renderer and "softpipe" not in gl_renderer and "swrast" not in gl_renderer:
        renderer.close()
        raise SystemExit(f"refusing non-software GL renderer: {gl_renderer}")

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.5
    camera.elevation = -12.0

    records = []
    panels = []
    for frame in FRAMES:
        ref_i = int(ref_local[frame])
        ref_q = np.zeros(model.nq)
        ref_q[0:3] = motion["base_pos_w"][ref_i]
        ref_q[3:7] = motion["base_quat_w"][ref_i]
        ref_q[7:] = motion["joint_pos"][ref_i]
        act_q = q_local[frame]
        camera.lookat[:] = ref_q[0:3]
        camera.azimuth = float(np.degrees(yaw_of(ref_q[3:7])) + 80.0)

        # reference FK for marker positions
        data.qpos[:] = ref_q
        mujoco.mj_forward(model, data)
        ref_l = body_pos(model, data, "left_ankle_roll_link")
        ref_r = body_pos(model, data, "right_ankle_roll_link")
        ref_p = body_pos(model, data, "pelvis")
        data.qpos[:] = act_q
        mujoco.mj_forward(model, data)
        act_l = body_pos(model, data, "left_ankle_roll_link")
        act_r = body_pos(model, data, "right_ankle_roll_link")
        act_p = body_pos(model, data, "pelvis")

        markers_ref = [
            (ref_l, 0.025, (0.2, 0.9, 0.2, 1.0)),
            (ref_r, 0.025, (0.2, 0.5, 1.0, 1.0)),
            (ref_p, 0.03, (1.0, 1.0, 1.0, 1.0)),
        ]
        markers_act = [
            (act_l, 0.025, (0.1, 1.0, 0.2, 1.0)),
            (act_r, 0.025, (0.1, 0.8, 1.0, 1.0)),
            (act_p, 0.03, (1.0, 0.2, 0.2, 1.0)),
            (ref_l, 0.018, (0.6, 1.0, 0.6, 0.8)),
            (ref_r, 0.018, (0.6, 0.8, 1.0, 0.8)),
        ]
        if flags[ref_i, 3]:
            markers_ref.append((cpos[ref_i, 3], 0.02, (1.0, 0.9, 0.1, 1.0)))
            markers_act.append((cpos[ref_i, 3], 0.02, (1.0, 0.9, 0.1, 1.0)))
        if flags[ref_i, 4]:
            markers_ref.append((cpos[ref_i, 4], 0.02, (1.0, 0.55, 0.05, 1.0)))
            markers_act.append((cpos[ref_i, 4], 0.02, (1.0, 0.55, 0.05, 1.0)))

        img_ref = render_pose(model, data, renderer, camera, ref_q, markers_ref)
        img_act = render_pose(model, data, renderer, camera, act_q, markers_act)
        img_ref = label(
            img_ref,
            [
                f"Reference 829 frame {frame}  t={frame/50:.2f}s",
                "green L ankle  blue R ankle  white pelvis",
                "yellow/orange = foot contact targets  boxes = terrain geoms",
            ],
        )
        img_act = label(
            img_act,
            [
                f"H0 30000 actual 829 ep0 frame {frame}  t={frame/50:.2f}s",
                "bright green/cyan = actual ankles  pale = reference ankles",
                "red = actual pelvis  yellow/orange = contact targets",
            ],
        )
        ref_path = out_dir / f"ref_f{frame:03d}.png"
        act_path = out_dir / f"act_f{frame:03d}.png"
        Image.fromarray(img_ref).save(ref_path)
        Image.fromarray(img_act).save(act_path)
        pair = np.concatenate([img_ref, img_act], axis=1)
        pair_path = out_dir / f"pair_f{frame:03d}.png"
        Image.fromarray(pair).save(pair_path)
        panels.append(pair)
        records.append(
            {
                "frame": frame,
                "ref_frame_local": ref_i,
                "lookat": ref_q[0:3].tolist(),
                "azimuth": float(camera.azimuth),
                "ref_left": ref_l.tolist(),
                "ref_right": ref_r.tolist(),
                "act_left": act_l.tolist(),
                "act_right": act_r.tolist(),
                "ref_pelvis": ref_p.tolist(),
                "act_pelvis": act_p.tolist(),
                "left_contact": bool(flags[ref_i, 3]),
                "right_contact": bool(flags[ref_i, 4]),
                "left_target": cpos[ref_i, 3].tolist() if flags[ref_i, 3] else None,
                "right_target": cpos[ref_i, 4].tolist() if flags[ref_i, 4] else None,
                "pair": str(pair_path),
            }
        )

    renderer.close()
    sheet = np.concatenate(panels, axis=0)
    sheet_path = out_dir / "sheet_829_ep0.png"
    Image.fromarray(sheet).save(sheet_path)
    meta = {
        "gl_renderer": gl_renderer,
        "gpu": False,
        "camera": "lookat reference pelvis, distance 2.5, elevation -12, azimuth yaw+80",
        "markers": "mjv_initGeom spheres after update_scene",
        "frames": records,
        "sheet": str(sheet_path),
        "terrain_geoms": len(entries),
    }
    (OUT / "keyframes_exact.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"gl_renderer": gl_renderer, "sheet": str(sheet_path), "n": len(records)}, indent=2))


if __name__ == "__main__":
    main()
