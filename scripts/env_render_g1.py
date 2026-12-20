#!/usr/bin/env python3
"""E08: offscreen EGL rendering of the InstinctMJ ACP Unitree G1 model.

Uses the unmodified InstinctMJ ACP G1 asset (visual meshes, 23-jointed welded-wrist
model), a textured ground/sky/light scene, and MuJoCo's offscreen Renderer with
MUJOCO_GL=egl. Writes PNGs + image statistics to artifacts/phase0/renders/.
Also attempts an offscreen frame from mjlab's built-in G1 velocity env when
available (recorded separately; does not mask the direct ACP G1 renders).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_common import ROOT, ensure_nvidia_lib_path, sandbox_home  # noqa: E402

ensure_nvidia_lib_path()
sandbox_home()
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYTHONNOUSERSITE", "1")
sys.path.insert(0, str(ROOT / "InstinctMJ" / "src"))

OUT_DIR = ROOT / "artifacts" / "phase0" / "renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def image_stats(img, path: Path) -> dict:
    import numpy as np

    arr = np.asarray(img)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr
    return {
        "file": str(path.relative_to(ROOT)),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std()), 3),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "nonblack_fraction": round(float((gray > 5).mean()), 4),
        "distinct_colors_est": int(len(np.unique(arr.reshape(-1, arr.shape[2]) if arr.ndim == 3 else arr, axis=0))) if arr.size < 5_000_000 else None,
        "sha256": sha,
        "bytes": path.stat().st_size,
    }


def build_acp_g1_scene():
    import mujoco
    from mjlab.utils.spec_config import MaterialCfg, TextureCfg
    from instinct_mj.assets.acp_g1 import ACP_G1_XML, get_acp_g1_spec

    spec = get_acp_g1_spec(simplified_collision=False, articulated_wrists=False)
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size[:] = [10.0, 10.0, 0.1]
    floor.friction[:] = [1.0, 0.005, 1e-4]
    floor.material = "acp_ground_mat"
    floor.contype = 0
    floor.conaffinity = 0
    floor.group = 0

    TextureCfg(
        name="acp_sky",
        type="skybox",
        builtin="gradient",
        rgb1=(0.98, 0.99, 1.0),
        rgb2=(0.78, 0.86, 0.95),
        width=512,
        height=3072,
    ).edit_spec(spec)
    TextureCfg(
        name="acp_ground_tex",
        type="2d",
        builtin="checker",
        mark="edge",
        rgb1=(0.74, 0.76, 0.78),
        rgb2=(0.64, 0.66, 0.68),
        markrgb=(0.60, 0.62, 0.64),
        width=300,
        height=300,
    ).edit_spec(spec)
    MaterialCfg(
        name="acp_ground_mat",
        texuniform=True,
        texrepeat=(5, 5),
        reflectance=0.05,
        texture="acp_ground_tex",
    ).edit_spec(spec)
    spec.worldbody.add_light(
        name="key_light", pos=[2.5, 2.0, 3.5], dir=[-0.6, -0.5, -1.0], diffuse=[0.8, 0.8, 0.8], specular=[0.2, 0.2, 0.2]
    )
    spec.worldbody.add_light(
        name="fill_light", pos=[-2.0, 1.5, 2.5], dir=[0.5, -0.4, -1.0], diffuse=[0.35, 0.35, 0.35], specular=[0.05, 0.05, 0.05]
    )
    spec.visual.headlight.ambient[:] = (0.25, 0.25, 0.25)
    spec.visual.headlight.diffuse[:] = (0.35, 0.35, 0.35)
    spec.visual.rgba.haze[:] = (0.90, 0.94, 0.98, 1.0)
    model = spec.compile()
    return model, ACP_G1_XML


def apply_pose(mj_model, mj_data, pose="default"):
    import mujoco
    import numpy as np

    mj_data.qpos[:] = mj_model.qpos0
    mj_data.qpos[0:3] = [0.0, 0.0, 0.78]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    patterns = {
        "hip_pitch_joint": -0.3,
        "knee_joint": 0.62,
        "ankle_pitch_joint": -0.33,
        "shoulder_pitch_joint": 0.35,
        "left_shoulder_roll_joint": 0.16,
        "right_shoulder_roll_joint": -0.16,
        "elbow_joint": 0.30,
    }
    if pose == "wave":
        patterns.update({"right_shoulder_pitch_joint": -0.9, "right_shoulder_roll_joint": -0.55, "right_elbow_joint": 0.9})
    for ji in range(mj_model.njnt):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, ji)
        if not name.endswith("_joint") or name == "floating_base_joint":
            continue
        qa = int(mj_model.jnt_qposadr[ji])
        val = 0.0
        for pat, pv in patterns.items():
            if name == pat or name.endswith("_" + pat) or name.endswith(pat):
                val = pv
                break
        mj_data.qpos[qa] = val
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)


def render_direct() -> dict:
    import mujoco
    import numpy as np
    from PIL import Image

    model, xml_path = build_acp_g1_scene()
    data = mujoco.MjData(model)
    width, height = 960, 720
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    r = mujoco.Renderer(model, height=height, width=width)
    views = [
        ("g1_acp_front34_default.png", "default", [0.0, 0.0, 0.85], 2.9, 145.0, -14.0),
        ("g1_acp_side_default.png", "default", [0.0, 0.0, 0.85], 2.9, 90.0, -10.0),
        ("g1_acp_back34_default.png", "default", [0.0, 0.0, 0.85], 2.9, -35.0, -12.0),
        ("g1_acp_upper_default.png", "default", [0.0, 0.0, 1.12], 1.45, 150.0, -5.0),
        ("g1_acp_front34_wave.png", "wave", [0.0, 0.0, 0.9], 2.9, 145.0, -14.0),
    ]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    images = []
    t0 = time.perf_counter()
    for filename, pose, lookat, dist, az, el in views:
        apply_pose(model, data, pose)
        cam.lookat[:] = lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        r.update_scene(data, camera=cam)
        img = r.render()
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        out = OUT_DIR / filename
        Image.fromarray(img).save(out)
        st = image_stats(img, out)
        st.update({"pose": pose, "lookat": lookat, "distance": dist, "azimuth": az, "elevation": el})
        images.append(st)
    render_seconds = time.perf_counter() - t0
    r.close()
    return {
        "model_source": str(Path(xml_path).relative_to(ROOT)),
        "renderer": "mujoco.Renderer (EGL offscreen)",
        "resolution": [width, height],
        "views": images,
        "render_seconds": round(render_seconds, 3),
        "n_images": len(images),
        "all_nonblank": all(v["std"] > 5.0 and v["nonblack_fraction"] > 0.5 for v in images),
    }


def render_mjlab_env() -> dict:
    """Optional: render one offscreen RGB frame from mjlab's built-in G1 flat env."""
    info: dict = {}
    try:
        import numpy as np
        from PIL import Image
        import mjlab  # noqa: F401  (sets MUJOCO_GL=egl on Linux)
        from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
        from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

        cfg = unitree_g1_flat_env_cfg(play=True)
        cfg.scene.num_envs = 1
        if cfg.viewer is not None:
            cfg.viewer.width = 640
            cfg.viewer.height = 480
        env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
        try:
            obs, _ = env.reset()
            frame = env.render()
            if frame is None:
                raise RuntimeError("env.render() returned None")
            frame = np.asarray(frame, dtype=np.uint8)
            out = OUT_DIR / "g1_mjlab_env_flat_offscreen.png"
            Image.fromarray(frame).save(out)
            info = {
                "ok": True,
                "file": str(out.relative_to(ROOT)),
                "frame_shape": list(frame.shape),
                "obs_keys": list(obs.keys()) if isinstance(obs, dict) else None,
                "image": image_stats(frame, out),
            }
        finally:
            env.close()
    except Exception as exc:  # noqa: BLE001
        info = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    return info


def main() -> int:
    rec: dict = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
    }
    try:
        rec["direct_acp_g1"] = render_direct()
        rec["direct_ok"] = bool(rec["direct_acp_g1"]["all_nonblank"] and rec["direct_acp_g1"]["n_images"] >= 4)
    except Exception as exc:  # noqa: BLE001
        rec["direct_error"] = f"{type(exc).__name__}: {exc}"
        rec["direct_traceback"] = traceback.format_exc()
        rec["direct_ok"] = False

    rec["mjlab_env_optional"] = render_mjlab_env()
    rec["ok"] = rec["direct_ok"]

    (OUT_DIR / "render_report.json").write_text(json.dumps(rec, indent=2) + "\n")
    lines = [
        f"E08 G1 offscreen render {rec['timestamp']}",
        f"python {sys.executable} MUJOCO_GL={rec['MUJOCO_GL']}",
    ]
    if "direct_acp_g1" in rec:
        d = rec["direct_acp_g1"]
        lines.append(f"direct ACP G1 renders ({d['renderer']}, {d['resolution']}, model {d['model_source']}): {d['n_images']} images in {d['render_seconds']}s all_nonblank={d['all_nonblank']}")
        for v in d["views"]:
            lines.append(
                "  {} shape={} mean={} std={} nonblack={} bytes={} sha256={}".format(
                    v["file"], v["shape"], v["mean"], v["std"], v["nonblack_fraction"], v["bytes"], v["sha256"][:16]
                )
            )
    else:
        lines.append("direct render failed: " + rec.get("direct_error", "?"))
    me = rec["mjlab_env_optional"]
    lines.append("mjlab built-in G1 env offscreen render: " + (f"OK {me.get('file')} {me.get('frame_shape')}" if me.get("ok") else f"failed/docs-only: {me.get('error')}"))
    lines.append(f"ok={rec['ok']}")
    (OUT_DIR / "render_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
