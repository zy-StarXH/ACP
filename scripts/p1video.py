#!/usr/bin/env python3
"""Offline side-by-side videos from real captured eval trajectories.

Reference / 1000 / 15000 / 30000 share one action, one episode, one camera
and one playback speed. This script never invents poses. If a capture file
is missing it exits without writing a video. Rendering is a later GPU/EGL
step; ``--check`` is CPU-only and does not write mp4 files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path("/root/gpufree-data/ACP")
DATA = PROJECT_ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
FIXED_JSON = PROJECT_ROOT / "artifacts/phase1/eval/fixed_seed42.json"
PAIRINGS_JSON = PROJECT_ROOT / "artifacts/phase1/eval/pairings_863.json"
VIDEO_PLAN = PROJECT_ROOT / "artifacts/phase1/video_plan"
ROBOT_XML = DATA / "robot/g1_acp_23dof_simplified.xml"
MESHDIR = DATA / "robot/meshes"
ITERS = (1000, 15000, 30000)
PANELS = ("Reference", "1000", "15000", "30000")
GEOM_TYPES = ("box", "cylinder", "capsule")
SOURCE_FPS = 50
DEFAULT_STRIDE = 5
DEFAULT_VIDEO_FPS = 10


def _pair_index() -> dict[str, dict]:
    pairings = json.loads(PAIRINGS_JSON.read_text())
    index = {}
    for row in pairings["clips"]:
        name = row["motion_name"]
        if name in index:
            raise SystemExit(f"duplicate motion_name {name}")
        index[name] = row
    return index


def load_fixed_clips() -> list[dict]:
    fixed = json.loads(FIXED_JSON.read_text())
    index = _pair_index()
    rows = []
    for clip in fixed["clips"]:
        pair = index[clip["motion_name"]]
        rows.append({**clip, **{k: pair[k] for k in ("motion_file", "terrain_id", "terrain_geoms", "terrain_file", "category_directory") if k in pair}})
    return rows


def capture_dir_for(root: Path, iteration: int) -> Path:
    return root / f"fixed_{iteration}"


def traj_path(capture_root: Path, iteration: int, motion_index: int) -> Path:
    return capture_dir_for(capture_root, iteration) / "traj" / f"{motion_index:04d}.npz"


def episodes_path(capture_root: Path, iteration: int) -> Path:
    return capture_dir_for(capture_root, iteration) / "episodes.json"


def asset_report(clips: list[dict]) -> dict:
    missing = []
    if not ROBOT_XML.is_file():
        missing.append(str(ROBOT_XML))
    if not MESHDIR.is_dir():
        missing.append(str(MESHDIR))
    for row in clips:
        motion = DATA / row["motion_file"]
        geoms = DATA / row["terrain_geoms"]
        if not motion.is_file():
            missing.append(str(motion))
        if not geoms.is_file():
            missing.append(str(geoms))
    return {
        "robot_xml": str(ROBOT_XML),
        "meshdir": str(MESHDIR),
        "clips": len(clips),
        "missing": missing,
        "ok": missing == [],
    }


def compile_one_model(clip: dict) -> dict:
    """CPU MuJoCo compile of the Phase 0 G1 + terrain scene. No step, no render."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import yaml

    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.meshdir = str(MESHDIR)
    terrain = spec.worldbody.add_body(name="terrain")
    geom_enum = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }
    n_geom = 0
    for entry in yaml.safe_load((DATA / clip["terrain_geoms"]).read_text()):
        size = [float(value) for value in entry["size"]]
        size = (size + [0.0, 0.0, 0.0])[:3]
        terrain.add_geom(
            type=geom_enum[entry["type"]],
            size=size,
            pos=[float(value) for value in entry["pos"]],
            quat=[float(value) for value in entry.get("quat", [1, 0, 0, 0])],
            rgba=[0.62, 0.64, 0.68, 1.0],
            group=0,
        )
        n_geom += 1
    model = spec.compile()
    hinges = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    return {
        "ok": model.nq == 30 and len(hinges) == 23,
        "nq": int(model.nq),
        "njnt": int(model.njnt),
        "hinges": hinges,
        "terrain_geoms": n_geom,
        "clip": clip["motion_name"],
        "terrain_id": int(clip["terrain_id"]),
        "stepped": False,
        "rendered": False,
    }


def build_model(terrain_geoms: Path):
    import mujoco
    import yaml

    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.meshdir = str(MESHDIR)
    terrain = spec.worldbody.add_body(name="terrain")
    geom_enum = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }
    for entry in yaml.safe_load(terrain_geoms.read_text()):
        size = [float(value) for value in entry["size"]]
        size = (size + [0.0, 0.0, 0.0])[:3]
        terrain.add_geom(
            type=geom_enum[entry["type"]],
            size=size,
            pos=[float(value) for value in entry["pos"]],
            quat=[float(value) for value in entry.get("quat", [1, 0, 0, 0])],
            rgba=[0.62, 0.64, 0.68, 1.0],
            group=0,
        )
    model = spec.compile()
    hinges = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    return model, hinges


def yaw(quat) -> float:
    import numpy as np

    w, x, y, z = [float(v) for v in quat]
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _font(size: int):
    from PIL import ImageFont

    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def overlay(image, lines: list[str], warn: bool):
    from PIL import Image, ImageDraw
    import numpy as np

    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = _font(16)
    y = 8
    fill = (220, 40, 40) if warn else (245, 245, 245)
    for line in lines:
        draw.rectangle((6, y - 2, 6 + 8 * max(len(line), 8), y + 18), fill=(0, 0, 0))
        draw.text((8, y), line, fill=fill, font=font)
        y += 20
    return np.asarray(canvas)


def apply_pose(model, data, qpos_local, joint_names, hinges):
    import numpy as np

    data.qpos[:] = 0.0
    if qpos_local.shape[-1] == model.nq:
        data.qpos[:] = qpos_local
        return
    addresses = [int(np.asarray(model.joint(name).qposadr).reshape(-1)[0]) for name in joint_names]
    if list(joint_names) != list(hinges):
        raise SystemExit("captured joint order differs from the rendered G1")
    data.qpos[0:3] = qpos_local[0:3]
    data.qpos[3:7] = qpos_local[3:7]
    data.qpos[addresses] = qpos_local[7:]


def reference_qpos_series(clip: dict, hinges: list[str]):
    import numpy as np

    with np.load(DATA / clip["motion_file"]) as motion:
        base = np.asarray(motion["base_pos_w"], dtype=np.float64)
        quat = np.asarray(motion["base_quat_w"], dtype=np.float64)
        joints = np.asarray(motion["joint_pos"], dtype=np.float64)
        joint_names = [str(name) for name in motion["joint_names"].tolist()]
    if joint_names != hinges:
        raise SystemExit(f"{clip['motion_name']}: reference joint order differs from the G1 hinges")
    series = np.zeros((len(base), 30), dtype=np.float64)
    series[:, 0:3] = base
    series[:, 3:7] = quat
    series[:, 7:] = joints
    return series


def load_policy_episode(path: Path, episode: int) -> dict:
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=True) as packed:
        prefix = f"ep{episode}_"
        needed = [prefix + key for key in ("qpos", "origin", "ref_frame_local", "outcome", "success", "steps")]
        missing = [key for key in needed if key not in packed.files]
        if missing:
            raise FileNotFoundError(f"{path} missing {missing}")
        qpos = np.asarray(packed[prefix + "qpos"], dtype=np.float64)
        origin = np.asarray(packed[prefix + "origin"], dtype=np.float64)
        local = qpos.copy()
        local[:, 0:3] = qpos[:, 0:3] - origin
        return {
            "qpos_world": qpos,
            "qpos_local": local,
            "origin": origin,
            "ref_frame_local": np.asarray(packed[prefix + "ref_frame_local"]),
            "outcome": str(packed[prefix + "outcome"]),
            "success": bool(packed[prefix + "success"]),
            "steps": int(packed[prefix + "steps"]),
        }


def episode_label(meta: dict | None, reference: bool) -> tuple[list[str], bool]:
    if reference:
        return ["Reference", "dataset motion"], False
    if meta is None:
        return ["missing capture"], True
    outcome = meta["outcome"]
    success = "SUCCESS" if meta["success"] else "FAIL"
    warn = outcome != "survive" or not meta["success"]
    lines = [success, outcome, f"steps {meta['steps']}"]
    if outcome == "early_terminated":
        lines.append("EARLY STOP")
    if outcome == "unfinished":
        lines.append("UNFINISHED")
    return lines, warn


def render_side_by_side(
    clip: dict,
    episode: int,
    capture_root: Path,
    out_mp4: Path,
    stride: int,
    video_fps: int,
) -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import numpy as np
    from PIL import Image

    missing = []
    loaded = {}
    for it in ITERS:
        path = traj_path(capture_root, it, int(clip["motion_id"]))
        try:
            loaded[it] = load_policy_episode(path, episode)
        except FileNotFoundError as exc:
            missing.append(str(exc))
    if missing:
        raise SystemExit("refusing to render without real captures:\n" + "\n".join(missing))

    model, hinges = build_model(DATA / clip["terrain_geoms"])
    ref = reference_qpos_series(clip, hinges)
    lengths = [len(ref)] + [len(loaded[it]["qpos_local"]) for it in ITERS]
    n_src = max(lengths)
    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
    camera.distance = 2.5
    camera.elevation = -12
    frames_dir = PROJECT_ROOT / "tmp" / f"p1video_{clip['motion_id']}_{episode}"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    data = mujoco.MjData(model)
    written = []
    try:
        for draw, src in enumerate(range(0, n_src, stride)):
            ref_i = min(src, len(ref) - 1)
            camera.lookat[:] = ref[ref_i, 0:3]
            camera.azimuth = np.degrees(yaw(ref[ref_i, 3:7])) + 80.0
            tiles = []
            panels = [("Reference", ref[ref_i], None, True)]
            for it in ITERS:
                series = loaded[it]["qpos_local"]
                idx = min(src, len(series) - 1)
                panels.append((str(it), series[idx], loaded[it], False))
            for title, pose, meta, is_ref in panels:
                apply_pose(model, data, pose, hinges, hinges)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                image = renderer.render()
                extra, warn = episode_label(meta, is_ref)
                series_len = len(ref) if is_ref else len(loaded[int(title)]["qpos_local"])
                ended = (not is_ref) and src >= series_len
                if ended and meta["outcome"] == "early_terminated":
                    extra = extra + ["held last real pose"]
                    warn = True
                elif ended and meta["outcome"] == "unfinished":
                    extra = extra + ["held last real pose"]
                    warn = True
                lines = [
                    clip["motion_name"][:42],
                    f"terrain {clip['terrain_id']}  ep {episode}",
                    title,
                    *extra,
                ]
                tiles.append(overlay(image, lines, warn=warn or ended))
            sheet = np.concatenate(tiles, axis=1)
            path = frames_dir / f"frame_{draw:04d}.png"
            Image.fromarray(sheet).save(path)
            written.append(path)
    finally:
        renderer.close()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(video_fps),
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )
    shutil.rmtree(frames_dir)
    return {
        "video": str(out_mp4),
        "frames": len(written),
        "stride": stride,
        "video_fps": video_fps,
        "source_fps": SOURCE_FPS,
        "clip": clip["motion_name"],
        "episode": episode,
        "panels": list(PANELS),
    }


def check(capture_root: Path | None) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    clips = load_fixed_clips()
    assets = asset_report(clips)
    compiled = compile_one_model(clips[0]) if assets["ok"] else {"ok": False, "reason": "assets missing"}
    captures = {}
    if capture_root is not None:
        for it in ITERS:
            ep = episodes_path(capture_root, it)
            traj_dir = capture_dir_for(capture_root, it) / "traj"
            captures[str(it)] = {
                "episodes_json": ep.is_file(),
                "traj_dir": traj_dir.is_dir(),
                "traj_files": len(list(traj_dir.glob("*.npz"))) if traj_dir.is_dir() else 0,
            }
    plan = {
        "panels": list(PANELS),
        "same_action_same_episode": True,
        "same_camera": "lookat/azimuth follow the reference pelvis, Phase 0 distance 2.5 elevation -12",
        "playback": f"source {SOURCE_FPS} fps, default stride {DEFAULT_STRIDE}, video {DEFAULT_VIDEO_FPS} fps",
        "labels": ["motion", "terrain_id", "iteration", "success/fail", "early stop", "unfinished"],
        "fixed_clips": len(clips),
        "render_requires_real_captures": True,
        "fake_data_forbidden": True,
    }
    VIDEO_PLAN.mkdir(parents=True, exist_ok=True)
    (VIDEO_PLAN / "video_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    report = {
        "ok": assets["ok"] and compiled.get("ok", False),
        "cpu_only": True,
        "rendered": False,
        "wrote_video": False,
        "assets": assets,
        "compile": compiled,
        "captures": captures,
        "plan": plan,
        "ffmpeg": shutil.which("ffmpeg"),
    }
    (VIDEO_PLAN / "video_static_verify.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Reference/1000/15000/30000 side-by-side renderer")
    parser.add_argument("--check", action="store_true", help="CPU static check; do not render")
    parser.add_argument("--capture-root", default="", help="directory with fixed_1000/, fixed_15000/, fixed_30000/")
    parser.add_argument("--clip", default="", help="motion_name to render")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", default="")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--video-fps", type=int, default=DEFAULT_VIDEO_FPS)
    parser.add_argument("--render", action="store_true", help="render one real captured clip; refuses missing files")
    args = parser.parse_args()
    capture_root = Path(args.capture_root) if args.capture_root else None
    if args.check or not args.render:
        report = check(capture_root)
        json.dump({"ok": report["ok"], "rendered": False, "wrote_video": False}, sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
        raise SystemExit(0 if report["ok"] else 1)
    if capture_root is None or not args.clip or not args.out:
        raise SystemExit("--render needs --capture-root, --clip and --out")
    clips = {row["motion_name"]: row for row in load_fixed_clips()}
    if args.clip not in clips:
        raise SystemExit(f"clip {args.clip} is not in the fixed 55")
    result = render_side_by_side(clips[args.clip], args.episode, capture_root, Path(args.out), args.stride, args.video_fps)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
