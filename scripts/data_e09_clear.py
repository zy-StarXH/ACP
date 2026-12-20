#!/usr/bin/env python3
"""Clear E09 playback of the same G1 crawl clip.

The earlier free-camera pass looked down onto terrain 716, so the crossbeams
hid the robot in the middle and last keyframes. This pass keeps a fixed low
follow camera and draws those beams and the side rails semi-transparent.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/root/gpufree-data/ACP")
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
OUT = ROOT / "artifacts/phase0/videos"
VIDEO = OUT / "e09_clear.mp4"
STRIP = OUT / "e09_clear_keyframes.png"
NOTE = OUT / "e09_clear.json"
FRAMES = ROOT / "tmp/e09_clear_frames"
CLIP = "motions/low_clearance/crawling/diagonal_01.npz"
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MARKERS = ("left_foot", "right_foot", "left_hand", "right_hand")
LABELS = {"left_foot": "左脚", "right_foot": "右脚", "left_hand": "左手", "right_hand": "右手"}
COLORS = {
    "left_foot": (31, 119, 180, 255),
    "right_foot": (255, 127, 13, 255),
    "left_hand": (44, 160, 44, 255),
    "right_hand": (214, 39, 40, 255),
}
# Crossbeams hid the body. Side rails sit on those beams. Both are drawn at this alpha.
CLEAR_ALPHA = 0.25
CLEAR_ROLES = {"crossbeam", "side_rail"}
AZIMUTH = 180.0
ELEVATION = 0.0
DISTANCE = 1.45


def cjk_font(size: int) -> ImageFont.FreeTypeFont:
    for index in range(8):
        font = ImageFont.truetype(FONT_PATH, size=size, index=index)
        if "CJK SC" in font.getname()[0]:
            return font
    raise RuntimeError("Noto Sans CJK SC is not in the bundled font file")


def build_model(terrain_geoms: Path) -> tuple[mujoco.MjModel, list[str]]:
    spec = mujoco.MjSpec.from_file(str(DATA / "robot/g1_acp_23dof_simplified.xml"))
    spec.meshdir = str(DATA / "robot/meshes")
    terrain = spec.worldbody.add_body(name="terrain")
    for entry in yaml.safe_load(terrain_geoms.read_text()):
        size = ([float(value) for value in entry["size"]] + [0.0, 0.0, 0.0])[:3]
        role = str(entry.get("role", ""))
        alpha = CLEAR_ALPHA if role in CLEAR_ROLES else 1.0
        terrain.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=size,
            pos=[float(value) for value in entry["pos"]],
            quat=[float(value) for value in entry.get("quat", [1, 0, 0, 0])],
            rgba=[0.62, 0.64, 0.68, alpha],
            contype=0,
            conaffinity=0,
        )
    for name in MARKERS:
        body = spec.worldbody.add_body(name=f"marker_{name}", mocap=True)
        rgba = [channel / 255.0 for channel in COLORS[name]]
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.04, 0.0, 0.0],
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )
    model = spec.compile()
    hinges = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    return model, hinges


def annotate(image: np.ndarray, seconds: float) -> Image.Image:
    frame = Image.fromarray(image).convert("RGBA")
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, 0, frame.width, 34), fill=(0, 0, 0, 150))
    draw.rectangle((0, frame.height - 36, frame.width, frame.height), fill=(0, 0, 0, 160))
    frame = Image.alpha_composite(frame, overlay)
    pen = ImageDraw.Draw(frame)
    title = cjk_font(16)
    small = cjk_font(15)
    pen.text((8, 7), f"t = {seconds:5.2f} s    固定低机位跟随", font=title, fill=(255, 255, 255, 255))
    x = 8
    for name in MARKERS:
        pen.rectangle((x, frame.height - 26, x + 14, frame.height - 12), fill=COLORS[name])
        pen.text((x + 18, frame.height - 28), LABELS[name], font=small, fill=(255, 255, 255, 255))
        x += 62
    pen.text((x + 6, frame.height - 28), "横梁与侧轨半透明 alpha 0.25", font=small, fill=(220, 220, 220, 255))
    return frame.convert("RGB")


def robot_pixels(image: Image.Image) -> int:
    rgb = np.asarray(image)
    center = rgb[40:-40, 30:-30]
    white = (center.min(axis=2) > 200) & ((center.max(axis=2) - center.min(axis=2)) < 28)
    return int(white.sum())


def render_clip(model, hinges, base, quat, joints, joint_names, flag, pos, bodies) -> list[Path]:
    data = mujoco.MjData(model)
    addresses = [int(np.asarray(model.joint(name).qposadr).reshape(-1)[0]) for name in joint_names]
    if joint_names != hinges:
        raise SystemExit("clip joint order differs from the rendered G1")
    marker_index = {name: index for index, name in enumerate(MARKERS)}
    body_index = {name: bodies.index(name) for name in MARKERS}
    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = DISTANCE
    camera.elevation = ELEVATION
    camera.azimuth = AZIMUTH
    model.vis.headlight.ambient[:] = (0.55, 0.55, 0.55)
    model.vis.headlight.diffuse[:] = (0.6, 0.6, 0.6)
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir(parents=True)
    paths = []
    try:
        for draw, frame in enumerate(range(0, len(base), 5)):
            data.qpos[:] = 0.0
            data.qpos[0:3] = base[frame]
            data.qpos[3:7] = quat[frame]
            data.qpos[addresses] = joints[frame]
            for name in MARKERS:
                column = body_index[name]
                if flag[frame, column]:
                    data.mocap_pos[marker_index[name]] = pos[frame, column]
                else:
                    data.mocap_pos[marker_index[name]] = (0.0, 0.0, -5.0)
            mujoco.mj_forward(model, data)
            camera.lookat[:] = base[frame]
            renderer.update_scene(data, camera=camera)
            image = annotate(renderer.render(), frame / 50.0)
            path = FRAMES / f"frame_{draw:04d}.png"
            image.save(path)
            paths.append(path)
    finally:
        renderer.close()
    return paths


def write_outputs(paths: list[Path]) -> tuple[float, list[int]]:
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "10", "-i", str(FRAMES / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(VIDEO),
        ],
        check=True, capture_output=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(VIDEO)],
        check=True, capture_output=True, text=True,
    )
    duration = float(json.loads(probe.stdout)["format"]["duration"])
    picks = [paths[int(round(i))] for i in np.linspace(0, len(paths) - 1, 8)]
    tiles = [Image.open(path).convert("RGB") for path in picks]
    counts = [robot_pixels(tile) for tile in tiles]
    width, height = tiles[0].size
    sheet = Image.new("RGB", (width * 4, height * 2), (12, 14, 18))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 4) * width, (index // 4) * height))
    sheet.save(STRIP)
    shutil.rmtree(FRAMES)
    return duration, counts


def main() -> None:
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text())
    if state.get("status") in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
        raise SystemExit(f"paused: {state.get('status')}")
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    entry = next(item for item in meta["motion_files"] if item["motion_file"] == CLIP)
    terrain = next(item for item in meta["terrains"] if int(item["terrain_id"]) == int(entry["terrain_id"]))
    with np.load(DATA / CLIP) as motion:
        base = np.asarray(motion["base_pos_w"], dtype=np.float64)
        quat = np.asarray(motion["base_quat_w"], dtype=np.float64)
        joints = np.asarray(motion["joint_pos"], dtype=np.float64)
        joint_names = [str(name) for name in motion["joint_names"].tolist()]
        rate = int(motion["framerate"])
    with np.load(DATA / CLIP.replace(".npz", ".contacts.npz")) as side:
        bodies = [str(name) for name in side["body_names"].tolist()]
        flag = np.asarray(side["contact_flag"])
        pos = np.asarray(side["contact_pos_w"], dtype=np.float64)
    model, hinges = build_model(DATA / terrain["terrain_geoms"])
    paths = render_clip(model, hinges, base, quat, joints, joint_names, flag, pos, bodies)
    duration, counts = write_outputs(paths)
    if not 5.0 <= duration <= 15.0:
        raise SystemExit(f"video duration {duration} is outside 5-15 s")
    if min(counts) < 300:
        raise SystemExit(f"robot not visible in a keyframe, white pixels={counts}")
    report = {
        "video": str(VIDEO.relative_to(ROOT)),
        "keyframes": str(STRIP.relative_to(ROOT)),
        "video_duration_s": duration,
        "video_fps": 10,
        "clip": CLIP,
        "terrain_id": int(entry["terrain_id"]),
        "camera": {
            "follow": "lookat tracks pelvis",
            "azimuth_deg": AZIMUTH,
            "elevation_deg": ELEVATION,
            "distance_m": DISTANCE,
            "note": "azimuth, elevation, and distance stay fixed; only lookat moves",
        },
        "transparent_roles": sorted(CLEAR_ROLES),
        "transparent_alpha": CLEAR_ALPHA,
        "transparency_note": "横梁与侧轨以 alpha 0.25 半透明绘制，地面和侧墙保持不透明。",
        "legend": {LABELS[name]: list(COLORS[name][:3]) for name in MARKERS},
        "keyframe_white_pixels": counts,
        "source_fps": rate,
        "source_frames": int(len(base)),
    }
    NOTE.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"video_s": duration, "white_pixels": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
