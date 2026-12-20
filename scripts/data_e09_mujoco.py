#!/usr/bin/env python3
"""E09: MuJoCo EGL playback of one real G1 clip on its terrain.

Renders a 5–15 s reference, a keyframe strip, hand/foot contact points, and
dataset summary charts. The earlier matplotlib video is left in place.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mujoco
import numpy as np
import yaml
from PIL import Image

ROOT = Path("/root/gpufree-data/ACP")
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
VIDEO = ROOT / "artifacts/phase0/videos/e09_g1_egl.mp4"
PREVIEW = ROOT / "artifacts/phase0/videos/e09_g1_preview.png"
STRIP = ROOT / "artifacts/phase0/videos/e09_g1_keyframes.png"
CONTACTS = ROOT / "artifacts/phase0/dataset/e09_hand_foot_contacts.png"
STATS = ROOT / "artifacts/phase0/dataset/e09_stats.png"
REPORT = ROOT / "artifacts/phase0/dataset/e09_g1_render.json"
FRAMES = ROOT / "tmp/e09_g1_frames"
CLIP = "motions/low_clearance/crawling/diagonal_01.npz"
MARKERS = ("left_foot", "right_foot", "left_hand", "right_hand")
COLORS = {
    "left_foot": (0.12, 0.47, 0.71, 1.0),
    "right_foot": (1.0, 0.50, 0.05, 1.0),
    "left_hand": (0.17, 0.63, 0.17, 1.0),
    "right_hand": (0.84, 0.15, 0.16, 1.0),
}
GEOM = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
}


def build_model(terrain_geoms: Path) -> tuple[mujoco.MjModel, list[str]]:
    spec = mujoco.MjSpec.from_file(str(DATA / "robot/g1_acp_23dof_simplified.xml"))
    spec.meshdir = str(DATA / "robot/meshes")
    terrain = spec.worldbody.add_body(name="terrain")
    for entry in yaml.safe_load(terrain_geoms.read_text()):
        size = [float(value) for value in entry["size"]]
        size = (size + [0.0, 0.0, 0.0])[:3]
        terrain.add_geom(
            type=GEOM[entry["type"]],
            size=size,
            pos=[float(value) for value in entry["pos"]],
            quat=[float(value) for value in entry.get("quat", [1, 0, 0, 0])],
            rgba=[0.62, 0.64, 0.68, 1.0],
            group=0,
        )
    for name in MARKERS:
        body = spec.worldbody.add_body(name=f"marker_{name}", mocap=True)
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.045, 0.0, 0.0],
            rgba=list(COLORS[name]),
            contype=0,
            conaffinity=0,
            group=1,
        )
    model = spec.compile()
    hinges = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    return model, hinges


def yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def render_clip(model: mujoco.MjModel, hinges: list[str], base, quat, joints, joint_names, flag, pos, bodies) -> list[Path]:
    data = mujoco.MjData(model)
    addresses = [int(np.asarray(model.joint(name).qposadr).reshape(-1)[0]) for name in joint_names]
    if joint_names != hinges:
        raise SystemExit("clip joint order differs from the rendered G1")
    marker_index = {name: i for i, name in enumerate(MARKERS)}
    body_index = {name: bodies.index(name) for name in MARKERS}
    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.55, 0.55, 0.55)
    camera.distance = 2.5
    camera.elevation = -12
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir(parents=True)
    stride = 5
    paths = []
    try:
        for draw, frame in enumerate(range(0, len(base), stride)):
            data.qpos[:] = 0.0
            data.qpos[0:3] = base[frame]
            data.qpos[3:7] = quat[frame]
            data.qpos[addresses] = joints[frame]
            for name in MARKERS:
                slot = marker_index[name]
                column = body_index[name]
                if flag[frame, column]:
                    data.mocap_pos[slot] = pos[frame, column]
                else:
                    data.mocap_pos[slot] = (0.0, 0.0, -5.0)
            mujoco.mj_forward(model, data)
            camera.lookat[:] = base[frame]
            camera.azimuth = np.degrees(yaw(quat[frame])) + 80.0
            renderer.update_scene(data, camera=camera)
            image = renderer.render()
            path = FRAMES / f"frame_{draw:04d}.png"
            Image.fromarray(image).save(path)
            paths.append(path)
    finally:
        renderer.close()
    return paths


def write_video(paths: list[Path]) -> float:
    VIDEO.parent.mkdir(parents=True, exist_ok=True)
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
    shutil.copyfile(paths[min(12, len(paths) - 1)], PREVIEW)
    picks = [paths[int(round(i))] for i in np.linspace(0, len(paths) - 1, 7)]
    tiles = [Image.open(path).convert("RGB") for path in picks]
    width, height = tiles[0].size
    sheet = Image.new("RGB", (width * len(tiles), height), (16, 18, 22))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (index * width, 0))
    sheet.save(STRIP)
    shutil.rmtree(FRAMES)
    return duration


def plot_contacts(base, flag, pos, bodies, terrain_geoms: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=120)
    entries = yaml.safe_load(terrain_geoms.read_text())
    for entry in entries:
        if entry["type"] != "box":
            continue
        cx, cy, cz = entry["pos"]
        sx, sy, sz = entry["size"]
        if cz > 0.2:
            axes[0].add_patch(Rectangle((cx - sx, cy - sy), 2 * sx, 2 * sy, fill=False, ec="#666666", lw=0.8))
    axes[0].plot(base[:, 0], base[:, 1], color="#4c78a8", lw=1.5, label="pelvis")
    for name in MARKERS:
        column = bodies.index(name)
        active = flag[:, column]
        axes[0].scatter(pos[active, column, 0], pos[active, column, 1], s=12, color=COLORS[name], label=name)
        axes[1].fill_between(np.arange(len(flag)) / 50.0, 0, active.astype(float), alpha=0.35, color=COLORS[name], label=name)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title("hand and foot contacts")
    axes[0].legend(fontsize=7, loc="best")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("contact")
    axes[1].set_ylim(-0.05, 1.2)
    axes[1].set_title(CLIP)
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(CONTACTS)
    plt.close(fig)


def plot_stats() -> None:
    stats = json.loads((ROOT / "artifacts/phase0/dataset/e06_stats.json").read_text())
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    durations = []
    for row in yaml.safe_load((DATA / meta["category_index"]).read_text())["categories"]:
        listed = yaml.safe_load((DATA / row["metadata_file"]).read_text())["motion_files"]
        durations.extend(int(item["frames"]) / 50.0 for item in listed)
    categories = sorted(stats["metadata"]["categories"], key=lambda row: row["declared_clips"])
    contact = stats["contact"]["contact_frames_by_body"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 7.2), dpi=120)
    axes[0].hist(durations, bins=30, color="#4c78a8")
    axes[0].set_xlabel("duration (s)")
    axes[0].set_ylabel("clips")
    axes[0].set_title(f"{len(durations)} clips")
    axes[1].bar(list(contact), list(contact.values()), color="#f58518")
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].set_title("contact frames")
    axes[2].barh([row["directory"].removeprefix("motions/") for row in categories], [row["declared_clips"] for row in categories], color="#54a24b")
    axes[2].tick_params(axis="y", labelsize=6)
    axes[2].set_title("clips by category")
    fig.tight_layout()
    fig.savefig(STATS)
    plt.close(fig)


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
    duration = write_video(paths)
    plot_contacts(base, flag, pos, bodies, DATA / terrain["terrain_geoms"])
    plot_stats()
    if not 5.0 <= duration <= 15.0:
        raise SystemExit(f"video duration {duration} is outside 5-15 s")
    report = {
        "video": str(VIDEO),
        "preview": str(PREVIEW),
        "keyframes": str(STRIP),
        "contacts": str(CONTACTS),
        "stats": str(STATS),
        "video_duration_s": duration,
        "video_fps": 10,
        "clip": CLIP,
        "group": entry.get("group"),
        "terrain_id": int(entry["terrain_id"]),
        "terrain_file": terrain["terrain_file"],
        "terrain_geoms": terrain["terrain_geoms"],
        "frames": int(len(base)),
        "source_fps": rate,
        "source_duration_s": len(base) / rate,
        "renderer": "mujoco.Renderer EGL",
        "robot": "datasets robot/g1_acp_23dof_simplified.xml",
        "markers": list(MARKERS),
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"video_s": duration, "frames": len(base)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
