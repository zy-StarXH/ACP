#!/usr/bin/env python3
"""E09: render one real terrain clip, its keyframes, and its contact points.

Selects a 5–15 s clip from the downloaded TerrainMotion dataset and writes a
real-time 10 fps video. Mujoco is not required; the terrain mesh and the
stored pelvis / contact positions are drawn directly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.collections import PolyCollection

ROOT = Path("/root/gpufree-data/ACP")
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
OUT_DIR = ROOT / "artifacts/phase0/videos"
FRAME_DIR = ROOT / "tmp/e09_frames"
VIDEO = OUT_DIR / "e09_terrain_contacts.mp4"
PREVIEW = OUT_DIR / "e09_preview.png"
KEYFRAMES = ROOT / "artifacts/phase0/dataset/e09_keyframes.json"
BODY_COLORS = {
    "left_foot": "#1f77b4",
    "right_foot": "#ff7f0e",
    "left_knee": "#2ca02c",
    "right_knee": "#d62728",
    "pelvis": "#9467bd",
    "left_elbow": "#8c564b",
    "right_elbow": "#e377c2",
    "left_hand": "#17becf",
    "right_hand": "#bcbd22",
}


def load_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:1000].lower():
        triangles = []
        verts: list[list[float]] = []
        for line in raw.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[0] == "vertex":
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(verts) == 3:
                    triangles.append(verts)
                    verts = []
        return np.asarray(triangles, dtype=np.float64)
    count = int.from_bytes(raw[80:84], "little")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertex", "<f4", (3, 3)), ("attr", "<u2")])
    table = np.frombuffer(raw, dtype=dtype, count=count, offset=84)
    return np.asarray(table["vertex"], dtype=np.float64)


def load_obj(path: Path) -> np.ndarray:
    vertices = []
    faces = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(part.split("/")[0]) - 1 for part in line.split()[1:]]
            for offset in range(1, len(idx) - 1):
                faces.append([idx[0], idx[offset], idx[offset + 1]])
    xyz = np.asarray(vertices, dtype=np.float64)
    return xyz[np.asarray(faces, dtype=np.int64)]


def mesh_of(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".stl":
        return load_stl(path)
    if path.suffix.lower() == ".obj":
        return load_obj(path)
    raise ValueError(f"unsupported terrain mesh: {path}")


def choose_clip(meta: dict) -> dict:
    terrains = {int(item["terrain_id"]): item for item in meta["terrains"]}
    best = None
    for item in meta["motion_files"]:
        terrain = terrains[int(item["terrain_id"])]
        mesh = DATA / terrain["terrain_file"]
        if mesh.suffix.lower() != ".stl":
            continue
        with np.load(DATA / item["motion_file"]) as motion:
            frames = int(motion["joint_pos"].shape[0])
            rate = int(motion["framerate"])
        duration = frames / rate
        if duration < 5.0 or duration > 15.0:
            continue
        side = DATA / (item["motion_file"][:-4] + ".contacts.npz")
        with np.load(side) as contact:
            flag = np.asarray(contact["contact_flag"])
            bodies = [str(name) for name in contact["body_names"].tolist()]
        active = [body for body, column in zip(bodies, flag.T) if column.any()]
        non_feet = [body for body in active if body not in {"left_foot", "right_foot"}]
        score = (10000 if non_feet else 0) + len(active) * 1000 + int(flag.sum())
        candidate = {
            "score": score,
            "motion_file": item["motion_file"],
            "group": item.get("group"),
            "terrain_id": int(item["terrain_id"]),
            "terrain_file": terrain["terrain_file"],
            "terrain_geoms": terrain["terrain_geoms"],
            "frames": frames,
            "fps": rate,
            "duration_s": duration,
            "active_bodies": active,
        }
        if best is None or (score, item["motion_file"]) > (best["score"], best["motion_file"]):
            best = candidate
    if best is None:
        raise SystemExit("no 5-15 s STL clip found")
    return best


def main() -> None:
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text())
    if state.get("status") in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
        raise SystemExit(f"paused: {state.get('status')}")
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    chosen = choose_clip(meta)
    with np.load(DATA / chosen["motion_file"]) as motion:
        base = np.asarray(motion["base_pos_w"], dtype=np.float64)
        rate = int(motion["framerate"])
    with np.load(DATA / (chosen["motion_file"][:-4] + ".contacts.npz")) as contact:
        flag = np.asarray(contact["contact_flag"])
        pos = np.asarray(contact["contact_pos_w"], dtype=np.float64)
        normal = np.asarray(contact["contact_normal_w"], dtype=np.float64)
        bodies = [str(name) for name in contact["body_names"].tolist()]
    triangles = mesh_of(DATA / chosen["terrain_file"])
    span = np.concatenate([base, pos.reshape(-1, 3)], axis=0)
    lo = span.min(axis=0) - np.array([1.2, 1.2, 0.4])
    hi = span.max(axis=0) + np.array([1.2, 1.2, 0.8])
    center = triangles.mean(axis=1)
    keep = np.all((center >= lo) & (center <= hi), axis=1)
    if int(keep.sum()) < 20:
        keep = np.ones(len(triangles), dtype=bool)
    shown = triangles[keep]
    if len(shown) > 6000:
        shown = shown[:: int(np.ceil(len(shown) / 6000))]

    stride = max(1, rate // 10)
    indices = list(range(0, len(base), stride))
    video_fps = rate / stride
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if FRAME_DIR.exists():
        shutil.rmtree(FRAME_DIR)
    FRAME_DIR.mkdir(parents=True)

    samples = []
    for frame in range(0, len(base), max(1, rate // 2)):
        contacts = []
        for body_index, body in enumerate(bodies):
            if not flag[frame, body_index]:
                continue
            contacts.append(
                {
                    "body": body,
                    "pos_w": [float(x) for x in pos[frame, body_index]],
                    "normal_w": [float(x) for x in normal[frame, body_index]],
                }
            )
        samples.append(
            {
                "frame": frame,
                "time_s": frame / rate,
                "base_pos_w": [float(x) for x in base[frame]],
                "contacts": contacts,
            }
        )

    top_polys = [tri[:, :2] for tri in shown]
    side_polys = [np.stack([tri[:, 0], tri[:, 2]], axis=1) for tri in shown]
    heights = shown[:, :, 2].mean(axis=1)
    shade = (heights - heights.min()) / (np.ptp(heights) + 1e-9)
    colors = plt.cm.Greys(0.25 + 0.55 * shade)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4), dpi=100)
    for axis, polys in ((axes[0], top_polys), (axes[1], side_polys)):
        axis.add_collection(PolyCollection(polys, facecolors=colors, edgecolors="none", alpha=0.9))
        axis.set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title("top view")
    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("z (m)")
    axes[1].set_title("side view")
    path_top = axes[0].plot([], [], color="#4c78a8", lw=2, label="pelvis path")[0]
    path_side = axes[1].plot([], [], color="#4c78a8", lw=2)[0]
    now_top = axes[0].scatter([], [], s=36, c="#08306b", zorder=4)
    now_side = axes[1].scatter([], [], s=36, c="#08306b", zorder=4)
    keys_top = axes[0].scatter([], [], s=18, c="black", zorder=3)
    keys_side = axes[1].scatter([], [], s=18, c="black", zorder=3)
    contact_scatters = []
    for body, color in BODY_COLORS.items():
        contact_scatters.append((body, axes[0].scatter([], [], s=22, c=color, label=body, zorder=5), axes[1].scatter([], [], s=22, c=color, zorder=5)))
    axes[0].legend(loc="upper left", fontsize=7, frameon=True, ncol=2)
    axes[0].set_xlim(lo[0], hi[0])
    axes[0].set_ylim(lo[1], hi[1])
    axes[1].set_xlim(lo[0], hi[0])
    axes[1].set_ylim(lo[2], hi[2])
    clock = fig.suptitle("")
    fig.tight_layout()

    key_frames = set(range(0, len(base), rate))
    for draw_index, frame in enumerate(indices):
        path_top.set_data(base[: frame + 1, 0], base[: frame + 1, 1])
        path_side.set_data(base[: frame + 1, 0], base[: frame + 1, 2])
        now_top.set_offsets(base[frame, :2].reshape(1, 2))
        now_side.set_offsets(np.array([[base[frame, 0], base[frame, 2]]]))
        key_idx = [i for i in key_frames if i <= frame]
        if key_idx:
            keys_top.set_offsets(base[key_idx][:, :2])
            keys_side.set_offsets(np.stack([base[key_idx, 0], base[key_idx, 2]], axis=1))
        else:
            keys_top.set_offsets(np.empty((0, 2)))
            keys_side.set_offsets(np.empty((0, 2)))
        active = flag[frame]
        for body, top, side in contact_scatters:
            body_index = bodies.index(body)
            if active[body_index]:
                point = pos[frame, body_index]
                top.set_offsets(point[:2].reshape(1, 2))
                side.set_offsets(np.array([[point[0], point[2]]]))
            else:
                top.set_offsets(np.empty((0, 2)))
                side.set_offsets(np.empty((0, 2)))
        clock.set_text(
            f"{chosen['motion_file']}  t={frame / rate:.2f}s  terrain {chosen['terrain_id']}"
        )
        fig.savefig(FRAME_DIR / f"frame_{draw_index:04d}.png")
        if draw_index == len(indices) // 2:
            fig.savefig(PREVIEW)
    plt.close(fig)

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not available")
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", f"{video_fps:.8f}",
            "-i", str(FRAME_DIR / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-movflags", "+faststart", str(VIDEO),
        ],
        check=True, capture_output=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(VIDEO)],
        check=True, capture_output=True, text=True,
    )
    duration = float(json.loads(probe.stdout)["format"]["duration"])
    shutil.rmtree(FRAME_DIR)
    payload = {
        "video": str(VIDEO),
        "preview": str(PREVIEW),
        "video_duration_s": duration,
        "video_fps": video_fps,
        "rendered_frames": len(indices),
        "clip": chosen,
        "keyframe_interval_s": 0.5,
        "keyframes": samples,
        "draw": "STL triangles in the pelvis/contact window, pelvis path, 1 s keyframe marks, and contact_pos_w where contact_flag is true.",
    }
    KEYFRAMES.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"video_s": duration, "clip": chosen["motion_file"], "frames": chosen["frames"], "active": chosen["active_bodies"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
