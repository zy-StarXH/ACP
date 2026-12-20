#!/usr/bin/env python3
"""E06: completeness, metadata, and motion/terrain/contact statistics.

Reads the BotWorld TerrainMotion tree with numpy and PyYAML. It does not
import InstinctMJ and does not extract npz members to disk.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("/root/gpufree-data/ACP")
DATA = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
MANIFEST = ROOT / "artifacts/phase0/dataset/download_manifest.json"
OUT = ROOT / "artifacts/phase0/dataset/e06_stats.json"
GIB = 1024**3


def rel(path: Path) -> str:
    return path.relative_to(DATA).as_posix()


def sidecar(motion_file: str) -> str:
    if not motion_file.endswith(".npz"):
        return motion_file + ".contacts.npz"
    return motion_file[:-4] + ".contacts.npz"


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else 0.0


def main() -> None:
    state = json.loads((ROOT / "PROJECT_STATE.json").read_text())
    if state.get("status") in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
        raise SystemExit(f"paused: {state.get('status')}")
    meta = yaml.safe_load((DATA / "metadata.yaml").read_text())
    motions = meta["motion_files"]
    terrains = meta["terrains"]
    problems: list[str] = []

    motion_paths = [item["motion_file"] for item in motions]
    dup_motions = [name for name, count in Counter(motion_paths).items() if count > 1]
    if dup_motions:
        problems.append(f"duplicate motion_file entries: {len(dup_motions)}")
    terrain_ids = [item["terrain_id"] for item in terrains]
    dup_terrains = [tid for tid, count in Counter(terrain_ids).items() if count > 1]
    if dup_terrains:
        problems.append(f"duplicate terrain_id entries: {len(dup_terrains)}")
    terrain_by_id = {}
    for item in terrains:
        terrain_by_id.setdefault(int(item["terrain_id"]), item)

    missing_motion = []
    missing_sidecar = []
    missing_terrain = []
    frames = []
    durations = []
    span_sum = 0.0
    fps_values = Counter()
    groups = Counter()
    joint_name_variants = Counter()
    body_name_variants = Counter()
    quat_err = 0.0
    nonfinite_motion = 0
    nonfinite_contact = 0
    base_min = np.array([np.inf, np.inf, np.inf])
    base_max = np.array([-np.inf, -np.inf, -np.inf])
    joint_min = np.inf
    joint_max = -np.inf
    contact_frames = Counter()
    clips_with_body = Counter()
    total_contact_flags = 0
    total_frames = 0
    params_present = 0
    declared_vs_file_frames = []

    for item in motions:
        path = item["motion_file"]
        groups[str(item.get("group", ""))] += 1
        motion_path = DATA / path
        side_path = DATA / sidecar(path)
        if not motion_path.is_file():
            missing_motion.append(path)
            continue
        if not side_path.is_file():
            missing_sidecar.append(path)
        tid = int(item["terrain_id"])
        terrain = terrain_by_id.get(tid)
        if terrain is None:
            missing_terrain.append(path)
        else:
            for key in ("terrain_file", "terrain_geoms"):
                if not (DATA / terrain[key]).is_file():
                    problems.append(f"missing {key} for terrain {tid}: {terrain[key]}")
        with np.load(motion_path, allow_pickle=True) as motion:
            names = tuple(str(x) for x in motion["joint_names"].tolist())
            joint_name_variants[names] += 1
            rate = int(motion["framerate"])
            fps_values[rate] += 1
            pos = np.asarray(motion["joint_pos"], dtype=np.float64)
            base = np.asarray(motion["base_pos_w"], dtype=np.float64)
            quat = np.asarray(motion["base_quat_w"], dtype=np.float64)
        count = int(pos.shape[0])
        frames.append(count)
        total_frames += count
        durations.append(count / rate if rate else 0.0)
        span_sum += (count - 1) / rate if rate else 0.0
        if not (np.isfinite(pos).all() and np.isfinite(base).all() and np.isfinite(quat).all()):
            nonfinite_motion += 1
        quat_err = max(quat_err, float(np.max(np.abs(np.linalg.norm(quat, axis=-1) - 1.0))))
        base_min = np.minimum(base_min, base.min(axis=0))
        base_max = np.maximum(base_max, base.max(axis=0))
        joint_min = min(joint_min, float(pos.min()))
        joint_max = max(joint_max, float(pos.max()))
        if side_path.is_file():
            with np.load(side_path, allow_pickle=True) as side:
                if "params" in side.files:
                    params_present += 1
                body_name_variants[tuple(str(x) for x in side["body_names"].tolist())] += 1
                flag = np.asarray(side["contact_flag"])
                cpos = np.asarray(side["contact_pos_w"], dtype=np.float64)
                if side["framerate"].item() != rate or flag.shape[0] != count:
                    problems.append(f"sidecar shape/fps mismatch: {path}")
                if not np.isfinite(cpos).all():
                    nonfinite_contact += 1
                bodies = [str(x) for x in side["body_names"].tolist()]
                for index, body in enumerate(bodies):
                    hits = int(flag[:, index].sum())
                    contact_frames[body] += hits
                    if hits:
                        clips_with_body[body] += 1
                total_contact_flags += int(flag.sum())

    disk_motions = {
        rel(path)
        for path in (DATA / "motions").rglob("*.npz")
        if not path.name.endswith(".contacts.npz")
    }
    disk_contacts = {rel(path) for path in (DATA / "motions").rglob("*.contacts.npz")}
    expected_contacts = {sidecar(path) for path in motion_paths}
    orphan_motions = sorted(disk_motions - set(motion_paths))
    orphan_contacts = sorted(disk_contacts - expected_contacts)
    missing_from_disk = sorted(set(motion_paths) - disk_motions)
    if orphan_motions:
        problems.append(f"npz motions on disk missing from metadata: {len(orphan_motions)}")
    if orphan_contacts:
        problems.append(f"contact sidecars on disk missing from metadata: {len(orphan_contacts)}")
    if missing_motion:
        problems.append(f"metadata motions missing on disk: {len(missing_motion)}")
    if missing_sidecar:
        problems.append(f"metadata motions missing sidecar: {len(missing_sidecar)}")
    if missing_terrain:
        problems.append(f"motions whose terrain_id is absent: {len(missing_terrain)}")

    used_ids = {int(item["terrain_id"]) for item in motions}
    unused_terrains = sorted(set(terrain_by_id) - used_ids)
    terrain_suffixes = Counter(Path(item["terrain_file"]).suffix.lower() for item in terrains)
    geom_types = Counter()
    bad_geoms = []
    for item in terrains:
        geoms_path = DATA / item["terrain_geoms"]
        if not geoms_path.is_file():
            bad_geoms.append(item["terrain_geoms"])
            continue
        entries = yaml.safe_load(geoms_path.read_text())
        if not isinstance(entries, list) or not entries:
            bad_geoms.append(str(item["terrain_geoms"]))
            continue
        for entry in entries:
            geom_types[str(entry.get("type"))] += 1
    if bad_geoms:
        problems.append(f"unreadable terrain geoms: {len(bad_geoms)}")

    category_rows = []
    category_clips = 0
    category_frames = 0
    categories = yaml.safe_load((DATA / meta["category_index"]).read_text())["categories"]
    for row in categories:
        listed = yaml.safe_load((DATA / row["metadata_file"]).read_text())["motion_files"]
        counted = len(listed)
        counted_frames = int(sum(int(item["frames"]) for item in listed))
        on_disk = sum(1 for item in motions if item["motion_file"].startswith(row["directory"].rstrip("/") + "/"))
        category_rows.append(
            {
                "directory": row["directory"],
                "declared_clips": int(row["clips"]),
                "indexed_clips": counted,
                "metadata_clips": on_disk,
                "indexed_frames": counted_frames,
            }
        )
        category_clips += counted
        category_frames += counted_frames
        if counted != int(row["clips"]) or counted != on_disk:
            problems.append(f"category count mismatch: {row['directory']}")
        for item in listed:
            declared_vs_file_frames.append((item["motion_file"], int(item["frames"])))

    frame_mismatches = 0
    frame_by_path = dict(zip((item["motion_file"] for item in motions), frames, strict=True)) if not missing_motion else {}
    if not missing_motion:
        for path, declared in declared_vs_file_frames:
            if frame_by_path.get(path) != declared:
                frame_mismatches += 1
        if frame_mismatches:
            problems.append(f"category frame counts differ from npz lengths: {frame_mismatches}")

    manifest = json.loads(MANIFEST.read_text())
    digest_mismatch = []
    missing_manifest = []
    for row in manifest["files"]:
        path = DATA / row["path"]
        if not path.is_file():
            missing_manifest.append(row["path"])
            continue
        if path.stat().st_size != row["bytes"]:
            digest_mismatch.append(row["path"])
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            digest_mismatch.append(row["path"])
    if digest_mismatch or missing_manifest:
        problems.append(f"checksum mismatches: {len(digest_mismatch)}; missing manifest files: {len(missing_manifest)}")
    extra_files = []
    manifest_paths = {row["path"] for row in manifest["files"]}
    for path in DATA.rglob("*"):
        if path.is_file() and rel(path) not in manifest_paths:
            extra_files.append(rel(path))
    if extra_files:
        problems.append(f"files on disk absent from the download manifest: {len(extra_files)}")

    member_uncompressed = 0
    for path in DATA.rglob("*.npz"):
        with zipfile.ZipFile(path) as archive:
            member_uncompressed += sum(info.file_size for info in archive.infolist())
    stored_bytes = sum(path.stat().st_size for path in DATA.rglob("*") if path.is_file())

    if meta.get("num_clips") != len(motions):
        problems.append("num_clips does not match motion_files")
    if not missing_motion and meta.get("total_frames") != total_frames:
        problems.append(f"total_frames metadata {meta.get('total_frames')} != counted {total_frames}")
    duration_sum = float(sum(durations))
    duration_note = None
    declared_duration = float(meta.get("total_duration_s", -1))
    if durations and abs(duration_sum - declared_duration) > 0.05:
        if abs(span_sum - declared_duration) <= 0.02:
            duration_note = (
                f"metadata total_duration_s {declared_duration} equals sum((frames-1)/50) = {span_sum:.2f}; "
                f"sum(frames/50) = {duration_sum:.2f}"
            )
        else:
            problems.append(f"total_duration_s metadata {declared_duration} != counted {duration_sum:.2f}")

    only_names = next(iter(joint_name_variants)) if len(joint_name_variants) == 1 else None
    only_bodies = next(iter(body_name_variants)) if len(body_name_variants) == 1 else None
    report = {
        "dataset": str(DATA),
        "problems": problems,
        "completeness": {
            "motion_entries": len(motions),
            "terrain_entries": len(terrains),
            "missing_motion_files": missing_motion[:30],
            "missing_sidecars": missing_sidecar[:30],
            "orphan_motions": orphan_motions[:30],
            "orphan_contacts": orphan_contacts[:30],
            "unused_terrain_ids": unused_terrains[:30],
            "unused_terrain_count": len(unused_terrains),
            "checksum_files": len(manifest["files"]),
            "checksum_mismatches": digest_mismatch[:30],
            "category_clip_sum": category_clips,
            "category_frame_sum": category_frames,
            "frame_count_mismatches": frame_mismatches,
        },
        "metadata": {
            "robot": meta.get("robot"),
            "robot_model": meta.get("robot_model"),
            "base_link": meta.get("base_link"),
            "framerate_hz": meta.get("framerate_hz"),
            "distribution_status": meta.get("distribution_status"),
            "groups": dict(groups.most_common()),
            "terrain_suffixes": dict(terrain_suffixes),
            "geom_types": dict(geom_types),
            "bad_geom_files": bad_geoms[:20],
            "categories": category_rows,
            "contact_params_field_clips": params_present,
        },
        "motion": {
            "total_frames": total_frames,
            "total_duration_s": duration_sum,
            "total_span_s": span_sum,
            "duration_note": duration_note,
            "duration_s": {
                "min": min(durations) if durations else None,
                "p50": percentile(durations, 50),
                "p90": percentile(durations, 90),
                "max": max(durations) if durations else None,
            },
            "fps_counts": {str(k): v for k, v in fps_values.items()},
            "joint_name_variants": len(joint_name_variants),
            "joint_names": list(only_names) if only_names else None,
            "joint_pos_rad_minmax": [joint_min, joint_max],
            "base_pos_w_min": base_min.tolist(),
            "base_pos_w_max": base_max.tolist(),
            "max_abs_quat_norm_error": quat_err,
            "clips_with_nonfinite_motion": nonfinite_motion,
        },
        "contact": {
            "body_name_variants": len(body_name_variants),
            "body_names": list(only_bodies) if only_bodies else None,
            "contact_frames_by_body": dict(contact_frames),
            "clips_with_contact_by_body": dict(clips_with_body),
            "contact_flag_fraction": (total_contact_flags / (total_frames * max(len(only_bodies or ()), 1))) if total_frames else None,
            "clips_with_nonfinite_contact_pos": nonfinite_contact,
        },
        "size": {
            "stored_bytes": stored_bytes,
            "stored_gib": stored_bytes / GIB,
            "npz_member_uncompressed_bytes": member_uncompressed,
            "npz_member_uncompressed_gib": member_uncompressed / GIB,
            "budget_gib": 12,
            "within_budget": stored_bytes <= 12 * GIB and member_uncompressed <= 12 * GIB,
        },
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"problems": len(problems), "frames": total_frames, "duration_s": round(duration_sum, 2), "stored_gib": report["size"]["stored_gib"]}, ensure_ascii=False))
    for item in problems:
        print("PROBLEM", item)


if __name__ == "__main__":
    main()
