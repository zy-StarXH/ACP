"""Build the seed-42 seen-evaluation manifest from the dataset metadata.

CPU only. Reads YAML and checks that referenced files exist. Does not construct
an environment, sample physics, or call eval_tracker.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1eval_common import (  # noqa: E402
    DATASET_REL,
    EVAL_DIR,
    PROJECT_ROOT,
    UPSTREAM_EVAL,
    anchored_regex,
    regex_selects,
    shell_command,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""

DATASET = PROJECT_ROOT / DATASET_REL
SEED = 42
PER_CLASS = 2
CONTROL_DT_S = 0.02  # decimation 4 * physics 0.005 s
FRAMERATE_HZ = 50

CLIP_FAMILIES = ("walk", "get_up", "stairs", "box", "climb", "ladder", "vault", "gap", "sparse")


def clip_family(group: str) -> str:
    """Same rule as instinct_mj.rl.acp.runner.clip_family. Verified against the source text below."""
    skill = group.split("__")[0]
    return next((family for family in CLIP_FAMILIES if skill.startswith(family)), "stepping")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percent / 100.0
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def load_metadata() -> tuple[dict, list[dict], dict[str, dict]]:
    meta = yaml.safe_load((DATASET / "metadata.yaml").read_text())
    categories = yaml.safe_load((DATASET / "metadata" / "categories.yaml").read_text())["categories"]
    if len(categories) != 28:
        raise SystemExit(f"expected 28 categories, found {len(categories)}")
    frames: dict[str, dict] = {}
    for category in categories:
        sidecar = yaml.safe_load((DATASET / category["metadata_file"]).read_text())
        rows = sidecar["motion_files"]
        if len(rows) != int(category["clips"]):
            raise SystemExit(f"{category['metadata_file']} count {len(rows)} != declared {category['clips']}")
        for row in rows:
            if row["motion_file"] in frames:
                raise SystemExit(f"duplicate category row {row['motion_file']}")
            frames[row["motion_file"]] = {
                "frames": int(row["frames"]),
                "terrain_id": int(row["terrain_id"]),
                "category_metadata": category["metadata_file"],
            }
    return meta, categories, frames


def assign_category(motion_file: str, directories: list[str]) -> str:
    hits = [directory for directory in directories if motion_file.startswith(directory + "/")]
    if len(hits) != 1:
        raise SystemExit(f"{motion_file} matched {hits}")
    return hits[0]


def select_fixed(ids_by_category: dict[str, list[int]], order: list[str]) -> list[int]:
    """Up to two motion ids per category, Random(42), categories.yaml order.

    Candidates inside a category are sorted by motion id. random.sample draws
    ``min(2, n)`` of them. Classes with one clip contribute that clip and still
    consume the generator. The stored order is category order, then motion id.
    """
    rng = random.Random(SEED)
    chosen: list[int] = []
    for directory in order:
        candidates = sorted(ids_by_category[directory])
        pick = rng.sample(candidates, min(PER_CLASS, len(candidates)))
        chosen.extend(sorted(pick))
    return chosen


def robust_progress(reached: bool, xy: float, z: float, max_xy: float, is_get_up: bool) -> tuple[bool, bool]:
    """Boolean form of eval_tracker.py lines 150-162 for mode robust.

    Returns (survive, success). Strict success adds ``maxdev < 0.35`` and is
    not decided here because this check has no link-deviation input.
    """
    z_ok = abs(z) < 0.1
    progress = (xy < 0.5) and ((not is_get_up) or z_ok)
    progress = progress and (max_xy < 1.0)
    survive = reached
    return survive, survive and progress


def paper_progress(reached: bool, xy: float, z: float, is_get_up: bool, get_up_xy: bool) -> tuple[bool, bool]:
    """Boolean form of the paper branch. max_xy is not applied."""
    z_ok = abs(z) < 0.1
    if get_up_xy:
        progress = (xy < 0.5) and ((not is_get_up) or z_ok)
    else:
        progress = z_ok if is_get_up else (xy < 0.5)
    return reached, reached and progress


def predicate_cases() -> list[dict]:
    cases = []

    def add(name: str, got: tuple[bool, bool], expect: tuple[bool, bool]) -> None:
        cases.append({"name": name, "got": list(got), "expect": list(expect), "ok": got == expect})

    add("robust_end_inside", robust_progress(True, 0.49, 0.0, 0.99, False), (True, True))
    add("robust_xy_end_not_leq", robust_progress(True, 0.5, 0.0, 0.5, False), (True, False))
    add("robust_max_xy_not_leq", robust_progress(True, 0.49, 0.0, 1.0, False), (True, False))
    add("robust_not_reached", robust_progress(False, 0.1, 0.0, 0.1, False), (False, False))
    add("robust_get_up_needs_z", robust_progress(True, 0.4, 0.1, 0.4, True), (True, False))
    add("robust_get_up_ok", robust_progress(True, 0.4, 0.09, 0.4, True), (True, True))
    add("paper_get_up_z_only", paper_progress(True, 2.0, 0.09, True, False), (True, True))
    add("paper_get_up_xy_flag", paper_progress(True, 2.0, 0.09, True, True), (True, False))
    add("paper_other_ignores_z", paper_progress(True, 0.4, 5.0, False, False), (True, True))
    return cases


def read_success_source(text: str) -> dict:
    """Confirm the robust decision and the JSON fields against the current file."""
    required = [
        'parser.add_argument("--mode", default="robust", choices=("robust", "paper"))',
        'parser.add_argument("--episodes", type=int, default=8, help="cohort size: envs (episodes) per clip")',
        'parser.add_argument("--max-steps", type=int, default=1500',
        'parser.add_argument("--strict-eps", type=float, default=0.35)',
        'parser.add_argument("--xy-end", type=float, default=0.5',
        'parser.add_argument("--xy-max", type=float, default=1.0',
        'parser.add_argument("--z-end", type=float, default=0.1',
        'parser.add_argument("--noise", type=float, default=None',
        'parser.add_argument("--clip-regex", default=".*"',
        'device = "cuda:0"',
        'cfg.episode_length_s = 120.0',
        'start.mode = "start"',
        'noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)',
        'a = torch.clamp(a + noise * torch.randn_like(a), -20, 20)',
        'get_up = torch.tensor([f == "get_up" for f in families], device=device)',
        'selected = [k for k, n in enumerate(names) if re.search(args.clip_regex, n)]',
        "failed = env.reset_terminated[first_ids] | bad[first_ids]",
        'reached = (tm.get_term("dataset_exhausted")[first_ids] | tm.get_term("time_out")[first_ids]) & ~failed',
        "z_ok = pelvis_err[first_ids, 2].abs() < args.z_end",
        "progress = (xy[first_ids] < args.xy_end) & (get_up[clip].logical_not() | z_ok)",
        "if paper and not args.get_up_xy:",
        "progress = torch.where(get_up[clip], z_ok, xy[first_ids] < args.xy_end)",
        "if not paper:",
        "progress &= maxxy[first_ids] < args.xy_max",
        "succ.index_add_(0, clip, (reached & progress).float())",
        "strict.index_add_(0, clip, (reached & progress & (maxdev[first_ids] < args.strict_eps)).float())",
        "unfinished.index_add_(0, env_clip[active], torch.ones(int(active.sum()), device=device))",
        'overall = {key: sum(r[key] for r in valid) / len(valid) for key in ("survive", "success", "strict_success", "label_agreement")}',
        'json.dump(dict(checkpoint=args.checkpoint, task=args.task, mode=args.mode, overall=overall, families=summary, clips=rows, max_xy_episodes=',
    ]
    missing = [line for line in required if line not in text]
    paper_block = text.split("if paper:", 1)[1].split("env = load_env_cls", 1)[0]
    paper_does_not_edit_terminations = "termination" not in paper_block
    has_seed_flag = "--seed" in text
    runner = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/rl/acp/runner.py").read_text()
    marker = "def clip_family(group: str) -> str:\n"
    body = runner.split(marker, 1)[1].split("\n\ndef ", 1)[0]
    expected_body = (
        '    """Clip family of a dataset group ``<skill>__<source>`` (kimodo / numbered / new variants collapse into the skill: walk*, stairs*, box*, ladder*, vault*,\n'
        '    gap*, sparse*, ...); stones / beam / stakes / pallets are the "stepping" family."""\n'
        "    skill = group.split(\"__\")[0]\n"
        '    return next((f for f in CLIP_FAMILIES if skill.startswith(f)), "stepping")\n'
    )
    return {
        "missing_snippets": missing,
        "paper_branch_does_not_mention_termination": paper_does_not_edit_terminations,
        "has_seed_flag": has_seed_flag,
        "clip_family_source_matches": body == expected_body,
        "predicate_cases": predicate_cases(),
    }


def file_check(clips: list[dict], terrains: list[dict]) -> dict:
    missing = []
    for clip in clips:
        for key in ("motion_file", "contacts_file"):
            if not (DATASET / clip[key]).is_file():
                missing.append(clip[key])
    for terrain in terrains:
        for key in ("terrain_file", "terrain_geoms"):
            if not (DATASET / terrain[key]).is_file():
                missing.append(terrain[key])
    return {"checked": len(clips) * 2 + len(terrains) * 2, "missing": missing[:20], "missing_count": len(missing)}


def build() -> dict:
    meta, categories, frame_rows = load_metadata()
    motions = meta["motion_files"]
    terrains = meta["terrains"]
    if len(motions) != 863 or len(terrains) != 815:
        raise SystemExit(f"unexpected sizes motions={len(motions)} terrains={len(terrains)}")
    directories = sorted((row["directory"] for row in categories), key=len, reverse=True)
    order = [row["directory"] for row in categories]
    terrain_by_id = {}
    for index, terrain in enumerate(terrains):
        terrain_id = int(terrain["terrain_id"])
        if terrain_id in terrain_by_id:
            raise SystemExit(f"duplicate terrain_id {terrain_id}")
        terrain_by_id[terrain_id] = {
            "terrain_index": index,
            "terrain_file": terrain["terrain_file"],
            "terrain_geoms": terrain["terrain_geoms"],
        }
    category_meta = {row["directory"]: row for row in categories}
    ids_by_category: dict[str, list[int]] = {directory: [] for directory in order}
    clips = []
    for motion_id, motion in enumerate(motions):
        path = motion["motion_file"]
        directory = assign_category(path, directories)
        sidecar = frame_rows.get(path)
        if sidecar is None:
            raise SystemExit(f"{path} missing from category yaml")
        if int(motion["terrain_id"]) != sidecar["terrain_id"]:
            raise SystemExit(f"{path} terrain_id metadata {motion['terrain_id']} != category {sidecar['terrain_id']}")
        terrain_id = int(motion["terrain_id"])
        if terrain_id not in terrain_by_id:
            raise SystemExit(f"{path} terrain_id {terrain_id} has no terrain row")
        group = str(motion.get("group", ""))
        family = clip_family(group)
        name = Path(path).stem
        ids_by_category[directory].append(motion_id)
        clips.append(
            {
                "motion_id": motion_id,
                "motion_name": name,
                "motion_file": path,
                "contacts_file": str(Path(path).with_name(Path(path).stem + ".contacts.npz")),
                "terrain_id": terrain_id,
                "terrain_index": terrain_by_id[terrain_id]["terrain_index"],
                "terrain_file": terrain_by_id[terrain_id]["terrain_file"],
                "terrain_geoms": terrain_by_id[terrain_id]["terrain_geoms"],
                "frames": sidecar["frames"],
                "duration_s": (sidecar["frames"] - 1) / FRAMERATE_HZ,
                "group": group,
                "category_index": order.index(directory),
                "category_directory": directory,
                "category_metadata": sidecar["category_metadata"],
                "eval_family": family,
                "get_up_in_eval": family == "get_up",
                "classification": (
                    f"28 类来自 metadata/categories.yaml 的目录 {directory}；"
                    f"元数据 group={group}；"
                    f"eval_tracker 用 clip_family(group)={family}，"
                    "规则是 group 在首个 __ 之前的英文前缀，否则为 stepping"
                ),
            }
        )
    names = [clip["motion_name"] for clip in clips]
    if len(names) != len(set(names)):
        raise SystemExit("motion basenames are not unique; a regex cannot select one clip")
    chosen = select_fixed(ids_by_category, order)
    chosen_again = select_fixed(ids_by_category, order)
    if chosen != chosen_again:
        raise SystemExit("selection was not repeatable")
    chosen_set = set(chosen)
    if len(chosen) != len(chosen_set):
        raise SystemExit("duplicate fixed ids")
    for clip in clips:
        clip["in_fixed_set"] = clip["motion_id"] in chosen_set
    fixed_ids_eval_order = sorted(chosen)
    fixed_names = [clips[motion_id]["motion_name"] for motion_id in fixed_ids_eval_order]
    pattern = anchored_regex(fixed_names)
    match = regex_selects(pattern, names, set(fixed_names))
    if match["missing"] or match["extra"] or match["duplicate_hits"]:
        raise SystemExit(f"regex check failed: {match}")
    durations = [clip["duration_s"] for clip in clips]
    frames = [clip["frames"] for clip in clips]
    terrain_use = Counter(clip["terrain_id"] for clip in clips)
    family_counts = Counter(clip["eval_family"] for clip in clips)
    per_category = []
    for index, directory in enumerate(order):
        members = [clip for clip in clips if clip["category_directory"] == directory]
        groups = Counter(clip["group"] for clip in members)
        fixed_members = [clip for clip in members if clip["in_fixed_set"]]
        per_category.append(
            {
                "category_index": index,
                "directory": directory,
                "declared_clips": int(category_meta[directory]["clips"]),
                "clips": len(members),
                "frames": sum(clip["frames"] for clip in members),
                "duration_s": round(sum(clip["duration_s"] for clip in members), 4),
                "terrains": len({clip["terrain_id"] for clip in members}),
                "groups": dict(groups),
                "eval_families": dict(Counter(clip["eval_family"] for clip in members)),
                "fixed_motion_ids": [clip["motion_id"] for clip in fixed_members],
                "fixed_count": len(fixed_members),
            }
        )
    declared_sum = sum(int(row["clips"]) for row in categories)
    longest = max(clips, key=lambda clip: clip["frames"])
    control_steps = longest["frames"] - 1
    source = UPSTREAM_EVAL.read_text()
    success = read_success_source(source)
    files = file_check(clips, terrains)
    duration_sum = sum(durations)
    stats = {
        "motions": len(clips),
        "terrains": len(terrains),
        "categories": len(order),
        "category_declared_sum": declared_sum,
        "metadata_num_clips": int(meta["num_clips"]),
        "metadata_total_frames": int(meta["total_frames"]),
        "frames_sum": sum(frames),
        "duration_s_sum_frames_minus_one_over_50": round(duration_sum, 4),
        "metadata_total_duration_s": float(meta["total_duration_s"]),
        "duration_minus_metadata_s": round(duration_sum - float(meta["total_duration_s"]), 6),
        "duration_s_min": round(min(durations), 4),
        "duration_s_median": round(statistics.median(durations), 4),
        "duration_s_p90": round(percentile(durations, 90), 4),
        "duration_s_max": round(max(durations), 4),
        "longest_motion_id": longest["motion_id"],
        "longest_motion_name": longest["motion_name"],
        "longest_frames": longest["frames"],
        "longest_control_steps": control_steps,
        "default_max_steps": 1500,
        "prepared_max_steps": 2500,
        "default_max_steps_covers_longest": 1500 >= control_steps,
        "prepared_max_steps_covers_longest": 2500 >= control_steps,
        "unique_motion_names": len(set(names)),
        "groups": len({clip["group"] for clip in clips}),
        "eval_family_counts": dict(family_counts),
        "get_up_clips": sum(clip["get_up_in_eval"] for clip in clips),
        "terrains_used": len(terrain_use),
        "terrains_unused": len(terrain_by_id) - len(terrain_use),
        "terrains_shared": sum(count > 1 for count in terrain_use.values()),
        "max_motions_per_terrain": max(terrain_use.values()),
        "fixed_count": len(chosen),
        "fixed_categories": len({clips[motion_id]["category_directory"] for motion_id in chosen}),
        "fixed_per_category_min": min(row["fixed_count"] for row in per_category),
        "fixed_per_category_max": max(row["fixed_count"] for row in per_category),
        "python": sys.version.split()[0],
        "selection_seed": SEED,
        "selection_per_class": PER_CLASS,
    }
    conditions = conditions_block()
    gaps = gaps_block(stats)
    upstream_hash = sha256(UPSTREAM_EVAL)
    return {
        "clips": clips,
        "categories": per_category,
        "stats": stats,
        "fixed_motion_ids_category_order": chosen,
        "fixed_motion_ids_eval_order": fixed_ids_eval_order,
        "clip_regex": pattern,
        "match": match,
        "files": files,
        "success": success,
        "conditions": conditions,
        "gaps": gaps,
        "hashes": {
            "metadata_yaml": sha256(DATASET / "metadata.yaml"),
            "categories_yaml": sha256(DATASET / "metadata" / "categories.yaml"),
            "eval_tracker_py": upstream_hash,
        },
        "upstream_text": source,
    }


def conditions_block() -> dict:
    return {
        "id": "robust_seen_phase0",
        "applies_to": "fixed cohort and the full 863-clip run",
        "task": "Instinct-ACP-Track-G1-v1",
        "dataset": DATASET_REL,
        "scene": "ACP_DATASET points at the full package. eval_tracker builds the task config before applying --clip-regex, and _set_motion_terrain sets one tile per terrain row (815). The regex does not drop terrains.",
        "split": "The package has no train/val/test split. Every clip is a seen training clip. The fixed list is a frozen slice of that seen set, not a held-out test.",
        "cohort": {
            "episodes_per_clip": 8,
            "num_envs": 128,
            "clips_per_batch": 16,
            "only_first_completion": True,
            "idle_envs": "A partial last batch resets the spare envs on batch[0] and ignores them.",
            "weights": "During each reset, motion weight is 1 on the assigned clip and 0 elsewhere, then restored.",
        },
        "reset": {
            "start_phase": 0,
            "mechanism": "eval_tracker sets EpisodeStart.mode to start before the rollout. set_start_phase writes phase 0. reset_motion_start_phase returns before LegalStarts when mode is start, so phase-0 frames are not snapped.",
            "bins": "Return bins are not used.",
            "robot": "reset_robot_state_by_reference still runs. robust mode does not call disable_randomization.",
            "pose_noise": {"x": [-0.05, 0.05], "y": [-0.05, 0.05], "z": [-0.01, 0.01], "roll": [-0.1, 0.1], "pitch": [-0.1, 0.1], "yaw": [-0.2, 0.2]},
            "velocity_noise": {"x": [-0.5, 0.5], "y": [-0.5, 0.5], "z": [-0.2, 0.2], "roll": [-0.52, 0.52], "pitch": [-0.52, 0.52], "yaw": [-0.78, 0.78]},
            "joint_pos_noise": [-0.1, 0.1],
            "clamp_joint_pos_to_limits": True,
            "max_penetration_m": 0.01,
            "max_resample": 3,
            "lift_out_of_terrain": True,
            "episode_length_s": 120.0,
            "auto_reset": False,
        },
        "startup_randomization_kept": {
            "physics_material_friction": [0.3, 1.2],
            "restitution": "skipped; MuJoCo geoms have no restitution coefficient",
            "torso_added_mass_kg": [-2.0, 4.0],
            "leg_link_mass_scale": [0.85, 1.15],
            "torso_com_m": {"x": [-0.025, 0.025], "y": [-0.05, 0.05], "z": [-0.05, 0.05]},
            "joint_armature_scale": [0.9, 1.1],
            "pd_gain_scale": [0.9, 1.1],
            "joint_zero_bias_rad": [-0.01, 0.01],
            "ankle_zero_bias_rad": [-0.03, 0.03],
        },
        "reset_randomization_kept": {
            "odometry_xy_disk_m": 0.05,
            "odometry_z_m": 0.05,
            "odometry_delay_s": [0.05, 0.1],
            "action_delay_physics_steps": [0, 4],
            "action_delay_note": "0 to 20 ms at 200 Hz. robust mode does not set delay_max_lag to 0.",
        },
        "observation_noise_kept": {
            "policy_enable_corruption": True,
            "base_ang_vel": [-0.05, 0.05],
            "projected_gravity": [-0.0125, 0.0125],
            "joint_pos": [-0.01, 0.01],
            "joint_vel": [-1.5, 1.5],
            "tracker_height_scan": [-0.1, 0.1],
            "contact_targets": 0.1,
            "goal_command": [-0.2, 0.2],
            "planner_height_scan_z_std": 0.03,
            "critic_enable_corruption": False,
        },
        "action_noise": {
            "eval_std": 0.1,
            "clamp": [-20, 20],
            "where": "Added to the policy output inside eval_tracker, not via ACPRunner.action_noise_std.",
            "training_difference": "Training scales action_noise 0.1 by alpha_j / act_scale_j per joint. The evaluator adds isotropic 0.1 in network action units.",
        },
        "seed": {
            "selection": "random.Random(42) chooses the fixed clips",
            "evaluation": "scripts/p1eval_select.py --execute restarts with PYTHONHASHSEED=42, seeds random, numpy and torch.manual_seed(42), then sets cfg.seed=42 before the environment is built. The environment calls mjlab seed_rng, which seeds those generators again and Warp. Direct python -m eval_tracker does not.",
            "unchanged": "Noise ranges, action-noise std 0.1 and the robust success comparisons stay the upstream values.",
        },
        "terminations_kept": [
            "base_pos_too_far height |z-z_ref| > 0.25 m",
            "base_pg_too_far |R_zz-R_zz_ref| > 0.8",
            "base_xy_too_far horizontal pelvis > 0.5 m",
            "foot_pos_too_far foot 3-D > 0.5 m",
            "contact_violation torso force > 1 N while reference clearance > 5 cm",
            "illegal_reset_contact is time_out, threshold 500 N on non-foot non-hand bodies within 2 steps",
            "time_out at 120 s",
            "dataset_exhausted at the clip end",
        ],
    }


def gaps_block(stats: dict) -> list[dict]:
    return [
        {
            "item": "eval_seed_wrapper_only",
            "detail": "eval_tracker has no --seed and does not set cfg.seed. The wrapper pins 42 for PYTHONHASHSEED, random, NumPy, Torch and cfg.seed. seed_rng leaves torch deterministic algorithms off, and MuJoCo Warp is not fully deterministic. The upstream JSON still does not record the seed; the wrapper writes a .seed.json sidecar.",
        },
        {
            "item": "get_up_flag_inactive",
            "detail": f"clip_family maps every current group to stepping. get_up clips = {stats['get_up_clips']}. The extra |z| < 0.1 m rule never applies, including the 14 ground_recovery clips whose group is 起身与恢复.",
        },
        {
            "item": "family_is_not_the_28_classes",
            "detail": "The JSON families object will contain stepping only. scripts/p1eval_aggregate.py joins clip to motion_name and averages by category_directory. It does not relabel family.",
        },
        {
            "item": "paper_docstring_overclaims",
            "detail": "The module docstring says paper mode removes contact and horizontal terminations. The paper branch only calls disable_randomization, zeroes action delay, and clears velocity noise. Those terminations stay.",
        },
        {
            "item": "timeout_counts_as_survive",
            "detail": "reached is dataset_exhausted OR time_out, excluding reset_terminated and non-finite state. illegal_reset_contact is marked time_out, so an early illegal reset can count as survive and, if the pelvis is still within 0.5 m and the running max is within 1 m, as success.",
        },
        {
            "item": "default_max_steps_short",
            "detail": f"The default --max-steps 1500 is 30 s. The longest clip needs {stats['longest_control_steps']} control steps ({stats['duration_s_max']} s). The prepared command uses 2500. Unfinished cohort members enter the denominator and not the success numerator.",
        },
        {
            "item": "eval_action_noise_unscaled",
            "detail": "Robust eval adds N(0, 0.1) to the network action and clamps to [-20, 20]. Training uses the per-joint scaled std.",
        },
        {
            "item": "output_omits_thresholds_and_identity",
            "detail": "Per clip, survive, success, strict_success, label_agreement and episodes are enough for an equal-clip 28-class table, and max_xy_episodes can be joined by the same unique basename. final_xy_median and ended_by exist only on the collapsed family, so they cannot be split back into 28 classes. The JSON also omits seed, thresholds, terrain id and category. Peak GPU memory is printed only.",
        },
        {
            "item": "equal_clip_weight",
            "detail": "overall and family rates average clip rates, not episodes. On the full list, obstacle_crossing/obstacles (168) and vaulting (140) dominate. The fixed list gives each of the 28 classes one or two clips.",
        },
        {
            "item": "empty_quantile_risk",
            "detail": "Family max-xy quantiles run on finished episodes only. A family whose episodes are all unfinished would still be summarized and torch.quantile would see an empty tensor. With one family and a long enough max-steps this is latent, not exercised here.",
        },
        {
            "item": "device_hardcoded",
            "detail": "eval_tracker sets device cuda:0. This preparation did not launch it.",
        },
    ]


def write_report(payload: dict) -> str:
    stats = payload["stats"]
    lines = [
        "# Phase 1 已见评估清单（seed 42）",
        "",
        "这是训练集上的固定清单。数据包没有划分出留出测试集。固定集合从 863 条已见动作里，按 `metadata/categories.yaml` 的 28 个目录、每个目录最多 2 条抽出。选择器是 CPython `random.Random(42)`，类别顺序与该文件一致，类内候选按 `motion_id` 升序。`motion_id` 是 `metadata.yaml` 里 `motion_files` 的 0 起始下标，也是加载器的动作序号。",
        "",
        f"固定集合 {stats['fixed_count']} 条，覆盖 {stats['fixed_categories']} 类，每类 {stats['fixed_per_category_min']} 到 {stats['fixed_per_category_max']} 条。`motions/jumping/gaps` 只有 1 条，所以总数是 55 而不是 56。全量配对是 863 条动作对 815 块地形，见 `pairings_863.json`。",
        "",
        "## 重置与随机化",
        "",
        "固定集合和全量评估用同一套 robust 条件。评估脚本在构建完整场景之后才按片段名过滤，地形网格仍是 815 块。每条从相位 0 开始，不走 return bin，相位 0 也不做 LegalStarts 吸附。重置噪声、启动时的动力学随机化、里程计扰动、动作延迟和观测噪声都保留。动作噪声是网络输出上的 N(0, 0.1)，再截断到 [-20, 20]。每条 8 个环境各跑一次，只记每个环境的第一次结束。并行度 128，每批 16 条。",
        "",
        "名单和随机数都用 42，但是两条不同的路径。名单由 `random.Random(42)` 在准备阶段抽好。正式评估要走 `scripts/p1eval_select.py --execute`：进程以 `PYTHONHASHSEED=42` 启动，先给 `random`、NumPy 和 `torch.manual_seed` 播种，再把 `cfg.seed` 设为 42。环境构造时调用 `mjlab` 的 `seed_rng`，会再次播种这三处，并调用 `wp.rand_init`。直接运行 `python -m instinct_mj.scripts.acp.eval_tracker` 不会设置 `cfg.seed`。`seed_rng` 默认不打开确定性算法，MuJoCo Warp 本身也还不是完全确定的。上游 JSON 不写种子，包装器在 `--out` 旁边写 `.seed.json`。数值、终止项和这些局限写在 `conditions.json` 与 `reproducibility.json`。",
        "",
        "## robust 成功判定",
        "",
        "源码是 `InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py`。robust 下一次结束要同时满足：",
        "",
        "- 第一次结束来自 `dataset_exhausted` 或 `time_out`，且不是 `reset_terminated`，状态保持有限。这记为 survive。",
        "- 结束时骨盆水平误差 < 0.5 米。",
        "- 全程骨盆水平误差的最大值 < 1 米。",
        "- 仅当 `clip_family(group) == get_up` 时，还要求结束时骨盆高度误差绝对值 < 0.1 米。",
        "- strict 再要求九个接触连杆相对参考的最大高度偏差 < 0.35 米。",
        "",
        "比较都是严格小于。未在 `--max-steps` 内结束的成员计入分母，不计入成功。按片段等权平均，再对类内片段等权。",
        "",
        f"当前 107 个 group 全部落到 `stepping`，`get_up` 片段数是 {stats['get_up_clips']}。高度附加条件在这批数据上不会触发。`ground_recovery` 的 14 条组名是「起身与恢复」，评估器不会把它们当成 get_up。准备阶段没有改上游去补这个标签。",
        "",
        "paper 分支的文档写了会去掉接触和水平终止，代码只关闭随机化、动作延迟和速度噪声。本次命令不用 paper。",
        "",
        f"默认 `--max-steps` 1500 只有 30 秒。最长片段是 `{stats['longest_motion_name']}`，{stats['longest_frames']} 帧：按帧数/50 为 {stats['longest_frames'] / 50:.2f} 秒，按 (frames-1)/50 为 {stats['duration_s_max']} 秒、{stats['longest_control_steps']} 个控制间隔。准备好的命令使用 2500，两条口径都盖得住。",
        "",
        "## 可用输出与缺项",
        "",
        "每条动作的原生字段够做 28 类等权成功率。`clips[]` 里有 `clip`、`episodes`、`survive`、`success`、`strict_success`、`label_agreement`，另有可选的 `unfinished` 和 `max_xy_median`。`max_xy_episodes` 按动作名另存一份全程水平误差。863 个动作名和 863 个路径都互不重复，所以用 `clip` 对 `motion_name` 不会把同名片段并错。`scripts/p1eval_aggregate.py` 按 `category_directory` 汇总，并原样保留原生 `family`。",
        "",
        "不够拆回 28 类的是 `final_xy_median` 和 `ended_by`：它们只挂在 family 上，而这里的 family 全部是 stepping。原生 JSON 也没有种子、阈值、地形编号、类别，以及逐回合的成功位。打印里的终止原因占比和显存峰值不进 JSON。get_up 高度条件在本数据上为空。评估噪声不是训练时的逐关节缩放噪声。`time_out`（含 illegal reset）会计入 survive。",
        "",
        "## 全量统计",
        "",
        f"动作 {stats['motions']}，地形 {stats['terrains']}，类别 {stats['categories']}，group {stats['groups']}。帧数合计 {stats['frames_sum']}，与元数据一致。时长按 (frames-1)/50 合计 {stats['duration_s_sum_frames_minus_one_over_50']} 秒，元数据 {stats['metadata_total_duration_s']} 秒，差 {stats['duration_minus_metadata_s']} 秒。最短 {stats['duration_s_min']} 秒，中位 {stats['duration_s_median']} 秒，p90 {stats['duration_s_p90']} 秒，最长 {stats['duration_s_max']} 秒。被复用的地形 {stats['terrains_shared']} 块，单块最多 {stats['max_motions_per_terrain']} 条动作，未引用地形 {stats['terrains_unused']}。",
        "",
        "| 类 | 条数 | 帧 | 地形 | 固定 motion_id |",
        "|---|---:|---:|---:|---|",
    ]
    for row in payload["categories"]:
        ids = ", ".join(str(motion_id) for motion_id in row["fixed_motion_ids"])
        lines.append(f"| `{row['directory']}` | {row['clips']} | {row['frames']} | {row['terrains']} | {ids} |")
    lines.extend(
        [
            "",
            "## 固定 55 条",
            "",
            "下表顺序是评估器的顺序：`motion_id` 升序。分类依据见每行的目录和 group。评估器族全部是 stepping。重置与随机化都是上一节的 robust 条件。",
            "",
            "| motion_id | 动作名 | terrain_id | 目录 | group | 帧 |",
            "|---:|---|---:|---|---|---:|",
        ]
    )
    by_id = {clip["motion_id"]: clip for clip in payload["clips"]}
    for motion_id in payload["fixed_motion_ids_eval_order"]:
        clip = by_id[motion_id]
        lines.append(
            f"| {clip['motion_id']} | `{clip['motion_name']}` | {clip['terrain_id']} | `{clip['category_directory']}` | {clip['group']} | {clip['frames']} |"
        )
    lines.extend(
        [
            "",
            "## 命令",
            "",
            "在项目根目录执行 `source scripts/setup_project_env.sh` 后，设置 `ACP_DATASET` 为完整数据包，`HOME` 为 `tmp/home`，再运行下面的上游模块。不要把数据换成四地形或 E10 子集。`--execute` 才会真正评估；本清单阶段没有运行它。",
            "",
            "固定集合：",
            "",
            "```bash",
            shell_command('"$CKPT"', '"$OUT"', "fixed"),
            "```",
            "",
            "全量 863：",
            "",
            "```bash",
            shell_command('"$CKPT"', '"$OUT"', "full"),
            "```",
            "",
            "评估结束后按目录汇总，不改原生 JSON：",
            "",
            "```bash",
            'python scripts/p1eval_aggregate.py --eval "$OUT" --out "$OUT.by_category.json"',
            "```",
            "",
            "包装器只选择片段并传入 seed 42。`--execute` 才调用上游 `main`。默认只打印命令。成功判定的阈值仍是 robust 默认值。",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    payload = build()
    ok = (
        payload["files"]["missing_count"] == 0
        and payload["success"]["missing_snippets"] == []
        and payload["success"]["clip_family_source_matches"]
        and payload["success"]["paper_branch_does_not_mention_termination"]
        and not payload["success"]["has_seed_flag"]
        and all(case["ok"] for case in payload["success"]["predicate_cases"])
        and payload["stats"]["motions"] == 863
        and payload["stats"]["terrains"] == 815
        and payload["stats"]["categories"] == 28
        and payload["stats"]["fixed_count"] == 55
        and payload["stats"]["fixed_categories"] == 28
        and payload["stats"]["get_up_clips"] == 0
        and payload["stats"]["frames_sum"] == 400135
        and payload["match"]["extra"] == []
        and payload["match"]["missing"] == []
    )
    if not ok:
        raise SystemExit("static checks failed")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    clips = payload["clips"]
    fixed_rows = [clip for clip in clips if clip["in_fixed_set"]]
    fixed_rows.sort(key=lambda clip: clip["motion_id"])
    pairings = {
        "dataset": DATASET_REL,
        "motion_id_meaning": "0-based index in metadata.yaml motion_files",
        "count": len(clips),
        "join_key": "motion_name",
        "clips": clips,
    }
    fixed = {
        "seed": SEED,
        "eval_seed": "scripts/p1eval_select.py --execute passes 42 to PYTHONHASHSEED, random, numpy, torch.manual_seed and cfg.seed",
        "per_class": PER_CLASS,
        "python": payload["stats"]["python"],
        "algorithm": "random.Random(42).sample within each categories.yaml directory, candidates sorted by motion_id, then sort the draw",
        "count": len(fixed_rows),
        "categories": 28,
        "conditions_id": payload["conditions"]["id"],
        "clip_regex": payload["clip_regex"],
        "eval_order_motion_ids": payload["fixed_motion_ids_eval_order"],
        "category_order_motion_ids": payload["fixed_motion_ids_category_order"],
        "clips": [
            {
                "motion_id": clip["motion_id"],
                "motion_name": clip["motion_name"],
                "motion_file": clip["motion_file"],
                "terrain_id": clip["terrain_id"],
                "terrain_index": clip["terrain_index"],
                "terrain_file": clip["terrain_file"],
                "group": clip["group"],
                "category_index": clip["category_index"],
                "category_directory": clip["category_directory"],
                "frames": clip["frames"],
                "duration_s": clip["duration_s"],
                "eval_family": clip["eval_family"],
                "classification": clip["classification"],
                "conditions_id": "robust_seen_phase0",
            }
            for clip in fixed_rows
        ],
    }
    verify = {
        "ok": True,
        "cpu_only": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ran_eval": False,
        "upstream_modified": False,
        "files": payload["files"],
        "regex": payload["match"],
        "success_source": {
            "missing_snippets": payload["success"]["missing_snippets"],
            "paper_branch_does_not_mention_termination": payload["success"]["paper_branch_does_not_mention_termination"],
            "has_seed_flag": payload["success"]["has_seed_flag"],
            "clip_family_source_matches": payload["success"]["clip_family_source_matches"],
            "predicate_cases": payload["success"]["predicate_cases"],
        },
        "hashes": payload["hashes"],
        "stats_check": {
            "motions": payload["stats"]["motions"],
            "terrains": payload["stats"]["terrains"],
            "categories": payload["stats"]["categories"],
            "fixed_count": payload["stats"]["fixed_count"],
            "get_up_clips": payload["stats"]["get_up_clips"],
            "frames_sum": payload["stats"]["frames_sum"],
            "longest_control_steps": payload["stats"]["longest_control_steps"],
        },
    }
    commands = """#!/bin/bash
# Print the prepared robust commands. Does not export HOME and does not evaluate.
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
CKPT_ARG="${CKPT:-/PATH/TO/model.pt}"
echo "fixed"
python scripts/p1eval_select.py --cohort fixed --checkpoint "$CKPT_ARG" --out "${OUT_FIXED:-/PATH/TO/robust_fixed_seed42.json}"
echo "full"
python scripts/p1eval_select.py --cohort full --checkpoint "$CKPT_ARG" --out "${OUT_FULL:-/PATH/TO/robust_full.json}"
echo "aggregate"
echo 'python scripts/p1eval_aggregate.py --eval "$OUT" --out "$OUT.by_category.json"'
"""
    (EVAL_DIR / "pairings_863.json").write_text(json.dumps(pairings, ensure_ascii=False, indent=1) + "\n")
    (EVAL_DIR / "fixed_seed42.json").write_text(json.dumps(fixed, ensure_ascii=False, indent=1) + "\n")
    (EVAL_DIR / "fixed_clip_regex.txt").write_text(payload["clip_regex"] + "\n")
    (EVAL_DIR / "stats.json").write_text(json.dumps({"stats": payload["stats"], "categories": payload["categories"]}, ensure_ascii=False, indent=1) + "\n")
    (EVAL_DIR / "conditions.json").write_text(json.dumps(payload["conditions"], ensure_ascii=False, indent=1) + "\n")
    (EVAL_DIR / "success_definition.json").write_text(
        json.dumps(
            {
                "source": str(UPSTREAM_EVAL.relative_to(PROJECT_ROOT)),
                "sha256": payload["hashes"]["eval_tracker_py"],
                "mode": "robust",
                "survive": "first completion is dataset_exhausted or time_out, and not reset_terminated, and the state stayed finite",
                "success": "survive and final horizontal pelvis error < 0.5 m and max horizontal pelvis error < 1.0 m and, only if eval family is get_up, final absolute height error < 0.1 m",
                "strict_success": "success and max height deviation of the nine contact links < 0.35 m",
                "aggregation": "unweighted mean of per-clip rates; unfinished episodes are in the denominator",
                "output_keys": ["checkpoint", "task", "mode", "overall", "families", "clips", "max_xy_episodes"],
                "clip_fields": [
                    "clip",
                    "family",
                    "episodes",
                    "unfinished",
                    "survive",
                    "success",
                    "strict_success",
                    "max_xy_median",
                    "label_agreement",
                    "onset_err_median",
                    "onset_err_p90",
                    "onsets",
                ],
                "family_fields": [
                    "survive",
                    "success",
                    "strict_success",
                    "label_agreement",
                    "clips",
                    "max_xy_median_p90_p99",
                    "episodes",
                    "onset_err_median_p90",
                    "final_xy_median",
                    "ended_by",
                ],
                "source_check": verify["success_source"],
                "gaps": payload["gaps"],
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    (EVAL_DIR / "static_verify.json").write_text(json.dumps(verify, ensure_ascii=False, indent=1) + "\n")
    (EVAL_DIR / "report.md").write_text(write_report(payload))
    (EVAL_DIR / "commands.sh").write_text(commands)
    os.chmod(EVAL_DIR / "commands.sh", 0o755)
    print(json.dumps(verify["stats_check"], ensure_ascii=False))
    print("wrote", EVAL_DIR)


if __name__ == "__main__":
    main()
