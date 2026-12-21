"""Join an upstream eval JSON onto the 28 directory categories.

Grouping uses ``category_directory`` from the pairing list. The native
``family`` field is copied through and is not relabelled, so a collapsed
``stepping`` family stays visible. Clip identity is the motion basename.
Duplicate basenames are refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RATE_KEYS = ("survive", "success", "strict_success", "label_agreement")
# Present on each upstream clip row and sufficient for equal-clip category rates.
SUFFICIENT_CLIP_FIELDS = ("clip", "episodes", *RATE_KEYS)
# Useful, but the category table does not require them.
OPTIONAL_CLIP_FIELDS = ("family", "unfinished", "strict_success", "max_xy_median", "onset_err_median", "onset_err_p90", "onsets")
# Family-level or absent. They cannot be rebuilt per directory from --out.
ABSENT_FOR_CATEGORY = (
    "final_xy_median",
    "ended_by",
    "per_episode_success_bit",
    "terrain_id",
    "category",
    "seed",
    "thresholds",
)


def index_pairings(pairings: dict) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for row in pairings["clips"]:
        name = row["motion_name"]
        if name in index:
            raise SystemExit(f"duplicate motion_name {name}")
        index[name] = row
    files = [row["motion_file"] for row in pairings["clips"]]
    if len(files) != len(set(files)):
        raise SystemExit("duplicate motion_file")
    return index


def name_identity(pairings: dict) -> dict:
    names = [row["motion_name"] for row in pairings["clips"]]
    files = [row["motion_file"] for row in pairings["clips"]]
    families = Counter(row["eval_family"] for row in pairings["clips"])
    return {
        "clips": len(names),
        "unique_motion_name": len(set(names)) == len(names),
        "unique_motion_file": len(set(files)) == len(files),
        "eval_family_counts": dict(families),
        "clip_family_all_stepping": families == Counter({"stepping": len(names)}),
        "join_key": "upstream clip field equals motion_name, the basename without extension",
    }


def aggregate(eval_doc: dict, pairings: dict) -> dict:
    index = index_pairings(pairings)
    rows = eval_doc.get("clips", [])
    seen = []
    missing = []
    buckets: dict[str, list[dict]] = defaultdict(list)
    native_families: list[str] = []
    for row in rows:
        name = row["clip"]
        seen.append(name)
        meta = index.get(name)
        if meta is None:
            missing.append(name)
            continue
        native_families.append(row.get("family", ""))
        buckets[meta["category_directory"]].append({"row": row, "meta": meta})
    if len(seen) != len(set(seen)):
        dupes = sorted(name for name, count in Counter(seen).items() if count > 1)
        raise SystemExit(f"eval JSON repeats clip names: {dupes}")
    if missing:
        raise SystemExit(f"eval clips with no single pairing: {missing}")
    categories = []
    for directory, members in sorted(buckets.items()):
        summary = {
            "category_directory": directory,
            "clips": len(members),
            "episodes": sum(int(item["row"]["episodes"]) for item in members),
            "native_families": dict(Counter(item["row"].get("family", "") for item in members)),
        }
        for key in RATE_KEYS:
            summary[key] = sum(float(item["row"][key]) for item in members) / len(members)
        if all("unfinished" in item["row"] for item in members):
            summary["unfinished"] = sum(int(item["row"]["unfinished"]) for item in members)
        categories.append(summary)
    return {
        "join_key": "clip == motion_name",
        "weight": "equal per clip inside each directory",
        "clip_family_degeneration_preserved": set(native_families) <= {"stepping"} and len(native_families) == len(rows),
        "native_family_counts": dict(Counter(native_families)),
        "categories": categories,
        "sufficient_clip_fields": list(SUFFICIENT_CLIP_FIELDS),
        "optional_clip_fields": list(OPTIONAL_CLIP_FIELDS),
        "absent_for_category": list(ABSENT_FOR_CATEGORY),
        "max_xy_episodes_joinable": isinstance(eval_doc.get("max_xy_episodes"), dict),
    }


def self_check() -> dict:
    pairings = {
        "clips": [
            {"motion_name": "recover_a", "motion_file": "motions/ground_recovery/recover_a.npz", "category_directory": "motions/ground_recovery", "eval_family": "stepping", "group": "起身与恢复"},
            {"motion_name": "climb_b", "motion_file": "motions/climbing/climb_b.npz", "category_directory": "motions/climbing", "eval_family": "stepping", "group": "攀爬"},
        ]
    }
    eval_doc = {
        "clips": [
            {"clip": "recover_a", "family": "stepping", "episodes": 8, "unfinished": 0, "survive": 1.0, "success": 0.5, "strict_success": 0.25, "label_agreement": 0.8},
            {"clip": "climb_b", "family": "stepping", "episodes": 8, "unfinished": 2, "survive": 0.0, "success": 0.0, "strict_success": 0.0, "label_agreement": 0.2},
        ],
        "families": {"stepping": {"clips": 2}},
        "max_xy_episodes": {"recover_a": [0.2], "climb_b": [1.2]},
    }
    result = aggregate(eval_doc, pairings)
    by_dir = {row["category_directory"]: row for row in result["categories"]}
    rates_ok = by_dir["motions/ground_recovery"]["success"] == 0.5 and by_dir["motions/climbing"]["success"] == 0.0
    family_ok = result["clip_family_degeneration_preserved"] and result["native_family_counts"] == {"stepping": 2}
    collided = False
    try:
        index_pairings(
            {
                "clips": [
                    {"motion_name": "same", "motion_file": "a/same.npz"},
                    {"motion_name": "same", "motion_file": "b/same.npz"},
                ]
            }
        )
    except SystemExit:
        collided = True
    return {
        "ok": rates_ok and family_ok and collided and result["max_xy_episodes_joinable"],
        "rates_ok": rates_ok,
        "family_kept": family_ok,
        "duplicate_basename_refused": collided,
        "categories": [row["category_directory"] for row in result["categories"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate eval_tracker JSON by the 28 dataset directories.")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--eval", default="")
    parser.add_argument("--pairings", default="/root/gpufree-data/ACP/artifacts/phase1/eval/pairings_863.json")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.self_check:
        pairings = json.loads(Path(args.pairings).read_text())
        identity = name_identity(pairings)
        fixture = self_check()
        payload = {"fixture": fixture, "pairings": identity, "ok": fixture["ok"] and identity["unique_motion_name"] and identity["clip_family_all_stepping"]}
        json.dump(payload, sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
        raise SystemExit(0 if payload["ok"] else 1)
    if not args.eval or not args.out:
        raise SystemExit("need --eval and --out, or --self-check")
    eval_doc = json.loads(Path(args.eval).read_text())
    pairings = json.loads(Path(args.pairings).read_text())
    payload = aggregate(eval_doc, pairings)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
