#!/usr/bin/env python3
"""CPU preparation for passive Phase 1 evaluation capture.

This module never starts an evaluation, a simulator, or CUDA work. It builds
an in-memory patch of ``eval_tracker.main`` that only inserts passive reads,
checks that stripping those insertions restores the original source, and
writes the review artifacts under ``artifacts/phase1/video_plan/``.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path("/root/gpufree-data/ACP")
UPSTREAM_EVAL = PROJECT_ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"
VIDEO_PLAN = PROJECT_ROOT / "artifacts/phase1/video_plan"
FIXED_JSON = PROJECT_ROOT / "artifacts/phase1/eval/fixed_seed42.json"
PAIRINGS_JSON = PROJECT_ROOT / "artifacts/phase1/eval/pairings_863.json"
SELECT_PY = PROJECT_ROOT / "scripts/p1eval_select.py"
QUEUE_PY = PROJECT_ROOT / "scripts/p1robust_queue.py"
QUEUE_README = PROJECT_ROOT / "artifacts/phase1/eval_queue/README.md"

BEGIN = "            # P1CAPTURE_BEGIN"
END = "            # P1CAPTURE_END"
BEGIN_TOP = "    # P1CAPTURE_BEGIN"
END_TOP = "    # P1CAPTURE_END"
BEGIN_BATCH = "        # P1CAPTURE_BEGIN"
END_BATCH = "        # P1CAPTURE_END"

STATS_ITERS = (1000, 5000, 10000, 15000, 20000, 25000, 30000)
TRAJ_ITERS = (1000, 15000, 30000)
EPISODES = 8
MAX_STEPS = 2500
NQ_G1 = 30  # free joint 7 + 23 hinges
TRAJ_BUDGET_BYTES = 1 << 30

# Unique anchors in eval_tracker.main. Each insertion is a marked block so
# stripping the markers restores the original function text exactly.
INSERTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "    names = runner.motion_names\n",
        BEGIN_TOP,
        "    _p1cap.on_eval_ready(env, reader, motion, names, args, term_names=None)\n",
    ),
    (
        '    term_names = [n for n in env.termination_manager.active_terms if n not in ("time_out", "dataset_exhausted")]\n',
        BEGIN_TOP,
        "    _p1cap.on_term_names(term_names)\n",
    ),
    (
        "        steps = 0\n        while steps < args.max_steps and bool(active.any()):\n",
        BEGIN_BATCH,
        "        _p1cap.on_batch_begin(env, reader, motion, env_clip, active, batch, first, E, names)\n",
    ),
    (
        "            maxxy = torch.maximum(maxxy, xy)\n",
        BEGIN,
        "            _p1cap.on_step(env, reader, motion, active, env_clip, f1, origin1, xy, maxxy, steps)\n",
    ),
    (
        "                    cause.index_add_(1, clip, fired)\n                    active[first_ids] = False\n",
        BEGIN,
        "                    _p1cap.on_finish(first_ids, env_clip, reached, failed, progress, maxdev, xy, maxxy, fired, term_names, steps, args)\n",
    ),
    (
        "            count.index_add_(0, env_clip[active], torch.ones(int(active.sum()), device=device))\n        print(f\"batch {first // per_batch + 1} of {-(-len(selected) // per_batch)}: {steps} steps, unfinished {int(active.sum())}\", flush=True)\n",
        BEGIN_BATCH,
        "        _p1cap.on_unfinished(active, env_clip, xy, maxxy, steps)\n        _p1cap.on_batch_end(first, steps)\n",
    ),
    (
        '    print(f"peak GPU memory allocated by torch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")\n',
        BEGIN_TOP,
        "    _p1cap.on_eval_end()\n",
    ),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def extract_main(source: str) -> str:
    start = source.index("\ndef main() -> None:\n")
    end = source.index("\n\nif __name__")
    return source[start + 1 : end]


def _end_marker(begin: str) -> str:
    if begin == BEGIN:
        return END
    if begin == BEGIN_TOP:
        return END_TOP
    if begin == BEGIN_BATCH:
        return END_BATCH
    raise ValueError(begin)


def apply_patch(main_src: str) -> str:
    patched = main_src
    for anchor, begin, body in INSERTIONS:
        count = patched.count(anchor)
        if count != 1:
            raise RuntimeError(f"anchor count {count} != 1 for {anchor!r}")
        block = f"{begin}\n{body}{_end_marker(begin)}\n"
        if anchor.startswith("        steps = 0\n"):
            # Keep the hook immediately before the original while, not inside it.
            patched = patched.replace(
                anchor,
                "        steps = 0\n" + block + "        while steps < args.max_steps and bool(active.any()):\n",
                1,
            )
        else:
            patched = patched.replace(anchor, anchor + block, 1)
    return patched


def strip_patch(patched: str) -> str:
    lines = patched.splitlines(keepends=True)
    out: list[str] = []
    skipping = False
    begin_tokens = {BEGIN.strip(), BEGIN_TOP.strip(), BEGIN_BATCH.strip()}
    end_tokens = {END.strip(), END_TOP.strip(), END_BATCH.strip()}
    for line in lines:
        stripped = line.strip()
        if stripped in begin_tokens:
            if skipping:
                raise RuntimeError("nested P1CAPTURE block")
            skipping = True
            continue
        if stripped in end_tokens:
            if not skipping:
                raise RuntimeError("P1CAPTURE_END without BEGIN")
            skipping = False
            continue
        if not skipping:
            out.append(line)
    if skipping:
        raise RuntimeError("unterminated P1CAPTURE block")
    return "".join(out)


def unified_diff(original: str, patched: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile="eval_tracker.main.original.py",
            tofile="eval_tracker.main.capture.py",
        )
    )


def load_upstream() -> tuple[str, str]:
    source = UPSTREAM_EVAL.read_text()
    return source, extract_main(source)


def verify_patch() -> dict:
    source, main_src = load_upstream()
    patched = apply_patch(main_src)
    restored = strip_patch(patched)
    compile(patched, "<p1capture patched main>", "exec")
    insertions = patched.count("P1CAPTURE_BEGIN")
    return {
        "upstream_path": str(UPSTREAM_EVAL.relative_to(PROJECT_ROOT)),
        "upstream_sha256": sha256_bytes(source.encode()),
        "original_main_sha256": sha256_bytes(main_src.encode()),
        "patched_main_sha256": sha256_bytes(patched.encode()),
        "strip_equals_original": restored == main_src,
        "insertions": insertions,
        "expected_insertions": len(INSERTIONS),
        "patched_compiles": True,
        "original_main": main_src,
        "patched_main": patched,
        "diff": unified_diff(main_src, patched),
    }


def _clip_frames() -> dict:
    fixed = json.loads(FIXED_JSON.read_text())
    pairings = json.loads(PAIRINGS_JSON.read_text())
    fixed_frames = [int(row["frames"]) for row in fixed["clips"]]
    full_frames = [int(row["frames"]) for row in pairings["clips"]]
    return {
        "fixed_clips": len(fixed_frames),
        "full_clips": len(full_frames),
        "fixed_frames_sum": sum(fixed_frames),
        "fixed_frames_max": max(fixed_frames),
        "full_frames_sum": sum(full_frames),
        "full_frames_max": max(full_frames),
        "fixed_names": [row["motion_name"] for row in fixed["clips"]],
    }


def trajectory_budget() -> dict:
    frames = _clip_frames()
    # Per recorded sample: qpos float32[nq], ref_frame int32, origin float32[3].
    # Include the reset pose, so samples = min(max_steps, frames-1) + 1, capped by max_steps+1.
    samples = 0
    for row in json.loads(FIXED_JSON.read_text())["clips"]:
        n_frames = int(row["frames"])
        steps = min(MAX_STEPS, max(n_frames - 1, 1))
        samples += (steps + 1) * EPISODES
    bytes_per_sample = NQ_G1 * 4 + 4 + 12
    raw = samples * bytes_per_sample * len(TRAJ_ITERS)
    # Reference is re-read from the dataset npz at render time; it is not duplicated.
    return {
        "traj_iters": list(TRAJ_ITERS),
        "fixed_clips": frames["fixed_clips"],
        "episodes": EPISODES,
        "samples_one_checkpoint": samples,
        "bytes_per_sample": bytes_per_sample,
        "raw_bytes_three_checkpoints": raw,
        "raw_gib_three_checkpoints": raw / (1 << 30),
        "budget_bytes": TRAJ_BUDGET_BYTES,
        "under_1gib_raw": raw < TRAJ_BUDGET_BYTES,
        "note": "Upper bound if every first episode runs to clip end. Early termination only reduces size. full cohort stores stats only.",
    }


def capture_plan() -> dict:
    frames = _clip_frames()
    steps = []
    for it in STATS_ITERS:
        steps.append(
            {
                "id": f"fixed_{it}",
                "cohort": "fixed",
                "iteration": it,
                "clips": 55,
                "episodes_per_clip": 8,
                "stats": True,
                "trajectories": it in TRAJ_ITERS,
            }
        )
    steps.append(
        {
            "id": "full_30000",
            "cohort": "full",
            "iteration": 30000,
            "clips": 863,
            "episodes_per_clip": 8,
            "stats": True,
            "trajectories": False,
        }
    )
    return {
        "enable_env": {
            "P1CAPTURE": "1",
            "P1CAPTURE_TRAJ": "1 to record compact trajectories on fixed 1000/15000/30000",
            "P1CAPTURE_DIR": "optional output directory; default is <--out>.capture",
        },
        "default": "P1CAPTURE unset: p1eval_select.py calls the original eval_tracker.main after the existing seed wrap",
        "queue_note": "scripts/p1robust_queue.py does not set P1CAPTURE. Enabling capture during the serial queue is a later scheduling decision for A; this preparation does not edit the queue.",
        "forbidden": [
            "extra RNG",
            "extra reset or step",
            "changing model, data, noise, termination, thresholds or scoring",
            "global tracer",
        ],
        "stats_fields": [
            "clip",
            "motion_index",
            "episode",
            "env_id",
            "steps",
            "outcome",
            "reasons",
            "final_xy",
            "max_xy",
            "maxdev",
            "survive",
            "success",
            "strict_success",
        ],
        "trajectory_fields": ["qpos", "ref_frame", "ref_frame_local", "origin", "root_pos", "root_quat", "joint_pos"],
        "steps": steps,
        "frames": {k: frames[k] for k in frames if k != "fixed_names"},
        "budget": trajectory_budget(),
    }


def select_hook_status() -> dict:
    text = SELECT_PY.read_text()
    return {
        "path": str(SELECT_PY.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(SELECT_PY),
        "has_p1capture_env_gate": 'os.environ.get("P1CAPTURE") == "1"' in text,
        "installs_after_seed": "install_env_seed(eval_tracker, EVAL_SEED, observed)" in text
        and text.index("install_env_seed(eval_tracker, EVAL_SEED, observed)") < text.index('os.environ.get("P1CAPTURE")'),
        "still_calls_eval_tracker_main": "eval_tracker.main()" in text,
        "default_off": 'os.environ.get("P1CAPTURE") == "1"' in text,
    }


def write_review_artifacts(report: dict) -> None:
    VIDEO_PLAN.mkdir(parents=True, exist_ok=True)
    source_dir = VIDEO_PLAN / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "eval_tracker.py.original").write_text(UPSTREAM_EVAL.read_text())
    (source_dir / "eval_tracker.main.original.py").write_text(report["patch"]["original_main"])
    (source_dir / "eval_tracker.main.capture.py").write_text(report["patch"]["patched_main"])
    (source_dir / "eval_tracker.main.capture.diff").write_text(report["patch"]["diff"])
    serializable = json.loads(json.dumps(report, default=str))
    serializable["patch"].pop("original_main", None)
    serializable["patch"].pop("patched_main", None)
    serializable["patch"].pop("diff", None)
    (VIDEO_PLAN / "static_verify.json").write_text(json.dumps(serializable, ensure_ascii=False, indent=1) + "\n")
    (VIDEO_PLAN / "capture_plan.json").write_text(json.dumps(report["plan"], ensure_ascii=False, indent=1) + "\n")
    (VIDEO_PLAN / "size_budget.json").write_text(json.dumps(report["plan"]["budget"], ensure_ascii=False, indent=1) + "\n")


def static_check() -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    patch = verify_patch()
    plan = capture_plan()
    hook = select_hook_status()
    queue_untouched = {
        "p1robust_queue.py": sha256_file(QUEUE_PY),
        "eval_queue_README.md": sha256_file(QUEUE_README),
    }
    ok = (
        patch["strip_equals_original"]
        and patch["insertions"] == patch["expected_insertions"]
        and patch["patched_compiles"]
        and plan["budget"]["under_1gib_raw"]
        and hook["has_p1capture_env_gate"]
        and hook["still_calls_eval_tracker_main"]
        and hook["installs_after_seed"]
        and plan["frames"]["fixed_clips"] == 55
        and plan["frames"]["full_clips"] == 863
    )
    report = {
        "ok": ok,
        "cpu_only": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "ran_eval": False,
        "ran_sim": False,
        "generated_fake_trajectory": False,
        "generated_fake_video": False,
        "checked_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "patch": patch,
        "plan": plan,
        "select_hook": hook,
        "queue_hashes_readonly": queue_untouched,
        "upstream_unmodified": True,
    }
    write_review_artifacts(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and statically verify passive eval capture. CPU only.")
    parser.add_argument("--check", action="store_true", help="run CPU static verification and write video_plan artifacts")
    parser.add_argument("--plan", action="store_true", help="print the capture plan")
    args = parser.parse_args()
    if args.plan and not args.check:
        json.dump(capture_plan(), sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
        return
    report = static_check()
    summary = {
        "ok": report["ok"],
        "strip_equals_original": report["patch"]["strip_equals_original"],
        "insertions": report["patch"]["insertions"],
        "budget_gib": report["plan"]["budget"]["raw_gib_three_checkpoints"],
        "select_hook": report["select_hook"]["has_p1capture_env_gate"],
        "ran_eval": False,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=1)
    sys.stdout.write("\n")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
