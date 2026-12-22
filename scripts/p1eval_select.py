"""Print or launch the upstream robust evaluator on a prepared cohort.

The default action prints a command. ``--execute`` calls upstream
``eval_tracker.main`` after the seed wrap and does not edit that module.
Clip choice is only ``--clip-regex``; the dataset path stays the full
863-motion package, so the scene is still the full terrain set.
``P1CAPTURE=1`` optionally installs an in-memory passive reader; the default
leaves capture off.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from p1eval_common import EVAL_DIR, PROJECT_ROOT, ROBUST_ARGV, TASK, anchored_regex, regex_selects, shell_command
from p1eval_seed import EVAL_SEED, ensure_hash_seed, host_seed, install_env_seed, limitations, seed_sidecar

FIXED_JSON = EVAL_DIR / "fixed_seed42.json"
PAIRINGS_JSON = EVAL_DIR / "pairings_863.json"


def _load_names() -> tuple[list[str], list[str], str]:
    fixed = json.loads(FIXED_JSON.read_text())
    pairings = json.loads(PAIRINGS_JSON.read_text())
    fixed_names = [row["motion_name"] for row in fixed["clips"]]
    all_names = [row["motion_name"] for row in pairings["clips"]]
    stored = fixed["clip_regex"]
    rebuilt = anchored_regex(fixed_names)
    if stored != rebuilt:
        raise SystemExit("fixed_seed42.json clip_regex does not match the clip names")
    return fixed_names, all_names, stored


def check() -> dict:
    fixed_names, all_names, pattern = _load_names()
    report = regex_selects(pattern, all_names, set(fixed_names))
    import re

    dotted = next(name for name in fixed_names if "." in name)
    mutated = dotted.replace(".", "x", 1)
    unescaped = "^(?:" + "|".join(fixed_names) + ")$"
    report["dot_literal"] = {
        "name": dotted,
        "self_matches": bool(re.search(pattern, dotted)),
        "mutated_matches_fixed_regex": bool(re.search(pattern, mutated)),
        "unescaped_dot_would_match_mutated": bool(re.search(unescaped, mutated)),
    }
    dots = report["dot_literal"]
    lookalike_ok = dots["self_matches"] and not dots["mutated_matches_fixed_regex"] and dots["unescaped_dot_would_match_mutated"]
    report["ok"] = (
        report["missing"] == []
        and report["extra"] == []
        and report["duplicate_hits"] == 0
        and report["matched"] == len(fixed_names)
        and lookalike_ok
    )
    return report


def command_for(cohort: str) -> str:
    _load_names()
    if cohort not in ("fixed", "full"):
        raise SystemExit(f"unknown cohort {cohort}")
    return shell_command('"$CKPT"', '"$OUT"', cohort)


def execute(cohort: str, checkpoint: Path, out: Path) -> None:
    """Call upstream main() in this process after seeding. The module file is not edited."""
    ensure_hash_seed(EVAL_SEED)
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if cohort not in ("fixed", "full"):
        raise SystemExit(f"unknown cohort {cohort}")
    _, _, pattern = _load_names()
    dataset = str(PROJECT_ROOT / "datasets" / "raw" / "unitree_g1_parkour_94201b8e")
    os.environ["ACP_DATASET"] = dataset
    os.environ["HOME"] = str(PROJECT_ROOT / "tmp" / "home")
    os.chdir(PROJECT_ROOT)
    argv = [
        "eval_tracker.py",
        str(checkpoint),
        "--task",
        TASK,
        *ROBUST_ARGV,
        "--out",
        str(out),
    ]
    if cohort == "fixed":
        argv.extend(["--clip-regex", pattern])
    record = {
        "seed": EVAL_SEED,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "cohort": cohort,
        "dataset": dataset,
        "checkpoint": str(checkpoint),
        "out": str(out),
        "argv_tail": argv[1:],
        "success_rule": "upstream eval_tracker robust defaults; wrapper does not change thresholds",
        "limitations": limitations(),
        "status": "starting",
    }
    sidecar = seed_sidecar(out)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    seeded = host_seed(EVAL_SEED, allow_cuda=True)
    record["host_seed"] = seeded
    import instinct_mj.scripts.acp.eval_tracker as eval_tracker

    observed: dict = {}
    install_env_seed(eval_tracker, EVAL_SEED, observed)
    sys.argv = argv
    if os.environ.get("P1CAPTURE") == "1":
        from p1capture_hook import install_from_eval

        install_from_eval(eval_tracker, cohort=cohort, checkpoint=checkpoint, out=out)
    try:
        eval_tracker.main()
    except BaseException as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["observed"] = observed
        sidecar.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
        raise
    record["status"] = "returned"
    record["observed"] = observed
    sidecar.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a prepared seen-eval cohort and call upstream eval_tracker.")
    parser.add_argument("--cohort", choices=("fixed", "full"), default="fixed")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--execute", action="store_true", help="replace this process with upstream eval_tracker")
    args = parser.parse_args()
    if args.check:
        report = check()
        json.dump(report, sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
        raise SystemExit(0 if report["ok"] else 1)
    if args.execute:
        if not args.checkpoint or not args.out:
            raise SystemExit("--execute needs --checkpoint and --out")
        execute(args.cohort, Path(args.checkpoint), Path(args.out))
    text = command_for(args.cohort)
    if args.checkpoint:
        text = text.replace('"$CKPT"', __import__("shlex").quote(args.checkpoint))
    if args.out:
        text = text.replace('"$OUT"', __import__("shlex").quote(args.out))
    print(text)


if __name__ == "__main__":
    main()
