"""Print or launch the upstream robust evaluator on a prepared cohort.

The default action prints a command. ``--execute`` replaces this process with
``python -m instinct_mj.scripts.acp.eval_tracker`` and does not edit that
module. Clip choice is only ``--clip-regex``; the dataset path stays the full
863-motion package, so the scene is still the full terrain set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from p1eval_common import EVAL_DIR, PROJECT_ROOT, TASK, anchored_regex, regex_selects, shell_command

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
    _, _, pattern = _load_names()
    if cohort == "fixed":
        return shell_command('"$CKPT"', '"$OUT"', pattern)
    if cohort == "full":
        return shell_command('"$CKPT"', '"$OUT"', None)
    raise SystemExit(f"unknown cohort {cohort}")


def execute(cohort: str, checkpoint: Path, out: Path) -> None:
    """Replace this process with the unmodified upstream module."""
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    _, _, pattern = _load_names()
    argv = [
        sys.executable,
        "-m",
        "instinct_mj.scripts.acp.eval_tracker",
        str(checkpoint),
        "--task",
        TASK,
        "--mode",
        "robust",
        "--episodes",
        "8",
        "--num-envs",
        "128",
        "--max-steps",
        "2500",
        "--xy-end",
        "0.5",
        "--xy-max",
        "1.0",
        "--z-end",
        "0.1",
        "--strict-eps",
        "0.35",
        "--out",
        str(out),
    ]
    if cohort == "fixed":
        argv.extend(["--clip-regex", pattern])
    elif cohort != "full":
        raise SystemExit(f"unknown cohort {cohort}")
    env = os.environ.copy()
    dataset = str(PROJECT_ROOT / "datasets" / "raw" / "unitree_g1_parkour_94201b8e")
    env["ACP_DATASET"] = dataset
    env["HOME"] = str(PROJECT_ROOT / "tmp" / "home")
    os.chdir(PROJECT_ROOT)
    os.execvpe(sys.executable, argv, env)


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
