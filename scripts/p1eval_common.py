"""Shared paths and clip selection for the Phase 1 seen-eval manifest.

This module only builds names, regexes and command lines. It does not load
the simulator, import the tracker, or start an evaluation.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

PROJECT_ROOT = Path("/root/gpufree-data/ACP")
DATASET_REL = "datasets/raw/unitree_g1_parkour_94201b8e"
EVAL_DIR = PROJECT_ROOT / "artifacts" / "phase1" / "eval"
UPSTREAM_EVAL = PROJECT_ROOT / "InstinctMJ" / "src" / "instinct_mj" / "scripts" / "acp" / "eval_tracker.py"
TASK = "Instinct-ACP-Track-G1-v1"

# Defaults copied from eval_tracker.main. Passing them does not change the
# upstream robust decision; it only makes the later command self-describing.
ROBUST_ARGV = (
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
)


def anchored_regex(names: list[str]) -> str:
    """Match those clip stems and nothing else.

    eval_tracker uses re.search on the basename. Stems contain dots, so the
    pattern is escaped and anchored.
    """
    if not names:
        raise ValueError("refusing an empty clip regex")
    return "^(?:" + "|".join(re.escape(name) for name in names) + ")$"


def shell_command(checkpoint_shell: str, out_shell: str, regex: str | None) -> str:
    """One copy-pasteable upstream invocation. The dataset path is the full package."""
    parts = [
        "python",
        "-m",
        "instinct_mj.scripts.acp.eval_tracker",
        checkpoint_shell,
        "--task",
        TASK,
        *ROBUST_ARGV,
    ]
    if regex is not None:
        parts.extend(["--clip-regex", shlex.quote(regex)])
    parts.extend(["--out", out_shell])
    prefix = (
        "cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh && "
        'export ACP_DATASET="$PROJECT_ROOT/datasets/raw/unitree_g1_parkour_94201b8e" && '
        'export HOME="$PROJECT_ROOT/tmp/home" && '
    )
    return prefix + " ".join(parts)


def regex_selects(pattern: str, names: list[str], wanted: set[str]) -> dict:
    """Return match counts. ``wanted`` is the set that must match exclusively."""
    compiled = re.compile(pattern)
    matched = [name for name in names if compiled.search(name)]
    matched_set = set(matched)
    return {
        "matched": len(matched),
        "unique_matched": len(matched_set),
        "missing": sorted(wanted - matched_set),
        "extra": sorted(matched_set - wanted),
        "duplicate_hits": len(matched) - len(matched_set),
    }
