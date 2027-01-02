#!/usr/bin/env python3
"""Phase 3B (I-R) isolated depth-only 12-clip F0 evaluator for the two D' arms.

Isolated derivative of ``artifacts/phase3a/scripts/run_phase3a_eval.py`` constrained to:
  * arms ``arm_dp42_d`` (``D'42-D``) and ``arm_dp43_d`` (``D'43-D``);
  * 2 midpoint ``eval_2000`` runs: ``robust es42``, ``num_envs=96``, ``12 x 8 = 96``
    episodes (identical CLI flags to archived ``B42-D`` / ``B43-D`` ``eval_2000``);
  * 10 formal ``eval_4000`` runs: ``robust es42/43/44``, ``physics_only_clean es42``,
    ``clean_f0 es42`` (``12 x 32 = 384`` episodes each);
  * strict model + sidecar SHA-256 lock via ``artifacts/phase3b/T3_eval/frozen_checkpoints_p3b.json``;
  * verification that ``eval_tracker.py`` merges ``aux_height_weight=1.0``, restores
    ``height_head`` + ``opt_wm`` cleanly, and executes ZERO ``height_head`` forward
    calls during rollout.

Strictly isolated under ``artifacts/phase3b/`` (never imports mutable state from
Phase 2B/3A, refuses any ``--out-dir`` outside a strict subdirectory of
``artifacts/phase3b/``, refuses leaf symlinks, and pins production ledger writes
to canonical ``artifacts/phase3b/budget_ledger.json``)."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
EVAL_TRACKER = ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"
UPSTREAM_SHA256 = "9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e"
INSTINCTMJ_COMMIT = "bfe11a7e8c6200d67b936192b1fa52320a105326"
MJLAB_COMMIT = "ffdc192d23aea45b60a5193e6dd0dad89f280f95"
INSTINCTMJ_COMMIT_PREFIX = "bfe11a7"
MJLAB_COMMIT_PREFIX = "ffdc192"
INSTINCTMJ_ALLOWED_DIRTY = {
    "src/instinct_mj/rl/acp/config.py",
    "src/instinct_mj/rl/acp/runner.py",
}
INSTINCTMJ_ALLOWED_DIRTY_SHA256 = {
    "src/instinct_mj/rl/acp/config.py": "0f2243fe0d547b2c357facfde5e97ffde5698674e7288b40a8d47189f9e5268c",
    "src/instinct_mj/rl/acp/runner.py": "9e7d635d85774c1ade220a9fee7a36926115121dd3338c4c6ae0515ce7f1cd7a",
}
CANONICAL_T3_EVAL_ROOT = (ROOT / "artifacts/phase3b/T3_eval").resolve()
FROZEN_LOCK_JSON = (ROOT / "artifacts/phase3b/T2_train/frozen_checkpoints_p3b.json").resolve()
FROZEN_LOCK_JSON_ALT = (ROOT / "artifacts/phase3b/T3_eval/frozen_checkpoints_p3b.json").resolve()
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
MANIFEST = ROOT / "artifacts/phase1b/T1_C/eval_manifest_12clips.json"
DEFAULT_LEDGER = ROOT / "artifacts/phase3b/budget_ledger.json"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"
PHASE3B_ARTIFACTS = (ROOT / "artifacts/phase3b").resolve()
PHASE3B_PROTOCOL_DIR = (PHASE3B_ARTIFACTS / "T0_protocol").resolve()
PHASE3B_SMOKE_DIR = (PHASE3B_ARTIFACTS / "T1_smoke").resolve()
PHASE3B_PREFLIGHT = PHASE3B_PROTOCOL_DIR / "cpu_preflight_p3b.json"
LOCK_JSON = FROZEN_LOCK_JSON
PROTOCOL_JSON = LOCK_JSON
P3B_ARMS = {
    "arm_dp42_d": {"train_seed": 42, "aux_height_weight": 1.0, "display": "D'42-D"},
    "arm_dp43_d": {"train_seed": 43, "aux_height_weight": 1.0, "display": "D'43-D"},
}
P3B_FINAL_VARIANTS = (("robust", 42), ("robust", 43), ("robust", 44), ("physics_only_clean", 42), ("clean_f0", 42))
P3B_MIDPOINT_VARIANTS = (("robust", 42),)
P3B_ALLOWED_VARIANTS = ("robust", "physics_only_clean", "clean_f0")
AUX_HEAD_KEYS = ("0.weight", "0.bias", "2.weight", "2.bias")
AUX_HEAD_PARAM_COUNT = 16447
AUX_HEAD_ADAM_ENTRIES_EXPECTED = 32  # 28 (wm + depth_enc + latent_dec) + 4 (height_head)

TASKS = {
    "depth": "Instinct-ACP-Depth-Track-G1-v1",
    "height": "Instinct-ACP-Track-G1-v1",
}
EVAL_VARIANTS = (
    "robust",
    "sensor_only_clean",
    "physics_only_clean",
    "clean_f0",
    "no_action_noise",
    "no_actuator_delay",
    "no_reset_rand",
    "no_physics_dr",
)
GROUP_P_SUBFACTORS = (
    "no_action_noise",
    "no_actuator_delay",
    "no_reset_rand",
    "no_physics_dr",
)
ARM_ID_TO_CANONICAL = {
    "arm_dp42_d": "arm_dp42_d",
    "D'42-D": "arm_dp42_d",
    "DP42D": "arm_dp42_d",
    "arm_dp43_d": "arm_dp43_d",
    "D'43-D": "arm_dp43_d",
    "DP43D": "arm_dp43_d",
}
KNOWN_OUTPUT_ARTIFACTS = (
    "run_meta.json",
    "eval_meta.json",
    "per_episode.csv",
    "per_episode.json",
    "s0_states.npz",
    "capture.npz",
    "capture_meta.json",
    "output_validation.json",
    "robust_eval.json",
    "eval_summary.json",
    "eval_run_record.json",
    "child.log",
    "stdout.log",
    "eval.log",
)
TERMINAL_FAILED_STATUSES = {"failed", "error", "interrupted", "validation_failed"}
HANDSHAKE_FILENAME = ".p3b_handshake"
FORBIDDEN_DUMP_FILENAMES = {
    "budget_ledger.json",
    "run_meta.json",
    "output_validation.json",
    "eval_summary.json",
    "capture_meta.json",
    "eval_run_record.json",
    "robust_eval.json",
    "frozen_checkpoints_p3b.json",
    "cpu_preflight_p3b.json",
    "eval_meta.json",
    "eval_meta.json.tmp",
}

VARIANT_GROUPS: dict[str, dict[str, Any]] = {
    "robust": {
        "sensor_clean": False,
        "action_noise_off": False,
        "actuator_delay_off": False,
        "reset_rand_off": False,
        "physics_dr_off": False,
        "noise": 0.1,
    },
    "sensor_only_clean": {
        "sensor_clean": True,
        "action_noise_off": False,
        "actuator_delay_off": False,
        "reset_rand_off": False,
        "physics_dr_off": False,
        "noise": 0.1,
    },
    "physics_only_clean": {
        "sensor_clean": False,
        "action_noise_off": True,
        "actuator_delay_off": True,
        "reset_rand_off": True,
        "physics_dr_off": True,
        "noise": 0.0,
    },
    "clean_f0": {
        "sensor_clean": True,
        "action_noise_off": True,
        "actuator_delay_off": True,
        "reset_rand_off": True,
        "physics_dr_off": True,
        "noise": 0.0,
    },
    "no_action_noise": {
        "sensor_clean": False,
        "action_noise_off": True,
        "actuator_delay_off": False,
        "reset_rand_off": False,
        "physics_dr_off": False,
        "noise": 0.0,
    },
    "no_actuator_delay": {
        "sensor_clean": False,
        "action_noise_off": False,
        "actuator_delay_off": True,
        "reset_rand_off": False,
        "physics_dr_off": False,
        "noise": 0.1,
    },
    "no_reset_rand": {
        "sensor_clean": False,
        "action_noise_off": False,
        "actuator_delay_off": False,
        "reset_rand_off": True,
        "physics_dr_off": False,
        "noise": 0.1,
    },
    "no_physics_dr": {
        "sensor_clean": False,
        "action_noise_off": False,
        "actuator_delay_off": False,
        "reset_rand_off": False,
        "physics_dr_off": True,
        "noise": 0.1,
    },
}

DEPTH_SHAPE = (20, 30)
CLEAN_F0_NOISE_STAGES = ("DepthNormalizationCfg", "CropAndResizeCfg")
ROBUST_RANDOM_NOISE_STAGES = (
    "DepthContourNoiseCfg",
    "DepthArtifactNoiseCfg",
    "RangeBasedGaussianNoiseCfg",
    "GaussianBlurNoiseCfg",
    "StereoTooCloseNoiseCfg",
)
GROUP_P_EVENTS = (
    "physics_material",
    "torso_added_mass",
    "leg_link_mass",
    "base_com",
    "joint_armature",
    "randomize_actuator_gains",
    "joint_zero_bias",
    "ankle_zero_bias",
)
ROBUST_RESET_POSE_RANGE = {
    "pitch": [-0.1, 0.1],
    "roll": [-0.1, 0.1],
    "x": [-0.05, 0.05],
    "y": [-0.05, 0.05],
    "yaw": [-0.2, 0.2],
    "z": [-0.01, 0.01],
}
ROBUST_RESET_VELOCITY_RANGE = {
    "pitch": [-0.52, 0.52],
    "roll": [-0.52, 0.52],
    "x": [-0.5, 0.5],
    "y": [-0.5, 0.5],
    "yaw": [-0.78, 0.78],
    "z": [-0.2, 0.2],
}
ROBUST_RESET_JOINT_POS_RANGE = [-0.1, 0.1]

EVAL_PROTOCOL = {
    "strict_eps": 0.35,
    "xy_end": 0.5,
    "xy_max": 1.0,
    "z_end": 0.1,
    "max_steps": 2500,
}

# Preregistered Phase 3B denominator & gate thresholds
MIN_GAP_DENOM_PP = 2.0
MIN_SENSOR_DENOM_PP = 5.0
G0A_MAX_PHYS_CLEAN_GAP_FLOOR_PP = -3.0
G0A_MIN_NARROW_PP = 4.0
G0A_MAX_SHARE_S_EXCLUSIVE = 0.50
G0B_MIN_CLOSURE = 0.50

sys.path.insert(0, str(SCRIPTS_DIR))
import budget_ledger_p3b as BL  # noqa: E402

now_iso = BL.now_iso
load_json = BL.load_json
check_no_symlink_components = BL.check_no_symlink_components


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Safe no-symlink file writers (P0-2)
# ---------------------------------------------------------------------------
def _assert_safe_leaf(path: Path, *, stop_at: Path | None = None) -> Path:
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.islink(abs_p):
        raise RuntimeError(f"refusing symlink leaf path: {abs_p}")
    ok_sym, sym_err = check_no_symlink_components(abs_p, stop_at=stop_at)
    if not ok_sym:
        raise RuntimeError(sym_err)
    return abs_p


def atomic_json(path: Path, obj: Any, *, stop_at: Path | None = PHASE3B_ARTIFACTS, mode: int = 0o644) -> None:
    BL.atomic_json(path, obj, stop_at=stop_at, mode=mode)


def safe_open_append_regular(path: Path, *, stop_at: Path | None = PHASE3B_ARTIFACTS, mode: int = 0o644):
    """Open a regular non-symlink file for append using ``O_NOFOLLOW``."""
    abs_p = _assert_safe_leaf(path, stop_at=stop_at)
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(abs_p), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, mode)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise RuntimeError(f"target is not a regular file: {abs_p}")
    return os.fdopen(fd, "ab")


def safe_write_private_token(path: Path, token: str, *, stop_at: Path | None = PHASE3B_ARTIFACTS) -> Path:
    abs_p = _assert_safe_leaf(path, stop_at=stop_at)
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(abs_p):
        abs_p.unlink()
    fd = os.open(str(abs_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(token + "\n")
        f.flush()
        os.fsync(f.fileno())
    return abs_p


def safe_savez_compressed(path: Path, *, stop_at: Path | None = PHASE3B_ARTIFACTS, **arrays: Any) -> None:
    """Atomically write compressed NPZ without following leaf symlinks."""
    abs_p = _assert_safe_leaf(path, stop_at=stop_at)
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = abs_p.with_name(f"{abs_p.name}.tmp.{os.getpid()}.{time.monotonic_ns()}.npz")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"temp npz is not a regular file: {tmp}")
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    if os.path.islink(abs_p):
        try:
            tmp.unlink()
        except OSError:
            pass
        raise RuntimeError(f"refusing to replace symlink target: {abs_p}")
    os.replace(tmp, abs_p)


def safe_write_csv(path: Path, header: list[str], rows: list[list[Any]], *, stop_at: Path | None = PHASE3B_ARTIFACTS) -> None:
    abs_p = _assert_safe_leaf(path, stop_at=stop_at)
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = abs_p.with_name(f"{abs_p.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"temp csv is not a regular file: {tmp}")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    if os.path.islink(abs_p):
        try:
            tmp.unlink()
        except OSError:
            pass
        raise RuntimeError(f"refusing to replace symlink target: {abs_p}")
    os.replace(tmp, abs_p)


def gpu_compute_apps() -> list[str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as exc:  # noqa: BLE001
        return [f"query_error: {exc}"]


def disk_free_gib(path: Path = ROOT) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def git_cmd_raw(repo: Path, *a: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *a], text=True)


def git_cmd(repo: Path, *a: str) -> str:
    return git_cmd_raw(repo, *a).strip()


def git_status_entries(repo: Path) -> list[tuple[str, str]]:
    """Parse ``git status --porcelain -z -uall`` preserving leading status bytes (never lstrip)."""
    out = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "-z", "-uall"])
    parts = out.split(b"\0")
    entries: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        raw = parts[i]
        i += 1
        if not raw:
            continue
        line = raw.decode("utf-8", "surrogateescape")
        if len(line) < 3:
            continue
        status, path = line[:2], line[3:]
        if ("R" in status) or ("C" in status):
            if i < len(parts):
                i += 1  # -z rename/copy: next NUL field is the original path
        entries.append((status, path))
    return entries


def check_pinned_repos_clean(
    instinctmj_repo: Path | None = None,
    mjlab_repo: Path | None = None,
) -> list[str]:
    """D #9: exact pinned HEADs + exact allowed InstinctMJ working-tree diff + clean mjlab.

    Fixed porcelain parsing via ``-z`` (leading status bytes are preserved; the previous
    ``.strip()`` + ``[3:]`` slicing mangled `` M path`` into ``rc/path``).
    """
    errs: list[str] = []
    i_repo = instinctmj_repo if instinctmj_repo is not None else (ROOT / "InstinctMJ")
    m_repo = mjlab_repo if mjlab_repo is not None else (ROOT / "mjlab")
    try:
        ih = git_cmd(i_repo, "rev-parse", "HEAD")
        entries = git_status_entries(i_repo)
        dirty = {path for _status, path in entries}
        if ih != INSTINCTMJ_COMMIT:
            errs.append(f"InstinctMJ HEAD {ih} != pinned {INSTINCTMJ_COMMIT}")
        if dirty != INSTINCTMJ_ALLOWED_DIRTY:
            extra = sorted(dirty - INSTINCTMJ_ALLOWED_DIRTY)
            missing = sorted(INSTINCTMJ_ALLOWED_DIRTY - dirty)
            if extra:
                errs.append(f"InstinctMJ dirty/untracked files outside allowed I-R files: {extra}")
            if missing:
                errs.append(f"InstinctMJ missing approved I-R modifications: {missing}")
        if INSTINCTMJ_ALLOWED_DIRTY_SHA256:
            for rel, exp_sha in INSTINCTMJ_ALLOWED_DIRTY_SHA256.items():
                p = i_repo / rel
                got = sha256_file(p) if p.is_file() else None
                if got != exp_sha:
                    errs.append(f"InstinctMJ {rel} SHA-256 {got} != approved {exp_sha}")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"InstinctMJ git check failed: {exc}")
    try:
        mh = git_cmd(m_repo, "rev-parse", "HEAD")
        m_entries = git_status_entries(m_repo)
        if mh != MJLAB_COMMIT:
            errs.append(f"mjlab HEAD {mh} != pinned {MJLAB_COMMIT}")
        if m_entries:
            errs.append(f"mjlab not clean at {MJLAB_COMMIT}: {[(s, p) for s, p in m_entries[:10]]}")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"mjlab git check failed: {exc}")
    return errs


def scan_training_procs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    mypid = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == mypid:
            continue
        try:
            raw = Path(f"/proc/{d}/cmdline").read_bytes()
            parts = [x.decode("utf-8", errors="replace") for x in raw.split(b"\x00") if x]
        except Exception:  # noqa: BLE001
            continue
        if not parts:
            continue
        joined = " ".join(parts)
        is_python = "python" in os.path.basename(parts[0])
        if "instinct_mj.scripts.acp.train_on_dataset" in joined:
            out.append({"pid": int(d), "cmdline": joined[:400]})
        elif is_python and any(
            s in joined for s in (
                "run_phase3b_eval.py",
                "run_phase3b_train.py",
                "run_phase3b_smoke.py",
                "run_phase2b_train.py",
                "run_phase2b_eval.py",
            )
        ) and "--execute" in parts:
            out.append({"pid": int(d), "cmdline": joined[:400]})
    return out


# ---------------------------------------------------------------------------
# Pure-CPU preregistered analysis formula helpers (Gate G0-A / G0-B)
# ---------------------------------------------------------------------------
def compute_gap_closure(
    g_variant_pp: float,
    g_robust_pp: float,
    *,
    min_denom_pp: float = MIN_GAP_DENOM_PP,
) -> dict[str, Any]:
    denom = -float(g_robust_pp)
    narrow = float(g_variant_pp) - float(g_robust_pp)
    if not (math.isfinite(denom) and math.isfinite(narrow)) or denom < float(min_denom_pp):
        return {
            "status": "UNDEFINED",
            "ambiguous": True,
            "g_robust_pp": float(g_robust_pp),
            "g_variant_pp": float(g_variant_pp),
            "narrow_pp": narrow if math.isfinite(narrow) else None,
            "denominator_gap_pp": denom if math.isfinite(denom) else None,
            "min_denominator_pp": float(min_denom_pp),
            "closure": None,
            "reason": f"D_gap={denom:.6f} pp < {min_denom_pp:.2f} pp (no meaningful depth deficit in baseline)",
        }
    return {
        "status": "DEFINED",
        "ambiguous": False,
        "g_robust_pp": float(g_robust_pp),
        "g_variant_pp": float(g_variant_pp),
        "narrow_pp": narrow,
        "denominator_gap_pp": denom,
        "min_denominator_pp": float(min_denom_pp),
        "closure": narrow / denom,
        "reason": None,
    }


def compute_sensor_share(
    p2_robust_pp: float,
    p2_sensor_only_clean_pp: float,
    p2_clean_f0_pp: float,
    *,
    min_denom_pp: float = MIN_SENSOR_DENOM_PP,
) -> dict[str, Any]:
    delta_sensor = float(p2_sensor_only_clean_pp) - float(p2_robust_pp)
    delta_total = float(p2_clean_f0_pp) - float(p2_robust_pp)
    if not (math.isfinite(delta_sensor) and math.isfinite(delta_total)) or delta_total < float(min_denom_pp):
        return {
            "status": "UNDEFINED",
            "ambiguous": True,
            "delta_sensor_pp": delta_sensor if math.isfinite(delta_sensor) else None,
            "delta_total_pp": delta_total if math.isfinite(delta_total) else None,
            "min_denominator_pp": float(min_denom_pp),
            "share_S": None,
            "reason": f"delta_total={delta_total:.6f} pp < {min_denom_pp:.2f} pp (near-zero or negative denominator)",
        }
    return {
        "status": "DEFINED",
        "ambiguous": False,
        "delta_sensor_pp": delta_sensor,
        "delta_total_pp": delta_total,
        "min_denominator_pp": float(min_denom_pp),
        "share_S": delta_sensor / delta_total,
        "reason": None,
    }


def evaluate_g0a(
    *,
    b43_d_robust_pp: float,
    b43_d_sensor_only_pp: float,
    b43_d_physics_only_pp: float,
    b43_d_clean_f0_pp: float,
    b43_h_robust_pp: float,
    b43_h_physics_only_pp: float,
) -> dict[str, Any]:
    g_robust = float(b43_d_robust_pp) - float(b43_h_robust_pp)
    g_phys = float(b43_d_physics_only_pp) - float(b43_h_physics_only_pp)
    narrow = g_phys - g_robust
    share_info = compute_sensor_share(b43_d_robust_pp, b43_d_sensor_only_pp, b43_d_clean_f0_pp)
    c1_phys_gap = g_phys >= G0A_MAX_PHYS_CLEAN_GAP_FLOOR_PP
    c2_narrow = narrow >= G0A_MIN_NARROW_PP
    if share_info["status"] != "DEFINED":
        c3_share: bool | None = None
        verdict = "AMBIGUOUS"
    else:
        c3_share = float(share_info["share_S"]) < G0A_MAX_SHARE_S_EXCLUSIVE
        verdict = "PASS" if (c1_phys_gap and c2_narrow and c3_share) else "FAIL"
    return {
        "verdict": verdict,
        "passed": verdict == "PASS",
        "g_robust_pp": g_robust,
        "g_physics_only_clean_pp": g_phys,
        "narrow_pp": narrow,
        "share_S_info": share_info,
        "criteria": {
            "phys_clean_gap_ge_m3pp": c1_phys_gap,
            "narrow_ge_p4pp": c2_narrow,
            "share_S_lt_50pct_with_valid_denom": c3_share,
        },
    }


def evaluate_g0b_subfactor(
    *,
    variant: str,
    g_t8_robust_s42_pp: float,
    g_t8_robust_s43_pp: float,
    g_t8_var_s42_pp: float,
    g_t8_var_s43_pp: float,
    g_621_robust_s42_pp: float,
    g_621_robust_s43_pp: float,
    g_621_var_s42_pp: float,
    g_621_var_s43_pp: float,
) -> dict[str, Any]:
    if variant not in GROUP_P_SUBFACTORS:
        raise ValueError(f"Expected Group P sub-factor in {GROUP_P_SUBFACTORS}, got {variant!r}")
    g_t8_rob_mean = 0.5 * (float(g_t8_robust_s42_pp) + float(g_t8_robust_s43_pp))
    g_t8_var_mean = 0.5 * (float(g_t8_var_s42_pp) + float(g_t8_var_s43_pp))
    g_621_rob_mean = 0.5 * (float(g_621_robust_s42_pp) + float(g_621_robust_s43_pp))
    g_621_var_mean = 0.5 * (float(g_621_var_s42_pp) + float(g_621_var_s43_pp))
    t8_info = compute_gap_closure(g_t8_var_mean, g_t8_rob_mean)
    c621_info = compute_gap_closure(g_621_var_mean, g_621_rob_mean)
    if t8_info["status"] != "DEFINED" or c621_info["status"] != "DEFINED":
        verdict = "AMBIGUOUS"
        t8_pass: bool | None = None if t8_info["status"] != "DEFINED" else (float(t8_info["closure"]) >= G0B_MIN_CLOSURE)
        c621_pass: bool | None = None if c621_info["status"] != "DEFINED" else (float(c621_info["closure"]) >= G0B_MIN_CLOSURE)
    else:
        t8_pass = float(t8_info["closure"]) >= G0B_MIN_CLOSURE
        c621_pass = float(c621_info["closure"]) >= G0B_MIN_CLOSURE
        verdict = "PASS" if (t8_pass and c621_pass) else "FAIL"
    return {
        "variant": variant,
        "verdict": verdict,
        "passed": verdict == "PASS",
        "train8_mean_closure": t8_info,
        "c621_mean_closure": c621_info,
        "criteria": {
            "train8_closure_ge_50pct": t8_pass,
            "c621_closure_ge_50pct": c621_pass,
        },
        "seedwise": {
            "train8_s42_closure": compute_gap_closure(g_t8_var_s42_pp, g_t8_robust_s42_pp),
            "train8_s43_closure": compute_gap_closure(g_t8_var_s43_pp, g_t8_robust_s43_pp),
            "c621_s42_closure": compute_gap_closure(g_621_var_s42_pp, g_621_robust_s42_pp),
            "c621_s43_closure": compute_gap_closure(g_621_var_s43_pp, g_621_robust_s43_pp),
        },
    }


# ---------------------------------------------------------------------------
# 8-variant config application, snapshot, strict verification & proof
# ---------------------------------------------------------------------------
def apply_eval_variant(cfg, modality: str, eval_variant: str) -> None:
    if modality not in TASKS:
        raise ValueError(f"Unknown modality {modality!r}; expected {tuple(TASKS)}")
    if eval_variant not in VARIANT_GROUPS:
        raise ValueError(f"Unknown eval_variant {eval_variant!r}; expected {EVAL_VARIANTS}")
    if str(getattr(cfg, "tracker_perception", "")) != ("depth" if modality == "depth" else "heightmap"):
        raise RuntimeError(
            f"Modality mismatch: requested {modality!r} but cfg.tracker_perception={getattr(cfg, 'tracker_perception', None)!r}"
        )

    spec = VARIANT_GROUPS[eval_variant]
    if bool(spec["sensor_clean"]):
        if modality == "depth":
            cfg.depth_noise = False
            cfg.sync_perception()
            cfg.observations["policy"].terms["depth_image"].params["delayed_frame_ranges"] = (0, 0)
            cfg.events["randomize_camera_offsets"] = None
        cfg.events["odometry"] = None
        cfg.observations["policy"].enable_corruption = False
        cfg.observations["policy"].terms["contact_targets"].params["noise"] = 0.0
        cfg.observations["planner"].enable_corruption = False
        cfg.observations["planner"].terms["planner_height_scan"].params["z_noise_std"] = 0.0

    if bool(spec["physics_dr_off"]):
        for ev_name in GROUP_P_EVENTS:
            cfg.events[ev_name] = None

    if bool(spec["actuator_delay_off"]):
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0

    if bool(spec["reset_rand_off"]):
        rr = cfg.events["reset_robot"].params
        rr["randomize_pose_range"] = {"z": (0.0, 0.0)}
        rr["randomize_velocity_range"] = {}
        rr["randomize_joint_pos_range"] = (0.0, 0.0)


def snapshot_variant_flags(
    cfg,
    modality: str,
    action_noise_std: float,
    *,
    built_camera_pipeline: list[str] | None = None,
) -> dict[str, Any]:
    pol = cfg.observations["policy"]
    pln = cfg.observations["planner"]
    rr = cfg.events["reset_robot"].params
    act_lags = [int(getattr(a, "delay_max_lag", 0)) for a in cfg.scene.entities["robot"].articulation.actuators]
    if built_camera_pipeline is None:
        cam_cfg = next((s for s in cfg.scene.sensors if getattr(s, "name", None) == "camera"), None)
        if cam_cfg is not None:
            built_camera_pipeline = [type(v).__name__ for v in cam_cfg.noise_pipeline.values()]
        else:
            built_camera_pipeline = []

    snap: dict[str, Any] = {
        "S.events.odometry_active": cfg.events.get("odometry") is not None,
        "S.obs.policy.enable_corruption": bool(pol.enable_corruption),
        "S.obs.policy.contact_targets.noise": float(pol.terms["contact_targets"].params.get("noise", 0.0)),
        "S.obs.planner.enable_corruption": bool(pln.enable_corruption),
        "S.obs.planner.planner_height_scan.z_noise_std": float(pln.terms["planner_height_scan"].params.get("z_noise_std", 0.0)),
        "P.action_noise_std": float(action_noise_std),
        "P.actuator.delay_max_lag_unique": sorted(set(act_lags)),
        "P.actuator.delay_max_lag_count": len(act_lags),
        "P.events.reset_robot.randomize_pose_range": {
            k: [float(v[0]), float(v[1])] for k, v in sorted(rr.get("randomize_pose_range", {}).items())
        },
        "P.events.reset_robot.randomize_velocity_range": {
            k: [float(v[0]), float(v[1])] for k, v in sorted(rr.get("randomize_velocity_range", {}).items())
        },
        "P.events.reset_robot.randomize_joint_pos_range": [
            float(x) for x in rr.get("randomize_joint_pos_range", (0.0, 0.0))
        ],
    }
    for ev_name in GROUP_P_EVENTS:
        snap[f"P.events.{ev_name}_active"] = cfg.events.get(ev_name) is not None

    if modality == "depth":
        di_params = pol.terms["depth_image"].params
        snap.update({
            "S.depth.depth_noise_flag": bool(cfg.depth_noise),
            "S.depth.camera_noise_pipeline": list(built_camera_pipeline),
            "S.depth.camera_random_noise_stages": [n for n in built_camera_pipeline if n not in CLEAN_F0_NOISE_STAGES],
            "S.depth.delayed_frame_ranges": [int(x) for x in di_params.get("delayed_frame_ranges", ())],
            "S.depth.events.randomize_camera_offsets_active": cfg.events.get("randomize_camera_offsets") is not None,
        })
    else:
        th_noise = pol.terms["tracker_height_scan"].noise
        snap.update({
            "S.height.tracker_height_scan_noise_effective": bool(pol.enable_corruption and th_noise is not None),
            "S.height.tracker_height_scan_noise_cfg": (
                {"type": type(th_noise).__name__, "n_min": float(th_noise.n_min), "n_max": float(th_noise.n_max)}
                if th_noise is not None else None
            ),
        })
    return snap


def verify_variant_snapshot(snap: dict[str, Any], modality: str, eval_variant: str) -> list[str]:
    spec = VARIANT_GROUPS[eval_variant]
    sensor_clean = bool(spec["sensor_clean"])
    action_noise_off = bool(spec["action_noise_off"])
    actuator_delay_off = bool(spec["actuator_delay_off"])
    reset_rand_off = bool(spec["reset_rand_off"])
    physics_dr_off = bool(spec["physics_dr_off"])
    expected_noise = float(spec["noise"])
    errs: list[str] = []

    def expect_eq(key: str, want: Any) -> None:
        got = snap.get(key)
        if got != want:
            errs.append(f"{eval_variant}/{modality}: {key}={got!r} != expected {want!r}")

    expect_eq("P.action_noise_std", 0.0 if action_noise_off else 0.1)
    if expected_noise != (0.0 if action_noise_off else 0.1):
        errs.append(f"{eval_variant}/{modality}: internal VARIANT_GROUPS noise inconsistency")

    expect_eq("S.events.odometry_active", not sensor_clean)
    expect_eq("S.obs.policy.enable_corruption", not sensor_clean)
    expect_eq("S.obs.policy.contact_targets.noise", 0.0 if sensor_clean else 0.1)
    expect_eq("S.obs.planner.enable_corruption", not sensor_clean)
    expect_eq("S.obs.planner.planner_height_scan.z_noise_std", 0.0 if sensor_clean else 0.03)
    if modality == "depth":
        expect_eq("S.depth.depth_noise_flag", not sensor_clean)
        if sensor_clean:
            expect_eq("S.depth.camera_noise_pipeline", list(CLEAN_F0_NOISE_STAGES))
            expect_eq("S.depth.camera_random_noise_stages", [])
            expect_eq("S.depth.delayed_frame_ranges", [0, 0])
            expect_eq("S.depth.events.randomize_camera_offsets_active", False)
        else:
            expect_eq("S.depth.camera_noise_pipeline", list(ROBUST_RANDOM_NOISE_STAGES) + list(CLEAN_F0_NOISE_STAGES))
            expect_eq("S.depth.camera_random_noise_stages", list(ROBUST_RANDOM_NOISE_STAGES))
            expect_eq("S.depth.delayed_frame_ranges", [0, 1])
            expect_eq("S.depth.events.randomize_camera_offsets_active", True)
    else:
        expect_eq("S.height.tracker_height_scan_noise_effective", not sensor_clean)

    for ev_name in GROUP_P_EVENTS:
        expect_eq(f"P.events.{ev_name}_active", not physics_dr_off)

    expect_eq("P.actuator.delay_max_lag_count", 8)
    expect_eq("P.actuator.delay_max_lag_unique", [0] if actuator_delay_off else [4])

    if reset_rand_off:
        expect_eq("P.events.reset_robot.randomize_pose_range", {"z": [0.0, 0.0]})
        expect_eq("P.events.reset_robot.randomize_velocity_range", {})
        expect_eq("P.events.reset_robot.randomize_joint_pos_range", [0.0, 0.0])
    else:
        expect_eq("P.events.reset_robot.randomize_pose_range", ROBUST_RESET_POSE_RANGE)
        expect_eq("P.events.reset_robot.randomize_velocity_range", ROBUST_RESET_VELOCITY_RANGE)
        expect_eq("P.events.reset_robot.randomize_joint_pos_range", ROBUST_RESET_JOINT_POS_RANGE)

    return errs


def expected_subfactor_keys() -> dict[str, set[str]]:
    return {
        "no_action_noise": {"P.action_noise_std"},
        "no_actuator_delay": {"P.actuator.delay_max_lag_unique"},
        "no_reset_rand": {
            "P.events.reset_robot.randomize_pose_range",
            "P.events.reset_robot.randomize_velocity_range",
            "P.events.reset_robot.randomize_joint_pos_range",
        },
        "no_physics_dr": {f"P.events.{ev}_active" for ev in GROUP_P_EVENTS},
    }


def validate_dump_path(out_path: Path) -> tuple[bool, str | None]:
    """Constrain ``--dump-variant-diff`` strictly to a safe regular JSON file under T0_protocol/."""
    raw = Path(out_path)
    if ".." in raw.parts:
        return False, f"--dump-variant-diff refuses parent traversal '..': {raw}"
    raw_abs = raw if raw.is_absolute() else (Path.cwd() / raw)
    if os.path.islink(raw_abs):
        return False, f"--dump-variant-diff refuses symlink target: {raw_abs}"
    ok_sym, sym_err = check_no_symlink_components(raw_abs, stop_at=ROOT)
    if not ok_sym:
        return False, sym_err
    resolved = raw_abs.resolve()
    if resolved.exists() and resolved.is_dir():
        return False, f"--dump-variant-diff refuses directory path: {resolved}"
    try:
        rel = resolved.relative_to(PHASE3B_PROTOCOL_DIR)
    except ValueError:
        return False, f"--dump-variant-diff {resolved} must be strictly under {PHASE3B_PROTOCOL_DIR}"
    if rel == Path(".") or len(rel.parts) != 1:
        return False, f"--dump-variant-diff {resolved} must be a direct JSON file inside {PHASE3B_PROTOCOL_DIR}"
    if resolved.suffix != ".json":
        return False, f"--dump-variant-diff {resolved} must end with .json"
    if resolved.name in FORBIDDEN_DUMP_FILENAMES:
        return False, f"--dump-variant-diff refuses protected filename: {resolved.name}"
    if (resolved.parent / "run_meta.json").is_file() or (resolved.parent / "per_episode.csv").is_file():
        return False, f"--dump-variant-diff refuses eval output directory: {resolved.parent}"
    return True, None


def build_variant_diff_report(out_path: Path | None = None, *, _allow_test_dump_path: bool = False) -> dict[str, Any]:
    if out_path is not None and not _allow_test_dump_path:
        ok_d, err_d = validate_dump_path(out_path)
        if not ok_d:
            raise ValueError(err_d or f"invalid dump path: {out_path}")
    elif out_path is not None and os.path.islink(Path(os.path.abspath(str(out_path)))):
        raise ValueError(f"refusing symlink dump path: {out_path}")

    os.environ["ACP_DATASET"] = str(DATASET)
    import instinct_mj.scripts.acp.eval_tracker as eval_tracker

    def _diff_keys(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
        return sorted(k for k in (set(a) | set(b)) if a.get(k) != b.get(k))

    def _build_native_clean_f0_ref(modality: str) -> dict[str, Any]:
        cfg = eval_tracker.load_env_cfg(TASKS[modality])
        if modality == "depth":
            cfg.depth_noise = False
            cfg.sync_perception()
        cfg.disable_randomization()
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0
        cfg.events["reset_robot"].params["randomize_velocity_range"] = {}
        return snapshot_variant_flags(cfg, modality, 0.0)

    expected_sub_keys = expected_subfactor_keys()
    report: dict[str, Any] = {
        "schema_version": "phase3b_eval_variant_config_diff_v1",
        "generated_at": now_iso(),
        "variants": list(EVAL_VARIANTS),
        "group_p_subfactors": list(GROUP_P_SUBFACTORS),
        "variant_groups": VARIANT_GROUPS,
        "modalities": {},
    }
    all_ok = True
    for modality, task in TASKS.items():
        snaps: dict[str, dict[str, Any]] = {}
        errs_by_var: dict[str, list[str]] = {}
        for var in EVAL_VARIANTS:
            cfg = eval_tracker.load_env_cfg(task)
            apply_eval_variant(cfg, modality, var)
            sn = snapshot_variant_flags(cfg, modality, VARIANT_GROUPS[var]["noise"])
            snaps[var] = sn
            errs_by_var[var] = verify_variant_snapshot(sn, modality, var)

        s_keys = set(_diff_keys(snaps["robust"], snaps["sensor_only_clean"]))
        p_keys = set(_diff_keys(snaps["robust"], snaps["physics_only_clean"]))
        all_keys = set(_diff_keys(snaps["robust"], snaps["clean_f0"]))
        s_from_phys = set(_diff_keys(snaps["physics_only_clean"], snaps["clean_f0"]))
        p_from_sens = set(_diff_keys(snaps["sensor_only_clean"], snaps["clean_f0"]))
        native_ref = _build_native_clean_f0_ref(modality)
        clean_vs_native_diff = _diff_keys(snaps["clean_f0"], native_ref)

        disjoint = len(s_keys & p_keys) == 0
        exhaustive = (s_keys | p_keys) == all_keys
        commutes = (s_keys == s_from_phys) and (p_keys == p_from_sens)
        matches_native_clean = len(clean_vs_native_diff) == 0
        no_verify_errs = all(len(v) == 0 for v in errs_by_var.values())
        s_retained_in_p = all(snaps["physics_only_clean"][k] == snaps["robust"][k] for k in s_keys)
        p_retained_in_s = all(snaps["sensor_only_clean"][k] == snaps["robust"][k] for k in p_keys)

        sub_diffs: dict[str, set[str]] = {}
        sub_exact_match: dict[str, bool] = {}
        sub_leaves_S_untouched: dict[str, bool] = {}
        sub_leaves_other_P_untouched: dict[str, bool] = {}
        for sf in GROUP_P_SUBFACTORS:
            dk = set(_diff_keys(snaps["robust"], snaps[sf]))
            sub_diffs[sf] = dk
            sub_exact_match[sf] = (dk == expected_sub_keys[sf])
            sub_leaves_S_untouched[sf] = len(dk & s_keys) == 0 and all(snaps[sf][k] == snaps["robust"][k] for k in s_keys)

        pairwise_overlaps: dict[str, list[str]] = {}
        sub_list = list(GROUP_P_SUBFACTORS)
        for i in range(len(sub_list)):
            for j in range(i + 1, len(sub_list)):
                a, b = sub_list[i], sub_list[j]
                ov = sorted(sub_diffs[a] & sub_diffs[b])
                if ov:
                    pairwise_overlaps[f"{a}__x__{b}"] = ov

        for sf in GROUP_P_SUBFACTORS:
            other_p = set().union(*(expected_sub_keys[o] for o in GROUP_P_SUBFACTORS if o != sf))
            sub_leaves_other_P_untouched[sf] = all(snaps[sf][k] == snaps["robust"][k] for k in other_p)

        sub_union = set().union(*sub_diffs.values())
        sub_disjoint = len(pairwise_overlaps) == 0
        sub_union_eq_p = (sub_union == p_keys)
        sub_all_exact = all(sub_exact_match.values())
        sub_all_s_clean = all(sub_leaves_S_untouched.values())
        sub_all_other_p_clean = all(sub_leaves_other_P_untouched.values())

        mod_ok = bool(
            disjoint
            and exhaustive
            and commutes
            and matches_native_clean
            and no_verify_errs
            and s_retained_in_p
            and p_retained_in_s
            and sub_disjoint
            and sub_union_eq_p
            and sub_all_exact
            and sub_all_s_clean
            and sub_all_other_p_clean
        )
        all_ok = all_ok and mod_ok
        report["modalities"][modality] = {
            "task": task,
            "ok": mod_ok,
            "snapshots": snaps,
            "verification_errors": errs_by_var,
            "partition_proof": {
                "group_S_changed_keys": sorted(s_keys),
                "group_P_changed_keys": sorted(p_keys),
                "robust_to_clean_f0_all_changed_keys": sorted(all_keys),
                "intersection_S_and_P": sorted(s_keys & p_keys),
                "missing_from_S_union_P": sorted(all_keys - (s_keys | p_keys)),
                "extra_in_S_union_P": sorted((s_keys | p_keys) - all_keys),
                "disjoint_S_cap_P_empty": disjoint,
                "exhaustive_S_cup_P_eq_ALL": exhaustive,
                "commutes_orthogonal": commutes,
                "group_S_retained_in_physics_only_clean": s_retained_in_p,
                "group_P_retained_in_sensor_only_clean": p_retained_in_s,
                "clean_f0_matches_native_disable_randomization_bit_for_bit": matches_native_clean,
                "clean_f0_vs_native_diff_keys": clean_vs_native_diff,
                "group_P_subfactor_changed_keys": {sf: sorted(sub_diffs[sf]) for sf in GROUP_P_SUBFACTORS},
                "group_P_subfactor_expected_keys": {sf: sorted(expected_sub_keys[sf]) for sf in GROUP_P_SUBFACTORS},
                "group_P_subfactor_exact_match": sub_exact_match,
                "group_P_subfactor_leaves_S_untouched": sub_leaves_S_untouched,
                "group_P_subfactor_leaves_other_P_untouched": sub_leaves_other_P_untouched,
                "group_P_subfactor_pairwise_overlaps": pairwise_overlaps,
                "group_P_subfactor_pairwise_disjoint": sub_disjoint,
                "group_P_subfactor_union_keys": sorted(sub_union),
                "group_P_subfactor_union_eq_group_P": sub_union_eq_p,
                "group_P_subfactor_missing_from_union": sorted(p_keys - sub_union),
                "group_P_subfactor_extra_in_union": sorted(sub_union - p_keys),
            },
            "diffs_vs_robust": {
                var: {k: {"robust": snaps["robust"].get(k), var: snaps[var].get(k)} for k in _diff_keys(snaps["robust"], snaps[var])}
                for var in EVAL_VARIANTS if var != "robust"
            },
        }
    report["ok"] = bool(all_ok)
    if out_path is not None:
        stop_root = PHASE3B_PROTOCOL_DIR if not _allow_test_dump_path else Path(os.path.abspath(str(out_path))).parent
        atomic_json(out_path, report, stop_at=stop_root)
    return report


# ---------------------------------------------------------------------------
# Strict eval_seed override & post-init assertion helpers (P0-1 & P2-1)
# ---------------------------------------------------------------------------
OBSERVED_SEED_STAGES = (
    "cfg_seed_assigned",
    "cfg_seed_after_init",
    "runner_cfg_seed_assigned",
    "runner_cfg_seed_after_init",
    "runner_cfg_seed_at_setup_training",
)


def assert_observed_seed_matches(
    observed: dict[str, Any],
    eval_seed: int,
    *,
    stage: str,
    require_all: bool | None = None,
    required_keys: tuple[str, ...] | None = None,
) -> None:
    """Assert recorded seed observations match ``eval_seed`` (P2-1).

    Always rejects an empty/missing ``observed`` dict. At the final
    ``post_tracker_return`` gate (or whenever ``require_all=True``) ALL 5
    seed-observation stages must be present and equal; intermediate construction
    sites pass explicit ``require_all=False, required_keys=(...)`` for the stages
    recorded so far.
    """
    if not isinstance(observed, dict) or len(observed) == 0:
        raise RuntimeError(f"P2-1 seed guard ({stage}): observed seed diagnostics missing/empty")
    want = int(eval_seed)
    if require_all is None:
        require_all = stage == "post_tracker_return"
    if require_all:
        keys = tuple(OBSERVED_SEED_STAGES)
    elif required_keys is not None:
        keys = tuple(required_keys)
    else:
        keys = tuple(k for k in OBSERVED_SEED_STAGES if k in observed)
    if not keys:
        raise RuntimeError(f"P2-1 seed guard ({stage}): no observed seed stages found")
    missing = [k for k in keys if k not in observed]
    if missing:
        raise RuntimeError(f"P2-1 seed guard ({stage}): missing observed seed stages {missing}")
    for key in keys:
        got = observed[key]
        ok = False
        if isinstance(got, (int, float)) and not isinstance(got, bool):
            try:
                ok = math.isfinite(float(got)) and float(got) == float(want)
            except Exception:  # noqa: BLE001
                ok = False
        if not ok:
            raise RuntimeError(f"P2-1 seed guard ({stage}): {key}={got!r} != eval_seed={want!r}")


def install_post_init_seed_assertion(eval_tracker_mod, eval_seed: int, observed: dict[str, Any]) -> None:
    """Wrap ``eval_tracker.load_env_cls`` (after ``install_env_seed``) to assert post-init seed equality."""
    orig_load_env_cls = eval_tracker_mod.load_env_cls

    def _asserting_load_env_cls(task):
        factory = orig_load_env_cls(task)

        def _checked_factory(*a, **kw):
            env = factory(*a, **kw)
            cfg = kw.get("cfg", a[0] if a else None)
            observed["cfg_seed_after_init"] = getattr(cfg, "seed", None)
            assert_observed_seed_matches(
                observed,
                eval_seed,
                stage="env_post_init",
                require_all=False,
                required_keys=("cfg_seed_assigned", "cfg_seed_after_init"),
            )
            return env

        return _checked_factory

    eval_tracker_mod.load_env_cls = _asserting_load_env_cls


def make_phase3b_runner_cls(base_cls, *, eval_seed: int, needs_xi_restore: bool, observed: dict[str, Any]):
    if getattr(base_cls, "_phase3b_eval_shim", False):
        return base_cls

    class _Phase3BEvalRunner(base_cls):
        _phase3b_eval_shim = True

        def __init__(self, env, train_cfg, *a, **kw):
            tcfg = dict(train_cfg)
            observed["runner_cfg_seed_before"] = tcfg.get("seed")
            tcfg["seed"] = int(eval_seed)
            observed["runner_cfg_seed_assigned"] = int(eval_seed)
            super().__init__(env, tcfg, *a, **kw)
            observed["runner_cfg_seed_after_init"] = self.cfg.get("seed")
            assert_observed_seed_matches(
                observed,
                eval_seed,
                stage="runner_post_init",
                require_all=False,
                required_keys=("runner_cfg_seed_assigned", "runner_cfg_seed_after_init"),
            )

        def setup_training(self, *a, **kw):
            observed["runner_cfg_seed_at_setup_training"] = self.cfg.get("seed")
            assert_observed_seed_matches(
                observed, eval_seed, stage="runner_setup_training", require_all=False,
                required_keys=("runner_cfg_seed_assigned", "runner_cfg_seed_after_init", "runner_cfg_seed_at_setup_training"),
            )
            ret = super().setup_training(*a, **kw)
            # Phase 3B I-R: verify eval_tracker merged aux_height_weight=1.0, restored height_head + opt_wm,
            # and keep a forward-call counter on height_head (must remain 0 through rollout).
            import torch as _t
            observed["aux_height_weight_after_merge"] = float(self.cfg.get("aux_height_weight", 0.0))
            if observed["aux_height_weight_after_merge"] != 1.0:
                raise RuntimeError(
                    f"eval_tracker aux_height_weight merge failed: cfg aux_height_weight="
                    f"{observed['aux_height_weight_after_merge']!r} != 1.0"
                )
            head = getattr(self, "height_head", None)
            if head is None:
                raise RuntimeError("eval_tracker merge/load failed: runner.height_head is None (aux_height_weight=1.0 required)")
            head_sd = head.state_dict()
            if tuple(head_sd.keys()) != AUX_HEAD_KEYS:
                raise RuntimeError(f"height_head keys mismatch: {tuple(head_sd.keys())} != {AUX_HEAD_KEYS}")
            head_params = list(head.parameters())
            n_params = int(sum(p_.numel() for p_ in head_params))
            if len(head_params) != 4 or n_params != AUX_HEAD_PARAM_COUNT:
                raise RuntimeError(f"height_head param layout invalid: tensors={len(head_params)} numel={n_params}")
            if any(p_.dtype != _t.float32 for p_ in head_params):
                raise RuntimeError("height_head parameters are not float32 after restore")
            rp = getattr(self, "resume_path", None)
            if not rp:
                raise RuntimeError("runner.resume_path is None at setup_training (checkpoint not loaded)")
            side = type(self)._sidecar(str(rp))
            ck = _t.load(side, map_location="cpu", weights_only=False)
            if "height_head" not in ck or not isinstance(ck["height_head"], dict):
                raise RuntimeError(f"sidecar {side} missing 'height_head'")
            for k_, v_ in ck["height_head"].items():
                if not _t.is_tensor(v_) or tuple(v_.shape) != tuple(head_sd[k_].shape):
                    raise RuntimeError(f"sidecar height_head tensor {k_} invalid")
                if not _t.equal(head_sd[k_].detach().cpu().float(), v_.detach().cpu().float()):
                    raise RuntimeError(f"height_head tensor {k_} was not restored from sidecar")
            opt_wm = getattr(self, "opt_wm", None)
            if opt_wm is None:
                raise RuntimeError("runner.opt_wm is None after setup_training")
            adam_state = getattr(getattr(opt_wm, "adam", None), "state", None) or {}
            adam_params = [p_ for g in getattr(getattr(opt_wm, "adam", None), "param_groups", []) for p_ in g["params"]]
            head_ids = {id(p_) for p_ in head_params}
            if not head_ids <= {id(p_) for p_ in adam_params}:
                raise RuntimeError("height_head parameters are missing from opt_wm fused Adam after restore")
            steps: list[float] = []
            for p_ in adam_params:
                st_ = adam_state.get(p_)
                if not isinstance(st_, dict) or "step" not in st_:
                    raise RuntimeError("opt_wm Adam state missing after restore")
                sv = st_["step"]
                steps.append(float(sv.item() if _t.is_tensor(sv) else sv))
                for mk in ("exp_avg", "exp_avg_sq"):
                    mv = st_.get(mk)
                    if not _t.is_tensor(mv) or not bool(_t.isfinite(mv).all().item()):
                        raise RuntimeError(f"opt_wm Adam moment {mk} missing/non-finite after restore")
            if len(adam_params) != AUX_HEAD_ADAM_ENTRIES_EXPECTED or len(steps) != AUX_HEAD_ADAM_ENTRIES_EXPECTED:
                raise RuntimeError(
                    f"opt_wm Adam parameter/state entries {len(adam_params)}/{len(steps)} != {AUX_HEAD_ADAM_ENTRIES_EXPECTED} "
                    "(depth_enc + latent_dec + wm + 4 height_head tensors)"
                )
            wm_batches = int((ck.get("cfg") or {}).get("wm_batches", 10))
            expected_steps = float(wm_batches * int(ck.get("iteration", -1)))
            bad_steps = sorted({s_ for s_ in steps if s_ != expected_steps})
            if not steps or bad_steps:
                raise RuntimeError(f"opt_wm Adam step mismatch after restore: {bad_steps[:6]} != expected {expected_steps}")
            muon = getattr(opt_wm, "muon", None)
            muon_state = getattr(muon, "state", None) or {}
            muon_params = [p_ for g in getattr(muon, "param_groups", []) for p_ in g["params"]] if muon is not None else []
            if not muon_params:
                raise RuntimeError("opt_wm Muon param groups empty after restore")
            for p_ in muon_params:
                st_ = muon_state.get(p_)
                mb = st_.get("momentum_buffer") if isinstance(st_, dict) else None
                if not _t.is_tensor(mb) or not bool(_t.isfinite(mb).all().item()):
                    raise RuntimeError("opt_wm Muon momentum_buffer missing/non-finite after restore")
            actor_linears = [m_ for m_ in self.ac.actor.modules() if isinstance(m_, _t.nn.Linear)]
            actor_in = int(actor_linears[0].in_features)
            if actor_in != 469:
                raise RuntimeError(f"depth actor input width {actor_in} != 469 (405 + 64 latent; no extra actor input)")
            observed["height_head_params"] = n_params
            observed["height_head_restored"] = True
            observed["opt_wm_restored"] = True
            observed["opt_wm_adam_state_entries"] = len(steps)
            observed["opt_wm_adam_step"] = float(steps[0])
            observed["opt_wm_muon_entries"] = len(muon_params)
            observed["actor_in_features"] = actor_in
            observed["aux_merge_verified"] = True
            observed["height_head_calls"] = 0
            observed["height_head_restored"] = True
            observed["opt_wm_adam_count"] = len(steps)
            observed["opt_wm_restored"] = True
            observed["xi_restore_required"] = bool(needs_xi_restore)
            head.register_forward_hook(
                lambda _m, _inp, _out: observed.__setitem__("height_head_calls", int(observed.get("height_head_calls", 0)) + 1)
            )
            return ret

        def _load_sidecar(self, path):
            if needs_xi_restore:
                import torch as _t
                try:
                    _side = type(self)._sidecar(str(path))
                    _ck = _t.load(_side, map_location="cpu", weights_only=False)
                    if _ck.get("xi_mean") is None or _ck.get("xi_scale") is None:
                        raise RuntimeError(f"sidecar {_side} missing xi_mean/xi_scale required for xi restoration")
                    self.mdp.xi_mean = _ck["xi_mean"].to(self.device)
                    self.mdp.xi_scale = _ck["xi_scale"].to(self.device)
                    observed["xi_restored_from_sidecar"] = True
                except Exception as _exc:  # noqa: BLE001
                    observed["xi_restore_error"] = f"{type(_exc).__name__}: {_exc}"
                    raise RuntimeError(
                        f"Phase 3B xi restore failed on variant requiring xi restoration: {type(_exc).__name__}: {_exc}"
                    ) from _exc
            return super()._load_sidecar(path)

    _Phase3BEvalRunner.__name__ = base_cls.__name__
    return _Phase3BEvalRunner


# ---------------------------------------------------------------------------
# Frozen identity & Phase 3B eval matrix enforcement (10 finals + 2 midpoints)
# ---------------------------------------------------------------------------
def build_formal_eval_matrix(protocol_doc: dict[str, Any] | None = None) -> set[tuple[str, str, int, int, int, int]]:
    """Locked Phase 3B eval matrix: (arm, eval_variant, eval_seed, ckpt_iter, episodes, num_envs).

    10 formal eval_4000 runs (robust es42/43/44 + physics_only_clean es42 + clean_f0 es42 per arm;
    12 x 32 = 384 episodes) plus 2 midpoint eval_2000 runs (robust es42; 12 x 8 = 96 episodes).
    Seed-44 TRAINING is not part of this matrix."""
    matrix: set[tuple[str, str, int, int, int, int]] = set()
    for arm in P3B_ARMS:
        for var, es in P3B_FINAL_VARIANTS:
            matrix.add((arm, str(var), int(es), 4000, 32, 384))
        for var, es in P3B_MIDPOINT_VARIANTS:
            matrix.add((arm, str(var), int(es), 2000, 8, 96))
    return matrix


def canonical_eval_out_dir(arm_id: str, eval_variant: str, eval_seed: int, checkpoint_iter: int) -> Path:
    """Canonical Phase 3B eval output directory under ``artifacts/phase3b/T3_eval/``."""
    canonical_arm = ARM_ID_TO_CANONICAL.get(str(arm_id))
    if canonical_arm is None:
        raise ValueError(f"unknown arm_id {arm_id!r}; expected one of {sorted(ARM_ID_TO_CANONICAL)}")
    if int(checkpoint_iter) == 2000:
        return (CANONICAL_T3_EVAL_ROOT / canonical_arm / "eval_2000").resolve()
    return (CANONICAL_T3_EVAL_ROOT / canonical_arm / f"{eval_variant}_es{int(eval_seed)}").resolve()


def validate_canonical_eval_out_dir(
    outdir: Path,
    arm_id: str,
    eval_variant: str,
    eval_seed: int,
    checkpoint_iter: int,
    *,
    smoke: bool = False,
) -> tuple[bool, str | None, Path | None]:
    """D #11: formal eval outputs must be exactly the canonical T3_eval path (no arbitrary subdirs)."""
    if smoke:
        return True, None, None
    try:
        expected = canonical_eval_out_dir(arm_id, eval_variant, eval_seed, checkpoint_iter)
    except ValueError as exc:
        return False, str(exc), None
    raw = Path(outdir)
    ok_sym, sym_err = check_no_symlink_components(Path(os.path.abspath(str(raw))), stop_at=CANONICAL_T3_EVAL_ROOT)
    if not ok_sym:
        return False, sym_err, expected
    if raw.resolve() != expected:
        return False, f"formal Phase 3B eval out_dir {raw.resolve()} must equal canonical {expected}", expected
    return True, None, expected


def _resolve_lock_path(lock_path: Path | None = None) -> Path:
    if lock_path is not None:
        return Path(lock_path).resolve()
    if LOCK_JSON.is_file():
        return LOCK_JSON
    if FROZEN_LOCK_JSON_ALT.is_file():
        return FROZEN_LOCK_JSON_ALT
    return LOCK_JSON


def _resolve_locked_path(p: str) -> Path:
    pp = Path(p)
    return (pp if pp.is_absolute() else (ROOT / pp)).resolve()


def validate_frozen_identity(
    *,
    arm_id: str,
    modality: str,
    train_seed: int | None,
    eval_variant: str,
    eval_seed: int,
    episodes: int,
    clips: list[dict[str, Any]],
    ckpt: Path,
    outdir: Path,
    smoke: bool,
    use_metadata_cache: bool,
    num_envs: int | None = None,
    max_steps: int = EVAL_PROTOCOL["max_steps"],
    protocol_path: Path | None = None,
    require_canonical_outdir: bool = False,
    _allow_smoke_dir_override: Path | None = None,
) -> tuple[list[str], dict[str, Any]]:
    protocol_path = _resolve_lock_path(protocol_path)
    errs: list[str] = []
    info: dict[str, Any] = {"smoke": bool(smoke), "arm_id": arm_id, "lock_path": str(protocol_path)}

    canonical_arm = ARM_ID_TO_CANONICAL.get(str(arm_id))
    if canonical_arm is None:
        errs.append(f"unknown --arm-id {arm_id!r}; expected one of {sorted(ARM_ID_TO_CANONICAL)}")
        return errs, info
    info["canonical_arm"] = canonical_arm
    arm_spec = P3B_ARMS[canonical_arm]
    if str(modality) != "depth":
        errs.append(f"Phase 3B supports depth modality only, got {modality!r}")
    if train_seed is None:
        errs.append(f"--train-seed is required and must equal {arm_spec['train_seed']} for {canonical_arm}")
    elif int(train_seed) != int(arm_spec["train_seed"]):
        errs.append(f"train_seed mismatch for {canonical_arm}: got {train_seed}, locked {arm_spec['train_seed']}")
    if str(eval_variant) not in P3B_ALLOWED_VARIANTS:
        errs.append(f"Phase 3B eval_variant must be one of {P3B_ALLOWED_VARIANTS}, got {eval_variant!r}")
    m = re.match(r"^model_(\d+)\.pt$", ckpt.name)
    if m is None:
        errs.append(f"checkpoint name must match model_<it>.pt, got {ckpt.name}")
        return errs, info
    ckpt_iter = int(m.group(1))
    info["checkpoint_iter"] = ckpt_iter
    eff_num_envs = int(num_envs) if num_envs is not None else (len(clips) * int(episodes))
    info["eff_num_envs"] = eff_num_envs
    if require_canonical_outdir and not smoke:
        ok_c, err_c, exp_c = validate_canonical_eval_out_dir(
            outdir, arm_id, eval_variant, eval_seed, ckpt_iter, smoke=False
        )
        info["canonical_out_dir"] = str(exp_c) if exp_c is not None else None
        info["canonical_out_dir_ok"] = bool(ok_c)
        if not ok_c:
            errs.append(err_c or "non-canonical formal out_dir")

    # Model + sidecar SHA-256 lock
    lock = None
    if protocol_path.is_file():
        try:
            lock = load_json(protocol_path)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"cannot read lock file {protocol_path}: {exc}")
    elif not smoke:
        errs.append(f"locked checkpoint manifest missing: {protocol_path}")
    else:
        info["lock_missing_allowed_smoke"] = True

    locked_entry = None
    if isinstance(lock, dict):
        if lock.get("schema_version") != "phase3b_frozen_checkpoints_v1":
            errs.append(f"unexpected lock schema_version {lock.get('schema_version')!r}")
        arm_lock = (lock.get("arms") or {}).get(canonical_arm) or {}
        if int(arm_lock.get("train_seed", -1)) != int(arm_spec["train_seed"]):
            errs.append(f"lock train_seed mismatch for {canonical_arm}: {arm_lock.get('train_seed')!r} != {arm_spec['train_seed']}")
        if float(arm_lock.get("aux_height_weight", 0.0)) != float(arm_spec["aux_height_weight"]):
            errs.append(f"lock aux_height_weight mismatch for {canonical_arm}: {arm_lock.get('aux_height_weight')!r} != {arm_spec['aux_height_weight']}")
        locked_entry = (arm_lock.get("checkpoints") or {}).get(f"model_{ckpt_iter}.pt")
        if not isinstance(locked_entry, dict):
            if not smoke:
                errs.append(f"checkpoint model_{ckpt_iter}.pt not locked in {protocol_path} for {canonical_arm}")
            locked_entry = None

    model_sha = model_bytes = None
    if not ckpt.is_file():
        errs.append(f"checkpoint missing: {ckpt}")
    else:
        model_bytes = int(ckpt.stat().st_size)
        model_sha = sha256_file(ckpt)
        info["checkpoint_path"] = str(ckpt.resolve())
        info["checkpoint_bytes"] = model_bytes
        info["checkpoint_sha256"] = model_sha
    side = ckpt.with_name("acp_state_" + ckpt.name[len("model_"):])
    info["sidecar_path"] = str(side.resolve())
    side_sha = side_bytes = None
    if not side.is_file():
        errs.append(f"sidecar missing: {side}")
    else:
        side_bytes = int(side.stat().st_size)
        side_sha = sha256_file(side)
        info["sidecar_bytes"] = side_bytes
        info["sidecar_sha256"] = side_sha

    if locked_entry is not None:
        lm = _resolve_locked_path(str(locked_entry.get("model_path", "")))
        ls = _resolve_locked_path(str(locked_entry.get("sidecar_path", "")))
        if ckpt.resolve() != lm:
            errs.append(f"checkpoint path mismatch for {canonical_arm}: got {ckpt.resolve()}, locked {lm}")
        if side.resolve() != ls:
            errs.append(f"sidecar path mismatch for {canonical_arm}: got {side.resolve()}, locked {ls}")
        if model_sha is not None:
            if int(locked_entry.get("model_bytes", -1)) != model_bytes:
                errs.append(f"checkpoint size mismatch for {canonical_arm}: got {model_bytes}, locked {locked_entry.get('model_bytes')}")
            if str(locked_entry.get("model_sha256")) != model_sha:
                errs.append(f"checkpoint SHA-256 mismatch for {canonical_arm}: got {model_sha}, locked {locked_entry.get('model_sha256')}")
        if side_sha is not None:
            if int(locked_entry.get("sidecar_bytes", -1)) != side_bytes:
                errs.append(f"sidecar size mismatch for {canonical_arm}: got {side_bytes}, locked {locked_entry.get('sidecar_bytes')}")
            if str(locked_entry.get("sidecar_sha256")) != side_sha:
                errs.append(f"sidecar SHA-256 mismatch for {canonical_arm}: got {side_sha}, locked {locked_entry.get('sidecar_sha256')}")
        info["locked_model_sha256"] = locked_entry.get("model_sha256")
        info["locked_sidecar_sha256"] = locked_entry.get("sidecar_sha256")

    if use_metadata_cache:
        errs.append("--use-metadata-cache is prohibited in Phase 3B")
    if smoke:
        smoke_root = _allow_smoke_dir_override.resolve() if _allow_smoke_dir_override is not None else PHASE3B_SMOKE_DIR
        try:
            rel_s = outdir.resolve().relative_to(smoke_root)
            if rel_s == Path("."):
                errs.append(f"--smoke --out-dir must be a strict subdirectory under {smoke_root}")
        except ValueError:
            errs.append(f"--smoke --out-dir {outdir.resolve()} must be strictly under {smoke_root}")
    else:
        matrix = build_formal_eval_matrix()
        info["formal_matrix_size"] = len(matrix)
        key = (canonical_arm, str(eval_variant), int(eval_seed), int(ckpt_iter), int(episodes), int(eff_num_envs))
        info["matrix_key"] = list(key)
        if key not in matrix:
            errs.append(
                f"formal eval {key} is NOT in the locked Phase 3B matrix "
                "(10 eval_4000 finals: robust es42/43/44 + physics_only_clean es42 + clean_f0 es42 x 12x32=384; "
                "2 eval_2000 midpoints: robust es42 x 12x8=96)"
            )
        if int(max_steps) != 2500:
            errs.append(f"formal eval requires max_steps == 2500 (got {max_steps})")
        manifest = load_json(MANIFEST)
        locked_12 = {int(c["motion_id"]) for c in (list(manifest.get("train_clips", [])) + list(manifest.get("unseen_clips", [])))}
        got_ids = {int(c["motion_id"]) for c in clips}
        if len(clips) != 12 or got_ids != locked_12:
            errs.append(f"formal eval requires all 12 locked clips (got {sorted(got_ids)})")
    return errs, info


# ---------------------------------------------------------------------------
# s0 initial-state fingerprint helper
# ---------------------------------------------------------------------------
def compute_s0_fingerprint(
    init_qpos: np.ndarray,
    init_qvel: np.ndarray,
    episode_motion_id: np.ndarray,
    episode_index: np.ndarray,
) -> dict[str, Any]:
    qpos = np.ascontiguousarray(init_qpos, dtype=np.float32)
    qvel = np.ascontiguousarray(init_qvel, dtype=np.float32)
    mids = np.ascontiguousarray(episode_motion_id, dtype=np.int64)
    ep_idx = np.ascontiguousarray(episode_index, dtype=np.int64)
    order = np.lexsort((ep_idx, mids))
    qpos_s = qpos[order]
    qvel_s = qvel[order]

    def _stats(arr: np.ndarray) -> dict[str, Any]:
        return {
            "shape": list(arr.shape),
            "sha256_f32_le": sha256_bytes(arr.astype("<f4", copy=False).tobytes()),
            "min": float(np.min(arr)) if arr.size else None,
            "max": float(np.max(arr)) if arr.size else None,
            "mean": float(np.mean(arr)) if arr.size else None,
            "std": float(np.std(arr)) if arr.size else None,
            "l2_norm": float(np.linalg.norm(arr.astype(np.float64))) if arr.size else None,
        }

    per_clip: dict[str, Any] = {}
    for mid in sorted(set(int(x) for x in mids.tolist())):
        mask = mids[order] == mid
        per_clip[str(mid)] = {
            "episodes": int(mask.sum()),
            "init_qpos_sha256": sha256_bytes(qpos_s[mask].astype("<f4", copy=False).tobytes()),
            "init_qvel_sha256": sha256_bytes(qvel_s[mask].astype("<f4", copy=False).tobytes()),
            "init_qpos_l2_norm": float(np.linalg.norm(qpos_s[mask].astype(np.float64))),
            "init_qvel_l2_norm": float(np.linalg.norm(qvel_s[mask].astype(np.float64))),
        }

    return {
        "schema_version": "phase3b_s0_fingerprint_v1",
        "episode_sort_key": ["motion_id", "episode"],
        "episodes_total": int(len(order)),
        "init_qpos": _stats(qpos_s),
        "init_qvel": _stats(qvel_s),
        "per_clip": per_clip,
    }


# ---------------------------------------------------------------------------
# Reversible in-memory patch of eval_tracker.main (passive capture only)
# ---------------------------------------------------------------------------
_O_SELECTED = "    selected = [k for k, n in enumerate(names) if re.search(args.clip_regex, n)]\n"
_N_SELECTED = _O_SELECTED + (
    "    _p3a_rec.on_ready(env=env, vec=vec, runner=runner, start=start, mb=mb, mdp=mdp, reader=reader, motion=motion, names=names, families=families, selected=selected, args=args, noise=noise, agent_cfg=agent, device=device)\n"
)
_O_BATCH = (
    "        if len(batch) * E < N:\n"
    "            reset_cohort(torch.arange(len(batch) * E, N, device=device), batch[0])  # the idle envs run along and are ignored\n"
    "        obs, _ = vec.get_observations()\n"
)
_N_BATCH = _O_BATCH + (
    "        _p3a_rec.on_batch_begin(batch=batch, first=first, env_clip=env_clip, active=active, E=E, N=N, env=env, motion=motion, mb=mb, mdp=mdp, reader=reader)\n"
)
_O_PRE = "            S0 = reader.state()\n"
_N_PRE = _O_PRE + (
    "            _p3a_rec.on_pre_state(S0=S0, obs=obs, steps=steps, active=active, env_clip=env_clip, env=env, reader=reader, motion=motion, mb=mb, mdp=mdp)\n"
)
_O_NOISE = "            a = torch.clamp(a + noise * torch.randn_like(a), -20, 20)\n"
_N_NOISE = (
    "            _p3a_a_pre = a\n"
    "            _p3a_a_eps = torch.randn_like(a)\n"
    "            a = torch.clamp(_p3a_a_pre + noise * _p3a_a_eps, -20, 20)\n"
    "            _p3a_rec.on_action(a=a, a_pre=_p3a_a_pre, a_eps=_p3a_a_eps, steps=steps, active=active, env_clip=env_clip)\n"
)
_O_DONE = "            tm = env.termination_manager\n            done = tm.dones | bad\n            if done.any():\n"
_N_DONE = (
    "            tm = env.termination_manager\n"
    "            done = tm.dones | bad\n"
    "            _p3a_rec.on_post_step(steps=steps, active=active, env_clip=env_clip, S0=S0, S1=S1, f1=f1, phase1=phase1, origin1=origin1, c=c, xy=xy, maxxy=maxxy, maxdev=maxdev, err=err, a=a, done=done, bad=bad, env=env, tm=tm, motion=motion, mb=mb, reader=reader, mdp=mdp)\n"
    "            if done.any():\n"
)
_O_END = '        print(f"batch {first // per_batch + 1} of {-(-len(selected) // per_batch)}: {steps} steps, unfinished {int(active.sum())}", flush=True)\n'
_N_END = _O_END + "        _p3a_rec.on_batch_end(steps=steps, active=active, batch=batch, first=first)\n"

REPLACEMENTS = (
    (_O_SELECTED, _N_SELECTED),
    (_O_BATCH, _N_BATCH),
    (_O_PRE, _N_PRE),
    (_O_NOISE, _N_NOISE),
    (_O_DONE, _N_DONE),
    (_O_END, _N_END),
)


def extract_main(source: str) -> str:
    start = source.index("\ndef main() -> None:\n")
    end = source.index("\n\nif __name__")
    return source[start + 1:end]


def build_patch_proof(upstream_path: Path = EVAL_TRACKER) -> tuple[str, str, dict[str, Any]]:
    full = Path(upstream_path).read_text(encoding="utf-8")
    file_sha = sha256_bytes(full.encode("utf-8"))
    if file_sha != UPSTREAM_SHA256:
        raise RuntimeError(f"upstream eval_tracker.py hash changed: {file_sha} != {UPSTREAM_SHA256}")
    main_src = extract_main(full)
    patched = main_src
    for old, new in REPLACEMENTS:
        cnt = patched.count(old)
        if cnt != 1:
            raise RuntimeError(f"anchor count {cnt} != 1 in eval_tracker.main: {old[:90]!r}")
        patched = patched.replace(old, new, 1)
    restored = patched
    for old, new in reversed(REPLACEMENTS):
        cnt = restored.count(new)
        if cnt != 1:
            raise RuntimeError(f"reverse anchor count {cnt} != 1: {new[:90]!r}")
        restored = restored.replace(new, old, 1)
    if restored != main_src:
        raise RuntimeError("strip(apply(main)) != original main source")
    compile(patched, "eval_tracker.main.phase3b_capture.py", "exec")
    return main_src, patched, {
        "upstream_path": str(upstream_path),
        "upstream_sha256": file_sha,
        "main_sha256": sha256_bytes(main_src.encode()),
        "patched_main_sha256": sha256_bytes(patched.encode()),
        "replacements": len(REPLACEMENTS),
        "strip_equals_original": True,
        "scoring_lines_unchanged": True,
    }


# ---------------------------------------------------------------------------
# Clip metadata helpers
# ---------------------------------------------------------------------------
def load_clip_metadata(clips_filter: list[int] | None = None) -> list[dict[str, Any]]:
    m = load_json(MANIFEST)
    all_clips = list(m.get("train_clips", [])) + list(m.get("unseen_clips", []))
    if len(all_clips) != 12:
        raise RuntimeError(f"expected 12 clips in manifest, got {len(all_clips)}")
    if not clips_filter:
        return all_clips
    by_id = {int(c["motion_id"]): c for c in all_clips}
    wanted = [int(x) for x in clips_filter]
    missing = [x for x in wanted if x not in by_id]
    if missing:
        raise ValueError(f"unknown motion_id(s) not in locked 12-clip manifest: {missing}")
    seen: set[int] = set()
    out = []
    for x in wanted:
        if x not in seen:
            seen.add(x)
            out.append(by_id[x])
    return out


def build_clip_regex(clips: list[dict[str, Any]]) -> str:
    return "^(?:" + "|".join(re.escape(str(c["motion_name"])) for c in clips) + ")$"


# ---------------------------------------------------------------------------
# Passive capture recorder (depth & height, s0 fingerprint + s0_states.npz)
# ---------------------------------------------------------------------------
BASE_STEP_FEATURES = (
    ("qpos", "float32", None),
    ("qvel", "float32", None),
    ("f_pre", "int64", ()),
    ("frame_local_pre", "int32", ()),
    ("clip_id_pre", "int32", ()),
    ("f1", "int64", ()),
    ("frame_local1", "int32", ()),
    ("clip_id1", "int32", ()),
    ("a_applied", "float32", None),
    ("a_prev_pre", "float32", None),
    ("xi_dyn_pre", "float32", (24,)),
    ("pelvis_err", "float32", (3,)),
    ("xy", "float32", ()),
    ("maxxy_run", "float32", ()),
    ("maxdev_run", "float32", ()),
    ("ref_link_pos", "float32", None),
    ("meas_link_pos", "float32", None),
    ("dones", "bool", ()),
    ("bad", "bool", ()),
    ("reset_terminated", "bool", ()),
    ("reset_time_outs", "bool", ()),
    ("first_done_active", "bool", ()),
    ("ref_flag", "bool", None),
    ("meas_flag", "bool", None),
    ("term_flags", "bool", None),
)
DEPTH_STEP_FEATURES = (
    ("depth_frame_u8", "uint8", (20, 30)),
    ("depth_delay_u8", "uint8", ()),
)


class EvalCaptureRecorder:
    def __init__(
        self,
        outdir: Path,
        *,
        arm_id: str,
        modality: str,
        checkpoint: str,
        eval_seed: int,
        eval_variant: str,
        expected_clips: list[dict[str, Any]],
        train_seed: int | None = None,
        save_full_capture: bool = True,
    ):
        self.outdir = Path(outdir)
        self.arm_id = str(arm_id)
        self.modality = str(modality)
        self.is_depth = modality == "depth"
        self.checkpoint = str(checkpoint)
        self.eval_seed = int(eval_seed)
        self.train_seed = train_seed
        self.eval_variant = str(eval_variant)
        self.expected_clips = list(expected_clips)
        self.save_full_capture = bool(save_full_capture)
        self.step_features = BASE_STEP_FEATURES + (DEPTH_STEP_FEATURES if self.is_depth else ())
        self.variant_snapshot: dict[str, Any] | None = None
        self.s0_fingerprint: dict[str, Any] | None = None
        self.ready = False
        self.batch_idx = -1
        self.errors: list[str] = []
        self.chunks: dict[str, list] = {name: [] for name, _, _ in self.step_features}
        self.active_dense = None
        self.ep_col_of_env = None
        self.batch_steps: list[dict[str, Any]] = []
        self.unfinished_ep_cols: list[int] = []
        self.init: dict[str, np.ndarray] = {}
        self.term_names: list[str] = []
        self._t0 = time.time()
        self.step_feature_shape: dict[str, tuple] = {}

    def on_ready(self, *, env, vec, runner, start, mb, mdp, reader, motion, names, families, selected, args, noise, agent_cfg, device):
        self.N = int(env.num_envs)
        self.T = int(args.max_steps)
        self.E = int(args.episodes)
        self.selected = [int(x) for x in selected]
        self.names = list(names)
        self.families = list(families)
        self.args = args
        self.noise = float(noise)
        by_name = {str(c["motion_name"]): c for c in self.expected_clips}
        if len(self.selected) != len(self.expected_clips):
            raise RuntimeError(f"clip-regex selected {len(self.selected)} clips, expected {len(self.expected_clips)}")
        self.selected_meta = []
        for k in self.selected:
            nm = names[k]
            if nm not in by_name:
                raise RuntimeError(f"selected clip {k} ({nm!r}) not in expected clip set")
            m = dict(by_name[nm])
            m["clip_index"] = int(k)
            self.selected_meta.append(m)
        if {int(m["motion_id"]) for m in self.selected_meta} != {int(c["motion_id"]) for c in self.expected_clips}:
            raise RuntimeError("selected motion_ids mismatch expected clip set")

        self.E_total = len(self.selected) * self.E
        self.clip_rank_of_clip = {k: i for i, k in enumerate(self.selected)}
        self.term_manager = env.termination_manager
        self.term_names = list(self.term_manager.active_terms)
        self.get_up_by_clip = {k: (families[k] == "get_up") for k in self.selected}
        robot = env.scene["robot"]
        idx = robot.indexing
        self.robot_index = {
            "free_q": np.asarray(idx.free_joint_q_adr.detach().cpu().numpy(), dtype=np.int64).reshape(-1),
            "free_v": np.asarray(idx.free_joint_v_adr.detach().cpu().numpy(), dtype=np.int64).reshape(-1),
            "joint_q": np.asarray(idx.joint_q_adr.detach().cpu().numpy(), dtype=np.int64).reshape(-1),
            "joint_v": np.asarray(idx.joint_v_adr.detach().cpu().numpy(), dtype=np.int64).reshape(-1),
        }
        self.nq = int(env.sim.data.qpos.shape[1])
        self.nv = int(env.sim.data.qvel.shape[1])
        self.nu = int(env.sim.data.ctrl.shape[1])
        self.n_act = int(env.action_manager.total_action_dim)
        self.step_feature_shape = {name: tuple(shp) for name, _, shp in self.step_features if shp is not None}
        self.step_feature_shape.update({
            "qpos": (self.nq,), "qvel": (self.nv,), "a_applied": (self.n_act,), "a_prev_pre": (self.n_act,),
            "ref_link_pos": (9, 3), "meas_link_pos": (9, 3), "ref_flag": (9,), "meas_flag": (9,),
            "term_flags": (len(self.term_names),),
        })
        self.active_dense = np.zeros((self.T, self.E_total), dtype=bool)
        self.ep_meta_rows = []
        for rank, m in enumerate(self.selected_meta):
            for j in range(self.E):
                self.ep_meta_rows.append({
                    "episode_col": rank * self.E + j,
                    "clip_index": int(m["clip_index"]),
                    "clip_rank": int(rank),
                    "episode": int(j),
                    "motion_id": int(m["motion_id"]),
                    "motion_name": str(m["motion_name"]),
                    "split": str(m.get("split", "train")),
                    "tier": str(m.get("tier", "")),
                    "num_frames_runtime": int(m["num_frames_runtime"]),
                })

        def al(name: str, shape: tuple, dtype: Any) -> None:
            self.init[name] = np.zeros((self.E_total,) + tuple(shape), dtype=dtype)

        al("init_motion_id", (), np.int64)
        al("init_frame", (), np.int64)
        al("init_frame_local", (), np.int64)
        al("init_phase", (), np.float32)
        al("init_origin", (3,), np.float32)
        al("init_goal", (5,), np.float32)
        al("init_qpos", (self.nq,), np.float32)
        al("init_qvel", (self.nv,), np.float32)
        al("init_ref_link_pos", (9, 3), np.float32)
        al("init_meas_link_pos", (9, 3), np.float32)
        al("init_xi_dyn", (24,), np.float32)
        al("init_ref_flag", (9,), np.bool_)
        al("init_meas_flag", (9,), np.bool_)
        self.init["init_xi_static"] = np.zeros((self.E_total, 0), dtype=np.float32)
        self.static_arrays = {
            "idx_free_q": self.robot_index["free_q"],
            "idx_free_v": self.robot_index["free_v"],
            "idx_joint_q": self.robot_index["joint_q"],
            "idx_joint_v": self.robot_index["joint_v"],
        }
        try:
            self.static_arrays["xi_mean"] = np.asarray(mdp.xi_mean.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
            self.static_arrays["xi_scale"] = np.asarray(mdp.xi_scale.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
        except Exception:  # noqa: BLE001
            pass

        built_pipeline = None
        if self.is_depth:
            cam = env.scene["camera"]
            built_pipeline = [type(x).__name__ for x in (getattr(cam, "noise_pipeline", None) or ())]
        snap = snapshot_variant_flags(env.cfg, self.modality, self.noise, built_camera_pipeline=built_pipeline)
        errs = verify_variant_snapshot(snap, self.modality, self.eval_variant)
        if errs:
            raise RuntimeError("Phase 3B eval variant runtime assertion failed: " + " | ".join(errs))
        self.variant_snapshot = snap
        self.ready = True
        print(
            f"[P3B_EVAL] ready arm={self.arm_id} modality={self.modality} variant={self.eval_variant} "
            f"eval_seed={self.eval_seed} N={self.N} E={self.E} clips={len(self.selected)}",
            flush=True,
        )

    def _active_idx(self, active):
        cols = self.ep_col_of_env
        if cols is None:
            return None, None
        mask = active & (cols >= 0)
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return None, None
        return idx, cols[idx]

    def _put(self, name, t, cols, values):
        vals = np.asarray(values.detach().cpu().numpy() if hasattr(values, "detach") else values)
        self.chunks[name].append((int(t), np.asarray(cols, dtype=np.int64), vals))

    def _put_tensor(self, name, t, idx, cols, src):
        shp = self.step_feature_shape.get(name, None)
        vals = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
        vals = np.asarray(vals)
        if vals.ndim >= 1 and len(cols) == 1 and vals.shape[0] == 1:
            vals = vals[0]
        target = (len(cols),) + (() if shp is None else shp)
        if vals.shape != target:
            if vals.size == int(np.prod(target)):
                vals = vals.reshape(target)
            else:
                raise RuntimeError(f"capture {name}: shape {vals.shape} != {target}")
        self.chunks[name].append((int(t), np.asarray(cols, dtype=np.int64), vals))

    def _capture_depth(self, env, idx, cols_np, t):
        from instinct_mj.rl.acp.vision import quantize_depth, read_camera_noised_frame, read_depth_delay

        cam = env.scene["camera"]
        df_noisy = quantize_depth(read_camera_noised_frame(cam))[idx].to("cpu").numpy()
        dd = read_depth_delay(env)[idx].to("cpu").numpy()
        self._put_tensor("depth_frame_u8", t, idx, cols_np, df_noisy)
        self._put_tensor("depth_delay_u8", t, idx, cols_np, dd)

    def on_batch_begin(self, *, batch, first, env_clip, active, E, N, env, motion, mb, mdp, reader):
        import torch

        self.batch_idx += 1
        cols_np = np.full((self.N,), -1, dtype=np.int64)
        for i, k in enumerate([int(x) for x in batch]):
            if k not in self.clip_rank_of_clip:
                continue
            rank = self.clip_rank_of_clip[k]
            for j in range(self.E):
                e = i * self.E + j
                if e < self.N:
                    cols_np[e] = rank * self.E + j
        self.ep_col_of_env = torch.as_tensor(cols_np, dtype=torch.long, device=env.device)
        ep_cols = np.flatnonzero(cols_np >= 0)
        if ep_cols.size == 0:
            return
        env_idx = torch.as_tensor(ep_cols, dtype=torch.long, device=env.device)
        ep_col = cols_np[ep_cols]
        data = env.sim.data
        S0 = reader.state()
        f0, ph0, orig0 = motion.current_frame()
        mid = mb.assigned_env_motion_selection[env_idx].to(torch.long).cpu().numpy()
        f0_np = f0[env_idx].cpu().numpy()
        ph0_np = ph0[env_idx].cpu().numpy()
        orig0_np = orig0[env_idx].cpu().numpy()
        clip_start = motion.clip_start.cpu().numpy()
        clip_id_np = motion.clip_id.cpu().numpy()
        local0 = f0_np - clip_start[clip_id_np[f0_np]]
        xi_static = reader.static_context(mdp)[env_idx].cpu().numpy()
        if self.init["init_xi_static"].shape[1] == 0:
            self.init["init_xi_static"] = np.zeros((self.E_total, xi_static.shape[1]), dtype=np.float32)
        self.init["init_motion_id"][ep_col] = mid
        self.init["init_frame"][ep_col] = f0_np
        self.init["init_frame_local"][ep_col] = local0
        self.init["init_phase"][ep_col] = ph0_np
        self.init["init_origin"][ep_col] = orig0_np
        self.init["init_goal"][ep_col] = reader.goal(float(motion.framerate))[env_idx].cpu().numpy()
        self.init["init_qpos"][ep_col] = data.qpos[env_idx].cpu().numpy()
        self.init["init_qvel"][ep_col] = data.qvel[env_idx].cpu().numpy()
        self.init["init_ref_link_pos"][ep_col] = (motion.link_p[f0][env_idx] + orig0[env_idx].unsqueeze(1)).cpu().numpy()
        self.init["init_meas_link_pos"][ep_col] = mdp.kin.forward(*S0)[0][env_idx].cpu().numpy()
        self.init["init_xi_dyn"][ep_col] = reader.dynamic_context()[env_idx].cpu().numpy()
        self.init["init_xi_static"][ep_col] = xi_static
        self.init["init_ref_flag"][ep_col] = motion.flag(f0, ph0)[env_idx].cpu().numpy()
        self.init["init_meas_flag"][ep_col] = reader.contact()[env_idx].cpu().numpy() > 0.5
        exp_mids = np.asarray([int(self.selected_meta[int(ep) // self.E]["motion_id"]) for ep in ep_col.tolist()], dtype=np.int64)
        if not np.array_equal(mid.astype(np.int64), exp_mids):
            raise RuntimeError(f"batch init motion id mismatch: got {mid.tolist()[:6]} expected {exp_mids.tolist()[:6]}")

    def on_pre_state(self, *, S0, obs, steps, active, env_clip, env, reader, motion, mb, mdp):
        if not self.ready:
            return
        idx, cols = self._active_idx(active)
        if idx is None:
            return
        t = int(steps)
        cols_np = cols.cpu().numpy()
        self.active_dense[t, cols_np] = True
        f0, _, _ = motion.current_frame()
        cid = motion.clip_id[f0]
        local = (f0 - motion.clip_start[cid]).long()
        self._put_tensor("f_pre", t, idx, cols_np, f0[idx].long())
        self._put_tensor("frame_local_pre", t, idx, cols_np, local[idx].int())
        self._put_tensor("clip_id_pre", t, idx, cols_np, cid[idx].int())
        self._put_tensor("xi_dyn_pre", t, idx, cols_np, reader.dynamic_context()[idx].to("cpu").float())
        self._put_tensor("a_prev_pre", t, idx, cols_np, reader.last_action()[idx].to("cpu").float())
        if self.is_depth:
            self._capture_depth(env, idx, cols_np, t)

    def on_action(self, *, a, a_pre, a_eps, steps, active, env_clip):
        if not self.ready:
            return
        idx, cols = self._active_idx(active)
        if idx is None:
            return
        self._put_tensor("a_applied", int(steps), idx, cols.cpu().numpy(), a[idx].to("cpu").float())

    def on_post_step(self, *, steps, active, env_clip, S0, S1, f1, phase1, origin1, c, xy, maxxy, maxdev, err, a, done, bad, env, tm, motion, mb, reader, mdp):
        import torch

        if not self.ready:
            return
        idx, cols = self._active_idx(active)
        if idx is None:
            return
        t = int(steps) - 1
        cols_np = cols.cpu().numpy()
        data = env.sim.data
        self._put_tensor("qpos", t, idx, cols_np, data.qpos[idx].to("cpu").float())
        self._put_tensor("qvel", t, idx, cols_np, data.qvel[idx].to("cpu").float())
        cid = motion.clip_id[f1]
        local1 = (f1 - motion.clip_start[cid]).long()
        self._put_tensor("f1", t, idx, cols_np, f1[idx].long())
        self._put_tensor("frame_local1", t, idx, cols_np, local1[idx].int())
        self._put_tensor("clip_id1", t, idx, cols_np, cid[idx].int())
        self._put_tensor("ref_link_pos", t, idx, cols_np, (motion.link_p[f1][idx] + origin1[idx].unsqueeze(1)).cpu().float())
        self._put_tensor("meas_link_pos", t, idx, cols_np, mdp.kin.forward(*S1)[0][idx].cpu().float())
        self._put("ref_flag", t, cols_np, motion.flag(f1, phase1)[idx].cpu().numpy())
        self._put("meas_flag", t, cols_np, c[idx].cpu().numpy() > 0.5)
        tf = torch.stack([tm.get_term(n).bool() for n in self.term_names], dim=-1)[idx].cpu().numpy()
        self._put("term_flags", t, cols_np, tf)
        self._put_tensor("dones", t, idx, cols_np, done[idx].to("cpu").bool())
        self._put_tensor("bad", t, idx, cols_np, bad[idx].to("cpu").bool())
        self._put_tensor("reset_terminated", t, idx, cols_np, env.reset_terminated[idx].to("cpu").bool())
        self._put_tensor("reset_time_outs", t, idx, cols_np, env.reset_time_outs[idx].to("cpu").bool())
        self._put_tensor("first_done_active", t, idx, cols_np, (done & active)[idx].to("cpu").bool())
        self._put_tensor("xy", t, idx, cols_np, xy[idx].to("cpu").float())
        self._put_tensor("maxxy_run", t, idx, cols_np, maxxy[idx].to("cpu").float())
        self._put_tensor("maxdev_run", t, idx, cols_np, maxdev[idx].to("cpu").float())
        self._put_tensor("pelvis_err", t, idx, cols_np, (S1[0][idx] - mdp.reference_state(f1, origin1)[0][idx]).to("cpu").float())

    def on_batch_end(self, *, steps, active, batch, first):
        if not self.ready:
            return
        self.batch_steps.append({"first": int(first), "batch": [int(x) for x in batch], "steps": int(steps)})
        idx, cols = self._active_idx(active)
        if idx is not None:
            self.unfinished_ep_cols.extend(int(x) for x in cols.cpu().tolist())

    def assemble(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        T_used = max([b["steps"] for b in self.batch_steps] + [0])
        if T_used <= 0:
            raise RuntimeError("no steps captured")
        arrays: dict[str, np.ndarray] = {"active": self.active_dense[:T_used].copy()}
        for name, dtype, shape in self.step_features:
            shp = self.step_feature_shape.get(name, shape)
            if shp is None:
                shp = ()
            dt = np.bool_ if dtype == "bool" else np.dtype(dtype)
            arr = np.zeros((T_used, self.E_total) + tuple(shp), dtype=dt)
            for t, cols, vals in self.chunks[name]:
                arr[t, cols] = vals
            arrays[name] = arr
        for k, v in self.init.items():
            arrays[k] = v
        for k, v in self.static_arrays.items():
            arrays[k] = v
        meta = {
            "schema_version": "phase3b_eval_capture_v1",
            "arm_id": self.arm_id,
            "modality": self.modality,
            "task": TASKS[self.modality],
            "checkpoint": self.checkpoint,
            "train_seed": self.train_seed,
            "eval_seed": self.eval_seed,
            "eval_variant": self.eval_variant,
            "variant_snapshot": self.variant_snapshot,
            "num_envs": int(self.N),
            "episodes_per_clip": int(self.E),
            "max_steps_arg": int(self.T),
            "T_used": int(T_used),
            "E_total": int(self.E_total),
            "selected_clip_indices": list(self.selected),
            "selected_clips": [
                {
                    "clip_rank": r,
                    "clip_index": int(m["clip_index"]),
                    "motion_id": int(m["motion_id"]),
                    "motion_name": m["motion_name"],
                    "split": m.get("split"),
                    "tier": m.get("tier"),
                    "num_frames_runtime": int(m["num_frames_runtime"]),
                }
                for r, m in enumerate(self.selected_meta)
            ],
            "episodes": self.ep_meta_rows,
            "term_names": list(self.term_names),
            "families": {str(k): self.families[k] for k in self.selected},
            "get_up_by_clip": {str(k): bool(v) for k, v in self.get_up_by_clip.items()},
            "thresholds": {**EVAL_PROTOCOL, "noise": float(self.noise)},
            "batches": self.batch_steps,
            "unfinished_env_slots": list(self.unfinished_ep_cols),
            "dims": {"nq": self.nq, "nv": self.nv, "nu": self.nu, "n_act": self.n_act, "n_contacts": 9},
            "errors": list(self.errors),
            "wall_s_since_ready": time.time() - self._t0,
        }
        return arrays, meta

    def save(self) -> dict[str, Any]:
        arrays, meta = self.assemble()
        out = self.outdir
        out.mkdir(parents=True, exist_ok=True)
        threshold = {**EVAL_PROTOCOL, "noise": float(self.noise)}
        episodes, clip_rows, overall, splits = analyze_capture_arrays(arrays, meta, self.selected_meta, threshold)
        native_path = out / "robust_eval.json"
        native = load_json(native_path) if native_path.is_file() else None
        validation = validate_summary_vs_native(clip_rows, overall, native) if native is not None else {"ok": False, "errors": ["robust_eval.json missing"]}
        if int(overall.get("unfinished_total", 0)) != 0:
            validation["ok"] = False
            validation.setdefault("errors", []).append(f"unfinished_total={overall.get('unfinished_total')} != 0")

        ep_mids = np.asarray([e["motion_id"] for e in episodes], dtype=np.int64)
        ep_cidx = np.asarray([e["clip_index"] for e in episodes], dtype=np.int64)
        ep_idx = np.asarray([e["episode"] for e in episodes], dtype=np.int64)

        arrays["episode_motion_id"] = ep_mids
        arrays["episode_clip_index"] = ep_cidx
        arrays["episode_index"] = ep_idx
        arrays["episode_frames_survived"] = np.asarray([e["frames_survived"] for e in episodes], dtype=np.int64)
        arrays["episode_progress"] = np.asarray([e["progress"] for e in episodes], dtype=np.float32)
        arrays["episode_survive"] = np.asarray([e["survive"] for e in episodes], dtype=np.bool_)
        arrays["episode_success"] = np.asarray([e["success"] for e in episodes], dtype=np.bool_)
        arrays["episode_strict_success"] = np.asarray([e["strict_success"] for e in episodes], dtype=np.bool_)
        arrays["episode_max_xy"] = np.asarray([e["max_xy"] for e in episodes], dtype=np.float32)
        arrays["episode_label_agreement"] = np.asarray([e["label_agreement"] for e in episodes], dtype=np.float32)
        arrays["episode_unfinished"] = np.asarray([e["unfinished"] for e in episodes], dtype=np.bool_)

        s0_fp = compute_s0_fingerprint(arrays["init_qpos"], arrays["init_qvel"], ep_mids, ep_idx)
        self.s0_fingerprint = s0_fp
        meta["s0_fingerprint"] = s0_fp

        s0_path = out / "s0_states.npz"
        safe_savez_compressed(
            s0_path,
            init_qpos=arrays["init_qpos"],
            init_qvel=arrays["init_qvel"],
            init_motion_id=arrays["init_motion_id"],
            init_frame=arrays["init_frame"],
            init_frame_local=arrays["init_frame_local"],
            init_origin=arrays["init_origin"],
            motion_ids=ep_mids,
            ep_idx=ep_idx,
            clip_index=ep_cidx,
        )
        meta["s0_states_npz_sha256"] = sha256_file(s0_path)
        meta["s0_states_npz_bytes"] = int(s0_path.stat().st_size)

        if self.save_full_capture:
            npz_path = out / "capture.npz"
            safe_savez_compressed(npz_path, **arrays)
            meta["capture_npz_sha256"] = sha256_file(npz_path)
            meta["capture_npz_bytes"] = int(npz_path.stat().st_size)
            capture_npz_str: str | None = str(npz_path)
        else:
            meta["capture_npz_sha256"] = None
            meta["capture_npz_bytes"] = 0
            capture_npz_str = None

        atomic_json(out / "capture_meta.json", meta)
        write_per_episode(out, episodes)
        atomic_json(out / "per_episode.json", _json_clean({
            "schema_version": "phase3b_per_episode_v1",
            "arm_id": self.arm_id,
            "modality": self.modality,
            "train_seed": self.train_seed,
            "eval_seed": self.eval_seed,
            "eval_variant": self.eval_variant,
            "episodes": episodes,
            "validation": validation,
            "thresholds": threshold,
        }))
        summary = _json_clean({
            "schema_version": "phase3b_eval_summary_v1",
            "arm_id": self.arm_id,
            "modality": self.modality,
            "task": TASKS[self.modality],
            "checkpoint": self.checkpoint,
            "train_seed": self.train_seed,
            "eval_seed": self.eval_seed,
            "eval_variant": self.eval_variant,
            "variant_snapshot": self.variant_snapshot,
            "s0_fingerprint": s0_fp,
            "episodes_per_clip": int(self.E),
            "num_envs": int(self.N),
            "max_steps": int(self.T),
            "thresholds": threshold,
            "clips": clip_rows,
            "overall": overall,
            "splits": splits,
            "capture": {
                "T_used": int(meta["T_used"]),
                "episodes_total": len(episodes),
                "npz_sha256": meta["capture_npz_sha256"],
                "npz_bytes": meta["capture_npz_bytes"],
                "s0_states_npz_sha256": meta["s0_states_npz_sha256"],
                "s0_states_npz_bytes": meta["s0_states_npz_bytes"],
            },
            "validation": validation,
            "generated_at": now_iso(),
        })
        atomic_json(out / "eval_summary.json", summary)
        atomic_json(out / "output_validation.json", _json_clean({
            "ok": bool(validation.get("ok")),
            "errors": validation.get("errors", []),
            "clips_checked": validation.get("clips_checked"),
            "unfinished_total": int(overall.get("unfinished_total", 0)),
            "overall_recomputed": overall,
            "capture_npz_bytes": meta["capture_npz_bytes"],
            "s0_states_npz_bytes": meta["s0_states_npz_bytes"],
            "s0_states_npz_sha256": meta["s0_states_npz_sha256"],
            "ts": now_iso(),
        }))
        return {
            "capture_npz": capture_npz_str,
            "capture_bytes": int(meta["capture_npz_bytes"]),
            "capture_sha256": meta["capture_npz_sha256"],
            "s0_states_npz": str(s0_path),
            "s0_states_bytes": int(meta["s0_states_npz_bytes"]),
            "s0_states_sha256": meta["s0_states_npz_sha256"],
            "s0_fingerprint": s0_fp,
            "validation_ok": bool(validation.get("ok")),
            "validation_errors": validation.get("errors", []),
            "unfinished_total": int(overall.get("unfinished_total", 0)),
            "T_used": int(meta["T_used"]),
            "errors": list(self.errors),
        }


# ---------------------------------------------------------------------------
# Scoring helpers (mirrors unmodified eval_tracker.py & Phase 2B CSV format)
# ---------------------------------------------------------------------------
PER_EPISODE_CSV_HEADER = [
    "motion_id", "clip", "split", "episode", "frames_survived", "num_frames_runtime",
    "progress", "survive", "success", "strict_success", "label_agreement", "max_xy",
    "termination_reason", "unfinished",
]


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _median_float(vals: list[float]) -> float:
    return float(np.median(np.asarray(vals, dtype=np.float32))) if vals else float("nan")


def analyze_capture_arrays(arrays: dict[str, Any], meta: dict[str, Any], clip_meta: list[dict[str, Any]], threshold: dict[str, Any]):
    E_total = int(meta["E_total"])
    term_names = list(meta["term_names"])
    idx_exh = term_names.index("dataset_exhausted") if "dataset_exhausted" in term_names else None
    idx_to = term_names.index("time_out") if "time_out" in term_names else None
    get_up_by_clip = {int(k): bool(v) for k, v in (meta.get("get_up_by_clip") or {}).items()}
    xy_end = float(threshold.get("xy_end", 0.5))
    xy_max = float(threshold.get("xy_max", 1.0))
    z_end = float(threshold.get("z_end", 0.1))
    strict_eps = float(threshold.get("strict_eps", 0.35))
    ep_meta_by_col = {int(e["episode_col"]): e for e in meta["episodes"]}
    episodes = []
    for ep in range(E_total):
        em = ep_meta_by_col[ep]
        clip_index = int(em["clip_index"])
        rt = int(em["num_frames_runtime"])
        act = np.asarray(arrays["active"][:, ep], dtype=bool)
        L = int(act.sum())
        if L > 0 and not bool(act[:L].all()):
            raise RuntimeError(f"episode {ep}: active mask not contiguous")
        if L < len(act) and bool(act[L:].any()):
            raise RuntimeError(f"episode {ep}: active mask has holes")
        fda = np.asarray(arrays["first_done_active"][:L, ep], dtype=bool) if L > 0 else np.zeros((0,), dtype=bool)
        done_steps = np.flatnonzero(fda)
        unfinished = len(done_steps) == 0
        progress = float(min(1.0, max(0.0, L / float(max(rt, 1)))))
        max_xy = float(arrays["maxxy_run"][L - 1, ep]) if L > 0 else 0.0
        final_xy = float(arrays["xy"][L - 1, ep]) if L > 0 else float("nan")
        flags: list[str] = []
        t_done = None
        if unfinished:
            survive = success = strict = 0
            reason = "unfinished"
            flags = ["unfinished"]
        else:
            t_done = int(done_steps[0])
            term_flags = np.asarray(arrays["term_flags"][t_done, ep], dtype=bool)
            reset_term = bool(arrays["reset_terminated"][t_done, ep])
            bad = bool(arrays["bad"][t_done, ep])
            failed = reset_term or bad
            exhausted = bool(term_flags[idx_exh]) if idx_exh is not None else False
            timed_out = bool(term_flags[idx_to]) if idx_to is not None else False
            reached = bool((exhausted or timed_out) and not failed)
            survive = int(reached)
            xy_done = float(arrays["xy"][t_done, ep])
            z_abs = abs(float(arrays["pelvis_err"][t_done, ep, 2]))
            max_xy = float(arrays["maxxy_run"][t_done, ep])
            final_xy = xy_done
            maxdev = float(arrays["maxdev_run"][t_done, ep])
            get_up = bool(get_up_by_clip.get(clip_index, False))
            progress_ok = (xy_done < xy_end) and ((not get_up) or (z_abs < z_end))
            success = int(bool(reached and progress_ok and (max_xy < xy_max)))
            strict = int(bool(success and (maxdev < strict_eps)))
            flags = [term_names[k] for k in range(len(term_names)) if bool(term_flags[k])]
            if bad:
                flags.append("nonfinite")
            if reset_term and not flags:
                flags.append("reset_terminated")
            reason = "|".join(flags) if flags else "done_other"
        steps_for_agree = (t_done + 1) if t_done is not None else L
        if steps_for_agree > 0:
            agree_num = int((np.asarray(arrays["meas_flag"][:steps_for_agree, ep], dtype=bool) == np.asarray(arrays["ref_flag"][:steps_for_agree, ep], dtype=bool)).sum())
            agree_den = int(9 * steps_for_agree)
            la = float(agree_num) / float(agree_den)
        else:
            agree_num, agree_den, la = 0, 0, float("nan")
        episodes.append({
            "episode_col": ep,
            "clip_rank": int(em["clip_rank"]),
            "clip_index": clip_index,
            "motion_id": int(em["motion_id"]),
            "clip": str(em["motion_name"]),
            "split": str(em["split"]),
            "tier": str(em["tier"]),
            "episode": int(em["episode"]),
            "frames_survived": L,
            "num_frames_runtime": rt,
            "progress": progress,
            "survive": survive,
            "success": success,
            "strict_success": strict,
            "label_agreement": la,
            "label_agree_num": agree_num,
            "label_agree_den": agree_den,
            "max_xy": max_xy,
            "final_xy": final_xy,
            "termination_reason": reason,
            "termination_flags": flags,
            "unfinished": bool(unfinished),
        })
    clip_rows = []
    for rank, m in enumerate(clip_meta):
        eps = [e for e in episodes if e["clip_rank"] == rank]
        n = len(eps)
        finished = [e for e in eps if not e["unfinished"]]
        agree_num = sum(e["label_agree_num"] for e in eps)
        agree_den = sum(e["label_agree_den"] for e in eps)
        clip_rows.append({
            "motion_id": int(m["motion_id"]),
            "clip": str(m["motion_name"]),
            "clip_index": int(m["clip_index"]),
            "clip_rank": int(rank),
            "split": str(m.get("split", "train")),
            "tier": str(m.get("tier", "")),
            "episodes": n,
            "unfinished": int(sum(1 for e in eps if e["unfinished"])),
            "progress": float(np.mean([e["progress"] for e in eps])) if n else float("nan"),
            "survive": float(np.mean([e["survive"] for e in eps])) if n else float("nan"),
            "success": float(np.mean([e["success"] for e in eps])) if n else float("nan"),
            "strict_success": float(np.mean([e["strict_success"] for e in eps])) if n else float("nan"),
            "label_agreement": (float(agree_num) / float(agree_den)) if agree_den > 0 else float("nan"),
            "max_xy_median": _median_float([e["max_xy"] for e in finished]),
            "final_xy_median": _median_float([e["final_xy"] for e in finished]),
        })
    valid_rows = [r for r in clip_rows if r["episodes"] > 0]
    overall = {k: float(np.mean([r[k] for r in valid_rows])) for k in ("progress", "survive", "success", "strict_success", "label_agreement")}
    overall.update({
        "clips": len(valid_rows),
        "episodes_total": int(sum(r["episodes"] for r in clip_rows)),
        "unfinished_total": int(sum(r["unfinished"] for r in clip_rows)),
    })
    splits = {}
    for sp in ("train", "unseen"):
        rows = [r for r in clip_rows if r["split"] == sp and r["episodes"] > 0]
        if rows:
            splits[sp] = {
                "clips": len(rows),
                "episodes": int(sum(r["episodes"] for r in rows)),
                **{k: float(np.mean([r[k] for r in rows])) for k in ("progress", "survive", "success", "strict_success", "label_agreement")},
            }
        else:
            splits[sp] = {"clips": 0, "episodes": 0}
    return episodes, clip_rows, overall, splits


def validate_summary_vs_native(clip_rows: list[dict[str, Any]], overall: dict[str, Any], native: dict[str, Any]) -> dict[str, Any]:
    errs: list[str] = []
    native_rows = {r["clip"]: r for r in native.get("clips", [])}
    checked = 0
    for r in clip_rows:
        nr = native_rows.get(r["clip"])
        if nr is None:
            errs.append(f"clip {r['clip']} missing in native robust_eval.json")
            continue
        checked += 1
        for k in ("episodes", "unfinished"):
            if int(r[k]) != int(nr.get(k, -1)):
                errs.append(f"{r['clip']}: {k} recomputed={r[k]} native={nr.get(k)}")
        for k in ("survive", "success", "strict_success", "label_agreement"):
            a, b = float(r[k]), float(nr.get(k, float("nan")))
            if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) < 2e-6):
                errs.append(f"{r['clip']}: {k} recomputed={a} native={b}")
    nat_overall = native.get("overall", {})
    for k in ("survive", "success", "strict_success", "label_agreement"):
        a, b = float(overall.get(k, float("nan"))), float(nat_overall.get(k, float("nan")))
        if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) < 2e-6):
            errs.append(f"overall: {k} recomputed={a} native={b}")
    return {"ok": len(errs) == 0, "errors": errs, "clips_checked": checked}


def write_per_episode(outdir: Path, episodes: list[dict[str, Any]]) -> None:
    rows: list[list[Any]] = []
    for e in sorted(episodes, key=lambda x: (x["clip_rank"], x["episode"])):
        rows.append([
            int(e["motion_id"]), e["clip"], e["split"], int(e["episode"]), int(e["frames_survived"]),
            int(e["num_frames_runtime"]), f"{float(e['progress']):.6f}", int(e["survive"]),
            int(e["success"]), int(e["strict_success"]),
            f"{float(e['label_agreement']):.6f}" if math.isfinite(float(e["label_agreement"])) else "",
            f"{float(e['max_xy']):.6f}", e["termination_reason"], int(bool(e["unfinished"])),
        ])
    safe_write_csv(outdir / "per_episode.csv", PER_EPISODE_CSV_HEADER, rows)


def build_eval_argv(
    checkpoint: Path,
    out_json: Path,
    *,
    modality: str,
    eval_variant: str,
    num_envs: int,
    episodes: int,
    max_steps: int,
    clip_regex: str,
) -> list[str]:
    noise = float(VARIANT_GROUPS[eval_variant]["noise"])
    return [
        "eval_tracker.py", str(checkpoint),
        "--task", TASKS[modality],
        "--mode", "robust",
        "--num-envs", str(num_envs),
        "--episodes", str(episodes),
        "--max-steps", str(max_steps),
        "--strict-eps", str(EVAL_PROTOCOL["strict_eps"]),
        "--xy-end", str(EVAL_PROTOCOL["xy_end"]),
        "--xy-max", str(EVAL_PROTOCOL["xy_max"]),
        "--z-end", str(EVAL_PROTOCOL["z_end"]),
        "--noise", str(noise),
        "--clip-regex", str(clip_regex),
        "--out", str(out_json),
    ]


# ---------------------------------------------------------------------------
# Strict output dir containment, symlink & freshness / retry guards (P0-2 & P1-1)
# ---------------------------------------------------------------------------
def validate_out_dir(out_dir: Path, *, allow_root_override: Path | None = None) -> tuple[bool, str | None]:
    base_root = allow_root_override.resolve() if allow_root_override is not None else CANONICAL_T3_EVAL_ROOT
    raw = Path(out_dir)
    if ".." in raw.parts:
        return False, f"--out-dir refuses parent traversal '..': {raw}"
    raw_abs = raw if raw.is_absolute() else (Path.cwd() / raw)
    ok_sym, sym_err = check_no_symlink_components(raw_abs, stop_at=base_root)
    if not ok_sym:
        return False, sym_err
    resolved = raw_abs.resolve()
    try:
        rel = resolved.relative_to(base_root)
    except ValueError:
        return False, f"--out-dir {resolved} must be strictly under {base_root}"
    if rel == Path(".") or len(rel.parts) < 1:
        return False, f"--out-dir {resolved} must be a strict subdirectory below {base_root} (root itself refused)"
    # Check existing leaf artifacts are not symlinks
    if resolved.exists():
        for name in (*KNOWN_OUTPUT_ARTIFACTS, HANDSHAKE_FILENAME, "eval.lock"):
            cand = resolved / name
            if os.path.islink(cand):
                return False, f"refusing symlink output leaf: {cand}"
    return True, None


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def check_output_dir_fresh(
    outdir: Path,
    *,
    allow_overwrite_incomplete: bool = False,
    ledger: dict[str, Any] | None = None,
) -> tuple[bool, str | None, list[str]]:
    """Strict P1-1 freshness & retry guard.

    Returns ``(ok, error_msg, existing_artifacts_to_archive)``.
    """
    abs_d = Path(os.path.abspath(str(outdir)))
    if not os.path.lexists(abs_d):
        return True, None, []
    if os.path.islink(abs_d):
        return False, f"refusing symlink output directory: {abs_d}", []

    existing: list[str] = []
    for name in KNOWN_OUTPUT_ARTIFACTS:
        cand = abs_d / name
        if os.path.lexists(cand):
            if os.path.islink(cand):
                return False, f"refusing symlink output leaf: {cand}", existing
            existing.append(name)

    if not existing:
        return True, None, []

    if ledger is not None and BL.is_outdir_active_in_ledger(ledger, abs_d):
        return False, f"active ledger run holds output directory: {abs_d}", existing

    if not allow_overwrite_incomplete:
        return (
            False,
            f"out_dir is not fresh (existing artifacts: {existing}) at {abs_d}",
            existing,
        )

    meta_path = abs_d / "run_meta.json"
    if not meta_path.is_file():
        return (
            False,
            f"retry refused: orphan artifacts {existing} without run_meta.json at {abs_d}",
            existing,
        )
    try:
        rmeta = load_json(meta_path)
    except Exception as exc:  # noqa: BLE001
        return False, f"retry refused: unreadable run_meta.json ({exc}) at {abs_d}", existing
    if not isinstance(rmeta, dict):
        return False, f"retry refused: run_meta.json is not a dict at {abs_d}", existing

    status = str(rmeta.get("status", ""))
    if status not in TERMINAL_FAILED_STATUSES:
        return (
            False,
            f"retry refused: run_meta.json status={status!r} not in terminal failure set {sorted(TERMINAL_FAILED_STATUSES)}",
            existing,
        )
    pid = rmeta.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False, f"retry refused: run_meta.json missing valid recorded pid ({pid!r})", existing
    if _pid_alive(pid):
        return False, f"retry refused: recorded child PID {pid} is still alive", existing
    sup_pid = rmeta.get("supervisor_pid")
    if sup_pid is not None and _pid_alive(sup_pid):
        return False, f"retry refused: recorded supervisor PID {sup_pid} is still alive", existing

    return True, None, existing


def archive_failed_attempt(outdir: Path, artifacts: list[str]) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = outdir / f"_failed_attempt_{ts}_{secrets.token_hex(2)}"
    archive_dir.mkdir(parents=True, exist_ok=False)
    for name in artifacts:
        src = outdir / name
        if os.path.lexists(src):
            shutil.move(str(src), str(archive_dir / name))
    return archive_dir


# ---------------------------------------------------------------------------
# Process group termination helper (P0-1)
# ---------------------------------------------------------------------------
def _terminate_and_reap(proc: subprocess.Popen, pgid: int | None, *, grace_s: float = 5.0) -> int | None:
    if proc.poll() is not None:
        return proc.returncode
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass
    deadline = time.time() + grace_s
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    if proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
    try:
        return proc.wait(timeout=10.0)
    except Exception:  # noqa: BLE001
        return proc.poll()


# ---------------------------------------------------------------------------
# Child entrypoint (fails closed without single-use supervisor handshake!)
# ---------------------------------------------------------------------------
def _write_eval_meta_pair(outdir: Path, meta: dict[str, Any], *, stop_at: Path = PHASE3B_ARTIFACTS) -> None:
    """Write identical ``run_meta.json`` + ``eval_meta.json`` (D #11 analyzer contract)."""
    atomic_json(outdir / "run_meta.json", meta, stop_at=stop_at)
    atomic_json(outdir / "eval_meta.json", meta, stop_at=stop_at)


def child_main(
    args,
    *,
    _ledger_path_override: Path | None = None,
    _project_state_override: Path | None = None,
    _allow_test_ledger_path: bool = False,
) -> int:
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    outdir = Path(args.out_dir)
    ok_dir, dir_err = validate_out_dir(outdir, allow_root_override=(PHASE3B_SMOKE_DIR if args.smoke else None))
    if not ok_dir:
        print(f"[P3B_EVAL] {dir_err}", flush=True)
        return 2
    outdir = outdir.resolve()
    if not args.smoke:
        _m_ck = re.match(r"^model_(\d+)\.pt$", Path(args.checkpoint).name)
        if _m_ck is None:
            print(f"[P3B_EVAL] non-smoke eval checkpoint name must match model_<it>.pt: {args.checkpoint}", flush=True)
            return 2
        ok_can, err_can, _exp_can = validate_canonical_eval_out_dir(
            outdir, args.arm_id, args.eval_variant, int(args.eval_seed), int(_m_ck.group(1)), smoke=False
        )
        if not ok_can:
            print(f"[P3B_EVAL] {err_can}", flush=True)
            return 2

    led_path = _ledger_path_override if _ledger_path_override is not None else Path(args.ledger)
    ps_path = _project_state_override if _project_state_override is not None else PROJECT_STATE

    # P0-1: Direct --child fails closed BEFORE touching GPU/torch or writing outputs!
    run_id = os.environ.get("P3B_RUN_ID", "")
    hs_env = os.environ.get("P3B_HANDSHAKE_FILE", "")
    if not run_id or not hs_env:
        print("[P3B_EVAL] direct --child invocation refused: missing P3B_RUN_ID / P3B_HANDSHAKE_FILE handshake", flush=True)
        return 2
    hs_path = Path(os.path.abspath(hs_env))
    if os.path.islink(hs_path) or hs_path.parent.resolve() != outdir or hs_path.name != HANDSHAKE_FILENAME:
        print(f"[P3B_EVAL] direct --child invocation refused: invalid handshake file {hs_path}", flush=True)
        return 2
    if not hs_path.is_file():
        print(f"[P3B_EVAL] direct --child invocation refused: handshake file missing {hs_path}", flush=True)
        return 2
    try:
        hs_token = hs_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        print(f"[P3B_EVAL] direct --child invocation refused: cannot read handshake ({exc})", flush=True)
        return 2

    ok_own, own_errs, own_info = BL.wait_and_verify_child_ownership(
        led_path,
        run_id=run_id,
        handshake_token=hs_token,
        project_state_path=ps_path,
        timeout_s=10.0,
        poll_interval_s=0.025,
        consume_handshake=True,
        _allow_test_ledger_path=_allow_test_ledger_path,
    )
    if not ok_own:
        print("[P3B_EVAL] child handshake/ownership refused: " + " | ".join(own_errs), flush=True)
        return 2

    # Check leaf symlinks on every target file before creating anything
    for leaf in KNOWN_OUTPUT_ARTIFACTS:
        if os.path.islink(outdir / leaf):
            print(f"[P3B_EVAL] refusing symlink output leaf: {outdir / leaf}", flush=True)
            return 2

    outdir.mkdir(parents=True, exist_ok=True)
    eval_seed = int(args.eval_seed)
    eval_variant = str(args.eval_variant)
    modality = str(args.modality)
    ckpt = Path(args.checkpoint).resolve()
    start_epoch = time.time()
    meta_path = outdir / "run_meta.json"
    observed: dict[str, Any] = {}
    arm_canonical = ARM_ID_TO_CANONICAL.get(str(args.arm_id), str(args.arm_id))
    ckpt_iter_meta = int(re.match(r"^model_(\d+)\.pt$", ckpt.name).group(1)) if re.match(r"^model_(\d+)\.pt$", ckpt.name) else None
    model_sha_meta = sha256_file(ckpt) if ckpt.is_file() else None
    side = ckpt.with_name("acp_state_" + ckpt.name[len("model_"):])
    side_sha_meta = sha256_file(side) if side.is_file() else None
    meta: dict[str, Any] = {
        "schema_version": "phase3b_eval_run_meta_v1",
        "phase": "phase3b",
        "run_id": run_id,
        "arm": arm_canonical,
        "arm_id": arm_canonical,
        "arm_id_input": args.arm_id,
        "canonical_arm": arm_canonical,
        "modality": modality,
        "task": TASKS[modality],
        "eval_variant": eval_variant,
        "eval_seed": eval_seed,
        "train_seed": (int(args.train_seed) if args.train_seed is not None else None),
        "checkpoint_iter": ckpt_iter_meta,
        "use_metadata_cache": bool(args.use_metadata_cache),
        "save_full_capture": bool(args.save_full_capture),
        "start_iso": now_iso(),
        "start_epoch": start_epoch,
        "pid": os.getpid(),
        "supervisor_pid": os.getppid(),
        "checkpoint": str(ckpt),
        "model_path": str(ckpt),
        "checkpoint_sha256": model_sha_meta,
        "model_sha256": model_sha_meta,
        "acp_state": str(side),
        "acp_state_sha256": side_sha_meta,
        "sidecar_sha256": side_sha_meta,
        "aux_height_weight": 1.0,
        "expected_aux_height_weight": 1.0,
        "height_head_restored": False,
        "opt_wm_restored": False,
        "opt_wm_adam_count": 0,
        "height_head_forward_calls": 0,
        "ownership_check": own_info,
        "observed_seed": dict(observed),
        "status": "starting",
    }
    _write_eval_meta_pair(outdir, meta)

    try:
        os.environ["ACP_DATASET"] = str(DATASET)
        os.environ["HOME"] = str((ROOT / "tmp/home").resolve())
        os.environ["P3B_EVAL_CHILD"] = "1"
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        from p1eval_seed import ensure_hash_seed, host_seed, install_env_seed

        ensure_hash_seed(eval_seed)
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available in eval child")
        meta["host_seed"] = host_seed(eval_seed, allow_cuda=True)

        clips_filter = [int(x) for x in args.clips.split(",") if x.strip()] if args.clips else None
        clips = load_clip_metadata(clips_filter)
        clip_regex = build_clip_regex(clips)
        _, patched, proof = build_patch_proof()
        meta["patch_proof"] = proof
        num_envs = int(args.num_envs) if args.num_envs else (len(clips) * int(args.episodes))
        argv = build_eval_argv(
            ckpt, outdir / "robust_eval.json",
            modality=modality, eval_variant=eval_variant,
            num_envs=num_envs, episodes=int(args.episodes),
            max_steps=int(args.max_steps), clip_regex=clip_regex,
        )
        meta["argv"] = argv
        recorder = EvalCaptureRecorder(
            outdir,
            arm_id=args.arm_id,
            modality=modality,
            checkpoint=str(ckpt),
            eval_seed=eval_seed,
            eval_variant=eval_variant,
            expected_clips=clips,
            train_seed=args.train_seed,
            save_full_capture=bool(args.save_full_capture),
        )
        import instinct_mj.scripts.acp.eval_tracker as eval_tracker

        install_env_seed(eval_tracker, eval_seed, observed)
        # P2-1: assert post-init seed equality immediately after env construction
        install_post_init_seed_assertion(eval_tracker, eval_seed, observed)
        _orig_load_env_cfg = eval_tracker.load_env_cfg

        def _phase3b_load_env_cfg(task):
            cfg = _orig_load_env_cfg(task)
            apply_eval_variant(cfg, modality, eval_variant)
            return cfg

        eval_tracker.load_env_cfg = _phase3b_load_env_cfg

        _orig_load_runner_cls = eval_tracker.load_runner_cls
        _spec = VARIANT_GROUPS[eval_variant]
        _needs_xi_restore = bool(_spec["physics_dr_off"] or _spec["actuator_delay_off"])

        def _phase3b_load_runner_cls(task):
            cls = _orig_load_runner_cls(task)
            return make_phase3b_runner_cls(
                cls,
                eval_seed=eval_seed,
                needs_xi_restore=_needs_xi_restore,
                observed=observed,
            )

        eval_tracker.load_runner_cls = _phase3b_load_runner_cls
        eval_tracker._p3a_rec = recorder
        meta["status"] = "running"
        meta["observed_seed"] = dict(observed)
        _write_eval_meta_pair(outdir, meta)
        sys.argv = argv
        exec(compile(patched, "<p3a_eval_tracker_main>", "exec"), eval_tracker.__dict__)
        eval_tracker.main()
        assert_observed_seed_matches(observed, eval_seed, stage="post_tracker_return", require_all=True)
        if _needs_xi_restore and observed.get("xi_restored_from_sidecar") is not True:
            raise RuntimeError("Phase 3B xi restoration did not succeed on a variant requiring xi restoration")
        meta["observed_seed"] = dict(observed)
        meta["aux_verification"] = {
            k: observed.get(k)
            for k in (
                "aux_height_weight_after_merge",
                "height_head_params",
                "height_head_restored",
                "opt_wm_restored",
                "opt_wm_adam_state_entries",
                "opt_wm_adam_step",
                "opt_wm_muon_entries",
                "actor_in_features",
                "height_head_calls",
                "aux_merge_verified",
                "xi_restore_required",
                "xi_restored_from_sidecar",
            )
        }
        aux_ok = (
            observed.get("aux_merge_verified") is True
            and observed.get("aux_height_weight_after_merge") == 1.0
            and observed.get("height_head_restored") is True
            and observed.get("opt_wm_restored") is True
            and int(observed.get("height_head_params", 0)) == AUX_HEAD_PARAM_COUNT
            and int(observed.get("opt_wm_adam_state_entries", 0)) == AUX_HEAD_ADAM_ENTRIES_EXPECTED
            and int(observed.get("height_head_calls", -1)) == 0
        )
        if not aux_ok:
            raise RuntimeError(f"Phase 3B aux verification failed: {meta['aux_verification']}")
        meta["height_head_restored"] = bool(observed.get("height_head_restored") is True)
        meta["opt_wm_restored"] = bool(observed.get("opt_wm_restored") is True)
        meta["opt_wm_adam_count"] = int(observed.get("opt_wm_adam_state_entries", 0))
        meta["height_head_forward_calls"] = int(observed.get("height_head_calls", -1))
        meta["aux_height_weight"] = float(observed.get("aux_height_weight_after_merge", 0.0))
        meta["xi_restored_from_sidecar"] = observed.get("xi_restored_from_sidecar")
        meta["variant_snapshot"] = recorder.variant_snapshot
        meta["eval_tracker_sha256_after"] = sha256_file(EVAL_TRACKER)
        meta["eval_tracker_unchanged"] = meta["eval_tracker_sha256_after"] == UPSTREAM_SHA256
        if not meta["eval_tracker_unchanged"]:
            raise RuntimeError("upstream eval_tracker.py changed during rollout")
        save_info = recorder.save()
        meta["s0_fingerprint"] = save_info.get("s0_fingerprint")
        meta["capture"] = {k: v for k, v in save_info.items() if k != "s0_fingerprint"}
        meta["peak_vram_gb"] = float(torch.cuda.max_memory_allocated() / 2**30)
        meta["status"] = (
            "completed"
            if (save_info.get("validation_ok") and save_info.get("unfinished_total", 1) == 0 and not save_info.get("errors") and meta["aux_verification"]["height_head_calls"] == 0)
            else "validation_failed"
        )
        if meta["status"] == "completed" and not args.smoke:
            try:
                canonical_arm = ARM_ID_TO_CANONICAL.get(str(args.arm_id))
                if canonical_arm is None:
                    raise RuntimeError(f"unknown --arm-id {args.arm_id!r} for frozen lock registration")
                reg = BL.register_frozen_checkpoint(
                    _resolve_lock_path(None),
                    arm=canonical_arm,
                    train_seed=int(args.train_seed),
                    aux_height_weight=1.0,
                    model_path=ckpt,
                    sidecar_path=side,
                )
                meta["frozen_lock_registration"] = {k: v for k, v in reg.items() if k != "entry"}
            except Exception as reg_exc:  # noqa: BLE001
                meta["frozen_lock_registration"] = {"ok": False, "error": f"{type(reg_exc).__name__}: {reg_exc}"}
                raise
    except BaseException as exc:  # noqa: BLE001
        meta["status"] = "error"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()
        print(f"[P3B_EVAL] child error: {meta['error']}\n{meta['traceback']}", flush=True)
    finally:
        # P2-1: ALWAYS persist observed_seed diagnostics even on failure!
        meta["observed_seed"] = dict(observed)
        meta["end_iso"] = now_iso()
        meta["end_epoch"] = time.time()
        meta["wall_s"] = meta["end_epoch"] - start_epoch
        _write_eval_meta_pair(outdir, meta)
    return 0 if meta.get("status") == "completed" else 1


def check_preconditions(
    args,
    outdir: Path,
    ckpt: Path,
    clips: list[dict[str, Any]],
    *,
    execute: bool,
    ledger_path: Path,
    project_state_path: Path,
    allow_test_ledger_path: bool = False,
    protocol_path: Path | None = None,
    allow_outdir_root: Path | None = None,
    allow_smoke_dir: Path | None = None,
) -> tuple[list[str], dict[str, Any], list[str]]:
    errors: list[str] = []
    info: dict[str, Any] = {"ts": now_iso()}
    to_archive: list[str] = []

    ok_led, led_err = BL.validate_ledger_path(ledger_path, allow_test_ledger_path=allow_test_ledger_path)
    if not ok_led:
        errors.append(led_err or "invalid ledger path")

    eff_outdir_root = allow_outdir_root
    if eff_outdir_root is None and bool(getattr(args, "smoke", False)):
        eff_outdir_root = allow_smoke_dir if allow_smoke_dir is not None else PHASE3B_SMOKE_DIR
    ok_dir, dir_err = validate_out_dir(outdir, allow_root_override=eff_outdir_root)
    if not ok_dir:
        errors.append(dir_err or "invalid outdir")

    led_obj: dict[str, Any] | None = None
    if ok_led:
        try:
            led_obj = BL.load_ledger(
                ledger_path,
                project_state_path=project_state_path,
                _allow_test_ledger_path=allow_test_ledger_path,
            )
            info["budget"] = BL.budget_snapshot(led_obj)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ledger invalid: {exc}")

    ok_fresh, fresh_err, to_archive = check_output_dir_fresh(
        outdir,
        allow_overwrite_incomplete=bool(args.allow_overwrite_incomplete),
        ledger=led_obj,
    )
    if not ok_fresh:
        errors.append(fresh_err or "output dir not fresh")

    ok_ps, ps_errs, ps_info = BL.check_project_state_launchable(project_state_path)
    info["project_state"] = ps_info
    if execute and not ok_ps:
        errors.extend(ps_errs)

    # P1-2: Strict frozen identity & formal matrix check BEFORE launch
    id_errs, id_info = validate_frozen_identity(
        arm_id=args.arm_id,
        modality=args.modality,
        train_seed=args.train_seed,
        eval_variant=args.eval_variant,
        eval_seed=int(args.eval_seed),
        episodes=int(args.episodes),
        clips=clips,
        ckpt=ckpt,
        outdir=outdir,
        smoke=bool(args.smoke),
        use_metadata_cache=bool(args.use_metadata_cache),
        num_envs=(int(args.num_envs) if args.num_envs is not None else len(clips) * int(args.episodes)),
        max_steps=int(args.max_steps),
        protocol_path=protocol_path,
        require_canonical_outdir=True,
        _allow_smoke_dir_override=allow_smoke_dir,
    )
    info["frozen_identity"] = id_info
    errors.extend(id_errs)

    sh = sha256_file(EVAL_TRACKER)
    info["eval_tracker_sha256"] = sh
    if sh != UPSTREAM_SHA256:
        errors.append("upstream eval_tracker.py SHA-256 mismatch")

    if execute:
        repo_errs = check_pinned_repos_clean()
        info["repo_clean"] = len(repo_errs) == 0
        if repo_errs:
            errors.extend(repo_errs)
        procs = scan_training_procs()
        info["existing_procs"] = procs
        if procs:
            errors.append(f"another active process detected: {procs[:2]}")
        apps = gpu_compute_apps()
        info["gpu_compute_apps"] = apps
        if apps:
            errors.append(f"GPU busy or query error: {apps}")
        if disk_free_gib(ROOT) < 5.0:
            errors.append("disk free < 5 GiB")
        pf_ok = PHASE3B_PREFLIGHT.is_file() and bool(load_json(PHASE3B_PREFLIGHT).get("ok"))
        info["cpu_preflight_ok"] = pf_ok
        if not pf_ok:
            errors.append(f"{PHASE3B_PREFLIGHT} missing or not ok")
        if led_obj is not None:
            orphan = BL.resolve_orphan_alive(led_obj)
            if orphan is not None:
                errors.append(f"ledger active_run alive: {orphan.get('run_id')}")
    return errors, info, to_archive


def run_eval_supervised(
    args,
    *,
    _ledger_path_override: Path | None = None,
    _project_state_override: Path | None = None,
    _allow_test_ledger_path: bool = False,
    _allow_outdir_root: Path | None = None,
    _allow_smoke_dir: Path | None = None,
    _skip_host_checks_for_test: bool = False,
    _popen_fn=subprocess.Popen,
    _after_spawn_hook=None,
) -> int:
    outdir = Path(args.out_dir)
    ckpt = Path(args.checkpoint)
    clips_filter = [int(x) for x in args.clips.split(",") if x.strip()] if args.clips else None
    clips = load_clip_metadata(clips_filter)
    clip_regex = build_clip_regex(clips)
    num_envs = int(args.num_envs) if args.num_envs else (len(clips) * int(args.episodes))
    led_path = _ledger_path_override if _ledger_path_override is not None else Path(args.ledger)
    ps_path = _project_state_override if _project_state_override is not None else PROJECT_STATE

    errors, info, to_archive = check_preconditions(
        args,
        outdir,
        ckpt,
        clips,
        execute=(bool(args.execute) and not _skip_host_checks_for_test),
        ledger_path=led_path,
        project_state_path=ps_path,
        allow_test_ledger_path=_allow_test_ledger_path,
        allow_outdir_root=_allow_outdir_root,
        allow_smoke_dir=_allow_smoke_dir,
    )
    argv = build_eval_argv(
        ckpt.resolve(), outdir.resolve() / "robust_eval.json",
        modality=args.modality, eval_variant=args.eval_variant,
        num_envs=num_envs, episodes=int(args.episodes),
        max_steps=int(args.max_steps), clip_regex=clip_regex,
    )
    if not args.execute:
        plan = {
            "mode": "dry_run",
            "ready": len(errors) == 0,
            "errors": errors,
            "arm_id": args.arm_id,
            "modality": args.modality,
            "task": TASKS[args.modality],
            "eval_variant": args.eval_variant,
            "variant_groups": VARIANT_GROUPS[args.eval_variant],
            "eval_seed": int(args.eval_seed),
            "train_seed": args.train_seed,
            "smoke": bool(args.smoke),
            "episodes": int(args.episodes),
            "num_envs": num_envs,
            "clips": [int(c["motion_id"]) for c in clips],
            "use_metadata_cache": bool(args.use_metadata_cache),
            "save_full_capture": bool(args.save_full_capture),
            "allow_overwrite_incomplete": bool(args.allow_overwrite_incomplete),
            "checkpoint": str(ckpt.resolve()),
            "out_dir": str(outdir.resolve()),
            "ledger": str(Path(os.path.abspath(str(led_path)))),
            "eval_argv": argv,
            "info": info,
            "requires": "--execute",
        }
        print(json.dumps(plan, indent=2, default=str))
        return 0 if len(errors) == 0 else 3

    if errors:
        print("[P3B_EVAL] REFUSE: " + " | ".join(errors), flush=True)
        return 3

    stop_root = _allow_outdir_root.resolve() if _allow_outdir_root is not None else PHASE3B_ARTIFACTS
    outdir_res = outdir.resolve()
    outdir_res.mkdir(parents=True, exist_ok=True)
    lock_path = _assert_safe_leaf(outdir_res / "eval.lock", stop_at=stop_root)
    fd_lock = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
    lock_f = os.fdopen(fd_lock, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_f.close()
        print(f"[P3B_EVAL] duplicate launch refused: {lock_path}", flush=True)
        return 2

    # Recheck freshness under directory lock BEFORE archiving or running (P0-2/P1-1)
    led_locked: dict[str, Any] | None = None
    try:
        led_locked = BL.load_ledger(
            led_path,
            project_state_path=ps_path,
            _allow_test_ledger_path=_allow_test_ledger_path,
        )
    except Exception as exc:  # noqa: BLE001
        lock_f.close()
        print(f"[P3B_EVAL] REFUSE (ledger invalid under lock): {exc}", flush=True)
        return 3
    ok_fresh_lk, fresh_err_lk, to_archive = check_output_dir_fresh(
        outdir_res,
        allow_overwrite_incomplete=bool(args.allow_overwrite_incomplete),
        ledger=led_locked,
    )
    if not ok_fresh_lk:
        lock_f.close()
        print(f"[P3B_EVAL] REFUSE (freshness recheck under lock): {fresh_err_lk}", flush=True)
        return 3

    if to_archive:
        archive_failed_attempt(outdir_res, to_archive)

    t_start = time.time()
    t_start_iso = now_iso()
    run_id = f"{args.arm_id}_eval_{args.eval_variant}_s{args.eval_seed}_{int(t_start)}_{secrets.token_hex(4)}"
    hs_token = secrets.token_hex(32)
    hs_path = outdir_res / HANDSHAKE_FILENAME

    # P0-1: Reserve active_run under flock BEFORE launching child process!
    try:
        safe_write_private_token(hs_path, hs_token, stop_at=stop_root)
        BL.reserve_active_run(
            led_path,
            {
                "run_id": run_id,
                "run_name": f"{args.arm_id}_eval_{args.eval_variant}_s{args.eval_seed}",
                "arm": args.arm_id,
                "phase": f"eval_{args.eval_variant}_s{args.eval_seed}",
                "supervisor_pid": os.getpid(),
                "pid": None,
                "child_pid": None,
                "handshake_token": hs_token,
                "handshake_consumed": False,
                "start_iso": t_start_iso,
                "start_epoch": t_start,
                "out_dir": str(outdir_res),
            },
            project_state_path=ps_path,
            require_running=True,
            _allow_test_ledger_path=_allow_test_ledger_path,
        )
    except BaseException as exc:  # noqa: BLE001
        try:
            hs_path.unlink()
        except OSError:
            pass
        lock_f.close()
        print(f"[P3B_EVAL] REFUSE (pre-launch reservation failed): {type(exc).__name__}: {exc}", flush=True)
        return 3

    # P0-1: Preserve CUDA_VISIBLE_DEVICES intact (NEVER strip device visibility restrictions!)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("P1B_", "P1C_", "P2A_", "P2B_", "P3B_", "A831_"))}
    env["HOME"] = str((ROOT / "tmp/home").resolve())
    env["ACP_DATASET"] = str(DATASET)
    env["PYTHONHASHSEED"] = str(int(args.eval_seed))
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["P3B_RUN_ID"] = run_id
    env["P3B_HANDSHAKE_FILE"] = str(hs_path)
    pp = [p for p in env.get("PYTHONPATH", "").split(":") if p and "hook" not in p]
    env["PYTHONPATH"] = ":".join(pp)

    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()), "--child",
        "--modality", args.modality,
        "--arm-id", args.arm_id,
        "--checkpoint", str(ckpt.resolve()),
        "--out-dir", str(outdir_res),
        "--eval-variant", args.eval_variant,
        "--eval-seed", str(int(args.eval_seed)),
        "--episodes", str(int(args.episodes)),
        "--num-envs", str(num_envs),
        "--max-steps", str(int(args.max_steps)),
        "--no-metadata-cache" if not args.use_metadata_cache else "--use-metadata-cache",
    ]
    if args.train_seed is not None:
        cmd += ["--train-seed", str(int(args.train_seed))]
    if args.clips:
        cmd += ["--clips", args.clips]
    if args.smoke:
        cmd += ["--smoke"]
    if not args.save_full_capture:
        cmd += ["--no-full-capture"]
    if args.allow_overwrite_incomplete:
        cmd += ["--allow-overwrite-incomplete"]

    proc: subprocess.Popen | None = None
    pgid: int | None = None
    rc: int | None = None
    sup_error: str | None = None
    finalized = False

    try:
        with safe_open_append_regular(outdir_res / "eval.log", stop_at=stop_root) as log_f:
            proc = _popen_fn(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = proc.pid

            if _after_spawn_hook is not None:
                _after_spawn_hook(proc, pgid)

            BL.update_active_run(
                led_path,
                run_id=run_id,
                handshake_token=hs_token,
                updates={"pid": proc.pid, "child_pid": proc.pid},
                project_state_path=ps_path,
                require_running=True,
                _allow_test_ledger_path=_allow_test_ledger_path,
            )

            wall_cap = float(args.wall_cap_s)
            sigint_sent = False
            while proc.poll() is None:
                el = time.time() - t_start
                ok_ps, ps_errs, _ = BL.check_project_state_launchable(ps_path)
                if not ok_ps:
                    sup_error = "pause_during_run: " + " | ".join(ps_errs)
                    rc = _terminate_and_reap(proc, pgid)
                    break
                if el >= max(30.0, wall_cap - 60.0) and not sigint_sent:
                    sigint_sent = True
                    try:
                        os.killpg(pgid, signal.SIGINT)
                    except OSError:
                        pass
                if el >= wall_cap:
                    sup_error = f"wall_cap_exceeded ({wall_cap}s)"
                    rc = _terminate_and_reap(proc, pgid)
                    break
                time.sleep(0.5)
            if rc is None:
                rc = proc.wait()
    except BaseException as exc:  # noqa: BLE001
        sup_error = f"{type(exc).__name__}: {exc}"
        if proc is not None:
            rc = _terminate_and_reap(proc, pgid)
    finally:
        if proc is not None and proc.poll() is None:
            rc = _terminate_and_reap(proc, pgid)
        try:
            hs_path.unlink()
        except OSError:
            pass
        t_end = time.time()
        rmeta = load_json(outdir_res / "run_meta.json") if (outdir_res / "run_meta.json").is_file() else {}
        validation = load_json(outdir_res / "output_validation.json") if (outdir_res / "output_validation.json").is_file() else {}
        auxv = rmeta.get("aux_verification") or {}
        aux_ok = (
            auxv.get("aux_merge_verified") is True
            and auxv.get("aux_height_weight_after_merge") == 1.0
            and auxv.get("height_head_restored") is True
            and auxv.get("opt_wm_restored") is True
            and int(auxv.get("height_head_params", 0)) == AUX_HEAD_PARAM_COUNT
            and int(auxv.get("height_head_calls", -1)) == 0
        )
        ok = (
            sup_error is None
            and rc == 0
            and rmeta.get("status") == "completed"
            and bool(validation.get("ok"))
            and int(validation.get("unfinished_total", 1)) == 0
            and aux_ok
        )
        rec = {
            "run_id": run_id,
            "arm": args.arm_id,
            "modality": args.modality,
            "task": TASKS[args.modality],
            "mode": "eval",
            "eval_variant": args.eval_variant,
            "eval_seed": int(args.eval_seed),
            "train_seed": args.train_seed,
            "smoke": bool(args.smoke),
            "episodes_per_clip": int(args.episodes),
            "clips": [int(c["motion_id"]) for c in clips],
            "use_metadata_cache": bool(args.use_metadata_cache),
            "save_full_capture": bool(args.save_full_capture),
            "start_iso": t_start_iso,
            "end_iso": now_iso(),
            "start_epoch": t_start,
            "end_epoch": t_end,
            "wall_s": max(0.0, t_end - t_start),
            "exitcode": int(rc) if rc is not None else -1,
            "status": "completed" if ok else "error",
            "supervisor_error": sup_error,
            "peak_vram_gb": rmeta.get("peak_vram_gb"),
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_sha256": rmeta.get("checkpoint_sha256"),
            "acp_state_sha256": rmeta.get("acp_state_sha256"),
            "checkpoint_iter": int(re.match(r"^model_(\d+)\.pt$", ckpt.name).group(1)) if re.match(r"^model_(\d+)\.pt$", ckpt.name) else None,
            "aux_verification": auxv,
            "aux_verified": bool(aux_ok),
            "s0_states_npz_sha256": (rmeta.get("capture") or {}).get("s0_states_npz_sha256"),
            "out_dir": str(outdir_res),
            "validation_ok": bool(ok),
            "validation_errors": list(validation.get("errors", [])),
        }
        try:
            BL.abort_active_run(
                led_path,
                rec,
                project_state_path=ps_path,
                _allow_test_ledger_path=_allow_test_ledger_path,
            )
            finalized = True
        except Exception as fin_exc:  # noqa: BLE001
            print(f"[P3B_EVAL] CRITICAL ledger finalization error: {fin_exc}", flush=True)
        try:
            atomic_json(outdir_res / "eval_run_record.json", rec, stop_at=stop_root)
        except Exception:  # noqa: BLE001
            pass
        lock_f.close()

    print(json.dumps(rec, indent=2, default=str))
    return 0 if (ok and finalized) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", choices=tuple(TASKS.keys()), default="depth")
    ap.add_argument("--arm-id", default="arm_dp42_d")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--eval-variant", choices=P3B_ALLOWED_VARIANTS, default="robust")
    ap.add_argument("--eval-seed", type=int, default=42)
    ap.add_argument("--train-seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="Allow reduced episodes/clips strictly under artifacts/phase3b/T1_smoke/")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=EVAL_PROTOCOL["max_steps"])
    ap.add_argument("--clips", default=None, help="Optional comma-separated motion_ids subset (default: all 12 locked clips)")
    ap.add_argument("--use-metadata-cache", dest="use_metadata_cache", action="store_true")
    ap.add_argument("--no-metadata-cache", dest="use_metadata_cache", action="store_false")
    ap.set_defaults(use_metadata_cache=False)
    ap.add_argument("--save-full-capture", dest="save_full_capture", action="store_true")
    ap.add_argument("--no-full-capture", dest="save_full_capture", action="store_false")
    ap.set_defaults(save_full_capture=True)
    ap.add_argument("--allow-overwrite-incomplete", action="store_true", help="Allow retry only when run_meta.json status is in {failed,error,interrupted} and PID is dead")
    ap.add_argument("--dump-variant-diff", default=None, help="Pure CPU: write variant flag diff JSON strictly inside artifacts/phase3b/T0_protocol/")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--wall-cap-s", type=float, default=2400.0)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dump_variant_diff:
        dump_p = Path(args.dump_variant_diff)
        ok_d, err_d = validate_dump_path(dump_p)
        if not ok_d:
            print(json.dumps({"ok": False, "error": err_d}, indent=2))
            return 2
        dump_resolved = dump_p.resolve()
        rep = build_variant_diff_report(dump_resolved)
        print(json.dumps({
            "ok": rep["ok"],
            "out": str(dump_resolved),
            "modalities": {
                m: {
                    "ok": v["ok"],
                    "disjoint_S_cap_P_empty": v["partition_proof"]["disjoint_S_cap_P_empty"],
                    "exhaustive_S_cup_P_eq_ALL": v["partition_proof"]["exhaustive_S_cup_P_eq_ALL"],
                    "group_P_subfactor_pairwise_disjoint": v["partition_proof"]["group_P_subfactor_pairwise_disjoint"],
                    "group_P_subfactor_union_eq_group_P": v["partition_proof"]["group_P_subfactor_union_eq_group_P"],
                    "clean_f0_matches_native_disable_randomization_bit_for_bit": v["partition_proof"]["clean_f0_matches_native_disable_randomization_bit_for_bit"],
                }
                for m, v in rep["modalities"].items()
            },
        }, indent=2))
        return 0 if rep["ok"] else 1
    if not args.checkpoint or not args.out_dir:
        raise SystemExit("--checkpoint and --out-dir are required unless --dump-variant-diff is specified")
    # P0-2: Pin production CLI ledger path strictly to canonical Phase 3B ledger
    ok_led, led_err = BL.validate_ledger_path(Path(args.ledger), allow_test_ledger_path=False)
    if not ok_led:
        print(json.dumps({"ok": False, "error": led_err}, indent=2))
        return 2
    if args.child:
        return child_main(args)
    return run_eval_supervised(args)


if __name__ == "__main__":
    sys.exit(main())
