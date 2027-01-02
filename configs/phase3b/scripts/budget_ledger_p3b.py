#!/usr/bin/env python3
"""Atomic flock-protected budget ledger manager for ACP Phase 3B (I-R).

Schema: ``phase3b_budget_ledger_v1`` at ``artifacts/phase3b/budget_ledger.json``.

Guarantees (isolated derivative of ``artifacts/phase3a/scripts/budget_ledger_p3a.py``):
  * Production ledger path pinned to canonical ``artifacts/phase3b/budget_ledger.json``
    (CLI rejects foreign/non-canonical/symlink paths; unit tests use an explicit
    internal ``_allow_test_ledger_path=True`` flag).
  * Schema validation runs BEFORE applying any default keys on existing files
    (foreign or schema-less JSON files are rejected immediately, never mutated).
  * Exclusive ``fcntl.flock`` on ``<ledger>.lock`` across every read-modify-write.
  * Atomic temp-file (``O_CREAT | O_EXCL | O_NOFOLLOW``) + fsync + ``os.replace``
    writes; refuses leaf symlinks.
  * Pre-launch ``reserve_active_run`` -> ``update_active_run`` -> single-use
    ``verify_active_run_ownership(..., consume_handshake=True)`` -> finalization
    via ``append_run`` / ``abort_active_run`` so no GPU child can run outside
    accounting or pause control.
  * Strictly separate accounting of experimental GPU time
    (``phase3b_gpu_used_s`` / ``project_total_gpu_used_s``) from server rental
    wall-clock time (``phase3b_rental_wall_s``).
  * Prior project cumulative GPU baseline locked to the Phase 3A ledger:
    ``272681.64809309767 s`` (``75.74490224808268 h``), Phase 3A ledger SHA-256
    ``b857260dd8c633de1b874d812a1e5214923bd200257b523a5894111f9b74125f``.
  * ``stage3_1_planning_line_gpu_h = 9.0`` is an ADVISORY planning line only:
    exceeding it logs a warning / forecast drift, it does NOT auto-shutdown and
    does NOT enforce the obsolete 20 h rental cap (cancelled; user-managed
    recharge; respect the Jan 16 study cutoff recorded in PROJECT_STATE.json).
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hmac
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PHASE3B_ARTIFACTS = (ROOT / "artifacts/phase3b").resolve()
SMOKE_ROOT = (ROOT / "artifacts/phase3b/T1_smoke").resolve()
SMOKE_EXP_ROOT = (ROOT / "experiments/phase3b/T1_smoke").resolve()
DEFAULT_LEDGER = ROOT / "artifacts/phase3b/budget_ledger.json"
CANONICAL_LEDGER = DEFAULT_LEDGER.resolve()
DEFAULT_PROJECT_STATE = ROOT / "PROJECT_STATE.json"
SCHEMA_VERSION = "phase3b_budget_ledger_v1"
ORCA_RUN_ID = "run_36ec99387dd9"
BASE_COMMIT = "443b941f732a410d452961f48f37e07f6d9ab7ec"
PHASE3A_LEDGER_PATH = ROOT / "artifacts/phase3a/budget_ledger.json"
PHASE3A_LEDGER_SHA256 = "b857260dd8c633de1b874d812a1e5214923bd200257b523a5894111f9b74125f"
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}

# Locked prior cumulative GPU baseline = Phase 0-2B (250449.6404427223 s) + Phase 3A (22232.007650375366 s).
PRIOR_BREAKDOWN = {
    "phase0_h0_diag_a831_s": 86823.523,
    "phase1a_s": 924.495,
    "phase1b_s": 28232.63078022003,
    "phase1c_s": 25151.890833377838,
    "phase2a_s": 51521.35037446022,
    "phase2b_s": 57795.75045466423,
    "phase3a_s": 22232.007650375366,
}
PRIOR_USED_S = 272681.64809309767
PRIOR_USED_H = 75.74490224808268

# Advisory Stage 3-1 planning line (preregistration 5.8-8.5 GPU-h incl. contingency, <= 9.0 GPU-h cap).
STAGE3_1_PLANNING_LINE_GPU_H = 9.0
STAGE3_1_FORECAST_LOW_GPU_H = 5.8
STAGE3_1_FORECAST_HIGH_GPU_H = 8.5
STAGE3_1_ESTIMATE_LOW_GPU_H = 5.66
STAGE3_1_ESTIMATE_HIGH_GPU_H = 6.00


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_symlink_components(path: Path, *, stop_at: Path | None = None) -> tuple[bool, str | None]:
    """Reject symlinks on ``path`` itself and any parent down to ``stop_at`` WITHOUT collapsing ``..``."""
    raw = Path(path)
    abs_p = raw if raw.is_absolute() else (Path.cwd() / raw)
    stop_res = stop_at.resolve() if stop_at is not None else None
    cur = abs_p
    while True:
        if os.path.islink(cur):
            return False, f"refusing symlink path component: {cur}"
        if stop_res is not None:
            try:
                if cur == stop_res:
                    break
            except OSError:
                pass
        if cur.parent == cur:
            break
        cur = cur.parent
    return True, None


def validate_smoke_stamp(stamp: Any) -> tuple[bool, str | None]:
    """Restrict smoke ``--stamp`` to a single safe path component (no separators, no traversal)."""
    if not isinstance(stamp, str) or not stamp:
        return False, f"invalid smoke stamp (must be non-empty string): {stamp!r}"
    if stamp in (".", ".."):
        return False, f"invalid smoke stamp (dot component refused): {stamp!r}"
    if "/" in stamp or "\\" in stamp or ".." in stamp:
        return False, f"invalid smoke stamp (path separators/traversal refused): {stamp!r}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", stamp):
        return False, f"invalid smoke stamp (allowed [A-Za-z0-9._-]+): {stamp!r}"
    return True, None


def check_contained_path(path: Path, root: Path, *, allow_equal: bool = False) -> tuple[bool, str | None]:
    """Reject lexical symlink components BEFORE resolution and require resolved containment under ``root``."""
    raw = Path(path)
    if ".." in raw.parts:
        return False, f"path traversal '..' refused: {raw}"
    raw_abs = raw if raw.is_absolute() else (Path.cwd() / raw)
    raw_abs = Path(os.path.abspath(str(raw_abs)))
    root_abs = Path(os.path.abspath(str(root)))
    # lexical walk BEFORE any resolve(): reject symlinks on path or any parent up to root
    cur = raw_abs
    while True:
        if os.path.islink(cur):
            return False, f"symlink component refused before resolution: {cur}"
        if cur == root_abs or cur.parent == cur:
            break
        cur = cur.parent
    try:
        root_res = root_abs.resolve()
    except OSError as exc:
        return False, f"cannot resolve root {root}: {exc}"
    if os.path.islink(root_abs):
        return False, f"symlink root refused: {root_abs}"
    try:
        res = raw_abs.resolve()
    except OSError as exc:
        return False, f"cannot resolve {raw}: {exc}"
    try:
        rel = res.relative_to(root_res)
    except ValueError:
        return False, f"resolved path {res} is outside {root_res}"
    if not allow_equal and rel == Path("."):
        return False, f"resolved path {res} must be a strict child of {root_res}"
    return True, None


def validate_smoke_outdir_containment(path: Path, *, smoke_root: Path | None = None, allow_equal: bool = False) -> tuple[bool, str | None]:
    root = Path(smoke_root) if smoke_root is not None else SMOKE_ROOT
    return check_contained_path(path, root, allow_equal=allow_equal)


def validate_smoke_expdir_containment(path: Path, *, smoke_exp_root: Path | None = None, allow_equal: bool = False) -> tuple[bool, str | None]:
    root = Path(smoke_exp_root) if smoke_exp_root is not None else SMOKE_EXP_ROOT
    return check_contained_path(path, root, allow_equal=allow_equal)


def write_pending_charge(
    directory: Path,
    run_id: str,
    run_rec: dict[str, Any],
    *,
    error: str,
    owner_run_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist a recoverable pending-charge record (used when ledger append/registration fails)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_id))[:120] or "attempt"
    path = directory / f"pending_charge_{safe}.json"
    payload = {
        "schema_version": "phase3b_pending_charge_v1",
        "run_id": str(run_id),
        "owner_run_id": str(owner_run_id) if owner_run_id is not None else None,
        "error": str(error),
        "recorded_at": now_iso(),
        "run_rec": run_rec,
        "ledger_append_state": "UNCHARGED_PENDING",
    }
    if extra:
        payload.update(extra)
    # tolerate an existing pending file for the same attempt: overwrite atomically
    atomic_json(path, payload)
    return path


def sum_unique_ledger_charges(
    led: dict[str, Any],
    *,
    exclude_run_ids: set[str] | None = None,
    exclude_suite_run_id: str | None = None,
) -> dict[str, Any]:
    """Sum all ledger run wall_s ONCE by unique run_id, excluding current suite attempts/owner."""
    excl = {str(x) for x in (exclude_run_ids or set())}
    if exclude_suite_run_id is not None:
        excl.add(str(exclude_suite_run_id))
    seen: set[str] = set()
    total = 0.0
    included = 0
    skipped = 0
    for r in led.get("runs", []) or []:
        rid = str(r.get("run_id", ""))
        if not rid:
            skipped += 1
            continue
        if rid in excl:
            skipped += 1
            continue
        if r.get("suite_run_id") is not None and exclude_suite_run_id is not None and str(r.get("suite_run_id")) == str(exclude_suite_run_id):
            skipped += 1
            continue
        if rid in seen:
            skipped += 1
            continue
        seen.add(rid)
        total += max(0.0, float(r.get("wall_s", 0.0) or 0.0))
        included += 1
    return {"total_s": total, "included_runs": included, "skipped_runs": skipped, "unique_run_ids": len(seen)}


def validate_ledger_path(
    led_path: Path,
    *,
    allow_test_ledger_path: bool = False,
) -> tuple[bool, str | None]:
    """Enforce canonical Phase 3B ledger path in production and ban symlinks/``..`` always."""
    raw = Path(led_path)
    if ".." in raw.parts:
        return False, f"refusing parent traversal '..' in ledger path: {raw}"
    abs_p = raw if raw.is_absolute() else (Path.cwd() / raw)
    if os.path.islink(abs_p):
        return False, f"refusing symlink ledger path: {abs_p}"
    ok_sym, sym_err = check_no_symlink_components(abs_p, stop_at=ROOT if not allow_test_ledger_path else abs_p.parent)
    if not ok_sym:
        return False, sym_err
    if not allow_test_ledger_path:
        if abs_p.resolve() != CANONICAL_LEDGER:
            return (
                False,
                f"non-canonical ledger path refused: {abs_p} (must equal {CANONICAL_LEDGER})",
            )
    return True, None


def _ensure_valid_ledger_path(led_path: Path, *, allow_test_ledger_path: bool = False) -> Path:
    ok, err = validate_ledger_path(led_path, allow_test_ledger_path=allow_test_ledger_path)
    if not ok:
        raise ValueError(err or f"invalid ledger path: {led_path}")
    return Path(os.path.abspath(str(led_path)))


def atomic_json(path: Path, obj: Any, *, stop_at: Path | None = None, mode: int = 0o644) -> None:
    """Atomically write JSON without following leaf symlinks."""
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.islink(abs_p):
        raise RuntimeError(f"refusing to write JSON through symlink: {abs_p}")
    if stop_at is not None:
        ok_sym, sym_err = check_no_symlink_components(abs_p, stop_at=stop_at)
        if not ok_sym:
            raise RuntimeError(sym_err)
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = abs_p.with_name(f"{abs_p.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    payload = (json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"temp file is not a regular file: {tmp}")
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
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


def _opt_float(v: Any, default: float | None = None) -> float | None:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return default


def _read_phase3b_start(project_state_path: Path = DEFAULT_PROJECT_STATE) -> tuple[str, float, str]:
    """Read ``phase3b_start`` from ``PROJECT_STATE.json`` with fallback to current time."""
    try:
        st = load_json(project_state_path)
        p3b = st.get("phase3b_start")
        if isinstance(p3b, dict):
            iso = p3b.get("start_iso")
            epoch = _opt_float(p3b.get("start_epoch"))
            if isinstance(iso, str) and iso and epoch is not None and epoch > 0:
                return iso, epoch, str(project_state_path)
    except Exception:  # noqa: BLE001
        pass
    now_e = float(time.time())
    return now_iso(), now_e, "fallback_current_time"


def default_ledger(project_state_path: Path = DEFAULT_PROJECT_STATE) -> dict[str, Any]:
    start_iso, start_epoch, start_source = _read_phase3b_start(project_state_path)
    now = float(time.time())
    elapsed = max(0.0, now - start_epoch)
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase3b",
        "orca_run_id": ORCA_RUN_ID,
        "base_commit": BASE_COMMIT,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "server_rental_tracking": {
            "phase3b_start_iso": start_iso,
            "phase3b_start_epoch": start_epoch,
            "phase3b_start_source": start_source,
            "phase3b_rental_wall_s": elapsed,
            "phase3b_rental_wall_h": elapsed / 3600.0,
            "phase3b_rental_elapsed_s": elapsed,
            "phase3b_rental_elapsed_h": elapsed / 3600.0,
            "hard_rental_cap_enforced": False,
            "obsolete_20h_rental_cap_revived": False,
            "auto_shutdown_enabled": False,
            "note": (
                "Server rental wall-clock elapsed tracked STRICTLY SEPARATELY from experimental GPU time. "
                "No purchases/shutdown; user-managed recharge; the obsolete 20 h rental cap is cancelled "
                "and NOT enforced; respect newer user directions and the Jan 16 study cutoff."
            ),
        },
        "project_gpu_cumulative": {
            "prior_used_s": PRIOR_USED_S,
            "prior_used_h": PRIOR_USED_H,
            "prior_breakdown": dict(PRIOR_BREAKDOWN),
            "prior_ledger_path": str(PHASE3A_LEDGER_PATH.relative_to(ROOT)),
            "prior_ledger_sha256": PHASE3A_LEDGER_SHA256,
        },
        "phase3b_budget": {
            "phase3b_gpu_used_s": 0.0,
            "phase3b_gpu_used_h": 0.0,
            "project_total_gpu_used_s": PRIOR_USED_S,
            "project_total_gpu_used_h": PRIOR_USED_H,
            "stage3_1_planning_line_gpu_h": STAGE3_1_PLANNING_LINE_GPU_H,
            "stage3_1_forecast_range_gpu_h": [STAGE3_1_FORECAST_LOW_GPU_H, STAGE3_1_FORECAST_HIGH_GPU_H],
            "stage3_1_planning_line_exceeded": False,
            "planning_line_warning": None,
            "advisory_only": True,
            "auto_shutdown_on_planning_line": False,
            "per_run_safety_wall_cap_s": 5400.0,
        },
        "active_run": None,
        "runs": [],
    }


def _planning_line_status(gpu_used_h: float, projected_gpu_h: float | None = None) -> dict[str, Any]:
    reference_h = max(float(gpu_used_h), float(projected_gpu_h)) if projected_gpu_h is not None else float(gpu_used_h)
    exceeded = reference_h > STAGE3_1_PLANNING_LINE_GPU_H
    warning = None
    if exceeded:
        warning = (
            f"[P3B_BUDGET WARNING] Stage 3-1 planning line {STAGE3_1_PLANNING_LINE_GPU_H:.1f} GPU-h exceeded "
            f"(used {gpu_used_h:.4f} h, projected {reference_h:.4f} h). Advisory only: halt and flag for "
            "coordinator review as preregistered; NO automatic shutdown and NO 20 h rental cap enforcement."
        )
        print(warning, flush=True)
    return {
        "stage3_1_planning_line_gpu_h": STAGE3_1_PLANNING_LINE_GPU_H,
        "reference_gpu_h": reference_h,
        "stage3_1_planning_line_exceeded": bool(exceeded),
        "planning_line_warning": warning,
    }


def check_planning_line(
    led: dict[str, Any] | None = None,
    *,
    projected_gpu_used_h: float | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Advisory Stage 3-1 planning-line check. Never shuts down or refuses work."""
    if led is None:
        led = load_ledger(DEFAULT_LEDGER)
    b = led.get("phase3b_budget", {})
    used_h = float(b.get("phase3b_gpu_used_h", 0.0))
    status = _planning_line_status(used_h, projected_gpu_used_h if projected_gpu_used_h is None else float(projected_gpu_used_h))
    if not log:
        status.pop("planning_line_warning", None)
    return status


def load_ledger(
    path: Path = DEFAULT_LEDGER,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Load ledger and validate ``schema_version`` BEFORE applying any defaults."""
    checked = _ensure_valid_ledger_path(Path(path), allow_test_ledger_path=_allow_test_ledger_path)
    if not os.path.lexists(checked):
        return default_ledger(project_state_path)
    if os.path.islink(checked):
        raise ValueError(f"refusing symlink ledger file: {checked}")
    if not checked.is_file():
        raise ValueError(f"ledger path is not a regular file: {checked}")
    raw = load_json(checked)
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected ledger JSON type {type(raw).__name__} (expected dict)")
    if "schema_version" not in raw or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected ledger schema_version {raw.get('schema_version')!r} != {SCHEMA_VERSION!r} at {checked}"
        )
    base = default_ledger(project_state_path)
    for k, v in base.items():
        raw.setdefault(k, v)
    for k, v in base["phase3b_budget"].items():
        raw["phase3b_budget"].setdefault(k, v)
    for k, v in base["server_rental_tracking"].items():
        raw["server_rental_tracking"].setdefault(k, v)
    for k, v in base["project_gpu_cumulative"].items():
        raw["project_gpu_cumulative"].setdefault(k, v)
    return raw


@contextmanager
def ledger_flock(led_path: Path = DEFAULT_LEDGER, *, _allow_test_ledger_path: bool = False):
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    lock_path = Path(f"{checked}.lock")
    if os.path.islink(lock_path):
        raise ValueError(f"refusing symlink ledger lock file: {lock_path}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"ledger lock is not a regular file: {lock_path}")
        with os.fdopen(fd, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except BaseException:
        raise


def recompute_totals(led: dict[str, Any], *, now_epoch: float | None = None, clear_active: bool = False) -> dict[str, Any]:
    now = float(time.time() if now_epoch is None else now_epoch)
    runs = led.setdefault("runs", [])
    used = float(sum(float(r.get("wall_s", 0.0) or 0.0) for r in runs))
    cum = led.setdefault("project_gpu_cumulative", {})
    prior = float(cum.get("prior_used_s", PRIOR_USED_S))
    cum["prior_used_s"] = prior
    cum["prior_used_h"] = prior / 3600.0
    cum.setdefault("prior_ledger_sha256", PHASE3A_LEDGER_SHA256)

    b = led.setdefault("phase3b_budget", {})
    b["phase3b_gpu_used_s"] = used
    b["phase3b_gpu_used_h"] = used / 3600.0
    b["project_total_gpu_used_s"] = prior + used
    b["project_total_gpu_used_h"] = (prior + used) / 3600.0
    b["stage3_1_planning_line_gpu_h"] = STAGE3_1_PLANNING_LINE_GPU_H
    b["advisory_only"] = True
    b["auto_shutdown_on_planning_line"] = False
    b.setdefault("per_run_safety_wall_cap_s", 5400.0)
    b.update(_planning_line_status(b["phase3b_gpu_used_h"], b.get("forecast_projected_gpu_h")))

    # Rental wall-clock: strictly separate from experimental GPU totals; advisory only.
    sr = led.setdefault("server_rental_tracking", {})
    start = _opt_float(sr.get("phase3b_start_epoch"), now)
    elapsed = max(0.0, now - (start if start is not None else now))
    sr["phase3b_rental_wall_s"] = elapsed
    sr["phase3b_rental_wall_h"] = elapsed / 3600.0
    sr["phase3b_rental_elapsed_s"] = elapsed
    sr["phase3b_rental_elapsed_h"] = elapsed / 3600.0
    sr["hard_rental_cap_enforced"] = False
    sr["obsolete_20h_rental_cap_revived"] = False
    sr["auto_shutdown_enabled"] = False

    if clear_active:
        led["active_run"] = None
    led["updated_at"] = now_iso()
    return led


def budget_snapshot(led: dict[str, Any], *, now_epoch: float | None = None, projected_gpu_used_h: float | None = None) -> dict[str, Any]:
    now = float(time.time() if now_epoch is None else now_epoch)
    b = led.get("phase3b_budget", {})
    sr = led.get("server_rental_tracking", {})
    cum = led.get("project_gpu_cumulative", {})
    start = _opt_float(sr.get("phase3b_start_epoch"), now)
    elapsed = max(0.0, now - (start if start is not None else now))
    act = led.get("active_run")
    safe_act = None
    if isinstance(act, dict):
        safe_act = {k: v for k, v in act.items() if k != "handshake_token"}
    planning = _planning_line_status(float(b.get("phase3b_gpu_used_h", 0.0)), projected_gpu_used_h)
    return {
        "schema_version": led.get("schema_version"),
        "phase": led.get("phase"),
        "orca_run_id": led.get("orca_run_id"),
        "base_commit": led.get("base_commit"),
        "prior_used_s": float(cum.get("prior_used_s", PRIOR_USED_S)),
        "prior_used_h": float(cum.get("prior_used_h", PRIOR_USED_H)),
        "prior_ledger_sha256": cum.get("prior_ledger_sha256", PHASE3A_LEDGER_SHA256),
        "phase3b_gpu_used_s": float(b.get("phase3b_gpu_used_s", 0.0)),
        "phase3b_gpu_used_h": float(b.get("phase3b_gpu_used_h", 0.0)),
        "project_total_gpu_used_s": float(b.get("project_total_gpu_used_s", PRIOR_USED_S)),
        "project_total_gpu_used_h": float(b.get("project_total_gpu_used_h", PRIOR_USED_H)),
        # Strictly separate server rental wall-clock accounting.
        "phase3b_rental_wall_s": elapsed,
        "phase3b_rental_wall_h": elapsed / 3600.0,
        "phase3b_start_iso": sr.get("phase3b_start_iso"),
        "phase3b_start_epoch": start,
        "hard_rental_cap_enforced": False,
        "obsolete_20h_rental_cap_revived": False,
        "per_run_safety_wall_cap_s": float(b.get("per_run_safety_wall_cap_s", 5400.0)),
        **planning,
        "runs_recorded": len(led.get("runs", [])),
        "active_run": safe_act,
    }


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


def resolve_orphan_alive(led: dict[str, Any]) -> dict[str, Any] | None:
    act = led.get("active_run")
    if not isinstance(act, dict):
        return None
    for key in ("pid", "child_pid", "supervisor_pid"):
        if _pid_alive(act.get(key)):
            return act
    return None


def is_outdir_active_in_ledger(led: dict[str, Any], outdir: Path) -> bool:
    act = resolve_orphan_alive(led)
    if not act:
        return False
    act_out = act.get("out_dir")
    if not act_out:
        return False
    try:
        return Path(str(act_out)).resolve() == Path(outdir).resolve()
    except OSError:
        return False


def check_project_state_launchable(project_state_path: Path = DEFAULT_PROJECT_STATE) -> tuple[bool, list[str], dict[str, Any]]:
    """Return ``(ok, errors, info)``. Refuses GPU launch when PROJECT_STATE indicates pause."""
    errors: list[str] = []
    info: dict[str, Any] = {}
    try:
        st = load_json(project_state_path)
        status = str(st.get("status", ""))
        pr = str(st.get("pause_reason", "") or "")
        info = {
            "status": status,
            "pause_reason": st.get("pause_reason"),
            "updated_at": st.get("updated_at"),
            "path": str(project_state_path),
        }
        if status.upper() in PAUSE_STATES or pr.upper() in PAUSE_STATES:
            errors.append(f"PROJECT_STATE paused: status={status!r} pause_reason={pr!r}")
        elif status != "RUNNING":
            errors.append(f"PROJECT_STATE not RUNNING: status={status!r} pause_reason={pr!r}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cannot read PROJECT_STATE.json ({project_state_path}): {exc}")
    return len(errors) == 0, errors, info


def reserve_active_run(
    led_path: Path,
    active_rec: dict[str, Any],
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    require_running: bool = True,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Atomically reserve ``active_run`` under flock BEFORE spawning a child process."""
    rid = str(active_rec.get("run_id", ""))
    tok = str(active_rec.get("handshake_token", ""))
    if not rid:
        raise ValueError("reserve_active_run requires non-empty run_id")
    if not tok:
        raise ValueError("reserve_active_run requires non-empty handshake_token")
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        if require_running:
            ok, errs, _ = check_project_state_launchable(project_state_path)
            if not ok:
                raise RuntimeError("Refusing to reserve active_run: " + " | ".join(errs))
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        # R4 P0 #1b: reject ANY unresolved active_run under the same flock (incl. REAP_UNVERIFIED /
        # reap_error / retained pgid, even when all recorded PIDs are dead); mirrors check_active_run_absent.
        active_errs = check_active_run_absent(led)
        if active_errs:
            raise RuntimeError("Refusing to reserve active_run: " + " | ".join(active_errs))
        existing_ids = {str(r.get("run_id")) for r in led.get("runs", []) if r.get("run_id")}
        if rid in existing_ids:
            raise ValueError(f"Duplicate run_id {rid!r} refused during reservation")
        rec = dict(active_rec)
        rec.setdefault("handshake_consumed", False)
        rec.setdefault("reserved_at", now_iso())
        led["active_run"] = rec
        recompute_totals(led, clear_active=False)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def update_active_run(
    led_path: Path,
    *,
    run_id: str,
    handshake_token: str,
    updates: dict[str, Any],
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    require_running: bool = False,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Update fields on an owned ``active_run`` reservation under flock."""
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        if require_running:
            ok, errs, _ = check_project_state_launchable(project_state_path)
            if not ok:
                raise RuntimeError("Refusing to update active_run: " + " | ".join(errs))
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        act = led.get("active_run")
        if not isinstance(act, dict):
            raise RuntimeError("active_run missing during update")
        if str(act.get("run_id", "")) != str(run_id):
            raise RuntimeError(f"active_run run_id mismatch: {act.get('run_id')!r} != {run_id!r}")
        if not hmac.compare_digest(str(act.get("handshake_token", "")), str(handshake_token)):
            raise RuntimeError("active_run handshake_token mismatch")
        act.update(updates)
        recompute_totals(led, clear_active=False)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def verify_active_run_ownership(
    led_path: Path,
    *,
    run_id: str,
    handshake_token: str,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    consume_handshake: bool = False,
    _allow_test_ledger_path: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify PROJECT_STATE is RUNNING and ledger ``active_run`` matches ``(run_id, handshake_token)``."""
    errors: list[str] = []
    info: dict[str, Any] = {}
    if not run_id or not handshake_token:
        return False, ["missing run_id or handshake_token"], info
    try:
        checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
        with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
            ok_ps, ps_errs, ps_info = check_project_state_launchable(project_state_path)
            info["project_state"] = ps_info
            if not ok_ps:
                errors.extend(ps_errs)
            led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
            act = led.get("active_run")
            if not isinstance(act, dict):
                errors.append("ledger active_run is empty")
            else:
                if str(act.get("run_id", "")) != str(run_id):
                    errors.append(f"active_run run_id mismatch: {act.get('run_id')!r} != {run_id!r}")
                if not hmac.compare_digest(str(act.get("handshake_token", "")), str(handshake_token)):
                    errors.append("active_run handshake_token mismatch")
                if consume_handshake and not errors:
                    if bool(act.get("handshake_consumed", False)):
                        errors.append("handshake_token already consumed")
                    else:
                        act["handshake_consumed"] = True
                        act["handshake_consumed_at"] = now_iso()
                        act["child_pid"] = os.getpid()
                        recompute_totals(led, clear_active=False)
                        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
                info["active_run_id"] = act.get("run_id")
                info["handshake_consumed"] = bool(act.get("handshake_consumed", False))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ownership verification error: {type(exc).__name__}: {exc}")
    return len(errors) == 0, errors, info


def wait_and_verify_child_ownership(
    led_path: Path,
    *,
    run_id: str,
    handshake_token: str,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    timeout_s: float = 10.0,
    poll_interval_s: float = 0.025,
    consume_handshake: bool = True,
    _allow_test_ledger_path: bool = False,
    _child_pid_override: int | None = None,
    _parent_pid_override: int | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Wait until supervisor registers this child's PID, verify live supervisor/parent, and consume token."""
    info: dict[str, Any] = {}
    if not run_id or not handshake_token:
        return False, ["missing run_id or handshake_token"], info
    my_pid = int(os.getpid() if _child_pid_override is None else _child_pid_override)
    ppid = int(os.getppid() if _parent_pid_override is None else _parent_pid_override)
    info["child_pid"] = my_pid
    info["ppid"] = ppid
    if ppid <= 1:
        return False, [f"invalid or orphaned parent PID (ppid={ppid} <= 1)"], info
    if not _pid_alive(ppid):
        return False, [f"parent supervisor PID {ppid} is not alive"], info

    try:
        checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    except Exception as exc:  # noqa: BLE001
        return False, [f"invalid ledger path: {exc}"], info

    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
                ok_ps, ps_errs, ps_info = check_project_state_launchable(project_state_path)
                info["project_state"] = ps_info
                if not ok_ps:
                    return False, ps_errs, info
                led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
                act = led.get("active_run")
                if not isinstance(act, dict):
                    return False, ["ledger active_run is empty"], info
                if str(act.get("run_id", "")) != str(run_id):
                    return False, [f"active_run run_id mismatch: {act.get('run_id')!r} != {run_id!r}"], info
                if not hmac.compare_digest(str(act.get("handshake_token", "")), str(handshake_token)):
                    return False, ["active_run handshake_token mismatch"], info

                sup_pid = act.get("supervisor_pid")
                info["supervisor_pid"] = sup_pid
                if not isinstance(sup_pid, int) or isinstance(sup_pid, bool) or sup_pid <= 1:
                    return False, [f"active_run missing valid supervisor_pid ({sup_pid!r})"], info
                if sup_pid != ppid:
                    return False, [f"supervisor_pid mismatch: active_run={sup_pid} != ppid={ppid}"], info
                if not _pid_alive(sup_pid):
                    return False, [f"supervisor_pid {sup_pid} is not alive"], info

                reg_pid = act.get("pid")
                info["registered_pid"] = reg_pid
                if reg_pid is not None:
                    if not isinstance(reg_pid, int) or isinstance(reg_pid, bool) or reg_pid != my_pid:
                        return False, [f"active_run pid mismatch: registered={reg_pid!r} != child={my_pid}"], info
                    if consume_handshake:
                        if bool(act.get("handshake_consumed", False)):
                            return False, ["handshake_token already consumed"], info
                        act["handshake_consumed"] = True
                        act["handshake_consumed_at"] = now_iso()
                        act["child_pid"] = my_pid
                        recompute_totals(led, clear_active=False)
                        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
                    info["active_run_id"] = act.get("run_id")
                    info["handshake_consumed"] = bool(act.get("handshake_consumed", False))
                    return True, [], info
        except Exception as exc:  # noqa: BLE001
            return False, [f"ownership verification error: {type(exc).__name__}: {exc}"], info

        if time.monotonic() >= deadline:
            return False, [f"timed out after {timeout_s:.2f}s waiting for active_run.pid == {my_pid}"], info
        time.sleep(max(0.005, float(poll_interval_s)))


def set_active_run(
    led_path: Path,
    active_rec: dict[str, Any] | None,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    require_running: bool = False,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    if require_running and active_rec is not None:
        ok, errs, _ = check_project_state_launchable(project_state_path)
        if not ok:
            raise RuntimeError("Refusing to set active_run: " + " | ".join(errs))
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        if active_rec is not None:
            orphan = resolve_orphan_alive(led)
            if orphan is not None:
                raise RuntimeError(f"Refusing to set active_run while alive run exists: {orphan}")
        led["active_run"] = active_rec
        recompute_totals(led, clear_active=(active_rec is None))
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def append_run(
    led_path: Path,
    run_rec: dict[str, Any],
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    now_epoch: float | None = None,
    clear_active: bool = True,
    clear_active_if_run_id: str | None = None,
    expected_owner_run_id: str | None = None,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    wall_s = float(run_rec.get("wall_s", 0.0) or 0.0)
    if wall_s < 0.0:
        raise ValueError(f"Refusing negative wall_s in run_rec: {wall_s}")
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        if expected_owner_run_id is not None:
            act = led.get("active_run")
            if not isinstance(act, dict):
                raise RuntimeError(
                    f"Refusing append_run for {run_rec.get('run_id')!r}: expected owner {expected_owner_run_id!r} but active_run is missing"
                )
            if str(act.get("run_id", "")) != str(expected_owner_run_id):
                raise RuntimeError(
                    f"Refusing append_run for {run_rec.get('run_id')!r}: active_run owner {act.get('run_id')!r} != expected owner {expected_owner_run_id!r}"
                )
        existing_ids = {str(r.get("run_id")) for r in led.get("runs", []) if r.get("run_id")}
        rid = str(run_rec.get("run_id", ""))
        if not rid:
            raise ValueError("run_rec missing non-empty run_id")
        if rid in existing_ids:
            raise ValueError(f"Duplicate run_id {rid!r} refused")
        led.setdefault("runs", []).append(run_rec)
        should_clear = clear_active
        if clear_active_if_run_id is not None:
            act = led.get("active_run")
            should_clear = isinstance(act, dict) and str(act.get("run_id", "")) == str(clear_active_if_run_id)
        recompute_totals(led, now_epoch=now_epoch, clear_active=should_clear)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def abort_active_run(
    led_path: Path,
    run_rec: dict[str, Any],
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Cleanup helper: record a failed/aborted run (if not yet recorded) and clear matching active_run."""
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    rid = str(run_rec.get("run_id", ""))
    wall_s = max(0.0, float(run_rec.get("wall_s", 0.0) or 0.0))
    rec = dict(run_rec)
    rec["wall_s"] = wall_s
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        existing_ids = {str(r.get("run_id")) for r in led.get("runs", []) if r.get("run_id")}
        if rid and rid not in existing_ids:
            led.setdefault("runs", []).append(rec)
        act = led.get("active_run")
        clear_now = isinstance(act, dict) and (not rid or str(act.get("run_id", "")) == rid)
        recompute_totals(led, clear_active=clear_now)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def register_frozen_checkpoint(
    lock_path: Path,
    *,
    arm: str,
    train_seed: int,
    aux_height_weight: float,
    model_path: Path,
    sidecar_path: Path | None = None,
) -> dict[str, Any]:
    """Register a completed ``model_<it>.pt`` + sidecar pair in ``frozen_checkpoints_p3b.json``.

    Idempotent when hashes match; refuses to overwrite an existing entry with conflicting hashes.
    """
    lock_p = Path(os.path.abspath(str(lock_path)))
    model_p = Path(model_path).resolve()
    side_p = Path(sidecar_path).resolve() if sidecar_path is not None else model_p.with_name(
        "acp_state_" + model_p.name[len("model_"):]
    )
    key = model_p.name
    if not model_p.is_file() or not side_p.is_file():
        return {"ok": False, "error": f"checkpoint pair missing: {model_p} / {side_p}"}
    entry = {
        "model_path": str(model_p),
        "sidecar_path": str(side_p),
        "model_bytes": int(model_p.stat().st_size),
        "model_sha256": sha256_file(model_p),
        "sidecar_bytes": int(side_p.stat().st_size),
        "sidecar_sha256": sha256_file(side_p),
    }
    lock_file = lock_p.with_name(lock_p.name + ".lock")
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if lock_p.is_file():
            doc = load_json(lock_p)
            if not isinstance(doc, dict):
                raise RuntimeError(f"frozen lock {lock_p} is not a JSON object")
        else:
            doc = {"schema_version": "phase3b_frozen_checkpoints_v1", "arms": {}}
        if doc.get("schema_version") != "phase3b_frozen_checkpoints_v1":
            raise RuntimeError(f"unexpected frozen lock schema_version {doc.get('schema_version')!r} at {lock_p}")
        arms = doc.setdefault("arms", {})
        arm_rec = arms.get(arm)
        if not isinstance(arm_rec, dict):
            arm_rec = {}
            arms[arm] = arm_rec
        if "train_seed" in arm_rec and int(arm_rec["train_seed"]) != int(train_seed):
            raise RuntimeError(f"frozen lock {arm} train_seed {arm_rec.get('train_seed')!r} != {train_seed}")
        if "aux_height_weight" in arm_rec and float(arm_rec["aux_height_weight"]) != float(aux_height_weight):
            raise RuntimeError(f"frozen lock {arm} aux_height_weight {arm_rec.get('aux_height_weight')!r} != {aux_height_weight}")
        arm_rec["train_seed"] = int(train_seed)
        arm_rec["aux_height_weight"] = float(aux_height_weight)
        ckpts = arm_rec.setdefault("checkpoints", {})
        if key in ckpts:
            old = ckpts[key]
            for fld in ("model_sha256", "sidecar_sha256", "model_bytes", "sidecar_bytes", "model_path", "sidecar_path"):
                if old.get(fld) != entry[fld]:
                    raise RuntimeError(
                        f"refusing to overwrite locked {arm} {key} conflicting {fld}: {old.get(fld)!r} != {entry[fld]!r}"
                    )
            return {"ok": True, "unchanged": True, "entry": old, "lock_path": str(lock_p)}
        ckpts[key] = entry
        doc["updated_at"] = now_iso()
        atomic_json(lock_p, doc, stop_at=ROOT)
        return {"ok": True, "unchanged": False, "entry": entry, "lock_path": str(lock_p)}
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def gpu_compute_apps() -> list[str]:
    """Query nvidia-smi compute apps; a non-empty list means GPU busy or query unknown (fail closed)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        if r.returncode != 0:
            return [f"nvidia-smi error: {r.stderr.strip()[:200]}"]
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as exc:  # noqa: BLE001
        return [f"query_error: {exc}"]


def check_active_run_absent(led: dict[str, Any], *, exclude_run_id: str | None = None) -> list[str]:
    """Return errors when any other active/unowned reservation exists in the ledger."""
    errs: list[str] = []
    act = led.get("active_run")
    if isinstance(act, dict):
        rid = str(act.get("run_id", ""))
        if exclude_run_id is None or rid != str(exclude_run_id):
            errs.append(
                f"active_run already present: run_id={rid!r} status={act.get('status')!r} "
                f"pid={act.get('pid')!r} supervisor_pid={act.get('supervisor_pid')!r}"
            )
    orphan = resolve_orphan_alive(led)
    if orphan is not None and (exclude_run_id is None or str(orphan.get("run_id", "")) != str(exclude_run_id)):
        errs.append(f"alive active_run detected: run_id={orphan.get('run_id')!r} pid={orphan.get('pid')!r}")
    return errs


def reserve_gpu_slot(
    led_path: Path,
    *,
    run_id: str,
    record: dict[str, Any] | None = None,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    require_running: bool = True,
    check_gpu_apps: bool = True,
    gpu_apps_fn=None,
    process_checker=None,
    pid: int | None = None,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Atomically reserve the exclusive GPU slot under flock BEFORE spawning any GPU child.

    Rejects (a) any existing ``active_run`` reservation (alive or stale/unowned), (b) a duplicate
    ``run_id`` already recorded in ``runs``, (c) live GPU compute processes / nvidia-smi query
    errors, and (d) optional competing training/eval processes. Writes ``active_run`` with the
    explicit ``run_id``, ``pid`` (launcher), ``supervisor_pid=os.getpid()`` and ``status="RESERVING"``.
    """
    rid = str(run_id or "").strip()
    if not rid:
        raise ValueError("reserve_gpu_slot requires non-empty run_id")
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    apps_fn = gpu_compute_apps if gpu_apps_fn is None else gpu_apps_fn
    owner_pid = int(pid if pid is not None else os.getpid())
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        if require_running:
            ok, errs, _ = check_project_state_launchable(project_state_path)
            if not ok:
                raise RuntimeError("Refusing to reserve GPU slot: " + " | ".join(errs))
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        errs = check_active_run_absent(led)
        if errs:
            raise RuntimeError(f"Refusing to reserve GPU slot {rid!r}: " + " | ".join(errs))
        existing_ids = {str(r.get("run_id")) for r in led.get("runs", []) if r.get("run_id")}
        if rid in existing_ids:
            raise ValueError(f"Duplicate run_id {rid!r} refused during reservation")
        if check_gpu_apps:
            apps = list(apps_fn() or [])
            if apps:
                raise RuntimeError(f"Refusing to reserve GPU slot {rid!r}: GPU busy or query error: {apps[:4]}")
        if process_checker is not None:
            procs = list(process_checker() or [])
            if procs:
                raise RuntimeError(f"Refusing to reserve GPU slot {rid!r}: competing process detected: {procs[:2]}")
        rec = dict(record or {})
        rec.setdefault("start_iso", now_iso())
        rec.setdefault("start_epoch", float(time.time()))
        rec.update(
            {
                "run_id": rid,
                "pid": owner_pid,
                "supervisor_pid": int(os.getpid()),
                "status": "RESERVING",
                "reserved_at": now_iso(),
            }
        )
        led["active_run"] = rec
        recompute_totals(led, clear_active=False)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def update_run_slot(
    led_path: Path,
    *,
    run_id: str,
    updates: dict[str, Any],
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    require_running: bool = False,
    owner_pid: int | None = None,
    enforce_owner: bool = True,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Update fields of an owned ``active_run`` reservation (matched by explicit ``run_id``) under flock."""
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        if require_running:
            ok, errs, _ = check_project_state_launchable(project_state_path)
            if not ok:
                raise RuntimeError("Refusing to update active_run: " + " | ".join(errs))
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        act = led.get("active_run")
        if not isinstance(act, dict):
            raise RuntimeError("active_run missing during update")
        if str(act.get("run_id", "")) != str(run_id):
            raise RuntimeError(f"active_run run_id mismatch: {act.get('run_id')!r} != {run_id!r}")
        if enforce_owner:
            owner = int(owner_pid if owner_pid is not None else os.getpid())
            sup = act.get("supervisor_pid")
            cur_pid = act.get("pid")
            if (sup is None or int(sup) != owner) and (cur_pid is None or int(cur_pid) != owner):
                raise RuntimeError(
                    f"active_run ownership mismatch: supervisor_pid={sup!r} pid={cur_pid!r} caller={owner}"
                )
        act.update(updates)
        recompute_totals(led, clear_active=False)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def clear_active_run_by_id(
    led_path: Path,
    run_id: str,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Clear ``active_run`` only when its ``run_id`` matches ``run_id`` exactly."""
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        act = led.get("active_run")
        cleared = isinstance(act, dict) and str(act.get("run_id", "")) == str(run_id)
        recompute_totals(led, clear_active=cleared)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


class ProcessGroupReapError(RuntimeError):
    """Raised when a process group cannot be CONFIRMED gone (ESRCH) before the reap deadlines,
    or when the group liveness probe fails with a non-ESRCH OSError (unknown liveness)."""

    def __init__(
        self,
        message: str,
        *,
        pid: int | None = None,
        pgid: int | None = None,
        reason: str = "unverified",
        leader_returncode: int | None = None,
    ):
        super().__init__(message)
        self.pid = pid
        self.pgid = pgid
        self.reason = reason
        self.leader_returncode = leader_returncode


def _group_liveness(pgid: int | None, proc=None) -> tuple[bool | None, str | None]:
    """Return ``(alive, error)`` for a process group.

    ``error is not None`` means liveness is UNKNOWN (probe failed with a non-ESRCH OSError);
    callers must never interpret an unknown probe as dead. ``ProcessLookupError``/ESRCH is the
    only confirmed-gone result (returns ``(False, None)``).
    """
    if pgid is not None:
        try:
            os.killpg(pgid, 0)
            return True, None
        except ProcessLookupError:
            return False, None
        except OSError as exc:
            if getattr(exc, "errno", None) == errno.ESRCH:
                return False, None
            return None, f"killpg({pgid}, 0) failed: errno={getattr(exc, 'errno', None)} ({exc})"
    if proc is not None:
        try:
            return (proc.poll() is None), None
        except Exception as exc:  # noqa: BLE001
            return None, f"proc.poll failed: {type(exc).__name__}: {exc}"
    return False, None


def _group_alive(pgid: int | None, proc=None) -> bool:
    """True while the process group has a live member; raises ``ProcessGroupReapError`` on unknown probe."""
    alive, err = _group_liveness(pgid, proc)
    if err is not None:
        raise ProcessGroupReapError(
            f"process group liveness probe failed: {err}",
            pid=int(getattr(proc, "pid", 0) or 0) if proc is not None else None,
            pgid=pgid, reason=f"probe_failed: {err}", leader_returncode=None,
        )
    return bool(alive)


def reap_process_group(
    proc,
    pgid: int | None = None,
    *,
    grace_s: float = 5.0,
    kill_wait_s: float = 10.0,
    poll_interval_s: float = 0.02,
) -> int | None:
    """Reap a child process GROUP: SIGTERM, wait ``grace_s``, then SIGKILL; polls ``os.killpg(pgid, 0)``
    until ALL descendants in the group exit (confirmed ESRCH) before returning.

    Raises ``ProcessGroupReapError`` if the group is NOT confirmed gone by the deadline or if the
    group probe raises a non-ESRCH OSError. Never returns the leader's exit code while the group
    is still alive or its liveness is unverified.
    """
    if proc is None and pgid is None:
        return None
    leader_pid = int(getattr(proc, "pid", 0) or 0) if proc is not None else None
    rc: int | None = None
    if proc is not None:
        try:
            rc = proc.poll()
        except Exception as exc:  # noqa: BLE001
            raise ProcessGroupReapError(
                f"leader poll failed for pid={leader_pid}: {type(exc).__name__}: {exc}",
                pid=leader_pid, pgid=pgid, reason="leader_poll_failed", leader_returncode=None,
            ) from exc

    def _probe() -> tuple[bool | None, str | None]:
        nonlocal rc
        if proc is not None:
            try:
                lrc = proc.poll()  # reap leader zombie so killpg(pgid, 0) reflects surviving descendants
            except Exception as exc:  # noqa: BLE001
                return None, f"leader poll failed: {type(exc).__name__}: {exc}"
            if lrc is not None:
                rc = lrc
        if pgid is not None:
            try:
                os.killpg(pgid, 0)
                return True, None
            except ProcessLookupError:
                return False, None
            except OSError as exc:
                if getattr(exc, "errno", None) == errno.ESRCH:
                    return False, None
                return None, f"killpg({pgid}, 0) failed: errno={getattr(exc, 'errno', None)} ({exc})"
        if proc is not None:
            try:
                return (proc.poll() is None), None
            except Exception as exc:  # noqa: BLE001
                return None, f"leader poll failed: {type(exc).__name__}: {exc}"
        return False, None

    def _raise_unverified(reason: str, detail: str = "") -> None:
        raise ProcessGroupReapError(
            f"process group reap unverified (pid={leader_pid}, pgid={pgid}): {reason}"
            + (f" [{detail}]" if detail else ""),
            pid=leader_pid, pgid=pgid, reason=reason, leader_returncode=rc,
        )

    def _signal_group(sig: int) -> str | None:
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            elif proc is not None:
                proc.send_signal(sig)
        except ProcessLookupError:
            pass
        except OSError as exc:
            if getattr(exc, "errno", None) != errno.ESRCH:
                return f"signal {sig} failed: errno={getattr(exc, 'errno', None)} ({exc})"
        return None

    alive, err = _probe()
    if err is not None:
        _raise_unverified("probe_failed_initial", err)
    if alive is False:
        if proc is not None:
            try:
                if proc.poll() is None:
                    rc = proc.wait(timeout=5.0)
                else:
                    rc = proc.poll()
            except Exception:  # noqa: BLE001
                pass
        return rc

    sig_err = _signal_group(signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, float(grace_s))
    while True:
        alive, err = _probe()
        if err is not None:
            _raise_unverified("probe_failed_during_grace", err)
        if alive is False:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.001, float(poll_interval_s)))
    if alive is True:
        kill_err = _signal_group(signal.SIGKILL)
        kill_deadline = time.monotonic() + max(0.0, float(kill_wait_s))
        while True:
            alive, err = _probe()
            if err is not None:
                _raise_unverified("probe_failed_after_sigkill", err)
            if alive is False:
                break
            if time.monotonic() >= kill_deadline:
                _raise_unverified(
                    "group_still_alive_after_deadline",
                    f"sigterm_err={sig_err}, sigkill_err={kill_err}, leader_rc={rc}",
                )
            time.sleep(max(0.001, float(poll_interval_s)))
    # Group confirmed gone (ESRCH): reap leader if needed.
    if proc is not None:
        try:
            if proc.poll() is None:
                rc = proc.wait(timeout=5.0)
            else:
                rc = proc.poll()
        except Exception:  # noqa: BLE001
            pass
    return rc


def touch_rental_elapsed(
    led_path: Path = DEFAULT_LEDGER,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    now_epoch: float | None = None,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    checked = _ensure_valid_ledger_path(Path(led_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        recompute_totals(led, now_epoch=now_epoch, clear_active=False)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--project-state", default=str(DEFAULT_PROJECT_STATE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Print read-only budget snapshot")
    sub.add_parser("init", help="Atomically write the default ledger (0 runs) if absent")
    sub.add_parser("touch", help="Atomically update rental elapsed & recompute totals")
    sub.add_parser("check-launch", help="Check PROJECT_STATE pause status and alive active_run")
    ap_plan = sub.add_parser("planning-check", help="Advisory Stage 3-1 planning-line check")
    ap_plan.add_argument("--projected-gpu-h", type=float, default=None)
    args = ap.parse_args(argv)
    led_path = Path(args.ledger)
    ps_path = Path(args.project_state).resolve()

    ok_led, led_err = validate_ledger_path(led_path, allow_test_ledger_path=False)
    if not ok_led:
        print(json.dumps({"ok": False, "error": led_err}, indent=2))
        return 2

    if args.cmd == "status":
        led = load_ledger(led_path, project_state_path=ps_path)
        print(json.dumps(budget_snapshot(led), indent=2))
        return 0
    if args.cmd == "init":
        led = load_ledger(led_path, project_state_path=ps_path)
        recompute_totals(led)
        atomic_json(led_path, led, stop_at=ROOT)
        print(json.dumps(budget_snapshot(led), indent=2))
        return 0
    if args.cmd == "touch":
        led = touch_rental_elapsed(led_path, project_state_path=ps_path)
        print(json.dumps(budget_snapshot(led), indent=2))
        return 0
    if args.cmd == "planning-check":
        led = load_ledger(led_path, project_state_path=ps_path)
        print(json.dumps(check_planning_line(led, projected_gpu_used_h=args.projected_gpu_h), indent=2))
        return 0
    if args.cmd == "check-launch":
        ok, errs, st_info = check_project_state_launchable(ps_path)
        led = load_ledger(led_path, project_state_path=ps_path)
        orphan = resolve_orphan_alive(led)
        if orphan is not None:
            ok = False
            errs.append(f"active_run alive: {orphan.get('run_id')}")
        print(json.dumps({"ok": ok, "errors": errs, "project_state": st_info, "budget": budget_snapshot(led)}, indent=2))
        return 0 if ok else 3
    return 2


if __name__ == "__main__":
    sys.exit(main())
