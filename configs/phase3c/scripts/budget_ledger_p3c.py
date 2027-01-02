#!/usr/bin/env python3
"""Isolated flock-protected Phase 3C GPU budget ledger (zero-training diagnostic phase).

Schema ``phase3c_budget_ledger_v1`` at ``artifacts/phase3c/budget_ledger.json``.
Guarantees:
  * Phase 3B ledger ``artifacts/phase3b/budget_ledger.json`` is strictly read-only and
    hash-locked (SHA-256 ``46cc43a5...40e4``); the prior project GPU total is read from it
    and must equal ``300040.8903313808 s (83.344692 GPU-h)`` on every init/load.
  * A single flock on ``<ledger>.lock`` serializes every read-modify-write and, through
    ``active_run`` exclusivity, enforces single-GPU execution.
  * Every run record derives ``start_iso`` strictly from ``start_epoch`` and ``end_iso``
    strictly from ``end_epoch`` (fixes the Phase 3B audit P1 where both timestamps were
    sampled at close); ``elapsed_s = max(0, end_epoch - start_epoch)``.
  * Experimental GPU time (``phase3c_gpu_used_s/h``, sum of run elapsed durations with
    ``sum_diff_s == 0.0``) is tracked strictly separately from server rental wall clock
    (``phase3c_rental_wall_s/h`` from ``phase3c_start_epoch`` to the last refresh,
    ``hard_rental_cap_enforced = false``).
  * ``PROJECT_STATE.json`` gate: ``phase == "phase3c"`` and status not in
    ``PAUSING / PAUSED_QUOTA / PAUSED_USER`` (and ``status == "RUNNING"``).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import json
import math
import os
import stat
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PHASE3C_ARTIFACTS = (ROOT / "artifacts/phase3c").resolve()
DEFAULT_LEDGER = ROOT / "artifacts/phase3c/budget_ledger.json"
CANONICAL_LEDGER = DEFAULT_LEDGER.resolve()
DEFAULT_PROJECT_STATE = ROOT / "PROJECT_STATE.json"
DEFAULT_GPU_LOCK = ROOT / "artifacts/phase3c/gpu.lock"
PHASE3B_LEDGER_PATH = ROOT / "artifacts/phase3b/budget_ledger.json"
PHASE3B_LEDGER_SHA256 = "46cc43a5e3a61188eb58ce8788a625a63a741bcd756c271fc2e1e69cd1d240e4"
EXPECTED_PRIOR_PROJECT_TOTAL_S = 300040.8903313808
EXPECTED_PRIOR_PROJECT_TOTAL_H = 83.34469175871689
EXPECTED_PHASE3B_GPU_USED_S = 27359.242238283157
SCHEMA_VERSION = "phase3c_budget_ledger_v1"
ORCA_RUN_ID = "run_a1409e9d19f1"
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
REQUIRED_RUN_KEYS = ("run_id", "pid", "cmd", "status", "exit_code", "start_epoch", "end_epoch", "peak_vram_mib")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def epoch_to_iso(epoch: float) -> str:
    """Canonical ISO-8601 (seconds precision, local tz) derived strictly from an epoch."""
    return datetime.fromtimestamp(float(epoch)).astimezone().isoformat(timespec="seconds")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_symlink_components(path: Path, *, stop_at: Path | None = None) -> tuple[bool, str | None]:
    raw = Path(path)
    abs_p = raw if raw.is_absolute() else (Path.cwd() / raw)
    stop_res = stop_at.resolve() if stop_at is not None else None
    cur = abs_p
    while True:
        if os.path.islink(cur):
            return False, f"refusing symlink path component: {cur}"
        if stop_res is not None and cur == stop_res:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    return True, None


def validate_ledger_path(led_path: Path, *, allow_test_ledger_path: bool = False) -> tuple[bool, str | None]:
    raw = Path(led_path)
    if ".." in raw.parts:
        return False, f"refusing parent traversal '..' in ledger path: {raw}"
    abs_p = raw if raw.is_absolute() else (Path.cwd() / raw)
    if os.path.islink(abs_p):
        return False, f"refusing symlink ledger path: {abs_p}"
    stop = ROOT if not allow_test_ledger_path else abs_p.parent
    ok, err = check_no_symlink_components(abs_p, stop_at=stop)
    if not ok:
        return False, err
    if not allow_test_ledger_path and abs_p.resolve() != CANONICAL_LEDGER:
        return False, f"non-canonical ledger path refused: {abs_p} (must equal {CANONICAL_LEDGER})"
    return True, None


def _ensure_valid_ledger_path(led_path: Path, *, allow_test_ledger_path: bool = False) -> Path:
    ok, err = validate_ledger_path(led_path, allow_test_ledger_path=allow_test_ledger_path)
    if not ok:
        raise ValueError(err or f"invalid ledger path: {led_path}")
    return Path(os.path.abspath(str(led_path)))


def atomic_json(path: Path, obj: Any, *, stop_at: Path | None = None, mode: int = 0o644) -> None:
    """Atomic write through O_CREAT|O_EXCL temp + fsync + os.replace, refusing symlinks."""
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.islink(abs_p):
        raise RuntimeError(f"refusing to write JSON through symlink: {abs_p}")
    if stop_at is not None:
        ok, err = check_no_symlink_components(abs_p, stop_at=stop_at)
        if not ok:
            raise RuntimeError(err)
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


def verify_phase3b_baseline() -> dict[str, Any]:
    """Read-only, SHA-256-locked read of the prior Phase 3B ledger baseline."""
    p = PHASE3B_LEDGER_PATH
    if not p.is_file() or os.path.islink(p):
        raise RuntimeError(f"phase3b ledger missing or symlink: {p}")
    sha = sha256_file(p)
    if sha != PHASE3B_LEDGER_SHA256:
        raise RuntimeError(f"phase3b ledger SHA-256 mismatch: {sha} != {PHASE3B_LEDGER_SHA256}")
    d = load_json(p)
    b = d.get("phase3b_budget") if isinstance(d, dict) else None
    if not isinstance(b, dict):
        raise RuntimeError("phase3b ledger missing phase3b_budget")
    prior_s = float(b.get("project_total_gpu_used_s", float("nan")))
    p3b_s = float(b.get("phase3b_gpu_used_s", float("nan")))
    if not (math.isfinite(prior_s) and abs(prior_s - EXPECTED_PRIOR_PROJECT_TOTAL_S) <= 1e-6):
        raise RuntimeError(f"phase3b ledger prior total mismatch: {prior_s} != {EXPECTED_PRIOR_PROJECT_TOTAL_S}")
    if not (math.isfinite(p3b_s) and abs(p3b_s - EXPECTED_PHASE3B_GPU_USED_S) <= 1e-6):
        raise RuntimeError(f"phase3b ledger phase3b_gpu_used_s mismatch: {p3b_s} != {EXPECTED_PHASE3B_GPU_USED_S}")
    prior_breakdown = {}
    cum = d.get("project_gpu_cumulative") or {}
    if isinstance(cum.get("prior_breakdown"), dict):
        prior_breakdown.update({str(k): float(v) for k, v in cum["prior_breakdown"].items()})
    prior_breakdown["phase3b_s"] = p3b_s
    return {
        "prior_used_s": prior_s,
        "prior_used_h": prior_s / 3600.0,
        "phase3b_gpu_used_s": p3b_s,
        "prior_breakdown": prior_breakdown,
        "prior_ledger_path": "artifacts/phase3b/budget_ledger.json",
        "prior_ledger_sha256": sha,
    }


def _read_phase3c_start(project_state_path: Path = DEFAULT_PROJECT_STATE) -> tuple[str, float, str]:
    try:
        st = load_json(project_state_path)
        p3c = st.get("phase3c_start") if isinstance(st, dict) else None
        if isinstance(p3c, dict):
            epoch = p3c.get("start_epoch")
            if isinstance(epoch, (int, float)) and not isinstance(epoch, bool) and math.isfinite(float(epoch)) and float(epoch) > 0:
                return epoch_to_iso(float(epoch)), float(epoch), str(project_state_path)
    except Exception:  # noqa: BLE001
        pass
    now_e = float(time.time())
    return epoch_to_iso(now_e), now_e, "fallback_current_time"


def default_ledger(project_state_path: Path = DEFAULT_PROJECT_STATE) -> dict[str, Any]:
    baseline = verify_phase3b_baseline()
    start_iso, start_epoch, start_source = _read_phase3c_start(project_state_path)
    now = float(time.time())
    prior_s = baseline["prior_used_s"]
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "phase3c",
        "orca_run_id": ORCA_RUN_ID,
        "created_at": epoch_to_iso(now),
        "updated_at": epoch_to_iso(now),
        "phase3b_baseline": {
            "ledger_path": baseline["prior_ledger_path"],
            "phase3b_ledger_sha256": baseline["prior_ledger_sha256"],
            "project_total_gpu_used_s": prior_s,
            "project_total_gpu_used_h": prior_s / 3600.0,
            "phase3b_gpu_used_s": baseline["phase3b_gpu_used_s"],
            "verified_on_init": True,
        },
        "server_rental_tracking": {
            "phase3c_start_iso": start_iso,
            "phase3c_start_epoch": start_epoch,
            "phase3c_start_source": start_source,
            "phase3c_rental_wall_s": max(0.0, now - start_epoch),
            "phase3c_rental_wall_h": max(0.0, now - start_epoch) / 3600.0,
            "hard_rental_cap_enforced": False,
            "auto_shutdown_enabled": False,
            "note": (
                "Server rental wall-clock elapsed is tracked strictly separately from experimental GPU time. "
                "No automatic shutdown and no hard rental cap are enforced in Phase 3C."
            ),
        },
        "project_gpu_cumulative": {
            "prior_used_s": prior_s,
            "prior_used_h": prior_s / 3600.0,
            "prior_breakdown": baseline["prior_breakdown"],
            "prior_ledger_path": baseline["prior_ledger_path"],
            "prior_ledger_sha256": baseline["prior_ledger_sha256"],
            "phase3b_ledger_sha256": baseline["prior_ledger_sha256"],
            "phase3b_gpu_used_s": baseline["phase3b_gpu_used_s"],
        },
        "phase3c_budget": {
            "phase3c_gpu_used_s": 0.0,
            "phase3c_gpu_used_h": 0.0,
            "project_total_gpu_used_s": prior_s,
            "project_total_gpu_used_h": prior_s / 3600.0,
            "sum_of_elapsed_s": 0.0,
            "sum_diff_s": 0.0,
            "sum_check_passed": True,
            "phase3c_run_count": 0,
            "advisory_only": True,
            "auto_shutdown_on_planning_line": False,
        },
        "active_run": None,
        "runs": [],
    }


def load_ledger(
    path: Path = DEFAULT_LEDGER,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    checked = _ensure_valid_ledger_path(Path(path), allow_test_ledger_path=_allow_test_ledger_path)
    if not os.path.lexists(checked):
        return default_ledger(project_state_path)
    if os.path.islink(checked) or not checked.is_file():
        raise ValueError(f"ledger path is not a regular file: {checked}")
    raw = load_json(checked)
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unexpected ledger schema_version {raw.get('schema_version') if isinstance(raw, dict) else type(raw).__name__!r} at {checked}")
    base = default_ledger(project_state_path)
    for k, v in base.items():
        raw.setdefault(k, v)
    for section in ("phase3c_budget", "server_rental_tracking", "project_gpu_cumulative"):
        if not isinstance(raw.get(section), dict):
            raw[section] = base[section]
        for k, v in base[section].items():
            raw[section].setdefault(k, v)
    audit = audit_persisted_totals(raw)
    if not audit["ok"]:
        raise RuntimeError(
            f"ledger reconciliation failed in {checked}: sum_diff_s={audit['sum_diff_s']} "
            f"components={audit['components']} errors={audit['errors']}"
        )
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
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"ledger lock is not a regular file: {lock_path}")
        with os.fdopen(fd, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except BaseException:
        raise


@contextmanager
def gpu_single_lock(lock_path: Path = DEFAULT_GPU_LOCK, *, _allow_test_lock_path: bool = False):
    """Non-blocking exclusive fcntl.flock single-GPU execution lock (one GPU parent at a time)."""
    raw = Path(lock_path)
    abs_p = raw if raw.is_absolute() else (Path.cwd() / raw)
    if os.path.islink(abs_p):
        raise ValueError(f"refusing symlink gpu lock path: {abs_p}")
    if not _allow_test_lock_path:
        stop = PHASE3C_ARTIFACTS if abs_p.parent == PHASE3C_ARTIFACTS else abs_p.parent
        ok, err = check_no_symlink_components(abs_p, stop_at=stop)
        if not ok:
            raise ValueError(err)
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(abs_p), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"gpu lock is not a regular file: {abs_p}")
        with os.fdopen(fd, "a+", encoding="utf-8") as lf:
            try:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"single-GPU lock busy: {abs_p}") from exc
            try:
                lf.seek(0)
                lf.truncate()
                lf.write(f"pid={os.getpid()} acquired_epoch={time.time():.3f}\n")
                lf.flush()
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except BaseException:
        raise


def audit_persisted_totals(led: dict[str, Any]) -> dict[str, Any]:
    """Reconcile persisted budget totals against epoch-derived sums over the persisted runs (P2.1)."""
    errors: list[str] = []
    runs = led.get("runs", []) if isinstance(led, dict) else []
    if not isinstance(runs, list):
        errors.append("runs is not a list")
        runs = []
    epoch_sum = 0.0
    for i, rec in enumerate(runs):
        if not isinstance(rec, dict):
            errors.append(f"run[{i}] is not a dict")
            continue
        try:
            start = float(rec["start_epoch"])
            end = float(rec["end_epoch"])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"run[{i}] epochs missing/invalid: {exc}")
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or start <= 0 or end < start:
            errors.append(f"run[{i}] invalid epochs {start} -> {end}")
            continue
        epoch_sum += max(0.0, end - start)
    b = led.get("phase3c_budget") if isinstance(led, dict) else None
    cum = led.get("project_gpu_cumulative") if isinstance(led, dict) else None
    if not isinstance(b, dict):
        errors.append("phase3c_budget missing")
        b = {}
    if not isinstance(cum, dict):
        errors.append("project_gpu_cumulative missing")
        cum = {}
    prior_raw = cum.get("prior_used_s", EXPECTED_PRIOR_PROJECT_TOTAL_S)
    if isinstance(prior_raw, (int, float)) and not isinstance(prior_raw, bool) and math.isfinite(float(prior_raw)):
        prior = float(prior_raw)
    else:
        errors.append("prior_used_s invalid")
        prior = EXPECTED_PRIOR_PROJECT_TOTAL_S
    components: dict[str, float] = {}
    persisted: dict[str, float] = {}
    expected_map = (
        ("phase3c_gpu_used_s", epoch_sum),
        ("sum_of_elapsed_s", epoch_sum),
        ("project_total_gpu_used_s", prior + epoch_sum),
    )
    for field, expected_val in expected_map:
        raw_val = b.get(field)
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool) or not math.isfinite(float(raw_val)):
            errors.append(f"persisted {field} missing/invalid: {raw_val!r}")
            continue
        pv = float(raw_val)
        persisted[field] = pv
        components[f"{field}_vs_expected_s"] = abs(pv - float(expected_val))
    sum_diff = float(max(components.values())) if components else float("inf")
    ok = bool(
        not errors
        and len(components) == 3
        and all(v == 0.0 for v in components.values())
        and math.isfinite(sum_diff)
    )
    return {
        "ok": ok,
        "epoch_derived_sum_s": float(epoch_sum),
        "prior_used_s": float(prior),
        "expected_project_total_gpu_used_s": float(prior + epoch_sum),
        "persisted_phase3c_gpu_used_s": persisted.get("phase3c_gpu_used_s"),
        "persisted_sum_of_elapsed_s": persisted.get("sum_of_elapsed_s"),
        "persisted_project_total_gpu_used_s": persisted.get("project_total_gpu_used_s"),
        "components": components,
        "sum_diff_s": float(sum_diff) if math.isfinite(sum_diff) else None,
        "errors": errors,
    }


def recompute_totals(
    led: dict[str, Any],
    *,
    now_epoch: float | None = None,
    clear_active: bool = False,
    validate_persisted: bool = True,
    pre_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute totals in place after verifying persisted totals against epoch-derived sums.

    P2.1: the reconciliation difference is computed BEFORE overwriting the persisted budget totals
    (instead of setting sum_diff_s=0 by construction), and a corrupted persisted ledger raises.
    """
    now = float(time.time() if now_epoch is None else now_epoch)
    if validate_persisted:
        pre_audit = audit_persisted_totals(led)
        if not pre_audit["ok"]:
            raise RuntimeError(
                f"ledger reconciliation failed before recompute: sum_diff_s={pre_audit['sum_diff_s']} "
                f"components={pre_audit['components']} errors={pre_audit['errors']}"
            )
    elif pre_audit is not None and not pre_audit.get("ok", False):
        raise RuntimeError(
            f"ledger pre-append reconciliation failed: sum_diff_s={pre_audit.get('sum_diff_s')} "
            f"components={pre_audit.get('components')} errors={pre_audit.get('errors')}"
        )
    runs = led.setdefault("runs", [])
    total = 0.0
    for rec in runs:
        start = float(rec["start_epoch"])
        end = float(rec["end_epoch"])
        if not (math.isfinite(start) and math.isfinite(end)) or start <= 0 or end < start:
            raise ValueError(f"invalid run epochs in {rec.get('run_id')!r}: {start} -> {end}")
        elapsed = max(0.0, end - start)
        rec["elapsed_s"] = elapsed
        rec["wall_s"] = elapsed
        rec["start_iso"] = epoch_to_iso(start)
        rec["end_iso"] = epoch_to_iso(end)
        rec["iso_derived_from_epoch"] = True
        total += elapsed
    used_s = float(total)
    # Independent epoch-derived sum for post-recompute reconciliation.
    epoch_sum = float(sum(max(0.0, float(r["end_epoch"]) - float(r["start_epoch"])) for r in runs))
    if abs(epoch_sum - used_s) != 0.0:
        raise RuntimeError(f"internal epoch sum mismatch: {epoch_sum} != {used_s}")
    cum = led.setdefault("project_gpu_cumulative", {})
    prior = float(cum.get("prior_used_s", EXPECTED_PRIOR_PROJECT_TOTAL_S))
    cum["prior_used_s"] = prior
    cum["prior_used_h"] = prior / 3600.0
    b = led.setdefault("phase3c_budget", {})
    b["phase3c_gpu_used_s"] = used_s
    b["phase3c_gpu_used_h"] = used_s / 3600.0
    b["project_total_gpu_used_s"] = prior + used_s
    b["project_total_gpu_used_h"] = (prior + used_s) / 3600.0
    b["sum_of_elapsed_s"] = used_s
    b["phase3c_run_count"] = len(runs)
    b["advisory_only"] = True
    b["auto_shutdown_on_planning_line"] = False
    post_audit = audit_persisted_totals(led)
    b["sum_diff_s"] = float(post_audit["sum_diff_s"]) if post_audit["sum_diff_s"] is not None else None
    b["pre_recompute_persisted_diff_s"] = float(pre_audit["sum_diff_s"]) if (pre_audit is not None and pre_audit.get("sum_diff_s") is not None) else None
    b["sum_check_passed"] = bool(post_audit["ok"] and (pre_audit is None or pre_audit.get("ok", False)))
    if not post_audit["ok"]:
        raise RuntimeError(f"post-recompute ledger reconciliation failed: {post_audit}")
    sr = led.setdefault("server_rental_tracking", {})
    start = sr.get("phase3c_start_epoch")
    start_f = float(start) if isinstance(start, (int, float)) and math.isfinite(float(start)) else now
    elapsed = max(0.0, now - start_f)
    sr["phase3c_rental_wall_s"] = elapsed
    sr["phase3c_rental_wall_h"] = elapsed / 3600.0
    sr["hard_rental_cap_enforced"] = False
    sr["auto_shutdown_enabled"] = False
    if isinstance(start_f, float) and start_f > 0:
        sr["phase3c_start_iso"] = epoch_to_iso(start_f)
    if clear_active:
        led["active_run"] = None
    led["updated_at"] = epoch_to_iso(now)
    return led

def check_project_state_launchable(project_state_path: Path = DEFAULT_PROJECT_STATE) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    info: dict[str, Any] = {}
    try:
        st = load_json(project_state_path)
        if not isinstance(st, dict):
            raise ValueError(f"not a JSON object: {project_state_path}")
        phase = str(st.get("phase", ""))
        status = str(st.get("status", ""))
        pause_reason = str(st.get("pause_reason", "") or "")
        info = {"path": str(project_state_path), "phase": phase, "status": status, "pause_reason": st.get("pause_reason"), "updated_at": st.get("updated_at")}
        if phase != "phase3c":
            errors.append(f"PROJECT_STATE phase={phase!r} != 'phase3c'")
        if status.upper() in PAUSE_STATES or pause_reason.upper() in PAUSE_STATES:
            errors.append(f"PROJECT_STATE paused: status={status!r} pause_reason={pause_reason!r}")
        elif status != "RUNNING":
            errors.append(f"PROJECT_STATE not RUNNING: status={status!r} pause_reason={pause_reason!r}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cannot read PROJECT_STATE.json ({project_state_path}): {exc}")
    return len(errors) == 0, errors, info


def init_ledger(
    ledger_path: Path = DEFAULT_LEDGER,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    checked = _ensure_valid_ledger_path(Path(ledger_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        recompute_totals(led)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def reserve_run(
    ledger_path: Path,
    *,
    run_id: str,
    kind: str,
    tag: str,
    cmd: str,
    handshake_token: str,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    require_running: bool = True,
    supervisor_pid: int | None = None,
    extra: dict[str, Any] | None = None,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    rid = str(run_id).strip()
    tok = str(handshake_token).strip()
    if not rid or not tok:
        raise ValueError("reserve_run requires non-empty run_id and handshake_token")
    checked = _ensure_valid_ledger_path(Path(ledger_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        if require_running:
            ok, errs, _ = check_project_state_launchable(project_state_path)
            if not ok:
                raise RuntimeError("Refusing to reserve active_run: " + " | ".join(errs))
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        if isinstance(led.get("active_run"), dict):
            raise RuntimeError(f"Refusing to reserve active_run: an active run exists ({led['active_run'].get('run_id')})")
        if any(str(r.get("run_id")) == rid for r in led.get("runs", [])):
            raise ValueError(f"Duplicate run_id {rid!r} refused")
        now = float(time.time())
        rec = {
            "run_id": rid,
            "kind": str(kind),
            "tag": str(tag),
            "cmd": str(cmd),
            "handshake_token": tok,
            "handshake_consumed": False,
            "reserved_at_epoch": now,
            "reserved_at": epoch_to_iso(now),
            "supervisor_pid": int(supervisor_pid) if supervisor_pid is not None else None,
            "pid": None,
            "child_pid": None,
        }
        if extra:
            rec.update(extra)
        led["active_run"] = rec
        recompute_totals(led)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def verify_child_ownership(
    ledger_path: Path,
    *,
    run_id: str,
    handshake_token: str,
    pid: int,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> tuple[bool, list[str]]:
    """Child-side single-use handshake: launchable PROJECT_STATE + matching active_run + consume token."""
    if not run_id or not handshake_token:
        return False, ["missing run_id or handshake_token"]
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False, [f"invalid child pid: {pid!r}"]
    checked = _ensure_valid_ledger_path(Path(ledger_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        ok_ps, ps_errs, _ = check_project_state_launchable(project_state_path)
        if not ok_ps:
            return False, ps_errs
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        act = led.get("active_run")
        if not isinstance(act, dict):
            return False, ["ledger active_run is empty"]
        if str(act.get("run_id", "")) != str(run_id):
            return False, [f"active_run run_id mismatch: {act.get('run_id')!r} != {run_id!r}"]
        if not hmac.compare_digest(str(act.get("handshake_token", "")), str(handshake_token)):
            return False, ["active_run handshake_token mismatch"]
        if bool(act.get("handshake_consumed", False)):
            return False, ["handshake_token already consumed"]
        now = float(time.time())
        act["handshake_consumed"] = True
        act["handshake_consumed_at_epoch"] = now
        act["handshake_consumed_at"] = epoch_to_iso(now)
        act["pid"] = int(pid)
        act["child_pid"] = int(pid)
        recompute_totals(led)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return True, []


def _validate_run_record(run_rec: dict[str, Any]) -> dict[str, Any]:
    for k in REQUIRED_RUN_KEYS:
        if k not in run_rec:
            raise ValueError(f"run record missing required key {k!r}")
    rid = str(run_rec["run_id"]).strip()
    if not rid:
        raise ValueError("run record requires non-empty run_id")
    pid = run_rec["pid"]
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise ValueError(f"invalid run pid: {pid!r}")
    ec = run_rec["exit_code"]
    if not isinstance(ec, int) or isinstance(ec, bool):
        raise ValueError(f"invalid exit_code: {ec!r}")
    status = str(run_rec["status"]).strip()
    if not status:
        raise ValueError("empty status")
    start = float(run_rec["start_epoch"])
    end = float(run_rec["end_epoch"])
    if not (math.isfinite(start) and math.isfinite(end)) or start <= 0 or end < start:
        raise ValueError(f"invalid epochs: start={start} end={end}")
    peak = run_rec["peak_vram_mib"]
    if peak is not None:
        peak = float(peak)
        if not math.isfinite(peak) or peak < 0:
            raise ValueError(f"invalid peak_vram_mib: {peak!r}")
    # Derive timestamps strictly from epochs; never trust caller-provided ISO strings.
    rec = {k: v for k, v in run_rec.items() if k not in ("start_iso", "end_iso", "elapsed_s", "wall_s", "iso_derived_from_epoch")}
    rec["pid"] = pid
    rec["exit_code"] = ec
    rec["status"] = status
    rec["start_epoch"] = start
    rec["end_epoch"] = end
    rec["elapsed_s"] = max(0.0, end - start)
    rec["wall_s"] = rec["elapsed_s"]
    rec["start_iso"] = epoch_to_iso(start)
    rec["end_iso"] = epoch_to_iso(end)
    rec["iso_derived_from_epoch"] = True
    rec["peak_vram_mib"] = peak
    rec.setdefault("charged", True)
    # Optional P1.5 monitoring/fallback accounting validation.
    peak_source = run_rec.get("peak_vram_source")
    if peak_source is not None:
        allowed_sources = ("nvidia_smi", "torch_max_memory_reserved_mib_fallback", "unavailable")
        if peak_source not in allowed_sources:
            raise ValueError(f"invalid peak_vram_source: {peak_source!r}")
        if peak_source == "unavailable":
            if peak is not None:
                raise ValueError(f"peak_vram_source=unavailable requires peak_vram_mib=None, got {peak}")
        elif peak_source == "nvidia_smi":
            smi_peak = run_rec.get("peak_smi_mib")
            if not isinstance(smi_peak, (int, float)) or isinstance(smi_peak, bool) or not math.isfinite(float(smi_peak)):
                raise ValueError(f"nvidia_smi source requires numeric peak_smi_mib, got {smi_peak!r}")
            if peak is None or abs(float(peak) - float(smi_peak)) > 1e-9:
                raise ValueError(f"peak_vram_mib {peak} != peak_smi_mib {smi_peak} for nvidia_smi source")
        else:
            tor_res = run_rec.get("torch_peak_reserved_mib")
            if not isinstance(tor_res, (int, float)) or isinstance(tor_res, bool) or not math.isfinite(float(tor_res)):
                raise ValueError(f"fallback source requires numeric torch_peak_reserved_mib, got {tor_res!r}")
            if peak is None or abs(float(peak) - float(tor_res)) > 1e-9:
                raise ValueError(f"peak_vram_mib {peak} != torch_peak_reserved_mib {tor_res} for fallback source")
    nvidia_status = run_rec.get("nvidia_smi_status")
    if nvidia_status is not None and nvidia_status not in ("available", "unavailable", "pending"):
        raise ValueError(f"invalid nvidia_smi_status: {nvidia_status!r}")
    if nvidia_status == "unavailable":
        if run_rec.get("peak_smi_mib") is not None:
            raise ValueError("nvidia_smi_status=unavailable requires peak_smi_mib=None")
    for mem_key in ("cuda_mem_info_start", "cuda_mem_info_end"):
        mem_val = run_rec.get(mem_key)
        if mem_val is not None and not isinstance(mem_val, dict):
            raise ValueError(f"{mem_key} must be a dict or None")
    return rec


def finalize_run(
    ledger_path: Path,
    run_rec: dict[str, Any],
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    allow_missing_active: bool = False,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    rec = _validate_run_record(run_rec)
    rid = rec["run_id"]
    checked = _ensure_valid_ledger_path(Path(ledger_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        if any(str(r.get("run_id")) == str(rid) for r in led.get("runs", [])):
            raise ValueError(f"Duplicate run_id {rid!r} refused")
        pre_audit = audit_persisted_totals(led)
        if not pre_audit["ok"]:
            raise RuntimeError(f"ledger reconciliation failed before finalize: sum_diff_s={pre_audit['sum_diff_s']} components={pre_audit['components']} errors={pre_audit['errors']}")
        act = led.get("active_run")
        if isinstance(act, dict):
            if str(act.get("run_id", "")) != str(rid):
                raise RuntimeError(f"active_run run_id {act.get('run_id')!r} != finalized run_id {rid!r}")
            if rec["pid"] is not None and act.get("pid") is not None and int(act["pid"]) != rec["pid"]:
                rec.setdefault("supervisor_recorded_child_pid", int(act["pid"]))
        elif not allow_missing_active:
            raise RuntimeError(f"no active_run to finalize for {rid!r}")
        led.setdefault("runs", []).append(rec)
        recompute_totals(led, clear_active=True, validate_persisted=False, pre_audit=pre_audit)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def abort_run(
    ledger_path: Path,
    run_rec: dict[str, Any],
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    rec = dict(run_rec)
    rec.setdefault("status", "failed")
    return finalize_run(
        ledger_path,
        rec,
        project_state_path=project_state_path,
        allow_missing_active=True,
        _allow_test_ledger_path=_allow_test_ledger_path,
    )


def budget_snapshot(led: dict[str, Any], *, now_epoch: float | None = None) -> dict[str, Any]:
    now = float(time.time() if now_epoch is None else now_epoch)
    b = led.get("phase3c_budget", {})
    sr = led.get("server_rental_tracking", {})
    cum = led.get("project_gpu_cumulative", {})
    start = float(sr.get("phase3c_start_epoch", now))
    elapsed = max(0.0, now - start)
    act = led.get("active_run")
    safe_act = None
    if isinstance(act, dict):
        safe_act = {k: v for k, v in act.items() if k != "handshake_token"}
    used_s = float(b.get("phase3c_gpu_used_s", 0.0))
    runs = led.get("runs", [])
    sum_elapsed = float(sum(float(r.get("elapsed_s", 0.0)) for r in runs))
    audit = audit_persisted_totals(led)
    return {
        "schema_version": led.get("schema_version"),
        "phase": led.get("phase"),
        "orca_run_id": led.get("orca_run_id"),
        "prior_used_s": float(cum.get("prior_used_s", EXPECTED_PRIOR_PROJECT_TOTAL_S)),
        "prior_used_h": float(cum.get("prior_used_h", EXPECTED_PRIOR_PROJECT_TOTAL_H)),
        "prior_ledger_sha256": cum.get("prior_ledger_sha256", PHASE3B_LEDGER_SHA256),
        "phase3c_gpu_used_s": used_s,
        "phase3c_gpu_used_h": used_s / 3600.0,
        "project_total_gpu_used_s": float(b.get("project_total_gpu_used_s", EXPECTED_PRIOR_PROJECT_TOTAL_S + used_s)),
        "project_total_gpu_used_h": float(b.get("project_total_gpu_used_s", EXPECTED_PRIOR_PROJECT_TOTAL_S + used_s)) / 3600.0,
        "sum_of_elapsed_s": float(audit["epoch_derived_sum_s"]),
        "sum_diff_s": audit["sum_diff_s"],
        "sum_check_passed": bool(audit["ok"]),
        "reconciliation": audit,
        "runs_recorded": len(runs),
        "phase3c_rental_wall_s": elapsed,
        "phase3c_rental_wall_h": elapsed / 3600.0,
        "phase3c_start_iso": sr.get("phase3c_start_iso"),
        "phase3c_start_epoch": start,
        "hard_rental_cap_enforced": False,
        "advisory_only": True,
        "active_run": safe_act,
    }


def touch_rental_elapsed(
    ledger_path: Path = DEFAULT_LEDGER,
    *,
    project_state_path: Path = DEFAULT_PROJECT_STATE,
    _allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    checked = _ensure_valid_ledger_path(Path(ledger_path), allow_test_ledger_path=_allow_test_ledger_path)
    with ledger_flock(checked, _allow_test_ledger_path=_allow_test_ledger_path):
        led = load_ledger(checked, project_state_path=project_state_path, _allow_test_ledger_path=_allow_test_ledger_path)
        recompute_totals(led)
        atomic_json(checked, led, stop_at=ROOT if not _allow_test_ledger_path else checked.parent)
        return led


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--project-state", default=str(DEFAULT_PROJECT_STATE))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Print read-only budget snapshot")
    sub.add_parser("init", help="Atomically initialize the canonical ledger if absent")
    sub.add_parser("touch", help="Refresh rental wall-clock and totals")
    sub.add_parser("check-launch", help="Check PROJECT_STATE gate and active_run")
    args = ap.parse_args(argv)
    led_path = Path(args.ledger)
    ps_path = Path(args.project_state).resolve()
    ok_led, err = validate_ledger_path(led_path, allow_test_ledger_path=False)
    if not ok_led:
        print(json.dumps({"ok": False, "error": err}, indent=2))
        return 2
    if args.cmd == "status":
        led = load_ledger(led_path, project_state_path=ps_path)
        print(json.dumps(budget_snapshot(led), indent=2))
        return 0
    if args.cmd == "init":
        led = init_ledger(led_path, project_state_path=ps_path)
        print(json.dumps(budget_snapshot(led), indent=2))
        return 0
    if args.cmd == "touch":
        led = touch_rental_elapsed(led_path, project_state_path=ps_path)
        print(json.dumps(budget_snapshot(led), indent=2))
        return 0
    if args.cmd == "check-launch":
        ok, errs, st_info = check_project_state_launchable(ps_path)
        led = load_ledger(led_path, project_state_path=ps_path)
        if isinstance(led.get("active_run"), dict):
            ok = False
            errs.append(f"active_run present: {led['active_run'].get('run_id')}")
        print(json.dumps({"ok": ok, "errors": errs, "project_state": st_info, "budget": budget_snapshot(led)}, indent=2))
        return 0 if ok else 3
    return 2


if __name__ == "__main__":
    sys.exit(main())
