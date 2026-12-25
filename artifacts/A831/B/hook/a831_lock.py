"""A831 isolated sampling lock and read-only instrumentation (worker B).

Only active through ``sitecustomize.py`` when ``A831_PASSIVE_DIR`` is set.
No upstream file is modified and no algorithm / reward / physics / network /
learning / replay / normalisation rule is changed.  The only experimental
variable is the training clip set: every training clip sample must be the single
clip 831 (``box_jump_on_180_001__A361``, terrain 1045), while the 863-entry
reference table and the 815-terrain layout stay intact.

Locked paths
------------
* ``TerrainMotion._refresh_motion_file_list``: weights are set to the 831
  one-hot immediately (before the initial env assignment).
* ``AmassMotion._sample_assigned_env_motion_selection``: the original
  ``torch.multinomial`` call is kept unchanged; its result is asserted to be
  all 831 (device-side assert on CUDA, immediate raise on CPU).  Any other id
  stops the run (A decision: no silent rewrite).
* ``TerrainMotion.enable_trajectories`` refuses any non-None traj_ids (which
  would crop the 863-entry table) and re-verifies the weights.
* ``ReturnBins`` (the class bound by ``curriculums.py`` is patched in place):
  initial bin_p = 0.25 on each of the four 831 bins and exactly 0 elsewhere;
  every ``_distribution`` normalises uniform / low-return focus / historical
  effort only over the 831 bins and mixes with the unchanged coefficients
  (explore 0.5, focus 0.4, keep 0.1); ``update_probabilities`` writes the clip
  weights strictly as 831 = sum of the four 831 bins (~1) and exact 0 elsewhere;
  at clip end the bootstrap mean is the mean V over the four 831 bins (A
  decision); resume recomputes p from the restored V / effort without adding
  effort.
* static legality measurement (``LegalStarts``) is allowed to traverse all 863
  clips and its restore of assignments / start times / origins / weights is
  checked.

Read-only instrumentation
-------------------------
The wrappers only read tensors and keep device-side counters; hot-path code does
not call random functions and performs no per-step device-to-host copy.  Host
copies happen at setup, warmup end, first WM update, first policy update, log
intervals / milestones and exit.  Counts are broken down by exact local frame
0..216 and by the requested buckets 0-19 / 20-39 / 40-49 / 50+.

Any unexpected clip id, unexpected configuration, non-finite value or 50
consecutive iterations without a complete 8-step world-model window is fatal:
an alert is written and the process exits non-zero.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.abc
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

CLIP_ID = 831
CLIP_NAME = "box_jump_on_180_001__A361"
CLIP_TERRAIN_ID = 1045
MOTION_COUNT = 863
TERRAIN_COUNT = 815
NUM_BINS = 7973
ACTIVE_BINS = 4
ACTIVE_FIRST = [0, 50, 100, 150]
ACTIVE_SIZE = [50, 50, 50, 66]
ACTIVE_INDEX = [7819, 7820, 7821, 7822]
RUNTIME_CLIP_FRAMES = 217
CLIP_FRAME_MAX = 215          # last legal start frame (runtime frames 0..216)
CLIP_END_FRAME = 216
N_ENVS = 2048
WM_WINDOW = 8
PI_BATCH = 2048
MAX_SKIPPED_STREAK = 50
EXPECTED_METADATA_RAW_SHA256 = "8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d"
EXPECTED_H0_ENV_SHA256 = "816151e76f57345850721daf57b2ad2325590784745c2752fb94ecc0941b25f5"
EXPECTED_H0_AGENT_SHA256 = "89a6edf6a5c797051e23f09eace1341d7a9ff17f1acd5c3fb1000b9604515c76"

ROOT = Path(__file__).resolve().parents[4]
_PASSIVE = os.environ.get("A831_PASSIVE_DIR")
if not _PASSIVE:
    raise RuntimeError("a831_lock imported without A831_PASSIVE_DIR")
PASSIVE_DIR = Path(_PASSIVE).resolve()
TAG = os.environ.get("A831_TAG", "A831_S1_HeightMap_Seed42")
COUNTERS_ENABLED = os.environ.get("A831_COUNTERS", "1") != "0"
METADATA_CACHE_ENABLED = os.environ.get("A831_METADATA_CACHE", "1") != "0"

_LOCK = threading.RLock()
STATE = {
    "tag": TAG,
    "pid": os.getpid(),
    "start_epoch": time.time(),
    "hook_path": str(Path(__file__).resolve()),
    "installed": False,
    "install_epoch": None,
    "patched": {},
    "in_legal_measure": False,
    "legal_measure_origin_calls": 0,
    "metadata_cache": None,
    "stats": {},
    "counts": {
        "collect_calls": 0,
        "collect_steps": 0,
        "resets_total": 0,
        "selection_calls": 0,
        "selection_envs": 0,
        "wm_calls": 0,
        "wm_ok": 0,
        "wm_skipped": 0,
        "policy_calls": 0,
        "policy_starts": 0,
        "save_events": 0,
    },
    "setup_started": False,
    "setup_done": False,
    "setup_start_epoch": None,
    "setup_end_epoch": None,
    "warmup_start_epoch": None,
    "warmup_end_epoch": None,
    "warmup_done": False,
    "first_wm": None,
    "first_policy": None,
    "skipped_streak": 0,
    "last_skip_it": None,
    "save_events": [],
    "legal_static": [],
    "pre_bins_resets": [],
    "resume_events": [],
    "pre_sampling_snapshot": None,
    "last_flush_snapshot": None,
    "flush_count": 0,
    "config_check": None,
    "clip_start": None,
    "checkpoints": [],
}


class HookError(RuntimeError):
    pass


# --------------------------------------------------------------------------- io
def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _atomic_json(name: str, obj) -> None:
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = PASSIVE_DIR / name
    tmp = PASSIVE_DIR / (name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, allow_nan=False)
    os.replace(tmp, path)


def _append_jsonl(name: str, obj) -> None:
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PASSIVE_DIR / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=_json_default, allow_nan=False) + "\n")


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fatal(code: str, message: str, details: dict | None = None, exit_code: int = 91) -> None:
    rec = {
        "ts": time.time(),
        "ts_iso": _now_iso(),
        "pid": os.getpid(),
        "code": code,
        "message": message,
        "details": details or {},
    }
    try:
        _append_jsonl("alerts.jsonl", rec)
        _atomic_json("ALERT.json", rec)
    except Exception:
        pass
    print(f"[A831] FATAL {code}: {message}", flush=True)
    os._exit(int(exit_code))


def _require(cond, code: str, message: str) -> None:
    import torch

    if not torch.is_tensor(cond):
        cond = torch.as_tensor(bool(cond))
    cond = cond.reshape(()).to(torch.bool)
    if cond.device.type == "cpu":
        if not bool(cond):
            fatal(code, message)
        return
    try:
        torch._assert_async(cond, f"[A831:{code}] {message}")
    except Exception as exc:  # noqa: BLE001
        fatal(code, f"{message} (assert launch failed: {type(exc).__name__}: {exc})")


_ORIG_SAVE = None


class _A831BudgetStop(Exception):
    """Controlled safe-stop raised at a complete iteration boundary before collect."""

    def __init__(self, record: dict):
        super().__init__(f"budget_stop at it={record.get('it')}")
        self.record = record


def _classify_learn_exception(exc: BaseException) -> tuple[str, str | None, bool]:
    if isinstance(exc, _A831BudgetStop):
        return "budget_stop", None, True
    return "error", f"{type(exc).__name__}: {exc}", False


def _checkpoint_paths(runner, it: int) -> tuple[Path, Path]:
    log_dir = getattr(runner, "log_dir", None)
    if not log_dir:
        raise HookError("budget stop save requires runner.log_dir")
    model = Path(log_dir) / f"model_{int(it)}.pt"
    try:
        side = Path(runner._sidecar(str(model)))
    except Exception:
        side = model.with_name("acp_state_" + model.name[len("model_") :])
    return model, side


def _validate_checkpoint_file(path: Path, kind: str, expected_it: int) -> tuple[bool, str | None]:
    import torch

    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False, "missing_or_empty"
        d = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(d, dict):
            return False, f"not_a_dict:{type(d).__name__}"
        if kind == "model":
            ok = d.get("iter") == int(expected_it) and "model_state_dict" in d and "optimizer_state_dict" in d
            got = d.get("iter")
        else:
            ok = (
                d.get("iteration") == int(expected_it)
                and all(k in d for k in ("wm", "critic", "opt_wm", "opt_v"))
            )
            got = d.get("iteration")
        return bool(ok), None if ok else f"iter_mismatch_or_missing_keys:{got}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _register_checkpoint_event(rec: dict) -> None:
    STATE["checkpoints"].append(rec)
    STATE["counts"]["save_events"] = int(STATE["counts"].get("save_events", 0)) + 1
    _append_jsonl("checkpoints.jsonl", rec)
    _atomic_json("checkpoints_latest.json", {"events": STATE["checkpoints"]})


def _budget_save_checkpoint(runner, rec: dict) -> dict:
    """Save the paired checkpoint at the current completed iteration via original self.save.

    Existing valid files for the same iteration are never overwritten (reused if both
    are valid; only a missing/invalid member is completed via temp save + replace).
    """
    it = int(rec["it"])
    model_path, side_path = _checkpoint_paths(runner, it)
    m_ok, m_chk = _validate_checkpoint_file(model_path, "model", it)
    s_ok, s_chk = _validate_checkpoint_file(side_path, "sidecar", it)
    rec.update(
        {
            "checkpoint_it": it,
            "checkpoint_model": str(model_path),
            "checkpoint_sidecar": str(side_path),
            "existing_model_valid_before": bool(m_ok),
            "existing_model_check_before": m_chk,
            "existing_sidecar_valid_before": bool(s_ok),
            "existing_sidecar_check_before": s_chk,
            "overwrote_existing_valid_files": False,
        }
    )
    if m_ok and s_ok:
        rec.update(
            {
                "checkpoint_saved": False,
                "checkpoint_reused_existing_valid_pair": True,
                "checkpoint_completed_partial_pair": False,
                "checkpoint_note": "existing valid same-iteration model+sidecar pair kept untouched (no overwrite)",
            }
        )
        print(
            f"[A831] budget_stop checkpoint reuse existing valid pair it={it} model={model_path.name} sidecar={side_path.name}",
            flush=True,
        )
        return rec
    if _ORIG_SAVE is None:
        raise HookError("original ACPRunner.save not registered for budget stop")
    # keep wall_time semantics close to upstream learn() save
    if STATE.get("learn_t_start") is not None:
        try:
            runner.wall_offset = max(0.0, time.time() - float(STATE["learn_t_start"]))
        except Exception:
            pass
    suffix = f"budget_tmp_{os.getpid()}_{time.time_ns()}"
    tmp_model = model_path.with_name(f"model_{it}.{suffix}.pt")
    try:
        tmp_side = Path(runner._sidecar(str(tmp_model)))
    except Exception:
        tmp_side = tmp_model.with_name("acp_state_" + tmp_model.name[len("model_") :])
    try:
        _ORIG_SAVE(runner, str(tmp_model), None)
        tm_ok, tm_chk = _validate_checkpoint_file(tmp_model, "model", it)
        ts_ok, ts_chk = _validate_checkpoint_file(tmp_side, "sidecar", it)
        if not (tm_ok and ts_ok):
            raise HookError(
                f"temporary budget checkpoint invalid: model={tm_ok}:{tm_chk} sidecar={ts_ok}:{ts_chk}"
            )
        if m_ok and not s_ok:
            # existing valid model kept; only complete the invalid/missing sidecar
            os.replace(tmp_side, side_path)
            if tmp_model.exists():
                os.unlink(tmp_model)
            partial = True
        elif s_ok and not m_ok:
            # existing valid sidecar kept; only complete the invalid/missing model
            os.replace(tmp_model, model_path)
            if tmp_side.exists():
                os.unlink(tmp_side)
            partial = True
        else:
            # neither file is valid (both missing, or only invalid leftovers): replace both
            os.replace(tmp_side, side_path)
            os.replace(tmp_model, model_path)
            partial = False
    except Exception as exc:  # noqa: BLE001
        for pth in (tmp_model, tmp_side):
            try:
                if pth.exists():
                    os.unlink(pth)
            except Exception:
                pass
        fatal("budget_stop_save_failed", f"budget stop checkpoint save failed: {type(exc).__name__}: {exc}")
    fm_ok, fm_chk = _validate_checkpoint_file(model_path, "model", it)
    fs_ok, fs_chk = _validate_checkpoint_file(side_path, "sidecar", it)
    if not (fm_ok and fs_ok):
        fatal(
            "budget_stop_save_final_invalid",
            f"final budget checkpoint pair invalid: model={fm_ok}:{fm_chk} sidecar={fs_ok}:{fs_chk}",
        )
    rec.update(
        {
            "checkpoint_saved": True,
            "checkpoint_reused_existing_valid_pair": False,
            "checkpoint_completed_partial_pair": bool(partial),
            "preserved_existing_model": bool(m_ok),
            "preserved_existing_sidecar": bool(s_ok),
        }
    )
    ck_rec = {
        "ts": time.time(),
        "ts_iso": _now_iso(),
        "pid": os.getpid(),
        "it": it,
        "model": str(model_path),
        "sidecar": str(side_path),
        "model_bytes": int(model_path.stat().st_size),
        "sidecar_bytes": int(side_path.stat().st_size),
        "wall_since_process_start_s": time.time() - STATE["start_epoch"],
        "wall_since_setup_end_s": (time.time() - STATE["setup_end_epoch"]) if STATE.get("setup_end_epoch") else None,
        "budget_stop_save": True,
        "completed_partial_pair": bool(partial),
        "preserved_existing_valid_member": bool(m_ok or s_ok),
    }
    _register_checkpoint_event(ck_rec)
    print(
        f"[A831] budget_stop checkpoint saved it={it} model={model_path.name} sidecar={side_path.name} "
        f"bytes={ck_rec['model_bytes']}/{ck_rec['sidecar_bytes']} partial={partial}",
        flush=True,
    )
    return rec


def _maybe_budget_stop(runner) -> bool:
    """Check the cumulative-GPU-wall soft cap at a complete-iteration boundary.

    Called before orig collect.  Returns False on the normal path (no side effects).
    When elapsed >= (train_wall_cap - margin), saves the current completed-iteration
    paired checkpoint via original self.save and raises _A831BudgetStop.
    """
    cap_raw = os.environ.get("A831_TRAIN_WALL_CAP_S")
    if not cap_raw:
        return False
    try:
        cap = float(cap_raw)
        margin = float(os.environ.get("A831_BUDGET_STOP_MARGIN_S", "60"))
        launch = float(os.environ.get("A831_LAUNCH_EPOCH", STATE.get("setup_start_epoch") or STATE["start_epoch"]))
        hard = float(os.environ["A831_BUDGET_HARD_LIMIT_WALL_S"]) if os.environ.get("A831_BUDGET_HARD_LIMIT_WALL_S") else None
    except Exception as exc:  # noqa: BLE001
        raise HookError(f"invalid budget stop environment: {exc}")
    if cap <= 0:
        return False
    now = time.time()
    elapsed = now - launch
    threshold = cap - margin
    if elapsed < threshold:
        return False
    if STATE.get("budget_stop") is not None:
        raise _A831BudgetStop(STATE["budget_stop"])
    it = int(getattr(runner, "it", 0))
    rec = {
        "event": "budget_stop",
        "ts": now,
        "ts_iso": _now_iso(),
        "pid": os.getpid(),
        "trigger": "before_collect_full_iteration_boundary",
        "it": it,
        "completed_iterations": it,
        "soft_limit_wall_cap_s": cap,
        "margin_s": margin,
        "threshold_s": threshold,
        "hard_limit_wall_s": hard,
        "elapsed_s": elapsed,
        "remaining_before_soft_limit_s": cap - elapsed,
        "remaining_before_threshold_s": threshold - elapsed,
        "launch_epoch": launch,
        "checkpoint_saved": False,
        "checkpoint_reused_existing_valid_pair": False,
        "checkpoint_it": None,
        "fallback_sigint_required": False,
        "note": "safe stop at complete iteration boundary before next collect; saved via original self.save paired checkpoint; SIGINT remains fallback only",
    }
    if it >= 1:
        rec = _budget_save_checkpoint(runner, rec)
    else:
        rec["checkpoint_note"] = "budget stop before any completed iteration; no checkpoint saved"
    STATE["budget_stop"] = rec
    _atomic_json("budget_stop.json", rec)
    _append_jsonl("budget_stop.jsonl", rec)
    print(
        f"[A831] budget_stop trigger=before_collect it={it} elapsed={elapsed:.2f}s threshold={threshold:.2f}s "
        f"cap={cap:.2f}s margin={margin:.2f}s ckpt_saved={rec.get('checkpoint_saved')} "
        f"reused={rec.get('checkpoint_reused_existing_valid_pair')} path={rec.get('checkpoint_model')}",
        flush=True,
    )
    raise _A831BudgetStop(rec)


def _weights_onehot(w) -> bool:
    import torch

    if w.numel() != MOTION_COUNT:
        return False
    if not bool((w[CLIP_ID] == 1.0).item()):
        return False
    others = torch.cat((w[:CLIP_ID], w[CLIP_ID + 1 :]))
    return bool((others == 0).all().item())


# ------------------------------------------------------------------------ stats
def _init_stats(device) -> dict:
    import torch

    dev = torch.device(device)
    S = STATE["stats"]
    if S:
        if S.get("device") != str(dev):
            fatal("stats_device_changed", f"stats device {S.get('device')} -> {dev}")
        return S

    def z(n):
        return torch.zeros((n,), dtype=torch.float64, device=dev)

    def zs():
        return torch.zeros((), dtype=torch.float64, device=dev)

    S.update(
        {
            "device": str(dev),
            "starts_by_frame": z(217),
            "transitions_by_frame": z(217),
            "windows_by_frame": z(217),
            "imag_starts_by_frame": z(217),
            "reached_state45_by_start": z(217),
            "reached_step45_by_start": z(217),
            "resets_by_bin": z(ACTIVE_BINS),
            "selection_clip": z(MOTION_COUNT),
            "reset_clip": z(MOTION_COUNT),
            "collect_clip": z(MOTION_COUNT),
            "window_clip": z(MOTION_COUNT),
            "imag_clip": z(MOTION_COUNT),
            "wm_loss_sum": zs(),
            "wm_e8_sum": zs(),
            "wm_bce_sum": zs(),
            "wm_err_count": zs(),
            "policy_loss_sum": zs(),
            "value_loss_sum": zs(),
            "imag_r_sum": zs(),
            "grad_norm_sum": zs(),
            "surv_sum": zs(),
            "policy_count": zs(),
        }
    )
    STATE["stats"] = S
    return S


_ARRAY_KEYS = (
    "starts_by_frame",
    "transitions_by_frame",
    "windows_by_frame",
    "imag_starts_by_frame",
    "reached_state45_by_start",
    "reached_step45_by_start",
    "resets_by_bin",
    "selection_clip",
    "reset_clip",
    "collect_clip",
    "window_clip",
    "imag_clip",
)
_SCALAR_KEYS = (
    "wm_loss_sum",
    "wm_e8_sum",
    "wm_bce_sum",
    "wm_err_count",
    "policy_loss_sum",
    "value_loss_sum",
    "imag_r_sum",
    "grad_norm_sum",
    "surv_sum",
    "policy_count",
)


def _bucket_sums(arr: list[float]) -> dict:
    s = [float(x) for x in arr]
    return {
        "0-19": float(sum(s[0:20])),
        "20-39": float(sum(s[20:40])),
        "40-49": float(sum(s[40:50])),
        "50+": float(sum(s[50:])),
        "frame0": float(s[0]),
        # A decision 2026-12-23: before the preparation segment = frames 0..26 inclusive
        "prep_before_0_26_inclusive": float(sum(s[0:27])),
        "boundary_sensitivity": {
            "lt_20": float(sum(s[0:20])),
            "lt_27": float(sum(s[0:27])),
            "le_26": float(sum(s[0:27])),
            "lt_40": float(sum(s[0:40])),
            "lt_45": float(sum(s[0:45])),
        },
    }


def _iarr(arr: list[float]) -> list[int]:
    return [int(round(float(x))) for x in arr]


def _clone_stats_arrays() -> dict:
    import torch

    S = STATE["stats"]
    if not S:
        return {}
    return {k: S[k].detach().clone() for k in _ARRAY_KEYS}


def _snapshot_stats() -> dict:
    """One device->host copy of every counter (only called at milestones)."""
    import torch

    S = STATE["stats"]
    out = {"arrays": {}, "scalars": {}}
    for k in _ARRAY_KEYS:
        vals = S[k].detach().cpu().tolist()
        if any((not math.isfinite(float(v))) for v in vals):
            fatal("nonfinite_stats", f"non-finite stats array {k}")
        out["arrays"][k] = [float(v) for v in vals]
    for k in _SCALAR_KEYS:
        v = float(S[k].detach().cpu().item())
        if not math.isfinite(v):
            fatal("nonfinite_stats", f"non-finite stats scalar {k}")
        out["scalars"][k] = v
    return out


def _diff_arrays(a: dict, b: dict) -> dict:
    out = {}
    for k in _ARRAY_KEYS:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            out[k] = [0.0] * 0
        else:
            out[k] = [float(x) - float(y) for x, y in zip(vb, va)]
    return out


def _diff_scalars(a: dict, b: dict) -> dict:
    return {k: float(b.get(k, 0.0)) - float(a.get(k, 0.0)) for k in _SCALAR_KEYS}


def _ids_summary(clip_hist: list[float]) -> dict:
    ints = _iarr(clip_hist)
    nz = {str(i): c for i, c in enumerate(ints) if c}
    return {
        "clip831": ints[CLIP_ID] if len(ints) > CLIP_ID else 0,
        "clip831_only": set(nz) <= {str(CLIP_ID)},
        "other_ids": {k: v for k, v in nz.items() if int(k) != CLIP_ID},
        "total": int(sum(ints)),
    }


def _write_frame_csv(snap_host: dict, name: str = "frame_stats.csv") -> None:
    arr = snap_host["arrays"]
    starts = _iarr(arr["starts_by_frame"])
    r_state = _iarr(arr["reached_state45_by_start"])
    r_step = _iarr(arr["reached_step45_by_start"])
    trans = _iarr(arr["transitions_by_frame"])
    win = _iarr(arr["windows_by_frame"])
    imag = _iarr(arr["imag_starts_by_frame"])
    lines = [
        "frame,bucket,reset_starts,reached45_state_by_start,reached45_step_by_start,collect_transitions,wm_window_starts,imagination_starts"
    ]
    for f in range(217):
        if f < 20:
            b = "0-19"
        elif f < 40:
            b = "20-39"
        elif f < 50:
            b = "40-49"
        else:
            b = "50+"
        lines.append(f"{f},{b},{starts[f]},{r_state[f]},{r_step[f]},{trans[f]},{win[f]},{imag[f]}")
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PASSIVE_DIR / (name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, PASSIVE_DIR / name)


def _build_stats_record(runner, reason: str, log_it, snap: dict, delta_arr: dict, delta_scalars: dict, prev_snap: dict | None) -> dict:
    counts = dict(STATE["counts"])
    arr = snap["arrays"]
    scal = snap["scalars"]
    d_scal = delta_scalars
    wm_n = int(round(scal["wm_err_count"]))
    wm_delta_n = int(round(d_scal.get("wm_err_count", 0.0)))
    pol_n = int(round(scal["policy_count"]))
    pol_delta_n = int(round(d_scal.get("policy_count", 0.0)))

    def _mean(s, n):
        return (s / n) if n > 0 else None

    it = int(getattr(runner, "it", -1)) if runner is not None else None
    phase = "warmup" if not STATE["warmup_done"] else ("wm_only" if counts["policy_calls"] == 0 else "joint")
    out = {
        "tag": TAG,
        "pid": os.getpid(),
        "ts": time.time(),
        "ts_iso": _now_iso(),
        "reason": reason,
        "log_it": log_it,
        "runner_it_0based": it,
        "phase": phase,
        "wall_since_process_start_s": time.time() - STATE["start_epoch"],
        "wall_since_setup_end_s": (time.time() - STATE["setup_end_epoch"]) if STATE["setup_end_epoch"] else None,
        "counts": counts,
        "iterations": {
            "runner_it_0based": it,
            "iterations_effective": it,
            "log_it": log_it,
            "wm_only_iters": 500,
            "first_policy_update_log_it": 501,
            "note": "runner.it counts effective iterations (WM+policy updates); skipped iterations do not advance it",
        },
        "real_exposure": {
            "collect_calls": counts["collect_calls"],
            "collect_steps": counts["collect_steps"],
            "env_transitions_total": counts["collect_steps"] * N_ENVS,
            "collect_clip_ids": _ids_summary(arr["collect_clip"]),
            "collect_transitions_by_frame": _bucket_sums(arr["transitions_by_frame"]),
            "collect_transitions_by_frame_exact": _iarr(arr["transitions_by_frame"]),
            "delta_env_transitions": int(round(sum(delta_arr["transitions_by_frame"]))),
        },
        "updates": {
            "wm_update_calls": counts["wm_calls"],
            "wm_updates_ok": counts["wm_ok"],
            "wm_updates_skipped": counts["wm_skipped"],
            "wm_optimizer_steps_expected": counts["wm_ok"],
            "policy_updates": counts["policy_calls"],
            "policy_starts_sampled": counts["policy_starts"],
            "save_events": counts["save_events"],
            "skipped_streak_current": STATE["skipped_streak"],
            "max_skipped_streak": MAX_SKIPPED_STREAK,
        },
        "wm_error": {
            "defined": wm_n > 0,
            "updates_counted": wm_n,
            "mean_loss_cumulative": _mean(scal["wm_loss_sum"], wm_n),
            "mean_err_8step_cumulative": _mean(scal["wm_e8_sum"], wm_n),
            "mean_contact_bce_cumulative": _mean(scal["wm_bce_sum"], wm_n),
            "delta_updates": wm_delta_n,
            "delta_mean_loss": _mean(d_scal.get("wm_loss_sum", 0.0), wm_delta_n),
            "delta_mean_err_8step": _mean(d_scal.get("wm_e8_sum", 0.0), wm_delta_n),
            "delta_mean_contact_bce": _mean(d_scal.get("wm_bce_sum", 0.0), wm_delta_n),
            "note": "undefined during warmup_collect; defined from the first successful wm_update",
        },
        "policy": {
            "defined": pol_n > 0,
            "updates_counted": pol_n,
            "mean_policy_loss_cumulative": _mean(scal["policy_loss_sum"], pol_n),
            "mean_value_loss_cumulative": _mean(scal["value_loss_sum"], pol_n),
            "mean_imagination_reward_cumulative": _mean(scal["imag_r_sum"], pol_n),
            "mean_grad_norm_cumulative": _mean(scal["grad_norm_sum"], pol_n),
            "mean_survival_cumulative": _mean(scal["surv_sum"], pol_n),
            "delta_updates": pol_delta_n,
            "delta_mean_policy_loss": _mean(d_scal.get("policy_loss_sum", 0.0), pol_delta_n),
            "delta_mean_value_loss": _mean(d_scal.get("value_loss_sum", 0.0), pol_delta_n),
            "note": "undefined until the first policy update (runner it=500, log_it=501; wm_only_iters=500)",
        },
        "resets": {
            "bins_resets_total": counts["resets_total"],
            "bins_reset_starts_by_frame_exact": _iarr(arr["starts_by_frame"]),
            "bins_reset_starts_by_bucket": _bucket_sums(arr["starts_by_frame"]),
            "bins_resets_by_active_bin": {
                str(ACTIVE_INDEX[i]): int(round(arr["resets_by_bin"][i])) for i in range(ACTIVE_BINS)
            },
            "bins_reset_clip_ids": _ids_summary(arr["reset_clip"]),
            "reached45_state_by_start_exact": _iarr(arr["reached_state45_by_start"]),
            "reached45_state_by_start_bucket": _bucket_sums(arr["reached_state45_by_start"]),
            "reached45_step_by_start_exact": _iarr(arr["reached_step45_by_start"]),
            "reached45_step_by_start_bucket": _bucket_sums(arr["reached_step45_by_start"]),
            "delta_bins_resets": int(round(sum(delta_arr["starts_by_frame"]))),
            "delta_bins_resets_by_bucket": _bucket_sums(delta_arr["starts_by_frame"]),
            "definitions": {
                "reset_start": "frame drawn by ReturnBins.set_start_phase (floor(time*fps), 0..215)",
                "reached45_state_by_start": "episodes (keyed by their reset start frame) with a collected transition whose pre-step reference frame f == 45; continuous within one episode (ep_step = f - start)",
                "reached45_step_by_start": "episodes with a collected transition stepping into frame 45 (post-step f1 == 45)",
                "frame0_and_preparation": "exact per-frame columns 0..216 are stored; A decision: before the preparation segment = frames 0..26 inclusive (prep_before_0_26_inclusive = lt_27 = le_26); original multi-boundary sensitivity sums lt_20/lt_27/le_26/lt_40/lt_45 are retained",
            },
        },
        "wm_windows": {
            "windows_total": int(round(sum(arr["windows_by_frame"]))),
            "windows_by_frame_exact": _iarr(arr["windows_by_frame"]),
            "windows_by_start_bucket": _bucket_sums(arr["windows_by_frame"]),
            "window_clip_ids_start": _ids_summary(arr["window_clip"]),
            "window_steps_total": counts.get("window_steps_total", 0),
            "delta_windows": int(round(sum(delta_arr["windows_by_frame"]))),
            "definition": "complete valid 8-transition WM windows sampled by sample_complete_windows; start frame from buffer.data['f'][age0, env]; all k transitions checked to clip 831",
        },
        "imagination": {
            "starts_total": int(round(sum(arr["imag_starts_by_frame"]))),
            "starts_by_frame_exact": _iarr(arr["imag_starts_by_frame"]),
            "starts_by_start_bucket": _bucket_sums(arr["imag_starts_by_frame"]),
            "start_clip_ids": _ids_summary(arr["imag_clip"]),
            "delta_starts": int(round(sum(delta_arr["imag_starts_by_frame"]))),
            "definition": "32-step imagination starts from sample_valid_starts (f0 in 0..216; uniform over buffered states)",
        },
        "checks": {
            "all_clip_ids_831": all(
                _ids_summary(arr[k])["clip831_only"]
                for k in ("reset_clip", "collect_clip", "window_clip", "imag_clip")
            ),
            "config_verified": bool((STATE.get("config_check") or {}).get("ok")),
            "nonfinite_detected_host": False,
            "metadata_cache": STATE.get("metadata_cache"),
            "save_events": STATE.get("checkpoints", [])[-5:],
        },
        "timings": {
            "process_start_epoch": STATE["start_epoch"],
            "hook_install_epoch": STATE.get("install_epoch"),
            "setup_start_epoch": STATE.get("setup_start_epoch"),
            "setup_end_epoch": STATE.get("setup_end_epoch"),
            "warmup_start_epoch": STATE.get("warmup_start_epoch"),
            "warmup_end_epoch": STATE.get("warmup_end_epoch"),
            "flush_epoch": time.time(),
        },
    }
    if runner is not None:
        try:
            out["real_exposure"]["runner_sim_steps"] = int(getattr(runner, "sim_steps", -1))
            out["real_exposure"]["expected_sim_steps"] = int(counts["collect_steps"] * N_ENVS)
            out["real_exposure"]["sim_steps_matches_collect"] = (
                out["real_exposure"]["runner_sim_steps"] == out["real_exposure"]["expected_sim_steps"]
            )
        except Exception:
            pass
    return out


def _flush_stats(runner, reason: str, log_it=None, write_csv: bool = False) -> dict | None:
    if not STATE.get("stats") or STATE["stats"].get("device") is None:
        return None
    snap = _snapshot_stats()
    prev = STATE.get("last_flush_snapshot")
    delta_arr = _diff_arrays(prev["arrays"], snap["arrays"]) if prev else {
        k: list(v) for k, v in snap["arrays"].items()
    }
    delta_scal = _diff_scalars(prev["scalars"], snap["scalars"]) if prev else dict(snap["scalars"])
    rec = _build_stats_record(runner, reason, log_it, snap, delta_arr, delta_scal, prev)
    STATE["last_flush_snapshot"] = snap
    STATE["flush_count"] = int(STATE.get("flush_count", 0)) + 1
    _atomic_json("stats_latest.json", rec)
    if log_it is not None:
        _atomic_json(f"stats_{int(log_it):06d}.json", rec)
    if write_csv:
        _write_frame_csv(snap)
    return rec


def _write_summary_and_csv(runner=None, reason="final") -> dict:
    snap = _snapshot_stats()
    arr = snap["arrays"]
    scal = snap["scalars"]
    counts = dict(STATE["counts"])
    summary = {
        "tag": TAG,
        "pid": os.getpid(),
        "ts": time.time(),
        "reason": reason,
        "counts": counts,
        "real_exposure": {
            "collect_calls": counts["collect_calls"],
            "collect_steps": counts["collect_steps"],
            "env_transitions_total": counts["collect_steps"] * N_ENVS,
            "collect_clip_ids": _ids_summary(arr["collect_clip"]),
            "transitions_by_frame_exact": _iarr(arr["transitions_by_frame"]),
            "transitions_by_bucket": _bucket_sums(arr["transitions_by_frame"]),
            "unique_frames_covered": int(sum(1 for v in _iarr(arr["transitions_by_frame"]) if v > 0)),
        },
        "resets": {
            "bins_resets_total": counts["resets_total"],
            "bins_reset_starts_by_frame_exact": _iarr(arr["starts_by_frame"]),
            "bins_reset_starts_by_bucket": _bucket_sums(arr["starts_by_frame"]),
            "bins_resets_by_active_bin": {
                str(ACTIVE_INDEX[i]): int(round(arr["resets_by_bin"][i])) for i in range(ACTIVE_BINS)
            },
            "bins_reset_clip_ids": _ids_summary(arr["reset_clip"]),
            "reached45_state_by_start_exact": _iarr(arr["reached_state45_by_start"]),
            "reached45_state_by_start_bucket": _bucket_sums(arr["reached_state45_by_start"]),
            "reached45_step_by_start_exact": _iarr(arr["reached_step45_by_start"]),
            "reached45_step_by_start_bucket": _bucket_sums(arr["reached_step45_by_start"]),
            "pre_bins_resets": STATE.get("pre_bins_resets", []),
        },
        "wm_windows": {
            "windows_total": int(round(sum(arr["windows_by_frame"]))),
            "windows_by_frame_exact": _iarr(arr["windows_by_frame"]),
            "windows_by_start_bucket": _bucket_sums(arr["windows_by_frame"]),
            "window_clip_ids_start": _ids_summary(arr["window_clip"]),
            "window_steps_total": counts.get("window_steps_total", 0),
        },
        "imagination": {
            "starts_total": int(round(sum(arr["imag_starts_by_frame"]))),
            "starts_by_frame_exact": _iarr(arr["imag_starts_by_frame"]),
            "starts_by_start_bucket": _bucket_sums(arr["imag_starts_by_frame"]),
            "start_clip_ids": _ids_summary(arr["imag_clip"]),
        },
        "updates": {
            "wm_update_calls": counts["wm_calls"],
            "wm_updates_ok": counts["wm_ok"],
            "wm_updates_skipped": counts["wm_skipped"],
            "policy_updates": counts["policy_calls"],
            "policy_starts_sampled": counts["policy_starts"],
            "save_events": counts["save_events"],
        },
        "wm_error": {
            "defined": scal["wm_err_count"] > 0,
            "updates_counted": int(round(scal["wm_err_count"])),
            "mean_loss": (scal["wm_loss_sum"] / scal["wm_err_count"]) if scal["wm_err_count"] > 0 else None,
            "mean_err_8step": (scal["wm_e8_sum"] / scal["wm_err_count"]) if scal["wm_err_count"] > 0 else None,
            "mean_contact_bce": (scal["wm_bce_sum"] / scal["wm_err_count"]) if scal["wm_err_count"] > 0 else None,
        },
        "policy": {
            "defined": scal["policy_count"] > 0,
            "updates_counted": int(round(scal["policy_count"])),
            "mean_policy_loss": (scal["policy_loss_sum"] / scal["policy_count"]) if scal["policy_count"] > 0 else None,
            "mean_value_loss": (scal["value_loss_sum"] / scal["policy_count"]) if scal["policy_count"] > 0 else None,
            "mean_imagination_reward": (scal["imag_r_sum"] / scal["policy_count"]) if scal["policy_count"] > 0 else None,
        },
        "checkpoints": STATE.get("checkpoints", []),
        "budget_stop": STATE.get("budget_stop"),
        "checks": {
            "all_clip_ids_831": all(
                _ids_summary(arr[k])["clip831_only"]
                for k in ("reset_clip", "collect_clip", "window_clip", "imag_clip")
            ),
            "config_check": STATE.get("config_check"),
            "metadata_cache": STATE.get("metadata_cache"),
        },
        "timings": {
            "process_start_epoch": STATE["start_epoch"],
            "setup_start_epoch": STATE.get("setup_start_epoch"),
            "setup_end_epoch": STATE.get("setup_end_epoch"),
            "warmup_end_epoch": STATE.get("warmup_end_epoch"),
            "final_epoch": time.time(),
            "wall_since_process_start_s": time.time() - STATE["start_epoch"],
            "wall_since_setup_end_s": (time.time() - STATE["setup_end_epoch"]) if STATE.get("setup_end_epoch") else None,
        },
    }
    _atomic_json("summary.json", summary)
    _write_frame_csv(snap, "frame_stats.csv")
    return summary


# ------------------------------------------------------------------ helper math
def _snapshot_params(module):
    return [(n, p.detach().clone()) for n, p in module.named_parameters()]


def _delta_and_grad_summary(snap, module) -> dict:
    import torch

    total = changed = missing = grad_numel = 0
    names_nonfinite, names_grad_nonfinite = [], []
    p0_dev = next((p for _, p in module.named_parameters()), None)
    dev = p0_dev.device if p0_dev is not None else torch.device("cpu")
    l2sq = torch.zeros((), dtype=torch.float64, device=dev)
    maxabs = torch.zeros((), dtype=torch.float64, device=dev)
    finite = torch.ones((), dtype=torch.bool, device=dev)
    grad_l2sq = torch.zeros((), dtype=torch.float64, device=dev)
    grad_maxabs = torch.zeros((), dtype=torch.float64, device=dev)
    grad_finite = torch.ones((), dtype=torch.bool, device=dev)
    params_now = dict(module.named_parameters())
    for name, old in snap:
        p = params_now.get(name)
        if p is None:
            continue
        d = p.detach().double() - old.double()
        l2sq = l2sq + (d * d).sum()
        maxabs = torch.maximum(maxabs, d.abs().max())
        changed += int((d != 0).sum().item())
        total += int(d.numel())
        ok = torch.isfinite(d).all()
        finite = finite & ok
        if not bool(ok.item()):
            names_nonfinite.append(name)
        g = p.grad
        if g is None:
            missing += 1
        else:
            gd = g.detach().double()
            grad_l2sq = grad_l2sq + (gd * gd).sum()
            grad_maxabs = torch.maximum(grad_maxabs, gd.abs().max())
            grad_numel += int(gd.numel())
            gok = torch.isfinite(gd).all()
            grad_finite = grad_finite & gok
            if not bool(gok.item()):
                names_grad_nonfinite.append(name)
    return {
        "param_numel": total,
        "changed_numel": changed,
        "changed_fraction": (changed / total) if total else None,
        "delta_l2": math.sqrt(float(l2sq.item())),
        "delta_max_abs": float(maxabs.item()),
        "delta_all_finite": bool(finite.item()),
        "nonfinite_param_tensors": names_nonfinite,
        "grad_numel": grad_numel,
        "grad_missing_tensors": missing,
        "grad_l2_after_update_clip": math.sqrt(float(grad_l2sq.item())) if grad_numel else None,
        "grad_max_abs": float(grad_maxabs.item()) if grad_numel else None,
        "grad_all_finite": bool(grad_finite.item()) if grad_numel else None,
        "nonfinite_grad_tensors": names_grad_nonfinite,
    }


def _to_float(x):
    try:
        if hasattr(x, "detach"):
            return float(x.detach().double().item())
        return float(x)
    except Exception:
        return None


def _flatten_scalars(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten_scalars(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flatten_scalars(v, f"{prefix}[{i}]"))
    else:
        val = _to_float(obj)
        if val is not None:
            out[prefix or "value"] = val
    return out


# ------------------------------------------------------------------- meta cache
def _patch_mesh_terrains(mod) -> None:
    if getattr(mod, "_a831_patched", False):
        return
    if METADATA_CACHE_ENABLED:
        if not hasattr(mod, "yaml"):
            raise HookError("mesh_terrains module has no yaml attribute for metadata cache")
        import copy as _copy
        import hashlib as _hashlib
        import yaml as _real_yaml

        cache = {}

        class _YamlCacheProxy:
            _a831_is_proxy = True

            def __getattr__(self, name):
                return getattr(_real_yaml, name)

            def safe_load(self, stream):
                name = getattr(stream, "name", None)
                if isinstance(name, str) and os.path.basename(name) == "metadata.yaml":
                    path = os.path.abspath(name)
                    st = os.stat(path)
                    key = (path, int(st.st_size), int(st.st_mtime_ns))
                    if key not in cache:
                        stream.seek(0)
                        first = _real_yaml.safe_load(stream)
                        raw = Path(path).read_bytes()
                        second = _real_yaml.safe_load(raw)
                        canon = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)  # noqa: E731
                        h1 = _hashlib.sha256(canon(first).encode()).hexdigest()
                        h2 = _hashlib.sha256(canon(second).encode()).hexdigest()
                        rec = {
                            "path": path,
                            "size_bytes": len(raw),
                            "raw_sha256": _hashlib.sha256(raw).hexdigest(),
                            "canonical_sha256_parse1": h1,
                            "canonical_sha256_parse2": h2,
                            "lossless_verified": bool(h1 == h2),
                            "hits": 0,
                            "misses": 1,
                            "ts": time.time(),
                        }
                        if h1 != h2:
                            raise HookError("metadata yaml cache lossless verification failed")
                        if rec["raw_sha256"] != EXPECTED_METADATA_RAW_SHA256:
                            raise HookError(f"metadata.yaml raw sha256 mismatch: {rec['raw_sha256']}")
                        cache[key] = first
                        with _LOCK:
                            STATE["metadata_cache"] = rec
                        _atomic_json("metadata_cache_verification.json", rec)
                        print(
                            f"[A831] metadata_cache first_load path={path} size={len(raw)} "
                            f"lossless_verified={h1 == h2} canonical_sha256={h1}",
                            flush=True,
                        )
                        return _copy.deepcopy(first)
                    with _LOCK:
                        rec = STATE.get("metadata_cache")
                        if isinstance(rec, dict):
                            rec["hits"] = int(rec.get("hits", 0)) + 1
                    return _copy.deepcopy(cache[key])
                return _real_yaml.safe_load(stream)

        if not getattr(mod.yaml, "_a831_is_proxy", False):
            mod.yaml = _YamlCacheProxy()
    mod._a831_patched = True
    STATE["patched"]["instinct_mj.terrains.trimesh.mesh_terrains"] = True


# ---------------------------------------------------------------- motion buffers
def _patch_amass_motion(mod) -> None:
    cls = getattr(mod, "AmassMotion", None)
    if cls is None or not hasattr(cls, "_sample_assigned_env_motion_selection"):
        raise HookError("AmassMotion._sample_assigned_env_motion_selection missing")
    if cls.__dict__.get("_a831_patched", False):
        return
    orig = cls._sample_assigned_env_motion_selection

    def wrapped(self, assigned_ids):
        orig(self, assigned_ids)
        if len(assigned_ids) == 0:
            return
        try:
            sel = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        except Exception as exc:  # noqa: BLE001
            raise HookError(f"cannot read sampled motion selection: {exc}")
        if COUNTERS_ENABLED:
            import torch

            S = _init_stats(sel.device)
            ones = torch.ones((len(assigned_ids),), dtype=torch.float64, device=sel.device)
            S["selection_clip"].index_add_(0, sel.clamp(0, MOTION_COUNT - 1), ones)
            with _LOCK:
                STATE["counts"]["selection_calls"] += 1
                STATE["counts"]["selection_envs"] += int(len(assigned_ids))
        _require(
            (sel == CLIP_ID).all(),
            "other_clip_sampled",
            "torch.multinomial selected a clip id other than 831 in _sample_assigned_env_motion_selection",
        )

    cls._sample_assigned_env_motion_selection = wrapped
    cls._a831_patched = True
    STATE["patched"]["instinct_mj.motion_reference.motion_files.amass_motion"] = True


def _patch_terrain_motion(mod) -> None:
    cls = getattr(mod, "TerrainMotion", None)
    if cls is None:
        raise HookError("TerrainMotion missing")
    for name in ("_refresh_motion_file_list", "enable_trajectories", "_safe_motion_resampling", "_sample_assigned_env_origins"):
        if not hasattr(cls, name):
            raise HookError(f"TerrainMotion.{name} missing")
    if cls.__dict__.get("_a831_patched", False):
        return
    import torch

    orig_refresh = cls._refresh_motion_file_list
    orig_enable = cls.enable_trajectories
    orig_safe = cls._safe_motion_resampling
    orig_origins = cls._sample_assigned_env_origins

    def refresh(self):
        orig_refresh(self)
        files = getattr(self, "_all_motion_files", [])
        weights = getattr(self, "_motion_weights", None)
        terrids = getattr(self, "_all_motion_terrain_ids", None)
        ydata = getattr(self, "yaml_data", {}) or {}
        if len(files) != MOTION_COUNT or weights is None or weights.numel() != MOTION_COUNT:
            raise HookError(f"runtime reference table not 863: files={len(files)} weights={None if weights is None else weights.numel()}")
        if len(ydata.get("motion_files", [])) != MOTION_COUNT:
            raise HookError(f"metadata motion_files != 863: {len(ydata.get('motion_files', []))}")
        if len(ydata.get("terrains", [])) != TERRAIN_COUNT:
            raise HookError(f"metadata terrains != 815: {len(ydata.get('terrains', []))}")
        if os.path.basename(files[CLIP_ID]) != CLIP_NAME + ".npz":
            raise HookError(f"clip 831 file mismatch: {files[CLIP_ID]}")
        if terrids is None or terrids.numel() != MOTION_COUNT or int(terrids[CLIP_ID].item()) != CLIP_TERRAIN_ID:
            raise HookError("clip 831 terrain id != 1045")
        w = torch.zeros_like(weights)
        w[CLIP_ID] = 1.0
        self._motion_weights = w
        STATE["layout"] = {
            "motion_files": len(files),
            "terrains_in_metadata": len(ydata.get("terrains", [])),
            "clip_831_file": os.path.basename(files[CLIP_ID]),
            "clip_831_terrain_id": int(terrids[CLIP_ID].item()),
            "clip_831_weights_onehot": True,
        }

    def enable_trajectories(self, traj_ids=None):
        if traj_ids is not None:
            raise HookError("enable_trajectories(traj_ids) would crop the 863-entry reference table")
        orig_enable(self, None)
        if len(self._all_motion_files) != MOTION_COUNT or self._motion_weights.numel() != MOTION_COUNT:
            raise HookError("reference table changed after enable_trajectories()")
        if not _weights_onehot(self._motion_weights):
            raise HookError("weights not one-hot after enable_trajectories()")

    def safe_resampling(self, assigned_ids):
        cnt = self._all_motion_num_selectable_origins[CLIP_ID]
        # NaN (terrain not yet matched) -> NaN != 0 is True; a real 0 is fatal.
        _require(cnt != 0, "clip_831_no_origins", "clip 831 has no selectable origins (safe resampling would trigger)")
        orig_safe(self, assigned_ids)
        sel = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        _require(
            (sel == CLIP_ID).all(),
            "other_clip_safe_resample",
            "clip selection after _safe_motion_resampling is not all 831",
        )

    def origins(self, assigned_ids):
        sel = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        if STATE.get("in_legal_measure", False):
            with _LOCK:
                STATE["legal_measure_origin_calls"] = int(STATE.get("legal_measure_origin_calls", 0)) + 1
        else:
            _require(
                (sel == CLIP_ID).all(),
                "other_clip_origins",
                "_sample_assigned_env_origins received a clip other than 831 outside static legality measurement",
            )
        return orig_origins(self, assigned_ids)

    cls._refresh_motion_file_list = refresh
    cls.enable_trajectories = enable_trajectories
    cls._safe_motion_resampling = safe_resampling
    cls._sample_assigned_env_origins = origins
    cls._a831_patched = True
    STATE["patched"]["instinct_mj.motion_reference.motion_files.terrain_motion"] = True


# ------------------------------------------------------------------- ReturnBins
class _ActiveMean:
    def __init__(self, v, active):
        self.v, self.a = v, active

    def mean(self):
        return self.v[self.a].mean()

    def __getitem__(self, i):
        return self.v[i]


def _patch_reset_bins(mod) -> None:
    cls = getattr(mod, "ReturnBins", None)
    if cls is None:
        raise HookError("ReturnBins missing")
    for name in ("_distribution", "_returns", "update_probabilities", "set_start_phase"):
        if not hasattr(cls, name):
            raise HookError(f"ReturnBins.{name} missing")
    if cls.__dict__.get("_a831_patched", False):
        return
    import torch

    orig_init = cls.__init__
    orig_returns = cls._returns
    orig_set = cls.set_start_phase

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        dev = self.value.device
        _init_stats(dev)
        if len(self.bin_clip) != NUM_BINS or self.num_clips != MOTION_COUNT:
            raise HookError(f"bins layout mismatch: bins={len(self.bin_clip)} clips={self.num_clips}")
        active = self.bin_clip == CLIP_ID
        n_active = int(active.sum().item())
        if n_active != ACTIVE_BINS:
            raise HookError(f"clip 831 active bins {n_active} != 4")
        idx = active.nonzero(as_tuple=False).squeeze(-1)
        idx_l = idx.tolist()
        first = self.bin_first[active].tolist()
        size = self.bin_size[active].tolist()
        if idx_l != ACTIVE_INDEX or first != ACTIVE_FIRST or size != ACTIVE_SIZE:
            raise HookError(f"clip 831 bins layout mismatch: index={idx_l} first={first} size={size}")
        if (self.steepness, self.explore, self.keep, self.horizon, self.memory, self.gamma) != (25.0, 0.5, 0.1, 20, 256, 0.99):
            raise HookError(
                f"ReturnBins params unexpected: steepness={self.steepness} explore={self.explore} keep={self.keep} "
                f"horizon={self.horizon} memory={self.memory} gamma={self.gamma}"
            )
        w = self.motion_buffer._motion_weights
        if w.numel() != MOTION_COUNT:
            raise HookError("motion weights length != 863 at ReturnBins init")
        if not _weights_onehot(w):
            raise HookError("motion weights are not one-hot 831 at ReturnBins init")
        self._a831_active = active
        self._a831_active_idx = idx
        self._a831_n_active = n_active
        mapping = torch.full((len(self.bin_clip),), -1, dtype=torch.long, device=dev)
        mapping[idx] = torch.arange(n_active, device=dev)
        self._a831_local = mapping
        self._a831_recompute()
        p_active = self.bin_p[active].detach().cpu().tolist()
        p_out = float(self.bin_p[~active].abs().sum().item())
        if any(abs(x - 0.25) > 1e-6 for x in p_active) or p_out != 0.0:
            raise HookError(f"initial bin_p not 0.25 on active bins / 0 outside: {p_active} outside={p_out}")
        STATE["bins_init"] = {
            "num_bins": NUM_BINS,
            "num_clips": MOTION_COUNT,
            "active_indices": ACTIVE_INDEX,
            "active_first": ACTIVE_FIRST,
            "active_size": ACTIVE_SIZE,
            "initial_p_active": p_active,
            "initial_p_outside_sum": p_out,
            "explore": self.explore,
            "keep": self.keep,
            "steepness": self.steepness,
            "horizon": self.horizon,
            "memory": self.memory,
            "gamma": self.gamma,
        }

    def _mix_active(self, focus):
        a = self._a831_active
        e = self.effort[a]
        total = e.sum()
        keep = torch.where(total > 0, e / total.clamp(min=1e-300), torch.full_like(e, 1.0 / len(e))).float()
        p = torch.zeros_like(self.value)
        n = len(e)
        p[a] = self.explore / n + (1.0 - self.explore - self.keep) * focus + self.keep * keep
        return p

    def recompute(self):
        a = self._a831_active
        focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, dim=0)
        self.bin_p = self._mix_active(focus)
        return self.bin_p

    def _distribution(self):
        a = self._a831_active
        focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, dim=0)
        self.effort[a] += focus.double().square()
        self.bin_p = self._mix_active(focus)

    def _returns(self, gamma):
        full = self.value
        self.value = _ActiveMean(full, self._a831_active)
        try:
            return orig_returns(self, gamma)
        finally:
            self.value = full

    def update_probabilities(self):
        if STATE.get("in_resume_reload"):
            # upstream _load_sidecar (runner.py:1720-1725) overwrites bin_p with an inlined
            # all-table softmax before calling update_probabilities(); recompute the locked
            # distribution from the just-restored value/effort here (no new effort added).
            self._a831_recompute()
        _require(
            (self.bin_p[~self._a831_active].abs().sum() == 0),
            "writeback_bin_p_outside",
            "bin_p has non-zero mass outside the four 831 bins at writeback",
        )
        w = torch.zeros(
            self.num_clips,
            device=self.device,
            dtype=self.motion_buffer._motion_weights.dtype,
        )
        idx = self._a831_active_idx
        w.index_add_(0, self.bin_clip[idx], self.bin_p[idx].to(w.dtype))
        self.motion_buffer._motion_weights.copy_(w)
        _require(((w[CLIP_ID] - 1.0).abs() < 1e-6), "writeback_weight", "writeback weight[831] differs from 1 by >= 1e-6")
        _require(((w.sum() - w[CLIP_ID]).abs() == 0), "writeback_outside", "writeback has non-zero weight outside clip 831")

    def set_start_phase(self, env_ids):
        orig_set(self, env_ids)
        if len(env_ids) == 0:
            return
        S = _init_stats(self.device)
        dev = self.device
        bins = self.start_bin[env_ids]
        local = self._a831_local[bins]
        _require(((local >= 0) & (local < ACTIVE_BINS)).all(), "reset_bin_outside", "reset drew a bin outside clip 831")
        assigned_ids = self.motion_buffer.env_ids_to_assigned_ids(env_ids)
        sel = self.motion_buffer.assigned_env_motion_selection[assigned_ids].to(dev).long()
        _require((sel == CLIP_ID).all(), "other_clip_reset", "reset env clip id is not 831")
        time_s = self.motion_buffer.motion_buffer_start_time_s[assigned_ids].to(dev)
        fps = self.clip_fps[sel].to(dev)
        frame = torch.floor(time_s * fps).long()
        _require(((frame >= 0) & (frame <= CLIP_FRAME_MAX)).all(), "reset_frame_range", "reset start frame outside 0..215")
        fb = self.bin_first[bins].to(dev)
        fs = self.bin_size[bins].to(dev)
        _require(((frame >= fb) & (frame < fb + fs)).all(), "reset_frame_bin", "reset frame outside its drawn bin range")
        if COUNTERS_ENABLED:
            ones = torch.ones((len(env_ids),), dtype=torch.float64, device=dev)
            S["starts_by_frame"].index_add_(0, frame, ones)
            S["resets_by_bin"].index_add_(0, local, ones)
            S["reset_clip"].index_add_(0, sel.clamp(0, MOTION_COUNT - 1), ones)
            with _LOCK:
                STATE["counts"]["resets_total"] += int(len(env_ids))

    cls.__init__ = __init__
    cls._mix_active = _mix_active
    cls._a831_recompute = recompute
    cls._distribution = _distribution
    cls._returns = _returns
    cls.update_probabilities = update_probabilities
    cls.set_start_phase = set_start_phase
    cls._a831_patched = True
    STATE["patched"]["instinct_mj.tasks.acp.mdp.reset_bins"] = True


# ------------------------------------------------------------------ legal start
def _get_buffer_from_env(env):
    mr = env.scene["motion_reference"]
    bufs = mr.motion_buffers
    if len(bufs) != 1:
        raise HookError(f"expected one motion buffer, got {list(bufs)}")
    return next(iter(bufs.values()))


def _patch_legal_start(mod) -> None:
    cls = getattr(mod, "LegalStarts", None)
    if cls is None:
        raise HookError("LegalStarts missing")
    for name in ("__init__", "_measure", "snap_starts"):
        if not hasattr(cls, name):
            raise HookError(f"LegalStarts.{name} missing")
    if cls.__dict__.get("_a831_patched", False):
        return
    import torch

    orig_init = cls.__init__
    orig_measure = cls._measure
    orig_snap = cls.snap_starts

    def _measure(self, *a, **k):
        STATE["in_legal_measure"] = True
        try:
            return orig_measure(self, *a, **k)
        finally:
            STATE["in_legal_measure"] = False

    def __init__(self, *a, **k):
        env = a[0] if a else k.get("env")
        if env is None:
            raise HookError("LegalStarts.__init__ called without env")
        buf = _get_buffer_from_env(env)
        pre_sel = buf._assigned_env_motion_selection.clone()
        pre_start = buf._motion_buffer_start_time_s.clone()
        pre_origins = getattr(buf, "_assigned_env_origins", None)
        pre_orig = pre_origins.clone() if pre_origins is not None else None
        if not bool((pre_sel == CLIP_ID).all().item()):
            fatal("other_clip_before_legal", "clip assignment before static legality measurement is not all 831")
        orig_init(self, *a, **k)
        post_sel = buf._assigned_env_motion_selection
        post_start = buf._motion_buffer_start_time_s
        post_origins = getattr(buf, "_assigned_env_origins", None)
        restored = bool(
            torch.equal(pre_sel, post_sel)
            and torch.equal(pre_start, post_start)
            and (pre_orig is None or (post_origins is not None and torch.equal(pre_orig, post_origins)))
        )
        if not restored:
            fatal("legal_static_not_restored", "static legality measurement did not restore assignments/start times/origins")
        w = buf._motion_weights
        weights_ok = _weights_onehot(w)
        if not weights_ok:
            fatal("legal_static_weights_changed", "motion weights changed by static legality measurement")
        post_all_831 = bool((post_sel == CLIP_ID).all().item())
        if not post_all_831:
            fatal("other_clip_after_legal", "clip assignment after static legality measurement is not all 831")
        rec = {
            "ts": time.time(),
            "envs": int(pre_sel.numel()),
            "clips_measured": int(getattr(self, "num_clips", -1)),
            "frames_measured": int(getattr(self, "depth", torch.empty(0)).numel()),
            "total_runtime_frames": int(self.length.sum().item()) if hasattr(self, "length") else None,
            "illegal_clips": int(len(getattr(self, "illegal_clips", []))),
            "restored_assignments_starts_origins": restored,
            "weights_onehot_831_after": weights_ok,
            "selection_all_831_after": post_all_831,
            "legal_measure_origin_calls": STATE.get("legal_measure_origin_calls", 0),
            "note": "full 863-clip static legality traversal was allowed temporarily; state restored",
        }
        STATE["legal_static"].append(rec)
        _atomic_json("legal_static_measurement.json", {"events": STATE["legal_static"]})

    def snap_starts(self, motion_buffer, env_ids):
        moved = orig_snap(self, motion_buffer, env_ids)
        if len(env_ids) == 0:
            return moved
        dev = motion_buffer.buffer_device
        assigned_ids = motion_buffer.env_ids_to_assigned_ids(env_ids)
        sel = motion_buffer.assigned_env_motion_selection[assigned_ids].to(dev).long()
        if not bool((sel == CLIP_ID).all().item()):
            fatal("other_clip_prebins_reset", "pre-bins reset clip selection is not all 831")
        time_s = motion_buffer.motion_buffer_start_time_s[assigned_ids].to(dev)
        fps = motion_buffer._all_motion_sequences.framerate[sel].to(dev)
        frame = torch.floor(time_s * fps).long()
        if bool(((frame < 0) | (frame > CLIP_FRAME_MAX)).any().item()):
            fatal("prebins_reset_frame_range", "pre-bins reset frame outside 0..215")
        frames = frame.detach().cpu().tolist()
        hist = [0] * 217
        for f in frames:
            hist[int(f)] += 1
        rec = {
            "ts": time.time(),
            "phase": "pre_bins_reset",
            "envs": int(len(frames)),
            "moved_by_legal_snap": int(moved) if isinstance(moved, int) else moved,
            "clip_ids": {str(CLIP_ID): int(len(frames))},
            "frame_min": int(min(frames)) if frames else None,
            "frame_max": int(max(frames)) if frames else None,
            "starts_by_frame_exact": hist,
            "starts_by_bucket": _bucket_sums(hist),
            "note": "env resets before ReturnBins attachment (uniform start phase + legal-frame snap); weights already locked to 831",
        }
        STATE["pre_bins_resets"].append(rec)
        _atomic_json("pre_bins_resets.json", {"events": STATE["pre_bins_resets"]})
        return moved

    cls.__init__ = __init__
    cls._measure = _measure
    cls.snap_starts = snap_starts
    cls._a831_patched = True
    STATE["patched"]["instinct_mj.tasks.acp.mdp.legal_start"] = True


# --------------------------------------------------------------------- buffer
def _record_wm_windows(buffer, out, k, clip_start=None):
    import torch

    S = _init_stats(buffer.data["f"].device)
    dev = S["device"]
    if k != WM_WINDOW:
        fatal("unexpected_wm_window", f"WM window length {k} != 8")
    mask = out["mask"].bool()
    _require(mask.all(), "wm_mask_invalid", "sampled complete WM window has invalid mask step")
    B = int(mask.shape[0])
    env = out["env"].long()
    age0 = out["age0"].long()
    f_start = buffer.data["f"][buffer._row(age0), env].long()
    clip_table = getattr(buffer, "clip_table", None)
    if clip_table is None:
        fatal("missing_clip_table", "ACPReplayBuffer.clip_table not set; cannot verify WM window clip ids")
    clip_start = STATE.get("clip_start") if clip_start is None else clip_start
    if clip_start is None:
        fatal("missing_clip_start", "motion clip_start not registered")
    clip_table = clip_table.to(dev)
    clip_start = clip_start.to(dev)
    kk = int(mask.shape[1])
    ages = age0[:, None] + torch.arange(kk, device=dev)[None, :]
    rows = buffer._row(ages)
    envk = env[:, None].expand_as(rows)
    f_all = buffer.data["f"][rows, envk].long()
    clip_all = clip_table[f_all]
    _require((clip_all == CLIP_ID).all(), "other_clip_wm_window", "WM window transition clip id != 831")
    done_prev = buffer.data["done"][rows[:, :-1], envk[:, :-1]].bool()
    _require(~done_prev.any(), "wm_window_not_complete", "WM window has an episode end before its last transition")
    local_start = (f_start - clip_start[clip_table[f_start]]).long()
    _require(((local_start >= 0) & (local_start <= CLIP_FRAME_MAX)).all(), "wm_window_frame", "WM window start frame outside 0..215")
    if COUNTERS_ENABLED and STATE.get("counters_ready", True):
        S = _init_stats(dev)
        ones = torch.ones((B,), dtype=torch.float64, device=dev)
        S["windows_by_frame"].index_add_(0, local_start, ones)
        S["window_clip"].index_add_(0, clip_table[f_start].long().clamp(0, MOTION_COUNT - 1), ones)
    with _LOCK:
        STATE["counts"]["window_calls"] = int(STATE["counts"].get("window_calls", 0)) + 1
        STATE["counts"]["window_steps_total"] = int(STATE["counts"].get("window_steps_total", 0)) + B * kk
    return B


def _patch_buffer(mod) -> None:
    cls = getattr(mod, "ACPReplayBuffer", None)
    if cls is None or not hasattr(cls, "sample_complete_windows"):
        raise HookError("ACPReplayBuffer.sample_complete_windows missing")
    if cls.__dict__.get("_a831_patched", False):
        return
    orig = cls.sample_complete_windows

    def wrapped(self, B, k, env_range=None):
        out = orig(self, B, k, env_range)
        if out is not None:
            _record_wm_windows(self, out, k)
        return out

    cls.sample_complete_windows = wrapped
    cls._a831_patched = True
    STATE["patched"]["instinct_mj.rl.acp.buffer"] = True


def _collect_rows_update(obj, n_steps: int) -> int:
    """Read-only processing of the n_steps transitions just appended to the replay buffer.

    Works on any object exposing ``device``, ``buffer`` (with data fields and ``_row``)
    and ``motion`` (with ``clip_id`` and ``clip_start``).  Returns the number of
    environment transitions accounted for.
    """
    import torch

    S = _init_stats(obj.device)
    dev = obj.device
    buf = obj.buffer
    if int(buf.size) < n_steps:
        fatal("collect_rows_missing", f"buffer size {buf.size} < collected steps {n_steps}")
    ages = torch.arange(int(buf.size) - n_steps, int(buf.size), device=dev)
    rows = buf._row(ages)
    clip_table = obj.motion.clip_id.to(dev)
    clip_start = obj.motion.clip_start.to(dev)
    data = buf.data
    transitions_added = 0
    for j in range(n_steps):
        r = rows[j]
        f = data["f"][r].long()
        f1 = data["f1"][r].long()
        ep_step = data["ep_step"][r].long()
        clip = clip_table[f]
        clip1 = clip_table[f1]
        _require((clip == CLIP_ID).all(), "other_clip_collect", "collected transition s clip id != 831")
        _require((clip1 == CLIP_ID).all(), "other_clip_collect_s1", "collected transition s1 clip id != 831")
        s_t = data["s"][r]
        s1_t = data["s1"][r]
        a_t = data["a"][r]
        r_t = data["r"][r]
        _require(
            torch.isfinite(s_t).all() & torch.isfinite(s1_t).all() & torch.isfinite(a_t).all() & torch.isfinite(r_t).all(),
            "nonfinite_collect",
            "non-finite value in collected transition (s/s1/a/r)",
        )
        local_f = (f - clip_start[clip]).long()
        local_f1 = (f1 - clip_start[clip1]).long()
        _require(((local_f >= 0) & (local_f <= CLIP_FRAME_MAX)).all(), "collect_local_frame", "collect frame s outside 0..215")
        _require(((local_f1 >= 0) & (local_f1 <= CLIP_END_FRAME)).all(), "collect_local_frame_s1", "collect frame s1 outside 0..216")
        start = local_f - ep_step
        _require(((start >= 0) & (start <= CLIP_FRAME_MAX)).all(), "episode_start_range", "episode start (f - ep_step) outside 0..215")
        if COUNTERS_ENABLED:
            ones = torch.ones((local_f.shape[0],), dtype=torch.float64, device=dev)
            S["transitions_by_frame"].index_add_(0, local_f, ones)
            S["collect_clip"].index_add_(0, clip.clamp(0, MOTION_COUNT - 1), ones)
            S["reached_state45_by_start"].index_add_(0, start, (local_f == 45).to(torch.float64))
            S["reached_step45_by_start"].index_add_(0, start, (local_f1 == 45).to(torch.float64))
        transitions_added += int(local_f.shape[0])
    with _LOCK:
        STATE["counts"]["collect_steps"] += int(n_steps)
    return transitions_added


# --------------------------------------------------------------------- runner
def _canonical_yaml_load(obj):
    import yaml

    return yaml.safe_load(yaml.safe_dump(obj, sort_keys=True))


def _diff_records(a, b, path="", ignore_missing_none_in_runtime=False):
    """a = runtime, b = H0 reference; return list of (path, runtime, h0)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                if ignore_missing_none_in_runtime and b.get(k) is None:
                    continue
                out.append((f"{path}/{k}", "<MISSING>", b.get(k)))
            elif k not in b:
                out.append((f"{path}/{k}", a.get(k), "<MISSING>"))
            else:
                out.extend(_diff_records(a[k], b[k], f"{path}/{k}", ignore_missing_none_in_runtime))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(f"{path}.len", len(a), len(b))]
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_diff_records(x, y, f"{path}[{i}]", ignore_missing_none_in_runtime))
        return out
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if float(a) == float(b):
                return []
        return [(path, a, b)]
    if a != b:
        return [(path, a, b)]
    return []


def _find_h0_params_dir() -> Path:
    env_dir = os.environ.get("A831_H0_PARAMS_DIR")
    if env_dir:
        return Path(env_dir)
    base = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1"
    cands = sorted(base.glob("*/params"))
    if not cands:
        raise HookError(f"H0 params dir not found under {base}")
    return cands[0]


def _verify_runtime_config(runner) -> dict:
    import yaml

    h0_dir = _find_h0_params_dir()
    env_p = h0_dir / "env.yaml"
    agent_p = h0_dir / "agent.yaml"
    if not env_p.is_file() or not agent_p.is_file():
        fatal("h0_params_missing", f"H0 params missing in {h0_dir}")
    env_sha = _sha256_file(env_p)
    agent_sha = _sha256_file(agent_p)
    if env_sha != EXPECTED_H0_ENV_SHA256 or agent_sha != EXPECTED_H0_AGENT_SHA256:
        fatal("h0_params_modified", f"H0 params sha mismatch env={env_sha} agent={agent_sha}")
    h0_env = yaml.safe_load(open(env_p, encoding="utf-8"))
    h0_agent = yaml.safe_load(open(agent_p, encoding="utf-8"))

    c = runner.cfg
    required_agent = {
        "seed": 42,
        "max_iterations": 3000,
        "save_interval": 1000,
        "log_interval": 10,
        "wm_only_iters": 500,
        "replay_ratio": 16.0,
        "warmup_steps": 64,
        "wm_window": 8,
        "wm_batches": 10,
        "wm_batch": 2048,
        "wm_balance_frac": 0.0,
        "horizon": 32,
        "pi_batch": 2048,
        "policy_updates_per_iter": 1,
        "term_source": "analytic",
        "contact_source": "reference",
        "start_sampling": "uniform",
        "start_balance_frac": 0.0,
        "gamma": 0.99,
        "lam": 0.95,
        "action_noise": 0.1,
        "lr": 0.0002,
        "buffer_steps": 1000,
        "compile": True,
        "compile_policy": True,
        "cuda_graph_wm": True,
        "cuda_graph_policy": True,
        "exact_scan": True,
        "lazy_exact_heightmap": True,
        "resume": False,
        "train_planner": False,
        "real_ref_inject_eps": 0.0,
        "return_horizon": 20,
        "return_memory": 256,
        "return_steepness": 25.0,
        "return_explore": 0.5,
        "return_keep": 0.1,
        "return_resume_stats": True,
        "wm_amp": "none",
        "actor_critic_missing_sentinel": None,
    }
    bad_agent = {}
    for k, v in required_agent.items():
        if k == "actor_critic_missing_sentinel":
            continue
        cur = c.get(k, "<MISSING>")
        ok = (cur == v) if isinstance(v, (str, bool, type(None))) else (
            isinstance(cur, (int, float)) and not isinstance(cur, bool) and abs(float(cur) - float(v)) < 1e-12
        )
        if not ok:
            bad_agent[k] = {"expected": v, "actual": cur}
    if bad_agent:
        fatal("unexpected_config_agent", f"runtime agent config mismatch: {bad_agent}")
    if runner.N != N_ENVS:
        fatal("unexpected_config_envs", f"runner N {runner.N} != 2048")

    # agent dict vs H0 yaml (allowed: max_iterations 3000, run_name, H0-None fields missing from to_dict)
    runtime_agent = _canonical_yaml_load(c)
    adiffs = _diff_records(runtime_agent, h0_agent, ignore_missing_none_in_runtime=True)
    allowed_agent = []
    unexpected_agent = []
    for path, cur, ref in adiffs:
        if path == "/max_iterations" and cur == 3000 and ref == 30000:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized max_iterations 3000"})
        elif path == "/run_name":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "runtime name field allowed (V9)"})
        elif path == "/policy/class_name" and cur == "<MISSING>" and ref == "ActorCritic":
            # runner.py:222-223 pops class_name from self.cfg["policy"] when building the policy;
            # the actual class is verified below on runner.ac instead.
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "popped by build_actor_critic; runner.ac class name verified separately"})
        else:
            unexpected_agent.append({"path": path, "runtime": cur, "h0": ref})
    if unexpected_agent:
        fatal("unexpected_config_agent_diff", f"runtime agent config differs from H0: {unexpected_agent[:10]}", {"diffs": unexpected_agent[:50]})
    ac_cls_name = type(getattr(runner, "ac", None)).__name__
    if ac_cls_name != "ActorCritic":
        fatal("unexpected_policy_class", f"runner.ac class {ac_cls_name!r} != 'ActorCritic'")

    # env dict vs H0 env yaml: exact after env creation mutations
    try:
        from instinct_mj.utils.dict import class_to_dict

        runtime_env = _canonical_yaml_load(class_to_dict(runner.unwrapped.cfg))
    except Exception as exc:  # noqa: BLE001
        fatal("env_config_dump_failed", f"cannot convert env cfg: {type(exc).__name__}: {exc}")
    ediffs = _diff_records(runtime_env, h0_env)
    if ediffs:
        fatal("unexpected_config_env_diff", f"runtime env config differs from H0: {ediffs[:10]}", {"diffs": ediffs[:50]})

    info = {
        "ok": True,
        "h0_params_dir": str(h0_dir),
        "h0_env_sha256": env_sha,
        "h0_agent_sha256": agent_sha,
        "allowed_agent_diffs": allowed_agent,
        "unexpected_agent_diffs": [],
        "env_diff_count": 0,
        "agent_required_checked": len([k for k in required_agent if k != "actor_critic_missing_sentinel"]),
        "runner_ac_class_name": ac_cls_name,
        "env_dimensions": {"num_envs": runner.N, "max_iterations": c["max_iterations"], "wm_only_iters": c["wm_only_iters"]},
    }
    STATE["config_check"] = info
    _atomic_json("config_runtime_check.json", info)
    return info


def _patch_runner(mod) -> None:
    cls = getattr(mod, "ACPRunner", None)
    if cls is None:
        raise HookError("ACPRunner missing")
    required = (
        "setup_training",
        "collect",
        "wm_update",
        "policy_update",
        "learn",
        "sample_valid_starts",
        "_load_sidecar",
        "save",
    )
    for name in required:
        if not hasattr(cls, name):
            raise HookError(f"ACPRunner.{name} missing")
    if cls.__dict__.get("_a831_patched", False):
        return
    import torch

    orig_setup = cls.setup_training
    orig_collect = cls.collect
    orig_wm = cls.wm_update
    orig_pi = cls.policy_update
    orig_learn = cls.learn
    orig_starts = cls.sample_valid_starts
    orig_sidecar = cls._load_sidecar
    orig_save = cls.save
    global _ORIG_SAVE
    _ORIG_SAVE = orig_save
    cls._a831_orig_save = orig_save

    def setup_training(self, *a, **k):
        if STATE["setup_started"]:
            fatal("duplicate_setup", "setup_training called twice")
        STATE["setup_started"] = True
        STATE["setup_start_epoch"] = time.time()
        _init_stats(self.device)
        _verify_runtime_config(self)
        ret = orig_setup(self, *a, **k)
        STATE["setup_end_epoch"] = time.time()
        STATE["setup_done"] = True
        # record clip table metadata from built motion library
        try:
            cs = self.motion.clip_start.detach().clone()
            cl = self.motion.clip_len.detach().clone()
            ce = self.motion.clip_end.detach().clone()
            STATE["clip_start"] = cs
            if int(len(cl)) != MOTION_COUNT or int(cl[CLIP_ID].item()) != RUNTIME_CLIP_FRAMES:
                fatal("unexpected_clip_length", f"clip 831 runtime frames {int(cl[CLIP_ID].item())} != 217")
            if int(ce[CLIP_ID].item()) - int(cs[CLIP_ID].item()) != CLIP_END_FRAME:
                fatal("unexpected_clip_end", "clip 831 clip_end offset != 216")
        except HookError:
            raise
        except Exception as exc:  # noqa: BLE001
            fatal("motion_metadata_missing", f"cannot read motion clip table: {type(exc).__name__}: {exc}")
        # verify bins and weights after pre-sampling reset
        bins = getattr(self, "reset_bins", None)
        if bins is None or not getattr(bins, "_a831_patched", False):
            fatal("reset_bins_not_patched", "runner.reset_bins missing or not the locked ReturnBins")
        dev = self.device
        act = bins._a831_active
        p_act = bins.bin_p[act].detach().cpu().tolist()
        p_out = float(bins.bin_p[~act].abs().sum().item())
        if any(abs(x - 0.25) > 1e-6 for x in p_act) or p_out != 0.0:
            fatal("presampling_bin_p", f"post-setup bin_p active={p_act} outside={p_out}")
        w = self.unwrapped.scene["motion_reference"].motion_buffers["TerrainMotion"]._motion_weights
        if not _weights_onehot(w):
            fatal("presampling_weights", "motion weights not one-hot 831 after setup")
        buf = next(iter(self.unwrapped.scene["motion_reference"].motion_buffers.values()))
        meta = buf.yaml_data
        if len(meta.get("motion_files", [])) != MOTION_COUNT or len(meta.get("terrains", [])) != TERRAIN_COUNT:
            fatal("metadata_counts", "runtime metadata motion/terrain counts changed")
        n_orig = int(buf._all_motion_num_selectable_origins[CLIP_ID].item())
        if n_orig <= 0:
            fatal("clip_831_no_origins_setup", f"clip 831 selectable origins {n_orig} <= 0 after scene match")
        assigned_ids = buf.env_ids_to_assigned_ids(torch.arange(N_ENVS, device=self.device))
        sel_arr = buf.assigned_env_motion_selection[assigned_ids]
        if not bool((sel_arr == CLIP_ID).all().item()):
            fatal("other_clip_after_setup_reset", "env clip assignment after pre-sampling reset is not all 831")
        if hasattr(buf, "_assigned_env_origins"):
            orig_env = buf._assigned_env_origins[assigned_ids]
            if not bool(torch.isfinite(orig_env).all().item()):
                fatal("presampling_origins_nonfinite", "assigned env origins non-finite")
        if int(self.buffer.T) != 1000 or int(self.buffer.N) != N_ENVS:
            fatal("buffer_shape", f"buffer T/N {self.buffer.T}/{self.buffer.N}")
        if abs(float(self.utd) - 0.2) > 1e-9:
            fatal("unexpected_utd", f"utd {self.utd} != 0.2")
        if getattr(self, "term_head", None) is not None:
            fatal("unexpected_term_head", "term_head built although term_source=analytic")
        if getattr(self, "planner", None) is not None:
            fatal("unexpected_planner", "planner built although contact_source=reference")
        if not STATE.get("config_check", {}).get("ok"):
            fatal("config_not_verified", "runtime config verification missing")
        for key in (
            "instinct_mj.motion_reference.motion_files.amass_motion",
            "instinct_mj.motion_reference.motion_files.terrain_motion",
            "instinct_mj.tasks.acp.mdp.reset_bins",
            "instinct_mj.tasks.acp.mdp.legal_start",
            "instinct_mj.rl.acp.buffer",
            "instinct_mj.terrains.trimesh.mesh_terrains",
        ):
            if not STATE["patched"].get(key):
                fatal("patch_not_installed", f"required patch not installed: {key}")
        if METADATA_CACHE_ENABLED:
            mc = STATE.get("metadata_cache")
            if not mc or not mc.get("lossless_verified"):
                fatal("metadata_cache_missing", "lossless metadata cache not verified")
            _atomic_json("metadata_cache_verification.json", mc)
            print(
                f"[A831] metadata_cache lossless={mc.get('lossless_verified')} hits={mc.get('hits')} raw_sha256={mc.get('raw_sha256')}",
                flush=True,
            )
        # pre-sampling snapshot (returned reset 473)
        snap = _snapshot_stats()
        STATE["pre_sampling_snapshot"] = snap
        STATE["last_flush_snapshot"] = snap
        arr = snap["arrays"]
        if int(round(sum(arr["starts_by_frame"]))) != N_ENVS:
            fatal("presampling_reset_count", f"pre-sampling reset starts {sum(arr['starts_by_frame'])} != 2048")
        reset_ids = _ids_summary(arr["reset_clip"])
        if reset_ids["clip831"] != N_ENVS or not reset_ids["clip831_only"]:
            fatal("presampling_reset_ids", f"pre-sampling reset clip ids not all 831: {reset_ids}")
        pre = {
            "tag": TAG,
            "pid": os.getpid(),
            "ts": time.time(),
            "setup_training_s": STATE["setup_end_epoch"] - STATE["setup_start_epoch"],
            "stage": "post attach + returned reset (setup_training end) before warmup collect",
            "bins_init": STATE.get("bins_init"),
            "bin_p_active": p_act,
            "bin_p_outside_sum": p_out,
            "weights_831": float(w[CLIP_ID].item()),
            "weights_others_sum": float((w.sum() - w[CLIP_ID]).item()),
            "metadata_counts": {
                "motion_files": len(meta.get("motion_files", [])),
                "terrains": len(meta.get("terrains", [])),
                "total_frames": int(meta.get("total_frames", -1)),
            },
            "runtime_motion_names": len(self.motion_names),
            "clip_len_831": int(cl[CLIP_ID].item()),
            "clip_start_831": int(cs[CLIP_ID].item()),
            "clip_end_831": int(ce[CLIP_ID].item()),
            "presampling_reset": {
                "envs": N_ENVS,
                "clip_ids": reset_ids,
                "starts_by_frame_exact": _iarr(arr["starts_by_frame"]),
                "starts_by_bucket": _bucket_sums(arr["starts_by_frame"]),
                "resets_by_active_bin": {
                    str(ACTIVE_INDEX[i]): int(round(arr["resets_by_bin"][i])) for i in range(ACTIVE_BINS)
                },
            },
            "pre_bins_resets": STATE.get("pre_bins_resets", []),
            "legal_static_measurement": STATE.get("legal_static", []),
            "layout": STATE.get("layout"),
            "config_check": STATE.get("config_check"),
            "metadata_cache": STATE.get("metadata_cache"),
            "hook": {
                "hook_path": STATE["hook_path"],
                "hook_sha256": _sha256_file(Path(STATE["hook_path"])),
                "sitecustomize_sha256": _sha256_file(Path(STATE["hook_path"]).with_name("sitecustomize.py")),
                "patched_modules": sorted(STATE["patched"]),
            },
            "timings": {
                "process_start_epoch": STATE["start_epoch"],
                "hook_install_epoch": STATE.get("install_epoch"),
                "setup_start_epoch": STATE.get("setup_start_epoch"),
                "setup_end_epoch": STATE.get("setup_end_epoch"),
                "elapsed_from_process_start_s": STATE["setup_end_epoch"] - STATE["start_epoch"],
            },
            "note": "nothing logged/collected yet; WM and policy metrics undefined at this point",
        }
        _atomic_json("pre_sampling.json", pre)
        _atomic_json(
            "setup.json",
            {
                "tag": TAG,
                "pid": os.getpid(),
                "ts": time.time(),
                "setup_training_s": pre["setup_training_s"],
                "home": os.environ.get("HOME"),
                "cwd": os.getcwd(),
                "dataset_path": os.environ.get("ACP_DATASET"),
                "buffer_cfg_path": str(buf.cfg.path),
                "buffer_cfg_metadata_yaml": str(buf.cfg.metadata_yaml),
                "metadata_motion_files": len(meta.get("motion_files", [])),
                "metadata_terrains": len(meta.get("terrains", [])),
                "metadata_total_frames": int(meta.get("total_frames", -1)),
                "runner_N": int(self.N),
                "utd": float(self.utd),
                "trainer_iters_start": int(getattr(self, "it", 0)),
                "cfg_selected": {k: self.cfg.get(k) for k in (
                    "seed", "max_iterations", "save_interval", "log_interval", "wm_only_iters", "profile_phases",
                    "compile", "compile_policy", "cuda_graph_wm", "cuda_graph_policy", "exact_scan",
                    "lazy_exact_heightmap", "warmup_steps", "replay_ratio", "buffer_steps", "wm_batches",
                    "wm_batch", "wm_window", "pi_batch", "horizon", "policy_updates_per_iter", "lr", "gamma",
                    "lam", "action_noise", "term_source", "contact_source", "resume",
                ) if k in self.cfg},
                "resume_path": getattr(self, "resume_path", None),
                "metadata_cache": STATE.get("metadata_cache"),
                "hook": pre["hook"],
                "cuda_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else None,
                "cuda_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None,
            },
        )
        print(
            f"[A831] setup ok N={self.N} bins=7973 active_p={p_act} weights831={float(w[CLIP_ID].item()):.8f} "
            f"presampling_resets=2048 pre_bins_resets={len(STATE.get('pre_bins_resets', []))}",
            flush=True,
        )
        return ret

    def _process_collect_rows(self, n_steps: int, warmup: bool):
        return _collect_rows_update(self, int(n_steps))

    def collect(self, n_steps, stats):
        if STATE.get("setup_done"):
            _maybe_budget_stop(self)
        idx = STATE["counts"]["collect_calls"]
        if idx == 0:
            STATE["warmup_start_epoch"] = time.time()
        t0 = time.time()
        ret = orig_collect(self, n_steps, stats)
        if not STATE["setup_done"]:
            fatal("collect_before_setup", "collect called before setup_training completed")
        STATE["counts"]["collect_calls"] = idx + 1
        _process_collect_rows(self, int(n_steps), warmup=(idx == 0))
        dt = time.time() - t0
        STATE.setdefault("collect_wall_s", 0.0)
        STATE["collect_wall_s"] = float(STATE.get("collect_wall_s", 0.0)) + dt
        if idx == 0:
            STATE["warmup_end_epoch"] = time.time()
            STATE["warmup_done"] = True
            snap = _snapshot_stats()
            prev = STATE.get("pre_sampling_snapshot") or {"arrays": {k: [] for k in _ARRAY_KEYS}, "scalars": {}}
            d_arr = _diff_arrays(prev["arrays"], snap["arrays"]) if prev.get("arrays") else {k: list(v) for k, v in snap["arrays"].items()}
            d_scal = _diff_scalars(prev["scalars"], snap["scalars"]) if prev.get("scalars") else dict(snap["scalars"])
            arr = snap["arrays"]
            warm = {
                "tag": TAG,
                "pid": os.getpid(),
                "ts": time.time(),
                "warmup_steps": int(n_steps),
                "warmup_env_transitions": int(n_steps) * N_ENVS,
                "warmup_wall_s": dt,
                "warmup_end_epoch": STATE["warmup_end_epoch"],
                "elapsed_from_process_start_s": STATE["warmup_end_epoch"] - STATE["start_epoch"],
                "cumulative_counts": dict(STATE["counts"]),
                "warmup_delta": {
                    "env_transitions": int(round(sum(d_arr["transitions_by_frame"]))),
                    "transitions_by_bucket": _bucket_sums(d_arr["transitions_by_frame"]),
                    "bins_resets": int(round(sum(d_arr["starts_by_frame"]))),
                    "bins_resets_by_bucket": _bucket_sums(d_arr["starts_by_frame"]),
                    "wm_windows": int(round(sum(d_arr["windows_by_frame"]))),
                    "policy_starts": int(round(sum(d_arr["imag_starts_by_frame"]))),
                },
                "cumulative": {
                    "collect_clip_ids": _ids_summary(arr["collect_clip"]),
                    "transitions_by_bucket": _bucket_sums(arr["transitions_by_frame"]),
                    "reset_clip_ids": _ids_summary(arr["reset_clip"]),
                    "reset_starts_by_bucket": _bucket_sums(arr["starts_by_frame"]),
                    "reached45_state_by_start_bucket": _bucket_sums(arr["reached_state45_by_start"]),
                    "reached45_step_by_start_bucket": _bucket_sums(arr["reached_step45_by_start"]),
                    "wm_windows_total": int(round(sum(arr["windows_by_frame"]))),
                    "policy_starts_total": int(round(sum(arr["imag_starts_by_frame"]))),
                },
                "note": "warmup is 64 real-env collect steps before any update; WM and policy metrics are undefined here",
                "checks": {"collect_ids_831": _ids_summary(arr["collect_clip"])["clip831_only"]},
            }
            _atomic_json("warmup_collect.json", warm)
            STATE["last_flush_snapshot"] = snap
            _flush_stats(self, "warmup_end", log_it=None, write_csv=False)
        else:
            log_it = int(getattr(self, "it", 0)) + 1
            if log_it in (1, 10) or log_it % 100 == 0 or log_it in (500, 1000, 2000, 3000):
                _flush_stats(self, f"collect_it{log_it}", log_it=log_it, write_csv=(log_it in (1000, 2000, 3000)))
        return ret

    def wm_update(self, *a, **k):
        idx = STATE["counts"]["wm_calls"]
        STATE["counts"]["wm_calls"] = idx + 1
        snap = None
        if STATE.get("first_wm") is None and STATE.get("wm_snapshot") is None:
            snap = _snapshot_params(self.wm)
            STATE["wm_snapshot"] = snap
        out = orig_wm(self, *a, **k)
        it = int(getattr(self, "it", -1))
        if out is None:
            STATE["counts"]["wm_skipped"] = int(STATE["counts"].get("wm_skipped", 0)) + 1
            # Upstream learn(): on None it breaks the 10-batch loop and continues without
            # advancing self.it; the next collect + wm_update is the next skipped iteration.
            # Therefore every None return increments the consecutive-skipped streak
            # (do NOT deduplicate by self.it, which stays unchanged while skipping).
            STATE["skipped_streak"] = int(STATE.get("skipped_streak", 0)) + 1
            STATE["last_skip_it"] = it
            if STATE["skipped_streak"] >= MAX_SKIPPED_STREAK:
                fatal(
                    "no_valid_wm_window_streak",
                    f"{STATE['skipped_streak']} consecutive iterations without a valid complete 8-step WM window (runner it {it})",
                )
            return out
        STATE["counts"]["wm_ok"] = int(STATE["counts"].get("wm_ok", 0)) + 1
        STATE["skipped_streak"] = 0
        STATE["last_skip_it"] = None
        if isinstance(out, dict):
            tensors = [v for v in out.values() if torch.is_tensor(v)]
            if tensors:
                _require(
                    torch.stack([torch.isfinite(v.detach().double()).all() for v in tensors]).all(),
                    "nonfinite_wm_output",
                    "non-finite value in wm_update output",
                )
        S = _init_stats(self.device)
        if isinstance(out, dict):
            for name, key in (("wm", "wm_loss_sum"), ("wm8", "wm_e8_sum"), ("bce", "wm_bce_sum")):
                v = out.get(name)
                if torch.is_tensor(v):
                    S[key] = S[key] + v.detach().double().mean()
            S["wm_err_count"] = S["wm_err_count"] + 1.0
        if STATE.get("first_wm") is None:
            try:
                summary = _delta_and_grad_summary(STATE.pop("wm_snapshot"), self.wm)
                out_scalars = _flatten_scalars(out) if isinstance(out, dict) else None
                rec = {
                    "tag": TAG,
                    "pid": os.getpid(),
                    "ts": time.time(),
                    "runner_it_0based": it,
                    "log_it": it + 1,
                    "update_call_index": idx,
                    "weights": summary,
                    "returned_values": out_scalars,
                    "returned_all_finite": None if out_scalars is None else all(math.isfinite(v) for v in out_scalars.values()),
                    "wall_since_process_start_s": time.time() - STATE["start_epoch"],
                    "note": "first successful world-model gradient step; delta is before->after this update; one synchronous read at this single milestone",
                }
                if not summary["delta_all_finite"] or summary["changed_numel"] == 0 or not rec["returned_all_finite"]:
                    fatal("first_wm_update_bad", f"first WM update not finite/changed: {rec}")
                STATE["first_wm"] = rec
                _atomic_json("first_wm_update.json", rec)
                print(
                    f"[A831] first_wm_update log_it={rec['log_it']} delta_l2={summary['delta_l2']} "
                    f"changed={summary['changed_numel']} returned_finite={rec['returned_all_finite']}",
                    flush=True,
                )
            except HookError:
                raise
            except Exception as exc:  # noqa: BLE001
                fatal("first_wm_record_failed", f"{type(exc).__name__}: {exc}")
        return out

    def sample_valid_starts(self, B):
        s, h = orig_starts(self, B)
        if not COUNTERS_ENABLED:
            return s, h
        dev = self.device
        S = _init_stats(dev)
        f = s["f"].long()
        clip = self.motion.clip_id[f].to(dev)
        _require((clip == CLIP_ID).all(), "other_clip_imagination", "imagination start clip id != 831")
        local = (f - self.motion.clip_start[clip].to(dev)).long()
        _require(((local >= 0) & (local <= CLIP_END_FRAME)).all(), "imagination_start_frame", "imagination start frame outside 0..216")
        ones = torch.ones((local.shape[0],), dtype=torch.float64, device=dev)
        S["imag_starts_by_frame"].index_add_(0, local, ones)
        S["imag_clip"].index_add_(0, clip.clamp(0, MOTION_COUNT - 1), ones)
        with _LOCK:
            STATE["counts"]["policy_starts"] += int(local.shape[0])
        return s, h

    def policy_update(self, *a, **k):
        idx = STATE["counts"]["policy_calls"]
        STATE["counts"]["policy_calls"] = idx + 1
        it = int(getattr(self, "it", -1))
        before_arrays = None
        before_policy_shape = None
        if idx == 0:
            if it != 500:
                fatal("unexpected_first_policy_iter", f"first policy update at runner it {it}, expected 500 (wm_only_iters=500)")
            if int(self.cfg.get("wm_only_iters", -1)) != 500 or float(self.cfg.get("pi_batch", -1)) != float(PI_BATCH):
                fatal("unexpected_policy_config", "first policy update config mismatch")
            before_arrays = _clone_stats_arrays()
            snap_ac = _snapshot_params(self.ac)
            snap_cr = _snapshot_params(self.critic)
        out = orig_pi(self, *a, **k)
        if isinstance(out, (tuple, list)):
            tensors = []
            for v in out[:5]:
                if torch.is_tensor(v):
                    tensors.append(v)
            if len(out) >= 6 and isinstance(out[5], dict):
                tensors.extend([v for v in out[5].values() if torch.is_tensor(v)])
            if tensors:
                _require(
                    torch.stack([torch.isfinite(v.detach().double()).all() for v in tensors]).all(),
                    "nonfinite_policy_output",
                    "non-finite value in policy_update output",
                )
        S = _init_stats(self.device)
        if isinstance(out, (tuple, list)) and len(out) >= 5:
            names = ("policy_loss_sum", "value_loss_sum", "imag_r_sum", "grad_norm_sum", "surv_sum")
            for key, v in zip(names, out[:5]):
                if torch.is_tensor(v):
                    S[key] = S[key] + v.detach().double().mean()
            S["policy_count"] = S["policy_count"] + 1.0
        if idx == 0:
            try:
                ac_summary = _delta_and_grad_summary(snap_ac, self.ac)
                cr_summary = _delta_and_grad_summary(snap_cr, self.critic)
                out_scalars = {}
                if isinstance(out, (tuple, list)) and len(out) >= 5:
                    out_scalars = _flatten_scalars(out[:5])
                    if len(out) >= 6 and isinstance(out[5], dict):
                        for kk, vv in out[5].items():
                            val = _to_float(vv)
                            if val is not None:
                                out_scalars[f"term.{kk}"] = val
                returned_finite = None if not out_scalars else all(math.isfinite(v) for v in out_scalars.values())
                if not ac_summary["delta_all_finite"] or not cr_summary["delta_all_finite"] or ac_summary["changed_numel"] == 0 or cr_summary["changed_numel"] == 0 or returned_finite is not True:
                    fatal("first_policy_update_bad", "first policy/critic update not finite or no weight change")
                after = _clone_stats_arrays()
                d_imag = [int(round(float(x))) for x in (after["imag_starts_by_frame"] - before_arrays["imag_starts_by_frame"]).cpu().tolist()]
                d_clip = [int(round(float(x))) for x in (after["imag_clip"] - before_arrays["imag_clip"]).cpu().tolist()]
                n_starts = int(sum(d_imag))
                if n_starts != PI_BATCH:
                    fatal("first_policy_starts_count", f"first policy update sampled {n_starts} starts, expected {PI_BATCH}")
                if any(v for i, v in enumerate(d_clip) if i != CLIP_ID):
                    fatal("first_policy_starts_ids", "first policy update sampled a clip id other than 831")
                rec = {
                    "tag": TAG,
                    "pid": os.getpid(),
                    "ts": time.time(),
                    "runner_it_0based": it,
                    "log_it": it + 1,
                    "update_call_index": 0,
                    "actor_critic_delta": ac_summary,
                    "critic_delta": cr_summary,
                    "returned_values": out_scalars,
                    "returned_all_finite": returned_finite,
                    "imagination_starts": {
                        "count": n_starts,
                        "clip_ids": {"831": int(d_clip[CLIP_ID]), "other": int(sum(d_clip) - d_clip[CLIP_ID])},
                        "starts_by_frame_exact": d_imag,
                        "starts_by_bucket": _bucket_sums(d_imag),
                    },
                    "updates_at_first_policy": {
                        "wm_update_calls": STATE["counts"]["wm_calls"],
                        "wm_updates_ok": STATE["counts"]["wm_ok"],
                        "wm_updates_skipped": STATE["counts"]["wm_skipped"],
                        "collect_calls": STATE["counts"]["collect_calls"],
                        "collect_steps": STATE["counts"]["collect_steps"],
                        "env_transitions_total": STATE["counts"]["collect_steps"] * N_ENVS,
                    },
                    "wall_since_process_start_s": time.time() - STATE["start_epoch"],
                    "wall_since_setup_end_s": time.time() - STATE["setup_end_epoch"],
                    "note": "first policy+critic update after wm_only_iters=500 (runner it 500, log_it 501); deltas before->after this update; one synchronous read at milestone",
                }
                STATE["first_policy"] = rec
                _atomic_json("first_policy_update.json", rec)
                _flush_stats(self, "first_policy_update", log_it=501, write_csv=False)
                print(
                    f"[A831] first_policy_update log_it={rec['log_it']} ac_changed={ac_summary['changed_numel']} "
                    f"critic_changed={cr_summary['changed_numel']} starts={n_starts} clip831={d_clip[CLIP_ID]} "
                    f"returned_finite={returned_finite}",
                    flush=True,
                )
            except HookError:
                raise
            except Exception as exc:  # noqa: BLE001
                fatal("first_policy_record_failed", f"{type(exc).__name__}: {exc}")
        return out

    def _load_sidecar(self, path):
        STATE["in_resume_reload"] = True
        try:
            ret = orig_sidecar(self, path)
        finally:
            STATE["in_resume_reload"] = False
        bins = getattr(self, "reset_bins", None)
        if bins is not None:
            if not getattr(bins, "_a831_patched", False):
                fatal("resume_bins_not_patched", "resume with unpatched ReturnBins")
            bins._a831_recompute()
            bins.update_probabilities()
            rec = {
                "ts": time.time(),
                "pid": os.getpid(),
                "path": str(path),
                "restored": "locked recompute from loaded value/effort; no new effort accumulated",
            }
            STATE["resume_events"].append(rec)
            _append_jsonl("resume_events.jsonl", rec)
        return ret

    def save(self, path, infos=None):
        ret = orig_save(self, path, infos)
        p = Path(path)
        if p.name.startswith("model_"):
            side = p.with_name("acp_state_" + p.name[len("model_"):])
        else:
            side = None
        if side is None or not p.is_file() or not side.is_file() or p.stat().st_size <= 0 or side.stat().st_size <= 0:
            fatal("save_pair_missing", f"paired checkpoint missing for {path}")
        rec = {
            "ts": time.time(),
            "ts_iso": _now_iso(),
            "pid": os.getpid(),
            "it": int(getattr(self, "it", -1)),
            "model": str(p),
            "sidecar": str(side),
            "model_bytes": int(p.stat().st_size),
            "sidecar_bytes": int(side.stat().st_size),
            "wall_since_process_start_s": time.time() - STATE["start_epoch"],
            "wall_since_setup_end_s": (time.time() - STATE["setup_end_epoch"]) if STATE.get("setup_end_epoch") else None,
        }
        _register_checkpoint_event(rec)
        print(f"[A831] checkpoint saved it={rec['it']} model={p.name} sidecar={side.name} bytes={rec['model_bytes']}/{rec['sidecar_bytes']}", flush=True)
        return ret

    def learn(self, *a, **k):
        t0 = time.time()
        try:
            STATE["learn_t_start"] = time.time() - float(getattr(self, "wall_offset", 0.0) or 0.0)
        except Exception:
            STATE["learn_t_start"] = time.time()
        status, err = "completed", None
        budget_rec = None
        try:
            return orig_learn(self, *a, **k)
        except _A831BudgetStop as exc:
            status, err, _handled = _classify_learn_exception(exc)
            budget_rec = exc.record or STATE.get("budget_stop")
            return None
        except BaseException as exc:  # noqa: BLE001
            status, err, _handled = _classify_learn_exception(exc)
            raise
        finally:
            try:
                reason = "budget_stop" if status == "budget_stop" else "learn_end"
                _flush_stats(self, reason, log_it=int(getattr(self, "it", -1)), write_csv=True)
                summary = _write_summary_and_csv(self, reason)
                if budget_rec is not None:
                    STATE["budget_stop"] = budget_rec
                    summary["budget_stop"] = budget_rec
                    _atomic_json("summary.json", summary)
                _atomic_json(
                    "passive_final.json",
                    {
                        "tag": TAG,
                        "pid": os.getpid(),
                        "ts": time.time(),
                        "status": status,
                        "exit_kind": status,
                        "error": err,
                        "learn_wall_s": time.time() - t0,
                        "process_wall_s": time.time() - STATE["start_epoch"],
                        "final_it": int(getattr(self, "it", -1)),
                        "counts": dict(STATE["counts"]),
                        "checkpoints": STATE["checkpoints"],
                        "budget_stop": budget_rec or STATE.get("budget_stop"),
                        "checkpoint_it": (budget_rec or STATE.get("budget_stop") or {}).get("checkpoint_it"),
                        "checkpoint_model": (budget_rec or STATE.get("budget_stop") or {}).get("checkpoint_model"),
                        "checkpoint_sidecar": (budget_rec or STATE.get("budget_stop") or {}).get("checkpoint_sidecar"),
                        "first_wm_recorded": STATE.get("first_wm") is not None,
                        "first_policy_recorded": STATE.get("first_policy") is not None,
                        "summary_path": str(PASSIVE_DIR / "summary.json"),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[A831] final flush failed: {type(exc).__name__}: {exc}", flush=True)

    cls.setup_training = setup_training
    cls.collect = collect
    cls.wm_update = wm_update
    cls.sample_valid_starts = sample_valid_starts
    cls.policy_update = policy_update
    cls._load_sidecar = _load_sidecar
    cls.save = save
    cls.learn = learn
    cls._a831_patched = True
    STATE["patched"]["instinct_mj.rl.acp.runner"] = True


# ------------------------------------------------------------------- installer
_TARGETS = {
    "instinct_mj.motion_reference.motion_files.amass_motion": _patch_amass_motion,
    "instinct_mj.motion_reference.motion_files.terrain_motion": _patch_terrain_motion,
    "instinct_mj.tasks.acp.mdp.reset_bins": _patch_reset_bins,
    "instinct_mj.tasks.acp.mdp.legal_start": _patch_legal_start,
    "instinct_mj.rl.acp.buffer": _patch_buffer,
    "instinct_mj.rl.acp.runner": _patch_runner,
    "instinct_mj.terrains.trimesh.mesh_terrains": _patch_mesh_terrains,
}


class _A831HookFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._busy = set()

    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                try:
                    spec = finder.find_spec(fullname, path, target)
                except Exception:
                    spec = None
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return spec
            orig_loader = spec.loader
            patch = _TARGETS[fullname]

            class _WrappedLoader(importlib.abc.Loader):
                def create_module(self, spec_):
                    if hasattr(orig_loader, "create_module"):
                        return orig_loader.create_module(spec_)
                    return None

                def exec_module(self, module):
                    orig_loader.exec_module(module)
                    try:
                        patch(module)
                    except Exception as exc:  # noqa: BLE001
                        fatal(
                            "hook_patch_failed",
                            f"{fullname}: {type(exc).__name__}: {exc}",
                            exit_code=102,
                        )

            spec.loader = _WrappedLoader()
            return spec
        finally:
            self._busy.discard(fullname)


def install() -> None:
    if STATE["installed"]:
        return
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    STATE["install_epoch"] = time.time()
    sys.meta_path.insert(0, _A831HookFinder())
    STATE["installed"] = True
    _atomic_json(
        "hook_installed.json",
        {
            "tag": TAG,
            "pid": os.getpid(),
            "ts": time.time(),
            "hook_path": STATE["hook_path"],
            "hook_sha256": _sha256_file(Path(STATE["hook_path"])),
            "sitecustomize_sha256": _sha256_file(Path(STATE["hook_path"]).with_name("sitecustomize.py")),
            "python": sys.executable,
            "prefix": sys.prefix,
            "cwd": os.getcwd(),
            "passive_dir": str(PASSIVE_DIR),
            "counters_enabled": COUNTERS_ENABLED,
            "metadata_cache_enabled": METADATA_CACHE_ENABLED,
            "targets": sorted(_TARGETS),
            "clip_id": CLIP_ID,
            "clip_name": CLIP_NAME,
            "terrain_id": CLIP_TERRAIN_ID,
            "motion_count": MOTION_COUNT,
            "terrain_count": TERRAIN_COUNT,
            "bins": {"total": NUM_BINS, "active_index": ACTIVE_INDEX, "active_first": ACTIVE_FIRST, "active_size": ACTIVE_SIZE},
            "strict": "any patch/install error exits non-zero before collection",
        },
    )
    print(f"[A831] hook installed pid={os.getpid()} passive={PASSIVE_DIR} targets={len(_TARGETS)}", flush=True)
