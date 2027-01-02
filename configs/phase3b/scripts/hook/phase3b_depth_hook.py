"""Phase 3B depth isolated 8-clip sampling lock, RWIS start sampling and read-only instrumentation (worker B derivative).

Isolated Phase 3B derivative of ``artifacts/phase2b/scripts/hook/phase2b_depth_hook.py`` supporting the
Phase 3B I-R auxiliary head (``aux_height_weight`` 1.0 for ``D'42`` / ``D'43``; 0.0 for matched T1 control
checks).  All Phase 2B strict runtime checks are retained and extended (config allowlist, ``opt_wm``
membership, first-step deltas, resume checks, passive logging of ``wm/aux_height``).

Loaded through ``sitecustomize.py`` when ``P1B_PASSIVE_DIR`` is set in the main
training process (``instinct_mj.scripts.acp.train_on_dataset``) or when
``P1B_FORCE_HOOK=1`` is set for CPU tests.  No upstream file on disk is
modified: the target modules are patched in memory when imported.

Phase 2A: depth-camera variant ``Instinct-ACP-Depth-Track-G1-v1`` (pinned
InstinctMJ ``bfe11a7``), training seed 42 (``P2A_EXPECTED_SEED``).  The locked
motion set, 8-clip isolation, 31-bin ReturnBins active mask, RWIS
(``P1B_RWIS_ALPHA``), M2 ``train_wm_batch`` capture, lossless
``_patch_mesh_terrains`` YAML cache, safety guards and paired SIGINT/SIGTERM
checkpointing are inherited unchanged from the Phase 1B / 1C hook.  Added for
depth parity:
  * ``_verify_runtime_config`` / ``_verify_post_setup`` verify the pinned depth
    env/agent/camera config (depth_image ``(8, 20, 30)``, skip 5, delay (0, 1),
    range (0, 2.5), depth_noise=True, wm_amp=bf16, depth_recon_clean=True,
    latent_windows=512, latent_recon_images=512, EncoderActorCritic Conv2d
    encoder) and that every non-depth physics/reward/termination/event/command/
    curriculum/runner hyperparameter matches H0 exactly (only explicitly
    allowlisted depth/seed/path diffs are accepted);
  * ``wm_update`` passive logging records the depth metrics ``wm/latent``,
    ``wm/latent_k``, ``wm/recon`` into metrics_history.jsonl / summary.json and
    the first-update parameter/gradient deltas of ``depth_enc`` and
    ``latent_dec`` (as well as ``wm``).
"""

from __future__ import annotations

import hashlib
import importlib.abc
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MOTION_SET = ROOT / "artifacts/phase1b/motion_set_phase1b.json"
TASK = "Instinct-ACP-Depth-Track-G1-v1"
DEPTH_SHAPE = (20, 30)
DEPTH_CHANNELS = 8
DEPTH_SKIP = 5
DEPTH_MAX_DELAY = 1
DEPTH_HISTORY_BACK = 36  # (channels - 1) * skip + max_delay
DEPTH_RANGE = (0.0, 2.5)
DEPTH_NOISE_STAGES = (
    ("depth_contour_noise", "DepthContourNoiseCfg"),
    ("depth_artifact_noise", "DepthArtifactNoiseCfg"),
    ("stereo_noise", "RangeBasedGaussianNoiseCfg"),
    ("gaussian_blur_noise", "GaussianBlurNoiseCfg"),
    ("stereo_too_close_noise", "StereoTooCloseNoiseCfg"),
    ("normalize", "DepthNormalizationCfg"),
    ("crop_and_resize", "CropAndResizeCfg"),
)
DEFAULT_H0_PARAMS_DIR = (
    ROOT
    / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"
)
EXPECTED_METADATA_SHA256 = "8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d"
EXPECTED_H0_ENV_SHA256 = "816151e76f57345850721daf57b2ad2325590784745c2752fb94ecc0941b25f5"
EXPECTED_H0_AGENT_SHA256 = "89a6edf6a5c797051e23f09eace1341d7a9ff17f1acd5c3fb1000b9604515c76"

MOTION_COUNT = 863
TERRAIN_COUNT = 815
NUM_BINS = 7973
BIN_FRAMES = 50
WM_WINDOW = 8
MILESTONES = (500, 1000, 2000, 3000, 4000)
DEFAULT_FLUSH_INTERVAL = 50
DEFAULT_SKIP_STREAK_LIMIT = 50
MAX_SKIPPED_STREAK = DEFAULT_SKIP_STREAK_LIMIT


class HookError(RuntimeError):
    pass


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    try:
        return int(raw)
    except Exception as exc:  # noqa: BLE001
        raise HookError(f"invalid integer env {name}={raw!r}: {exc}")


def _load_motion_set(path: Path) -> dict:
    try:
        ms = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise HookError(f"cannot read motion set {path}: {exc}") from exc
    if ms.get("schema_version") != "phase1b_motion_set_locked_v2":
        raise HookError(f"unexpected motion set schema {ms.get('schema_version')!r}")
    ds = ms.get("dataset") or {}
    if ds.get("metadata_sha256") != EXPECTED_METADATA_SHA256:
        raise HookError(f"motion set metadata sha mismatch: {ds.get('metadata_sha256')!r}")
    if int(ds.get("total_clips", -1)) != MOTION_COUNT:
        raise HookError(f"motion set total_clips {ds.get('total_clips')} != {MOTION_COUNT}")
    if int(ds.get("total_terrains", -1)) != TERRAIN_COUNT:
        raise HookError(f"motion set total_terrains {ds.get('total_terrains')} != {TERRAIN_COUNT}")
    if int(ds.get("return_bins_v2_total", -1)) != NUM_BINS:
        raise HookError(f"motion set return_bins_v2_total {ds.get('return_bins_v2_total')} != {NUM_BINS}")
    train_ids = tuple(int(x) for x in ms.get("train_motion_ids", []))
    clips = list(ms.get("train_clips", []))
    if len(train_ids) != 8 or len(clips) != 8:
        raise HookError(f"expected 8 train clips, got ids={len(train_ids)} clips={len(clips)}")
    if tuple(int(c["motion_id"]) for c in clips) != train_ids:
        raise HookError("train_clips order differs from train_motion_ids")
    if len(set(train_ids)) != 8 or any(not (0 <= x < MOTION_COUNT) for x in train_ids):
        raise HookError(f"invalid train ids {train_ids}")
    active = [int(x) for x in ms.get("train_active_bin_indices", [])]
    if len(active) != 31 or len(set(active)) != 31 or int(ms.get("train_active_bin_count", -1)) != 31:
        raise HookError(f"expected 31 unique active bins, got {len(active)}/{len(set(active))}")
    unseen_ids = tuple(int(x) for x in ms.get("unseen_motion_ids", []))
    all_eval = tuple(int(x) for x in ms.get("all_eval_motion_ids", []))
    if len(unseen_ids) != 4 or len(set(unseen_ids)) != 4:
        raise HookError("expected 4 unseen eval clips")
    if len(all_eval) != 12 or set(all_eval) != set(train_ids) | set(unseen_ids):
        raise HookError("all_eval_motion_ids mismatch")
    rt, raw, valid_s, terr, names, files, bins_per_clip = [], [], [], [], [], [], []
    bin_owner = {}
    for ci, c in enumerate(clips):
        mid = int(c["motion_id"])
        rt_c = int(c["num_frames_runtime"])
        raw_c = int(c["num_frames_raw"])
        vs_c = int(c["valid_start_frames"])
        idx = [int(x) for x in c["bin_indices"]]
        first = [int(x) for x in c["bin_first"]]
        size = [int(x) for x in c["bin_size"]]
        if raw_c - 1 != rt_c or vs_c != rt_c - 1 or vs_c != sum(size) or len(idx) != int(c["bin_count"]):
            raise HookError(f"motion set clip {mid} frame/bin layout inconsistent")
        for b, f0, sz in zip(idx, first, size):
            if b in bin_owner:
                raise HookError(f"duplicate bin {b} in motion set")
            bin_owner[b] = (mid, ci, b, f0, sz)
        rt.append(rt_c)
        raw.append(raw_c)
        valid_s.append(vs_c)
        terr.append(int(c["terrain_id"]))
        names.append(str(c["motion_name"]))
        files.append(str(c["motion_file"]))
        bins_per_clip.append((idx, first, size, int(c["bin_count"])))
    if set(bin_owner) != set(active):
        raise HookError("train_active_bin_indices does not match per-clip bin lists")
    active_sorted = tuple(sorted(active))
    for mid, ci, b, f0, sz in bin_owner.values():
        # verify the bin belongs to its clip: contiguous bin offsets are not available
        # here without the full dataset; the runtime ReturnBins init checks clip ownership.
        if ci != train_ids.index(mid):
            raise HookError("bin owner index mismatch")
    return {
        "path": str(Path(path).resolve()),
        "train_ids": train_ids,
        "train_index": {mid: i for i, mid in enumerate(train_ids)},
        "rt": tuple(rt),
        "raw": tuple(raw),
        "valid_starts": tuple(valid_s),
        "terrain": tuple(terr),
        "names": tuple(names),
        "files": tuple(files),
        "bins_per_clip": tuple(bins_per_clip),
        "active_bin_ids": tuple(active),
        "active_bin_ids_sorted": active_sorted,
        "bin_owner": bin_owner,  # bin id -> (motion_id, clip_idx, bin_id, first, size)
        "unseen_ids": unseen_ids,
        "all_eval_ids": all_eval,
        "max_local_frames": max(rt),  # local frames 0 .. rt-1 inclusive
        "raw_json": ms,
    }


try:
    MOTION_SET_PATH = Path(os.environ.get("P1B_MOTION_SET", str(DEFAULT_MOTION_SET)))
    MS = _load_motion_set(MOTION_SET_PATH)
except Exception as _exc:  # noqa: BLE001
    raise HookError(f"phase1b_hook motion set load failed: {type(_exc).__name__}: {_exc}") from _exc

TRAIN_IDS = MS["train_ids"]
TRAIN_INDEX = MS["train_index"]
TRAIN_RT = MS["rt"]
TRAIN_RAW = MS["raw"]
TRAIN_VALID_STARTS = MS["valid_starts"]
TRAIN_TERRAIN = MS["terrain"]
TRAIN_NAMES = MS["names"]
TRAIN_FILES = MS["files"]
TRAIN_BIN_LISTS = MS["bins_per_clip"]
ACTIVE_BIN_IDS = MS["active_bin_ids"]
ACTIVE_BIN_IDS_SORTED = MS["active_bin_ids_sorted"]
ACTIVE_BIN_COUNT = 31
MAX_LOCAL_FRAMES = MS["max_local_frames"]
MAX_LOCAL = MAX_LOCAL_FRAMES  # frame indices 0 .. MAX_LOCAL-1
TRAIN_ID_SET = frozenset(TRAIN_IDS)

_PASSIVE = os.environ.get("P1B_PASSIVE_DIR")
if not _PASSIVE:
    raise HookError("phase1b_hook imported without P1B_PASSIVE_DIR")
PASSIVE_DIR = Path(_PASSIVE).resolve()
TAG = os.environ.get("P1B_TAG", "P1B")
COUNTERS_ENABLED = os.environ.get("P1B_COUNTERS", "1") != "0"
FLUSH_INTERVAL = _env_int("P1B_FLUSH_INTERVAL", DEFAULT_FLUSH_INTERVAL)
SKIP_STREAK_LIMIT = _env_int("P1B_SKIP_STREAK_LIMIT", DEFAULT_SKIP_STREAK_LIMIT)
H0_PARAMS_DIR = Path(os.environ.get("P1B_H0_PARAMS_DIR", str(DEFAULT_H0_PARAMS_DIR)))
EXPECTED_ENVS = _env_int("P1B_EXPECTED_ENVS", 2048)
EXPECTED_WM_BATCH = _env_int("P2A_EXPECTED_WM_BATCH", 2048)
EXPECTED_WM_BATCHES = _env_int("P2A_EXPECTED_WM_BATCHES", 10)
EXPECTED_PI_BATCH = _env_int("P2A_EXPECTED_PI_BATCH", 2048)
EXPECTED_CUDA_GRAPH_POLICY = bool(_env_int("P2A_EXPECTED_CUDA_GRAPH_POLICY", 1))
EXPECTED_WM_ONLY_ITERS = _env_int("P1B_EXPECTED_WM_ONLY_ITERS", 500)
EXPECTED_SAVE_INTERVAL = _env_int("P1B_EXPECTED_SAVE_INTERVAL", 1000)
EXPECTED_LOG_INTERVAL = _env_int("P1B_EXPECTED_LOG_INTERVAL", 10)
EXPECTED_SEED = int(os.environ.get("P2A_EXPECTED_SEED", "43"))
_EXPECTED_MAX_RAW = os.environ.get("P1B_EXPECTED_MAX_ITERS")
EXPECTED_MAX_ITERS = int(_EXPECTED_MAX_RAW) if _EXPECTED_MAX_RAW not in (None, "") else None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    try:
        return float(raw)
    except Exception as exc:  # noqa: BLE001
        raise HookError(f"invalid float env {name}={raw!r}: {exc}") from exc


EXPECTED_AUX_HEIGHT_WEIGHT = _env_float("P3B_EXPECTED_AUX_HEIGHT_WEIGHT", 1.0)
if not math.isfinite(EXPECTED_AUX_HEIGHT_WEIGHT) or EXPECTED_AUX_HEIGHT_WEIGHT not in (0.0, 1.0):
    raise HookError(f"P3B_EXPECTED_AUX_HEIGHT_WEIGHT must be finite and in {{0.0, 1.0}}, got {EXPECTED_AUX_HEIGHT_WEIGHT!r}")

# D #10: locked hook profiles -- expectations are verified against independently locked constants
# (never trusted from env alone).  Formal/smoke train the matched-1024 depth task; probe is the
# isolated 128-env hook-enabled smoke probe profile (8-clip isolation, RWIS 0.5, reset enforcement).
HOOK_PROFILE = os.environ.get("P3B_HOOK_PROFILE", "formal").strip().lower()
if HOOK_PROFILE not in ("formal", "smoke", "probe"):
    raise HookError(f"P3B_HOOK_PROFILE must be formal|smoke|probe, got {HOOK_PROFILE!r}")
HOOK_PROFILE_LOCKS = {
    "formal": {
        "envs": 1024, "wm_batch": 1024, "wm_batches": 10, "pi_batch": 1024,
        "wm_only_iters": 500, "save_interval": 1000, "log_interval": 10,
        "cuda_graph_policy": True, "seeds": (42, 43), "max_iters": (2000, 4000),
        "aux_weights": (1.0,), "compile": True, "compile_policy": True, "cuda_graph_wm": (True,),
    },
    "smoke": {
        "envs": 1024, "wm_batch": 1024, "wm_batches": 10, "pi_batch": 1024,
        "wm_only_iters": 500, "save_interval": 1000, "log_interval": 10,
        "cuda_graph_policy": True, "seeds": (42, 43), "max_iters": (15, 16),
        "aux_weights": (0.0, 1.0), "compile": True, "compile_policy": True, "cuda_graph_wm": (True,),
    },
    "probe": {
        "envs": 128, "wm_batch": 128, "wm_batches": 10, "pi_batch": 128,
        "wm_only_iters": 500, "save_interval": 1000, "log_interval": 10,
        "cuda_graph_policy": False, "seeds": (42,), "max_iters": (15,),
        "aux_weights": (1.0,), "compile": False, "compile_policy": False, "cuda_graph_wm": (True, False),
    },
}
AUX_HEAD_TENSOR_COUNT = 4
AUX_HEAD_PARAM_COUNT = 16447
AUX_HEAD_KEYS = ("0.weight", "0.bias", "2.weight", "2.bias")
AUX_HEAD_SHAPES = {"0.weight": (128, 64), "0.bias": (128,), "2.weight": (63, 128), "2.bias": (63,)}

_LOCK = threading.RLock()
STATE = {
    "tag": TAG,
    "pid": os.getpid(),
    "start_epoch": time.time(),
    "install_epoch": None,
    "installed": False,
    "hook_path": str(Path(__file__).resolve()),
    "patched": {},
    "counts": {
        "collect_calls": 0,
        "collect_steps": 0,
        "collect_env_transitions": 0,
        "resets_total": 0,
        "selection_calls": 0,
        "selection_envs": 0,
        "wm_calls": 0,
        "wm_ok": 0,
        "wm_skipped": 0,
        "wm_full_finite_checks": 0,
        "policy_calls": 0,
        "policy_starts": 0,
        "save_events": 0,
        "window_calls": 0,
        "window_steps_total": 0,
        "window_windows_total": 0,
        "rwis_fallback": 0,
        "m2_batches": 0,
        "m2_windows": 0,
        "prebins_envs": 0,
        "prebins_moved": 0,
    },
    "rwis": {"calls": 0, "rwis_draws": 0, "unif_draws": 0, "fallback_count": 0},
    "stats": {},
    "metadata_check": None,
    "layout": None,
    "bins_init": None,
    "clip_info": None,
    "config_check": None,
    "setup_started": False,
    "setup_done": False,
    "setup_start_epoch": None,
    "setup_end_epoch": None,
    "warmup_start_epoch": None,
    "warmup_end_epoch": None,
    "warmup_done": False,
    "pre_sampling_snapshot": None,
    "prev_snapshot": None,
    "flush_count": 0,
    "learn_t_start": None,
    "learn_wall_start_epoch": None,
    "first_wm": None,
    "first_policy": None,
    "wm_snapshot": None,
    "skipped_streak": 0,
    "last_skip_it": None,
    "checkpoints": [],
    "saved_its": set(),
    "resume_events": [],
    "legal_static": [],
    "pre_bins": {"envs": 0, "moved": 0, "calls": 0, "by_clip": {}, "frames_by_clip": {}},
    "interrupt_requested": None,
    "interrupt_rec": None,
    "pending_wm_batch": None,
    "m2_path": None,
    "wm_fallback_used": False,
    "ac_actor_end_unchanged": None,
    "graph_stats": None,
}


# --------------------------------------------------------------------------- io
def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _atomic_json(name: str, obj) -> None:
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    path = PASSIVE_DIR / name
    tmp = PASSIVE_DIR / (name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default, allow_nan=False)
    os.replace(tmp, path)


def _append_jsonl(name: str, obj) -> None:
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PASSIVE_DIR / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=_json_default, allow_nan=False) + "\n")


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
        "tag": TAG,
        "code": code,
        "message": message,
        "details": details or {},
    }
    try:
        _append_jsonl("alerts.jsonl", rec)
        _atomic_json("ALERT.json", rec)
    except Exception:
        pass
    print(f"[P2A] FATAL {code}: {message}", flush=True)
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
        torch._assert_async(cond, f"[P2A:{code}] {message}")
    except Exception as exc:  # noqa: BLE001
        fatal(code, f"{message} (assert launch failed: {type(exc).__name__}: {exc})")


# ------------------------------------------------------------------ dev caches
_DEV_CACHE: dict[str, dict] = {}


def _dev_tensors(device) -> dict:
    import torch

    dev = torch.device(device)
    key = str(dev)
    with _LOCK:
        t = _DEV_CACHE.get(key)
        if t is None:
            t = {
                "train_mask": torch.zeros(MOTION_COUNT, dtype=torch.bool, device=dev),
                "clip_to_idx": torch.full((MOTION_COUNT,), -1, dtype=torch.long, device=dev),
                "train_ids": torch.tensor(TRAIN_IDS, dtype=torch.long, device=dev),
                "rt": torch.tensor(TRAIN_RT, dtype=torch.long, device=dev),
                "bin_to_local": torch.full((NUM_BINS,), -1, dtype=torch.long, device=dev),
            }
            t["train_mask"][t["train_ids"]] = True
            t["clip_to_idx"][t["train_ids"]] = torch.arange(len(TRAIN_IDS), dtype=torch.long, device=dev)
            t["bin_to_local"][torch.tensor(ACTIVE_BIN_IDS_SORTED, dtype=torch.long, device=dev)] = torch.arange(
                ACTIVE_BIN_COUNT, dtype=torch.long, device=dev
            )
            _DEV_CACHE[key] = t
    return t


def _weights_8clip_uniform(w) -> bool:
    import torch

    if w is None or w.numel() != MOTION_COUNT:
        return False
    wc = w.detach().cpu().to(torch.float64)
    tr = torch.tensor(TRAIN_IDS, dtype=torch.long)
    trv = wc[tr]
    if not bool(((trv - 0.125).abs() == 0).all().item()):
        return False
    mask = torch.ones(MOTION_COUNT, dtype=torch.bool)
    mask[tr] = False
    return float(wc[mask].abs().sum().item()) == 0.0


def _weights_train_valid(w) -> bool:
    import torch

    if w is None or w.numel() != MOTION_COUNT:
        return False
    wc = w.detach().cpu().to(torch.float64)
    tr = torch.tensor(TRAIN_IDS, dtype=torch.long)
    mask = torch.ones(MOTION_COUNT, dtype=torch.bool)
    mask[tr] = False
    trv = wc[tr]
    out = wc[mask]
    return bool(
        bool(torch.isfinite(wc).all().item())
        and float(out.abs().sum().item()) == 0.0
        and abs(float(trv.sum().item()) - 1.0) < 1e-5
        and bool((trv > 0).all().item())
    )


# ---------------------------------------------------------------------- stats
_ARRAY_SPECS = {
    "transitions_by_clip_frame": (len(TRAIN_IDS), MAX_LOCAL),
    "resets_by_clip_frame": (len(TRAIN_IDS), MAX_LOCAL),
    "terminations_by_clip_frame": (len(TRAIN_IDS), MAX_LOCAL),
    "windows_by_clip_frame": (len(TRAIN_IDS), MAX_LOCAL),
    "imag_starts_by_clip_frame": (len(TRAIN_IDS), MAX_LOCAL),
    "resets_by_bin": (ACTIVE_BIN_COUNT,),
    "transitions_by_bin": (ACTIVE_BIN_COUNT,),
    "windows_by_bin": (ACTIVE_BIN_COUNT,),
    "imag_starts_by_bin": (ACTIVE_BIN_COUNT,),
    "rwis_starts_by_bin": (ACTIVE_BIN_COUNT,),
    "unif_starts_by_bin": (ACTIVE_BIN_COUNT,),
    "imag_bin0_by_clip": (len(TRAIN_IDS),),
    "m2_e8_sum_by_bin": (ACTIVE_BIN_COUNT,),
    "m2_e8_sq_by_bin": (ACTIVE_BIN_COUNT,),
    "m2_n_by_bin": (ACTIVE_BIN_COUNT,),
    "i_m2_e8_sum_by_bin": (ACTIVE_BIN_COUNT,),
    "i_m2_e8_sq_by_bin": (ACTIVE_BIN_COUNT,),
    "i_m2_n_by_bin": (ACTIVE_BIN_COUNT,),
    "per_clip_done": (len(TRAIN_IDS),),
    "per_clip_terminated": (len(TRAIN_IDS),),
    "per_clip_clip_end": (len(TRAIN_IDS),),
    "selection_clip": (MOTION_COUNT,),
    "collect_clip": (MOTION_COUNT,),
    "reset_clip": (MOTION_COUNT,),
    "window_clip": (MOTION_COUNT,),
    "imag_clip": (MOTION_COUNT,),
    "ep_len_bins": (16,),  # 16 log-spaced-ish length buckets (diagnostic)
}
_INTERVAL_ARRAY_KEYS = (
    "i_m2_e8_sum_by_bin",
    "i_m2_e8_sq_by_bin",
    "i_m2_n_by_bin",
    "rwis_starts_by_bin",
    "unif_starts_by_bin",
)
_SCALAR_KEYS = (
    "wm_loss_sum",
    "wm_e8_sum",
    "wm_bce_sum",
    "wm_err_count",
    "i_wm_loss_sum",
    "i_wm_e8_sum",
    "i_wm_bce_sum",
    "i_wm_err_count",
    "policy_loss_sum",
    "value_loss_sum",
    "imag_r_sum",
    "grad_norm_sum",
    "surv_sum",
    "policy_count",
    "i_policy_loss_sum",
    "i_value_loss_sum",
    "i_imag_r_sum",
    "i_grad_norm_sum",
    "i_surv_sum",
    "i_policy_count",
    "ep_len_sum",
    "ep_len_count",
    "i_ep_len_sum",
    "i_ep_len_count",
    "done_sum",
    "term_sum",
    "i_done_sum",
    "i_term_sum",
    "wm_latent_sum",
    "wm_latent_k_sum",
    "wm_recon_sum",
    "wm_aux_height_sum",
    "i_wm_latent_sum",
    "i_wm_latent_k_sum",
    "i_wm_recon_sum",
    "i_wm_aux_height_sum",
)


def _init_stats(device) -> dict:
    import torch

    dev = torch.device(device)
    S = STATE["stats"]
    if S:
        if S.get("device") != str(dev):
            fatal("stats_device_changed", f"stats device {S.get('device')} -> {dev}")
        return S
    S["device"] = str(dev)
    for k, shp in _ARRAY_SPECS.items():
        S[k] = torch.zeros(shp, dtype=torch.float64, device=dev)
    for k in _SCALAR_KEYS:
        S[k] = torch.zeros((), dtype=torch.float64, device=dev)
    STATE["stats"] = S
    return S


def _snapshot_stats() -> dict:
    import torch

    S = STATE["stats"]
    if not S or "device" not in S:
        return {}
    out = {"arrays": {}, "scalars": {}}
    for k in _ARRAY_SPECS:
        vals = S[k].detach().cpu().tolist()
        if not _all_finite(vals):
            fatal("nonfinite_stats", f"non-finite stats array {k}")
        out["arrays"][k] = vals
    for k in _SCALAR_KEYS:
        v = float(S[k].detach().cpu().item())
        if not math.isfinite(v):
            fatal("nonfinite_stats", f"non-finite stats scalar {k}")
        out["scalars"][k] = v
    return out


def _all_finite(obj) -> bool:
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(x) for x in obj)
    return math.isfinite(float(obj))


def _clone_arrays() -> dict:
    S = STATE["stats"]
    if not S or "device" not in S:
        return {}
    return {k: S[k].detach().clone() for k in _ARRAY_SPECS}


def _diff_arrays(before: dict, after_list: dict) -> dict:
    import torch

    out = {}
    for k in _ARRAY_SPECS:
        b = before.get(k)
        a = after_list[k]
        if b is None or b.numel() == 0:
            out[k] = a
            continue
        if len(a) == 1 and bool(torch.is_tensor(b)):
            # b kept on device: bring to cpu
            try:
                bl = b.detach().cpu().tolist()
            except Exception:  # noqa: BLE001
                bl = b
        else:
            bl = b
        out[k] = _sub_nested(a, bl)
    return out


def _sub_nested(a, b):
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [_sub_nested(x, y) for x, y in zip(a, b)]
    return float(a) - float(b)


def _zero_interval_counters() -> None:
    S = STATE["stats"]
    if not S or "device" not in S:
        return
    for k in _INTERVAL_ARRAY_KEYS:
        S[k].zero_()
    for k in _SCALAR_KEYS:
        if k.startswith("i_"):
            S[k].zero_()


def _snapshot_params(module):
    return [(n, p.detach().clone()) for n, p in module.named_parameters()]


def _tensors_struct_equal(a, b) -> bool:
    """Recursive exact equality over nested dicts/lists/tensors/scalars (bool/int/float)."""
    import torch

    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            return False
        if tuple(a.shape) != tuple(b.shape):
            return False
        if a.is_floating_point() or b.is_floating_point():
            if not (a.is_floating_point() and b.is_floating_point()):
                return False
            return bool(torch.equal(a.detach().cpu().float(), b.detach().cpu().float()))
        return bool(torch.equal(a.detach().cpu(), b.detach().cpu()))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_tensors_struct_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_tensors_struct_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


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
    except Exception:  # noqa: BLE001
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


# ------------------------------------------------------------------ buffer/motion patches
def _get_buffer_from_env(env):
    mr = env.scene["motion_reference"]
    bufs = mr.motion_buffers
    if len(bufs) != 1:
        fatal("unexpected_motion_buffers", f"expected one motion buffer, got {list(bufs)}")
    return next(iter(bufs.values()))


def _patch_amass_motion(mod) -> None:
    cls = getattr(mod, "AmassMotion", None)
    if cls is None or not hasattr(cls, "_sample_assigned_env_motion_selection"):
        raise HookError("AmassMotion._sample_assigned_env_motion_selection missing")
    if cls.__dict__.get("_p1b_patched", False):
        return
    orig = cls._sample_assigned_env_motion_selection

    def wrapped(self, assigned_ids):
        orig(self, assigned_ids)
        if len(assigned_ids) == 0:
            return
        try:
            sel = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        except Exception as exc:  # noqa: BLE001
            raise HookError(f"cannot read sampled motion selection: {exc}") from exc
        dt = _dev_tensors(sel.device)
        _require(dt["train_mask"][sel.clamp(0, MOTION_COUNT - 1)].all(), "other_clip_sampled",
                 "_sample_assigned_env_motion_selection drew a clip id outside the 8 train clips")
        if COUNTERS_ENABLED:
            import torch

            S = _init_stats(sel.device)
            ones = torch.ones((len(assigned_ids),), dtype=torch.float64, device=sel.device)
            S["selection_clip"].index_add_(0, sel.clamp(0, MOTION_COUNT - 1), ones)
            with _LOCK:
                STATE["counts"]["selection_calls"] += 1
                STATE["counts"]["selection_envs"] += int(len(assigned_ids))

    cls._sample_assigned_env_motion_selection = wrapped
    cls._p1b_patched = True
    STATE["patched"]["instinct_mj.motion_reference.motion_files.amass_motion"] = True


def _patch_mesh_terrains(mod) -> None:
    """Verified lossless YAML cache for metadata.yaml (same pattern as the Phase 1 H0 hook).

    Upstream ``motion_matched_terrain`` re-reads the 227 KB ``metadata.yaml`` for each of the 815 terrain rows
    (~0.5 s x 815 = ~7 min of pure parsing per env construction).  Cache the parsed dict keyed by
    (path, size, mtime_ns); the first load is verified by a second independent parse of the raw bytes and by
    the locked metadata sha256; every caller gets a deepcopy (callers never share mutable state).  Purely
    passive: the returned structure is byte-for-byte the same YAML content.
    """
    import copy as _copy

    if getattr(mod, "_p1b_patched", False):
        return
    real_yaml = getattr(mod, "yaml", None)
    if real_yaml is None:
        raise HookError("mesh_terrains.yaml missing")
    cache: dict = {}
    stats = {"first_load": None, "hits": 0, "misses": 0, "lossless_verified": None}

    def _canon(o):
        return json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)

    class _YamlCacheProxy:
        def __getattr__(self, name):
            return getattr(real_yaml, name)

        def safe_load(self, stream):
            name = getattr(stream, "name", None)
            if not (isinstance(name, str) and os.path.basename(name) == "metadata.yaml"):
                return real_yaml.safe_load(stream)
            path = os.path.abspath(name)
            st = os.stat(path)
            key = (path, int(st.st_size), int(st.st_mtime_ns))
            if key not in cache:
                try:
                    stream.seek(0)
                except Exception:  # noqa: BLE001
                    pass
                first = real_yaml.safe_load(stream)
                raw = Path(path).read_bytes()
                raw_sha = hashlib.sha256(raw).hexdigest()
                if raw_sha != EXPECTED_METADATA_SHA256:
                    fatal("metadata_cache_sha_mismatch", f"metadata.yaml sha256 {raw_sha} != {EXPECTED_METADATA_SHA256}")
                second = real_yaml.safe_load(raw)
                h1, h2 = hashlib.sha256(_canon(first).encode()).hexdigest(), hashlib.sha256(_canon(second).encode()).hexdigest()
                if h1 != h2:
                    fatal("metadata_cache_lossless_failed", f"metadata.yaml double parse differs at {path}")
                cache[key] = first
                with _LOCK:
                    stats["first_load"] = {"path": path, "size_bytes": len(raw), "raw_sha256": raw_sha,
                                           "canonical_sha256": h1, "lossless_verified": True, "ts": time.time()}
                    stats["misses"] = int(stats["misses"]) + 1
                    stats["lossless_verified"] = True
                    STATE["metadata_cache"] = stats
                _atomic_json("metadata_cache_verification.json", stats)
                print(f"[P2A] metadata yaml cache first_load path={path} sha256={raw_sha[:12]} lossless=True", flush=True)
                return _copy.deepcopy(first)
            with _LOCK:
                stats["hits"] = int(stats["hits"]) + 1
                STATE["metadata_cache"] = stats
            return _copy.deepcopy(cache[key])

    mod.yaml = _YamlCacheProxy()
    mod._p1b_patched = True
    STATE["patched"]["instinct_mj.terrains.trimesh.mesh_terrains"] = True


def _patch_terrain_motion(mod) -> None:
    cls = getattr(mod, "TerrainMotion", None)
    if cls is None:
        raise HookError("TerrainMotion missing")
    for name in ("_refresh_motion_file_list", "enable_trajectories", "_safe_motion_resampling", "_sample_assigned_env_origins"):
        if not hasattr(cls, name):
            raise HookError(f"TerrainMotion.{name} missing")
    if cls.__dict__.get("_p1b_patched", False):
        return
    orig_refresh = cls._refresh_motion_file_list
    orig_enable = cls.enable_trajectories
    orig_safe = cls._safe_motion_resampling
    orig_origins = cls._sample_assigned_env_origins

    def refresh(self):
        cfg = getattr(self, "cfg", None)
        meta_path = getattr(cfg, "metadata_yaml", None)
        if not meta_path:
            raise HookError("TerrainMotion cfg.metadata_yaml missing")
        raw = Path(meta_path).read_bytes()
        meta_sha = hashlib.sha256(raw).hexdigest()
        if meta_sha != EXPECTED_METADATA_SHA256:
            fatal("metadata_sha_mismatch", f"metadata.yaml sha256 {meta_sha} != {EXPECTED_METADATA_SHA256}")
        orig_refresh(self)
        files = getattr(self, "_all_motion_files", [])
        weights = getattr(self, "_motion_weights", None)
        terrids = getattr(self, "_all_motion_terrain_ids", None)
        ydata = getattr(self, "yaml_data", {}) or {}
        if len(files) != MOTION_COUNT:
            fatal("metadata_layout", f"runtime reference table files {len(files)} != {MOTION_COUNT}")
        if weights is None or weights.numel() != MOTION_COUNT:
            fatal("metadata_layout", f"runtime motion weights {None if weights is None else weights.numel()} != {MOTION_COUNT}")
        if len(ydata.get("motion_files", [])) != MOTION_COUNT:
            fatal("metadata_layout", f"metadata motion_files {len(ydata.get('motion_files', []))} != {MOTION_COUNT}")
        if len(ydata.get("terrains", [])) != TERRAIN_COUNT:
            fatal("metadata_layout", f"metadata terrains {len(ydata.get('terrains', []))} != {TERRAIN_COUNT}")
        if terrids is None or terrids.numel() != MOTION_COUNT:
            fatal("metadata_layout", "runtime motion terrain id table missing or wrong length")
        fps = getattr(getattr(self, "_all_motion_sequences", None), "framerate", None)
        et = ydata.get("motion_files", [])
        for ci, mid in enumerate(TRAIN_IDS):
            ent = et[mid]
            exp_file = TRAIN_FILES[ci]
            got_file = str(ent.get("motion_file", ""))
            if os.path.normpath(got_file) != os.path.normpath(exp_file):
                fatal("train_clip_file_mismatch", f"clip {mid} metadata motion_file {got_file!r} != {exp_file!r}")
            if os.path.basename(files[mid]) != os.path.basename(exp_file):
                fatal("train_clip_file_mismatch", f"clip {mid} runtime file {files[mid]!r} != {exp_file!r}")
            if os.path.splitext(os.path.basename(files[mid]))[0] != TRAIN_NAMES[ci]:
                fatal("train_clip_name_mismatch", f"clip {mid} stem {os.path.basename(files[mid])!r} != {TRAIN_NAMES[ci]!r}")
            if int(ent.get("terrain_id", -1)) != TRAIN_TERRAIN[ci] or int(terrids[mid].item()) != TRAIN_TERRAIN[ci]:
                fatal("train_clip_terrain_mismatch", f"clip {mid} terrain id metadata={ent.get('terrain_id')} runtime={int(terrids[mid].item())} != {TRAIN_TERRAIN[ci]}")
        # weight lock: uniform 1/8 over the 8 train clips, exact 0 elsewhere
        import torch

        dt = _dev_tensors(weights.device)
        w = torch.zeros_like(weights)
        w[dt["train_ids"]] = 1.0 / len(TRAIN_IDS)
        self._motion_weights = w
        if not _weights_8clip_uniform(self._motion_weights):
            fatal("motion_weights_lock", "motion weights are not uniform 1/8 on the 8 train clips after refresh")
        STATE["metadata_check"] = {
            "path": str(meta_path),
            "raw_sha256": meta_sha,
            "size_bytes": len(raw),
            "motion_files": len(files),
            "terrains": len(ydata.get("terrains", [])),
            "train_clips": {str(mid): {"file": os.path.basename(files[mid]), "terrain_id": int(terrids[mid].item()), "name": TRAIN_NAMES[i]}
                            for i, mid in enumerate(TRAIN_IDS)},
            "weights": {"train_clip_ids": list(TRAIN_IDS), "train_weight_each": 1.0 / len(TRAIN_IDS), "outside_sum": 0.0},
            "ts": time.time(),
        }
        STATE["layout"] = {
            "motion_files": len(files),
            "terrains_in_metadata": len(ydata.get("terrains", [])),
            "train_clip_ids": list(TRAIN_IDS),
            "per_frame_rate": None if fps is None else float(fps[0].item()),
        }
        _atomic_json("metadata_check.json", {"metadata": STATE["metadata_check"], "layout": STATE["layout"]})

    def enable_trajectories(self, traj_ids=None):
        if traj_ids is not None:
            fatal("enable_trajectories_rank", "enable_trajectories(traj_ids) would crop the 863-entry reference table")
        orig_enable(self, None)
        if len(self._all_motion_files) != MOTION_COUNT or self._motion_weights.numel() != MOTION_COUNT:
            fatal("reference_table_changed", "reference table changed after enable_trajectories()")
        if not _weights_8clip_uniform(self._motion_weights):
            fatal("weights_changed_after_enable", "weights are not uniform 1/8 on the 8 train clips after enable_trajectories()")

    def safe_resampling(self, assigned_ids):
        sel_pre = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        dt = _dev_tensors(sel_pre.device)
        _require(dt["train_mask"][sel_pre.clamp(0, MOTION_COUNT - 1)].all(), "other_clip_safe_resample_in",
                 "_safe_motion_resampling received a clip outside the 8 train clips")
        orig_safe(self, assigned_ids)
        sel = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        _require(dt["train_mask"][sel.clamp(0, MOTION_COUNT - 1)].all(), "other_clip_safe_resample",
                 "clip selection after _safe_motion_resampling is outside the 8 train clips")

    def origins(self, assigned_ids):
        sel = self._assigned_env_motion_selection[assigned_ids].to(self.buffer_device).long()
        if STATE.get("in_legal_measure", False):
            with _LOCK:
                STATE["legal_measure_origin_calls"] = int(STATE.get("legal_measure_origin_calls", 0)) + 1
        else:
            dt = _dev_tensors(sel.device)
            _require(dt["train_mask"][sel.clamp(0, MOTION_COUNT - 1)].all(), "other_clip_origins",
                     "_sample_assigned_env_origins received a clip outside the 8 train clips")
        return orig_origins(self, assigned_ids)

    cls._refresh_motion_file_list = refresh
    cls.enable_trajectories = enable_trajectories
    cls._safe_motion_resampling = safe_resampling
    cls._sample_assigned_env_origins = origins
    cls._p1b_patched = True
    STATE["patched"]["instinct_mj.motion_reference.motion_files.terrain_motion"] = True


# ------------------------------------------------------------------------- ReturnBins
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
    for name in ("_distribution", "_returns", "update_probabilities", "set_start_phase", "bin_of", "record"):
        if not hasattr(cls, name):
            raise HookError(f"ReturnBins.{name} missing")
    if cls.__dict__.get("_p1b_patched", False):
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
            fatal("bins_layout", f"bins={len(self.bin_clip)} clips={self.num_clips} != {NUM_BINS}/{MOTION_COUNT}")
        dt = _dev_tensors(dev)
        bin_clip = self.bin_clip.to(dev).long()
        active = torch.isin(bin_clip, torch.tensor(TRAIN_IDS, dtype=torch.long, device=dev))
        n_active = int(active.sum().item())
        if n_active != ACTIVE_BIN_COUNT:
            fatal("bins_active_count", f"train-clip active bins {n_active} != {ACTIVE_BIN_COUNT}")
        idx = active.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() != ACTIVE_BIN_COUNT or idx.tolist() != list(ACTIVE_BIN_IDS_SORTED):
            fatal("bins_active_indices", f"active bin indices {idx.tolist()[:40]} != locked {list(ACTIVE_BIN_IDS_SORTED)[:40]}")
        # per-bin ownership / first / size verified against the locked motion set
        bc = self.bin_clip.cpu().tolist()
        bf = self.bin_first.cpu().tolist()
        bs = self.bin_size.cpu().tolist()
        bl = self.bin_local.cpu().tolist()
        for pos, b in enumerate(ACTIVE_BIN_IDS_SORTED):
            mid, ci, _, f0, sz = MS["bin_owner"][int(b)]
            if int(bc[b]) != int(mid) or int(bf[b]) != int(f0) or int(bs[b]) != int(sz):
                fatal("bins_layout_mismatch", f"bin {b} clip/first/size runtime=({bc[b]},{bf[b]},{bs[b]}) != ({mid},{f0},{sz})")
            clip_lists = TRAIN_BIN_LISTS[ci][0]
            expected_local = clip_lists.index(int(b))
            if int(bl[b]) != expected_local:
                fatal("bins_local_mismatch", f"bin {b} bin_local {bl[b]} != {expected_local}")
        if (self.steepness, self.explore, self.keep, self.horizon, self.memory, self.gamma) != (25.0, 0.5, 0.1, 20, 256, 0.99):
            fatal("bins_params", f"ReturnBins params unexpected: steepness={self.steepness} explore={self.explore} keep={self.keep} "
                                 f"horizon={self.horizon} memory={self.memory} gamma={self.gamma}")
        w = self.motion_buffer._motion_weights
        if w.numel() != MOTION_COUNT or not _weights_8clip_uniform(w):
            fatal("bins_init_weights", "motion weights are not uniform 1/8 on the 8 train clips at ReturnBins init")
        self._p1b_active = active
        self._p1b_active_idx = idx
        self._p1b_n_active = ACTIVE_BIN_COUNT
        local = torch.full((len(self.bin_clip),), -1, dtype=torch.long, device=dev)
        local[idx] = torch.arange(ACTIVE_BIN_COUNT, device=dev)
        self._p1b_local = local
        self._p1b_recompute()
        p_act = self.bin_p[active].detach().cpu().tolist()
        p_out = float(self.bin_p[~active].abs().sum().item())
        if any(abs(x - 1.0 / ACTIVE_BIN_COUNT) > 1e-6 for x in p_act) or p_out != 0.0:
            fatal("initial_bin_p", f"initial bin_p active={p_act[:4]}... outside_sum={p_out}")
        STATE["bins_init"] = {
            "num_bins": NUM_BINS,
            "num_clips": MOTION_COUNT,
            "active_indices": list(ACTIVE_BIN_IDS_SORTED),
            "active_bin_ids_locked": list(ACTIVE_BIN_IDS),
            "initial_p_active": p_act,
            "initial_p_uniform": 1.0 / ACTIVE_BIN_COUNT,
            "initial_p_outside_sum": p_out,
            "explore": self.explore,
            "keep": self.keep,
            "steepness": self.steepness,
            "horizon": self.horizon,
            "memory": self.memory,
            "gamma": self.gamma,
        }
        STATE["bins_ref"] = self

    def _mix_active(self, focus):
        a = self._p1b_active
        e = self.effort[a]
        total = e.sum()
        keep = torch.where(total > 0, e / total.clamp(min=1e-300), torch.full_like(e, 1.0 / ACTIVE_BIN_COUNT)).float()
        p = torch.zeros_like(self.value)
        p[a] = self.explore / ACTIVE_BIN_COUNT + (1.0 - self.explore - self.keep) * focus + self.keep * keep
        return p

    def recompute(self):
        a = self._p1b_active
        focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, dim=0)
        self.bin_p = self._p1b_mix_active(focus)
        return self.bin_p

    def _distribution(self):
        a = self._p1b_active
        focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, dim=0)
        self.effort[a] += focus.double().square()
        self.bin_p = self._p1b_mix_active(focus)

    def _returns(self, gamma):
        full = self.value
        self.value = _ActiveMean(full, self._p1b_active)
        try:
            return orig_returns(self, gamma)
        finally:
            self.value = full

    def update_probabilities(self):
        if STATE.get("in_resume_reload"):
            self._p1b_recompute()
        _require(self.bin_p[~self._p1b_active].abs().sum() == 0, "writeback_bin_p_outside",
                 "bin_p has non-zero mass outside the 31 active train bins at writeback")
        _require(torch.isfinite(self.bin_p).all(), "writeback_bin_p_nonfinite", "non-finite bin_p at writeback")
        w = torch.zeros(self.num_clips, device=self.device, dtype=self.motion_buffer._motion_weights.dtype)
        idx = self._p1b_active_idx
        w.index_add_(0, self.bin_clip[idx], self.bin_p[idx].to(w.dtype))
        self.motion_buffer._motion_weights.copy_(w)
        dt = _dev_tensors(w.device)
        w_train = w[dt["train_ids"]]
        _require((w_train.sum() - 1.0).abs() < 1e-5, "writeback_weight_sum", "clip weights over the 8 train clips do not sum to 1")
        _require((w_train > 0).all(), "writeback_weight_zero_clip", "a train clip received zero weight at writeback")
        _require(w[~dt["train_mask"]].abs().sum() == 0, "writeback_weight_outside", "clip weights outside the 8 train clips are non-zero")
        _require(torch.isfinite(w).all(), "writeback_weight_nonfinite", "non-finite clip weights at writeback")

    def set_start_phase(self, env_ids):
        orig_set(self, env_ids)
        if len(env_ids) == 0:
            return
        dev = self.device
        bins = self.start_bin[env_ids]
        local = self._p1b_local[bins]
        _require(((local >= 0) & (local < ACTIVE_BIN_COUNT)).all(), "reset_bin_outside", "reset drew a bin outside the 31 active train bins")
        assigned_ids = self.motion_buffer.env_ids_to_assigned_ids(env_ids)
        sel = self.motion_buffer.assigned_env_motion_selection[assigned_ids].to(dev).long()
        dt = _dev_tensors(dev)
        cidx = dt["clip_to_idx"][sel.clamp(0, MOTION_COUNT - 1)]
        _require((cidx >= 0).all(), "other_clip_reset", "reset env clip id is outside the 8 train clips")
        time_s = self.motion_buffer.motion_buffer_start_time_s[assigned_ids].to(dev)
        fps = self.clip_fps[sel].to(dev)
        frame = torch.floor(time_s * fps).long()
        rb = self.bin_first[bins].to(dev)
        rs = self.bin_size[bins].to(dev)
        _require(((frame >= rb) & (frame < rb + rs)).all(), "reset_frame_bin", "reset frame outside its drawn bin range")
        _require((frame < dt["rt"][cidx] - 1).all(), "reset_frame_range", "reset start frame outside 0..rt-2")
        if COUNTERS_ENABLED:
            S = _init_stats(dev)
            ones = torch.ones((len(env_ids),), dtype=torch.float64, device=dev)
            S["resets_by_clip_frame"].index_put_((cidx, frame), ones, accumulate=True)
            S["resets_by_bin"].index_add_(0, local, ones)
            S["reset_clip"].index_add_(0, sel.clamp(0, MOTION_COUNT - 1), ones)
            with _LOCK:
                STATE["counts"]["resets_total"] += int(len(env_ids))

    cls.__init__ = __init__
    cls._p1b_mix_active = _mix_active
    cls._p1b_recompute = recompute
    cls._distribution = _distribution
    cls._returns = _returns
    cls.update_probabilities = update_probabilities
    cls.set_start_phase = set_start_phase
    cls._p1b_patched = True
    STATE["patched"]["instinct_mj.tasks.acp.mdp.reset_bins"] = True


# ------------------------------------------------------------------------ legal start
def _patch_legal_start(mod) -> None:
    cls = getattr(mod, "LegalStarts", None)
    if cls is None:
        raise HookError("LegalStarts missing")
    for name in ("__init__", "_measure", "snap_starts"):
        if not hasattr(cls, name):
            raise HookError(f"LegalStarts.{name} missing")
    if cls.__dict__.get("_p1b_patched", False):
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
        pre_sel = buf._assigned_env_motion_selection.detach().clone()
        pre_start = buf._motion_buffer_start_time_s.detach().clone()
        pre_origins = getattr(buf, "_assigned_env_origins", None)
        pre_orig = pre_origins.detach().clone() if pre_origins is not None else None
        dt = _dev_tensors(pre_sel.device)
        if not bool(dt["train_mask"][pre_sel.to(torch.long).clamp(0, MOTION_COUNT - 1)].all().item()):
            fatal("other_clip_before_legal", "clip assignment before static legality measurement is outside the 8 train clips")
        if not _weights_8clip_uniform(buf._motion_weights):
            fatal("legal_pre_weights", "motion weights not uniform 1/8 on the 8 train clips before LegalStarts")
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
            fatal("legal_static_not_restored", "static legality measurement did not restore assignments / start times / origins")
        weights_ok = _weights_8clip_uniform(buf._motion_weights)
        if not weights_ok:
            fatal("legal_static_weights_changed", "motion weights changed by static legality measurement")
        dt2 = _dev_tensors(post_sel.device)
        post_ok = bool(dt2["train_mask"][post_sel.to(torch.long).clamp(0, MOTION_COUNT - 1)].all().item())
        if not post_ok:
            fatal("other_clip_after_legal", "clip assignment after static legality measurement is outside the 8 train clips")
        rec = {
            "ts": time.time(),
            "envs": int(pre_sel.numel()),
            "clips_measured": int(getattr(self, "num_clips", -1)),
            "frames_measured": int(getattr(self, "depth", torch.empty(0)).numel()),
            "total_runtime_frames": int(self.length.sum().item()) if hasattr(self, "length") else None,
            "illegal_clips": int(len(getattr(self, "illegal_clips", []))),
            "restored_assignments_starts_origins": restored,
            "weights_8clip_uniform_after": weights_ok,
            "selection_train_after": post_ok,
            "legal_measure_origin_calls": STATE.get("legal_measure_origin_calls", 0),
            "note": "full 863-clip static legality traversal allowed temporarily; state restored",
        }
        STATE["legal_static"].append(rec)
        _atomic_json("legal_static_measurement.json", {"events": STATE["legal_static"]})

    def snap_starts(self, motion_buffer, env_ids):
        moved = orig_snap(self, motion_buffer, env_ids)
        if len(env_ids) == 0:
            return moved
        dev = motion_buffer.buffer_device
        assigned = motion_buffer.env_ids_to_assigned_ids(env_ids)
        sel = motion_buffer.assigned_env_motion_selection[assigned].to(dev).long()
        dt = _dev_tensors(dev)
        cidx = dt["clip_to_idx"][sel.clamp(0, MOTION_COUNT - 1)]
        if not bool((cidx >= 0).all().item()):
            fatal("other_clip_prebins_reset", "pre-bins reset clip selection is outside the 8 train clips")
        time_s = motion_buffer.motion_buffer_start_time_s[assigned].to(dev)
        fps = motion_buffer._all_motion_sequences.framerate.to(dev)[sel]
        frame = torch.floor(time_s * fps).long()
        if bool(((frame < 0) | (frame >= dt["rt"][cidx] - 1)).any().item()):
            fatal("prebins_reset_frame_range", "pre-bins reset frame outside the clip's 0..rt-2 start range")
        clips = sel.cpu().tolist()
        frames = frame.cpu().tolist()
        pb = STATE["pre_bins"]
        pb["calls"] += 1
        pb["envs"] += len(frames)
        pb["moved"] += int(moved) if isinstance(moved, int) else int(moved.item() if hasattr(moved, "item") else moved)
        for c, f in zip(clips, frames):
            key = str(int(c))
            pb["by_clip"][key] = pb["by_clip"].get(key, 0) + 1
            hist = pb["frames_by_clip"].setdefault(key, {})
            fk = str(int(f))
            hist[fk] = hist.get(fk, 0) + 1
        if pb["calls"] % 1 == 0:
            _atomic_json("pre_bins_resets.json", {"pre_bins": pb})
        return moved

    cls.__init__ = __init__
    cls._measure = _measure
    cls.snap_starts = snap_starts
    cls._p1b_patched = True
    STATE["patched"]["instinct_mj.tasks.acp.mdp.legal_start"] = True


# --------------------------------------------------------------------- buffer / WM
def _record_wm_windows(buffer, out, k: int) -> int:
    import torch

    dev = out["mask"].device
    if int(k) != WM_WINDOW or int(out["mask"].shape[1]) != WM_WINDOW:
        fatal("unexpected_wm_window", f"WM window length {k} / {out['mask'].shape[1]} != {WM_WINDOW}")
    mask = out["mask"].bool()
    _require(mask.all(), "wm_mask_invalid", "sampled complete WM window has invalid mask step")
    B = int(mask.shape[0])
    kk = int(mask.shape[1])
    env = out["env"].long().to(dev)
    age0 = out["age0"].long().to(dev)
    clip_table = getattr(buffer, "clip_table", None)
    if clip_table is None:
        fatal("missing_clip_table", "ACPReplayBuffer.clip_table not set; cannot verify WM window clip ids")
    clip_table = clip_table.to(dev).long()
    clip_start = STATE.get("clip_start_t")
    if clip_start is None:
        fatal("missing_clip_start", "motion clip_start not registered before WM window sampling")
    clip_start = clip_start.to(dev).long()
    dt = _dev_tensors(dev)
    f_start = buffer.data["f"][buffer._row(age0), env].long().to(dev)
    clip = clip_table[f_start]
    cidx = dt["clip_to_idx"][clip.clamp(0, MOTION_COUNT - 1)]
    _require((cidx >= 0).all(), "other_clip_wm_window", "WM window start clip id outside the 8 train clips")
    rt_b = dt["rt"][cidx.clamp(0, len(TRAIN_IDS) - 1)]
    ages = age0[:, None] + torch.arange(kk, device=dev)[None, :]
    rows = buffer._row(ages)
    envk = env[:, None].expand_as(rows)
    f_all = buffer.data["f"][rows, envk].long().to(dev)
    f1_all = buffer.data["f1"][rows, envk].long().to(dev)
    clip_all = clip_table[f_all]
    clip1_all = clip_table[f1_all]
    cidx_all = dt["clip_to_idx"][clip_all.clamp(0, MOTION_COUNT - 1)]
    cidx1_all = dt["clip_to_idx"][clip1_all.clamp(0, MOTION_COUNT - 1)]
    _require((cidx_all >= 0).all(), "other_clip_wm_window_state", "WM window state clip id outside the 8 train clips")
    _require((cidx1_all >= 0).all(), "other_clip_wm_window_next", "WM window next-state clip id outside the 8 train clips")
    _require((clip_all == clip[:, None]).all(), "wm_window_cross_clip", "WM window crosses clips (state rows)")
    _require((clip1_all == clip[:, None]).all(), "wm_window_cross_clip_next", "WM window crosses clips (next-state rows)")
    done_prev = buffer.data["done"][rows[:, :-1], envk[:, :-1]].bool()
    _require(~done_prev.any(), "wm_window_not_complete", "WM window has an episode end before its last transition")
    local_start = (f_start - clip_start[clip]).long()
    _require(((local_start >= 0) & (local_start < rt_b)).all(), "wm_window_frame", "WM window start frame outside the clip")
    bins = STATE.get("bins_ref")
    if bins is None:
        fatal("missing_bins_ref", "ReturnBins not registered before WM window sampling")
    b_off_dev = bins.bin_offset.device
    b_global = bins.bin_of(clip.to(b_off_dev), local_start.to(b_off_dev)).to(dev)
    b_local = dt["bin_to_local"][b_global.clamp(0, NUM_BINS - 1)]
    _require((b_local >= 0).all(), "wm_window_bin", "WM window start bin outside the 31 active train bins")
    if COUNTERS_ENABLED:
        S = _init_stats(dev)
        ones = torch.ones((B,), dtype=torch.float64, device=dev)
        S["windows_by_clip_frame"].index_put_((cidx, local_start), ones, accumulate=True)
        S["windows_by_bin"].index_add_(0, b_local, ones)
        S["window_clip"].index_add_(0, clip.clamp(0, MOTION_COUNT - 1), ones)
    with _LOCK:
        STATE["counts"]["window_calls"] = int(STATE["counts"].get("window_calls", 0)) + 1
        STATE["counts"]["window_steps_total"] = int(STATE["counts"].get("window_steps_total", 0)) + B * kk
        STATE["counts"]["window_windows_total"] = int(STATE["counts"].get("window_windows_total", 0)) + B
    STATE["pending_wm_batch"] = {
        "bin_idx": b_local.detach(),
        "clip_idx": cidx.detach(),
        "age0": age0.detach(),
        "env": env.detach(),
        "B": B,
        "ts": time.time(),
    }
    return B


def _patch_buffer(mod) -> None:
    cls = getattr(mod, "ACPReplayBuffer", None)
    if cls is None or not hasattr(cls, "sample_complete_windows"):
        raise HookError("ACPReplayBuffer.sample_complete_windows missing")
    if cls.__dict__.get("_p1b_patched", False):
        return
    orig = cls.sample_complete_windows

    def wrapped(self, B, k, env_range=None):
        out = orig(self, B, k, env_range)
        if out is not None:
            _record_wm_windows(self, out, k)
        return out

    cls._p1b_orig_sample_complete_windows = orig
    cls.sample_complete_windows = wrapped
    cls._p1b_patched = True
    STATE["patched"]["instinct_mj.rl.acp.buffer"] = True


def _record_train_m2(runner, e_last, where: str) -> None:
    import torch

    pend = STATE.get("pending_wm_batch")
    if pend is None:
        if HOOK_PROFILE == "probe":
            return  # probe target-only graph replay reuses fixed inputs without a fresh buffer sample
        fatal("m2_pending_missing", f"M2 training-batch record without a sampled WM window batch ({where})")
    STATE["pending_wm_batch"] = None
    if e_last is None:
        fatal("m2_e_last_missing", f"WM update did not expose per-window e_last ({where})")
    e = e_last.detach().double().reshape(-1)
    bin_idx = pend["bin_idx"].to(e.device).long()
    if e.numel() != bin_idx.numel():
        fatal("m2_batch_size", f"e_last windows {e.numel()} != sampled windows {bin_idx.numel()} ({where})")
    _require(torch.isfinite(e).all(), "nonfinite_wm_e_last", "non-finite per-window 8-step WM error in training batch")
    S = _init_stats(e.device)
    ones = torch.ones((e.numel(),), dtype=torch.float64, device=e.device)
    S["m2_e8_sum_by_bin"].index_add_(0, bin_idx, e)
    S["m2_e8_sq_by_bin"].index_add_(0, bin_idx, e * e)
    S["m2_n_by_bin"].index_add_(0, bin_idx, ones)
    S["i_m2_e8_sum_by_bin"].index_add_(0, bin_idx, e)
    S["i_m2_e8_sq_by_bin"].index_add_(0, bin_idx, e * e)
    S["i_m2_n_by_bin"].index_add_(0, bin_idx, ones)
    with _LOCK:
        STATE["counts"]["m2_batches"] = int(STATE["counts"].get("m2_batches", 0)) + 1
        STATE["counts"]["m2_windows"] = int(STATE["counts"].get("m2_windows", 0)) + int(e.numel())
    STATE["m2_path"] = where


class _CapturedWMWrapper:
    """Instance wrapper around runner._captured_wm: records e_last + warmup/capture/replay counters."""

    def __init__(self, runner, orig):
        object.__setattr__(self, "_runner", runner)
        object.__setattr__(self, "_orig", orig)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_orig"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_orig"), name, value)

    def __call__(self, x):
        orig = object.__getattribute__(self, "_orig")
        before_warmup_left = int(getattr(orig, "warmup_left", 0))
        before_caps = int(getattr(orig, "num_captures", 0))
        before_graph = getattr(orig, "graph", None)
        out = orig(x)
        after_caps = int(getattr(orig, "num_captures", 0))
        after_graph = getattr(orig, "graph", None)
        with _LOCK:
            gs = STATE.get("graph_stats")
            if not isinstance(gs, dict):
                gs = {
                    "calls": 0, "warmup_calls": 0, "capture_calls": 0, "replay_calls": 0,
                    "fallback_calls": 0, "num_captures": 0, "max_num_captures": 0,
                    "warmup_left_trace": [], "capture_call_indices": [], "replay_call_indices": [],
                    "graph_exists_after": False,
                }
                STATE["graph_stats"] = gs
            gs["calls"] = int(gs.get("calls", 0)) + 1
            call_idx = gs["calls"]
            gs.setdefault("warmup_left_trace", []).append(before_warmup_left)
            if after_caps > before_caps:
                gs["capture_calls"] = int(gs.get("capture_calls", 0)) + 1
                gs.setdefault("capture_call_indices", []).append(call_idx)
            elif before_warmup_left > 0:
                gs["warmup_calls"] = int(gs.get("warmup_calls", 0)) + 1
            elif before_graph is not None:
                gs["replay_calls"] = int(gs.get("replay_calls", 0)) + 1
                gs.setdefault("replay_call_indices", []).append(call_idx)
            else:
                gs["fallback_calls"] = int(gs.get("fallback_calls", 0)) + 1
            gs["num_captures"] = after_caps
            gs["max_num_captures"] = max(int(gs.get("max_num_captures", 0)), after_caps)
            gs["graph_exists_after"] = after_graph is not None
            gs["warmup_left_last"] = int(getattr(orig, "warmup_left", 0))
        e_last = out.get("e_last") if isinstance(out, dict) else None
        _record_train_m2(object.__getattribute__(self, "_runner"), e_last, "captured_wm")
        return out


def _install_instance_hooks(runner) -> None:
    # Probe children may create two isolated runners (g: cuda_graph_wm=True, e: cuda_graph_wm=False)
    # in one process; hooks must be installed per runner instance (not once per process).
    if getattr(runner, "_p1b_instance_hooks", False):
        return
    cap = getattr(runner, "_captured_wm", None)
    if cap is not None:
        runner._captured_wm = _CapturedWMWrapper(runner, cap)
        STATE["m2_capture_path"] = "captured_wm"
    else:
        orig_err = getattr(runner, "wm_err", None)
        if orig_err is None:
            fatal("m2_no_wm_path", "runner exposes neither _captured_wm nor wm_err")
        def _wrapped_err(*a, **k):
            res = orig_err(*a, **k)
            e_last = None
            try:
                e_last = res[1][0]
            except Exception:  # noqa: BLE001
                e_last = None
            _record_train_m2(runner, e_last, "eager_wm_err")
            return res
        runner.wm_err = _wrapped_err
        STATE["m2_capture_path"] = "eager_wm_err"
    runner._p1b_instance_hooks = True
    STATE["instance_hooks"] = True


# ------------------------------------------------------------------------- RWIS
def _rwis_alpha() -> float:
    raw = os.environ.get("P1B_RWIS_ALPHA", "0.0")
    try:
        a = float(raw)
    except Exception:  # noqa: BLE001
        fatal("invalid_rwis_alpha", f"P1B_RWIS_ALPHA={raw!r} is not a float")
    if not math.isfinite(a) or a < 0.0 or a > 1.0:
        fatal("invalid_rwis_alpha", f"P1B_RWIS_ALPHA={a} outside [0, 1]")
    return a


def _rwis_effective_p(bin_p, n_b):
    """(valid mask, renormalized effective bin probabilities or None) over the 31 active bins."""
    import torch

    valid = (n_b > 0) & (bin_p > 0)
    if bool(valid.any().item()):
        pe = torch.where(valid, bin_p, torch.zeros_like(bin_p))
        s = pe.sum()
        if not bool(torch.isfinite(s).item()) or float(s.item()) <= 0.0:
            fatal("rwis_p_eff_nonfinite", "RWIS effective probability normalization is non-finite")
        pe = (pe / s).float()
        if not bool(torch.isfinite(pe).all().item()):
            fatal("rwis_p_eff_nonfinite", "RWIS effective bin probabilities are non-finite")
        return valid, pe
    return valid, None


def _picks_to_bin_local(runner, pick):
    import torch

    dev = runner.device
    buf = runner.buffer
    bins = runner.reset_bins
    if pick.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=dev)
    age, env = pick[:, 0].long().to(dev), pick[:, 1].long().to(dev)
    f = buf.data["f"][buf._row(age), env].long().to(dev)
    clip = runner.motion.clip_id[f].to(dev).long()
    local = (f - runner.motion.clip_start[clip].to(dev)).long()
    b_global = bins.bin_of(clip.to(bins.bin_offset.device), local.to(bins.bin_offset.device)).to(dev)
    b_local = bins._p1b_local[b_global].long()
    _require((b_local >= 0).all(), "rwis_bin_lookup", "RWIS draw landed outside the 31 active train bins")
    return b_local


def _record_imag_starts(runner, s: dict, rwis: dict | None = None) -> None:
    if not COUNTERS_ENABLED:
        return
    import torch

    dev = runner.device
    f = s["f"].long().to(dev)
    if f.numel() == 0:
        return
    clip = runner.motion.clip_id[f].to(dev).long()
    dt = _dev_tensors(dev)
    cidx = dt["clip_to_idx"][clip.clamp(0, MOTION_COUNT - 1)]
    _require((cidx >= 0).all(), "other_clip_imagination", "imagination start clip id outside the 8 train clips")
    local = (f - runner.motion.clip_start[clip].to(dev)).long()
    rt_b = dt["rt"][cidx.clamp(0, len(TRAIN_IDS) - 1)]
    _require(((local >= 0) & (local < rt_b)).all(), "imagination_start_frame", "imagination start frame outside the clip")
    bins = runner.reset_bins
    if bins is None or not getattr(bins, "_p1b_patched", False):
        fatal("imagination_bins_missing", "imagination start recorded without the locked ReturnBins")
    b_global = bins.bin_of(clip.to(bins.bin_offset.device), local.to(bins.bin_offset.device)).to(dev)
    b_local = bins._p1b_local[b_global].long()
    _require((b_local >= 0).all(), "imagination_bin", "imagination start bin outside the 31 active train bins")
    is_bin0 = (bins.bin_local.to(dev)[b_global.clamp(0, NUM_BINS - 1)] == 0).double()
    S = _init_stats(dev)
    ones = torch.ones((f.shape[0],), dtype=torch.float64, device=dev)
    S["imag_starts_by_clip_frame"].index_put_((cidx, local), ones, accumulate=True)
    S["imag_starts_by_bin"].index_add_(0, b_local, ones)
    S["imag_bin0_by_clip"].index_add_(0, cidx, is_bin0)
    S["imag_clip"].index_add_(0, clip.clamp(0, MOTION_COUNT - 1), ones)
    with _LOCK:
        STATE["counts"]["policy_starts"] = int(STATE["counts"].get("policy_starts", 0)) + int(f.shape[0])
    if rwis is not None:
        pick_rwis, pick_unif = rwis
        b_r = _picks_to_bin_local(runner, pick_rwis)
        b_u = _picks_to_bin_local(runner, pick_unif)
        if b_r.numel() > 0:
            S["rwis_starts_by_bin"].index_add_(0, b_r, torch.ones((b_r.numel(),), dtype=torch.float64, device=dev))
        if b_u.numel() > 0:
            S["unif_starts_by_bin"].index_add_(0, b_u, torch.ones((b_u.numel(),), dtype=torch.float64, device=dev))
        with _LOCK:
            STATE["rwis"]["calls"] = int(STATE["rwis"].get("calls", 0)) + 1
            STATE["rwis"]["rwis_draws"] = int(STATE["rwis"].get("rwis_draws", 0)) + int(b_r.numel())
            STATE["rwis"]["unif_draws"] = int(STATE["rwis"].get("unif_draws", 0)) + int(b_u.numel())


# ------------------------------------------------------------------ runtime config
def _canonical_yaml_load(obj):
    import yaml

    return yaml.safe_load(yaml.safe_dump(obj, sort_keys=True))


def _diff_records(a, b, path="", ignore_missing_none_in_runtime=False):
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
    d = Path(os.environ.get("P1B_H0_PARAMS_DIR", str(DEFAULT_H0_PARAMS_DIR)))
    if d.is_dir():
        return d
    base = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1"
    cands = sorted(base.glob("*/params"))
    if not cands:
        fatal("h0_params_missing", f"H0 params dir not found: {d} / {base}")
    return cands[-1]


def _param_ids(opt) -> set:
    """Parameter ids held by a MuonAdam / torch optimizer (param_groups)."""
    ids = set()
    for g in opt.param_groups:
        for p in g["params"]:
            ids.add(id(p))
    return ids


def _module_param_ids(module) -> set:
    return {id(p) for p in module.parameters()}


def _approx(a, b, tol=1e-6):
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:  # noqa: BLE001
        return False


def _verify_depth_env_cfg(runner, cfg_env) -> tuple[dict, dict]:
    """Verify the pinned Phase 2A depth env/camera/observation config; returns (summary, mismatches)."""
    import math

    checks: dict = {}
    bad: dict = {}

    def _cmp(name, actual, expected, tol=None):
        ok = _approx(actual, expected, tol) if tol is not None else (actual == expected)
        checks[name] = actual if isinstance(actual, (int, float, bool, str, type(None))) else str(actual)
        if not ok:
            bad[name] = {"expected": expected if not isinstance(expected, dict) else str(expected)[:200], "actual": actual}

    _cmp("tracker_perception", str(cfg_env.tracker_perception), "depth")
    _cmp("depth_shape", tuple(int(x) for x in cfg_env.depth_shape), DEPTH_SHAPE)
    _cmp("depth_history_frames", int(cfg_env.depth_history_frames), DEPTH_CHANNELS)
    _cmp("depth_history_skip", int(cfg_env.depth_history_skip), DEPTH_SKIP)
    _cmp("depth_delay_range", tuple(int(x) for x in cfg_env.depth_delay_range), (0, DEPTH_MAX_DELAY))
    dr = tuple(float(x) for x in cfg_env.depth_range)
    checks["depth_range"] = list(dr)
    if len(dr) != 2 or not (_approx(dr[0], DEPTH_RANGE[0]) and _approx(dr[1], DEPTH_RANGE[1])):
        bad["depth_range"] = {"expected": list(DEPTH_RANGE), "actual": list(dr)}
    _cmp("depth_noise", bool(cfg_env.depth_noise), True)

    pol = cfg_env.observations["policy"]
    _cmp("policy.concatenate_terms", bool(pol.concatenate_terms), False)
    _cmp("policy.enable_corruption", bool(pol.enable_corruption), True)
    expected_terms = sorted([
        "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action",
        "contact_targets", "goal_command", "depth_image",
    ])
    actual_terms = sorted(pol.terms.keys())
    checks["policy.term_names"] = actual_terms
    if actual_terms != expected_terms:
        bad["policy.term_names"] = {"expected": expected_terms, "actual": actual_terms}
    _cmp("policy.has_tracker_height_scan", "tracker_height_scan" in pol.terms, False)
    dt_params = pol.terms["depth_image"].params
    _cmp("depth_image.data_type", dt_params.get("data_type"), "distance_to_image_plane_noised_history")
    _cmp("depth_image.history_skip_frames", int(dt_params.get("history_skip_frames", -1)), DEPTH_SKIP)
    _cmp("depth_image.num_output_frames", int(dt_params.get("num_output_frames", -1)), DEPTH_CHANNELS)
    _cmp("depth_image.delayed_frame_ranges", tuple(int(x) for x in dt_params.get("delayed_frame_ranges", ())), (0, DEPTH_MAX_DELAY))
    _cmp("depth_image.noise", pol.terms["depth_image"].noise, None)

    pf = runner.obs_format["policy"]
    _cmp("obs_format.policy.depth_image", tuple(int(x) for x in pf.get("depth_image", ())), (DEPTH_CHANNELS,) + DEPTH_SHAPE)
    _cmp("obs_format.policy.has_tracker_height_scan", "tracker_height_scan" in pf, False)
    _cmp("obs_format.policy.last_term_is_depth_image", list(pf.keys())[-1] if pf else None, "depth_image")
    checks["obs_format_policy"] = {k: list(v) for k, v in pf.items()}
    checks["policy_obs_dim"] = int(runner.policy_obs_dim)
    checks["depth_slice"] = [int(runner.depth_spec.obs_slice.start), int(runner.depth_spec.obs_slice.stop)] if runner.depth_spec is not None else None

    # camera-offset DR event (added for depth; physics events verified by the env diff against H0 below)
    ev = cfg_env.events.get("randomize_camera_offsets")
    checks["randomize_camera_offsets.present"] = ev is not None
    if ev is None:
        bad["randomize_camera_offsets"] = {"expected": "EventTermCfg present", "actual": None}
    else:
        ep = ev.params
        rng = ep.get("offset_pose_ranges", {})
        _cmp("randomize_camera_offsets.distribution", ep.get("distribution"), "uniform")
        _cmp("randomize_camera_offsets.func", f"{ev.func.__module__}:{ev.func.__qualname__}",
             "instinct_mj.envs.mdp.events.randomization:randomize_ray_offsets")
        asset = ep.get("asset_cfg")
        _cmp("randomize_camera_offsets.asset_name", getattr(asset, "name", None), "camera")
        expected_ranges = {
            "x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01),
            "roll": (-math.radians(2), math.radians(2)),
            "pitch": (-math.radians(10), math.radians(10)),
            "yaw": (-math.radians(2), math.radians(2)),
        }
        checks["randomize_camera_offsets.offset_pose_ranges"] = {k: [float(a), float(b)] for k, (a, b) in rng.items()}
        if set(rng) != set(expected_ranges):
            bad["randomize_camera_offsets.keys"] = {"expected": sorted(expected_ranges), "actual": sorted(rng)}
        else:
            for k, (lo, hi) in expected_ranges.items():
                got = rng[k]
                if not (len(got) == 2 and _approx(got[0], lo) and _approx(got[1], hi)):
                    bad[f"randomize_camera_offsets.{k}"] = {"expected": [lo, hi], "actual": list(got)}
        ranges_ok = not any(k.startswith("randomize_camera_offsets") for k in bad)
        checks["randomize_camera_offsets.ranges_ok"] = ranges_ok

    # camera sensor config (pinned make_acp_depth_camera)
    cam = runner.unwrapped.scene["camera"]
    cc = cam.cfg
    _cmp("camera.name", cc.name, "camera")
    fr = cc.frame
    _cmp("camera.frame", (str(fr.type), str(fr.name), str(fr.entity)), ("body", "torso_link", "robot"))
    _cmp("camera.pattern.height", int(cc.pattern.height), 24)
    _cmp("camera.pattern.width", int(cc.pattern.width), 34)
    _cmp("camera.pattern.fovy", float(cc.pattern.fovy), 58.0)
    _cmp("camera.focal_length", float(cc.focal_length), 1.0)
    _cmp("camera.horizontal_aperture", float(cc.horizontal_aperture), 2.0 * math.tan(math.radians(87.0) / 2.0), tol=1e-9)
    _cmp("camera.vertical_aperture", float(cc.vertical_aperture), 2.0 * math.tan(math.radians(58.0) / 2.0), tol=1e-9)
    _cmp("camera.ray_alignment", str(cc.ray_alignment), "base")
    _cmp("camera.include_geom_groups", tuple(int(x) for x in cc.include_geom_groups), (0, 2))
    _cmp("camera.exclude_parent_body", bool(cc.exclude_parent_body), False)
    _cmp("camera.data_types", list(cc.data_types), ["distance_to_image_plane"])
    _cmp("camera.depth_clipping_behavior", str(cc.depth_clipping_behavior), "max")
    _cmp("camera.min_distance", float(cc.min_distance), 0.05)
    _cmp("camera.max_distance", float(cc.max_distance), 1e6)
    _cmp("camera.update_period", float(cc.update_period), 0.02, tol=1e-9)
    _cmp("camera.mesh_filter_max_hops", int(cc.mesh_filter_max_hops), 24)
    _cmp("camera.data_histories", dict(cc.data_histories), {"distance_to_image_plane_noised": 37})
    off = cc.offset
    exp_pos = (
        0.04764571478 + 0.0039635 - 0.0042 * math.cos(math.radians(48)),
        0.015,
        0.46268178553 - 0.044 + 0.0042 * math.sin(math.radians(48)) + 0.016,
    )
    exp_rot = (
        math.cos(math.radians(0.5) / 2) * math.cos(math.radians(48) / 2),
        math.sin(math.radians(0.5) / 2),
        math.sin(math.radians(48) / 2),
        0.0,
    )
    _cmp("camera.offset.convention", str(off.convention), "world")
    checks["camera.offset.pos"] = [float(x) for x in off.pos]
    checks["camera.offset.rot"] = [float(x) for x in off.rot]
    if not (len(off.pos) == 3 and all(_approx(a, b, 1e-9) for a, b in zip(off.pos, exp_pos))):
        bad["camera.offset.pos"] = {"expected": list(exp_pos), "actual": list(off.pos)}
    if not (len(off.rot) == 4 and all(_approx(a, b, 1e-9) for a, b in zip(off.rot, exp_rot))):
        bad["camera.offset.rot"] = {"expected": list(exp_rot), "actual": list(off.rot)}

    # noise pipeline config (training: 5 random stages + normalize + crop_and_resize)
    np_names = list(cc.noise_pipeline.keys())
    checks["camera.noise_pipeline_keys"] = np_names
    if np_names != [k for k, _ in DEPTH_NOISE_STAGES]:
        bad["camera.noise_pipeline_keys"] = {"expected": [k for k, _ in DEPTH_NOISE_STAGES], "actual": np_names}
    nz = cc.noise_pipeline.get("normalize")
    if nz is None or type(nz).__name__ != "DepthNormalizationCfg":
        bad["camera.normalize"] = {"expected": "DepthNormalizationCfg", "actual": type(nz).__name__}
    else:
        _cmp("camera.normalize.depth_range", tuple(float(x) for x in nz.depth_range), DEPTH_RANGE)
        _cmp("camera.normalize.normalize", bool(nz.normalize), True)
        _cmp("camera.normalize.output_range", tuple(float(x) for x in nz.output_range), (0.0, 1.0))
    cr = cc.noise_pipeline.get("crop_and_resize")
    if cr is None or type(cr).__name__ != "CropAndResizeCfg":
        bad["camera.crop_and_resize"] = {"expected": "CropAndResizeCfg", "actual": type(cr).__name__}
    else:
        _cmp("camera.crop.crop_region", tuple(int(x) for x in cr.crop_region), (2, 2, 2, 2))
        _cmp("camera.crop.resize_shape", tuple(int(x) for x in cr.resize_shape), DEPTH_SHAPE)
    cn = cc.noise_pipeline.get("depth_contour_noise")
    if cn is not None:
        _cmp("camera.noise.contour_threshold", float(cn.contour_threshold), 1.8)
    rb = cc.noise_pipeline.get("stereo_noise")
    if rb is not None:
        _cmp("camera.noise.stereo.max_value", float(rb.max_value), 1.2)
        _cmp("camera.noise.stereo.min_value", float(rb.min_value), 0.12)
        _cmp("camera.noise.stereo.noise_std", float(rb.noise_std), 0.02)
    gb = cc.noise_pipeline.get("gaussian_blur_noise")
    if gb is not None:
        _cmp("camera.noise.blur.kernel_size", int(gb.kernel_size), 3)
        _cmp("camera.noise.blur.sigma", float(gb.sigma), 0.5)
    # built runtime noise pipeline (instantiated cfg objects)
    built = list(getattr(cam, "noise_pipeline", ()) or ())
    built_names = [type(x).__name__ for x in built]
    checks["camera.built_noise_pipeline"] = built_names
    if built_names != [cls for _, cls in DEPTH_NOISE_STAGES]:
        bad["camera.built_noise_pipeline"] = {"expected": [cls for _, cls in DEPTH_NOISE_STAGES], "actual": built_names}
    # camera geometry groups (terrain 0, robot visual 2; reference robot 1, hidden collision 4)
    checks["camera.rb_groups"] = {
        "terrain_group0": True,
    }
    return checks, bad


def _is_allowed_aux_agent_diff(path, cur, ref) -> bool:
    """Allow only the pinned Phase 3B ``/aux_height_weight`` diff vs H0 (missing key in H0 agent.yaml)."""
    return (
        path == "/aux_height_weight"
        and isinstance(cur, (int, float))
        and not isinstance(cur, bool)
        and math.isfinite(float(cur))
        and float(cur) == float(EXPECTED_AUX_HEIGHT_WEIGHT)
        and ref == "<MISSING>"
    )


def _profile_lock_errors() -> tuple[dict, dict]:
    """D #10: verify env-supplied expectations belong to the locked profile (never trusted alone)."""
    lock = HOOK_PROFILE_LOCKS[HOOK_PROFILE]
    mismatches: dict = {}

    def _in(name, got, allowed):
        if got not in allowed:
            mismatches[name] = {"got": got, "allowed": list(allowed)}

    _in("P1B_EXPECTED_ENVS", int(EXPECTED_ENVS), (lock["envs"],))
    _in("P2A_EXPECTED_WM_BATCH", int(EXPECTED_WM_BATCH), (lock["wm_batch"],))
    _in("P2A_EXPECTED_WM_BATCHES", int(EXPECTED_WM_BATCHES), (lock["wm_batches"],))
    _in("P2A_EXPECTED_PI_BATCH", int(EXPECTED_PI_BATCH), (lock["pi_batch"],))
    _in("P1B_EXPECTED_WM_ONLY_ITERS", int(EXPECTED_WM_ONLY_ITERS), (lock["wm_only_iters"],))
    _in("P1B_EXPECTED_SAVE_INTERVAL", int(EXPECTED_SAVE_INTERVAL), (lock["save_interval"],))
    _in("P1B_EXPECTED_LOG_INTERVAL", int(EXPECTED_LOG_INTERVAL), (lock["log_interval"],))
    _in("P2A_EXPECTED_CUDA_GRAPH_POLICY", bool(EXPECTED_CUDA_GRAPH_POLICY), (lock["cuda_graph_policy"],))
    _in("P2A_EXPECTED_SEED", int(EXPECTED_SEED), tuple(lock["seeds"]))
    _in("P1B_EXPECTED_MAX_ITERS", EXPECTED_MAX_ITERS, tuple(lock["max_iters"]))
    _in("P3B_EXPECTED_AUX_HEIGHT_WEIGHT", float(EXPECTED_AUX_HEIGHT_WEIGHT), tuple(lock["aux_weights"]))
    return lock, mismatches


def _verify_runtime_config(runner) -> dict:
    import yaml

    profile_lock, profile_mismatches = _profile_lock_errors()
    if profile_mismatches:
        fatal("hook_profile_expectation_mismatch", f"hook profile {HOOK_PROFILE!r} expectation mismatch: {profile_mismatches}")
    h0_dir = _find_h0_params_dir()
    env_p, agent_p = h0_dir / "env.yaml", h0_dir / "agent.yaml"
    if not env_p.is_file() or not agent_p.is_file():
        fatal("h0_params_missing", f"H0 params missing in {h0_dir}")
    env_sha, agent_sha = _sha256_file(env_p), _sha256_file(agent_p)
    if env_sha != EXPECTED_H0_ENV_SHA256 or agent_sha != EXPECTED_H0_AGENT_SHA256:
        fatal("h0_params_modified", f"H0 params sha mismatch env={env_sha} agent={agent_sha}")
    h0_env = yaml.safe_load(open(env_p, encoding="utf-8"))
    h0_agent = yaml.safe_load(open(agent_p, encoding="utf-8"))
    c = runner.cfg
    expected_max = EXPECTED_MAX_ITERS
    required_agent = {
        "seed": EXPECTED_SEED,
        "save_interval": EXPECTED_SAVE_INTERVAL,
        "log_interval": EXPECTED_LOG_INTERVAL,
        "wm_only_iters": EXPECTED_WM_ONLY_ITERS,
        "replay_ratio": 16.0,
        "warmup_steps": 64,
        "wm_window": 8,
        "wm_batches": EXPECTED_WM_BATCHES,
        "wm_batch": EXPECTED_WM_BATCH,
        "wm_balance_frac": 0.0,
        "horizon": 32,
        "pi_batch": EXPECTED_PI_BATCH,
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
        "compile": bool(profile_lock["compile"]),
        "compile_policy": bool(profile_lock["compile_policy"]),
        "cuda_graph_policy": EXPECTED_CUDA_GRAPH_POLICY,
        "exact_scan": True,
        "lazy_exact_heightmap": True,
        "train_planner": False,
        "real_ref_inject_eps": 0.0,
        "return_horizon": 20,
        "return_memory": 256,
        "return_steepness": 25.0,
        "return_explore": 0.5,
        "return_keep": 0.1,
        "return_resume_stats": True,
        "wm_amp": "bf16",
        "depth_recon_clean": True,
        "latent_windows": 512,
        "latent_recon_images": 512,
        "latent_weight": 1.0,
        "latent_recon_weight": 1.0,
        "aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
        "restart_iteration": False,
        "wm_scan": "planner",
        "wm_contact_loss": True,
        "wm_ref_contacts": False,
        "wm_contact_feedback": False,
        "wm_physics_inputs": "",
    }
    bad_agent = {}
    for k, v in required_agent.items():
        cur = c.get(k, "<MISSING>")
        ok = (cur == v) if isinstance(v, (str, bool, type(None))) else (
            isinstance(cur, (int, float)) and not isinstance(cur, bool) and abs(float(cur) - float(v)) < 1e-12
        )
        if not ok:
            bad_agent[k] = {"expected": v, "actual": cur}
    if expected_max is not None:
        cur_max = c.get("max_iterations", "<MISSING>")
        if not (isinstance(cur_max, int) and not isinstance(cur_max, bool) and cur_max == expected_max):
            bad_agent["max_iterations"] = {"expected": expected_max, "actual": cur_max}
    else:
        cur_max = c.get("max_iterations", "<MISSING>")
        if not (isinstance(cur_max, int) and not isinstance(cur_max, bool) and cur_max >= 1):
            bad_agent["max_iterations"] = {"expected": ">=1", "actual": cur_max}
    cwm_val = c.get("cuda_graph_wm", "<MISSING>")
    if not (isinstance(cwm_val, bool) and cwm_val in tuple(profile_lock["cuda_graph_wm"])):
        bad_agent["cuda_graph_wm"] = {"expected": list(profile_lock["cuda_graph_wm"]), "actual": cwm_val}
    if bad_agent:
        fatal("unexpected_config_agent", f"runtime agent config mismatch: {bad_agent}")
    if int(runner.N) != EXPECTED_ENVS:
        fatal("unexpected_config_envs", f"runner N {runner.N} != {EXPECTED_ENVS}")

    resumed = bool(c.get("resume", False))
    load_run = c.get("load_run")
    load_ckpt = c.get("load_checkpoint")
    if resumed and not (isinstance(load_run, str) and load_run and isinstance(load_ckpt, str) and load_ckpt):
        fatal("resume_config_incomplete", f"resume=true needs load_run/load_checkpoint, got {load_run!r}/{load_ckpt!r}")

    # ---- env cfg: explicit pinned depth checks + strict diff against H0 ----
    cfg_env = runner.unwrapped.cfg
    depth_checks, depth_bad = _verify_depth_env_cfg(runner, cfg_env)
    if depth_bad:
        fatal("unexpected_depth_env_config", f"depth env/camera config mismatch: {depth_bad}", {"depth_mismatches": depth_bad})

    # policy config recorded before build_actor_critic pops class_name: verify encoder contract directly
    pol_cfg = c.get("policy", {}) or {}
    enc_cfg = pol_cfg.get("encoder_configs") or {}
    enc_checks = {
        "policy_class_name_after_build": pol_cfg.get("class_name", "<MISSING>"),
        "has_encoder_configs": bool(enc_cfg),
        "depth_image_block": enc_cfg.get("depth_image") if isinstance(enc_cfg, dict) else None,
    }
    if not isinstance(enc_cfg, dict) or set(enc_cfg) != {"depth_image"}:
        fatal("unexpected_encoder_config", f"runtime policy encoder_configs mismatch: {enc_cfg!r}")
    b = enc_cfg["depth_image"]
    exp_block = {
        "class_name": "Conv2dHeadModel", "component_names": ["depth_image"], "output_size": 64,
        "takeout_input_components": True, "channels": [16, 32], "kernel_sizes": [3, 3],
        "strides": [2, 2], "hidden_sizes": [128], "paddings": [1, 1], "nonlinearity": "ELU", "use_maxpool": False,
    }
    if b != exp_block:
        fatal("unexpected_encoder_config", f"depth Conv2d block mismatch: {b} != {exp_block}")
    enc_checks["depth_image_block_ok"] = True

    # params/agent.yaml written by instinct_mj train.py before runner.learn(): verify pinned class_name / wm_amp there
    log_dir = getattr(runner, "log_dir", None)
    agent_yaml_path = (Path(log_dir) / "params" / "agent.yaml") if log_dir else None
    agent_yaml_check = None
    if agent_yaml_path is not None and agent_yaml_path.is_file():
        ay = yaml.safe_load(open(agent_yaml_path, encoding="utf-8"))
        ay_pol = ay.get("policy") or {}
        ay_got = {
            "policy.class_name": ay_pol.get("class_name"),
            "wm_amp": ay.get("wm_amp"),
            "latent_windows": ay.get("latent_windows"),
            "latent_recon_images": ay.get("latent_recon_images"),
            "depth_recon_clean": ay.get("depth_recon_clean"),
            "latent_weight": ay.get("latent_weight"),
            "latent_recon_weight": ay.get("latent_recon_weight"),
            "aux_height_weight": ay.get("aux_height_weight"),
            "seed": ay.get("seed"),
        }
        ay_exp = {
            "policy.class_name": "EncoderActorCritic", "wm_amp": "bf16", "latent_windows": 512,
            "latent_recon_images": 512, "depth_recon_clean": True, "latent_weight": 1.0,
            "latent_recon_weight": 1.0, "aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT, "seed": EXPECTED_SEED,
        }
        ay_bad = {k: {"expected": ay_exp[k], "actual": ay_got[k]} for k in ay_exp if ay_got[k] != ay_exp[k]}
        if ay_bad:
            fatal("unexpected_config_agent_yaml", f"params/agent.yaml mismatch: {ay_bad}")
        agent_yaml_check = {"path": str(agent_yaml_path), "sha256": _sha256_file(agent_yaml_path), "passed": True, **ay_got}
    else:
        agent_yaml_check = {
            "path": str(agent_yaml_path) if agent_yaml_path else None,
            "passed": None,
            "note": "params/agent.yaml not present (CPU/fake runner test); policy class verified on runner.ac instead",
        }

    runtime_agent = _canonical_yaml_load(c)
    adiffs = _diff_records(runtime_agent, h0_agent, ignore_missing_none_in_runtime=True)
    allowed_agent, unexpected_agent = [], []
    for path, cur, ref in adiffs:
        if path == "/max_iterations" and (expected_max is None or cur == expected_max) and ref == 30000:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized max_iterations"})
        elif path == "/seed" and cur == EXPECTED_SEED and ref == 42:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized Phase 2A training seed"})
        elif path == "/run_name" and isinstance(cur, str):
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "runtime run_name (CUDA_VISIBLE_DEVICES suffix)"})
        elif path == "/policy/class_name" and cur == "<MISSING>" and ref == "ActorCritic":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "pinned depth EncoderActorCritic (popped by build_actor_critic; params/agent.yaml verified = EncoderActorCritic)"})
        elif path == "/policy/encoder_configs" and ref is None and isinstance(cur, dict) and set(cur) == {"depth_image"}:
            allowed_agent.append({"path": path, "runtime": "AcpDepthEncoderConv2dCfg[channels=[16,32],k=3,s=2,p=1,hidden=[128],out=64,ELU]", "h0": ref, "reason": "pinned depth Conv2d encoder config"})
        elif path == "/wm_amp" and cur == "bf16" and ref == "none":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "pinned G1AcpDepthTrackRunnerCfg wm_amp=bf16"})
        elif path == "/experiment_name" and cur == "g1AcpDepthTrackV1" and ref == "g1AcpTrackV1":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "depth task experiment/run root"})
        elif path == "/wm_batch" and cur == EXPECTED_WM_BATCH and ref == 2048 and EXPECTED_WM_BATCH != 2048:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized matched-scale profile (WM batch windows scaled with num_envs; utd unchanged)"})
        elif path == "/wm_batches" and cur == EXPECTED_WM_BATCHES and ref == 10 and EXPECTED_WM_BATCHES != 10:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized matched-scale profile (WM updates per iter; utd unchanged)"})
        elif path == "/pi_batch" and cur == EXPECTED_PI_BATCH and ref == 2048 and EXPECTED_PI_BATCH != 2048:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized matched-scale profile (policy starts scaled with num_envs; starts per transition unchanged)"})
        elif path == "/cuda_graph_policy" and cur is False and ref is True and EXPECTED_CUDA_GRAPH_POLICY is False:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized memory-only feasibility probe: cuda_graph_policy disabled (zero change to math, batch sizes, UTD, samples)"})
        elif path == "/compile" and cur is False and ref is True and HOOK_PROFILE == "probe":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized hook-enabled probe profile: uncompiled replica"})
        elif path == "/compile_policy" and cur is False and ref is True and HOOK_PROFILE == "probe":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized hook-enabled probe profile: uncompiled policy replica"})
        elif path == "/cuda_graph_wm" and cur is False and ref is True and HOOK_PROFILE == "probe":
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized hook-enabled probe profile: eager WM replica"})
        elif path == "/wm_only_iters" and cur == EXPECTED_WM_ONLY_ITERS:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized wm_only_iters (smoke)"})
        elif path == "/save_interval" and cur == EXPECTED_SAVE_INTERVAL:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized save_interval"})
        elif path == "/log_interval" and cur == EXPECTED_LOG_INTERVAL:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized log_interval"})
        elif path == "/resume" and cur is True and ref is False:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "resume run"})
        elif path in ("/load_run", "/load_checkpoint") and resumed:
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "resume run"})
        elif _is_allowed_aux_agent_diff(path, cur, ref):
            allowed_agent.append({"path": path, "runtime": cur, "h0": ref, "reason": "Phase 3B I-R matched aux_height_weight (pinned expected via P3B_EXPECTED_AUX_HEIGHT_WEIGHT)"})
        else:
            unexpected_agent.append({"path": path, "runtime": cur, "h0": ref})
    if unexpected_agent:
        fatal("unexpected_config_agent_diff", f"runtime agent config differs from H0: {unexpected_agent[:10]}",
              {"diffs": unexpected_agent[:50]})
    ac_cls_name = type(getattr(runner, "ac", None)).__name__
    if ac_cls_name != "EncoderActorCritic":
        fatal("unexpected_policy_class", f"runner.ac class {ac_cls_name!r} != 'EncoderActorCritic'")
    if not hasattr(runner.ac, "encoders"):
        fatal("unexpected_policy_encoder", "runner.ac has no encoders (EncoderActorCritic expected)")

    try:
        from instinct_mj.utils.dict import class_to_dict

        runtime_env = _canonical_yaml_load(class_to_dict(runner.unwrapped.cfg))
    except Exception as exc:  # noqa: BLE001
        fatal("env_config_dump_failed", f"cannot convert env cfg: {type(exc).__name__}: {exc}")
    ediffs = _diff_records(runtime_env, h0_env)
    allowed_env, unexpected_env = [], []
    for path, cur, ref in ediffs:
        if path == "/seed" and cur == EXPECTED_SEED and ref == 42:
            allowed_env.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized Phase 2A training seed"})
        elif path == "/tracker_perception" and cur == "depth" and ref == "heightmap":
            allowed_env.append({"path": path, "runtime": cur, "h0": ref, "reason": "pinned depth perception"})
        elif path == "/run_name" and cur == "g1AcpDepthTrackV1" and ref == "g1AcpTrackV1":
            allowed_env.append({"path": path, "runtime": cur, "h0": ref, "reason": "depth task run_name"})
        elif path == "/observations/policy/concatenate_terms" and cur is False and ref is True:
            allowed_env.append({"path": path, "runtime": cur, "h0": ref, "reason": "depth group keeps (C,H,W) for Conv2d encoder"})
        elif path == "/observations/policy/terms/depth_image" and isinstance(cur, dict) and ref == "<MISSING>":
            allowed_env.append({"path": path, "runtime": "depth_image ObsTermCfg", "h0": ref, "reason": "pinned depth_image observation term"})
        elif path == "/observations/policy/terms/tracker_height_scan" and cur == "<MISSING>" and isinstance(ref, dict):
            allowed_env.append({"path": path, "runtime": cur, "h0": "tracker_height_scan ObsTermCfg", "reason": "heightmap tracker scan replaced by depth_image"})
        elif path == "/events/randomize_camera_offsets" and isinstance(cur, dict) and ref == "<MISSING>":
            allowed_env.append({"path": path, "runtime": "randomize_camera_offsets EventTermCfg", "h0": ref, "reason": "pinned depth camera pose DR"})
        elif path == "/scene/sensors.len" and cur == 7 and ref == 6:
            allowed_env.append({"path": path, "runtime": cur, "h0": ref, "reason": "depth camera sensor added"})
        elif path in ("/scene/num_envs", "/scene/terrain/num_envs") and cur == EXPECTED_ENVS and ref == 2048 and EXPECTED_ENVS != 2048:
            allowed_env.append({"path": path, "runtime": cur, "h0": ref, "reason": "authorized matched-scale profile num_envs (expected via P1B_EXPECTED_ENVS)"})
        else:
            unexpected_env.append({"path": path, "runtime": cur, "h0": ref})
    if unexpected_env:
        fatal("unexpected_config_env_diff", f"runtime env config differs from H0: {unexpected_env[:10]}", {"diffs": unexpected_env[:50]})
    runtime_env_seed = runtime_env.get("seed") if isinstance(runtime_env, dict) else None
    if runtime_env_seed != EXPECTED_SEED:
        fatal("unexpected_env_seed", f"runtime env seed {runtime_env_seed!r} != expected Phase 2A seed {EXPECTED_SEED}")
    utd_expected = float(runner.N) * float(c["replay_ratio"]) / (float(c["wm_batches"]) * float(c["wm_batch"]) * float(c["wm_window"]))
    info = {
        "ok": True,
        "task": TASK,
        "h0_params_dir": str(h0_dir),
        "h0_env_sha256": env_sha,
        "h0_agent_sha256": agent_sha,
        "depth_checks": depth_checks,
        "depth_mismatches": {},
        "encoder_checks": enc_checks,
        "agent_yaml_check": agent_yaml_check,
        "allowed_agent_diffs": allowed_agent,
        "allowed_env_diffs": allowed_env,
        "unexpected_agent_diffs": [],
        "unexpected_env_diffs": [],
        "env_diff_count": len(unexpected_env),
        "allowed_env_diff_count": len(allowed_env),
        "required_checked": len(required_agent) + 1,
        "runner_ac_class_name": ac_cls_name,
        "resumed": resumed,
        "load_run": load_run if resumed else None,
        "load_checkpoint": load_ckpt if resumed else None,
        "dimensions": {
            "num_envs": int(runner.N),
            "max_iterations": int(c["max_iterations"]),
            "wm_only_iters": int(c["wm_only_iters"]),
            "save_interval": int(c["save_interval"]),
            "log_interval": int(c["log_interval"]),
            "seed": int(c["seed"]),
            "utd": None,  # filled by _verify_post_setup once setup_training has computed it
        },
        "expected_envs": EXPECTED_ENVS,
        "expected_wm_batch": EXPECTED_WM_BATCH,
        "expected_wm_batches": EXPECTED_WM_BATCHES,
        "expected_pi_batch": EXPECTED_PI_BATCH,
        "expected_cuda_graph_policy": EXPECTED_CUDA_GRAPH_POLICY,
        "expected_aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
        "profile": {
            "num_envs": EXPECTED_ENVS, "wm_batch": EXPECTED_WM_BATCH, "wm_batches": EXPECTED_WM_BATCHES,
            "pi_batch": EXPECTED_PI_BATCH, "cuda_graph_policy": EXPECTED_CUDA_GRAPH_POLICY, "wm_window": 8, "replay_ratio": 16.0,
            "utd": float(runner.N) * float(c["replay_ratio"]) / (float(c["wm_batches"]) * float(c["wm_batch"]) * float(c["wm_window"])),
            "matched_scale_note": "default locked 2048 profile: num_envs 2048, wm_batch 2048, wm_batches 10, pi_batch 2048; matched-1024 profile halves num_envs/wm_batch/pi_batch keeping wm_batches 10/replay_ratio 16/wm_window 8 -> identical utd=0.2, WM windows per env transition 2.0, policy starts per env transition 0.2",
        },
        "expected_seed": EXPECTED_SEED,
        "expected_max_iters": expected_max,
        "expected_wm_only_iters": EXPECTED_WM_ONLY_ITERS,
        "expected_save_interval": EXPECTED_SAVE_INTERVAL,
        "expected_log_interval": EXPECTED_LOG_INTERVAL,
        "utd": None,
        "utd_expected": float(utd_expected),
        "utd_verified_post_setup": False,
        "rwis_alpha": _rwis_alpha(),
    }
    STATE["config_check"] = info
    _atomic_json("config_runtime_check.json", info)
    return info


def _verify_post_setup(runner, info: dict) -> dict:
    """Validate attributes that ACPRunner.setup_training only sets mid-setup (runner.utd, wm, depth_enc, latent_dec, opt_wm).

    Runs right after ``orig_setup`` returns; refreshes config_runtime_check.json with the real utd,
    depth runtime checks and the post-setup guards.
    """
    import torch

    c = runner.cfg
    utd_expected = float(runner.N) * float(c["replay_ratio"]) / (float(c["wm_batches"]) * float(c["wm_batch"]) * float(c["wm_window"]))
    utd = getattr(runner, "utd", None)
    if not isinstance(utd, (int, float)) or isinstance(utd, bool) or abs(float(utd) - utd_expected) > 1e-12:
        fatal("unexpected_utd", f"runner.utd {utd} != {utd_expected}")
    if getattr(runner, "term_head", None) is not None:
        fatal("unexpected_term_head", "term_head built although term_source=analytic")
    if getattr(runner, "planner", None) is not None:
        fatal("unexpected_planner", "planner built although contact_source=reference")

    # ---- depth runtime parity ----
    if not getattr(runner, "has_depth", False) or getattr(runner, "depth_spec", None) is None:
        fatal("depth_runtime_missing", "runner.has_depth / depth_spec False after setup_training")
    ds = runner.depth_spec
    depth_rt = {
        "has_depth": bool(runner.has_depth),
        "channels": int(ds.channels),
        "height": int(ds.height),
        "width": int(ds.width),
        "skip": int(ds.skip),
        "max_delay": int(ds.max_delay),
        "history_back": int(ds.history_back),
        "recon_clean": bool(ds.recon_clean),
        "obs_slice_start": int(ds.obs_slice.start),
        "obs_slice_stop": int(ds.obs_slice.stop),
        "policy_obs_dim": int(runner.policy_obs_dim),
        "depth_start": int(runner.depth_start),
        "z_dim": int(runner.z_dim),
        "wm_amp_dtype": str(runner.wm_amp_dtype),
        "networks_amp_dtype": str(getattr(__import__("instinct_mj.rl.supermimic.networks", fromlist=["AMP_DTYPE"]), "AMP_DTYPE", None)),
    }
    bad_rt = {}
    for k, exp in (("channels", DEPTH_CHANNELS), ("height", DEPTH_SHAPE[0]), ("width", DEPTH_SHAPE[1]),
                   ("skip", DEPTH_SKIP), ("max_delay", DEPTH_MAX_DELAY), ("history_back", DEPTH_HISTORY_BACK),
                   ("recon_clean", True), ("z_dim", 64)):
        if depth_rt[k] != exp:
            bad_rt[k] = {"expected": exp, "actual": depth_rt[k]}
    if depth_rt["obs_slice_stop"] != depth_rt["policy_obs_dim"]:
        bad_rt["obs_slice_stop"] = {"expected": depth_rt["policy_obs_dim"], "actual": depth_rt["obs_slice_stop"]}
    if depth_rt["obs_slice_start"] != depth_rt["policy_obs_dim"] - DEPTH_CHANNELS * DEPTH_SHAPE[0] * DEPTH_SHAPE[1]:
        bad_rt["obs_slice_start"] = {"expected": depth_rt["policy_obs_dim"] - DEPTH_CHANNELS * DEPTH_SHAPE[0] * DEPTH_SHAPE[1], "actual": depth_rt["obs_slice_start"]}
    if depth_rt["wm_amp_dtype"] != "torch.bfloat16" or depth_rt["networks_amp_dtype"] != "torch.bfloat16":
        bad_rt["wm_amp"] = {"expected": "torch.bfloat16", "actual": [depth_rt["wm_amp_dtype"], depth_rt["networks_amp_dtype"]]}
    if bad_rt:
        fatal("unexpected_depth_runtime", f"depth runtime parity mismatch: {bad_rt}", {"mismatches": bad_rt})

    # module architecture summary
    def _mod_summary(m):
        if m is None:
            return None
        total = sum(int(p.numel()) for p in m.parameters())
        shapes = []
        for n, mod in m.named_modules():
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
                shapes.append({"name": n, "type": type(mod).__name__, "in": int(mod.in_features if isinstance(mod, torch.nn.Linear) else mod.in_channels),
                               "out": int(mod.out_features if isinstance(mod, torch.nn.Linear) else mod.out_channels),
                               "kernel": list(mod.kernel_size) if isinstance(mod, torch.nn.Conv2d) else None,
                               "stride": list(mod.stride) if isinstance(mod, torch.nn.Conv2d) else None,
                               "padding": list(mod.padding) if isinstance(mod, torch.nn.Conv2d) else None})
        return {"class": type(m).__name__, "params": total, "layers": shapes}

    ac_sum = _mod_summary(runner.ac)
    depth_enc_sum = _mod_summary(runner.depth_enc)
    latent_dec_sum = _mod_summary(runner.latent_dec)
    wm_sum = _mod_summary(runner.wm)
    wm_attrs = {k: (int(v) if isinstance(v, (int,)) and not isinstance(v, bool) else (float(v) if isinstance(v, (float,)) else str(v)))
                for k, v in vars(runner.wm).items() if isinstance(v, (int, float, str, bool, type(None))) and k in
                ("in_dim", "out_dim", "z_dim", "xi_dim", "num_joints", "substep_c", "dt", "decimation")}
    # optimizer parameter-set contract (Phase 3B: includes the opt-in height_head in fused Adam when enabled)
    c_aux = c.get("aux_height_weight", 0.0)
    if not isinstance(c_aux, (int, float)) or isinstance(c_aux, bool) or not math.isfinite(float(c_aux)):
        fatal("unexpected_aux_height_weight", f"cfg aux_height_weight invalid: {c_aux!r}")
    if float(c_aux) != float(EXPECTED_AUX_HEIGHT_WEIGHT):
        fatal("unexpected_aux_height_weight", f"cfg aux_height_weight {float(c_aux)} != expected {EXPECTED_AUX_HEIGHT_WEIGHT}")
    aux_enabled = EXPECTED_AUX_HEIGHT_WEIGHT > 0.0
    pi_ids = _param_ids(runner.opt_pi)
    wm_opt_ids = _param_ids(runner.opt_wm)
    actor_ids = _module_param_ids(runner.ac.actor)
    depth_ids = _module_param_ids(runner.depth_enc)
    latent_ids = _module_param_ids(runner.latent_dec)
    wm_ids = _module_param_ids(runner.wm)
    ac_ids = _module_param_ids(runner.ac)
    head = getattr(runner, "height_head", None)
    head_ids = _module_param_ids(head) if head is not None else set()
    wm_expected_ids = wm_ids | depth_ids | latent_ids | head_ids
    actor_linears = [m_ for m_ in runner.ac.actor.modules() if isinstance(m_, torch.nn.Linear)]
    actor_in = int(actor_linears[0].in_features) if actor_linears else None
    actor_out = int(actor_linears[-1].out_features) if actor_linears else None
    if actor_in != 469 or actor_out != 23:
        fatal("unexpected_actor_width", f"depth actor width {actor_in}->{actor_out} != pinned 469->23 (405 + 64 latent)")
    aux_checks = {
        "expected_aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
        "cfg_aux_height_weight": float(c_aux),
        "height_head_present": head is not None,
        "actor_width_in": actor_in,
        "actor_width_out": actor_out,
        "height_head_outside_ac": bool(head_ids and not (head_ids & ac_ids)) if head is not None else None,
        "height_head_param_numel": int(sum(int(p_.numel()) for p_ in head.parameters())) if head is not None else 0,
        "height_head_tensor_count": int(len(list(head.parameters()))) if head is not None else 0,
    }
    if aux_enabled:
        if head is None:
            fatal("aux_head_missing", "aux_height_weight=1.0 but runner.height_head is None after setup_training")
        if not isinstance(head, torch.nn.Sequential) or len(head) != 3:
            fatal("aux_head_arch", f"height_head is not the pinned 3-layer nn.Sequential: {head!r}")
        if not (isinstance(head[0], torch.nn.Linear) and isinstance(head[1], torch.nn.ELU) and isinstance(head[2], torch.nn.Linear)):
            fatal("aux_head_arch", f"height_head layer types mismatch: {[type(m_).__name__ for m_ in head]}")
        if (head[0].in_features, head[0].out_features) != (64, 128) or (head[2].in_features, head[2].out_features) != (128, 63):
            fatal("aux_head_arch", "height_head Linear dimensions mismatch (expected 64 -> 128 -> 63)")
        head_param_list = list(head.parameters())
        head_param_numel = int(sum(int(p_.numel()) for p_ in head_param_list))
        if len(head_param_list) != AUX_HEAD_TENSOR_COUNT or head_param_numel != AUX_HEAD_PARAM_COUNT:
            fatal("aux_head_params", f"height_head must have {AUX_HEAD_TENSOR_COUNT} tensors / {AUX_HEAD_PARAM_COUNT} params, got {len(head_param_list)} / {head_param_numel}")
        if any(p_.dtype != torch.float32 for p_ in head_param_list):
            fatal("aux_head_dtype", "height_head parameters must all be float32")
        head_sd = head.state_dict()
        if tuple(head_sd.keys()) != AUX_HEAD_KEYS:
            fatal("aux_head_keys", f"height_head state_dict keys {tuple(head_sd.keys())} != {AUX_HEAD_KEYS}")
        for k_, v_ in head_sd.items():
            if tuple(v_.shape) != AUX_HEAD_SHAPES[k_] or v_.dtype != torch.float32:
                fatal("aux_head_shapes", f"height_head {k_} shape/dtype mismatch: {tuple(v_.shape)} / {v_.dtype}")
            if not bool(torch.isfinite(v_).all().item()):
                fatal("aux_head_nonfinite", f"height_head {k_} contains non-finite values after init")
        if head_ids & ac_ids:
            fatal("aux_head_inside_ac", "height_head parameters overlap runner.ac parameters (must be registered outside ac)")
        if any(m_ is head for m_ in runner.ac.modules()):
            fatal("aux_head_inside_ac", "height_head module is registered inside runner.ac")
        adam_opt = getattr(getattr(runner, "opt_wm", None), "adam", None)
        muon_opt = getattr(getattr(runner, "opt_wm", None), "muon", None)
        adam_groups = list(getattr(adam_opt, "param_groups", []))
        adam_ids = {id(p_) for g in adam_groups for p_ in g["params"]}
        muon_ids = {id(p_) for g in getattr(muon_opt, "param_groups", []) for p_ in g["params"]} if muon_opt is not None else set()
        if len(head_ids) != AUX_HEAD_TENSOR_COUNT:
            fatal("aux_head_not_in_adam", f"height_head parameter id count {len(head_ids)} != {AUX_HEAD_TENSOR_COUNT}")
        if not head_ids <= adam_ids:
            fatal("aux_head_not_in_adam", "height_head parameters are not all in opt_wm fused Adam param groups")
        if head_ids & muon_ids:
            fatal("aux_head_in_muon", "height_head parameters must not appear in opt_wm Muon param groups")
        if not adam_groups or not all(bool(g.get("fused", False)) for g in adam_groups):
            fatal("aux_opt_not_fused_adam", f"opt_wm Adam param groups are not fused: {[g.get('fused') for g in adam_groups]}")
        aux_checks["height_head_in_fused_adam"] = True
        aux_checks["height_head_in_muon"] = False
        opt_checks = {
            "opt_pi_params": len(pi_ids),
            "actor_params": len(actor_ids),
            "opt_pi_equals_actor": pi_ids == actor_ids,
            "opt_pi_overlap_depth_enc": len(pi_ids & depth_ids),
            "opt_pi_overlap_latent_dec": len(pi_ids & latent_ids),
            "opt_pi_overlap_wm": len(pi_ids & wm_ids),
            "opt_pi_overlap_height_head": len(pi_ids & head_ids),
            "opt_wm_equals_wm_depth_enc_latent_dec": wm_opt_ids == (wm_ids | depth_ids | latent_ids),
            "opt_wm_equals_wm_depth_enc_latent_dec_height_head": wm_opt_ids == wm_expected_ids,
            "opt_wm_params": len(wm_opt_ids),
            "wm_params": len(wm_ids),
            "depth_enc_params": len(depth_ids),
            "latent_dec_params": len(latent_ids),
            "height_head_params": len(head_ids),
            "height_head_param_numel": head_param_numel,
            "ac_params": len(ac_ids),
            "actor_width_dims": [actor_in, actor_out],
        }
    else:
        if head is not None:
            fatal("aux_head_unexpected", "aux_height_weight=0.0 but runner.height_head is not None")
        if _module_param_ids(head) if head is not None else set():
            fatal("aux_head_unexpected", "height_head parameters present although aux_height_weight=0.0")
        aux_checks["height_head_in_fused_adam"] = None
        aux_checks["height_head_in_muon"] = None
        opt_checks = {
            "opt_pi_params": len(pi_ids),
            "actor_params": len(actor_ids),
            "opt_pi_equals_actor": pi_ids == actor_ids,
            "opt_pi_overlap_depth_enc": len(pi_ids & depth_ids),
            "opt_pi_overlap_latent_dec": len(pi_ids & latent_ids),
            "opt_pi_overlap_wm": len(pi_ids & wm_ids),
            "opt_pi_overlap_height_head": 0,
            "opt_wm_equals_wm_depth_enc_latent_dec": wm_opt_ids == (wm_ids | depth_ids | latent_ids),
            "opt_wm_equals_wm_depth_enc_latent_dec_height_head": wm_opt_ids == wm_expected_ids,
            "opt_wm_params": len(wm_opt_ids),
            "wm_params": len(wm_ids),
            "depth_enc_params": len(depth_ids),
            "latent_dec_params": len(latent_ids),
            "height_head_params": 0,
            "height_head_param_numel": 0,
            "ac_params": len(ac_ids),
            "actor_width_dims": [actor_in, actor_out],
        }
    if opt_checks["opt_pi_overlap_depth_enc"] != 0 or not opt_checks["opt_pi_equals_actor"] or not opt_checks["opt_wm_equals_wm_depth_enc_latent_dec_height_head"]:
        fatal("unexpected_optimizer_split", f"depth optimizer split mismatch: {opt_checks}", {"opt_checks": opt_checks})
    pol_norm = runner.pol_norm
    norm_check = {
        "class": type(pol_norm).__name__,
        "mean_shape": list(pol_norm._mean.shape) if hasattr(pol_norm, "_mean") else None,
        "std_shape": list(pol_norm._std.shape) if hasattr(pol_norm, "_std") else None,
    }
    info["utd"] = float(utd)
    info["utd_expected"] = float(utd_expected)
    info["utd_verified_post_setup"] = True
    info["dimensions"]["utd"] = float(utd)
    info["post_setup_checks"] = {"utd": float(utd), "term_head_none": True, "planner_none": True}
    info["profile"] = {
        "num_envs": int(runner.N), "wm_batch": int(c["wm_batch"]), "wm_batches": int(c["wm_batches"]),
        "pi_batch": int(c["pi_batch"]), "cuda_graph_policy": bool(c.get("cuda_graph_policy", True)),
        "wm_window": int(c["wm_window"]), "replay_ratio": float(c["replay_ratio"]),
        "utd": float(utd), "expected_wm_batch": EXPECTED_WM_BATCH, "expected_wm_batches": EXPECTED_WM_BATCHES,
        "expected_pi_batch": EXPECTED_PI_BATCH, "expected_envs": EXPECTED_ENVS,
        "expected_cuda_graph_policy": EXPECTED_CUDA_GRAPH_POLICY,
    }
    info["depth_runtime"] = depth_rt
    info["depth_architecture"] = {
        "ac": ac_sum, "depth_enc": depth_enc_sum, "latent_dec": latent_dec_sum, "wm": wm_sum,
        "wm_scalar_attrs": wm_attrs, "optimizers": opt_checks, "pol_norm": norm_check,
        "wm_amp": c.get("wm_amp"), "depth_recon_clean": c.get("depth_recon_clean"),
        "latent_windows": c.get("latent_windows"), "latent_recon_images": c.get("latent_recon_images"),
        "aux_height_checks": aux_checks,
    }
    STATE["config_check"] = info
    _atomic_json("config_runtime_check.json", info)
    return info


def _check_params_finite(runner) -> None:
    import torch

    for key in ("wm", "ac", "critic", "depth_enc", "latent_dec", "height_head", "term_head"):
        mod = getattr(runner, key, None)
        if mod is None or not hasattr(mod, "parameters"):
            continue
        ps = list(mod.parameters())
        if not ps:
            continue
        flags = [torch.isfinite(p.detach()).all() for p in ps]
        _require(torch.stack(flags).all(), "nonfinite_weights", f"non-finite parameter detected in runner.{key}")
    bins = getattr(runner, "reset_bins", None)
    if bins is not None and getattr(bins, "_p1b_patched", False):
        ok = torch.isfinite(bins.bin_p).all() & torch.isfinite(bins.effort).all() & torch.isfinite(bins.value).all()
        _require(ok, "nonfinite_bins", "non-finite ReturnBins state (bin_p / effort / value)")


def _wm_expected_result_keys(runner) -> tuple[str, ...]:
    """Complete expected wm_update outputs (runner.py:1055-1060) for the active modality/heads."""
    keys = ["wm", "wm8", "bce"]
    if getattr(runner, "has_depth", False):
        keys += ["latent", "latent_k", "recon"]
    height_head = getattr(runner, "height_head", None)
    aux_weight = float(getattr(runner, "aux_height_weight", 0.0) or 0.0)
    if height_head is not None or aux_weight > 0.0:
        keys += ["aux_height"]
    if getattr(runner, "term_head", None) is not None:
        keys += ["term_bce", "term_pos", "term_pred"]
    return tuple(keys)


def _validate_wm_update_outputs(runner, out) -> None:
    """Validate the COMPLETE expected WM result keys as NON-EMPTY FINITE torch.Tensors (raises HookError).

    R3 P1 #6: plain Python numeric values (e.g. 2.0 / int) and empty tensors (numel == 0) are rejected
    before any success/finite counter increments or metric aggregation.
    """
    import torch

    if not isinstance(out, dict):
        raise HookError(f"wm_update returned non-dict output: {type(out).__name__}")
    expected = _wm_expected_result_keys(runner)
    missing = [k for k in expected if k not in out]
    if missing:
        raise HookError(f"wm_update output missing required keys {missing} (expected {list(expected)})")
    finite_flags = []
    for k in expected:
        v = out[k]
        if not isinstance(v, torch.Tensor):
            raise HookError(f"wm_update output {k!r} is not a torch.Tensor: {type(v).__name__}")
        if int(v.numel()) <= 0:
            raise HookError(f"wm_update output {k!r} is an empty tensor (numel=0, shape={tuple(v.shape)})")
        if v.is_complex():
            raise HookError(f"wm_update output {k!r} is a complex tensor (dtype={v.dtype}); real finite tensor required")
        # R4 P1 #6: check finiteness on the ORIGINAL tensor BEFORE any dtype conversion.
        finite_flags.append(torch.isfinite(v.detach()).all())
    if finite_flags and not bool(torch.stack(finite_flags).all().item()):
        bad = [k for k in expected if not bool(torch.isfinite(out[k].detach()).all().item())]
        raise HookError(f"wm_update output contains non-finite values in keys {bad}")


def _check_wm_update_full_finite(runner, out) -> None:
    """D #6: every successful WM update checks complete output keys + finite outputs, gradients, parameters, optimizer state."""
    import torch

    try:
        _validate_wm_update_outputs(runner, out)
    except HookError as exc:
        fatal("wm_output_invalid", str(exc))
    modules = list(getattr(runner, "wm_modules", []) or [])
    if not modules:
        fatal("wm_modules_missing", "runner.wm_modules missing/empty after setup_training")
    for mi, mod in enumerate(modules):
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                fatal("wm_missing_grad", f"WM parameter module {mi} {name} has no gradient after WM update")
            _require(torch.isfinite(p.grad).all(), "nonfinite_wm_grad",
                     f"non-finite gradient in WM module {mi} parameter {name}")
    _check_params_finite(runner)
    opt = getattr(runner, "opt_wm", None)
    state_entries = 0
    for sub_name in ("adam", "muon"):
        sub = getattr(opt, sub_name, None)
        st = getattr(sub, "state", None) or {}
        for _p, st_d in st.items():
            if not isinstance(st_d, dict):
                fatal("opt_wm_state_invalid", f"opt_wm.{sub_name}.state entry is not a dict")
            for k_, v_ in st_d.items():
                if torch.is_tensor(v_):
                    state_entries += 1
                    _require(torch.isfinite(v_.detach().double()).all(), "nonfinite_opt_wm_state",
                             f"non-finite opt_wm.{sub_name} state tensor {k_}")
                elif isinstance(v_, (int, float)) and not isinstance(v_, bool):
                    if not math.isfinite(float(v_)):
                        fatal("nonfinite_opt_wm_state", f"non-finite opt_wm.{sub_name} scalar state {k_}={v_}")
                elif v_ is not None:
                    fatal("opt_wm_state_invalid", f"unexpected opt_wm.{sub_name} state value type for {k_}: {type(v_).__name__}")
    if state_entries == 0:
        fatal("opt_wm_state_missing", "opt_wm has no tensor state after WM update")


# ------------------------------------------------------------------ metrics / report
def _compute_eligible_counts(runner):
    import torch

    S = STATE["stats"]
    dev = torch.device(S["device"])
    bins = getattr(runner, "reset_bins", None)
    buf = getattr(runner, "buffer", None)
    if bins is None or buf is None or int(buf.size) <= 0:
        return [0] * ACTIVE_BIN_COUNT, [0] * len(TRAIN_IDS), 0
    size = int(buf.size)
    motion = runner.motion
    dt = _dev_tensors(dev)
    rows = buf._row(torch.arange(size, device=dev))
    f = buf.data["f"][rows].long().to(dev)
    ep = buf.data["ep_step"][rows].long().to(dev)
    age = torch.arange(size, device=dev).unsqueeze(1)
    clip = motion.clip_id[f.to(motion.clip_id.device)].to(dev).long()
    ok = (f <= motion.clip_end[clip.to(motion.clip_end.device)].to(dev)) & (age >= torch.clamp(ep, max=int(buf.history_back)))
    cidx = dt["clip_to_idx"][clip.clamp(0, MOTION_COUNT - 1)]
    _require((~ok | (cidx >= 0)).all(), "other_clip_eligible", "eligible imagination state outside the 8 train clips")
    mask = ok & (cidx >= 0)
    f_sel, clip_sel, cidx_sel = f[mask], clip[mask], cidx[mask]
    if f_sel.numel() == 0:
        return [0] * ACTIVE_BIN_COUNT, [0] * len(TRAIN_IDS), 0
    local = (f_sel - motion.clip_start[clip_sel.to(motion.clip_start.device)].to(dev)).long()
    rt_sel = dt["rt"][cidx_sel]
    _require(((local >= 0) & (local < rt_sel)).all(), "eligible_local_frame", "eligible state local frame outside its clip")
    b_dev = bins.bin_offset.device
    b_global = bins.bin_of(clip_sel.to(b_dev), local.to(b_dev)).to(dev)
    b_local = bins._p1b_local[b_global].long()
    _require((b_local >= 0).all(), "eligible_bin", "eligible state outside the 31 active train bins")
    n_b = torch.bincount(b_local, minlength=ACTIVE_BIN_COUNT).double()
    per_clip = torch.bincount(cidx_sel, minlength=len(TRAIN_IDS)).double()
    return n_b.detach().cpu().tolist(), per_clip.detach().cpu().tolist(), int(mask.sum().item())


def _mean_of(s, n):
    return (float(s) / float(n)) if n and n > 0 else None


def _std_from(sum_sq, s, n):
    if not n or n <= 0:
        return None, None
    m = float(s) / float(n)
    var = max(float(sum_sq) / float(n) - m * m, 0.0)
    return m, math.sqrt(var)


def _bucket_clip(frames, rt):
    fr = frames[:rt]
    return {
        "0-19": float(sum(fr[0:20])),
        "20-39": float(sum(fr[20:40])),
        "40-49": float(sum(fr[40:50])),
        "50+": float(sum(fr[50:rt])),
        "frame0": float(fr[0]) if rt > 0 else 0.0,
    }


def _bin_dict_from_list(vals, as_int=False):
    out = {}
    for local, bid in enumerate(ACTIVE_BIN_IDS_SORTED):
        v = vals[local]
        out[str(int(bid))] = int(round(float(v))) if as_int else float(v)
    return out


def _per_clip_report(arr, scal):
    trans = arr["transitions_by_clip_frame"]
    resets = arr["resets_by_clip_frame"]
    terms = arr["terminations_by_clip_frame"]
    wins = arr["windows_by_clip_frame"]
    imags = arr["imag_starts_by_clip_frame"]
    tot_trans = float(sum(sum(r) for r in trans))
    tot_resets = float(sum(sum(r) for r in resets))
    tot_terms = float(sum(sum(r) for r in terms))
    tot_wins = float(sum(sum(r) for r in wins))
    tot_imags = float(sum(sum(r) for r in imags))
    per_clip = {}
    for ci, mid in enumerate(TRAIN_IDS):
        rt = TRAIN_RT[ci]
        trow = list(trans[ci][:rt])
        rrow = list(resets[ci][:rt])
        termrow = list(terms[ci][:rt])
        wrow = list(wins[ci][:rt])
        irow = list(imags[ci][:rt])
        t_tot, r_tot = float(sum(trow)), float(sum(rrow))
        w_tot, i_tot = float(sum(wrow)), float(sum(irow))
        early_n = int(math.ceil(0.25 * rt))
        b0_end = TRAIN_BIN_LISTS[ci][1][0] + TRAIN_BIN_LISTS[ci][2][0]  # first bin end (50)
        t_f0 = float(trow[0])
        t_bin0 = float(sum(trow[:b0_end]))
        t_early = float(sum(trow[:early_n]))
        r_f0 = float(rrow[0])
        r_bin0 = float(sum(rrow[:b0_end]))
        r_early = float(sum(rrow[:early_n]))
        per_clip[str(int(mid))] = {
            "motion_id": int(mid),
            "name": TRAIN_NAMES[ci],
            "tier": next((c.get("tier") for c in MS["raw_json"]["train_clips"] if int(c["motion_id"]) == int(mid)), None),
            "runtime_frames": int(rt),
            "transitions": int(round(t_tot)),
            "transitions_share": (t_tot / tot_trans) if tot_trans > 0 else 0.0,
            "transitions_frame0": int(round(t_f0)),
            "transitions_frame0_share_of_clip": (t_f0 / t_tot) if t_tot > 0 else 0.0,
            "transitions_bin0": int(round(t_bin0)),
            "transitions_bin0_share_of_clip": (t_bin0 / t_tot) if t_tot > 0 else 0.0,
            "transitions_early_0_25": int(round(t_early)),
            "transitions_early_0_25_share_of_clip": (t_early / t_tot) if t_tot > 0 else 0.0,
            "transitions_bucket": _bucket_clip(trow, rt),
            "resets": int(round(r_tot)),
            "resets_share": (r_tot / tot_resets) if tot_resets > 0 else 0.0,
            "resets_frame0": int(round(r_f0)),
            "resets_frame0_share_of_clip": (r_f0 / r_tot) if r_tot > 0 else 0.0,
            "resets_bin0": int(round(r_bin0)),
            "resets_bin0_share_of_clip": (r_bin0 / r_tot) if r_tot > 0 else 0.0,
            "resets_early_0_25": int(round(r_early)),
            "resets_early_0_25_share_of_clip": (r_early / r_tot) if r_tot > 0 else 0.0,
            "resets_bucket": _bucket_clip(rrow, rt),
            "terminations": int(round(sum(termrow))),
            "terminations_by_start_frame_total": int(round(sum(termrow))),
            "terminations_bucket": _bucket_clip(termrow, rt),
            "episodes_done": int(round(arr["per_clip_done"][ci])),
            "episodes_clip_end": int(round(arr["per_clip_clip_end"][ci])),
            "wm_windows": int(round(w_tot)),
            "wm_windows_share": (w_tot / tot_wins) if tot_wins > 0 else 0.0,
            "wm_windows_frame0": int(round(float(wrow[0]))),
            "wm_windows_bin0_share": (float(sum(wrow[:b0_end])) / w_tot) if w_tot > 0 else 0.0,
            "imagination_starts": int(round(i_tot)),
            "imagination_starts_share": (i_tot / tot_imags) if tot_imags > 0 else 0.0,
            "imagination_starts_frame0": int(round(float(irow[0]))),
            "imagination_starts_bin0_share": (float(sum(irow[:b0_end])) / i_tot) if i_tot > 0 else 0.0,
            "imagination_starts_early_0_25_share": (float(sum(irow[:early_n])) / i_tot) if i_tot > 0 else 0.0,
            "imagination_starts_bucket": _bucket_clip(irow, rt),
        }
    return per_clip


def _sub_lists(cur, prev):
    if isinstance(cur, list) and isinstance(prev, list) and len(cur) == len(prev):
        return [_sub_lists(a, b) for a, b in zip(cur, prev)]
    try:
        return float(cur) - float(prev)
    except Exception:  # noqa: BLE001
        return cur


def _leakage_and_invariants(snap: dict, counts: dict) -> dict:
    arr = snap["arrays"]
    leaks = {}
    for k in ("selection_clip", "collect_clip", "reset_clip", "window_clip", "imag_clip"):
        vals = arr[k]
        bad = sum(float(v) for i, v in enumerate(vals) if i not in TRAIN_ID_SET and float(v) != 0.0)
        if bad:
            leaks[k] = bad
    if leaks:
        fatal("clip_leakage_detected", f"clip ids outside the 8 locked train clips: {leaks}", {"leaks": leaks})
    trans = sum(sum(r) for r in arr["transitions_by_clip_frame"])
    resets = sum(sum(r) for r in arr["resets_by_clip_frame"])
    wins = sum(sum(r) for r in arr["windows_by_clip_frame"])
    imags = sum(sum(r) for r in arr["imag_starts_by_clip_frame"])
    m2n = sum(arr["m2_n_by_bin"])
    inv = {
        "transitions_equals_collect_env_transitions": abs(trans - float(counts.get("collect_env_transitions", 0))) < 0.5,
        "resets_equal_resets_total": abs(resets - float(counts.get("resets_total", 0))) < 0.5,
        "windows_equal_window_windows_total": abs(wins - float(counts.get("window_windows_total", 0))) < 0.5,
        "imagination_equal_policy_starts": abs(imags - float(counts.get("policy_starts", 0))) < 0.5,
        "m2_equal_m2_windows": abs(m2n - float(counts.get("m2_windows", 0))) < 0.5,
        "selection_equal_selection_envs": abs(sum(arr["selection_clip"]) - float(counts.get("selection_envs", 0))) < 0.5,
    }
    if not all(inv.values()):
        fatal("counter_invariant_failed", f"instrumentation counter invariants failed: {inv}", {"invariants": inv, "counts": counts})
    return inv


def _build_metrics_record(runner, reason, log_it, snap, prev_snap, n_b, elig_clip, elig_total, inv):
    import torch

    arr, scal = snap["arrays"], snap["scalars"]
    counts = dict(STATE["counts"])
    it = int(getattr(runner, "it", -1)) if runner is not None else -1
    now = time.time()
    learn_start = STATE.get("learn_t_start")
    learn_wall = (now - float(learn_start)) if learn_start else None
    it_per_s = (float(it) / learn_wall) if (learn_wall and learn_wall > 0 and it > 0) else None
    peak_vram = (torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0.0
    prev_arr = prev_snap["arrays"] if prev_snap else None

    wm_n = int(round(scal["wm_err_count"]))
    wm_dn = int(round(scal["i_wm_err_count"]))
    pol_n = int(round(scal["policy_count"]))
    pol_dn = int(round(scal["i_policy_count"]))
    ep_n = int(round(scal["ep_len_count"]))
    ep_dn = int(round(scal["i_ep_len_count"]))

    bins = getattr(runner, "reset_bins", None) if runner is not None else None
    if bins is None:
        bins = STATE.get("bins_ref")
    p_act = g_act = eff_act = cnt_act = wavg_act = None
    if bins is not None and getattr(bins, "_p1b_patched", False):
        idx = bins._p1b_active_idx
        p_act = [float(x) for x in bins.bin_p[idx].detach().cpu().tolist()]
        g_act = [float(x) for x in bins.bin_G[idx].detach().cpu().tolist()]
        eff_act = [float(x) for x in bins.effort[idx].detach().cpu().tolist()]
        cnt_act = [float(x) for x in bins.count[idx].detach().cpu().tolist()]
        wavg_act = [float(x) for x in bins.bin_w_avg[idx].detach().cpu().tolist()]
    zero31 = [0.0] * ACTIVE_BIN_COUNT
    p_act = p_act or zero31
    g_act = g_act or zero31
    eff_act = eff_act or zero31
    cnt_act = cnt_act or zero31
    wavg_act = wavg_act or zero31

    per_clip = _per_clip_report(arr, scal)
    tot_trans = float(sum(sum(r) for r in arr["transitions_by_clip_frame"]))
    tot_resets = float(sum(sum(r) for r in arr["resets_by_clip_frame"]))
    tot_wins = float(sum(sum(r) for r in arr["windows_by_clip_frame"]))
    tot_imags = float(sum(sum(r) for r in arr["imag_starts_by_clip_frame"]))

    # per-clip bin-0 imagination share (T1_C canonical)
    per_clip_bin0_imag_share = {}
    for ci, mid in enumerate(TRAIN_IDS):
        rt = TRAIN_RT[ci]
        irow = arr["imag_starts_by_clip_frame"][ci][:rt]
        tot = float(sum(irow))
        b0_end = TRAIN_BIN_LISTS[ci][1][0] + TRAIN_BIN_LISTS[ci][2][0]
        per_clip_bin0_imag_share[str(int(mid))] = (float(sum(irow[:b0_end])) / tot) if tot > 0 else 0.0

    m2_n = arr["m2_n_by_bin"]
    m2_s = arr["m2_e8_sum_by_bin"]
    m2_sq = arr["m2_e8_sq_by_bin"]
    im2_n = arr["i_m2_n_by_bin"]
    im2_s = arr["i_m2_e8_sum_by_bin"]
    im2_sq = arr["i_m2_e8_sq_by_bin"]
    m2_cum, m2_int = {}, {}
    for local, bid in enumerate(ACTIVE_BIN_IDS_SORTED):
        m, st = _std_from(m2_sq[local], m2_s[local], m2_n[local])
        m2_cum[str(int(bid))] = {"mean": m, "std": st, "n": int(round(float(m2_n[local])))}
        mi, sti = _std_from(im2_sq[local], im2_s[local], im2_n[local])
        m2_int[str(int(bid))] = {"mean": mi, "std": sti, "n": int(round(float(im2_n[local])))}

    per_bin = {}
    for local, bid in enumerate(ACTIVE_BIN_IDS_SORTED):
        mid, ci, _, f0, sz = MS["bin_owner"][int(bid)]
        clip_bin_local = TRAIN_BIN_LISTS[ci][0].index(int(bid))
        per_bin[str(int(bid))] = {
            "bin_id": int(bid),
            "clip_id": int(mid),
            "clip_index": int(ci),
            "bin_local_in_clip": int(clip_bin_local),
            "bin_local_active_order": int(local),
            "first": int(f0),
            "size": int(sz),
            "resets": int(round(float(arr["resets_by_bin"][local]))),
            "transitions": int(round(float(arr["transitions_by_bin"][local]))),
            "wm_windows": int(round(float(arr["windows_by_bin"][local]))),
            "imagination_starts": int(round(float(arr["imag_starts_by_bin"][local]))),
            "bin_p": float(p_act[local]),
            "bin_G": float(g_act[local]),
            "effort": float(eff_act[local]),
            "count": float(cnt_act[local]),
            "bin_w_avg": float(wavg_act[local]),
            "n_b": int(n_b[local]),
            "m2_train_mean": m2_cum[str(int(bid))]["mean"],
            "m2_train_std": m2_cum[str(int(bid))]["std"],
            "m2_train_n": m2_cum[str(int(bid))]["n"],
        }

    imag_cum = _bin_dict_from_list(arr["imag_starts_by_bin"], as_int=True)
    imag_int = _bin_dict_from_list(
        _sub_lists(arr["imag_starts_by_bin"], prev_arr["imag_starts_by_bin"]) if prev_arr else arr["imag_starts_by_bin"],
        as_int=True,
    )
    rwis_int = _bin_dict_from_list(arr["rwis_starts_by_bin"], as_int=True)
    unif_int = _bin_dict_from_list(arr["unif_starts_by_bin"], as_int=True)

    rec = {
        "schema_version": "phase1b_metrics_v1",
        "tag": TAG,
        "pid": os.getpid(),
        "ts": now,
        "ts_iso": _now_iso(),
        "reason": reason,
        "milestone": bool((log_it in MILESTONES) if log_it is not None else False),
        "iter": it,
        "log_it": log_it,
        "completed_iterations": it,
        "wall_s": now - STATE["start_epoch"],
        "learn_wall_s": learn_wall,
        "it_per_s": it_per_s,
        "peak_vram_gb": float(peak_vram),
        # ---- T1_C canonical top-level keys
        "wm_loss": _mean_of(scal["wm_loss_sum"], wm_n),
        "wm_err_8step": _mean_of(scal["wm_e8_sum"], wm_n),
        "wm_contact_bce": _mean_of(scal["wm_bce_sum"], wm_n),
        "wm_latent_err_window": _mean_of(scal["wm_latent_sum"], wm_n),
        "wm_latent_err_k": _mean_of(scal["wm_latent_k_sum"], wm_n),
        "wm_recon_l1": _mean_of(scal["wm_recon_sum"], wm_n),
        "wm_aux_height": _mean_of(scal["wm_aux_height_sum"], wm_n),
        "depth_metrics": {
            "wm/latent": _mean_of(scal["wm_latent_sum"], wm_n),
            "wm/latent_k": _mean_of(scal["wm_latent_k_sum"], wm_n),
            "wm/recon": _mean_of(scal["wm_recon_sum"], wm_n),
            "wm/aux_height": _mean_of(scal["wm_aux_height_sum"], wm_n),
            "count": wm_n,
            "source": "wm_update_passive",
        },
        "policy_loss": _mean_of(scal["policy_loss_sum"], pol_n),
        "value_loss": _mean_of(scal["value_loss_sum"], pol_n),
        "imagined_reward": _mean_of(scal["imag_r_sum"], pol_n),
        "imagination_survival": _mean_of(scal["surv_sum"], pol_n),
        "sim_ep_len": _mean_of(scal["ep_len_sum"], ep_n),
        "imagination_starts_cum": imag_cum,
        "imagination_starts_interval": imag_int,
        "return_bins_bin_p": _bin_dict_from_list(p_act),
        "return_bins_value": _bin_dict_from_list(g_act),
        "return_bins_effort": _bin_dict_from_list(eff_act),
        "return_bins_count": _bin_dict_from_list(cnt_act),
        "eligible_counts_n_b": {str(int(bid)): int(n_b[local]) for local, bid in enumerate(ACTIVE_BIN_IDS_SORTED)},
        "per_clip_bin0_imag_share": per_clip_bin0_imag_share,
        "m2_wm_8step_train_batch": m2_cum,
        "m2_wm_8step_train_batch_interval": m2_int,
        "m2_source": "train_wm_batch",
        # ---- extended detail
        "rwis_alpha": _rwis_alpha(),
        "counts": counts,
        "rwis": dict(STATE["rwis"]),
        "interval": {
            "wm_updates": wm_dn,
            "wm_loss": _mean_of(scal["i_wm_loss_sum"], wm_dn),
            "wm_err_8step": _mean_of(scal["i_wm_e8_sum"], wm_dn),
            "wm_contact_bce": _mean_of(scal["i_wm_bce_sum"], wm_dn),
            "wm_latent_err_window": _mean_of(scal["i_wm_latent_sum"], wm_dn),
            "wm_latent_err_k": _mean_of(scal["i_wm_latent_k_sum"], wm_dn),
            "wm_recon_l1": _mean_of(scal["i_wm_recon_sum"], wm_dn),
            "wm_aux_height": _mean_of(scal["i_wm_aux_height_sum"], wm_dn),
            "policy_updates": pol_dn,
            "policy_loss": _mean_of(scal["i_policy_loss_sum"], pol_dn),
            "value_loss": _mean_of(scal["i_value_loss_sum"], pol_dn),
            "imagined_reward": _mean_of(scal["i_imag_r_sum"], pol_dn),
            "grad_norm": _mean_of(scal["i_grad_norm_sum"], pol_dn),
            "imagination_survival": _mean_of(scal["i_surv_sum"], pol_dn),
            "sim_ep_len": _mean_of(scal["i_ep_len_sum"], ep_dn),
            "episodes_done": int(round(scal["i_done_sum"])),
            "rwis_imagination_starts_by_bin": rwis_int,
            "uniform_imagination_starts_by_bin": unif_int,
        },
        "per_clip": per_clip,
        "per_bin": per_bin,
        "eligible_total": int(elig_total),
        "eligible_by_clip": {str(int(mid)): int(elig_clip[ci]) for ci, mid in enumerate(TRAIN_IDS)},
        "totals": {
            "real_env_transitions": int(round(tot_trans)),
            "resets": int(round(tot_resets)),
            "wm_windows": int(round(tot_wins)),
            "imagination_starts": int(round(tot_imags)),
            "m2_train_windows": int(round(sum(m2_n))),
        },
        "checks": {
            "all_clip_ids_locked": True,
            "counter_invariants": inv,
            "config_verified": bool((STATE.get("config_check") or {}).get("ok")),
            "metadata_verified": bool(STATE.get("metadata_check")),
            "m2_capture_path": STATE.get("m2_capture_path"),
        },
    }
    return rec


def _write_frame_histograms(snap: dict, n_b: list, elig_clip: list) -> None:
    arr = snap["arrays"]
    out = {
        "ts": time.time(),
        "tag": TAG,
        "axis": "clip index order = train_motion_ids; frame index = clip-local start frame 0..rt-1",
        "train_ids": list(TRAIN_IDS),
        "runtime_frames": list(TRAIN_RT),
        "transitions_by_clip_frame": arr["transitions_by_clip_frame"],
        "resets_by_clip_frame": arr["resets_by_clip_frame"],
        "terminations_by_clip_frame": arr["terminations_by_clip_frame"],
        "windows_by_clip_frame": arr["windows_by_clip_frame"],
        "imag_starts_by_clip_frame": arr["imag_starts_by_clip_frame"],
        "active_bin_ids_sorted": list(ACTIVE_BIN_IDS_SORTED),
        "resets_by_bin": arr["resets_by_bin"],
        "transitions_by_bin": arr["transitions_by_bin"],
        "windows_by_bin": arr["windows_by_bin"],
        "imag_starts_by_bin": arr["imag_starts_by_bin"],
        "eligible_counts_n_b": n_b,
        "eligible_by_clip": elig_clip,
    }
    _atomic_json("frame_histograms.json", out)


def _torch_memory_gib() -> dict | None:
    """PyTorch CUDA peak allocated / reserved memory (GiB) of this process; None when CUDA is unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return {
            "max_memory_allocated_gib": float(torch.cuda.max_memory_allocated() / 2**30),
            "max_memory_reserved_gib": float(torch.cuda.max_memory_reserved() / 2**30),
        }
    except Exception:  # noqa: BLE001
        return None


def _write_summary(runner, record, final: bool = False, status: str | None = None, err: str | None = None) -> dict:
    summary = {
        "schema_version": "phase1b_passive_summary_v1",
        "tag": TAG,
        "pid": os.getpid(),
        "ts": time.time(),
        "ts_iso": _now_iso(),
        "status": status or ("final" if final else "running"),
        "error": err,
        "rwis_alpha": _rwis_alpha(),
        "rwis": dict(STATE["rwis"]),
        "counts": dict(STATE["counts"]),
        "config_check": STATE.get("config_check"),
        "metadata_check": STATE.get("metadata_check"),
        "metadata_cache": STATE.get("metadata_cache"),
        "bins_init": STATE.get("bins_init"),
        "clip_info": STATE.get("clip_info"),
        "layout": STATE.get("layout"),
        "checkpoints": STATE.get("checkpoints", []),
        "resume_events": STATE.get("resume_events", []),
        "legal_static": STATE.get("legal_static", []),
        "pre_bins_resets": STATE.get("pre_bins", {}),
        "interrupt": STATE.get("interrupt_rec"),
        "first_wm_recorded": STATE.get("first_wm") is not None,
        "first_policy_recorded": STATE.get("first_policy") is not None,
        "m2_capture_path": STATE.get("m2_capture_path"),
        "hook_profile": HOOK_PROFILE,
        "ac_actor_end_unchanged": STATE.get("ac_actor_end_unchanged"),
        "graph_stats": STATE.get("graph_stats"),
        "depth_metrics": None if record is None else dict(record.get("depth_metrics") or {}),
        "depth_runtime": (STATE.get("config_check") or {}).get("depth_runtime"),
        "hooks": {
            "hook_path": STATE["hook_path"],
            "hook_sha256": _sha256_file(Path(STATE["hook_path"])),
            "sitecustomize_sha256": _sha256_file(Path(STATE["hook_path"]).with_name("sitecustomize.py")),
            "patched_modules": sorted(STATE["patched"]),
        },
        "last_metrics": record,
        "timings": {
            "process_start_epoch": STATE["start_epoch"],
            "hook_install_epoch": STATE.get("install_epoch"),
            "setup_start_epoch": STATE.get("setup_start_epoch"),
            "setup_end_epoch": STATE.get("setup_end_epoch"),
            "warmup_start_epoch": STATE.get("warmup_start_epoch"),
            "warmup_end_epoch": STATE.get("warmup_end_epoch"),
            "learn_t_start": STATE.get("learn_t_start"),
            "flush_epoch": time.time(),
        },
        "torch_memory_gib": _torch_memory_gib(),
    }
    _atomic_json("summary.json", summary)
    return summary


def _flush_metrics(runner, reason: str, log_it=None, final: bool = False) -> dict | None:
    S = STATE["stats"]
    if not S or "device" not in S:
        return None
    snap = _snapshot_stats()
    counts = dict(STATE["counts"])
    inv = _leakage_and_invariants(snap, counts)
    if runner is not None:
        _check_params_finite(runner)
    if runner is not None:
        n_b, elig_clip, elig_total = _compute_eligible_counts(runner)
    else:
        n_b, elig_clip, elig_total = [0] * ACTIVE_BIN_COUNT, [0] * len(TRAIN_IDS), 0
    prev = STATE.get("prev_snapshot")
    rec = _build_metrics_record(runner, reason, log_it, snap, prev, n_b, elig_clip, elig_total, inv)
    STATE["prev_snapshot"] = snap
    STATE["flush_count"] = int(STATE.get("flush_count", 0)) + 1
    _append_jsonl("metrics_history.jsonl", rec)
    _atomic_json("metrics_latest.json", rec)
    if log_it is not None:
        _atomic_json(f"metrics_{int(log_it):06d}.json", rec)
    if final:
        _write_frame_histograms(snap, n_b, elig_clip)
    _zero_interval_counters()
    _write_summary(runner, rec, final=final)
    return rec


# --------------------------------------------------------------------- collect rows
def _collect_rows_update(obj, n_steps: int) -> int:
    """Read-only processing of the n_steps transitions just appended to the replay buffer."""
    import torch

    dev = torch.device(obj.device)
    S = _init_stats(dev)
    buf = obj.buffer
    if int(buf.size) < n_steps:
        fatal("collect_rows_missing", f"buffer size {buf.size} < collected steps {n_steps}")
    ages = torch.arange(int(buf.size) - n_steps, int(buf.size), device=dev)
    rows = buf._row(ages)
    motion = obj.motion
    clip_id_t = motion.clip_id.to(dev).long()
    clip_start_t = motion.clip_start.to(dev).long()
    dt = _dev_tensors(dev)
    bins = STATE.get("bins_ref")
    if bins is None:
        fatal("missing_bins_ref", "collect rows processed without the locked ReturnBins")
    bins_dev = bins.bin_offset.device
    data = buf.data
    added = 0
    for j in range(n_steps):
        r = rows[j]
        f = data["f"][r].long()
        f1 = data["f1"][r].long()
        ep_step = data["ep_step"][r].long()
        clip = clip_id_t[f]
        clip1 = clip_id_t[f1]
        cidx = dt["clip_to_idx"][clip.clamp(0, MOTION_COUNT - 1)]
        cidx1 = dt["clip_to_idx"][clip1.clamp(0, MOTION_COUNT - 1)]
        _require((cidx >= 0).all(), "other_clip_collect", "collected transition s clip id is outside the 8 train clips")
        _require((cidx1 >= 0).all(), "other_clip_collect_s1", "collected transition s1 clip id is outside the 8 train clips")
        _require((clip == clip1).all(), "collect_cross_clip", "collected transition crosses clips (s and s1 differ)")
        s_t = data["s"][r]
        s1_t = data["s1"][r]
        a_t = data["a"][r]
        r_t = data["r"][r]
        _require(
            torch.isfinite(s_t).all() & torch.isfinite(s1_t).all() & torch.isfinite(a_t).all() & torch.isfinite(r_t).all(),
            "nonfinite_collect", "non-finite value in collected transition (s/s1/a/r)",
        )
        local_f = (f - clip_start_t[clip]).long()
        local_f1 = (f1 - clip_start_t[clip1]).long()
        rt = dt["rt"][cidx.clamp(0, len(TRAIN_IDS) - 1)]
        _require(((local_f >= 0) & (local_f < rt - 1)).all(), "collect_local_frame", "collected state frame outside 0..rt-2")
        _require(((local_f1 >= 0) & (local_f1 < rt)).all(), "collect_local_frame_s1", "collected next-state frame outside 0..rt-1")
        start = local_f - ep_step
        _require(((start >= 0) & (start < rt - 1)).all(), "episode_start_range", "episode start (f - ep_step) outside 0..rt-2")
        done = data["done"][r].bool()
        term = data["terminated"][r].bool()
        at_clip_end = done & (local_f1 == rt - 1)
        b_dev = bins.bin_offset.device
        b_global = bins.bin_of(clip.to(b_dev), local_f.to(b_dev)).to(dev)
        b_local = dt["bin_to_local"][b_global.clamp(0, NUM_BINS - 1)]
        _require((b_local >= 0).all(), "collect_bin", "collected transition frame bin outside the 31 active train bins")
        if COUNTERS_ENABLED:
            ones = torch.ones((local_f.shape[0],), dtype=torch.float64, device=dev)
            S["transitions_by_clip_frame"].index_put_((cidx, local_f), ones, accumulate=True)
            S["transitions_by_bin"].index_add_(0, b_local, ones)
            S["collect_clip"].index_add_(0, clip.clamp(0, MOTION_COUNT - 1), ones)
            S["terminations_by_clip_frame"].index_put_((cidx, local_f), term.double(), accumulate=True)
            S["per_clip_terminated"].index_add_(0, cidx, term.double())
            S["per_clip_done"].index_add_(0, cidx, done.double())
            S["per_clip_clip_end"].index_add_(0, cidx, at_clip_end.double())
        added += int(local_f.shape[0])
    with _LOCK:
        STATE["counts"]["collect_steps"] = int(STATE["counts"].get("collect_steps", 0)) + int(n_steps)
        STATE["counts"]["collect_env_transitions"] = int(STATE["counts"].get("collect_env_transitions", 0)) + added
    return added


# --------------------------------------------------------------------------- runner
class _P1BInterrupted(Exception):
    """Graceful SIGINT/SIGTERM stop at an iteration boundary (paired checkpoint saved)."""

    def __init__(self, record: dict):
        super().__init__(f"interrupted at it={record.get('it')}")
        self.record = record


def _register_checkpoint(runner, it: int, model_path: Path, side_path: Path, reason: str) -> dict:
    rec = {
        "ts": time.time(),
        "ts_iso": _now_iso(),
        "pid": os.getpid(),
        "it": int(it),
        "reason": reason,
        "model": str(model_path),
        "sidecar": str(side_path),
        "model_bytes": int(model_path.stat().st_size),
        "sidecar_bytes": int(side_path.stat().st_size),
        "model_sha256": _sha256_file(model_path),
        "sidecar_sha256": _sha256_file(side_path),
        "wall_since_learn_start_s": (time.time() - float(STATE["learn_t_start"])) if STATE.get("learn_t_start") else None,
        "wall_since_process_start_s": time.time() - STATE["start_epoch"],
    }
    STATE["saved_its"].add(int(it))
    STATE["checkpoints"].append(rec)
    STATE["counts"]["save_events"] = int(STATE["counts"].get("save_events", 0)) + 1
    _append_jsonl("checkpoint_events.jsonl", rec)
    _atomic_json("checkpoint_latest.json", rec)
    return rec


def _save_checkpoint_at_boundary(runner, it: int) -> dict:
    if it < 1:
        return {"saved": False, "reused": False, "it": int(it), "note": "interrupt before any completed iteration; no checkpoint"}
    log_dir = getattr(runner, "log_dir", None)
    if not log_dir:
        fatal("interrupt_no_log_dir", "interrupt checkpoint save requires runner.log_dir")
    model_path = Path(log_dir) / f"model_{int(it)}.pt"
    side_path = Path(runner._sidecar(str(model_path)))
    if int(it) in STATE["saved_its"] and model_path.is_file() and side_path.is_file() and model_path.stat().st_size > 0 and side_path.stat().st_size > 0:
        return {
            "saved": True, "reused": True, "it": int(it),
            "model": str(model_path), "sidecar": str(side_path),
            "note": "paired checkpoint already saved at this iteration in this process",
        }
    try:
        runner.wall_offset = max(0.0, time.time() - float(STATE.get("learn_t_start") or time.time()))
    except Exception:  # noqa: BLE001
        pass
    orig_save = type(runner).__dict__.get("_p1b_orig_save")
    if orig_save is None:
        orig_save = getattr(type(runner), "_p1b_orig_save", None)
    if orig_save is None:
        fatal("interrupt_save_missing", "original ACPRunner.save not registered")
    orig_save(runner, str(model_path), None)
    if not (model_path.is_file() and side_path.is_file() and model_path.stat().st_size > 0 and side_path.stat().st_size > 0):
        fatal("interrupt_save_failed", f"paired checkpoint missing after interrupt save it={it}")
    rec = _register_checkpoint(runner, int(it), model_path, side_path, reason="interrupt")
    print(f"[P2A] interrupt checkpoint saved it={it} model={model_path.name} sidecar={side_path.name}", flush=True)
    return {"saved": True, "reused": False, "it": int(it), "model": str(model_path), "sidecar": str(side_path),
            "model_bytes": rec["model_bytes"], "sidecar_bytes": rec["sidecar_bytes"],
            "model_sha256": rec["model_sha256"], "sidecar_sha256": rec["sidecar_sha256"]}


def _interrupt_stop(runner) -> None:
    it = int(getattr(runner, "it", 0))
    rec = _save_checkpoint_at_boundary(runner, it)
    STATE["interrupt_rec"] = rec
    raise _P1BInterrupted(rec)


def _record_actor_end_check(runner) -> dict | None:
    """D #6: verify end-of-run ac.actor bitwise equality against the first-WM-update snapshot."""
    snap = STATE.get("wm_actor_snapshot")
    if snap is None or runner is None:
        return None
    try:
        delta = _delta_and_grad_summary(snap, runner.ac.actor)
        rec = {
            "ok": bool(delta["changed_numel"] == 0 and float(delta["delta_max_abs"]) == 0.0 and delta["delta_all_finite"] is True),
            "applicable": True,
            "changed_numel": int(delta["changed_numel"]),
            "delta_l2": float(delta["delta_l2"]),
            "delta_max_abs": float(delta["delta_max_abs"]),
            "delta_all_finite": bool(delta["delta_all_finite"]),
            "note": "end-of-learn ac.actor bitwise equality vs snapshot at first WM update (WM-only check)",
        }
    except Exception as exc:  # noqa: BLE001
        rec = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    STATE["ac_actor_end_unchanged"] = rec
    return rec


def _finalize_learn(runner, status: str, err: str | None, t0: float) -> None:
    it_final = int(getattr(runner, "it", -1))
    rec = None
    try:
        rec = _flush_metrics(runner, "completed" if status == "completed" else status, log_it=it_final if it_final >= 0 else None, final=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[P2A] final flush failed: {type(exc).__name__}: {exc}", flush=True)
    try:
        _write_summary(runner, rec, final=True, status=status, err=err)
    except Exception as exc:  # noqa: BLE001
        print(f"[P2A] final summary failed: {type(exc).__name__}: {exc}", flush=True)
    final = {
        "tag": TAG,
        "pid": os.getpid(),
        "ts": time.time(),
        "ts_iso": _now_iso(),
        "status": status,
        "error": err,
        "learn_wall_s": time.time() - t0,
        "process_wall_s": time.time() - STATE["start_epoch"],
        "final_it": it_final,
        "rwis_alpha": _rwis_alpha(),
        "rwis": dict(STATE["rwis"]),
        "counts": dict(STATE["counts"]),
        "checkpoints": STATE.get("checkpoints", []),
        "interrupt": STATE.get("interrupt_rec"),
        "resume_events": STATE.get("resume_events", []),
        "first_wm_recorded": STATE.get("first_wm") is not None,
        "first_policy_recorded": STATE.get("first_policy") is not None,
        "m2_capture_path": STATE.get("m2_capture_path"),
        "hook_profile": HOOK_PROFILE,
        "ac_actor_end_unchanged": STATE.get("ac_actor_end_unchanged"),
        "graph_stats": STATE.get("graph_stats"),
        "metadata_cache": STATE.get("metadata_cache"),
        "summary_path": str(PASSIVE_DIR / "summary.json"),
    }
    _atomic_json("passive_final.json", final)


def _verify_resume_depth_state(self, ck, side_path: Path) -> dict:
    """Phase 3B strict resume checks: height_head presence/finiteness + opt_wm Adam steps/Muon momentum.

    Returns the ``depth_restore`` record; calls :func:`fatal` on any mismatch (never silently skips
    an enabled ``height_head``, ``latent_dec``, Adam step count or Muon momentum)."""
    import torch

    # ---- Phase 3B I-R strict resume checks: height_head + opt_wm Adam steps / Muon momentum ----
    aux_enabled = EXPECTED_AUX_HEIGHT_WEIGHT > 0.0
    head = getattr(self, "height_head", None)
    ck_iter = int(ck.get("iteration", -1))
    expected_steps = 10 * ck_iter
    if ck_iter < 1:
        fatal("resume_invalid_iteration", f"sidecar iteration {ck.get('iteration')!r} invalid")
    height_head_restored = False
    height_head_params = 0
    if aux_enabled:
        if head is None:
            fatal("resume_aux_head_missing_module", "aux_height_weight=1.0 but runner.height_head is None after resume")
        if "height_head" not in ck or not isinstance(ck["height_head"], dict):
            fatal("resume_height_head_missing", f"sidecar {side_path} missing required 'height_head' (aux enabled; silent skip refused)")
        expected_head_keys = set(head.state_dict().keys())
        ck_head = ck["height_head"]
        if set(ck_head.keys()) != expected_head_keys:
            fatal("resume_height_head_keys",
                  f"sidecar height_head keys mismatch: missing={sorted(expected_head_keys - set(ck_head.keys()))} extra={sorted(set(ck_head.keys()) - expected_head_keys)}")
        loaded_head = head.state_dict()
        for k_, v_ in ck_head.items():
            if not torch.is_tensor(v_) or tuple(v_.shape) != tuple(loaded_head[k_].shape) or v_.dtype != torch.float32:
                fatal("resume_height_head_invalid", f"sidecar height_head tensor {k_} shape/dtype invalid")
            if not bool(torch.isfinite(v_).all().item()):
                fatal("resume_height_head_nonfinite", f"sidecar height_head tensor {k_} non-finite")
            if not torch.equal(loaded_head[k_].detach().cpu().float(), v_.detach().cpu().float()):
                fatal("resume_height_head_not_restored", f"height_head tensor {k_} in memory does not match the sidecar after load")
        height_head_restored = True
        height_head_params = int(sum(p_.numel() for p_ in head.parameters()))
        if height_head_params != AUX_HEAD_PARAM_COUNT:
            fatal("resume_height_head_params", f"height_head parameter count {height_head_params} != {AUX_HEAD_PARAM_COUNT}")
    else:
        if head is not None:
            fatal("resume_aux_head_unexpected_module", "aux_height_weight=0.0 but runner.height_head is not None after resume")
        if "height_head" in ck:
            fatal("resume_aux_head_unexpected_sidecar", f"aux_height_weight=0.0 but sidecar {side_path} contains 'height_head' (enabled-to-disabled load refused)")

    opt_wm = getattr(self, "opt_wm", None)
    adam_opt = getattr(opt_wm, "adam", None)
    muon_opt = getattr(opt_wm, "muon", None)
    adam_state = getattr(adam_opt, "state", None) or {}
    adam_params = [p_ for g in getattr(adam_opt, "param_groups", []) for p_ in g["params"]]
    if not adam_params:
        fatal("resume_opt_wm_missing", "opt_wm Adam param groups empty after resume")
    steps_seen, step_mismatch = [], []
    nonfinite_adam = 0
    for p_ in adam_params:
        st_ = adam_state.get(p_)
        if not isinstance(st_, dict):
            fatal("resume_opt_wm_missing_adam_state", "opt_wm Adam state missing after sidecar load")
        sv = st_.get("step")
        if sv is None:
            fatal("resume_opt_wm_missing_step", "opt_wm Adam state entry missing 'step'")
        sval = float(sv.item() if torch.is_tensor(sv) else sv)
        steps_seen.append(sval)
        if sval != float(expected_steps):
            step_mismatch.append(sval)
        for mk in ("exp_avg", "exp_avg_sq"):
            mv = st_.get(mk)
            if not torch.is_tensor(mv) or not bool(torch.isfinite(mv).all().item()):
                nonfinite_adam += 1
    if ck_iter == 2000 and expected_steps != 20000:
        fatal("resume_adam_step_contract", f"locked Adam step contract violated at iter 2000: expected_steps={expected_steps}")
    if not steps_seen or step_mismatch:
        fatal("resume_opt_wm_step_mismatch",
              f"opt_wm Adam step counts mismatch at sidecar iter {ck_iter}: expected {expected_steps}, got {sorted(set(step_mismatch))[:6]} (n={len(step_mismatch)}/{len(steps_seen)})")
    if nonfinite_adam:
        fatal("resume_opt_wm_nonfinite_moments", f"{nonfinite_adam} non-finite opt_wm Adam moment tensor(s) after resume")
    muon_state = getattr(muon_opt, "state", None) or {}
    muon_params = [p_ for g in getattr(muon_opt, "param_groups", []) for p_ in g["params"]] if muon_opt is not None else []
    muon_ok = 0
    if muon_params:
        for p_ in muon_params:
            st_ = muon_state.get(p_)
            mb = st_.get("momentum_buffer") if isinstance(st_, dict) else None
            if not torch.is_tensor(mb) or not bool(torch.isfinite(mb).all().item()):
                fatal("resume_opt_wm_muon_momentum", "opt_wm Muon momentum_buffer missing or non-finite after resume")
            muon_ok += 1
        if muon_ok != len(muon_params):
            fatal("resume_opt_wm_muon_momentum", f"muon momentum count {muon_ok} != {len(muon_params)}")
    if aux_enabled and head is not None:
        head_ids_ = {id(p_) for p_ in head.parameters()}
        adam_ids_ = {id(p_) for p_ in adam_params}
        muon_ids_ = {id(p_) for p_ in muon_params}
        if not head_ids_ <= adam_ids_:
            fatal("resume_aux_head_not_in_adam", "height_head parameters are not all in opt_wm fused Adam after resume")
        if head_ids_ & muon_ids_:
            fatal("resume_aux_head_in_muon", "height_head parameters found in opt_wm Muon after resume")
    wm_equal = None
    if not getattr(self, "wm_contact_spec", False):
        try:
            wm_equal = bool(_tensors_struct_equal(self.wm.state_dict(), ck.get("wm")))
        except Exception as exc:  # noqa: BLE001
            fatal("resume_wm_check_failed", f"cannot compare wm state with sidecar: {type(exc).__name__}: {exc}")
        if wm_equal is not True:
            fatal("resume_wm_not_restored", "runner.wm state_dict does not match sidecar wm after resume")
    opt_equal = False
    try:
        loaded_opt_sd = self.opt_wm.state_dict()
        ck_opt_sd = ck.get("opt_wm") if isinstance(ck.get("opt_wm"), dict) else {}
        opt_equal = bool(
            _tensors_struct_equal((loaded_opt_sd.get("adam") or {}).get("state"), (ck_opt_sd.get("adam") or {}).get("state"))
            and _tensors_struct_equal((loaded_opt_sd.get("muon") or {}).get("state"), (ck_opt_sd.get("muon") or {}).get("state"))
        )
    except Exception as exc:  # noqa: BLE001
        fatal("resume_opt_wm_check_failed", f"cannot compare opt_wm state with sidecar: {type(exc).__name__}: {exc}")
    if not opt_equal:
        fatal("resume_opt_wm_not_restored", "runner.opt_wm optimizer state does not match sidecar after resume")
    depth_restore = {
        "latent_dec_loaded": True,
        "latent_dec_params": int(sum(p.numel() for p in self.latent_dec.parameters())),
        "sidecar": str(side_path),
        "sidecar_has_latent_dec": True, "sidecar_has_wm": True, "sidecar_has_opt_wm": True,
        "latent_dec_keys_match": True, "latent_dec_restored_equal": True,
        "wm_restored_equal": wm_equal,
        "opt_wm_state_dict_equal_to_sidecar": opt_equal,
        "all_params_finite": True,
        "expected_aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
        "aux_enabled": bool(aux_enabled),
        "height_head_loaded": bool(height_head_restored),
        "height_head_params": int(height_head_params),
        "height_head_keys_match": True if aux_enabled else None,
        "height_head_restored_equal": True if aux_enabled else None,
        "sidecar_has_height_head": ("height_head" in ck),
        "resume_iteration": int(ck_iter),
        "opt_wm_adam_step_expected": int(expected_steps),
        "opt_wm_adam_step_min": float(min(steps_seen)),
        "opt_wm_adam_step_max": float(max(steps_seen)),
        "opt_wm_adam_state_entries": int(len(steps_seen)),
        "opt_wm_moments_finite": nonfinite_adam == 0,
        "opt_wm_muon_momentum_entries": int(muon_ok),
        "opt_wm_muon_momentum_finite": bool(muon_params) and muon_ok == len(muon_params),
    }
    return depth_restore


def _verify_bins_restored_exact(bins, ck) -> dict[str, Any]:
    """R2 P1 #6: compare saved sidecar bins directly against live runner bins (full coverage + exact values)."""
    import torch

    errs: list[str] = []
    info: dict[str, Any] = {"bins_exact_match": False, "errors": errs}
    if bins is None:
        errs.append("runner has no reset_bins")
        return info
    if "bins_v2" not in ck or ck.get("bins_v2") is None:
        errs.append("sidecar missing 'bins_v2' layout marker")
    else:
        live_v2 = getattr(bins, "v2", None)
        if bool(ck.get("bins_v2")) != bool(live_v2):
            errs.append(f"bins_v2 layout mismatch: sidecar={ck.get('bins_v2')!r} live={live_v2!r}")
    if not isinstance(ck, dict):
        errs.append("sidecar not a dict")
        return info
    required = ("bin_clip", "bin_local", "bin_G", "bin_w_avg", "return_count", "return_effort")
    missing = [k for k in required if k not in ck or ck[k] is None]
    if missing:
        errs.append(f"sidecar missing bins keys {missing}")
    if errs:
        return info
    try:
        if not all(torch.is_tensor(ck[k]) for k in required):
            errs.append("sidecar bins entries must be tensors")
            return info
        ck_clip = ck["bin_clip"].detach().cpu().long().reshape(-1)
        ck_local = ck["bin_local"].detach().cpu().long().reshape(-1)
        live_clip = bins.bin_clip.detach().cpu().long().reshape(-1)
        live_local = bins.bin_local.detach().cpu().long().reshape(-1)
        if ck_clip.numel() != live_clip.numel() or ck_local.numel() != live_local.numel():
            errs.append(
                f"bin key count mismatch: sidecar={ck_clip.numel()}/{ck_local.numel()} live={live_clip.numel()}/{live_local.numel()}"
            )
            return info
        ck_keys = list(zip(ck_clip.tolist(), ck_local.tolist()))
        live_keys = list(zip(live_clip.tolist(), live_local.tolist()))
        if len(set(ck_keys)) != len(ck_keys) or len(set(live_keys)) != len(live_keys):
            errs.append("duplicate (clip, local) bin keys")
            return info
        if set(ck_keys) != set(live_keys):
            errs.append(
                f"bin key coverage mismatch: missing_in_live={sorted(set(ck_keys) - set(live_keys))[:8]} "
                f"missing_in_sidecar={sorted(set(live_keys) - set(ck_keys))[:8]}"
            )
            return info
        ck_pos = {k: i for i, k in enumerate(ck_keys)}
        live_pos = {k: i for i, k in enumerate(live_keys)}
        live_pairs = (
            ("bin_G", bins.bin_G),
            ("bin_w_avg", bins.bin_w_avg),
            ("return_count", bins.count),
            ("return_effort", bins.effort),
        )
        for name, live_t in live_pairs:
            ck_arr = ck[name].detach().cpu().reshape(-1).double()
            live_arr = live_t.detach().cpu().reshape(-1).double()
            if ck_arr.numel() != len(ck_keys):
                errs.append(f"sidecar {name} length {ck_arr.numel()} != {len(ck_keys)}")
                continue
            if live_arr.numel() != len(live_keys):
                errs.append(f"live {name} length {live_arr.numel()} != {len(live_keys)}")
                continue
            ck_aligned = torch.tensor([ck_arr[ck_pos[k]].item() for k in live_keys], dtype=torch.float64)
            live_aligned = torch.tensor([live_arr[live_pos[k]].item() for k in live_keys], dtype=torch.float64)
            if not torch.equal(ck_aligned, live_aligned):
                diff = int((ck_aligned != live_aligned).sum().item())
                errs.append(f"{name} differs in {diff} bin(s) (exact equality required)")
        info["n_bins"] = len(live_keys)
        info["bins_exact_match"] = len(errs) == 0
    except Exception as exc:  # noqa: BLE001
        errs.append(f"bins comparison failed: {type(exc).__name__}: {exc}")
    return info


def _patch_runner(mod) -> None:
    cls = getattr(mod, "ACPRunner", None)
    if cls is None:
        raise HookError("ACPRunner missing")
    for name in ("setup_training", "collect", "wm_update", "policy_update", "learn", "sample_valid_starts", "_load_sidecar", "save", "_sidecar"):
        if not hasattr(cls, name):
            raise HookError(f"ACPRunner.{name} missing")
    if cls.__dict__.get("_p1b_patched", False):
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
    cls._p1b_orig_sample_valid_starts = orig_starts
    cls._p1b_orig_save = orig_save

    def setup_training(self, *a, **k):
        pre_resets_total = None
        if STATE["setup_started"]:
            if HOOK_PROFILE != "probe":
                fatal("duplicate_setup", "setup_training called twice")
            # Probe children may build two isolated replicas (graph vs eager) in one process; track reset delta.
            STATE["probe_setup_count"] = int(STATE.get("probe_setup_count", 1)) + 1
            if STATE.get("stats"):
                snap0 = _snapshot_stats()
                pre_resets_total = int(round(sum(sum(r) for r in snap0["arrays"]["resets_by_clip_frame"])))
        else:
            STATE["setup_started"] = True
        STATE["setup_start_epoch"] = time.time()
        _init_stats(self.device)
        STATE["rwis_alpha"] = _rwis_alpha()
        cfg_info = _verify_runtime_config(self)
        ret = orig_setup(self, *a, **k)
        cfg_info = _verify_post_setup(self, cfg_info)
        STATE["setup_end_epoch"] = time.time()
        STATE["setup_done"] = True
        STATE["N"] = int(self.N)
        try:
            cs = self.motion.clip_start.detach().clone()
            cl = self.motion.clip_len.detach().clone()
            ce = self.motion.clip_end.detach().clone()
        except Exception as exc:  # noqa: BLE001
            fatal("motion_metadata_missing", f"cannot read motion clip table: {type(exc).__name__}: {exc}")
        STATE["clip_start_t"] = cs
        if int(len(cl)) != MOTION_COUNT or int(len(cs)) != MOTION_COUNT or int(len(ce)) != MOTION_COUNT:
            fatal("unexpected_clip_table", f"clip table lengths {len(cl)}/{len(cs)}/{len(ce)} != {MOTION_COUNT}")
        total_frames = int(cl.sum().item())
        if int(self.motion.clip_id.numel()) != total_frames:
            fatal("clip_id_length", f"clip_id frames {int(self.motion.clip_id.numel())} != sum(clip_len) {total_frames}")
        clip_info = {}
        cid_dev = self.motion.clip_id.device
        for ci, mid in enumerate(TRAIN_IDS):
            s0_, l0_, e0_ = int(cs[mid].item()), int(cl[mid].item()), int(ce[mid].item())
            if l0_ != TRAIN_RT[ci]:
                fatal("unexpected_clip_length", f"clip {mid} runtime frames {l0_} != locked {TRAIN_RT[ci]}")
            if e0_ - s0_ != TRAIN_RT[ci] - 1:
                fatal("unexpected_clip_end", f"clip {mid} clip_end-clip_start {e0_ - s0_} != {TRAIN_RT[ci] - 1}")
            if int(self.motion.clip_id[torch.tensor(s0_, device=cid_dev)].item()) != mid or int(self.motion.clip_id[torch.tensor(e0_, device=cid_dev)].item()) != mid:
                fatal("clip_id_bounds", f"clip {mid} frames [{s0_},{e0_}] not mapped to {mid} in clip_id")
            if e0_ + 1 < total_frames and int(self.motion.clip_id[torch.tensor(e0_ + 1, device=cid_dev)].item()) == mid:
                fatal("clip_id_bounds", f"clip {mid} extends past clip_end {e0_}")
            clip_info[str(int(mid))] = {
                "motion_id": int(mid), "clip_start": s0_, "clip_len": l0_, "clip_end": e0_,
                "runtime_frames": TRAIN_RT[ci], "local_start_max": TRAIN_RT[ci] - 2,
            }
        STATE["clip_info"] = clip_info
        bins = getattr(self, "reset_bins", None)
        if bins is None or not getattr(bins, "_p1b_patched", False):
            fatal("reset_bins_not_patched", "runner.reset_bins missing or not the locked ReturnBins")
        act, idx = bins._p1b_active, bins._p1b_active_idx
        p, g, eff = bins.bin_p.detach(), bins.bin_G.detach(), bins.effort.detach()
        _require(p[~act].abs().sum() == 0, "setup_bin_p_outside", "bin_p has mass outside the 31 active bins after setup")
        _require(((p[idx].sum() - 1.0).abs() < 1e-5), "setup_bin_p_sum", "bin_p over the 31 active bins does not sum to 1 after setup")
        _require((p[idx] > 0).all(), "setup_bin_p_zero", "a train bin has zero probability after setup")
        _require(torch.isfinite(p).all() & torch.isfinite(g).all() & torch.isfinite(eff).all(), "setup_bins_nonfinite", "non-finite bins state after setup")
        _require(eff[~act].abs().sum() == 0, "setup_effort_outside", "effort accumulated on inactive bins")
        if not bool(cfg_info.get("resumed")):
            _require((p[idx] - 1.0 / ACTIVE_BIN_COUNT).abs().max() < 1e-6, "setup_bin_p_uniform", "initial bin_p is not uniform 1/31 after setup")
        mr = self.unwrapped.scene["motion_reference"]
        bufs = mr.motion_buffers
        if len(bufs) != 1:
            fatal("unexpected_motion_buffers", f"expected one motion buffer, got {list(bufs)}")
        buf = next(iter(bufs.values()))
        meta = buf.yaml_data
        if len(meta.get("motion_files", [])) != MOTION_COUNT or len(meta.get("terrains", [])) != TERRAIN_COUNT:
            fatal("metadata_counts", "runtime metadata motion/terrain counts changed")
        w = buf._motion_weights
        if not _weights_train_valid(w):
            fatal("setup_weights", "motion weights not a valid distribution over the 8 train clips after setup")
        dtc = _dev_tensors(w.device)
        marg = torch.zeros(MOTION_COUNT, device=w.device, dtype=w.dtype)
        marg.index_add_(0, bins.bin_clip[idx].to(w.device), bins.bin_p[idx].to(w.device))
        err = float((w - marg).abs().max().item())
        out_sum = float(w[~dtc["train_mask"]].abs().sum().item())
        if err > 1e-5 or out_sum != 0.0:
            fatal("setup_weights_marginal", f"clip weights differ from bin_p marginals (max diff {err}, outside {out_sum})")
        origins_n = buf._all_motion_num_selectable_origins
        tr_orig = origins_n[dtc["train_ids"].to(origins_n.device)].float()
        _require(torch.isfinite(tr_orig).all() & (tr_orig > 0).all(), "clip_origins", "a train clip has no selectable terrain origins after scene match")
        assigned_ids = buf.env_ids_to_assigned_ids(torch.arange(int(self.N), device=self.device))
        sel = buf.assigned_env_motion_selection[assigned_ids].to(self.device).long()
        _require(dtc["train_mask"].to(self.device)[sel.clamp(0, MOTION_COUNT - 1)].all(), "other_clip_after_setup_reset",
                 "env clip assignment after setup reset is outside the 8 train clips")
        if getattr(buf, "_assigned_env_origins", None) is not None:
            oe = buf._assigned_env_origins[assigned_ids]
            _require(torch.isfinite(oe).all(), "presampling_origins_nonfinite", "assigned env origins non-finite")
        if int(self.buffer.T) != 1000 or int(self.buffer.N) != int(self.N):
            fatal("buffer_shape", f"buffer T/N {self.buffer.T}/{self.buffer.N} != 1000/{self.N}")
        req_patches = (
            "instinct_mj.motion_reference.motion_files.amass_motion",
            "instinct_mj.motion_reference.motion_files.terrain_motion",
            "instinct_mj.terrains.trimesh.mesh_terrains",
            "instinct_mj.tasks.acp.mdp.reset_bins",
            "instinct_mj.tasks.acp.mdp.legal_start",
            "instinct_mj.rl.acp.buffer",
            "instinct_mj.rl.acp.runner",
        )
        for key in req_patches:
            if not STATE["patched"].get(key):
                fatal("patch_not_installed", f"required patch not installed: {key}")
        _install_instance_hooks(self)
        snap = _snapshot_stats()
        STATE["pre_sampling_snapshot"] = snap
        resets_total = int(round(sum(sum(r) for r in snap["arrays"]["resets_by_clip_frame"])))
        resets_by_clip = {str(int(mid)): int(round(sum(snap["arrays"]["resets_by_clip_frame"][ci][:TRAIN_RT[ci]]))) for ci, mid in enumerate(TRAIN_IDS)}
        check_resets_total = (resets_total - (pre_resets_total or 0)) if HOOK_PROFILE == "probe" and pre_resets_total is not None else resets_total
        if check_resets_total != int(self.N):
            fatal("presampling_reset_count", f"pre-sampling bin resets {check_resets_total} != N {int(self.N)}")
        p_list = [float(x) for x in p[idx].detach().cpu().tolist()]
        pre = {
            "tag": TAG, "pid": os.getpid(), "ts": time.time(), "ts_iso": _now_iso(),
            "setup_training_s": STATE["setup_end_epoch"] - STATE["setup_start_epoch"],
            "stage": "post attach + pre-sampling reset (setup_training end) before warmup collect",
            "resumed": bool(cfg_info.get("resumed")),
            "bins_init": STATE.get("bins_init"),
            "bin_p_active": p_list,
            "bin_p_outside_sum": float(p[~act].abs().sum().item()),
            "weights": {"train": [float(x) for x in w[dtc["train_ids"].to(w.device)].detach().cpu().tolist()], "outside_sum": out_sum},
            "metadata_counts": {"motion_files": len(meta.get("motion_files", [])), "terrains": len(meta.get("terrains", []))},
            "clip_info": clip_info,
            "pre_sampling_resets": {"envs": int(self.N), "recorded_resets": resets_total, "by_clip": resets_by_clip},
            "pre_bins_resets": STATE.get("pre_bins", {}),
            "legal_static_measurement": STATE.get("legal_static", []),
            "layout": STATE.get("layout"),
            "config_check": cfg_info,
            "metadata_check": STATE.get("metadata_check"),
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
            "note": "nothing logged/collected beyond the pre-sampling reset yet; WM and policy metrics undefined at this point",
        }
        _atomic_json("metadata_cache_verification.json", STATE.get("metadata_cache") or {})
        _atomic_json("pre_sampling.json", pre)
        _atomic_json("setup.json", {
            "tag": TAG, "pid": os.getpid(), "ts": time.time(),
            "setup_training_s": pre["setup_training_s"],
            "home": os.environ.get("HOME"), "cwd": os.getcwd(),
            "dataset_path": os.environ.get("ACP_DATASET"),
            "rwis_alpha": STATE["rwis_alpha"],
            "aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
            "runner_N": int(self.N), "utd": float(getattr(self, "utd", -1.0)),
            "trainer_iters_start": int(getattr(self, "it", 0)),
            "clip_info": clip_info,
            "metadata_check": STATE.get("metadata_check"),
            "hook": pre["hook"],
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else None,
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None,
        })
        print(f"[P2A] setup ok N={self.N} active_bins=31 resumed={cfg_info.get('resumed')} pre_resets={resets_total} "
              f"weights_train_sum={float(w[dtc['train_ids'].to(w.device)].sum().item()):.6f}", flush=True)
        return ret

    def collect(self, n_steps, stats):
        if STATE.get("setup_done") and STATE.get("interrupt_requested") is not None:
            _interrupt_stop(self)
        idx = int(STATE["counts"]["collect_calls"])
        if idx == 0:
            STATE["warmup_start_epoch"] = time.time()
        n_before = len(stats.get("ep_len", [])) if isinstance(stats, dict) else 0
        ret = orig_collect(self, n_steps, stats)
        if not STATE["setup_done"]:
            fatal("collect_before_setup", "collect called before setup_training completed")
        STATE["counts"]["collect_calls"] = idx + 1
        _collect_rows_update(self, int(n_steps))
        if isinstance(stats, dict):
            try:
                new_ep = stats.get("ep_len", [])[n_before:]
                if len(new_ep) > 0:
                    S = _init_stats(self.device)
                    if all(torch.is_tensor(x) for x in new_ep):
                        tot = float(torch.stack(new_ep).detach().double().sum().item())
                    else:
                        tot = float(sum(float(x) for x in new_ep))
                    cnt = float(len(new_ep))
                    S["ep_len_sum"] += tot
                    S["ep_len_count"] += cnt
                    S["i_ep_len_sum"] += tot
                    S["i_ep_len_count"] += cnt
                new_done = stats.get("done", [])[n_before:]
                if len(new_done) > 0:
                    S = _init_stats(self.device)
                    dtot = float(torch.stack(new_done).detach().double().sum().item()) if all(torch.is_tensor(x) for x in new_done) else float(sum(float(x) for x in new_done))
                    S["done_sum"] += dtot
                    S["i_done_sum"] += dtot
                new_term = stats.get("term", [])[n_before:]
                if len(new_term) > 0:
                    S = _init_stats(self.device)
                    ttot = float(torch.stack(new_term).detach().double().sum().item()) if all(torch.is_tensor(x) for x in new_term) else float(sum(float(x) for x in new_term))
                    S["term_sum"] += ttot
                    S["i_term_sum"] += ttot
            except Exception as exc:  # noqa: BLE001
                print(f"[P2A] episode-stats accumulate warning: {type(exc).__name__}: {exc}", flush=True)
        completed_it = int(getattr(self, "it", 0))
        if not STATE["warmup_done"]:
            STATE["warmup_done"] = True
            STATE["warmup_end_epoch"] = time.time()
            _flush_metrics(self, "warmup_end", log_it=None)
        elif completed_it > 0 and (completed_it % FLUSH_INTERVAL == 0 or completed_it in MILESTONES):
            _flush_metrics(self, f"iter_{completed_it}", log_it=completed_it)
        return ret

    def wm_update(self, *a, **k):
        idx = int(STATE["counts"]["wm_calls"])
        STATE["counts"]["wm_calls"] = idx + 1
        if STATE.get("first_wm") is None and STATE.get("wm_snapshot") is None:
            snap = {"wm": _snapshot_params(self.wm)}
            if getattr(self, "has_depth", False) and getattr(self, "depth_enc", None) is not None:
                snap["depth_enc"] = _snapshot_params(self.depth_enc)
                snap["latent_dec"] = _snapshot_params(self.latent_dec)
                if getattr(self, "height_head", None) is not None:
                    snap["height_head"] = _snapshot_params(self.height_head)
            STATE["wm_snapshot"] = snap
            STATE["wm_actor_snapshot"] = _snapshot_params(self.ac.actor)
        out = orig_wm(self, *a, **k)
        it = int(getattr(self, "it", -1))
        if out is None:
            STATE["counts"]["wm_skipped"] = int(STATE["counts"].get("wm_skipped", 0)) + 1
            STATE["skipped_streak"] = int(STATE.get("skipped_streak", 0)) + 1
            STATE["last_skip_it"] = it
            if STATE["skipped_streak"] >= SKIP_STREAK_LIMIT:
                fatal("no_valid_wm_window_streak",
                      f"{STATE['skipped_streak']} consecutive iterations without a valid complete {WM_WINDOW}-step WM window (runner it {it})")
            return out
        # D #6 / R2: EVERY successful WM update must pass the complete-key + full finite checks
        # (outputs, grads, params, optimizer state) BEFORE aggregating or incrementing wm_ok/wm_full_finite_checks.
        _check_wm_update_full_finite(self, out)
        STATE["counts"]["wm_full_finite_checks"] = int(STATE["counts"].get("wm_full_finite_checks", 0)) + 1
        STATE["counts"]["wm_ok"] = int(STATE["counts"].get("wm_ok", 0)) + 1
        STATE["skipped_streak"] = 0
        STATE["last_skip_it"] = None
        S = _init_stats(self.device)
        if isinstance(out, dict):
            for name, key in (
                ("wm", "wm_loss_sum"), ("wm8", "wm_e8_sum"), ("bce", "wm_bce_sum"),
                ("latent", "wm_latent_sum"), ("latent_k", "wm_latent_k_sum"), ("recon", "wm_recon_sum"),
                ("aux_height", "wm_aux_height_sum"),
            ):
                v = out.get(name)
                if torch.is_tensor(v):
                    m = v.detach().double().mean()
                    S[key] = S[key] + m
                    S["i_" + key] = S["i_" + key] + m
            S["wm_err_count"] = S["wm_err_count"] + 1.0
            S["i_wm_err_count"] = S["i_wm_err_count"] + 1.0
        if STATE.get("pending_wm_batch") is not None:
            # term-head path / unexpected second window batch: clear stale pending metadata
            STATE["pending_wm_batch"] = None
        if STATE.get("first_wm") is None:
            try:
                snaps = STATE.pop("wm_snapshot")
                if isinstance(snaps, list):  # defensive: legacy single-module snapshot
                    snaps = {"wm": snaps}
                summary = _delta_and_grad_summary(snaps["wm"], self.wm)
                depth_summaries = {}
                for dmod in ("depth_enc", "latent_dec", "height_head"):
                    if dmod in snaps:
                        ms = getattr(self, dmod, None)
                        if ms is None:
                            fatal("first_wm_depth_module_missing", f"snapshot for runner.{dmod} but module is None")
                        depth_summaries[dmod] = _delta_and_grad_summary(snaps[dmod], ms)
                actor_snap = STATE.get("wm_actor_snapshot")
                actor_delta = _delta_and_grad_summary(actor_snap, self.ac.actor) if actor_snap is not None else None
                if actor_delta is not None and (actor_delta["changed_numel"] != 0 or actor_delta["delta_max_abs"] != 0.0 or not actor_delta["delta_all_finite"]):
                    fatal("ac_actor_changed_during_wm", f"ac.actor changed during WM-only update: {actor_delta}")
                out_scalars = _flatten_scalars(out) if isinstance(out, dict) else None
                rec = {
                    "tag": TAG, "pid": os.getpid(), "ts": time.time(),
                    "runner_it_0based": it, "log_it": it + 1, "update_call_index": idx,
                    "weights": summary, "depth_modules": depth_summaries, "returned_values": out_scalars,
                    "returned_all_finite": None if out_scalars is None else all(math.isfinite(v) for v in out_scalars.values()),
                    "expected_aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
                    "ac_actor_unchanged_during_wm": None if actor_delta is None else {
                        "changed_numel": int(actor_delta["changed_numel"]),
                        "delta_l2": actor_delta["delta_l2"],
                        "delta_max_abs": actor_delta["delta_max_abs"],
                        "delta_all_finite": bool(actor_delta["delta_all_finite"]),
                    },
                    "wall_since_process_start_s": time.time() - STATE["start_epoch"],
                    "note": "first successful world-model gradient step; delta before->after this update (wm + depth_enc + latent_dec [+ height_head when aux enabled])",
                }
                bad_depth = [k for k, s in depth_summaries.items()
                             if (not s["delta_all_finite"]) or s["changed_numel"] == 0 or (s["grad_all_finite"] is False)]
                if depth_summaries and bad_depth:
                    fatal("first_wm_update_depth_bad", f"first WM update depth modules not finite/changed: {bad_depth} {depth_summaries}")
                if not summary["delta_all_finite"] or summary["changed_numel"] == 0 or not rec["returned_all_finite"]:
                    fatal("first_wm_update_bad", f"first WM update not finite/changed: {rec}")
                if not depth_summaries and getattr(self, "has_depth", False):
                    fatal("first_wm_update_depth_missing", "has_depth but depth_enc/latent_dec snapshot missing")
                if EXPECTED_AUX_HEIGHT_WEIGHT > 0 and "height_head" not in depth_summaries:
                    fatal("first_wm_aux_head_missing", "aux_height_weight=1.0 but height_head delta missing from first WM update")
                if EXPECTED_AUX_HEIGHT_WEIGHT == 0 and "height_head" in depth_summaries:
                    fatal("first_wm_aux_head_unexpected", "aux_height_weight=0.0 but height_head snapshot present")
                STATE["first_wm"] = rec
                _atomic_json("first_wm_update.json", rec)
                dm = " ".join(f"{k}_delta={v['delta_l2']:.3e} changed={v['changed_numel']}" for k, v in depth_summaries.items())
                print(f"[P2A] first_wm_update log_it={rec['log_it']} delta_l2={summary['delta_l2']} changed={summary['changed_numel']} {dm}",
                      flush=True)
            except HookError:
                raise
            except Exception as exc:  # noqa: BLE001
                fatal("first_wm_record_failed", f"{type(exc).__name__}: {exc}")
        return out

    def sample_valid_starts(self, B):
        alpha = _rwis_alpha()
        if alpha == 0.0:
            out = orig_starts(self, B)
            if COUNTERS_ENABLED:
                _record_imag_starts(self, out[0], rwis=None)
            return out
        from instinct_mj.rl.acp.mdp import ODO_HIST

        if self.cfg.get("start_sampling", "uniform") != "uniform" or float(self.cfg.get("start_balance_frac", 0.0)) != 0.0:
            fatal("rwis_unsupported_mode", "RWIS requires start_sampling='uniform' and start_balance_frac=0")
        eligible = self.buffer.eligible_starts(lambda f: f <= self.motion.clip_end[self.motion.clip_id[f]])
        if len(eligible) == 0:
            raise RuntimeError("No buffered state is an imagination start.")
        dev = self.device
        dt = _dev_tensors(dev)
        age_col, env_col = eligible[:, 0].long().to(dev), eligible[:, 1].long().to(dev)
        f_s = self.buffer.data["f"][self.buffer._row(age_col), env_col].long().to(dev)
        clip_s = self.motion.clip_id[f_s].to(dev).long()
        cidx_s = dt["clip_to_idx"][clip_s.clamp(0, MOTION_COUNT - 1)]
        _require((cidx_s >= 0).all(), "other_clip_rwis_eligible", "RWIS eligible start clip id outside the 8 train clips")
        local_s = (f_s - self.motion.clip_start[clip_s.to(self.motion.clip_start.device)].to(dev)).long()
        rt_s = dt["rt"][cidx_s.clamp(0, len(TRAIN_IDS) - 1)]
        _require(((local_s >= 0) & (local_s < rt_s)).all(), "rwis_local_frame", "RWIS eligible start local frame outside its clip")
        bins = self.reset_bins
        if bins is None or not getattr(bins, "_p1b_patched", False):
            fatal("rwis_missing_bins", "RWIS requires the locked ReturnBins")
        b_dev = bins.bin_offset.device
        b_global = bins.bin_of(clip_s.to(b_dev), local_s.to(b_dev)).to(dev)
        b_local = bins._p1b_local[b_global.clamp(0, NUM_BINS - 1)].to(dev).long()
        _require((b_local >= 0).all(), "rwis_bin_lookup", "RWIS eligible state outside the 31 active train bins")
        n_b = torch.bincount(b_local, minlength=ACTIVE_BIN_COUNT).long()
        bin_p = bins.bin_p[bins._p1b_active_idx].float().to(dev)
        _p1b_valid, p_eff = _rwis_effective_p(bin_p, n_b)
        n_rwis = int(round(int(B) * alpha))
        n_unif = int(B) - n_rwis
        if n_rwis < 0 or n_unif < 0:
            fatal("rwis_split", f"invalid RWIS split n_rwis={n_rwis} n_unif={n_unif} B={B}")
        if n_rwis > 0:
            if p_eff is not None:
                drew = torch.multinomial(p_eff, n_rwis, replacement=True)
                order = torch.argsort(b_local)
                offsets = torch.cumsum(n_b, 0) - n_b
                nb_drew = n_b[drew]
                pos_in = (torch.rand(n_rwis, device=dev) * nb_drew.float()).long().clamp(max=nb_drew - 1)
                pos = offsets[drew] + pos_in
                pick_rwis = eligible[order[pos]]
            else:
                with _LOCK:
                    STATE["rwis"]["fallback_count"] = int(STATE["rwis"].get("fallback_count", 0)) + 1
                    STATE["counts"]["rwis_fallback"] = int(STATE["counts"].get("rwis_fallback", 0)) + 1
                print(f"[P2A] RWIS fallback to uniform: no eligible state in a positive-probability bin (n_rwis={n_rwis})", flush=True)
                pick_rwis = eligible[torch.randint(0, len(eligible), (n_rwis,), device=dev)]
        else:
            pick_rwis = eligible[:0]
        pick_unif = eligible[torch.randint(0, len(eligible), (n_unif,), device=dev)]
        pick = torch.cat((pick_rwis, pick_unif), dim=0)
        out = self.buffer.starts_at(pick[:, 0], pick[:, 1], ODO_HIST)
        if COUNTERS_ENABLED:
            _record_imag_starts(self, out[0], rwis=(pick_rwis, pick_unif))
        return out

    def policy_update(self, *a, **k):
        idx = int(STATE["counts"]["policy_calls"])
        STATE["counts"]["policy_calls"] = idx + 1
        it = int(getattr(self, "it", -1))
        snap_ac = snap_cr = before_arrays = None
        actor_wm_only_check = None
        if idx == 0:
            expected = int(self.cfg["wm_only_iters"])
            resumed = bool(self.cfg.get("resume", False))
            if not resumed and it != expected:
                fatal("unexpected_first_policy_iter", f"first policy update at runner it {it}, expected {expected} (wm_only_iters)")
            if float(self.cfg.get("pi_batch", -1)) != float(EXPECTED_PI_BATCH):
                fatal("unexpected_policy_config", f"pi_batch {self.cfg.get('pi_batch')} != {EXPECTED_PI_BATCH}")
            actor_snap_wm = STATE.get("wm_actor_snapshot")
            if actor_snap_wm is not None:
                actor_wm_only_check = _delta_and_grad_summary(actor_snap_wm, self.ac.actor)
                if actor_wm_only_check["changed_numel"] != 0 or actor_wm_only_check["delta_max_abs"] != 0.0 or not actor_wm_only_check["delta_all_finite"]:
                    fatal("ac_actor_changed_during_wm_only", f"ac.actor changed during WM-only iterations: {actor_wm_only_check}")
            snap_ac = _snapshot_params(self.ac)
            snap_cr = _snapshot_params(self.critic)
            before_arrays = _clone_arrays()
        out = orig_pi(self, *a, **k)
        if isinstance(out, (tuple, list)):
            tensors = [v for v in out[:5] if torch.is_tensor(v)]
            if len(out) >= 6 and isinstance(out[5], dict):
                tensors.extend([v for v in out[5].values() if torch.is_tensor(v)])
            if tensors:
                _require(torch.stack([torch.isfinite(v.detach().double()).all() for v in tensors]).all(),
                         "nonfinite_policy_output", "non-finite value in policy_update output")
        S = _init_stats(self.device)
        if isinstance(out, (tuple, list)) and len(out) >= 5:
            names = ("policy_loss_sum", "value_loss_sum", "imag_r_sum", "grad_norm_sum", "surv_sum")
            for key, v in zip(names, out[:5]):
                if torch.is_tensor(v):
                    m = v.detach().double().mean()
                    S[key] = S[key] + m
                    S["i_" + key] = S["i_" + key] + m
            S["policy_count"] = S["policy_count"] + 1.0
            S["i_policy_count"] = S["i_policy_count"] + 1.0
        else:
            fatal("policy_update_output_shape", f"unexpected policy_update output: {type(out).__name__}")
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
                if (not ac_summary["delta_all_finite"] or not cr_summary["delta_all_finite"]
                        or ac_summary["changed_numel"] == 0 or cr_summary["changed_numel"] == 0 or returned_finite is not True):
                    fatal("first_policy_update_bad", "first policy/critic update not finite or no weight change")
                after = _clone_arrays()
                d_imag = [int(round(float(x))) for x in (after["imag_starts_by_bin"] - before_arrays["imag_starts_by_bin"]).detach().cpu().tolist()]
                d_clip = [int(round(float(x))) for x in (after["imag_clip"] - before_arrays["imag_clip"]).detach().cpu().tolist()]
                n_starts = int(sum(d_imag))
                if n_starts != EXPECTED_PI_BATCH:
                    fatal("first_policy_starts_count", f"first policy update sampled {n_starts} starts, expected {EXPECTED_PI_BATCH}")
                if any(d_clip[i] for i in range(MOTION_COUNT) if i not in TRAIN_ID_SET):
                    fatal("first_policy_starts_ids", "first policy update sampled a clip id outside the 8 train clips")
                rec = {
                    "tag": TAG, "pid": os.getpid(), "ts": time.time(),
                    "runner_it_0based": it, "log_it": it + 1, "update_call_index": 0,
                    "resumed": bool(self.cfg.get("resume", False)),
                    "actor_critic_delta": ac_summary, "critic_delta": cr_summary,
                    "ac_actor_unchanged_during_wm_only": None if actor_wm_only_check is None else {
                        "changed_numel": int(actor_wm_only_check["changed_numel"]),
                        "delta_l2": actor_wm_only_check["delta_l2"],
                        "delta_max_abs": actor_wm_only_check["delta_max_abs"],
                        "delta_all_finite": bool(actor_wm_only_check["delta_all_finite"]),
                    },
                    "returned_values": out_scalars, "returned_all_finite": returned_finite,
                    "imagination_starts": {
                        "count": n_starts,
                        "starts_by_bin": {str(int(bid)): int(d_imag[loc]) for loc, bid in enumerate(ACTIVE_BIN_IDS_SORTED)},
                        "starts_by_clip": {str(int(mid)): int(d_clip[int(mid)]) for mid in TRAIN_IDS},
                    },
                    "updates_at_first_policy": {
                        "wm_update_calls": int(STATE["counts"]["wm_calls"]),
                        "wm_updates_ok": int(STATE["counts"]["wm_ok"]),
                        "wm_updates_skipped": int(STATE["counts"]["wm_skipped"]),
                        "collect_calls": int(STATE["counts"]["collect_calls"]),
                        "collect_steps": int(STATE["counts"]["collect_steps"]),
                        "env_transitions_total": int(STATE["counts"].get("collect_env_transitions", 0)),
                    },
                    "wall_since_process_start_s": time.time() - STATE["start_epoch"],
                    "note": "first policy+critic update in this process (wm_only_iters enforced before policy updates)",
                }
                STATE["first_policy"] = rec
                _atomic_json("first_policy_update.json", rec)
                _flush_metrics(self, "first_policy_update", log_it=it + 1)
                print(f"[P2A] first_policy_update log_it={rec['log_it']} it={it} ac_changed={ac_summary['changed_numel']} "
                      f"critic_changed={cr_summary['changed_numel']} starts={n_starts} finite={returned_finite}", flush=True)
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
        if getattr(self, "has_depth", False) and self.latent_dec is not None:
            # P1-1 / T1-C G4: enforce fatally that the depth resume actually restored latent_dec, wm and opt_wm.
            if not hasattr(type(self), "_sidecar"):
                fatal("resume_latent_dec_missing", "runner class has no _sidecar staticmethod; cannot locate sidecar for depth resume")
            side_path = Path(type(self)._sidecar(str(path)))
            if not side_path.is_file() or side_path.stat().st_size <= 0:
                fatal("resume_latent_dec_missing", f"sidecar missing or empty for depth resume: {side_path}")
            try:
                ck = torch.load(side_path, map_location="cpu", weights_only=False)
            except Exception as exc:  # noqa: BLE001
                fatal("resume_latent_dec_missing", f"cannot inspect sidecar {side_path}: {type(exc).__name__}: {exc}")
            missing_keys = [k for k in ("latent_dec", "wm", "opt_wm") if k not in ck]
            if missing_keys:
                fatal("resume_latent_dec_missing", f"sidecar {side_path} missing required keys {missing_keys}")
            expected_keys = set(self.latent_dec.state_dict().keys())
            ck_dec_keys = set(ck["latent_dec"].keys())
            if ck_dec_keys != expected_keys:
                fatal("resume_latent_dec_missing",
                      f"sidecar latent_dec keys mismatch: missing={sorted(expected_keys - ck_dec_keys)} extra={sorted(ck_dec_keys - expected_keys)}")
            loaded_sd = self.latent_dec.state_dict()
            for k_, v_ in ck["latent_dec"].items():
                if not torch.equal(loaded_sd[k_].detach().cpu().float(), v_.detach().cpu().float()):
                    fatal("resume_latent_dec_missing", f"latent_dec tensor {k_} in memory does not match the sidecar after load")
            _check_params_finite(self)
            model_path_p = Path(str(path))
            norm_eq = {}
            try:
                mck = torch.load(model_path_p, map_location="cpu", weights_only=False)
                for gname, norm in self.normalizers.items():
                    key = f"{gname}_normalizer_state_dict"
                    if not isinstance(mck, dict) or key not in mck:
                        norm_eq[gname] = False
                    else:
                        norm_eq[gname] = bool(_tensors_struct_equal(norm.state_dict(), mck[key]))
            except Exception as exc:  # noqa: BLE001
                fatal("resume_model_normalizer_check_failed",
                      f"cannot inspect model checkpoint {model_path_p}: {type(exc).__name__}: {exc}")
            if not norm_eq or not all(norm_eq.values()):
                fatal("resume_normalizers_not_restored", f"normalizers do not match model checkpoint after load: {norm_eq}")
            depth_restore = _verify_resume_depth_state(self, ck, side_path)
            depth_restore["normalizers_equal_model_ckpt"] = norm_eq
            depth_restore["all_normalizers_restored"] = True
            depth_restore["counters"] = {
                "iteration": int(ck.get("iteration", -1)),
                "runner_it": int(getattr(self, "it", -1)),
                "checkpoint_it": int(getattr(self, "checkpoint_it", -1)),
                "sim_steps_runner": int(getattr(self, "sim_steps", -1)),
                "sim_steps_sidecar": int(ck.get("sim_steps", -1)),
                "wall_offset_runner": float(getattr(self, "wall_offset", -1.0)),
                "wall_time_sidecar": float(ck.get("wall_time", -1.0)),
            }
            cts = depth_restore["counters"]
            depth_restore["counters_equal_sidecar"] = bool(
                cts["iteration"] == cts["runner_it"] == cts["checkpoint_it"]
                and cts["sim_steps_runner"] == cts["sim_steps_sidecar"]
                and abs(cts["wall_offset_runner"] - cts["wall_time_sidecar"]) <= 1e-6
            )
            STATE.setdefault("depth_resume", []).append(depth_restore)
            _atomic_json("depth_resume_check.json", {"events": STATE["depth_resume"]})
        bins = getattr(self, "reset_bins", None)
        _ck_bins = locals().get("ck")
        bins_exact = (
            _verify_bins_restored_exact(bins, _ck_bins)
            if isinstance(_ck_bins, dict) else {"bins_exact_match": False, "errors": ["sidecar ck unavailable (non-depth resume)"]}
        )
        if bins is not None:
            if not getattr(bins, "_p1b_patched", False):
                fatal("resume_bins_not_patched", "resume with unpatched ReturnBins")
            eff_before = bins.effort.detach().clone()
            cnt_before = bins.count.detach().clone()
            val_before = bins.value.detach().clone()
            wavg_before = bins.bin_w_avg.detach().clone()
            bins._p1b_recompute()
            bins.update_probabilities()
            _require(torch.equal(bins.effort, eff_before), "resume_effort_changed", "resume recompute changed effort (double-add guard)")
            _require(torch.equal(bins.count, cnt_before), "resume_count_changed", "resume changed count")
            _require(torch.equal(bins.value, val_before), "resume_value_changed", "resume changed bin_G / value")
            _require(torch.equal(bins.bin_w_avg, wavg_before), "resume_wavg_changed", "resume changed bin_w_avg")
            p = bins.bin_p
            act = bins._p1b_active
            idx = bins._p1b_active_idx
            _require(p[~act].abs().sum() == 0, "resume_bin_p_outside", "restored bin_p has mass outside the 31 active bins")
            _require(((p[idx].sum() - 1.0).abs() < 1e-5), "resume_bin_p_sum", "restored bin_p over the 31 active bins does not sum to 1")
            _require(torch.isfinite(p).all() & torch.isfinite(bins.effort).all() & torch.isfinite(bins.value).all(), "resume_bins_nonfinite",
                     "non-finite restored bins state")
            w = bins.motion_buffer._motion_weights
            dtc = _dev_tensors(w.device)
            _require((w[~dtc["train_mask"]].abs().sum() == 0) & ((w[dtc["train_ids"]].sum() - 1.0).abs() < 1e-5) & (w[dtc["train_ids"]] > 0).all(),
                     "resume_weights", "restored clip weights invalid (outside zero / sum 1 over the 8 train clips)")
            rec = {
                "ts": time.time(), "ts_iso": _now_iso(), "pid": os.getpid(), "path": str(path),
                "restored_bins": int(len(bins.bin_clip)),
                "active_bins": ACTIVE_BIN_COUNT,
                "bin_p_active": [float(x) for x in p[idx].detach().cpu().tolist()],
                "bin_p_outside_sum": float(p[~act].abs().sum().item()),
                "effort_unchanged_by_recompute": True,
                "count_unchanged_by_recompute": True,
                "value_unchanged_by_recompute": True,
                "weights_train": [float(x) for x in w[dtc["train_ids"].to(w.device)].detach().cpu().tolist()],
                "weights_outside_sum": float(w[~dtc["train_mask"]].abs().sum().item()),
                "bins_exact_match": bool(bins_exact.get("bins_exact_match")),
                "bins_exact_detail": bins_exact,
                "note": "restored bin_G / count / effort / bin_w_avg; bin_p recomputed over the 31 active bins without adding effort",
            }
            STATE["resume_events"].append(rec)
            _append_jsonl("resume_events.jsonl", rec)
            print(f"[P2A] resume bins restored: active_bins=31 bin_p_sum={float(p[idx].sum().item()):.6f} effort_added=0", flush=True)
        if getattr(self, "has_depth", False) and self.latent_dec is not None:
            depth_restore["bins_exact_match"] = bool(bins_exact.get("bins_exact_match"))
            depth_restore["bins_exact_detail"] = bins_exact
            _atomic_json("depth_resume_check.json", {"events": STATE["depth_resume"]})
            pre = {
                "ts": time.time(), "ts_iso": _now_iso(), "pid": os.getpid(),
                "checkpoint": str(path),
                "sidecar": str(Path(type(self)._sidecar(str(path)))),
                "restored_iteration": int(getattr(self, "it", -1)),
                "counters_equal_sidecar": bool(depth_restore.get("counters_equal_sidecar")),
                "all_normalizers_restored": bool(depth_restore.get("all_normalizers_restored")),
                "height_head_restored_equal": depth_restore.get("height_head_restored_equal"),
                "opt_wm_state_dict_equal_to_sidecar": bool(depth_restore.get("opt_wm_state_dict_equal_to_sidecar")),
                "opt_wm_adam_step_expected": depth_restore.get("opt_wm_adam_step_expected"),
                "latent_dec_restored_equal": depth_restore.get("latent_dec_restored_equal"),
                "wm_restored_equal": depth_restore.get("wm_restored_equal"),
                "bins_restored": bool(bins is not None and len(getattr(bins, "bin_clip", [])) > 0),
                "bins_exact_match": bool(bins_exact.get("bins_exact_match")),
                "bins_exact_detail": bins_exact,
                "resume_events_count": len(STATE.get("resume_events", [])),
                "pre_refill": True,
            }
            STATE["pre_refill_restore"] = pre
            _atomic_json("pre_refill_restore.json", pre)
        return ret

    def save(self, path, infos=None):
        ret = orig_save(self, path, infos)
        p = Path(path)
        side = p.with_name("acp_state_" + p.name[len("model_"):]) if p.name.startswith("model_") else None
        if side is None or not p.is_file() or not side.is_file() or p.stat().st_size <= 0 or side.stat().st_size <= 0:
            fatal("save_pair_missing", f"paired checkpoint missing for {path}")
        it = int(getattr(self, "it", -1))
        _check_params_finite(self)
        try:
            import torch as _torch
            mck = _torch.load(p, map_location="cpu", weights_only=False)
            msd = mck.get("model_state_dict", {}) if isinstance(mck, dict) else {}
            if any(str(k_).startswith("height_head") for k_ in msd):
                fatal("save_model_contains_height_head", "height_head found inside model_*.pt model_state_dict (must stay sidecar-only)")
            sck = _torch.load(side, map_location="cpu", weights_only=False)
            if EXPECTED_AUX_HEIGHT_WEIGHT > 0:
                if "height_head" not in sck or not isinstance(sck["height_head"], dict):
                    fatal("save_sidecar_missing_height_head", f"sidecar {side} missing 'height_head' with aux enabled")
                hh = sck["height_head"]
                if tuple(hh.keys()) != AUX_HEAD_KEYS:
                    fatal("save_sidecar_height_head_keys", f"sidecar height_head keys {tuple(hh.keys())} != {AUX_HEAD_KEYS}")
                if sum(int(v_.numel()) for v_ in hh.values() if _torch.is_tensor(v_)) != AUX_HEAD_PARAM_COUNT:
                    fatal("save_sidecar_height_head_numel", "sidecar height_head parameter count mismatch")
                for k_, v_ in hh.items():
                    if not _torch.is_tensor(v_) or v_.dtype != _torch.float32 or not bool(_torch.isfinite(v_).all().item()):
                        fatal("save_sidecar_height_head_invalid", f"sidecar height_head tensor {k_} invalid or non-finite")
                if not isinstance(sck.get("cfg"), dict) or float(sck["cfg"].get("aux_height_weight", -1.0)) != float(EXPECTED_AUX_HEIGHT_WEIGHT):
                    fatal("save_sidecar_aux_cfg", "sidecar cfg aux_height_weight missing/mismatched")
            elif "height_head" in sck:
                fatal("save_sidecar_unexpected_height_head", f"sidecar {side} contains 'height_head' with aux disabled")
        except HookError:
            raise
        except Exception as exc:  # noqa: BLE001
            fatal("save_sidecar_inspect_failed", f"{type(exc).__name__}: {exc}")
        rec = _register_checkpoint(self, it, p, side, reason="save")
        print(f"[P2A] checkpoint saved it={it} model={p.name} sidecar={side.name} bytes={rec['model_bytes']}/{rec['sidecar_bytes']}", flush=True)
        return ret

    def learn(self, *a, **k):
        t0 = time.time()
        try:
            STATE["learn_t_start"] = time.time() - float(getattr(self, "wall_offset", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            STATE["learn_t_start"] = time.time()
        STATE["learn_wall_start_epoch"] = t0
        old_handlers = {}

        def _on_signal(signum, frame):
            with _LOCK:
                if STATE.get("interrupt_requested") is None:
                    STATE["interrupt_requested"] = int(signum)
                    print(f"[P2A] signal {signum} received: graceful stop at next iteration boundary", flush=True)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)
            except Exception:  # noqa: BLE001
                pass
        status, err = "completed", None
        completed_return = False
        try:
            res = orig_learn(self, *a, **k)
            completed_return = True
            return res
        except _P1BInterrupted as exc:
            status = "interrupted"
            STATE["interrupt_rec"] = exc.record
            return None
        except BaseException as exc:  # noqa: BLE001
            status, err = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            for sig, h in old_handlers.items():
                try:
                    signal.signal(sig, h)
                except Exception:  # noqa: BLE001
                    pass
            fail_post = None
            try:
                if status == "completed" and STATE.get("interrupt_requested") is not None:
                    status = "interrupted"
                    STATE["interrupt_rec"] = _save_checkpoint_at_boundary(self, int(getattr(self, "it", 0)))
                if status == "completed":
                    n_pol = int(STATE["counts"].get("policy_calls", 0))
                    if n_pol == 0:
                        end_actor = _record_actor_end_check(self)
                    else:
                        end_actor = {
                            "ok": True, "applicable": False, "policy_calls": n_pol,
                            "note": "policy updates occurred (formal training); WM-only actor-unchanged check is not applicable",
                        }
                        STATE["ac_actor_end_unchanged"] = end_actor
                    if end_actor is not None and not end_actor.get("ok", False):
                        status = "error"
                        err = f"ac.actor changed during WM-only run: {end_actor}"
                        fail_post = err
                _finalize_learn(self, status, err, t0)
            except Exception as exc:  # noqa: BLE001
                print(f"[P2A] finalize failed: {type(exc).__name__}: {exc}", flush=True)
            if completed_return and fail_post is not None:
                raise RuntimeError(fail_post)

    cls.setup_training = setup_training
    cls.collect = collect
    cls.wm_update = wm_update
    cls.sample_valid_starts = sample_valid_starts
    cls.policy_update = policy_update
    cls._load_sidecar = _load_sidecar
    cls.save = save
    cls.learn = learn
    cls._p1b_patched = True
    STATE["patched"]["instinct_mj.rl.acp.runner"] = True


# --------------------------------------------------------------------- installer
_TARGETS = {
    "instinct_mj.motion_reference.motion_files.amass_motion": _patch_amass_motion,
    "instinct_mj.motion_reference.motion_files.terrain_motion": _patch_terrain_motion,
    "instinct_mj.terrains.trimesh.mesh_terrains": _patch_mesh_terrains,
    "instinct_mj.tasks.acp.mdp.reset_bins": _patch_reset_bins,
    "instinct_mj.tasks.acp.mdp.legal_start": _patch_legal_start,
    "instinct_mj.rl.acp.buffer": _patch_buffer,
    "instinct_mj.rl.acp.runner": _patch_runner,
}


class _P1BHookFinder(importlib.abc.MetaPathFinder):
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
                except Exception:  # noqa: BLE001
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
                        fatal("hook_patch_failed", f"{fullname}: {type(exc).__name__}: {exc}", exit_code=102)

            spec.loader = _WrappedLoader()
            return spec
        finally:
            self._busy.discard(fullname)


def install() -> None:
    if STATE["installed"]:
        return
    PASSIVE_DIR.mkdir(parents=True, exist_ok=True)
    STATE["install_epoch"] = time.time()
    STATE["rwis_alpha"] = _rwis_alpha()
    sys.meta_path.insert(0, _P1BHookFinder())
    STATE["installed"] = True
    _atomic_json("hook_installed.json", {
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
        "rwis_alpha": STATE["rwis_alpha"],
        "counters_enabled": COUNTERS_ENABLED,
        "train_motion_ids": list(TRAIN_IDS),
        "unseen_motion_ids": list(MS["unseen_ids"]),
        "active_bin_count": ACTIVE_BIN_COUNT,
        "active_bin_ids_sorted": list(ACTIVE_BIN_IDS_SORTED),
        "motion_set": MS["path"],
        "motion_set_motion_ids_sha256": hashlib.sha256(json.dumps(MS["train_ids"]).encode()).hexdigest(),
        "task": TASK,
        "depth_shape": list(DEPTH_SHAPE),
        "depth_channels": DEPTH_CHANNELS,
        "depth_skip": DEPTH_SKIP,
        "depth_max_delay": DEPTH_MAX_DELAY,
        "depth_range": list(DEPTH_RANGE),
        "expected_envs": EXPECTED_ENVS,
        "expected_wm_batch": EXPECTED_WM_BATCH,
        "expected_wm_batches": EXPECTED_WM_BATCHES,
        "expected_pi_batch": EXPECTED_PI_BATCH,
        "expected_cuda_graph_policy": EXPECTED_CUDA_GRAPH_POLICY,
        "expected_wm_only_iters": EXPECTED_WM_ONLY_ITERS,
        "expected_save_interval": EXPECTED_SAVE_INTERVAL,
        "expected_log_interval": EXPECTED_LOG_INTERVAL,
        "expected_max_iters": EXPECTED_MAX_ITERS,
        "expected_aux_height_weight": EXPECTED_AUX_HEIGHT_WEIGHT,
        "flush_interval": FLUSH_INTERVAL,
        "milestones": list(MILESTONES),
        "skip_streak_limit": SKIP_STREAK_LIMIT,
        "targets": sorted(_TARGETS),
        "strict": "any patch/install error exits non-zero before collection",
    })
    print(f"[P2A] hook installed pid={os.getpid()} tag={TAG} rwis_alpha={STATE['rwis_alpha']} passive={PASSIVE_DIR} targets={len(_TARGETS)}",
          flush=True)
