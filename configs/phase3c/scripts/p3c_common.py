#!/usr/bin/env python3
"""Shared CPU-testable helpers and matched-env builders for Phase 3C frozen diagnostics."""

from __future__ import annotations

import copy
import glob
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_P3C = (ROOT / "artifacts/phase3c").resolve()
EXPERIMENTS_P3C = (ROOT / "experiments/phase3c").resolve()
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
DATASET_METADATA_SHA256 = "8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d"
DATASET_METADATA_CANONICAL_SHA256 = "9df59847ee8a232b0b8680ccbd6b70471f47e0048e2c490246d941f57274054b"
TASK = "Instinct-ACP-Depth-Track-G1-v1"
TRAIN8 = (636, 310, 621, 812, 45, 831, 846, 62)
UNSEEN4 = (746, 674, 829, 852)
TRAIN8_SET = set(TRAIN8)
UNSEEN4_SET = set(UNSEEN4)
BATCH_SEEDS = (1001, 1002, 1003, 1004)
WM_BATCH = 1024
WM_WINDOW = 8
LATENT_WINDOWS = 512
LATENT_RECON_IMAGES = 512
NUM_ENVS = 1024
DEPTH_QUANT_SCALE = 255.0
SCAN_NY, SCAN_NX = 11, 17
TRACKER_Y, TRACKER_X = slice(2, 9), slice(4, 13)
SCAN_OFFSET = 0.5
TRACKER_GRID_YX = (7, 9)
EDGE_THRESHOLD_M = 0.05
HEIGHT_TARGET_SCALE_M = 0.25
STATE_ERROR_DIM = 58
NUM_JOINTS = 23
EXPECTED_DEPTH_SKIP = 5
EXPECTED_DEPTH_FRAME_OFFSETS = (35, 30, 25, 20, 15, 10, 5, 0)
ADAM_CLIP_SEMANTICS = "fixed_clip_counterfactual"

# Frozen diagnostic checkpoints (protocol section 2 order).
CHECKPOINT_SPECS = [
    {"key": "B42-D_2000", "arm": "B42-D", "arm_slug": "B42-D", "train_seed": 42, "iteration": 2000, "aux_height_weight": 0.0, "experiment_rel": "experiments/phase2a/arm_b_d"},
    {"key": "B42-D_4000", "arm": "B42-D", "arm_slug": "B42-D", "train_seed": 42, "iteration": 4000, "aux_height_weight": 0.0, "experiment_rel": "experiments/phase2a/arm_b_d"},
    {"key": "D'42_2000", "arm": "D'42", "arm_slug": "Dp42", "train_seed": 42, "iteration": 2000, "aux_height_weight": 1.0, "experiment_rel": "experiments/phase3b/arm_dp42_d"},
    {"key": "D'42_4000", "arm": "D'42", "arm_slug": "Dp42", "train_seed": 42, "iteration": 4000, "aux_height_weight": 1.0, "experiment_rel": "experiments/phase3b/arm_dp42_d"},
    {"key": "B43-D_2000", "arm": "B43-D", "arm_slug": "B43-D", "train_seed": 43, "iteration": 2000, "aux_height_weight": 0.0, "experiment_rel": "experiments/phase2b/arm_b43_d"},
    {"key": "B43-D_4000", "arm": "B43-D", "arm_slug": "B43-D", "train_seed": 43, "iteration": 4000, "aux_height_weight": 0.0, "experiment_rel": "experiments/phase2b/arm_b43_d"},
    {"key": "D'43_2000", "arm": "D'43", "arm_slug": "Dp43", "train_seed": 43, "iteration": 2000, "aux_height_weight": 1.0, "experiment_rel": "experiments/phase3b/arm_dp43_d"},
    {"key": "D'43_4000", "arm": "D'43", "arm_slug": "Dp43", "train_seed": 43, "iteration": 4000, "aux_height_weight": 1.0, "experiment_rel": "experiments/phase3b/arm_dp43_d"},
]
CHECKPOINT_BY_KEY = {c["key"]: c for c in CHECKPOINT_SPECS}

# Preregistered snapshot collection pools, in execution order.
POOLS = [
    {"name": "pool_s42_from_B", "seed_group": 42, "kind": "from_B", "collector": "B42-D_4000", "collection_seed": 4201},
    {"name": "pool_s42_from_Dp", "seed_group": 42, "kind": "from_Dp", "collector": "D'42_4000", "collection_seed": 4202},
    {"name": "pool_s43_from_B", "seed_group": 43, "kind": "from_B", "collector": "B43-D_4000", "collection_seed": 4301},
    {"name": "pool_s43_from_Dp", "seed_group": 43, "kind": "from_Dp", "collector": "D'43_4000", "collection_seed": 4302},
    {"name": "pool_s42_from_B_rep2", "seed_group": 42, "kind": "repeat_control", "collector": "B42-D_4000", "collection_seed": 4201},
]
POOL_BY_NAME = {p["name"]: p for p in POOLS}
REPEAT_BASE_POOL = "pool_s42_from_B"
REPEAT_POOL = "pool_s42_from_B_rep2"
FROZEN_LOCK_PATH = ARTIFACTS_P3C / "T0_protocol/frozen_lock_p3c.json"


# --------------------------------------------------------------------------- paths / io
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: Path, obj: Any, *, stop_at: Path = ROOT) -> None:
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.islink(abs_p):
        raise RuntimeError(f"refusing symlink json path: {abs_p}")
    cur = abs_p
    stop = Path(stop_at).resolve()
    while True:
        if os.path.islink(cur):
            raise RuntimeError(f"refusing symlink path component: {cur}")
        if cur == stop or cur.parent == cur:
            break
        cur = cur.parent
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = abs_p.with_name(f"{abs_p.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    payload = (json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n").encode("utf-8")
    with open(tmp, "xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, abs_p)


def atomic_torch_save(path: Path, obj: Any) -> None:
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.islink(abs_p):
        raise RuntimeError(f"refusing symlink torch path: {abs_p}")
    abs_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = abs_p.with_name(f"{abs_p.name}.tmp.{os.getpid()}.{time.monotonic_ns()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, abs_p)


def resolve_checkpoint_paths(spec: dict[str, Any], *, with_sha: bool = False) -> dict[str, Any]:
    it = int(spec["iteration"])
    pattern = str(ROOT / spec["experiment_rel"] / "logs/instinct_rl/g1AcpDepthTrackV1" / "*_g1AcpDepthTrackV1_supermimic" / f"model_{it}.pt")
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one frozen checkpoint for {spec['key']}, got {matches} (pattern {pattern})")
    model = Path(matches[0]).resolve()
    side = model.with_name(f"acp_state_{it}.pt")
    if not model.is_file() or not side.is_file():
        raise FileNotFoundError(f"missing model/sidecar for {spec['key']}: {model} / {side}")
    out = {"checkpoint_key": spec["key"], "model_path": str(model), "state_path": str(side)}
    if with_sha:
        out["model_sha256"] = sha256_file(model)
        out["state_sha256"] = sha256_file(side)
        out["model_bytes"] = model.stat().st_size
        out["state_bytes"] = side.stat().st_size
    return out


def require_frozen_lock_ok() -> dict[str, Any]:
    """Fail-closed check: frozen_lock_p3c.json must exist and have overall_pass == true."""
    if not FROZEN_LOCK_PATH.is_file() or os.path.islink(FROZEN_LOCK_PATH):
        raise RuntimeError(f"frozen lock missing or symlink: {FROZEN_LOCK_PATH}")
    lock = json.loads(FROZEN_LOCK_PATH.read_text(encoding="utf-8"))
    if not isinstance(lock, dict) or lock.get("overall_pass") is not True:
        raise RuntimeError(f"frozen lock overall_pass != true at {FROZEN_LOCK_PATH}")
    errs = lock.get("errors")
    if errs:
        raise RuntimeError(f"frozen lock reports errors: {errs}")
    return {
        "lock_path": str(FROZEN_LOCK_PATH),
        "lock_sha256": sha256_file(FROZEN_LOCK_PATH),
        "schema_version": lock.get("schema_version"),
        "overall_pass": True,
    }


def verify_against_frozen_lock(spec: dict[str, Any], cp: dict[str, Any], *, with_sha: bool = False, require_present: bool = False) -> dict[str, Any]:
    """Cross-check resolved checkpoint paths/SHA against T0-C frozen_lock_p3c.json; require_present for --execute."""
    if not FROZEN_LOCK_PATH.is_file():
        if require_present:
            raise RuntimeError(f"frozen lock missing (required for execution): {FROZEN_LOCK_PATH}")
        return {"checked": False, "lock_present": False, "lock_path": str(FROZEN_LOCK_PATH)}
    lock_info = require_frozen_lock_ok()
    lock = json.loads(FROZEN_LOCK_PATH.read_text(encoding="utf-8"))
    entries = lock.get("diagnostic_checkpoints") if isinstance(lock, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError(f"frozen lock malformed: {FROZEN_LOCK_PATH}")
    match = None
    for e in entries:
        if isinstance(e, dict) and e.get("arm") == spec["arm"] and int(e.get("seed", -1)) == int(spec["train_seed"]) and int(e.get("iter", -1)) == int(spec["iteration"]):
            match = e
            break
    if match is None:
        raise RuntimeError(f"checkpoint {spec['key']} missing from frozen lock {FROZEN_LOCK_PATH}")
    rel_model = str(ROOT / match["model"]["rel"])
    rel_state = str(ROOT / match["sidecar"]["rel"])
    errs = []
    if rel_model != cp["model_path"]:
        errs.append(f"model path {cp['model_path']} != locked {rel_model}")
    if rel_state != cp["state_path"]:
        errs.append(f"state path {cp['state_path']} != locked {rel_state}")
    if with_sha:
        if match["model"].get("sha256") != cp.get("model_sha256"):
            errs.append(f"model sha {cp.get('model_sha256')} != locked {match['model'].get('sha256')}")
        if match["sidecar"].get("sha256") != cp.get("state_sha256"):
            errs.append(f"state sha {cp.get('state_sha256')} != locked {match['sidecar'].get('sha256')}")
    if errs:
        raise RuntimeError(f"frozen lock cross-check failed for {spec['key']}: " + "; ".join(errs))
    return {
        "checked": True, "lock_present": True, "lock_path": str(FROZEN_LOCK_PATH),
        "lock_sha256": lock_info["lock_sha256"], "lock_schema_version": lock.get("schema_version"),
        "overall_pass": True, "hashes_verified": bool(with_sha), "ok": True,
    }


def snapshot_pool_dir(pool_name: str) -> Path:
    return EXPERIMENTS_P3C / "snapshots" / pool_name


def latent_dir_for(spec: dict[str, Any]) -> Path:
    return EXPERIMENTS_P3C / "latents" / f"{spec['arm_slug']}_{int(spec['iteration'])}"

def depth_spec_report(depth_spec: Any) -> dict[str, Any]:
    """Actual depth-stack geometry/offsets exported into snapshot meta and diag results."""
    if depth_spec is None:
        raise ValueError("depth_spec is None")
    offsets = [int(x) for x in depth_spec.frame_offsets("cpu").tolist()]
    return {
        "channels": int(depth_spec.channels), "height": int(depth_spec.height), "width": int(depth_spec.width),
        "skip": int(depth_spec.skip), "max_delay": int(depth_spec.max_delay), "history_back": int(depth_spec.history_back),
        "frame_offsets": offsets, "recon_clean": bool(depth_spec.recon_clean),
        "obs_slice": [int(depth_spec.obs_slice.start), int(depth_spec.obs_slice.stop)],
        "offsets_formula": "torch.flip(torch.arange(0, channels*skip, skip))[oldest..newest]",
        "expected_skip": EXPECTED_DEPTH_SKIP,
        "expected_frame_offsets": list(EXPECTED_DEPTH_FRAME_OFFSETS),
        "offsets_match_expected": offsets == list(EXPECTED_DEPTH_FRAME_OFFSETS),
    }


def cuda_mem_info_mib(device: str | torch.device = "cuda:0") -> dict[str, float] | None:
    """Device-wide free/total/used CUDA memory in MiB (supported fallback accounting; None on CPU)."""
    if not torch.cuda.is_available():
        return None
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "free_mib": float(free_bytes) / (1024.0**2),
        "total_mib": float(total_bytes) / (1024.0**2),
        "used_mib": float(total_bytes - free_bytes) / (1024.0**2),
    }


# --------------------------------------------------------------------------- clip assertions
def assert_train8_only(clip_ids: Iterable[int] | torch.Tensor, *, context: str = "") -> dict[str, Any]:
    """Hard runtime assertion: every clip id must be one of the 8 Train-8 clips (zero Unseen-4/other)."""
    t = torch.as_tensor(clip_ids, dtype=torch.long).reshape(-1).cpu()
    vals = sorted({int(v) for v in t.tolist()})
    unseen = sorted(set(vals) & UNSEEN4_SET)
    outside = sorted(set(vals) - TRAIN8_SET)
    if unseen:
        raise ValueError(f"[{context}] forbidden UNSEEN clip id(s) {unseen}; Train-8 only")
    if outside:
        raise ValueError(f"[{context}] clip id(s) outside Train-8 {outside}; Train-8 only")
    counts = {str(c): int((t == c).sum().item()) for c in TRAIN8}
    return {"n": int(t.numel()), "input": context, "unique_train8": vals, "counts": counts, "unseen_count": 0, "outside_train8_count": 0}


# --------------------------------------------------------------------------- depth / scan / metrics
def depth_quantize(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(0.0, 1.0) * DEPTH_QUANT_SCALE).round().to(torch.uint8)


def depth_dequantize(q: torch.Tensor) -> torch.Tensor:
    return q.float() * (1.0 / DEPTH_QUANT_SCALE)


def edge_flags_y_major(grid: torch.Tensor) -> torch.Tensor:
    """4-neighbour height-diff >= 0.05 m on a y-major ``[B, 7, 9]`` tracker grid (Phase 3B definition)."""
    if grid.shape[-2:] != TRACKER_GRID_YX:
        raise ValueError(f"tracker grid must be y-major (...,7,9), got {tuple(grid.shape)}")
    d = torch.zeros_like(grid)
    dy = (grid[..., 1:, :] - grid[..., :-1, :]).abs()
    d[..., 1:, :] = torch.maximum(d[..., 1:, :], dy)
    d[..., :-1, :] = torch.maximum(d[..., :-1, :], dy)
    dx = (grid[..., :, 1:] - grid[..., :, :-1]).abs()
    d[..., :, 1:] = torch.maximum(d[..., :, 1:], dx)
    d[..., :, :-1] = torch.maximum(d[..., :, :-1], dx)
    return d >= EDGE_THRESHOLD_M


def scan_mae_strata(pred_h: torch.Tensor, target_h: torch.Tensor, *, scale: float = HEIGHT_TARGET_SCALE_M) -> dict[str, Any]:
    """Overall / flat / edge tracker-scan MAE in meters and normalized (/scale) units."""
    if pred_h.shape != target_h.shape or pred_h.shape[-1] != TRACKER_GRID_YX[0] * TRACKER_GRID_YX[1]:
        raise ValueError(f"expected matching (N,63) scan tensors, got {tuple(pred_h.shape)} vs {tuple(target_h.shape)}")
    n = int(pred_h.reshape(-1, pred_h.shape[-1]).shape[0])
    p = pred_h.reshape(n, *TRACKER_GRID_YX).float()
    t = target_h.reshape(n, *TRACKER_GRID_YX).float()
    edge = edge_flags_y_major(t)
    flat = ~edge
    err = (p - t).abs()
    out: dict[str, Any] = {"edge_threshold_m": EDGE_THRESHOLD_M, "scale_m": float(scale), "cells_total": int(err.numel()),
                           "flat_cells": int(flat.sum().item()), "edge_cells": int(edge.sum().item())}
    for name, mask in (("overall", torch.ones_like(flat)), ("flat", flat), ("edge", edge)):
        cnt = int(mask.sum().item())
        if cnt == 0:
            out[f"{name}_m"] = None
            out[f"{name}_norm"] = None
        else:
            v = float(err[mask].mean().item())
            out[f"{name}_m"] = v
            out[f"{name}_norm"] = v / float(scale)
    out["flat_empty"] = out["flat_cells"] == 0
    out["edge_empty"] = out["edge_cells"] == 0
    return out


def masked_step_stats(values: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    """Per-step (k=1..K) masked mean, pooled masked mean and k=1 value for a (B,K) metric."""
    if values.shape != mask.shape or values.ndim != 2:
        raise ValueError(f"masked_step_stats expects matching (B,K) tensors, got {tuple(values.shape)} vs {tuple(mask.shape)}")
    v = values.detach().double()
    m = mask.detach().double()
    den_step = m.sum(0)
    num_step = (v * m).sum(0)
    by_k = [float(num_step[i] / den_step[i]) if float(den_step[i]) > 0 else None for i in range(v.shape[1])]
    den = float(m.sum().item())
    masked_mean = float(num_step.sum().item() / den) if den > 0 else None
    return {"by_k": by_k, "k1": by_k[0] if by_k else None, "masked_mean": masked_mean,
            "valid_counts_by_step": [int(x) for x in den_step.tolist()]}


def state_error_metrics(err_vec: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    """Decompose ``WorldModel.state_error`` output (...,58) into protocol physical metrics."""
    if err_vec.shape[-1] != STATE_ERROR_DIM:
        raise ValueError(f"state_error last dim {err_vec.shape[-1]} != {STATE_ERROR_DIM}")
    e = err_vec.float()
    k = e.shape[-2]
    if mask.shape != e.shape[:-1]:
        raise ValueError(f"mask shape {tuple(mask.shape)} != state error prefix {tuple(e.shape[:-1])}")
    pieces = {
        "pelvis_pos_l2_m": e[..., 0:3].norm(dim=-1),
        "pelvis_rot_l2_rad": e[..., 3:6].norm(dim=-1),
        "lin_vel_l2_mps": e[..., 6:9].norm(dim=-1),
        "ang_vel_l2_radps": e[..., 9:12].norm(dim=-1),
        "joint_q_mae_rad": e[..., 12:12 + NUM_JOINTS].abs().mean(dim=-1),
        "joint_qd_mae_radps": e[..., 12 + NUM_JOINTS:12 + 2 * NUM_JOINTS].abs().mean(dim=-1),
    }
    assert all(t.shape[-1] == k for t in pieces.values())
    out = {name: masked_step_stats(val, mask) for name, val in pieces.items()}
    out["component_order"] = ["root_pos_x", "root_pos_y", "root_pos_z", "rot_log_3", "lin_vel_3", "ang_vel_3", "joint_q_23", "joint_qd_23"]
    return out


def contact_metrics(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    """Contact head metrics for (B,K,9) logits/targets and (B,K) valid mask."""
    if logits.shape != target.shape or logits.ndim != 3 or mask.shape != logits.shape[:2]:
        raise ValueError(f"bad contact shapes logits={tuple(logits.shape)} target={tuple(target.shape)} mask={tuple(mask.shape)}")
    lg, tg, mk = logits.float(), target.float(), mask.float()
    bce_links = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")  # (B,K,L)
    brier_links = (torch.sigmoid(lg) - tg) ** 2
    pred = lg > 0.0
    tgt = tg > 0.5
    acc_links = (pred == tgt).float()
    out: dict[str, Any] = {
        "contact_bce": masked_step_stats(bce_links.mean(-1), mk),
        "brier": masked_step_stats(brier_links.mean(-1), mk),
        "acc": masked_step_stats(acc_links.mean(-1), mk),
        "runner_bce_exact": float((bce_links.sum(-1) * mk).sum().item() / max(1, lg.shape[0])),
        "link_count": int(lg.shape[-1]),
    }
    mb = mk.bool().unsqueeze(-1)
    tp = ((pred & tgt) & mb).sum(dim=(0, 2)).double()
    fp = ((pred & ~tgt) & mb).sum(dim=(0, 2)).double()
    fn = ((~pred & tgt) & mb).sum(dim=(0, 2)).double()
    den = 2.0 * tp + fp + fn
    f1_by_k = [float(2.0 * tp[i] / den[i]) if float(den[i]) > 0 else None for i in range(lg.shape[1])]
    tp_t, fp_t, fn_t = float(tp.sum()), float(fp.sum()), float(fn.sum())
    den_t = 2.0 * tp_t + fp_t + fn_t
    prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else None
    rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else None
    f1_pooled = (2.0 * tp_t / den_t) if den_t > 0 else None
    valid_by_k = [int(x) for x in mk.sum(0).tolist()]
    out["f1"] = {
        "by_k": f1_by_k,
        "k1": f1_by_k[0] if f1_by_k else None,
        "masked_mean": f1_pooled,
        "precision_masked_mean": prec,
        "recall_masked_mean": rec,
        "mean_of_by_k": float(sum(x for x in f1_by_k if x is not None) / max(1, sum(x is not None for x in f1_by_k))) if any(x is not None for x in f1_by_k) else None,
        "valid_counts_by_step": valid_by_k,
    }
    return out


# --------------------------------------------------------------------------- Adam math
def adam_preconditioned_u(
    grads: Sequence[torch.Tensor],
    exp_avg_sq: Sequence[torch.Tensor],
    steps: Sequence[float],
    *,
    clip_scale: float = 1.0,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> list[torch.Tensor]:
    """u = (clip_scale * g) / (sqrt(v_t / (1 - beta2^t)) + eps) in float64, read-only."""
    if not (len(grads) == len(exp_avg_sq) == len(steps)):
        raise ValueError("grads / exp_avg_sq / steps length mismatch")
    out = []
    for g, v, t in zip(grads, exp_avg_sq, steps):
        tf = float(t)
        if tf <= 0:
            raise ValueError(f"Adam step must be > 0, got {tf}")
        gd, vd = g.detach().double(), v.detach().double()
        if gd.shape != vd.shape:
            raise ValueError(f"grad/v shape mismatch: {tuple(gd.shape)} vs {tuple(vd.shape)}")
        v_hat = vd / (1.0 - beta2**tf)
        denom = torch.sqrt(v_hat) + float(eps)
        out.append((float(clip_scale) * gd) / denom)
    return out


def adam_sim_update_delta(
    grads: Sequence[torch.Tensor],
    exp_avg: Sequence[torch.Tensor],
    exp_avg_sq: Sequence[torch.Tensor],
    steps: Sequence[float],
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    clip_scale: float = 1.0,
) -> list[torch.Tensor]:
    """Simulated next-step Adam parameter delta (read-only; no optimizer state mutation)."""
    if not (len(grads) == len(exp_avg) == len(exp_avg_sq) == len(steps)):
        raise ValueError("grads / moments / steps length mismatch")
    out = []
    for g, m, v, t in zip(grads, exp_avg, exp_avg_sq, steps):
        tf = float(t)
        if tf <= 0:
            raise ValueError(f"Adam step must be > 0, got {tf}")
        gd, md, vd = g.detach().double(), m.detach().double(), v.detach().double()
        if not (gd.shape == md.shape == vd.shape):
            raise ValueError("grad / moments shape mismatch")
        gc = float(clip_scale) * gd
        t_new = tf + 1.0
        m_new = beta1 * md + (1.0 - beta1) * gc
        v_new = beta2 * vd + (1.0 - beta2) * gc * gc
        m_hat = m_new / (1.0 - beta1**t_new)
        v_hat = v_new / (1.0 - beta2**t_new)
        out.append(-float(lr) * m_hat / (torch.sqrt(v_hat) + float(eps)))
    return out


def cat_flat(tensors: Sequence[torch.Tensor | None]) -> torch.Tensor:
    parts = [t.detach().reshape(-1).double() for t in tensors if t is not None]
    if not parts:
        return torch.zeros(0, dtype=torch.float64)
    return torch.cat(parts)


def vec_norm(v: torch.Tensor) -> float:
    return float(v.double().norm().item()) if v.numel() > 0 else 0.0


def vec_cos(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na, nb = vec_norm(a), vec_norm(b)
    if na <= 0.0 or nb <= 0.0 or a.numel() == 0 or a.numel() != b.numel():
        return None
    return float(torch.dot(a.double().reshape(-1), b.double().reshape(-1)).item() / (na * nb))


def quantile_stats(vals: Sequence[float | None]) -> dict[str, Any]:
    xs = sorted(float(v) for v in vals if v is not None)
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "p10": None, "p25": None, "p50": None, "p75": None, "p90": None, "max": None}

    def q(p: float) -> float:
        pos = (n - 1) * p
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        if lo == hi:
            return xs[lo]
        w = pos - lo
        return xs[lo] * (1.0 - w) + xs[hi] * w

    mean = sum(xs) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "min": xs[0], "p10": q(0.1), "p25": q(0.25), "p50": q(0.5), "p75": q(0.75), "p90": q(0.9), "max": xs[-1], "q10": q(0.1), "q25": q(0.25), "q50": q(0.5), "q75": q(0.75), "q90": q(0.9)}


# --------------------------------------------------------------------------- tensor state invariance
def _tensor_bytes(t: torch.Tensor) -> bytes:
    arr = t.detach().cpu().contiguous()
    try:
        return arr.numpy().tobytes()
    except TypeError:
        return arr.view(torch.uint8).numpy().tobytes()


def tensor_bundle_digest(tensors: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].detach().cpu()
        h.update(name.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(_tensor_bytes(t))
    return h.hexdigest()


def collect_module_tensors(named_modules: Sequence[tuple[str, Any]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    seen: set[int] = set()
    for prefix, mod in named_modules:
        if mod is None:
            continue
        for name, t in list(mod.named_parameters()) + list(mod.named_buffers()):
            if not torch.is_tensor(t) or id(t) in seen:
                continue
            seen.add(id(t))
            out[f"{prefix}.{name}"] = t.detach()
    return out


def collect_optimizer_tensors(opt: Any, prefix: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if opt is None:
        return out
    for gi, g in enumerate(opt.param_groups):
        lr = g.get("lr")
        if torch.is_tensor(lr):
            out[f"{prefix}.group{gi}.lr"] = lr.detach()
        for pi, p in enumerate(g["params"]):
            st = opt.state.get(p) if hasattr(opt, "state") else None
            if not isinstance(st, dict):
                continue
            for k, v in st.items():
                if torch.is_tensor(v):
                    out[f"{prefix}.group{gi}.param{pi}.{k}"] = v.detach()
    return out


def collect_muon_adam_optimizer_tensors(opt: Any, prefix: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if opt is None:
        return out
    if hasattr(opt, "adam"):
        out.update(collect_optimizer_tensors(opt.adam, f"{prefix}.adam"))
    if getattr(opt, "muon", None) is not None:
        out.update(collect_optimizer_tensors(opt.muon, f"{prefix}.muon"))
    return out


def collect_xi_tensors(runner: Any) -> dict[str, torch.Tensor]:
    """Return live mdp.xi_mean / xi_scale tensors for pre/post invariance digests."""
    out: dict[str, torch.Tensor] = {}
    mdp = getattr(runner, "mdp", None)
    if mdp is not None:
        for name in ("xi_mean", "xi_scale"):
            t = getattr(mdp, name, None)
            if torch.is_tensor(t):
                out[f"mdp.{name}"] = t.detach()
    return out


def snapshot_tensors(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in tensors.items()}


def compare_tensor_snapshots(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict[str, Any]:
    missing = sorted(set(before) - set(after))
    extra = sorted(set(after) - set(before))
    changed, errors = [], []
    max_abs = 0.0
    for k in sorted(set(before) & set(after)):
        a, b = before[k], after[k]
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            changed.append(k)
            errors.append(f"{k}: shape/dtype mismatch {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}")
            continue
        if a.numel() == 0:
            continue
        try:
            diff = (a.double() - b.double()).abs().max().item()
        except Exception:  # noqa: BLE001
            diff = 0.0 if torch.equal(a, b) else float("inf")
        if not math.isfinite(float(diff)):
            changed.append(k)
            errors.append(f"{k}: non-finite difference")
            continue
        max_abs = max(max_abs, float(diff))
        if float(diff) != 0.0:
            changed.append(k)
            errors.append(f"{k}: max_abs_diff={float(diff):.3e}")
    dig_before = tensor_bundle_digest(before)
    dig_after = tensor_bundle_digest(after)
    ok = bool(not missing and not extra and not changed and dig_before == dig_after)
    return {
        "ok": ok,
        "n_tensors": len(before),
        "max_abs_diff": float(max_abs),
        "bitwise_equal_all": bool(not changed and not missing and not extra),
        "digest_before": dig_before,
        "digest_after": dig_after,
        "digest_equal": dig_before == dig_after,
        "changed_keys": changed,
        "missing_keys": missing,
        "extra_keys": extra,
        "errors": errors[:20],
    }


def assert_tensors_unchanged(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor], *, context: str = "") -> dict[str, Any]:
    rep = compare_tensor_snapshots(before, after)
    if not rep["ok"]:
        raise RuntimeError(f"[{context}] tensor state mutated: max_abs_diff={rep['max_abs_diff']} changed={rep['changed_keys'][:10]} missing={rep['missing_keys'][:5]} extra={rep['extra_keys'][:5]}")
    return rep


# --------------------------------------------------------------------------- runtime patches (GPU child only)
class NvidiaSmiSampler:
    """Failure-resilient background nvidia-smi memory sampler.

    - queries only the visible/target device (-i <device>);
    - stops after max_consecutive_failures consecutive failures (e.g. 2), or immediately on
      FileNotFoundError, never raising out of the thread and never touching any host wrapper;
    - persists nvidia_smi_status='unavailable', sampler_error and peak_smi_mib=None on failure.
    """

    def __init__(self, interval_s: float = 0.5, max_consecutive_failures: int = 2, device_id: str | None = None):
        self.interval_s = float(interval_s)
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.device_id = str(device_id) if device_id is not None else self._visible_device_id()
        self.peak_mib: float | None = None
        self.samples = 0
        self.error: str | None = None
        self.status = "pending"
        self.consecutive_failures = 0
        self.query_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _visible_device_id() -> str:
        raw = os.environ.get("CUDA_VISIBLE_DEVICES")
        if raw is not None:
            toks = [t.strip() for t in raw.split(",") if t.strip()]
            if toks and toks[0] not in ("-1", "NoDevFiles"):
                return toks[0]
        return "0"

    def command(self) -> list[str]:
        return ["nvidia-smi", "-i", self.device_id, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]

    def _mark_unavailable(self, err: str) -> None:
        self.status = "unavailable"
        self.peak_mib = None
        self.error = str(err)

    @staticmethod
    def _parse(stdout: str) -> list[float] | None:
        vals = []
        for line in stdout.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                vals.append(float(s))
            except ValueError:
                return None
        return vals if vals else None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.query_count += 1
            try:
                out = subprocess.run(self.command(), capture_output=True, text=True, timeout=5, check=False)
                if out.returncode == 0:
                    vals = self._parse(out.stdout or "")
                    if vals is not None:
                        cur = max(vals)
                        self.peak_mib = cur if self.peak_mib is None else max(self.peak_mib, cur)
                        self.samples += 1
                        self.consecutive_failures = 0
                        self.status = "available"
                        self.error = None
                    else:
                        self.consecutive_failures += 1
                        self.error = f"nvidia-smi rc=0 invalid output: {out.stdout!r}"
                        if self.consecutive_failures >= self.max_consecutive_failures:
                            self._mark_unavailable(self.error)
                            return
                else:
                    self.consecutive_failures += 1
                    stderr = (out.stderr or "").strip().replace("\n", " ")[:300]
                    self.error = f"nvidia-smi rc={out.returncode} stderr={stderr!r}"
                    if self.consecutive_failures >= self.max_consecutive_failures:
                        self._mark_unavailable(self.error)
                        return
            except FileNotFoundError as exc:
                self._mark_unavailable(f"FileNotFoundError: {exc}")
                return
            except subprocess.TimeoutExpired as exc:
                self.consecutive_failures += 1
                self.error = f"TimeoutExpired: {exc}"
                if self.consecutive_failures >= self.max_consecutive_failures:
                    self._mark_unavailable(self.error)
                    return
            except Exception as exc:  # noqa: BLE001
                self.consecutive_failures += 1
                self.error = f"{type(exc).__name__}: {exc}"
                if self.consecutive_failures >= self.max_consecutive_failures:
                    self._mark_unavailable(self.error)
                    return
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "NvidiaSmiSampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                self._mark_unavailable(self.error or "nvidia-smi sampler thread did not stop within 2.0s")
        if self.status != "unavailable" and self.samples == 0:
            self._mark_unavailable(self.error or "no successful nvidia-smi sample")
        if self.status == "available" and self.samples == 0:
            self._mark_unavailable(self.error or "no successful nvidia-smi sample")
        if self.status == "pending":
            self._mark_unavailable(self.error or "no successful nvidia-smi sample")

    def summary(self) -> dict[str, Any]:
        return {
            "nvidia_smi_status": self.status,
            "sampler_error": self.error,
            "peak_smi_mib": (float(self.peak_mib) if (self.status == "available" and self.peak_mib is not None) else None),
            "samples": int(self.samples),
            "queries": int(self.query_count),
            "target_device": self.device_id,
            "command": self.command(),
            "max_consecutive_failures": self.max_consecutive_failures,
        }


def build_peak_vram_record(sampler_result: dict[str, Any] | None, child_peak_vram: dict[str, Any] | None) -> dict[str, Any]:
    """Persist separated nvidia-smi / device-wide mem_get_info / process allocator peak fields."""
    sm = sampler_result if isinstance(sampler_result, dict) else {}
    status = str(sm.get("nvidia_smi_status") or "unavailable")
    smi_peak_raw = sm.get("peak_smi_mib")
    smi_peak = float(smi_peak_raw) if (status == "available" and isinstance(smi_peak_raw, (int, float)) and not isinstance(smi_peak_raw, bool) and math.isfinite(float(smi_peak_raw))) else None
    cp = child_peak_vram if isinstance(child_peak_vram, dict) else {}

    def _num(v: Any) -> float | None:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
        return None

    tor_alloc = _num(cp.get("torch_peak_allocated_mib"))
    tor_res = _num(cp.get("torch_peak_reserved_mib"))
    mem_start = cp.get("cuda_mem_info_start") if isinstance(cp.get("cuda_mem_info_start"), dict) else None
    mem_end = cp.get("cuda_mem_info_end") if isinstance(cp.get("cuda_mem_info_end"), dict) else None
    if smi_peak is not None:
        peak, source = smi_peak, "nvidia_smi"
    elif tor_res is not None:
        peak, source = tor_res, "torch_max_memory_reserved_mib_fallback"
    else:
        peak, source = None, "unavailable"
    return {
        "nvidia_smi_status": status,
        "sampler_error": sm.get("sampler_error"),
        "peak_smi_mib": smi_peak,
        "torch_peak_allocated_mib": tor_alloc,
        "torch_peak_reserved_mib": tor_res,
        "cuda_mem_info_start": mem_start,
        "cuda_mem_info_end": mem_end,
        "peak_vram_mib": peak,
        "peak_vram_source": source,
    }


def run_child_subprocess(cmd: Sequence[str], log_path: Path, wall_cap_s: float) -> dict[str, Any]:
    """Run one GPU child subprocess with a log file, wall cap and failure-resilient nvidia-smi sampling."""
    lp = Path(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = float(time.time())
    with open(lp, "wb") as log_f, NvidiaSmiSampler() as sampler:
        proc = subprocess.Popen(list(cmd), stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            rc = proc.wait(timeout=float(wall_cap_s))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), 15)
            except ProcessLookupError:
                pass
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except ProcessLookupError:
                    pass
                rc = proc.wait(timeout=10)
        end_epoch = float(time.time())
        sampler_summary = sampler.summary()
    return {
        "pid": int(proc.pid), "exit_code": int(rc), "timed_out": bool(timed_out),
        "start_epoch": start_epoch, "end_epoch": end_epoch, "elapsed_s": max(0.0, end_epoch - start_epoch),
        "nvidia_smi_status": sampler_summary["nvidia_smi_status"],
        "sampler_error": sampler_summary["sampler_error"],
        "peak_smi_mib": sampler_summary["peak_smi_mib"],
        "sampler_summary": sampler_summary,
        "nvidia_smi_note": "host nvidia-smi failure is nonfatal; see nvidia_smi_status/sampler_error and torch fallback peaks",
        "log": str(lp),
    }

def safe_checkpoint_dirname(spec: dict[str, Any]) -> str:
    return f"{spec['arm_slug']}_{int(spec['iteration'])}"


def prepare_runtime_env() -> None:
    """Keep caches/temp under the project disk and mirror Phase 3B dataset env vars."""
    os.environ["ACP_DATASET"] = str(DATASET)
    os.environ["HOME"] = str((ROOT / "tmp/home").resolve())
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    cache = str((ROOT / ".cache").resolve())
    if not str(os.environ.get("XDG_CACHE_HOME", "")).startswith(str(ROOT)):
        os.environ["XDG_CACHE_HOME"] = cache
    (ROOT / "tmp/home").mkdir(parents=True, exist_ok=True)


def install_lossless_metadata_cache(enabled: bool = True) -> dict[str, Any]:
    """Verified lossless metadata.yaml cache (raw SHA-256 lock + double-parse canonical equality)."""
    if not enabled:
        return {"enabled": False, "hits": 0, "misses": 0, "lossless_verified": False}
    import instinct_mj.terrains.trimesh.mesh_terrains as mesh_terrains

    if getattr(mesh_terrains, "_p3c_meta_cache_stats", None) is not None:
        return mesh_terrains._p3c_meta_cache_stats
    real_yaml = mesh_terrains.yaml
    cache: dict[tuple, Any] = {}
    stats: dict[str, Any] = {"enabled": True, "hits": 0, "misses": 0, "lossless_verified": False, "first_load": None, "metadata_sha256": DATASET_METADATA_SHA256}

    def _canon(obj: Any) -> str:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)

    class _YamlCacheProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(real_yaml, name)

        def safe_load(self, stream: Any) -> Any:
            name = getattr(stream, "name", None)
            if not (isinstance(name, str) and os.path.basename(name) == "metadata.yaml"):
                return real_yaml.safe_load(stream)
            path = os.path.abspath(name)
            st = os.stat(path)
            key = (path, int(st.st_size), int(st.st_mtime_ns))
            if key not in cache:
                raw = Path(path).read_bytes()
                raw_sha = sha256_bytes(raw)
                if raw_sha != DATASET_METADATA_SHA256:
                    raise RuntimeError(f"metadata.yaml sha256 {raw_sha} != locked {DATASET_METADATA_SHA256}")
                first = real_yaml.safe_load(io.BytesIO(raw))
                second = real_yaml.safe_load(raw)
                c1, c2 = sha256_bytes(_canon(first).encode("utf-8")), sha256_bytes(_canon(second).encode("utf-8"))
                if c1 != c2 or c1 != DATASET_METADATA_CANONICAL_SHA256:
                    raise RuntimeError(f"metadata.yaml double parse mismatch: {c1} / {c2}")
                cache[key] = first
                stats["misses"] += 1
                stats["lossless_verified"] = True
                stats["first_load"] = {"path": path, "size_bytes": len(raw), "raw_sha256": raw_sha, "canonical_sha256": c1}
                return copy.deepcopy(first)
            stats["hits"] += 1
            return copy.deepcopy(cache[key])

    mesh_terrains.yaml = _YamlCacheProxy()
    mesh_terrains._p3c_meta_cache_stats = stats
    return stats


def install_train8_clip_lock() -> None:
    """Runtime-only (no disk edit): uniform Train-8 clip weights + active-bin-only ReturnBins."""
    from instinct_mj.motion_reference.motion_files.terrain_motion import TerrainMotion
    from instinct_mj.tasks.acp.mdp.reset_bins import ReturnBins

    if getattr(TerrainMotion, "_p3c_train8_patched", False) and getattr(ReturnBins, "_p3c_train8_patched", False):
        return
    train_idx = torch.tensor(TRAIN8, dtype=torch.long)
    train_set = set(TRAIN8)

    if not getattr(TerrainMotion, "_p3c_train8_patched", False):
        orig_refresh = TerrainMotion._refresh_motion_file_list

        def _refresh_train8(self):
            orig_refresh(self)
            w = torch.zeros_like(self._motion_weights)
            idx = train_idx.to(w.device)
            w[idx] = 1.0 / len(TRAIN8)
            self._motion_weights = w

        TerrainMotion._refresh_motion_file_list = _refresh_train8
        TerrainMotion._p3c_train8_patched = True

    if not getattr(ReturnBins, "_p3c_train8_patched", False):
        orig_init = ReturnBins.__init__
        orig_set = ReturnBins.set_start_phase

        def __init__(self, *a, **k):
            orig_init(self, *a, **k)
            self._p3c_active = torch.isin(self.bin_clip.long(), train_idx.to(self.device))
            self._p3c_active_idx = self._p3c_active.nonzero(as_tuple=False).squeeze(-1)
            self._p3c_recompute()

        def _mix(self, focus):
            a = self._p3c_active
            n = int(a.sum().item())
            e = self.effort[a]
            total = e.sum()
            keep_w = (e / total.clamp(min=1e-300)).float() if bool(total > 0) else torch.full_like(focus, 1.0 / max(n, 1))
            p = torch.zeros_like(self.bin_p)
            p[a] = self.explore / n + (1.0 - self.explore - self.keep) * focus + self.keep * keep_w
            return p

        def _recompute(self):
            a = self._p3c_active
            focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, dim=0)
            self.bin_p = self._p3c_mix(focus)
            return self.bin_p

        def _distribution(self):
            a = self._p3c_active
            focus = torch.softmax(-self.steepness * self.value[a] / self.max_return, dim=0)
            self.effort[a] += focus.double().square()
            self.bin_p = self._p3c_mix(focus)

        def _returns(self, gamma):
            active = self._p3c_active
            next_value = torch.where(self._terminated, 0.0, torch.where(self._clip_end, self.value[active].mean(), self.value[self._next_bins]))
            dones = self._dones()
            returns = torch.empty_like(self._rewards)
            next_return = next_value[:, -1]
            for t in reversed(range(self.horizon)):
                next_return = torch.where(dones[:, t], next_value[:, t], next_return)
                returns[:, t] = self._rewards[:, t] + gamma * next_return
                next_return = returns[:, t]
            return returns

        def update_probabilities(self):
            if float(self.bin_p[~self._p3c_active].abs().sum().item()) != 0.0:
                raise RuntimeError("active-bin lock violated: non-zero bin_p outside Train-8 bins")
            w = torch.zeros(self.num_clips, dtype=self.motion_buffer._motion_weights.dtype, device=self.device)
            idx = self._p3c_active_idx
            w.index_add_(0, self.bin_clip[idx], self.bin_p[idx].to(w.dtype))
            self.motion_buffer._motion_weights.copy_(w)
            w_cpu = w.detach().cpu()
            train_sum = float(w_cpu[train_idx].sum().item())
            outside_sum = float(w_cpu[~torch.isin(torch.arange(self.num_clips), train_idx)].abs().sum().item())
            if outside_sum != 0.0 or abs(train_sum - 1.0) > 1e-5:
                raise RuntimeError(f"motion weights lock violated: train_sum={train_sum} outside_sum={outside_sum}")

        def set_start_phase(self, env_ids):
            orig_set(self, env_ids)
            if len(env_ids) == 0:
                return
            bins = self.start_bin[env_ids]
            if not bool(self._p3c_active[bins].all().item()):
                raise RuntimeError("ReturnBins drew a start bin outside the 31 active Train-8 bins")

        ReturnBins.__init__ = __init__
        ReturnBins._p3c_mix = _mix
        ReturnBins._p3c_recompute = _recompute
        ReturnBins._distribution = _distribution
        ReturnBins._returns = _returns
        ReturnBins.update_probabilities = update_probabilities
        ReturnBins.set_start_phase = set_start_phase
        ReturnBins._p3c_train8_patched = True


def setup_training_with_resume_lock(runner: Any, *, context: str = "") -> dict[str, Any]:
    """Call runner.setup_training() with a narrowly scoped sidecar-resume active-bin fix.

    The upstream _load_sidecar restores per-bin value/count/effort (runner.py:1811-1830) and then
    publishes an all-bin probability vector before runner.py:491's first reset.  Here, only during
    that _load_sidecar call, the instance publication hook recomputes the active-only vector via
    the patched ReturnBins._p3c_recompute() from restored value & effort, then lets the strict
    guarded update_probabilities copy weights.  Normal publication stays strict; the hook is
    restored in finally and asserted to have run before setup_training reaches runner.py:491.
    """
    if runner is None:
        raise ValueError(f"[{context}] runner is None")
    state: dict[str, Any] = {"resume_publish_intercepted": 0}
    had_inst_load = "_load_sidecar" in getattr(runner, "__dict__", {})
    prev_inst_load = runner.__dict__.get("_load_sidecar") if hasattr(runner, "__dict__") else None
    orig_load_sidecar = runner._load_sidecar

    def hooked_load_sidecar(path: str):
        bins = getattr(runner, "reset_bins", None)
        if bins is None or not hasattr(bins, "_p3c_recompute") or not hasattr(bins, "_p3c_active"):
            raise RuntimeError(f"[{context}] sidecar resume hook requires the patched ReturnBins (_p3c_recompute missing)")
        had_inst_pub = "update_probabilities" in getattr(bins, "__dict__", {})
        prev_inst_pub = bins.__dict__.get("update_probabilities") if hasattr(bins, "__dict__") else None
        orig_publish = bins.update_probabilities
        hook_state = {"called": 0}

        def _resume_publish():
            if hook_state["called"] != 0:
                raise RuntimeError(f"[{context}] sidecar resume publication hook called more than once")
            effort_before = bins.effort.detach().clone()
            count_before = bins.count.detach().clone()
            value_before = bins.value.detach().clone()
            bins._p3c_recompute()
            if not bool(torch.equal(bins.effort.detach(), effort_before)):
                raise RuntimeError(f"[{context}] resume hook: _p3c_recompute mutated effort")
            if not bool(torch.equal(bins.count.detach(), count_before)):
                raise RuntimeError(f"[{context}] resume hook: _p3c_recompute mutated count")
            if not bool(torch.equal(bins.value.detach(), value_before)):
                raise RuntimeError(f"[{context}] resume hook: _p3c_recompute mutated value")
            outside = float(bins.bin_p[~bins._p3c_active].abs().sum().item())
            if outside != 0.0:
                raise RuntimeError(f"[{context}] resume hook: recomputed bin_p has outside mass {outside}")
            hook_state["called"] += 1
            state["resume_publish_intercepted"] += 1
            state["active_bin_count"] = int(bins._p3c_active.sum().item())
            state["bin_p_outside_abs_sum"] = outside
            state["bin_p_active_sum"] = float(bins.bin_p[bins._p3c_active].sum().item())
            state["effort_before_publish"] = effort_before
            state["count_before_publish"] = count_before
            state["value_before_publish"] = value_before
            return orig_publish()

        bins.update_probabilities = _resume_publish
        try:
            out = orig_load_sidecar(path)
        finally:
            if had_inst_pub:
                bins.update_probabilities = prev_inst_pub
            else:
                try:
                    delattr(bins, "update_probabilities")
                except AttributeError:
                    pass
            state["hook_restored_after_sidecar"] = "update_probabilities" not in getattr(bins, "__dict__", {}) if not had_inst_pub else True
        if hook_state["called"] != 1:
            raise RuntimeError(f"[{context}] sidecar resume publication hook did not run during _load_sidecar (called={hook_state['called']})")
        # Assertion above/below completes before runner.py:491's first reset publication is reached.
        state["hook_ran_before_runner_line_491"] = True
        return out

    runner._load_sidecar = hooked_load_sidecar
    try:
        runner.setup_training()
    finally:
        if had_inst_load:
            runner._load_sidecar = prev_inst_load
        else:
            try:
                delattr(runner, "_load_sidecar")
            except AttributeError:
                pass
    if state.get("resume_publish_intercepted") != 1 or not state.get("hook_ran_before_runner_line_491"):
        raise RuntimeError(f"[{context}] sidecar resume hook did not complete before setup_training returned: {state}")
    bins = getattr(runner, "reset_bins", None)
    if bins is None:
        raise RuntimeError(f"[{context}] reset_bins missing after setup_training")
    if not bool(torch.equal(bins.effort.detach(), state["effort_before_publish"])):
        raise RuntimeError(f"[{context}] restored effort mutated after sidecar resume")
    if not bool(torch.equal(bins.count.detach(), state["count_before_publish"])):
        raise RuntimeError(f"[{context}] restored count mutated after sidecar resume")
    if float(bins.bin_p[~bins._p3c_active].abs().sum().item()) != 0.0:
        raise RuntimeError(f"[{context}] non-zero probability mass outside active bins after setup_training")
    weights_info = verify_motion_weights_train8(bins.motion_buffer)
    effort = bins.effort.detach().double()
    return {
        "context": context,
        "resume_publish_intercepted": 1,
        "hook_ran_before_runner_line_491": True,
        "hook_restored_after_sidecar": bool(state.get("hook_restored_after_sidecar", False)),
        "active_bin_count": int(state["active_bin_count"]),
        "bin_p_outside_abs_sum": float(state["bin_p_outside_abs_sum"]),
        "bin_p_active_sum": float(state["bin_p_active_sum"]),
        "effort_unchanged_by_recompute": True,
        "count_unchanged_by_recompute": True,
        "value_unchanged_by_recompute": True,
        "final_effort_unchanged": True,
        "final_count_unchanged": True,
        "restored_effort_sum": float(effort.sum().item()),
        "restored_effort_nonzero_count": int((effort != 0).sum().item()),
        "restored_effort_std": float(effort.std(unbiased=False).item()) if effort.numel() else 0.0,
        "restored_effort_nonuniform": bool(effort.numel() and float(effort.std(unbiased=False).item()) > 0.0),
        "restored_count_sum": float(bins.count.detach().double().sum().item()),
        "restored_value_sum": float(bins.value.detach().double().sum().item()),
        "motion_weights_after_setup": weights_info,
    }


def _compare_tensors_exact(live: Any, disk: Any, name: str, errors: list[str]) -> dict[str, Any]:
    if not torch.is_tensor(live):
        errors.append(f"{name}: live is not a tensor")
        return {"ok": False, "reason": "live_not_tensor"}
    if not torch.is_tensor(disk):
        errors.append(f"{name}: disk is not a tensor")
        return {"ok": False, "reason": "disk_not_tensor"}
    ls, ds = tuple(live.shape), tuple(disk.shape)
    if ls != ds:
        errors.append(f"{name}: shape {ls} != disk {ds}")
        return {"ok": False, "shape_live": list(ls), "shape_disk": list(ds)}
    if live.dtype != disk.dtype:
        errors.append(f"{name}: dtype {live.dtype} != disk {disk.dtype}")
        return {"ok": False, "dtype_live": str(live.dtype), "dtype_disk": str(disk.dtype)}
    a, b = live.detach().cpu(), disk.detach().cpu()
    if torch.equal(a, b):
        return {"ok": True, "shape": list(ls), "dtype": str(live.dtype), "max_abs_diff": 0.0, "bitwise_equal": True}
    try:
        diff = float((a.double() - b.double()).abs().max().item())
    except Exception:  # noqa: BLE001
        diff = float("inf")
    errors.append(f"{name}: live != disk (max_abs_diff={diff:.3e})")
    return {"ok": False, "shape": list(ls), "dtype": str(live.dtype), "max_abs_diff": diff, "bitwise_equal": False}


def compare_state_dicts(live_sd: dict[str, Any], disk_sd: dict[str, Any], label: str, errors: list[str]) -> dict[str, Any]:
    live_keys = sorted(live_sd.keys())
    disk_keys = sorted(disk_sd.keys())
    missing_live = [k for k in disk_keys if k not in live_sd]
    extra_live = [k for k in live_keys if k not in disk_sd]
    if missing_live:
        errors.append(f"{label}: missing live keys {missing_live[:8]}")
    if extra_live:
        errors.append(f"{label}: extra live keys {extra_live[:8]}")
    max_diff = 0.0
    diff_keys: list[str] = []
    ok = True
    n = 0
    for k in sorted(set(live_keys) & set(disk_keys)):
        rep = _compare_tensors_exact(live_sd[k], disk_sd[k], f"{label}.{k}", errors)
        n += 1
        if not rep["ok"]:
            ok = False
            diff_keys.append(k)
            max_diff = max(max_diff, float(rep.get("max_abs_diff", float("inf"))))
    live_tensors = {k: live_sd[k] for k in live_keys if torch.is_tensor(live_sd[k])}
    disk_tensors = {k: disk_sd[k] for k in disk_keys if torch.is_tensor(disk_sd[k])}
    dig_live = tensor_bundle_digest(live_tensors)
    dig_disk = tensor_bundle_digest(disk_tensors)
    exact = bool(ok and not missing_live and not extra_live and dig_live == dig_disk)
    if not exact and dig_live != dig_disk and ok:
        errors.append(f"{label}: tensor bundle digest differs")
    return {
        "ok": exact, "n_tensors": int(n), "max_abs_diff": float(max_diff), "diff_keys": diff_keys[:20],
        "missing_in_live": missing_live[:20], "extra_in_live": extra_live[:20],
        "live_digest": dig_live, "disk_digest": dig_disk, "digest_equal": bool(dig_live == dig_disk),
    }


def _normalize_opt_setting(v: Any) -> tuple[Any, Any]:
    """Normalize an optimizer group setting for exact comparison (tuples/lists uniformly)."""
    if torch.is_tensor(v):
        if v.numel() == 1:
            val = float(v.detach().item())
            return ("float", val), val
        dig = tensor_bundle_digest({"t": v})
        return ("tensor", dig, tuple(v.shape), str(v.dtype)), {"tensor_digest": dig, "shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, bool):
        return ("bool", v), v
    if isinstance(v, int):
        return ("int", v), v
    if isinstance(v, float):
        return ("float", v), v
    if isinstance(v, str):
        return ("str", v), v
    if v is None:
        return ("none", None), None
    if isinstance(v, (tuple, list)):
        children = [_normalize_opt_setting(x) for x in v]
        return ("seq", tuple(c[0] for c in children)), [c[1] for c in children]
    if isinstance(v, dict):
        items = sorted((str(k), _normalize_opt_setting(vv)) for k, vv in v.items())
        return ("dict", tuple((k, c[0]) for k, c in items)), {k: c[1] for k, c in items}
    return (f"repr:{type(v).__name__}", repr(v)), repr(v)


def _setting_max_abs_diff(ca: Any, cb: Any) -> float:
    if ca == cb:
        return 0.0
    if isinstance(ca, tuple) and isinstance(cb, tuple) and len(ca) == 2 and len(cb) == 2 and isinstance(ca[0], str) and isinstance(cb[0], str):
        tag_a, val_a = ca
        tag_b, val_b = cb
        if tag_a in ("float", "int") and tag_b in ("float", "int"):
            return abs(float(val_a) - float(val_b))
        if tag_a == "seq" and tag_b == "seq" and isinstance(val_a, tuple) and isinstance(val_b, tuple) and len(val_a) == len(val_b):
            return max([0.0] + [_setting_max_abs_diff(x, y) for x, y in zip(val_a, val_b)])
        if tag_a == "dict" and tag_b == "dict" and isinstance(val_a, tuple) and isinstance(val_b, tuple) and len(val_a) == len(val_b):
            diffs = [0.0]
            for (ka, xa), (kb, xb) in zip(val_a, val_b):
                if ka != kb:
                    return float("inf")
                diffs.append(_setting_max_abs_diff(xa, xb))
            return max(diffs)
    return float("inf")


def _verify_optimizer_group(live_opt: Any, side_opt: dict[str, Any], label: str, errors: list[str]) -> dict[str, Any]:
    """Compare one live optimizer (Adam or Muon) against its saved disk state & all non-parameter group settings.

    Every failure (missing optimizer, missing state slot/key, changed group setting, tensor mismatch)
    populates ``errors``, sets ``state.ok``/nested ``ok`` flags to False, and sets this report's ``ok``
    to False so parent callers and the top-level verification fail closed.
    """
    local_errors: list[str] = []
    empty_state = {"ok": False, "n_entries": 0, "n_param_slots": 0, "max_abs_diff": 0.0, "diff_keys": [], "missing_state": [], "tensor_keys": []}
    if live_opt is None:
        local_errors.append(f"{label}: missing live optimizer")
        errors.extend(local_errors)
        return {"ok": False, "error": "missing_live_optimizer", "errors": local_errors[:30], "param_slots": 0, "group_settings": {}, "scalars": {}, "state": dict(empty_state)}
    if not isinstance(side_opt, dict) or not isinstance(side_opt.get("param_groups"), list) or not side_opt.get("param_groups"):
        local_errors.append(f"{label}: missing disk optimizer param_groups")
        errors.extend(local_errors)
        return {"ok": False, "error": "missing_disk_optimizer", "errors": local_errors[:30], "param_slots": 0, "group_settings": {}, "scalars": {}, "state": dict(empty_state)}
    live_groups = list(getattr(live_opt, "param_groups", []) or [])
    side_groups = list(side_opt.get("param_groups", []))
    if len(live_groups) != len(side_groups):
        local_errors.append(f"{label}: group count live={len(live_groups)} disk={len(side_groups)}")
    group_settings: dict[str, Any] = {}
    for gi, (lg, sg) in enumerate(zip(live_groups, side_groups)):
        if not isinstance(lg, dict) or not isinstance(sg, dict):
            local_errors.append(f"{label}: group{gi} not a dict (live={type(lg).__name__}, disk={type(sg).__name__})")
            continue
        all_keys = sorted((set(sg.keys()) | set(lg.keys())) - {"params"})
        for key in all_keys:
            if key not in sg:
                local_errors.append(f"{label}.group{gi}.{key}: setting present in live but missing from disk sidecar")
                group_settings[f"group{gi}.{key}"] = {"live": _normalize_opt_setting(lg[key])[1], "disk": None, "equal": False, "max_abs_diff": float("inf")}
                continue
            if key not in lg:
                local_errors.append(f"{label}.group{gi}.{key}: setting missing in live optimizer group")
                group_settings[f"group{gi}.{key}"] = {"live": None, "disk": _normalize_opt_setting(sg[key])[1], "equal": False, "max_abs_diff": float("inf")}
                continue
            lc, lj = _normalize_opt_setting(lg[key])
            dc, dj = _normalize_opt_setting(sg[key])
            equal = bool(lc == dc)
            diff = 0.0 if equal else _setting_max_abs_diff(lc, dc)
            group_settings[f"group{gi}.{key}"] = {"live": lj, "disk": dj, "equal": equal, "max_abs_diff": float(diff)}
            if not equal:
                local_errors.append(f"{label}.group{gi}.{key}: live={lj!r} != disk={dj!r} (max_abs_diff={diff:.3e})")
    live_params = [p for g in live_groups for p in g.get("params", [])]
    side_ids = [pid for g in side_groups for pid in g.get("params", [])]
    live_state = getattr(live_opt, "state", None)
    side_state = side_opt.get("state", {}) if isinstance(side_opt, dict) else {}
    if not isinstance(live_state, dict) and not hasattr(live_state, "get"):
        local_errors.append(f"{label}: live optimizer state missing/not a mapping")
        live_state = {}
    if not isinstance(side_state, dict):
        local_errors.append(f"{label}: disk optimizer state missing/not a mapping")
        side_state = {}
    missing: list[str] = []
    diff_keys: list[str] = []
    maxd = 0.0
    nent = 0
    keys_seen: set[str] = set()
    if len(live_params) != len(side_ids):
        local_errors.append(f"{label}: param slot count live={len(live_params)} disk={len(side_ids)}")
    else:
        for i, (lp, sid) in enumerate(zip(live_params, side_ids)):
            st_live = live_state.get(lp) if hasattr(live_state, "get") else None
            st_side = side_state.get(sid) if sid in side_state else side_state.get(str(sid))
            if not isinstance(st_live, dict):
                missing.append(f"param{i}")
                continue
            if not isinstance(st_side, dict):
                missing.append(f"param{i}(disk)")
                continue
            for k in sorted(set(st_live) | set(st_side)):
                keys_seen.add(k)
                if k not in st_live:
                    missing.append(f"param{i}.{k}")
                    continue
                if k not in st_side:
                    missing.append(f"param{i}.{k}(disk)")
                    continue
                lv, sv = st_live[k], st_side[k]
                if torch.is_tensor(lv) or torch.is_tensor(sv):
                    nent += 1
                    rep = _compare_tensors_exact(lv, sv, f"{label}.state[{i}].{k}", local_errors)
                    if not rep["ok"]:
                        diff_keys.append(f"param{i}.{k}")
                        maxd = max(maxd, float(rep.get("max_abs_diff", float("inf"))))
                else:
                    lc, lj = _normalize_opt_setting(lv)
                    dc, dj = _normalize_opt_setting(sv)
                    if lc != dc:
                        diff_keys.append(f"param{i}.{k}")
                        local_errors.append(f"{label}.state[{i}].{k}: non-tensor value mismatch live={lj!r} disk={dj!r}")
    if missing:
        local_errors.extend(f"{label}: missing state {m}" for m in missing)
    state_result = {
        "ok": bool(len(live_params) == len(side_ids) and not missing and not diff_keys and not any(f"{label}.state[" in e for e in local_errors)),
        "n_entries": int(nent), "n_param_slots": len(live_params), "max_abs_diff": float(maxd),
        "diff_keys": diff_keys[:30], "missing_state": missing[:30], "tensor_keys": sorted(keys_seen),
    }
    errors.extend(local_errors)
    ok = bool(not local_errors and state_result["ok"] and len(live_groups) == len(side_groups) and len(live_groups) >= 1)
    return {
        "ok": ok, "param_slots": int(len(live_params)),
        "group_settings": group_settings, "scalars": group_settings,
        "state": state_result, "errors": local_errors[:30],
    }

def verify_loaded_state_against_disk(runner: Any, model_path: str, state_path: str, spec: dict[str, Any], *, tolerance: float = 0.0, raise_on_error: bool = True) -> dict[str, Any]:
    """P1.1 exact live-vs-locked-files verification immediately after setup_training()."""
    if float(tolerance) != 0.0:
        raise ValueError("verify_loaded_state_against_disk requires exact tolerance 0.0")
    md = torch.load(model_path, map_location="cpu", weights_only=True)
    ck = torch.load(state_path, map_location="cpu", weights_only=False)
    errors: list[str] = []
    reports: dict[str, Any] = {}
    disk_model = md.get("model_state_dict", {})
    reports["ac_state_dict"] = compare_state_dicts(runner.ac.state_dict(), disk_model, "ac", errors)
    reports["pol_norm"] = compare_state_dicts(runner.pol_norm.state_dict(), md.get("policy_normalizer_state_dict", {}), "pol_norm", errors)
    enc_prefix = "encoders._parallel_blocks.depth_image."
    disk_enc = {k[len(enc_prefix):]: v for k, v in disk_model.items() if k.startswith(enc_prefix)}
    reports["depth_enc"] = compare_state_dicts(runner.depth_enc.state_dict(), disk_enc, "depth_enc", errors)
    wm_live_sd = runner.wm.state_dict()
    reports["wm"] = compare_state_dicts(wm_live_sd, ck.get("wm", {}), "wm", errors)
    wm_required = ("in_norm.mean", "in_norm.var", "in_norm.count", "in_norm.floor", "out_norm.mean", "out_norm.var", "out_norm.count", "z_mean", "z_std", "dz_std")
    wm_missing = [k for k in wm_required if k not in wm_live_sd]
    if wm_missing:
        errors.append(f"wm missing required buffers: {wm_missing}")
    reports["wm_required_buffers"] = {"required": list(wm_required), "missing": wm_missing, "ok": not wm_missing}
    reports["latent_dec"] = compare_state_dicts(runner.latent_dec.state_dict(), ck.get("latent_dec", {}), "latent_dec", errors)
    expected_aux = float(spec["aux_height_weight"])
    if expected_aux > 0.0:
        if runner.height_head is None:
            errors.append("height_head missing live for D'")
            reports["height_head"] = {"ok": False}
        else:
            reports["height_head"] = compare_state_dicts(runner.height_head.state_dict(), ck.get("height_head", {}), "height_head", errors)
            if "height_head" not in ck:
                errors.append("height_head missing from disk sidecar for D'")
    else:
        if runner.height_head is not None:
            errors.append("height_head present live on B-D")
        if "height_head" in ck:
            errors.append("height_head present in disk sidecar on B-D")
        reports["height_head"] = None
    ow_disk = ck.get("opt_wm") if isinstance(ck.get("opt_wm"), dict) else {}
    opt_errors_before = len(errors)
    if not ow_disk:
        errors.append("disk sidecar missing opt_wm state")
    opt_wm_live = getattr(runner, "opt_wm", None)
    side_adam = ow_disk.get("adam") if isinstance(ow_disk.get("adam"), dict) else None
    side_muon = ow_disk.get("muon") if isinstance(ow_disk.get("muon"), dict) else None
    if opt_wm_live is None:
        errors.append("live runner.opt_wm missing")
        adam_rep = {"ok": False, "error": "missing_live_opt_wm"}
        muon_rep = {"ok": False, "error": "missing_live_opt_wm"}
    else:
        live_adam = getattr(opt_wm_live, "adam", None)
        live_muon = getattr(opt_wm_live, "muon", None)
        if side_adam is None or not side_adam.get("param_groups"):
            errors.append("disk sidecar missing opt_wm.adam optimizer")
            adam_rep = {"ok": False, "error": "missing_disk_adam"}
        elif live_adam is None:
            errors.append("live opt_wm.adam optimizer missing")
            adam_rep = {"ok": False, "error": "missing_live_adam"}
        else:
            adam_rep = _verify_optimizer_group(live_adam, side_adam, "opt_wm.adam", errors)
        if side_muon is None or not side_muon.get("param_groups"):
            errors.append("disk sidecar missing opt_wm.muon optimizer")
            muon_rep = {"ok": False, "error": "missing_disk_muon"}
        elif live_muon is None:
            errors.append("live opt_wm.muon optimizer missing")
            muon_rep = {"ok": False, "error": "missing_live_muon"}
        else:
            muon_rep = _verify_optimizer_group(live_muon, side_muon, "opt_wm.muon", errors)
    adam_ok = isinstance(adam_rep, dict) and adam_rep.get("ok") is True
    muon_ok = isinstance(muon_rep, dict) and muon_rep.get("ok") is True
    opt_ok = bool(adam_ok and muon_ok and len(errors) == opt_errors_before)
    if not opt_ok and len(errors) == opt_errors_before:
        errors.append("opt_wm verification failed: nested optimizer report not ok")
    opt_report = {"ok": opt_ok, "adam": adam_rep, "muon": muon_rep}
    xi_reports: dict[str, Any] = {}
    for name in ("xi_mean", "xi_scale"):
        ck_t = ck.get(name)
        live_t = getattr(runner.mdp, name, None)
        entry: dict[str, Any] = {
            "disk_dtype": str(ck_t.dtype) if torch.is_tensor(ck_t) else None,
            "disk_shape": list(ck_t.shape) if torch.is_tensor(ck_t) else None,
            "live_dtype": str(live_t.dtype) if torch.is_tensor(live_t) else None,
            "live_shape": list(live_t.shape) if torch.is_tensor(live_t) else None,
            "expected_dtype": "torch.float32", "expected_shape": [110],
        }
        valid_ck = isinstance(ck_t, torch.Tensor) and ck_t.dtype == torch.float32 and tuple(ck_t.shape) == (110,) and bool(torch.isfinite(ck_t).all().item())
        valid_live = isinstance(live_t, torch.Tensor) and live_t.dtype == torch.float32 and tuple(live_t.shape) == (110,) and bool(torch.isfinite(live_t).all().item())
        if name == "xi_scale" and valid_ck:
            valid_ck = bool((ck_t > 0).all().item())
        if name == "xi_scale" and valid_live:
            valid_live = bool((live_t > 0).all().item())
        if not valid_ck:
            errors.append(f"{name}: invalid disk tensor (dtype/shape/values)")
        if not valid_live:
            errors.append(f"{name}: invalid live tensor (dtype/shape/values)")
        equal_before = False
        maxdiff_before: float | None = None
        reassigned = False
        equal_after = False
        maxdiff_after: float | None = None
        if valid_ck and valid_live:
            a, b = live_t.detach().cpu(), ck_t.detach().cpu()
            equal_before = bool(torch.equal(a, b))
            maxdiff_before = 0.0 if equal_before else float((a.double() - b.double()).abs().max().item())
            if not equal_before:
                setattr(runner.mdp, name, ck_t.detach().to(device=live_t.device, dtype=torch.float32).clone())
                reassigned = True
            live_after = getattr(runner.mdp, name)
            equal_after = bool(torch.equal(live_after.detach().cpu(), ck_t.detach().cpu()))
            maxdiff_after = 0.0 if equal_after else float((live_after.detach().double().cpu() - ck_t.detach().double().cpu()).abs().max().item())
            if not equal_after:
                errors.append(f"{name}: exact sidecar assignment failed")
        entry.update({
            "equal_before": bool(equal_before), "max_abs_diff_before": maxdiff_before,
            "reassigned_from_sidecar": bool(reassigned), "equal_after": bool(equal_after),
            "max_abs_diff_after": maxdiff_after,
        })
        xi_reports[name] = entry
    def _nested_ok(node: Any) -> bool:
        if isinstance(node, dict):
            if "ok" in node and node.get("ok") is not True:
                return False
            return all(_nested_ok(v) for v in node.values())
        if isinstance(node, list):
            return all(_nested_ok(v) for v in node)
        return True
    all_reports = dict(reports)
    all_reports["opt_wm"] = opt_report
    all_reports["xi_reports"] = xi_reports
    nested_ok = bool(_nested_ok(all_reports))
    top_ok = bool(not errors and nested_ok)
    if not top_ok and not errors:
        errors.append("verification failed: nested report ok != true")
    def _collect_stats(rep: Any, acc: dict[str, Any]) -> None:
        if isinstance(rep, dict):
            if "max_abs_diff" in rep and isinstance(rep["max_abs_diff"], (int, float)):
                acc["max_abs_diff"] = max(acc["max_abs_diff"], float(rep["max_abs_diff"]))
            if "n_tensors" in rep and isinstance(rep["n_tensors"], int):
                acc["n_tensors"] += rep["n_tensors"]
            for v in rep.values():
                if isinstance(v, dict):
                    _collect_stats(v, acc)
    acc = {"max_abs_diff": 0.0, "n_tensors": 0}
    _collect_stats(all_reports, acc)
    report = {
        "ok": top_ok, "tolerance": 0.0, "exact_tolerance_0": True, "checkpoint_key": spec["key"],
        "model_path": model_path, "state_path": state_path,
        "ac_state_dict": reports["ac_state_dict"], "pol_norm": reports["pol_norm"], "depth_enc": reports["depth_enc"],
        "wm": reports["wm"], "wm_required_buffers": reports["wm_required_buffers"], "latent_dec": reports["latent_dec"], "height_head": reports["height_head"],
        "opt_wm": opt_report, "xi": xi_reports,
        "errors": errors[:30], "errors_count": len(errors),
        "summary": {"max_abs_diff": float(acc["max_abs_diff"]), "n_tensor_comparisons": int(acc["n_tensors"]),
                    "all_exact_equal": top_ok, "xi_mean_reassigned": bool(xi_reports["xi_mean"]["reassigned_from_sidecar"]),
                    "xi_scale_reassigned": bool(xi_reports["xi_scale"]["reassigned_from_sidecar"]),
                    "xi_equal_after": bool(xi_reports["xi_mean"]["equal_after"] and xi_reports["xi_scale"]["equal_after"])},
    }
    if not top_ok and raise_on_error:
        raise RuntimeError(f"loaded live state does not exactly match locked disk files for {spec['key']}: " + "; ".join(errors[:15]) + (f" ... ({len(errors)} errors total)" if len(errors) > 15 else ""))
    return report


def snapshot_tensors_of(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    """All tensor entries of a snapshot batch dict (sorted deterministic digest input)."""
    return {k: v for k, v in batch.items() if torch.is_tensor(v)}


def inspect_checkpoint_files(model_path: str, state_path: str, *, expected_iter: int, expected_seed: int, expected_aux: float) -> dict[str, Any]:
    """Read-only CPU inspection of a frozen model + sidecar pair (structure/step/aux contract)."""
    md = torch.load(model_path, map_location="cpu", weights_only=True)
    sd = torch.load(state_path, map_location="cpu", weights_only=False)
    m_state = md.get("model_state_dict", {})
    enc_keys = sorted(k for k in m_state if k.startswith("encoders._parallel_blocks.depth_image."))
    actor_w = m_state.get("actor.0.weight")
    ck_cfg = sd.get("cfg") if isinstance(sd.get("cfg"), dict) else {}
    raw_aux = ck_cfg.get("aux_height_weight", 0.0)
    saved_aux = float(raw_aux) if raw_aux is not None else 0.0
    has_head = "height_head" in sd
    ow = sd.get("opt_wm") or {}
    adam = ow.get("adam") or {}
    muon = ow.get("muon")
    adam_state = adam.get("state") or {}
    steps = sorted({float(v["step"].item()) for v in adam_state.values() if isinstance(v, dict) and "step" in v})
    muon_entries = len((muon or {}).get("state") or {}) if muon else 0
    errs = []
    if int(md.get("iter", -1)) != int(expected_iter):
        errs.append(f"model iter {md.get('iter')} != {expected_iter}")
    if actor_w is None or tuple(actor_w.shape) != (512, 469):
        errs.append(f"actor.0.weight shape {None if actor_w is None else tuple(actor_w.shape)} != (512, 469)")
    if len(enc_keys) != 8:
        errs.append(f"depth_enc encoder keys count {len(enc_keys)} != 8")
    if int(sd.get("iteration", -1)) != int(expected_iter):
        errs.append(f"sidecar iteration {sd.get('iteration')} != {expected_iter}")
    if "seed" in ck_cfg and int(ck_cfg["seed"]) != int(expected_seed):
        errs.append(f"sidecar cfg seed {ck_cfg.get('seed')} != {expected_seed}")
    if abs(saved_aux - float(expected_aux)) > 1e-12:
        errs.append(f"sidecar aux_height_weight {saved_aux} != {float(expected_aux)}")
    if float(expected_aux) > 0.0:
        if not has_head:
            errs.append("sidecar missing height_head for D'")
        else:
            hh = sd["height_head"]
            n = sum(int(v.numel()) for v in hh.values() if torch.is_tensor(v))
            if n != 16447:
                errs.append(f"height_head params {n} != 16447")
    elif has_head:
        errs.append("B-D sidecar unexpectedly contains height_head")
    exp_adam_n = 32 if float(expected_aux) > 0.0 else 28
    n_adam_params = len(adam.get("param_groups", [{}])[0].get("params", [])) if adam else -1
    if n_adam_params != exp_adam_n:
        errs.append(f"opt_wm.adam param count {n_adam_params} != {exp_adam_n}")
    if len(adam_state) != exp_adam_n:
        errs.append(f"opt_wm.adam state entries {len(adam_state)} != {exp_adam_n}")
    if len(steps) != 1 or abs(steps[0] - int(expected_iter) * 10.0) > 1e-6:
        errs.append(f"opt_wm.adam steps {steps} != [{int(expected_iter) * 10.0}]")
    if muon_entries != 2:
        errs.append(f"opt_wm.muon state entries {muon_entries} != 2")
    xi_mean = sd.get("xi_mean")
    xi_scale = sd.get("xi_scale")
    if not (isinstance(xi_mean, torch.Tensor) and isinstance(xi_scale, torch.Tensor) and xi_mean.numel() == 110 and xi_scale.numel() == 110 and bool(torch.isfinite(xi_mean).all().item()) and bool(torch.isfinite(xi_scale).all().item()) and bool((xi_scale > 0).all().item())):
        errs.append("sidecar xi_mean/xi_scale invalid or non-positive")
    if errs:
        raise RuntimeError(f"checkpoint contract failed for {model_path}: " + "; ".join(errs))
    return {
        "ok": True,
        "model_iter": int(md.get("iter")),
        "sidecar_iteration": int(sd.get("iteration")),
        "sidecar_cfg_seed": ck_cfg.get("seed"),
        "sidecar_aux_height_weight": saved_aux,
        "height_head_present": bool(has_head),
        "height_head_numel": int(sum(int(v.numel()) for v in sd.get("height_head", {}).values() if torch.is_tensor(v))) if has_head else 0,
        "actor_in_features": int(actor_w.shape[1]),
        "actor_hidden_width": int(actor_w.shape[0]),
        "enc_keys": enc_keys,
        "opt_wm_adam_params": n_adam_params,
        "opt_wm_adam_step": steps[0],
        "opt_wm_muon_entries": muon_entries,
        "xi_mean_shape": list(sd["xi_mean"].shape),
        "xi_scale_shape": list(sd["xi_scale"].shape),
        "wm_z_mean_shape": list(sd["wm"]["z_mean"].shape),
    }


def verify_motion_weights_train8(motion_buffer: Any) -> dict[str, Any]:
    w = motion_buffer._motion_weights.detach().float().cpu()
    idx = torch.tensor(TRAIN8, dtype=torch.long)
    mask = torch.isin(torch.arange(w.numel()), idx)
    train_sum = float(w[idx].sum().item())
    outside_sum = float(w[~mask].abs().sum().item())
    ok = abs(train_sum - 1.0) <= 1e-5 and outside_sum == 0.0 and bool((w[idx] > 0).all().item())
    if not ok:
        raise RuntimeError(f"motion weights not Train-8-only: train_sum={train_sum} outside_sum={outside_sum} train={w[idx].tolist()}")
    return {"train_sum": train_sum, "outside_sum": outside_sum, "train_weights": [float(x) for x in w[idx].tolist()]}


REQUIRED_SNAPSHOT_TENSOR_KEYS = (
    "s", "s1", "a", "a_prev", "xi_dyn", "xi_raw", "contact", "mask", "aux_height_tgt",
    "depth0", "depth1", "recon_in", "recon_tgt",
    "window_env", "window_age0", "window_f_start", "window_clip_id", "window_terrain_id",
    "window_episode_uid", "window_ep_step", "window_done_last_step",
    "clip_id", "terrain_id", "env_id", "ep_step", "episode_uid", "depth_delay", "done_at_s1",
    "sample_window_idx", "sample_step",
)

EXPECTED_SNAPSHOT_SHAPES = {
    "s": (1024, 8, 59), "s1": (1024, 8, 59), "a": (1024, 8, 23), "a_prev": (1024, 8, 23),
    "xi_dyn": (1024, 8, 24), "xi_raw": (1024, 110), "contact": (1024, 8, 9), "mask": (1024, 8),
    "aux_height_tgt": (512, 63),
    "depth0": (1024, 8, 20, 30), "depth1": (512, 8, 8, 20, 30), "recon_in": (512, 8, 20, 30), "recon_tgt": (512, 8, 20, 30),
    "window_env": (1024,), "window_age0": (1024,), "window_f_start": (1024,), "window_clip_id": (1024,),
    "window_terrain_id": (1024,), "window_episode_uid": (1024,), "window_ep_step": (1024,), "window_done_last_step": (1024,),
    "clip_id": (512,), "terrain_id": (512,), "env_id": (512,), "ep_step": (512,), "episode_uid": (512,),
    "depth_delay": (512,), "done_at_s1": (512,), "sample_window_idx": (512,), "sample_step": (512,),
}


def validate_snapshot_batch_schema(batch: dict[str, Any]) -> dict[str, Any]:
    """Check all required snapshot tensors, exact shapes and recon-to-window index alignment."""
    errors: list[str] = []
    for k in REQUIRED_SNAPSHOT_TENSOR_KEYS:
        if k not in batch or not torch.is_tensor(batch[k]):
            errors.append(f"missing/non-tensor key {k}")
        elif tuple(batch[k].shape) != EXPECTED_SNAPSHOT_SHAPES[k]:
            errors.append(f"shape {k}={tuple(batch[k].shape)} != {EXPECTED_SNAPSHOT_SHAPES[k]}")
    if not errors:
        br = 512
        idx = torch.arange(br, dtype=torch.long)
        sw = batch["sample_window_idx"].detach().cpu().long()
        ss = batch["sample_step"].detach().cpu().long()
        if not torch.equal(sw, idx // WM_WINDOW):
            errors.append("sample_window_idx != arange(512)//8")
        if not torch.equal(ss, idx % WM_WINDOW):
            errors.append("sample_step != arange(512)%8")
        if bool((sw < 0).any().item()) or bool((sw >= 64).any().item()):
            errors.append("sample_window_idx outside 0..63")
        else:
            for rk, wk in (("clip_id", "window_clip_id"), ("terrain_id", "window_terrain_id"), ("episode_uid", "window_episode_uid"), ("env_id", "window_env")):
                a = batch[rk].detach().cpu().long()
                b = batch[wk].detach().cpu().long()[sw]
                if not torch.equal(a, b):
                    errors.append(f"{rk} != {wk}[sample_window_idx]")
        for dk in ("depth0", "depth1", "recon_in", "recon_tgt"):
            if batch[dk].dtype != torch.uint8:
                errors.append(f"{dk} dtype {batch[dk].dtype} != uint8")
    if errors:
        raise RuntimeError("snapshot batch schema validation failed: " + "; ".join(errors[:20]))
    return {"ok": True, "n_keys": len(REQUIRED_SNAPSHOT_TENSOR_KEYS), "keys": list(REQUIRED_SNAPSHOT_TENSOR_KEYS),
            "sample_index_alignment": True, "recon_to_window_metadata_alignment": True}


def episode_hash_key(pool_name: str, episode_uid: int) -> str:
    return hashlib.sha256(f"{pool_name}:{int(episode_uid)}".encode("utf-8")).hexdigest()


def _coverage_failure_message(pool_name: str, report: dict[str, Any]) -> str:
    return (
        f"insufficient probe coverage for {pool_name}: failures={report.get('failures')}; "
        f"dedup_unique_transitions={report.get('dedup_unique_transitions')}, "
        f"per_clip_unique_episodes={report.get('unique_episodes_per_clip')}, "
        f"fit_unique_episodes_total={report.get('fit_unique_episodes_total')}, "
        f"heldout_unique_episodes_total={report.get('heldout_unique_episodes_total')}"
    )


def audit_probe_coverage_arrays(
    pool_name: str, episode_uid: Any, ep_step: Any, clip_id: Any, terrain_id: Any, env_id: Any, *,
    raise_on_fail: bool = True, min_unique_episodes_per_clip: int = 2, min_pool_fit_episodes: int = 5,
) -> dict[str, Any]:
    """P1.3 dedup (pool_name, episode_uid, ep_step) + per-clip/fit coverage verification for recon samples."""
    cols = {}
    for name, arr in (("episode_uid", episode_uid), ("ep_step", ep_step), ("clip_id", clip_id), ("terrain_id", terrain_id), ("env_id", env_id)):
        cols[name] = torch.as_tensor(arr, dtype=torch.long).reshape(-1).cpu()
    n_rows = int(cols["episode_uid"].numel())
    for name, t in cols.items():
        if int(t.numel()) != n_rows:
            raise RuntimeError(f"coverage arrays length mismatch for {name}: {t.numel()} != {n_rows}")
    clip_vals = sorted(set(int(x) for x in cols["clip_id"].tolist()))
    assert_train8_only(clip_vals, context=f"{pool_name}: probe coverage clip_id")
    seen: dict[tuple[int, int], tuple[int, int, int]] = {}
    duplicate_rows = 0
    inconsistent_dups: list[str] = []
    for i in range(n_rows):
        uid = int(cols["episode_uid"][i].item())
        step = int(cols["ep_step"][i].item())
        clip = int(cols["clip_id"][i].item())
        ter = int(cols["terrain_id"][i].item())
        env = int(cols["env_id"][i].item())
        key = (uid, step)
        val = (clip, ter, env)
        if key in seen:
            if seen[key] != val:
                inconsistent_dups.append(f"({uid},{step}): {seen[key]} vs {val}")
            duplicate_rows += 1
        else:
            seen[key] = val
    if inconsistent_dups:
        raise RuntimeError(f"inconsistent duplicate recon rows in {pool_name}: {inconsistent_dups[:5]}")
    clip_eps: dict[str, set[int]] = {str(c): set() for c in TRAIN8}
    clip_samples: dict[str, int] = {str(c): 0 for c in TRAIN8}
    uid_to_clip: dict[int, int] = {}
    uid_sample_count: dict[int, int] = {}
    for (uid, step), (clip, ter, env) in seen.items():
        ckey = str(clip)
        if ckey not in clip_eps:
            raise RuntimeError(f"clip {clip} outside Train-8 in {pool_name}")
        if uid in uid_to_clip and uid_to_clip[uid] != clip:
            raise RuntimeError(f"episode_uid {uid} assigned to multiple clips in {pool_name}: {uid_to_clip[uid]} vs {clip}")
        uid_to_clip[uid] = clip
        clip_eps[ckey].add(uid)
        clip_samples[ckey] += 1
        uid_sample_count[uid] = uid_sample_count.get(uid, 0) + 1
    failures: list[str] = []
    split: dict[str, Any] = {}
    fit_uids_all: set[int] = set()
    held_uids_all: set[int] = set()
    fit_samples_total = 0
    held_samples_total = 0
    for c in TRAIN8:
        ck = str(c)
        uids = sorted(clip_eps[ck], key=lambda u: (episode_hash_key(pool_name, u), int(u)))
        n = len(uids)
        if n < min_unique_episodes_per_clip:
            failures.append(f"clip {c}: unique_episodes={n} < {min_unique_episodes_per_clip}")
        if n >= 2:
            n_fit = min(max(1, int(math.floor(0.7 * n))), n - 1)
        elif n == 1:
            n_fit = 1
        else:
            n_fit = 0
        fit_u = uids[:n_fit]
        held_u = uids[n_fit:]
        if n >= 1 and (len(fit_u) == 0 or len(held_u) == 0):
            failures.append(f"clip {c}: empty fit/heldout split (n={n}, fit={len(fit_u)}, heldout={len(held_u)})")
        fit_s = sum(uid_sample_count[u] for u in fit_u)
        held_s = sum(uid_sample_count[u] for u in held_u)
        fit_uids_all.update(fit_u)
        held_uids_all.update(held_u)
        fit_samples_total += fit_s
        held_samples_total += held_s
        split[ck] = {
            "n_unique_episodes": n, "n_fit_episodes": len(fit_u), "n_heldout_episodes": len(held_u),
            "fit_episode_uids": [int(u) for u in fit_u], "heldout_episode_uids": [int(u) for u in held_u],
            "n_dedup_samples": clip_samples[ck], "n_fit_samples": fit_s, "n_heldout_samples": held_s,
        }
    fit_total = len(fit_uids_all)
    held_total = len(held_uids_all)
    if fit_total < min_pool_fit_episodes:
        failures.append(f"pool fit unique episodes={fit_total} < {min_pool_fit_episodes} (inner 5-fold GroupKFold)")
    report = {
        "ok": bool(not failures),
        "pool_name": pool_name,
        "dedup_key": ["pool_name", "episode_uid", "ep_step"],
        "group_key": ["pool_name", "episode_uid"],
        "split_semantics": "feasibility_only",
        "split_label": "feasibility_only",
        "feasibility_only": True,
        "canonical_split_note": (
            "Collector-side coverage check only (prefixed clip hash + floor 70/30 split). "
            "The canonical T2 probe split is p3c_split_v1 produced by run_p3c_ridge_probe.py; "
            "do not interpret these fit/heldout memberships as canonical."
        ),
        "hash_rule": "sha256(f'{pool_name}:{int(episode_uid)}') hex ascending, tie by episode_uid",
        "n_fit_rule": "min(max(1, floor(0.7 * n_unique_episodes_per_clip)), n - 1) for n >= 2",
        "n_input_rows": n_rows,
        "n_duplicate_rows": int(duplicate_rows),
        "dedup_unique_transitions": int(len(seen)),
        "unique_episodes_total": int(len(uid_to_clip)),
        "unique_episodes_per_clip": {str(c): int(len(clip_eps[str(c)])) for c in TRAIN8},
        "dedup_samples_per_clip": {str(c): int(clip_samples[str(c)]) for c in TRAIN8},
        "split_per_clip": split,
        "fit_unique_episodes_total": int(fit_total),
        "heldout_unique_episodes_total": int(held_total),
        "fit_samples_total": int(fit_samples_total),
        "heldout_samples_total": int(held_samples_total),
        "min_unique_episodes_per_clip_required": int(min_unique_episodes_per_clip),
        "min_pool_fit_episodes_required": int(min_pool_fit_episodes),
        "checks": {
            "per_clip_ge_required_unique_episodes": all(int(len(clip_eps[str(c)])) >= min_unique_episodes_per_clip for c in TRAIN8),
            "per_clip_nonempty_fit_and_heldout": all(split[str(c)]["n_fit_episodes"] >= 1 and split[str(c)]["n_heldout_episodes"] >= 1 for c in TRAIN8),
            "pool_fit_ge_required_unique_episodes": fit_total >= min_pool_fit_episodes,
            "duplicates_consistent": True,
            "unique_episode_uid_single_clip": True,
        },
        "failures": failures,
    }
    if failures and raise_on_fail:
        raise RuntimeError(_coverage_failure_message(pool_name, report))
    return report


def audit_probe_coverage(pool_name: str, batches: Sequence[dict[str, Any]], *, raise_on_fail: bool = True) -> dict[str, Any]:
    """Concatenate 4 batched recon metadata arrays and run the P1.3 coverage audit."""
    required = ("episode_uid", "ep_step", "clip_id", "terrain_id", "env_id", "sample_window_idx", "sample_step")
    lists: dict[str, list[torch.Tensor]] = {k: [] for k in required}
    n_batches = 0
    for bi, b in enumerate(batches):
        if not isinstance(b, dict):
            raise RuntimeError(f"[{pool_name}] batch {bi} is not a dict")
        for k in required:
            if k not in b or not torch.is_tensor(b[k]):
                raise RuntimeError(f"[{pool_name}] batch {bi} missing required probe metadata tensor {k!r}")
            lists[k].append(b[k].detach().cpu().long().reshape(-1))
        n_batches += 1
    gap_ok = True
    for bi, b in enumerate(batches):
        sw = b["sample_window_idx"].detach().cpu().long().reshape(-1)
        ss = b["sample_step"].detach().cpu().long().reshape(-1)
        idx = torch.arange(sw.numel(), dtype=torch.long)
        if not (torch.equal(sw, idx // WM_WINDOW) and torch.equal(ss, idx % WM_WINDOW)):
            gap_ok = False
    cat = {k: torch.cat(v) for k, v in lists.items()}
    report = audit_probe_coverage_arrays(pool_name, **{k: cat[k] for k in ("episode_uid", "ep_step", "clip_id", "terrain_id", "env_id")}, raise_on_fail=False)
    report["n_batches"] = int(n_batches)
    report.setdefault("split_semantics", "feasibility_only")
    report.setdefault("split_label", "feasibility_only")
    report.setdefault("feasibility_only", True)
    report["sample_index_consistency_per_batch"] = gap_ok
    report["ok"] = bool(report["ok"] and gap_ok)
    if not gap_ok and "per-batch sample_window_idx/sample_step index inconsistency" not in report["failures"]:
        report["failures"].append("per-batch sample_window_idx/sample_step index inconsistency")
    if not report["ok"] and raise_on_fail:
        raise RuntimeError(_coverage_failure_message(pool_name, report))
    return report


def expected_pool_specs_for_seed(seed: int) -> list[dict[str, Any]]:
    seed = int(seed)
    out = [p for p in POOLS if int(p["seed_group"]) == seed and p["kind"] in ("from_B", "from_Dp")]
    out.sort(key=lambda p: 0 if p["kind"] == "from_B" else 1)
    if len(out) != 2:
        raise ValueError(f"unexpected pool specs for seed {seed}: {out}")
    return out


def validate_pool_identity(pool_name: str, meta: dict[str, Any], payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """P1.6 strict snapshot pool identity validation (schema, seeds, collector, collection_seed, unique names)."""
    if pool_name not in POOL_BY_NAME:
        raise ValueError(f"unknown pool_name {pool_name!r}")
    spec = POOL_BY_NAME[pool_name]
    expected_names = [f"{pool_name}_b{sd}" for sd in BATCH_SEEDS]
    errs: list[str] = []
    if not isinstance(meta, dict):
        raise RuntimeError(f"[{pool_name}] meta is not a dict")
    if meta.get("schema_version") != "phase3c_snapshot_meta_v1":
        errs.append(f"meta schema {meta.get('schema_version')!r}")
    if meta.get("pool_name") != pool_name:
        errs.append(f"meta pool_name {meta.get('pool_name')!r}")
    if int(meta.get("seed_group", -1)) != int(spec["seed_group"]):
        errs.append(f"meta seed_group {meta.get('seed_group')!r} != {spec['seed_group']}")
    if meta.get("kind") != spec["kind"]:
        errs.append(f"meta kind {meta.get('kind')!r} != {spec['kind']!r}")
    if meta.get("collector_checkpoint") != spec["collector"]:
        errs.append(f"meta collector {meta.get('collector_checkpoint')!r} != {spec['collector']!r}")
    if int(meta.get("collection_seed", -1)) != int(spec["collection_seed"]):
        errs.append(f"meta collection_seed {meta.get('collection_seed')!r} != {spec['collection_seed']}")
    if list(meta.get("batch_seeds", [])) != list(BATCH_SEEDS):
        errs.append(f"meta batch_seeds {meta.get('batch_seeds')!r} != {list(BATCH_SEEDS)}")
    if int(meta.get("unseen_clip_count", -1)) != 0 or int(meta.get("outside_train8_count", -1)) != 0:
        errs.append("meta forbidden clip counts non-zero")
    if meta.get("finite_all") is not True:
        errs.append("meta finite_all != true")
    digests = meta.get("batch_digests")
    if not isinstance(digests, dict) or set(digests.keys()) != set(expected_names) or len(digests) != 4:
        errs.append("meta batch_digests keys mismatch expected 4 unique batch names")
    payload_summary: dict[str, Any] = {}
    if payload is not None:
        if not isinstance(payload, dict):
            raise RuntimeError(f"[{pool_name}] payload is not a dict")
        if payload.get("schema_version") != "phase3c_snapshot_pool_v1":
            errs.append(f"payload schema {payload.get('schema_version')!r}")
        if payload.get("pool_name") != pool_name:
            errs.append(f"payload pool_name {payload.get('pool_name')!r}")
        if int(payload.get("seed_group", -1)) != int(spec["seed_group"]):
            errs.append(f"payload seed_group {payload.get('seed_group')!r}")
        if payload.get("kind") != spec["kind"]:
            errs.append(f"payload kind {payload.get('kind')!r}")
        if payload.get("collector_checkpoint") != spec["collector"]:
            errs.append(f"payload collector {payload.get('collector_checkpoint')!r}")
        if int(payload.get("collection_seed", -1)) != int(spec["collection_seed"]):
            errs.append(f"payload collection_seed {payload.get('collection_seed')!r}")
        if list(payload.get("batch_seeds", [])) != list(BATCH_SEEDS):
            errs.append(f"payload batch_seeds {payload.get('batch_seeds')!r}")
        batches = payload.get("batches")
        names: list[Any] = []
        seeds: list[Any] = []
        if not isinstance(batches, list) or len(batches) != 4:
            errs.append(f"payload batches count {None if not isinstance(batches, list) else len(batches)} != 4")
        else:
            for i, b in enumerate(batches):
                if not isinstance(b, dict):
                    errs.append(f"payload batch {i} not dict")
                    continue
                exp_seed = int(BATCH_SEEDS[i])
                exp_name = f"{pool_name}_b{exp_seed}"
                if b.get("schema_version") != "phase3c_snapshot_batch_v1":
                    errs.append(f"batch{i} schema {b.get('schema_version')!r}")
                if int(b.get("batch_seed", -1)) != exp_seed:
                    errs.append(f"batch{i} batch_seed {b.get('batch_seed')!r} != ordered {exp_seed}")
                if b.get("batch_name") != exp_name:
                    errs.append(f"batch{i} batch_name {b.get('batch_name')!r} != {exp_name!r}")
                if b.get("pool_name") != pool_name:
                    errs.append(f"batch{i} pool_name {b.get('pool_name')!r}")
                if int(b.get("seed_group", -1)) != int(spec["seed_group"]):
                    errs.append(f"batch{i} seed_group {b.get('seed_group')!r}")
                if b.get("kind") != spec["kind"]:
                    errs.append(f"batch{i} kind {b.get('kind')!r}")
                if b.get("collector_checkpoint") != spec["collector"]:
                    errs.append(f"batch{i} collector {b.get('collector_checkpoint')!r}")
                names.append(b.get("batch_name"))
                seeds.append(b.get("batch_seed"))
            if len(names) == 4 and len(set(names)) != 4:
                errs.append(f"duplicate batch names: {names}")
            if [int(x) for x in seeds if isinstance(x, int) and not isinstance(x, bool)] != list(BATCH_SEEDS):
                errs.append(f"payload ordered batch seeds {seeds} != {list(BATCH_SEEDS)}")
        payload_summary = {"batch_names": names, "batch_seeds": seeds}
    if errs:
        raise RuntimeError(f"snapshot pool identity validation failed for {pool_name}: " + "; ".join(errs[:20]))
    return {
        "ok": True, "pool_name": pool_name, "expected_collector": spec["collector"],
        "expected_seed_group": int(spec["seed_group"]), "expected_kind": spec["kind"],
        "expected_collection_seed": int(spec["collection_seed"]), "expected_batch_seeds": list(BATCH_SEEDS),
        "expected_batch_names": expected_names, **payload_summary,
    }


def load_env_cfg_and_classes():
    prepare_runtime_env()
    import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1
    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls
    from instinct_mj.rl import InstinctRlVecEnvWrapper

    buf = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buf.path = str(DATASET)
    buf.metadata_yaml = str(DATASET / "metadata.yaml")
    return load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls, InstinctRlVecEnvWrapper


def build_matched_env_and_runner(
    *,
    seed: int,
    aux_weight: float,
    num_envs: int = NUM_ENVS,
    device: str = "cuda:0",
    metadata_cache: bool = True,
    require_train8: bool = False,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Build the matched 1024-env depth task stack (no checkpoint load / setup_training)."""
    prepare_runtime_env()
    meta_stats = install_lossless_metadata_cache(bool(metadata_cache))
    load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls, VecEnv = load_env_cfg_and_classes()
    install_train8_clip_lock()
    cfg = load_env_cfg(TASK)
    cfg.seed = int(seed)
    cfg.scene.num_envs = int(num_envs)
    cfg.scene.terrain.env_spacing = cfg.scene.env_spacing
    cfg.scene.terrain.num_envs = int(num_envs)
    env_cfg_info = {
        "seed": int(cfg.seed),
        "num_envs": int(cfg.scene.num_envs),
        "tracker_perception": str(cfg.tracker_perception),
        "depth_shape": list(cfg.depth_shape),
        "depth_history_frames": int(cfg.depth_history_frames),
        "depth_history_skip": int(cfg.depth_history_skip),
        "depth_delay_range": list(cfg.depth_delay_range),
        "depth_noise": bool(cfg.depth_noise),
        "episode_length_s": float(cfg.episode_length_s),
        "curriculum_mode": str(cfg.curriculum["episode_start"].params.get("mode")),
        "metadata_yaml": str(DATASET / "metadata.yaml"),
        "metadata_yaml_sha256": DATASET_METADATA_SHA256,
    }
    env = load_env_cls(TASK)(cfg=cfg, device=device)
    if metadata_cache:
        if not (meta_stats.get("lossless_verified") is True and int(meta_stats.get("misses", 0)) >= 1 and int(meta_stats.get("hits", 0)) >= 1):
            raise RuntimeError(f"verified-lossless metadata cache enabled but not verified/used during env build: {meta_stats}")
    weights_info = None
    if require_train8:
        mb = next(iter(env.scene["motion_reference"].motion_buffers.values()))
        weights_info = verify_motion_weights_train8(mb)
    vec = VecEnv(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(TASK)
    agent.seed = int(seed)
    agent.device = device
    agent.wm_batch = WM_BATCH
    agent.wm_batches = 10
    agent.pi_batch = WM_BATCH
    agent.wm_window = WM_WINDOW
    agent.warmup_steps = 64
    agent.buffer_steps = 1000
    agent.latent_windows = LATENT_WINDOWS
    agent.latent_recon_images = LATENT_RECON_IMAGES
    agent.depth_recon_clean = True
    agent.exact_scan = True
    agent.lazy_exact_heightmap = True
    agent.cuda_graph_wm = False
    agent.cuda_graph_policy = False
    agent.compile = False
    agent.compile_policy = False
    agent.aux_height_weight = float(aux_weight)
    agent.max_iterations = 1
    agent.save_interval = 1000
    agent.log_interval = 10
    agent_cfg_info = {
        "seed": int(agent.seed),
        "wm_batch": int(agent.wm_batch),
        "wm_batches": int(agent.wm_batches),
        "pi_batch": int(agent.pi_batch),
        "wm_window": int(agent.wm_window),
        "warmup_steps": int(agent.warmup_steps),
        "buffer_steps": int(agent.buffer_steps),
        "latent_windows": int(agent.latent_windows),
        "latent_recon_images": int(agent.latent_recon_images),
        "latent_weight": float(agent.latent_weight),
        "latent_recon_weight": float(agent.latent_recon_weight),
        "aux_height_weight": float(agent.aux_height_weight),
        "depth_recon_clean": bool(agent.depth_recon_clean),
        "exact_scan": bool(agent.exact_scan),
        "cuda_graph_wm": bool(agent.cuda_graph_wm),
        "cuda_graph_policy": bool(agent.cuda_graph_policy),
        "compile": bool(agent.compile),
        "compile_policy": bool(agent.compile_policy),
        "wm_amp": str(agent.wm_amp),
        "norm_after_collect": bool(agent.norm_after_collect),
    }
    runner_cls = load_runner_cls(TASK)
    runner = runner_cls(vec, agent.to_dict(), None, device)
    info = {
        "task": TASK,
        "seed": int(seed),
        "num_envs": int(num_envs),
        "aux_height_weight": float(aux_weight),
        "metadata_cache": dict(meta_stats),
        "metadata_cache_verified": bool(meta_stats.get("lossless_verified") is True) if metadata_cache else False,
        "weights_info": weights_info,
        "env_cfg": env_cfg_info,
        "agent_cfg": agent_cfg_info,
    }
    return env, vec, runner, agent, info


def assert_matched_runner_cfg(runner: Any, expected_aux: float) -> dict[str, Any]:
    """Verify the loaded runner has the locked matched-1024 depth configuration."""
    import torch as _torch

    errs: list[str] = []
    c = runner.cfg
    want = {
        "wm_batch": WM_BATCH, "wm_batches": 10, "pi_batch": WM_BATCH, "wm_window": WM_WINDOW,
        "warmup_steps": 64, "buffer_steps": 1000, "latent_windows": LATENT_WINDOWS,
        "latent_recon_images": LATENT_RECON_IMAGES, "latent_weight": 1.0, "latent_recon_weight": 1.0,
        "aux_height_weight": float(expected_aux), "depth_recon_clean": True, "exact_scan": True,
        "cuda_graph_wm": False, "cuda_graph_policy": False, "compile": False, "compile_policy": False,
        "wm_amp": "bf16", "term_source": "analytic", "contact_source": "reference", "real_ref_inject_eps": 0.0,
        "return_resume_stats": True,
    }
    for k, v in want.items():
        cur = c.get(k)
        if isinstance(v, bool):
            ok = isinstance(cur, bool) and cur == v
        elif isinstance(v, str):
            ok = cur == v
        else:
            ok = isinstance(cur, (int, float)) and not isinstance(cur, bool) and abs(float(cur) - float(v)) < 1e-12
        if not ok:
            errs.append(f"runner.cfg[{k!r}]={cur!r} != {v!r}")
    if int(runner.N) != NUM_ENVS:
        errs.append(f"runner.N={runner.N} != {NUM_ENVS}")
    if not getattr(runner, "has_depth", False):
        errs.append("runner.has_depth is False")
    ds = runner.depth_spec
    ds_report = None
    if ds is None or (ds.channels, ds.height, ds.width, ds.skip, ds.max_delay, ds.recon_clean) != (8, 20, 30, EXPECTED_DEPTH_SKIP, 1, True):
        errs.append(f"depth_spec={ds}")
    else:
        ds_report = depth_spec_report(ds)
        if ds_report["frame_offsets"] != list(EXPECTED_DEPTH_FRAME_OFFSETS) or ds_report["skip"] != EXPECTED_DEPTH_SKIP:
            errs.append(f"depth_spec offsets {ds_report['frame_offsets']} skip {ds_report['skip']} != expected {list(EXPECTED_DEPTH_FRAME_OFFSETS)} skip {EXPECTED_DEPTH_SKIP}")
    if int(getattr(runner, "z_dim", -1)) != 64:
        errs.append(f"runner.z_dim={getattr(runner, 'z_dim', None)} != 64")
    if getattr(runner, "wm", None) is None or int(runner.wm.in_dim) != 402 or int(runner.wm.z_dim) != 64:
        errs.append(f"wm dims unexpected: in_dim={getattr(runner.wm, 'in_dim', None)} z_dim={getattr(runner.wm, 'z_dim', None)}")
    enc_names = [n for n, _ in runner.depth_enc.named_parameters()]
    conv_names = [n for n in enc_names if n.startswith("conv")]
    head_names = [n for n in enc_names if n.startswith("head")]
    if len(enc_names) != 8 or len(conv_names) != 4 or len(head_names) != 4:
        errs.append(f"depth_enc params unexpected: {enc_names}")
    if getattr(runner, "latent_dec", None) is None:
        errs.append("latent_dec is None")
    if float(expected_aux) > 0.0:
        if runner.height_head is None:
            errs.append("height_head is None but aux_height_weight > 0")
        else:
            n_head = sum(p.numel() for p in runner.height_head.parameters())
            if n_head != 16447:
                errs.append(f"height_head param count {n_head} != 16447")
    elif runner.height_head is not None:
        errs.append("height_head is not None but aux_height_weight == 0")
    if getattr(runner, "wm_amp_dtype", None) != _torch.bfloat16:
        errs.append(f"wm_amp_dtype={getattr(runner, 'wm_amp_dtype', None)} != bfloat16")
    if int(getattr(runner.mdp, "xi_dim", -1)) != 110:
        errs.append(f"mdp.xi_dim={getattr(runner.mdp, 'xi_dim', None)} != 110")
    if errs:
        raise RuntimeError("matched-1024 runner config check failed: " + "; ".join(errs))
    return {
        "ok": True,
        "depth_spec": ds_report,
        "depth_enc_param_names": enc_names,
        "conv_param_names": conv_names,
        "mlp_head_param_names": head_names,
        "wm_in_dim": int(runner.wm.in_dim),
        "wm_in_dim_plus_z": int(runner.wm.net[0].in_features),
        "height_head": None if runner.height_head is None else {"param_count": int(sum(p.numel() for p in runner.height_head.parameters())), "keys": list(runner.height_head.state_dict().keys())},
        "xi_dim": int(runner.mdp.xi_dim),
        "z_dim": int(runner.z_dim),
        "N": int(runner.N),
    }
