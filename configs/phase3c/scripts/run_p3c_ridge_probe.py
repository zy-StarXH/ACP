#!/usr/bin/env python3
"""Pure-CPU offline linear/Ridge geometry probe for Phase 3C frozen latents.

Implements preregistered protocol section 5.1 & 6 (zero training, zero GPU):
- Loads frozen `z_recon` (N, 64), `aux_height_tgt` (N, 63), optional D' `pred_h_trained`,
  and exact episode/clip/env metadata from `experiments/phase3c/latents/<arm_slug>_<iter>/latents.pt`.
- Verifies strict paired alignment across all 4 checkpoints per training seed (42, 43)
  across all 8 snapshot batches (4 from_B + 4 from_Dp) and enforces Train-8 only (zero Unseen-4).
- Applies deterministic first-occurrence deduplication by `(pool_name, env_id, episode_uid, ep_step)`
  identically across all 4 checkpoints of each seed.
- Evaluates:
  1. Primary split: stratified episode-disjoint 70/30 split per `(pool_name, clip_id)`
     using `sha256("p3c_split_v1|{pool_name}|{clip_id}|{uid}")`, reported on `pooled`,
     `from_B`, and `from_Dp` views (exact union guarantee).
  2. Secondary split: Leave-One-Clip-Out (LOCO) 8-fold terrain/clip-disjoint CV on `pooled`.
- Uses closed-form Ridge regression with unpenalized intercept in float64 (SVD solver),
  fit-only feature standardization (`std >= 1e-6`), and inner GroupKFold CV on `fit` only.
- Reports Ridge, constant-zero baseline, fit-mean baseline, per-clip Train-8 breakdown,
  and D' trained nonlinear `height_head` separately (never mixed into the linear probe).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import p3c_common as C  # noqa: E402

SCHEMA_VERSION = "phase3c_t2_ridge_probe_v1"
DEFAULT_OUT_JSON = C.ARTIFACTS_P3C / "T2_probe_wm" / "t2_ridge_probe.json"
DEFAULT_OUT_MD = C.ARTIFACTS_P3C / "T2_probe_wm" / "t2_ridge_probe.md"
ALPHA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
SPLIT_HASH_PREFIX = "p3c_split_v1"
TRAIN_FRACTION = 0.7
INNER_CV_FOLDS = 5
STD_MIN = 1e-6
SEEDS: tuple[int, ...] = (42, 43)
VIEWS: tuple[str, ...] = ("pooled", "from_B", "from_Dp")
LATENT_DIM = 64
TARGET_DIM = C.TRACKER_GRID_YX[0] * C.TRACKER_GRID_YX[1]  # 63
REQUIRED_ALIGN_TENSOR_FIELDS: tuple[str, ...] = (
    "aux_height_tgt",
    "clip_id",
    "terrain_id",
    "env_id",
    "ep_step",
    "episode_uid",
)
PREREG_REL_IMPROVEMENT_THRESHOLD_PCT = -5.0
CHECKPOINT_ROLE_ORDER: tuple[tuple[str, int], ...] = (
    ("B-D", 2000),
    ("B-D", 4000),
    ("D'", 2000),
    ("D'", 4000),
)


# --------------------------------------------------------------------------- helpers
def _utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _find_nonfinite(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_nonfinite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_find_nonfinite(v, f"{path}[{i}]"))
    return bad


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _split_sort_key(pool_name: str, clip_id: int, episode_uid: int) -> tuple[str, int]:
    return (_sha256_str(f"{SPLIT_HASH_PREFIX}|{pool_name}|{int(clip_id)}|{int(episode_uid)}"), int(episode_uid))


def _group_sort_key(group: tuple[str, int]) -> tuple[str, str, int]:
    pool_name, uid = group
    return (_sha256_str(f"p3c_inner_cv_v1|{pool_name}|{int(uid)}"), pool_name, int(uid))


def _role_of_spec(spec: dict[str, Any]) -> str:
    return "D'" if float(spec["aux_height_weight"]) > 0.0 else "B-D"


def _specs_for_seed(seed: int) -> list[dict[str, Any]]:
    by_role_iter = {
        (_role_of_spec(s), int(s["iteration"])): s
        for s in C.CHECKPOINT_SPECS
        if int(s["train_seed"]) == int(seed)
    }
    ordered = []
    for key in CHECKPOINT_ROLE_ORDER:
        if key not in by_role_iter:
            raise KeyError(f"missing checkpoint spec for seed={seed} role={key[0]} iter={key[1]}")
        ordered.append(by_role_iter[key])
    return ordered


def _to_cpu_numpy_f64(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().to(torch.float64).numpy()
    return np.asarray(t, dtype=np.float64)


def _to_cpu_numpy_i64(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().to(torch.int64).numpy()
    return np.asarray(t, dtype=np.int64)


def _ensure_finite_array(arr: np.ndarray, name: str) -> None:
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"non-finite values ({n_bad}) detected in {name}")


def edge_flat_masks_y_major(target_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(edge_mask, flat_mask)` boolean arrays of shape `(N, 63)` matching `p3c_common.edge_flags_y_major`."""
    arr = np.asarray(target_m, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != TARGET_DIM:
        raise ValueError(f"expected target_m shape (N, {TARGET_DIM}), got {arr.shape}")
    grid = torch.from_numpy(arr.reshape(arr.shape[0], *C.TRACKER_GRID_YX))
    edge = C.edge_flags_y_major(grid).numpy().reshape(arr.shape[0], TARGET_DIM)
    flat = ~edge
    return edge, flat


def _r2_score(pred: np.ndarray, target: np.ndarray) -> float | None:
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    if t.size == 0:
        return None
    sse = float(np.sum((p - t) ** 2))
    t_mean = float(np.mean(t))
    sst = float(np.sum((t - t_mean) ** 2))
    if sst <= 1e-12:
        return None
    val = 1.0 - sse / sst
    if not math.isfinite(val):
        raise FloatingPointError(f"non-finite R^2 computed: {val}")
    return val


def compute_height_metrics(
    pred_m: np.ndarray,
    target_m: np.ndarray,
    *,
    edge_mask: np.ndarray | None = None,
    flat_mask: np.ndarray | None = None,
    scale_m: float = C.HEIGHT_TARGET_SCALE_M,
) -> dict[str, Any]:
    """Compute overall/flat/edge MAE (m & norm), RMSE (m), and R^2 on `(N, 63)` meter arrays."""
    p = np.asarray(pred_m, dtype=np.float64)
    t = np.asarray(target_m, dtype=np.float64)
    if p.shape != t.shape or p.ndim != 2 or p.shape[1] != TARGET_DIM:
        raise ValueError(f"expected matching (N, {TARGET_DIM}) arrays, got {p.shape} vs {t.shape}")
    n = int(p.shape[0])
    if n == 0:
        return {
            "n_samples": 0,
            "cells_total": 0,
            "flat_cells": 0,
            "edge_cells": 0,
            "flat_empty": True,
            "edge_empty": True,
            "edge_threshold_m": float(C.EDGE_THRESHOLD_M),
            "scale_m": float(scale_m),
            "overall_mae_m": None,
            "flat_mae_m": None,
            "edge_mae_m": None,
            "overall_mae_norm": None,
            "flat_mae_norm": None,
            "edge_mae_norm": None,
            "overall_rmse_m": None,
            "flat_rmse_m": None,
            "edge_rmse_m": None,
            "r2_overall": None,
            "r2_flat": None,
            "r2_edge": None,
            "r2_definition": "pooled_cell_1_minus_sse_over_sst",
        }
    _ensure_finite_array(p, "pred_m")
    _ensure_finite_array(t, "target_m")
    if edge_mask is None or flat_mask is None:
        edge_mask, flat_mask = edge_flat_masks_y_major(t)
    abs_err = np.abs(p - t)
    sq_err = (p - t) ** 2

    out: dict[str, Any] = {
        "n_samples": n,
        "cells_total": int(t.size),
        "flat_cells": int(flat_mask.sum()),
        "edge_cells": int(edge_mask.sum()),
        "flat_empty": bool(flat_mask.sum() == 0),
        "edge_empty": bool(edge_mask.sum() == 0),
        "edge_threshold_m": float(C.EDGE_THRESHOLD_M),
        "scale_m": float(scale_m),
        "r2_definition": "pooled_cell_1_minus_sse_over_sst",
    }
    all_mask = np.ones_like(edge_mask, dtype=bool)
    for name, mask in (("overall", all_mask), ("flat", flat_mask), ("edge", edge_mask)):
        cnt = int(mask.sum())
        if cnt == 0:
            out[f"{name}_mae_m"] = None
            out[f"{name}_mae_norm"] = None
            out[f"{name}_rmse_m"] = None
            out[f"r2_{name}"] = None
        else:
            mae_m = float(abs_err[mask].mean())
            rmse_m = float(math.sqrt(float(sq_err[mask].mean())))
            r2_val = _r2_score(p[mask], t[mask])
            if not math.isfinite(mae_m) or not math.isfinite(rmse_m):
                raise FloatingPointError(f"non-finite error metric for {name}")
            out[f"{name}_mae_m"] = mae_m
            out[f"{name}_mae_norm"] = mae_m / float(scale_m)
            out[f"{name}_rmse_m"] = rmse_m
            out[f"r2_{name}"] = r2_val
    return out


# --------------------------------------------------------------------------- Ridge regression (float64)
def fit_standardizer(X_fit: np.ndarray, *, std_min: float = STD_MIN) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X_fit, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1:
        raise ValueError(f"fit_standardizer expects (N>=1, D), got {X.shape}")
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0, ddof=0), float(std_min))
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) - mean) / std


def fit_ridge_closed_form(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    alpha: float,
    *,
    std_min: float = STD_MIN,
    solver: str = "svd",
) -> dict[str, Any]:
    """Closed-form Ridge with fit-only standardization and unpenalized intercept (float64)."""
    if alpha < 0.0 or not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite and >= 0, got {alpha}")
    X = np.asarray(X_fit, dtype=np.float64)
    Y = np.asarray(Y_fit, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[0] < 1:
        raise ValueError(f"bad shapes X={X.shape}, Y={Y.shape}")
    _ensure_finite_array(X, "X_fit")
    _ensure_finite_array(Y, "Y_fit")

    x_mean, x_std = fit_standardizer(X, std_min=std_min)
    Xs = apply_standardizer(X, x_mean, x_std)
    xs_mean = Xs.mean(axis=0)
    Xc = Xs - xs_mean
    y_mean = Y.mean(axis=0)
    Yc = Y - y_mean

    if solver == "svd":
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        denom = S * S + float(alpha)
        # Avoid 0/0 when alpha == 0 and singular value is numerically zero.
        coeff = np.where(denom > 0.0, S / np.where(denom > 0.0, denom, 1.0), 0.0)
        W = Vt.T @ (coeff[:, None] * (U.T @ Yc))
    elif solver == "solve":
        d = Xc.shape[1]
        A = Xc.T @ Xc + float(alpha) * np.eye(d, dtype=np.float64)
        B = Xc.T @ Yc
        try:
            W = np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            W = np.linalg.lstsq(A, B, rcond=None)[0]
    else:
        raise ValueError(f"unknown solver: {solver!r}")

    _ensure_finite_array(W, "ridge_W")
    _ensure_finite_array(y_mean, "ridge_y_mean")
    return {
        "x_mean": x_mean,
        "x_std": x_std,
        "xs_mean": xs_mean,
        "y_mean": y_mean,
        "W": W,
        "alpha": float(alpha),
        "solver": solver,
    }


def predict_ridge(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = apply_standardizer(X, model["x_mean"], model["x_std"])
    Xc = Xs - model["xs_mean"]
    pred = Xc @ model["W"] + model["y_mean"]
    _ensure_finite_array(pred, "ridge_pred")
    return pred


def _build_group_codes(groups: Sequence[Any], hash_fn: Any) -> tuple[np.ndarray, int]:
    uniq = sorted(set(groups), key=hash_fn)
    mapping = {g: i for i, g in enumerate(uniq)}
    codes = np.array([mapping[g] for g in groups], dtype=np.int64)
    return codes, len(uniq)


def select_alpha_group_cv(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    groups: Sequence[Any],
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    max_folds: int = INNER_CV_FOLDS,
    std_min: float = STD_MIN,
    group_hash_fn: Any | None = None,
) -> dict[str, Any]:
    """Inner GroupKFold CV strictly on `fit` split (fit-only standardization per inner fold)."""
    if not alpha_grid:
        raise ValueError("alpha_grid must be non-empty")
    if len(groups) != X_fit.shape[0]:
        raise ValueError(f"groups len {len(groups)} != X_fit rows {X_fit.shape[0]}")
    if group_hash_fn is None:
        group_hash_fn = lambda g: _sha256_str(f"p3c_inner_cv_v1|{g}")
    codes, n_groups = _build_group_codes(groups, group_hash_fn)
    if n_groups < 2:
        raise ValueError(f"inner GroupKFold requires >= 2 unique groups in fit split, got {n_groups}")
    n_folds = min(int(max_folds), int(n_groups))
    gkf = GroupKFold(n_splits=n_folds)
    splits = list(gkf.split(X_fit, Y_fit, groups=codes))

    # Precompute inner-fold standardized SVD factors once for speed and exactness across alphas.
    fold_factors: list[dict[str, Any]] = []
    for tr_idx, va_idx in splits:
        X_tr, Y_tr = X_fit[tr_idx], Y_fit[tr_idx]
        X_va, Y_va = X_fit[va_idx], Y_fit[va_idx]
        x_mean, x_std = fit_standardizer(X_tr, std_min=std_min)
        Xtr_s = apply_standardizer(X_tr, x_mean, x_std)
        xs_mean = Xtr_s.mean(axis=0)
        Xtr_c = Xtr_s - xs_mean
        y_mean = Y_tr.mean(axis=0)
        Ytr_c = Y_tr - y_mean
        U, S, Vt = np.linalg.svd(Xtr_c, full_matrices=False)
        Xva_c = apply_standardizer(X_va, x_mean, x_std) - xs_mean
        fold_factors.append({
            "U_T_Y": U.T @ Ytr_c,
            "S": S,
            "Vt": Vt,
            "Xva_c": Xva_c,
            "y_mean": y_mean,
            "Y_va": Y_va,
            "n_tr": int(tr_idx.size),
            "n_va": int(va_idx.size),
        })

    mse_by_alpha: dict[str, float] = {}
    best_alpha: float | None = None
    best_mse = float("inf")
    for a in alpha_grid:
        af = float(a)
        fold_mses: list[float] = []
        for f in fold_factors:
            S = f["S"]
            denom = S * S + af
            coeff = np.where(denom > 0.0, S / np.where(denom > 0.0, denom, 1.0), 0.0)
            W = f["Vt"].T @ (coeff[:, None] * f["U_T_Y"])
            pred = f["Xva_c"] @ W + f["y_mean"]
            mse = float(np.mean((pred - f["Y_va"]) ** 2))
            if not math.isfinite(mse):
                raise FloatingPointError(f"non-finite inner CV MSE for alpha={af}")
            fold_mses.append(mse)
        mean_mse = float(np.mean(fold_mses))
        mse_by_alpha[f"{af:g}"] = mean_mse
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = af

    assert best_alpha is not None
    return {
        "selected_alpha": best_alpha,
        "best_inner_cv_mse": best_mse,
        "inner_cv_mse_by_alpha": mse_by_alpha,
        "inner_cv_n_folds": n_folds,
        "inner_cv_n_groups": n_groups,
        "inner_cv_objective": "mean_fold_mse_normalized_target",
        "alpha_grid": [float(a) for a in alpha_grid],
        "fold_val_counts": [f["n_va"] for f in fold_factors],
        "fold_train_counts": [f["n_tr"] for f in fold_factors],
    }


# --------------------------------------------------------------------------- loading & alignment
def load_checkpoint_latents(
    spec: dict[str, Any],
    *,
    latents_root: Path | None = None,
    verify_meta: bool = True,
) -> dict[str, Any]:
    """Load one frozen checkpoint's `latents.pt` (and optionally verify `meta.json` hashes)."""
    if latents_root is None:
        lat_dir = C.latent_dir_for(spec)
    else:
        lat_dir = Path(latents_root) / C.safe_checkpoint_dirname(spec)
    lat_path = lat_dir / "latents.pt"
    if not lat_path.is_file():
        raise FileNotFoundError(f"missing latents.pt for {spec['key']}: {lat_path}")

    lat_sha = C.sha256_file(lat_path)
    meta_path = lat_dir / "meta.json"
    meta_verified = False
    if verify_meta and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("latents_pt_sha256")
        if expected_sha and expected_sha != lat_sha:
            raise RuntimeError(f"latents.pt sha256 mismatch for {spec['key']}: {lat_sha} != {expected_sha}")
        meta_verified = True
    elif verify_meta:
        meta = None
    else:
        meta = None

    payload = torch.load(lat_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != "phase3c_frozen_latents_v1":
        raise RuntimeError(f"bad latents.pt schema in {lat_path}: {None if not isinstance(payload, dict) else payload.get('schema_version')!r}")
    if payload.get("checkpoint_key") != spec["key"]:
        raise RuntimeError(f"checkpoint_key mismatch in {lat_path}: {payload.get('checkpoint_key')!r} != {spec['key']!r}")

    batches = payload.get("batches")
    if not isinstance(batches, list) or len(batches) != 2 * len(C.BATCH_SEEDS):
        raise RuntimeError(f"expected {2 * len(C.BATCH_SEEDS)} batches in {lat_path}, got {0 if not isinstance(batches, list) else len(batches)}")

    if meta_verified and meta is not None:
        meta_batches = meta.get("batches", [])
        if len(meta_batches) != len(batches):
            raise RuntimeError(f"meta batch count mismatch in {meta_path}")
        for b, mb in zip(batches, meta_batches):
            if mb.get("batch_name") != b.get("batch_name"):
                raise RuntimeError(f"meta batch_name mismatch in {meta_path}: {mb.get('batch_name')} != {b.get('batch_name')}")
            z_dig = C.tensor_bundle_digest({"z_recon": b["z_recon"]})
            if mb.get("z_recon_sha256") and mb["z_recon_sha256"] != z_dig:
                raise RuntimeError(f"z_recon digest mismatch in {spec['key']}/{b['batch_name']}")
            if b.get("pred_h_trained") is not None and mb.get("pred_h_trained_sha256"):
                p_dig = C.tensor_bundle_digest({"pred_h_trained": b["pred_h_trained"]})
                if mb["pred_h_trained_sha256"] != p_dig:
                    raise RuntimeError(f"pred_h_trained digest mismatch in {spec['key']}/{b['batch_name']}")

    return {
        "spec": spec,
        "checkpoint_key": spec["key"],
        "role": _role_of_spec(spec),
        "iteration": int(spec["iteration"]),
        "train_seed": int(spec["train_seed"]),
        "latents_pt": str(lat_path),
        "latents_pt_sha256": lat_sha,
        "meta_verified": meta_verified,
        "payload": payload,
    }


def _canonical_sort_batches(batches: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    expected_pools = {f"pool_s{seed}_from_B": 0, f"pool_s{seed}_from_Dp": 1}
    out = []
    for b in batches:
        pn = str(b["pool_name"])
        if pn not in expected_pools:
            raise ValueError(f"unexpected pool_name {pn!r} for seed {seed}; expected {sorted(expected_pools)}")
        bs = int(b["batch_seed"])
        if bs not in C.BATCH_SEEDS:
            raise ValueError(f"unexpected batch_seed {bs} in {pn}")
        out.append(b)
    out.sort(key=lambda b: (expected_pools[str(b["pool_name"])], int(b["batch_seed"]), str(b["batch_name"])))
    return out


def align_and_deduplicate_seed_records(
    seed: int,
    loaded_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Verify exact pairing across all 4 checkpoints of one seed, enforce Train-8, and dedup identically."""
    specs = _specs_for_seed(seed)
    keys = [s["key"] for s in specs]
    for k in keys:
        if k not in loaded_by_key:
            raise KeyError(f"missing loaded latents for checkpoint {k}")

    ref_key = keys[0]
    ref_batches = _canonical_sort_batches(loaded_by_key[ref_key]["payload"]["batches"], seed)
    if len(ref_batches) != 2 * len(C.BATCH_SEEDS):
        raise ValueError(f"seed {seed} expected {2 * len(C.BATCH_SEEDS)} batches, got {len(ref_batches)}")

    # Check exact alignment of all 4 checkpoints on every batch and field.
    ordered_batches_by_key: dict[str, list[dict[str, Any]]] = {ref_key: ref_batches}
    for k in keys[1:]:
        cand_batches = _canonical_sort_batches(loaded_by_key[k]["payload"]["batches"], seed)
        if len(cand_batches) != len(ref_batches):
            raise ValueError(f"batch count mismatch between {ref_key} and {k}")
        for bi, (rb, cb) in enumerate(zip(ref_batches, cand_batches)):
            for str_field in ("pool_name", "batch_name", "kind"):
                if str(rb.get(str_field)) != str(cb.get(str_field)):
                    raise ValueError(f"alignment mismatch {str_field} at batch {bi}: {ref_key}={rb.get(str_field)!r} vs {k}={cb.get(str_field)!r}")
            if int(rb["batch_seed"]) != int(cb["batch_seed"]):
                raise ValueError(f"batch_seed mismatch at batch {bi}: {ref_key} vs {k}")
            for tf in REQUIRED_ALIGN_TENSOR_FIELDS:
                rt, ct = rb[tf], cb[tf]
                if tuple(rt.shape) != tuple(ct.shape) or rt.dtype != ct.dtype:
                    raise ValueError(f"alignment shape/dtype mismatch on {tf} at batch {bi}: {ref_key} vs {k}")
                if not torch.equal(rt.detach().cpu(), ct.detach().cpu()):
                    raise ValueError(f"alignment value mismatch on {tf} at batch {bi} ({rb['batch_name']}): {ref_key} vs {k}")
        ordered_batches_by_key[k] = cand_batches

    # Concatenate metadata & validate Train-8 only.
    pool_names: list[str] = []
    kinds: list[str] = []
    batch_names: list[str] = []
    aux_chunks, clip_chunks, terrain_chunks, env_chunks, step_chunks, uid_chunks = [], [], [], [], [], []
    for rb in ref_batches:
        n_b = int(rb["z_recon"].shape[0])
        pn = str(rb["pool_name"])
        kd = str(rb["kind"])
        bn = str(rb["batch_name"])
        pool_names.extend([pn] * n_b)
        kinds.extend([kd] * n_b)
        batch_names.extend([bn] * n_b)
        aux_chunks.append(_to_cpu_numpy_f64(rb["aux_height_tgt"]))
        clip_chunks.append(_to_cpu_numpy_i64(rb["clip_id"]).reshape(-1))
        terrain_chunks.append(_to_cpu_numpy_i64(rb["terrain_id"]).reshape(-1))
        env_chunks.append(_to_cpu_numpy_i64(rb["env_id"]).reshape(-1))
        step_chunks.append(_to_cpu_numpy_i64(rb["ep_step"]).reshape(-1))
        uid_chunks.append(_to_cpu_numpy_i64(rb["episode_uid"]).reshape(-1))

    aux_raw = np.concatenate(aux_chunks, axis=0)
    clip_raw = np.concatenate(clip_chunks, axis=0)
    terrain_raw = np.concatenate(terrain_chunks, axis=0)
    env_raw = np.concatenate(env_chunks, axis=0)
    step_raw = np.concatenate(step_chunks, axis=0)
    uid_raw = np.concatenate(uid_chunks, axis=0)
    pool_raw = np.asarray(pool_names, dtype=object)
    kind_raw = np.asarray(kinds, dtype=object)
    bname_raw = np.asarray(batch_names, dtype=object)

    if aux_raw.ndim != 2 or aux_raw.shape[1] != TARGET_DIM:
        raise ValueError(f"aux_height_tgt expected (N, {TARGET_DIM}), got {aux_raw.shape}")
    _ensure_finite_array(aux_raw, f"seed{seed}.aux_height_tgt")
    train8_check = C.assert_train8_only(clip_raw, context=f"ridge_probe seed={seed} raw clip_id")

    # Validate and stack per-checkpoint features & optional trained head predictions.
    z_raw_by_key: dict[str, np.ndarray] = {}
    pred_h_raw_by_key: dict[str, np.ndarray | None] = {}
    for s in specs:
        k = s["key"]
        is_dp = _role_of_spec(s) == "D'"
        z_chunks, p_chunks = [], []
        for cb in ordered_batches_by_key[k]:
            zr = _to_cpu_numpy_f64(cb["z_recon"])
            if zr.ndim != 2 or zr.shape[1] != LATENT_DIM:
                raise ValueError(f"z_recon expected (N, {LATENT_DIM}) in {k}/{cb['batch_name']}, got {zr.shape}")
            _ensure_finite_array(zr, f"{k}.{cb['batch_name']}.z_recon")
            z_chunks.append(zr)
            ph = cb.get("pred_h_trained")
            if is_dp:
                if ph is None:
                    raise ValueError(f"D' checkpoint {k}/{cb['batch_name']} missing pred_h_trained")
                pha = _to_cpu_numpy_f64(ph)
                if pha.shape != (zr.shape[0], TARGET_DIM):
                    raise ValueError(f"pred_h_trained shape mismatch in {k}/{cb['batch_name']}: {pha.shape}")
                _ensure_finite_array(pha, f"{k}.{cb['batch_name']}.pred_h_trained")
                p_chunks.append(pha)
            elif ph is not None:
                raise ValueError(f"B-D checkpoint {k}/{cb['batch_name']} unexpectedly has pred_h_trained")
        z_cat = np.concatenate(z_chunks, axis=0)
        if z_cat.shape[0] != aux_raw.shape[0]:
            raise ValueError(f"row count mismatch for {k}: {z_cat.shape[0]} != {aux_raw.shape[0]}")
        z_raw_by_key[k] = z_cat
        pred_h_raw_by_key[k] = np.concatenate(p_chunks, axis=0) if is_dp else None

    # Deterministic first-occurrence deduplication by (pool_name, env_id, episode_uid, ep_step).
    seen: set[tuple[str, int, int, int]] = set()
    keep_indices: list[int] = []
    dup_by_pool: dict[str, int] = defaultdict(int)
    raw_by_pool: dict[str, int] = defaultdict(int)
    for idx in range(aux_raw.shape[0]):
        pn = str(pool_raw[idx])
        raw_by_pool[pn] += 1
        dkey = (pn, int(env_raw[idx]), int(uid_raw[idx]), int(step_raw[idx]))
        if dkey in seen:
            dup_by_pool[pn] += 1
            continue
        seen.add(dkey)
        keep_indices.append(idx)

    keep = np.asarray(keep_indices, dtype=np.int64)
    aux_dedup = aux_raw[keep]
    clip_dedup = clip_raw[keep]
    terrain_dedup = terrain_raw[keep]
    env_dedup = env_raw[keep]
    step_dedup = step_raw[keep]
    uid_dedup = uid_raw[keep]
    pool_dedup = pool_raw[keep]
    kind_dedup = kind_raw[keep]
    bname_dedup = bname_raw[keep]
    edge_dedup, flat_dedup = edge_flat_masks_y_major(aux_dedup)

    dedup_by_pool = {pn: int((pool_dedup == pn).sum()) for pn in sorted(raw_by_pool)}
    dedup_by_clip = {str(c): int((clip_dedup == c).sum()) for c in C.TRAIN8}
    raw_by_clip = {str(c): int((clip_raw == c).sum()) for c in C.TRAIN8}
    keep_digest = _sha256_str(",".join(str(int(i)) for i in keep.tolist()))

    z_by_key = {k: z_raw_by_key[k][keep] for k in keys}
    pred_h_by_key = {k: (None if pred_h_raw_by_key[k] is None else pred_h_raw_by_key[k][keep]) for k in keys}

    dedup_stats = {
        "dedup_key": ["pool_name", "env_id", "episode_uid", "ep_step"],
        "policy": "deterministic_first_occurrence_canonical_batch_order",
        "raw_count": int(aux_raw.shape[0]),
        "dedup_count": int(aux_dedup.shape[0]),
        "duplicates_removed": int(aux_raw.shape[0] - aux_dedup.shape[0]),
        "duplicate_rate": float((aux_raw.shape[0] - aux_dedup.shape[0]) / max(1, aux_raw.shape[0])),
        "raw_by_pool": {k: int(v) for k, v in sorted(raw_by_pool.items())},
        "dedup_by_pool": dedup_by_pool,
        "duplicates_removed_by_pool": {pn: int(dup_by_pool.get(pn, 0)) for pn in sorted(raw_by_pool)},
        "raw_by_clip": raw_by_clip,
        "dedup_by_clip": dedup_by_clip,
        "keep_indices_sha256": keep_digest,
        "identical_across_checkpoints": keys,
    }
    return {
        "seed": int(seed),
        "checkpoint_keys": keys,
        "specs": specs,
        "train8_check": train8_check,
        "dedup": dedup_stats,
        "keep_indices": keep,
        "aux_m": aux_dedup,
        "aux_norm": aux_dedup / float(C.HEIGHT_TARGET_SCALE_M),
        "edge_mask": edge_dedup,
        "flat_mask": flat_dedup,
        "clip_id": clip_dedup,
        "terrain_id": terrain_dedup,
        "env_id": env_dedup,
        "ep_step": step_dedup,
        "episode_uid": uid_dedup,
        "pool_name": pool_dedup,
        "kind": kind_dedup,
        "batch_name": bname_dedup,
        "z_by_key": z_by_key,
        "pred_h_by_key": pred_h_by_key,
    }


# --------------------------------------------------------------------------- splits
def build_stratified_episode_split(
    pool_name: np.ndarray,
    kind: np.ndarray,
    clip_id: np.ndarray,
    episode_uid: np.ndarray,
    *,
    train_fraction: float = TRAIN_FRACTION,
) -> dict[str, Any]:
    """Stratified episode-disjoint 70/30 split per `(pool_name, clip_id)` with exact zero leakage."""
    n = int(clip_id.shape[0])
    is_fit = np.zeros(n, dtype=bool)
    is_heldout = np.zeros(n, dtype=bool)
    warnings: list[str] = []
    strata: dict[str, dict[str, Any]] = {}

    pool_vals = sorted({str(p) for p in pool_name.tolist()})
    for pn in pool_vals:
        for cid in C.TRAIN8:
            smask = (pool_name == pn) & (clip_id == cid)
            idxs = np.nonzero(smask)[0]
            stratum_key = f"{pn}|clip_{cid}"
            if idxs.size == 0:
                warnings.append(f"empty stratum {stratum_key}")
                strata[stratum_key] = {"pool_name": pn, "clip_id": int(cid), "n_episodes": 0, "n_fit_episodes": 0, "n_heldout_episodes": 0, "n_fit_samples": 0, "n_heldout_samples": 0}
                continue
            uniq_uids = sorted({int(u) for u in episode_uid[idxs].tolist()}, key=lambda u: _split_sort_key(pn, cid, u))
            n_eps = len(uniq_uids)
            if n_eps < 2:
                n_fit = n_eps
                warnings.append(f"stratum {stratum_key} has only {n_eps} episode (<2); assigned to fit only")
            else:
                n_fit = int(round(float(train_fraction) * n_eps))
                n_fit = max(1, min(n_eps - 1, n_fit))
            fit_uids = set(uniq_uids[:n_fit])
            held_uids = set(uniq_uids[n_fit:])
            for idx in idxs.tolist():
                if int(episode_uid[idx]) in fit_uids:
                    is_fit[idx] = True
                else:
                    is_heldout[idx] = True
            strata[stratum_key] = {
                "pool_name": pn,
                "clip_id": int(cid),
                "n_episodes": n_eps,
                "n_fit_episodes": len(fit_uids),
                "n_heldout_episodes": len(held_uids),
                "n_fit_samples": int((smask & is_fit).sum()),
                "n_heldout_samples": int((smask & is_heldout).sum()),
            }

    assert bool(np.all(is_fit ^ is_heldout)), "every sample must belong to exactly one of fit or heldout"

    # Global zero-leakage assertion on (pool_name, episode_uid).
    fit_eps = {(str(pool_name[i]), int(episode_uid[i])) for i in np.nonzero(is_fit)[0].tolist()}
    held_eps = {(str(pool_name[i]), int(episode_uid[i])) for i in np.nonzero(is_heldout)[0].tolist()}
    overlap = fit_eps & held_eps
    if overlap:
        raise RuntimeError(f"episode leakage detected between fit and heldout: {len(overlap)} overlapping (pool_name, episode_uid) pairs")

    views: dict[str, dict[str, np.ndarray]] = {}
    for vname in VIEWS:
        if vname == "pooled":
            vmask = np.ones(n, dtype=bool)
        else:
            vmask = (kind == vname)
        fit_idx = np.nonzero(vmask & is_fit)[0]
        held_idx = np.nonzero(vmask & is_heldout)[0]
        views[vname] = {"fit_idx": fit_idx, "heldout_idx": held_idx}

    # Verify pooled is exact union of from_B and from_Dp.
    assert set(views["pooled"]["fit_idx"].tolist()) == (set(views["from_B"]["fit_idx"].tolist()) | set(views["from_Dp"]["fit_idx"].tolist()))
    assert set(views["pooled"]["heldout_idx"].tolist()) == (set(views["from_B"]["heldout_idx"].tolist()) | set(views["from_Dp"]["heldout_idx"].tolist()))
    assert not (set(views["from_B"]["fit_idx"].tolist()) & set(views["from_Dp"]["fit_idx"].tolist()))
    assert not (set(views["from_B"]["heldout_idx"].tolist()) & set(views["from_Dp"]["heldout_idx"].tolist()))

    return {
        "split_hash_prefix": SPLIT_HASH_PREFIX,
        "train_fraction": float(train_fraction),
        "is_fit": is_fit,
        "is_heldout": is_heldout,
        "views": views,
        "strata": strata,
        "warnings": warnings,
        "episode_overlap_count": 0,
        "fit_episode_count": len(fit_eps),
        "heldout_episode_count": len(held_eps),
    }


# --------------------------------------------------------------------------- evaluation routines
def _count_unique_eps(pool_name: np.ndarray, episode_uid: np.ndarray, idxs: np.ndarray) -> int:
    return len({(str(pool_name[i]), int(episode_uid[i])) for i in idxs.tolist()})


def _evaluate_split_bundle(
    aligned: dict[str, Any],
    checkpoint_key: str,
    fit_idx: np.ndarray,
    held_idx: np.ndarray,
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> dict[str, Any]:
    X_all = aligned["z_by_key"][checkpoint_key]
    Y_norm_all = aligned["aux_norm"]
    Y_m_all = aligned["aux_m"]
    edge_all = aligned["edge_mask"]
    flat_all = aligned["flat_mask"]
    clip_all = aligned["clip_id"]
    pool_all = aligned["pool_name"]
    uid_all = aligned["episode_uid"]
    pred_h_all = aligned["pred_h_by_key"][checkpoint_key]

    X_fit, Yn_fit, Ym_fit = X_all[fit_idx], Y_norm_all[fit_idx], Y_m_all[fit_idx]
    fit_groups = [(str(pool_all[i]), int(uid_all[i])) for i in fit_idx.tolist()]
    cv_info = select_alpha_group_cv(
        X_fit, Yn_fit, fit_groups,
        alpha_grid=alpha_grid,
        max_folds=INNER_CV_FOLDS,
        group_hash_fn=_group_sort_key,
    )
    model = fit_ridge_closed_form(X_fit, Yn_fit, cv_info["selected_alpha"])
    fit_mean_m = Ym_fit.mean(axis=0, keepdims=True)

    def _eval_idx(idxs: np.ndarray) -> dict[str, Any]:
        if idxs.size == 0:
            empty = compute_height_metrics(np.zeros((0, TARGET_DIM)), np.zeros((0, TARGET_DIM)))
            return {
                "n_samples": 0,
                "n_episodes": 0,
                "ridge_probe": empty,
                "baseline_const_zero": empty,
                "baseline_fit_mean": empty,
                "trained_nonlinear_height_head": None if pred_h_all is None else empty,
            }
        Ym = Y_m_all[idxs]
        em = edge_all[idxs]
        fm = flat_all[idxs]
        pred_ridge_m = predict_ridge(model, X_all[idxs]) * float(C.HEIGHT_TARGET_SCALE_M)
        pred_zero_m = np.zeros_like(Ym)
        pred_mean_m = np.broadcast_to(fit_mean_m, Ym.shape)
        res = {
            "n_samples": int(idxs.size),
            "n_episodes": _count_unique_eps(pool_all, uid_all, idxs),
            "ridge_probe": compute_height_metrics(pred_ridge_m, Ym, edge_mask=em, flat_mask=fm),
            "baseline_const_zero": compute_height_metrics(pred_zero_m, Ym, edge_mask=em, flat_mask=fm),
            "baseline_fit_mean": compute_height_metrics(pred_mean_m, Ym, edge_mask=em, flat_mask=fm),
            "trained_nonlinear_height_head": None,
        }
        if pred_h_all is not None:
            res["trained_nonlinear_height_head"] = compute_height_metrics(pred_h_all[idxs], Ym, edge_mask=em, flat_mask=fm)
            res["trained_nonlinear_height_head"]["label"] = "nonlinear_trained_head_not_comparable_as_linear_probe"
        return res

    fit_eval = _eval_idx(fit_idx)
    held_eval = _eval_idx(held_idx)

    # Per-clip Train-8 breakdown on heldout split.
    per_clip_heldout: dict[str, Any] = {}
    for cid in C.TRAIN8:
        c_idx = held_idx[clip_all[held_idx] == cid] if held_idx.size > 0 else np.zeros(0, dtype=np.int64)
        entry = _eval_idx(c_idx)
        entry["clip_id"] = int(cid)
        per_clip_heldout[str(cid)] = entry

    return {
        "checkpoint_key": checkpoint_key,
        "selected_alpha": cv_info["selected_alpha"],
        "inner_cv": cv_info,
        "standardization": {
            "scope": "fit_split_only",
            "std_min": STD_MIN,
            "x_mean_l2": float(np.linalg.norm(model["x_mean"])),
            "x_std_min": float(model["x_std"].min()),
            "x_std_max": float(model["x_std"].max()),
        },
        "fit": fit_eval,
        "heldout": held_eval,
        "heldout_per_clip": per_clip_heldout,
    }


def _evaluate_loco_cv(
    aligned: dict[str, Any],
    checkpoint_key: str,
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID,
) -> dict[str, Any]:
    """Secondary split: 8-fold Leave-One-Clip-Out CV on pooled deduplicated data."""
    X_all = aligned["z_by_key"][checkpoint_key]
    Y_norm_all = aligned["aux_norm"]
    Y_m_all = aligned["aux_m"]
    edge_all = aligned["edge_mask"]
    flat_all = aligned["flat_mask"]
    clip_all = aligned["clip_id"]
    pool_all = aligned["pool_name"]
    uid_all = aligned["episode_uid"]
    pred_h_all = aligned["pred_h_by_key"][checkpoint_key]

    per_clip: dict[str, Any] = {}
    macro_fields = ("overall_mae_m", "flat_mae_m", "edge_mae_m", "overall_mae_norm", "flat_mae_norm", "edge_mae_norm", "r2_overall", "r2_flat", "r2_edge")

    for cid in C.TRAIN8:
        held_idx = np.nonzero(clip_all == cid)[0]
        fit_idx = np.nonzero(clip_all != cid)[0]
        if held_idx.size == 0 or fit_idx.size == 0:
            per_clip[str(cid)] = {"clip_id": int(cid), "skipped": True, "n_samples": int(held_idx.size), "n_fit_samples": int(fit_idx.size)}
            continue
        X_fit, Yn_fit, Ym_fit = X_all[fit_idx], Y_norm_all[fit_idx], Y_m_all[fit_idx]
        fit_clips = [int(c) for c in clip_all[fit_idx].tolist()]
        n_fit_clips = len(set(fit_clips))
        if n_fit_clips >= 2:
            cv_info = select_alpha_group_cv(
                X_fit, Yn_fit, fit_clips,
                alpha_grid=alpha_grid,
                max_folds=n_fit_clips,
                group_hash_fn=lambda c: (_sha256_str(f"p3c_loco_inner_v1|{int(c)}"), int(c)),
            )
            inner_grouping = "clip_id"
        else:
            fit_groups = [(str(pool_all[i]), int(uid_all[i])) for i in fit_idx.tolist()]
            cv_info = select_alpha_group_cv(
                X_fit, Yn_fit, fit_groups,
                alpha_grid=alpha_grid,
                max_folds=INNER_CV_FOLDS,
                group_hash_fn=_group_sort_key,
            )
            inner_grouping = "pool_episode_uid"

        model = fit_ridge_closed_form(X_fit, Yn_fit, cv_info["selected_alpha"])
        Ym_h = Y_m_all[held_idx]
        em_h = edge_all[held_idx]
        fm_h = flat_all[held_idx]
        pred_ridge_m = predict_ridge(model, X_all[held_idx]) * float(C.HEIGHT_TARGET_SCALE_M)
        fit_mean_m = np.broadcast_to(Ym_fit.mean(axis=0, keepdims=True), Ym_h.shape)
        entry: dict[str, Any] = {
            "clip_id": int(cid),
            "skipped": False,
            "n_samples": int(held_idx.size),
            "n_episodes": _count_unique_eps(pool_all, uid_all, held_idx),
            "n_fit_samples": int(fit_idx.size),
            "n_fit_episodes": _count_unique_eps(pool_all, uid_all, fit_idx),
            "n_fit_clips": n_fit_clips,
            "inner_grouping": inner_grouping,
            "selected_alpha": cv_info["selected_alpha"],
            "inner_cv": cv_info,
            "ridge_probe": compute_height_metrics(pred_ridge_m, Ym_h, edge_mask=em_h, flat_mask=fm_h),
            "baseline_const_zero": compute_height_metrics(np.zeros_like(Ym_h), Ym_h, edge_mask=em_h, flat_mask=fm_h),
            "baseline_fit_mean": compute_height_metrics(fit_mean_m, Ym_h, edge_mask=em_h, flat_mask=fm_h),
            "trained_nonlinear_height_head": None,
        }
        if pred_h_all is not None:
            entry["trained_nonlinear_height_head"] = compute_height_metrics(pred_h_all[held_idx], Ym_h, edge_mask=em_h, flat_mask=fm_h)
            entry["trained_nonlinear_height_head"]["label"] = "nonlinear_trained_head_not_comparable_as_linear_probe"
        per_clip[str(cid)] = entry

    def _macro(section: str) -> dict[str, Any] | None:
        active = [v[section] for v in per_clip.values() if not v.get("skipped") and v.get(section) is not None]
        if not active:
            return None
        out: dict[str, Any] = {"n_clips": len(active)}
        for f in macro_fields:
            vals = [float(a[f]) for a in active if a.get(f) is not None]
            out[f] = (sum(vals) / len(vals)) if vals else None
        return out

    return {
        "checkpoint_key": checkpoint_key,
        "macro_mean": {
            "ridge_probe": _macro("ridge_probe"),
            "baseline_const_zero": _macro("baseline_const_zero"),
            "baseline_fit_mean": _macro("baseline_fit_mean"),
            "trained_nonlinear_height_head": _macro("trained_nonlinear_height_head"),
        },
        "per_clip": per_clip,
    }


def _paired_delta(dp_metrics: dict[str, Any] | None, bd_metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if dp_metrics is None or bd_metrics is None:
        return None
    fields = ("overall_mae_m", "flat_mae_m", "edge_mae_m", "overall_mae_norm", "flat_mae_norm", "edge_mae_norm", "r2_overall", "r2_flat", "r2_edge")
    out: dict[str, Any] = {}
    for f in fields:
        vd = dp_metrics.get(f)
        vb = bd_metrics.get(f)
        if vd is None or vb is None:
            out[f] = {"dp": vd, "bd": vb, "delta": None, "rel_pct": None}
            continue
        delta = float(vd) - float(vb)
        rel_pct = (100.0 * delta / float(vb)) if (f.endswith(("_m", "_norm")) and abs(float(vb)) > 1e-12) else None
        out[f] = {"dp": float(vd), "bd": float(vb), "delta": delta, "rel_pct": rel_pct}
    return out


# --------------------------------------------------------------------------- core pipeline
def run_probe_from_loaded(
    loaded_by_key: dict[str, dict[str, Any]],
    *,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    train_fraction: float = TRAIN_FRACTION,
    source_label: str = "real_frozen_latents",
) -> dict[str, Any]:
    """Run the complete paired Ridge probe pipeline from pre-loaded checkpoint latent dicts."""
    seeds_out: dict[str, Any] = {}
    for seed in SEEDS:
        aligned = align_and_deduplicate_seed_records(seed, loaded_by_key)
        split = build_stratified_episode_split(
            aligned["pool_name"], aligned["kind"], aligned["clip_id"], aligned["episode_uid"],
            train_fraction=train_fraction,
        )
        # Primary split evaluation across all 4 checkpoints × 3 views.
        primary_views: dict[str, Any] = {}
        for vname in VIEWS:
            v_fit = split["views"][vname]["fit_idx"]
            v_held = split["views"][vname]["heldout_idx"]
            ck_res: dict[str, Any] = {}
            for k in aligned["checkpoint_keys"]:
                ck_res[k] = _evaluate_split_bundle(aligned, k, v_fit, v_held, alpha_grid=alpha_grid)
            # Paired D' - B-D deltas per iteration.
            paired: dict[str, Any] = {}
            for it in (2000, 4000):
                bd_k = next(s["key"] for s in aligned["specs"] if _role_of_spec(s) == "B-D" and int(s["iteration"]) == it)
                dp_k = next(s["key"] for s in aligned["specs"] if _role_of_spec(s) == "D'" and int(s["iteration"]) == it)
                paired[f"iter_{it}"] = {
                    "dp_key": dp_k,
                    "bd_key": bd_k,
                    "heldout_ridge_delta": _paired_delta(ck_res[dp_k]["heldout"]["ridge_probe"], ck_res[bd_k]["heldout"]["ridge_probe"]),
                    "fit_ridge_delta": _paired_delta(ck_res[dp_k]["fit"]["ridge_probe"], ck_res[bd_k]["fit"]["ridge_probe"]),
                }
            primary_views[vname] = {
                "n_fit_samples": int(v_fit.size),
                "n_heldout_samples": int(v_held.size),
                "n_fit_episodes": _count_unique_eps(aligned["pool_name"], aligned["episode_uid"], v_fit),
                "n_heldout_episodes": _count_unique_eps(aligned["pool_name"], aligned["episode_uid"], v_held),
                "checkpoints": ck_res,
                "paired_dp_minus_bd": paired,
            }

        # Secondary split: LOCO 8-fold CV on pooled.
        loco_ck: dict[str, Any] = {}
        for k in aligned["checkpoint_keys"]:
            loco_ck[k] = _evaluate_loco_cv(aligned, k, alpha_grid=alpha_grid)
        loco_paired: dict[str, Any] = {}
        for it in (2000, 4000):
            bd_k = next(s["key"] for s in aligned["specs"] if _role_of_spec(s) == "B-D" and int(s["iteration"]) == it)
            dp_k = next(s["key"] for s in aligned["specs"] if _role_of_spec(s) == "D'" and int(s["iteration"]) == it)
            loco_paired[f"iter_{it}"] = {
                "dp_key": dp_k,
                "bd_key": bd_k,
                "macro_ridge_delta": _paired_delta(loco_ck[dp_k]["macro_mean"]["ridge_probe"], loco_ck[bd_k]["macro_mean"]["ridge_probe"]),
            }

        seeds_out[str(seed)] = {
            "seed": int(seed),
            "checkpoint_keys": aligned["checkpoint_keys"],
            "input_latents": {
                k: {
                    "latents_pt": loaded_by_key[k]["latents_pt"],
                    "latents_pt_sha256": loaded_by_key[k]["latents_pt_sha256"],
                    "meta_verified": bool(loaded_by_key[k]["meta_verified"]),
                }
                for k in aligned["checkpoint_keys"]
            },
            "train8_check": aligned["train8_check"],
            "deduplication": aligned["dedup"],
            "primary_split_meta": {
                "method": "stratified_episode_disjoint_70_30_per_pool_and_clip",
                "split_hash_prefix": split["split_hash_prefix"],
                "train_fraction": split["train_fraction"],
                "episode_overlap_count": split["episode_overlap_count"],
                "fit_episode_count": split["fit_episode_count"],
                "heldout_episode_count": split["heldout_episode_count"],
                "warnings": split["warnings"],
                "strata": split["strata"],
            },
            "primary_views": primary_views,
            "secondary_loco_cv": {
                "method": "leave_one_clip_out_8fold_cv_on_pooled",
                "checkpoints": loco_ck,
                "paired_dp_minus_bd": loco_paired,
            },
        }

    # Preregistered T0 criterion check (iter 4000, pooled view, heldout split, both seeds).
    crit_per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        pv = seeds_out[str(seed)]["primary_views"]["pooled"]
        p4000 = pv["paired_dp_minus_bd"]["iter_4000"]
        hd = p4000["heldout_ridge_delta"]
        dp_h = pv["checkpoints"][p4000["dp_key"]]["heldout"]
        ov_rel = hd["overall_mae_m"]["rel_pct"]
        ed_rel = hd["edge_mae_m"]["rel_pct"]
        dp_ov = dp_h["ridge_probe"]["overall_mae_m"]
        z_ov = dp_h["baseline_const_zero"]["overall_mae_m"]
        m_ov = dp_h["baseline_fit_mean"]["overall_mae_m"]
        pass_ov = (ov_rel is not None) and (ov_rel <= PREREG_REL_IMPROVEMENT_THRESHOLD_PCT)
        pass_ed = (ed_rel is not None) and (ed_rel <= PREREG_REL_IMPROVEMENT_THRESHOLD_PCT)
        beats_zero = (dp_ov is not None and z_ov is not None and dp_ov < z_ov)
        beats_mean = (dp_ov is not None and m_ov is not None and dp_ov < m_ov)
        crit_per_seed[str(seed)] = {
            "dp_key": p4000["dp_key"],
            "bd_key": p4000["bd_key"],
            "overall_mae_m_rel_pct": ov_rel,
            "edge_mae_m_rel_pct": ed_rel,
            "overall_pass_le_minus_5pct": bool(pass_ov),
            "edge_pass_le_minus_5pct": bool(pass_ed),
            "dp_beats_const_zero_overall": bool(beats_zero),
            "dp_beats_fit_mean_overall": bool(beats_mean),
            "seed_pass": bool(pass_ov and pass_ed and beats_zero and beats_mean),
        }

    both_pass = all(v["seed_pass"] for v in crit_per_seed.values())
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "source": source_label,
        "cpu_only": True,
        "allowed_motion_ids": list(C.TRAIN8),
        "forbidden_heldout_motion_ids": list(C.UNSEEN4),
        "model_config": {
            "model": "closed_form_ridge_svd_float64_unpenalized_intercept",
            "feature": "z_recon (N, 64)",
            "target_norm": "aux_height_tgt / 0.25 (N, 63)",
            "target_scale_m": float(C.HEIGHT_TARGET_SCALE_M),
            "edge_threshold_m": float(C.EDGE_THRESHOLD_M),
            "tracker_grid_yx": list(C.TRACKER_GRID_YX),
            "alpha_grid": [float(a) for a in alpha_grid],
            "standardization": "fit_split_only_ddof0_std_min_1e-6",
            "inner_cv": f"up_to_{INNER_CV_FOLDS}fold_GroupKFold_by_pool_episode_uid_on_fit_only",
        },
        "preregistered_criterion_check": {
            "criterion": "T2-Probe iter 4000 pooled heldout: D' vs B-D relative MAE <= -5.0% for BOTH overall and edge on BOTH seeds 42 and 43, beating const_zero and fit_mean baselines",
            "threshold_rel_pct": PREREG_REL_IMPROVEMENT_THRESHOLD_PCT,
            "per_seed": crit_per_seed,
            "both_seeds_pass": bool(both_pass),
        },
        "seeds": seeds_out,
    }
    nonfinite = _find_nonfinite(result)
    if nonfinite:
        raise FloatingPointError(f"non-finite values in probe result: {nonfinite[:10]}")
    result["finite_all"] = True
    return result


# --------------------------------------------------------------------------- markdown rendering
def _fmt(val: float | None, digits: int = 4) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:+.2f}%"


def render_markdown(res: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Phase 3C T2 Offline Linear/Ridge Geometry Probe",
        "",
        f"- **Schema**: `{res['schema_version']}`",
        f"- **Generated at**: `{res['generated_at']}`",
        f"- **Source**: `{res['source']}` (CPU-only, float64 SVD Ridge, Train-8 only)",
        f"- **Alpha grid**: `{res['model_config']['alpha_grid']}`",
        f"- **All finite**: `{res.get('finite_all')}`",
        "",
        "## Preregistered Criterion Check (T2-Probe @ iter 4000, pooled heldout)",
        "",
        "| Seed | Pair | Overall Δ% | Edge Δ% | Overall ≤ -5% | Edge ≤ -5% | Beats Zero | Beats Mean | Seed Pass |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    crit = res["preregistered_criterion_check"]
    for sk, cv in crit["per_seed"].items():
        lines.append(
            f"| {sk} | `{cv['dp_key']}` vs `{cv['bd_key']}` | {_fmt_pct(cv['overall_mae_m_rel_pct'])} | {_fmt_pct(cv['edge_mae_m_rel_pct'])} "
            f"| {cv['overall_pass_le_minus_5pct']} | {cv['edge_pass_le_minus_5pct']} | {cv['dp_beats_const_zero_overall']} | {cv['dp_beats_fit_mean_overall']} | **{cv['seed_pass']}** |"
        )
    lines.extend(["", f"**Both seeds pass T2-Probe criterion**: `{crit['both_seeds_pass']}`", ""])

    for sk, sd in res["seeds"].items():
        dd = sd["deduplication"]
        sm = sd["primary_split_meta"]
        lines.extend([
            f"## Seed {sk}",
            "",
            f"- **Deduplication**: raw `{dd['raw_count']}` → dedup `{dd['dedup_count']}` (removed `{dd['duplicates_removed']}`, `{dd['duplicate_rate']*100:.2f}%`); identical across `{dd['identical_across_checkpoints']}`",
            f"- **Primary Split**: `{sm['method']}`, overlap=`{sm['episode_overlap_count']}`, fit_eps=`{sm['fit_episode_count']}`, heldout_eps=`{sm['heldout_episode_count']}`",
        ])
        if sm["warnings"]:
            lines.append(f"- **Split Warnings**: `{sm['warnings']}`")
        lines.append("")

        for vname in VIEWS:
            pv = sd["primary_views"][vname]
            lines.extend([
                f"### Primary Split — View: `{vname}` (fit `{pv['n_fit_samples']}`/{pv['n_fit_episodes']}ep, heldout `{pv['n_heldout_samples']}`/{pv['n_heldout_episodes']}ep)",
                "",
                "| Checkpoint | α* | Split | Ridge Overall (m) | Ridge Flat (m) | Ridge Edge (m) | Ridge R² (O/F/E) | Zero (m) | Fit-Mean (m) | D' Trained NL Head (m)* |",
                "| :--- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
            ])
            for k in sd["checkpoint_keys"]:
                ck = pv["checkpoints"][k]
                for sp_name in ("heldout", "fit"):
                    sp = ck[sp_name]
                    rp = sp["ridge_probe"]
                    zr = sp["baseline_const_zero"]
                    fm = sp["baseline_fit_mean"]
                    nl = sp["trained_nonlinear_height_head"]
                    nl_str = "—" if nl is None else f"{_fmt(nl['overall_mae_m'])} / {_fmt(nl['edge_mae_m'])}"
                    r2_str = f"{_fmt(rp['r2_overall'], 3)} / {_fmt(rp['r2_flat'], 3)} / {_fmt(rp['r2_edge'], 3)}"
                    lines.append(
                        f"| `{k}` | `{ck['selected_alpha']:g}` | {sp_name} | {_fmt(rp['overall_mae_m'])} | {_fmt(rp['flat_mae_m'])} | {_fmt(rp['edge_mae_m'])} | {r2_str} | {_fmt(zr['overall_mae_m'])} | {_fmt(fm['overall_mae_m'])} | {nl_str} |"
                    )
            lines.extend(["", "| Pair (heldout Ridge D' − B-D) | Overall Δ (m / %) | Flat Δ (m / %) | Edge Δ (m / %) |", "| :--- | ---: | ---: | ---: |"])
            for itk, pinfo in pv["paired_dp_minus_bd"].items():
                hd = pinfo["heldout_ridge_delta"]
                lines.append(
                    f"| `{pinfo['dp_key']}` − `{pinfo['bd_key']}` | {_fmt(hd['overall_mae_m']['delta'])} ({_fmt_pct(hd['overall_mae_m']['rel_pct'])}) "
                    f"| {_fmt(hd['flat_mae_m']['delta'])} ({_fmt_pct(hd['flat_mae_m']['rel_pct'])}) "
                    f"| {_fmt(hd['edge_mae_m']['delta'])} ({_fmt_pct(hd['edge_mae_m']['rel_pct'])}) |"
                )
            lines.extend(["", "_* `D' Trained NL Head` is D's own trained nonlinear `height_head(z_recon)` (overall / edge MAE in m), shown separately for reference only and never mixed into the common linear Ridge probe._", ""])

        # Per-clip Train-8 breakdown at iter 4000 pooled heldout.
        pv_pool = sd["primary_views"]["pooled"]
        lines.extend(["### Per-Clip Train-8 Heldout Breakdown (`pooled`, iter 4000)", "", "| Clip | Samples (ep) | B-D Ridge O/F/E (m) | D' Ridge O/F/E (m) | Zero O (m) | D' NL Head O/E (m)* |", "| ---: | ---: | :--- | :--- | ---: | :--- |"])
        p4000 = pv_pool["paired_dp_minus_bd"]["iter_4000"]
        bd_pc = pv_pool["checkpoints"][p4000["bd_key"]]["heldout_per_clip"]
        dp_pc = pv_pool["checkpoints"][p4000["dp_key"]]["heldout_per_clip"]
        for cid in C.TRAIN8:
            bc = bd_pc[str(cid)]
            dc = dp_pc[str(cid)]
            br, dr = bc["ridge_probe"], dc["ridge_probe"]
            nl = dc["trained_nonlinear_height_head"]
            nl_s = "—" if nl is None else f"{_fmt(nl['overall_mae_m'])} / {_fmt(nl['edge_mae_m'])}"
            lines.append(
                f"| {cid} | {dc['n_samples']} ({dc['n_episodes']}) | {_fmt(br['overall_mae_m'])} / {_fmt(br['flat_mae_m'])} / {_fmt(br['edge_mae_m'])} "
                f"| {_fmt(dr['overall_mae_m'])} / {_fmt(dr['flat_mae_m'])} / {_fmt(dr['edge_mae_m'])} | {_fmt(dc['baseline_const_zero']['overall_mae_m'])} | {nl_s} |"
            )
        lines.append("")

        # Secondary LOCO CV macro summary.
        loco = sd["secondary_loco_cv"]
        lines.extend(["### Secondary Split — LOCO 8-Fold CV (`pooled`, macro mean across Train-8 clips)", "", "| Checkpoint | Clips | Ridge Overall (m) | Ridge Flat (m) | Ridge Edge (m) | Zero (m) | Fit-Mean (m) | D' NL Head (m)* |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k in sd["checkpoint_keys"]:
            mm = loco["checkpoints"][k]["macro_mean"]
            rp, zr, fm, nl = mm["ridge_probe"], mm["baseline_const_zero"], mm["baseline_fit_mean"], mm["trained_nonlinear_height_head"]
            nl_s = "—" if nl is None else f"{_fmt(nl['overall_mae_m'])} / {_fmt(nl['edge_mae_m'])}"
            lines.append(
                f"| `{k}` | {rp['n_clips'] if rp else 0} | {_fmt(rp['overall_mae_m'] if rp else None)} | {_fmt(rp['flat_mae_m'] if rp else None)} | {_fmt(rp['edge_mae_m'] if rp else None)} "
                f"| {_fmt(zr['overall_mae_m'] if zr else None)} | {_fmt(fm['overall_mae_m'] if fm else None)} | {nl_s} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- synthetic generator (self-test / unit tests)
def generate_synthetic_latents_dir(
    out_root: Path,
    *,
    rng_seed: int = 2027,
    samples_per_batch: int = 128,
    episodes_per_clip_per_pool: int = 6,
    duplicate_pairs_per_pool: int = 6,
    dp_noise_std: float = 0.08,
    bd_noise_std: float = 0.35,
    inject_unseen_clip: int | None = None,
) -> Path:
    """Create a complete synthetic 8-checkpoint `latents/` directory matching `phase3c_frozen_latents_v1`."""
    rng = np.random.default_rng(rng_seed)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        # Shared ground-truth clip/terrain/episode geometry for this seed.
        true_proj = rng.normal(0.0, 0.25, size=(LATENT_DIM, TARGET_DIM))
        clip_profiles = rng.normal(0.0, 0.30, size=(len(C.TRAIN8), TARGET_DIM))
        # Inject sharp steps (>0.05 m) so both flat and edge cells are well-populated.
        for ci in range(len(C.TRAIN8)):
            grid = clip_profiles[ci].reshape(*C.TRACKER_GRID_YX)
            grid[:, 4:] += 0.14 * (1 if ci % 2 == 0 else -1)
            clip_profiles[ci] = grid.reshape(-1)

        pool_specs = [
            (f"pool_s{seed}_from_B", "from_B"),
            (f"pool_s{seed}_from_Dp", "from_Dp"),
        ]
        shared_batches: list[dict[str, Any]] = []
        z_true_batches: list[np.ndarray] = []
        next_uid = seed * 10000

        for pool_idx, (pool_name, kind) in enumerate(pool_specs):
            # Build episode pools per clip so every clip has multiple distinct episodes.
            clip_uids: dict[int, list[int]] = {}
            for cid in C.TRAIN8:
                uids = list(range(next_uid, next_uid + episodes_per_clip_per_pool))
                next_uid += episodes_per_clip_per_pool
                clip_uids[cid] = uids

            pool_rows: list[dict[str, Any]] = []
            for bi, bseed in enumerate(C.BATCH_SEEDS):
                clip_arr = np.empty(samples_per_batch, dtype=np.int64)
                terrain_arr = np.empty(samples_per_batch, dtype=np.int64)
                env_arr = np.empty(samples_per_batch, dtype=np.int64)
                step_arr = np.empty(samples_per_batch, dtype=np.int64)
                uid_arr = np.empty(samples_per_batch, dtype=np.int64)
                delay_arr = rng.integers(0, 2, size=samples_per_batch, dtype=np.int64)
                done_arr = np.zeros(samples_per_batch, dtype=np.bool_)
                win_idx = np.arange(samples_per_batch, dtype=np.int64) // 8
                s_step = np.arange(samples_per_batch, dtype=np.int64) % 8

                z_true = rng.normal(0.0, 1.0, size=(samples_per_batch, LATENT_DIM))
                aux_m = np.empty((samples_per_batch, TARGET_DIM), dtype=np.float64)
                for r in range(samples_per_batch):
                    c_idx = (r + bi) % len(C.TRAIN8)
                    cid = C.TRAIN8[c_idx]
                    uid = clip_uids[cid][(r // len(C.TRAIN8) + bi) % len(clip_uids[cid])]
                    clip_arr[r] = cid
                    terrain_arr[r] = cid + 1000
                    env_arr[r] = (uid * 7 + r) % 1024
                    step_arr[r] = 10 + (r // 2) + bi * 100 + pool_idx * 1000
                    uid_arr[r] = uid
                    aux_m[r] = (z_true[r] @ true_proj + clip_profiles[c_idx]) * 0.12 + rng.normal(0.0, 0.005, size=TARGET_DIM)

                if inject_unseen_clip is not None and pool_idx == 0 and bi == 0:
                    clip_arr[0] = int(inject_unseen_clip)

                row_dict = {
                    "batch_name": f"{pool_name}_b{bseed}",
                    "pool_name": pool_name,
                    "kind": kind,
                    "batch_seed": int(bseed),
                    "aux_height_tgt": aux_m.astype(np.float32),
                    "clip_id": clip_arr,
                    "terrain_id": terrain_arr,
                    "env_id": env_arr,
                    "ep_step": step_arr,
                    "episode_uid": uid_arr,
                    "depth_delay": delay_arr,
                    "done_at_s1": done_arr,
                    "sample_window_idx": win_idx,
                    "sample_step": s_step,
                    "z_true": z_true,
                }
                pool_rows.append(row_dict)

            # Inject deterministic duplicate rows across batches in this pool.
            for d in range(min(duplicate_pairs_per_pool, samples_per_batch)):
                src_b = pool_rows[0]
                dst_b = pool_rows[-1]
                for f in ("aux_height_tgt", "clip_id", "terrain_id", "env_id", "ep_step", "episode_uid", "depth_delay", "done_at_s1", "z_true"):
                    dst_b[f][d] = src_b[f][d]

            for rd in pool_rows:
                zt = rd.pop("z_true")
                shared_batches.append(rd)
                z_true_batches.append(zt)

        # Emit all 4 checkpoints for this seed with distinct linear signal-to-noise levels.
        for spec in _specs_for_seed(seed):
            role = _role_of_spec(spec)
            it = int(spec["iteration"])
            ck_rng = np.random.default_rng(rng_seed + seed * 100 + it + (1 if role == "D'" else 0))
            rot_q, _ = np.linalg.qr(ck_rng.normal(size=(LATENT_DIM, LATENT_DIM)))
            noise_std = dp_noise_std if role == "D'" else bd_noise_std
            if it == 2000:
                noise_std *= 1.25

            ck_batches = []
            meta_batches = []
            for rd, zt in zip(shared_batches, z_true_batches):
                z_noisy = (zt + ck_rng.normal(0.0, noise_std, size=zt.shape)) @ rot_q
                z_t = torch.from_numpy(z_noisy.astype(np.float32))
                pred_h_t = None
                if role == "D'":
                    aux_np = rd["aux_height_tgt"].astype(np.float64)
                    pred_h_np = aux_np + ck_rng.normal(0.0, 0.015, size=aux_np.shape)
                    pred_h_t = torch.from_numpy(pred_h_np.astype(np.float32))

                b_dict = {
                    "batch_name": rd["batch_name"],
                    "pool_name": rd["pool_name"],
                    "kind": rd["kind"],
                    "batch_seed": rd["batch_seed"],
                    "z_recon": z_t,
                    "pred_h_trained": pred_h_t,
                    "aux_height_tgt": torch.from_numpy(rd["aux_height_tgt"].copy()),
                    "clip_id": torch.from_numpy(rd["clip_id"].copy()),
                    "terrain_id": torch.from_numpy(rd["terrain_id"].copy()),
                    "env_id": torch.from_numpy(rd["env_id"].copy()),
                    "ep_step": torch.from_numpy(rd["ep_step"].copy()),
                    "episode_uid": torch.from_numpy(rd["episode_uid"].copy()),
                    "depth_delay": torch.from_numpy(rd["depth_delay"].copy()),
                    "done_at_s1": torch.from_numpy(rd["done_at_s1"].copy()),
                    "sample_window_idx": torch.from_numpy(rd["sample_window_idx"].copy()),
                    "sample_step": torch.from_numpy(rd["sample_step"].copy()),
                }
                ck_batches.append(b_dict)
                meta_batches.append({
                    "batch_name": rd["batch_name"],
                    "pool_name": rd["pool_name"],
                    "kind": rd["kind"],
                    "batch_seed": rd["batch_seed"],
                    "z_recon_shape": list(z_t.shape),
                    "z_recon_sha256": C.tensor_bundle_digest({"z_recon": z_t}),
                    "pred_h_trained_shape": None if pred_h_t is None else list(pred_h_t.shape),
                    "pred_h_trained_sha256": None if pred_h_t is None else C.tensor_bundle_digest({"pred_h_trained": pred_h_t}),
                })

            ck_dir = out_root / C.safe_checkpoint_dirname(spec)
            ck_dir.mkdir(parents=True, exist_ok=True)
            lat_path = ck_dir / "latents.pt"
            payload = {
                "schema_version": "phase3c_frozen_latents_v1",
                "checkpoint_key": spec["key"],
                "arm": spec["arm"],
                "arm_slug": spec["arm_slug"],
                "iteration": it,
                "train_seed": seed,
                "aux_height_weight": float(spec["aux_height_weight"]),
                "batches": ck_batches,
            }
            C.atomic_torch_save(lat_path, payload)
            meta_payload = {
                "schema_version": "phase3c_frozen_latents_meta_v1",
                "checkpoint_key": spec["key"],
                "latents_pt": str(lat_path),
                "latents_pt_sha256": C.sha256_file(lat_path),
                "batches": meta_batches,
                "generated_at": _utc_iso(),
            }
            C.atomic_write_json(ck_dir / "meta.json", meta_payload, stop_at=out_root)

    return out_root


def load_all_checkpoints(latents_root: Path | None = None, *, verify_meta: bool = True) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for spec in C.CHECKPOINT_SPECS:
        loaded[spec["key"]] = load_checkpoint_latents(spec, latents_root=latents_root, verify_meta=verify_meta)
    return loaded


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pure-CPU offline linear/Ridge geometry probe for Phase 3C.")
    ap.add_argument("--latents-root", type=Path, default=None, help="Override experiments/phase3c/latents root directory.")
    ap.add_argument("--out-json", type=Path, default=None, help="Output JSON path (defaults to T2_probe_wm/t2_ridge_probe.json for real runs).")
    ap.add_argument("--out-md", type=Path, default=None, help="Output Markdown path (defaults to T2_probe_wm/t2_ridge_probe.md for real runs).")
    ap.add_argument("--no-verify-meta", action="store_true", help="Skip meta.json SHA/digest verification.")
    ap.add_argument("--synthetic-self-test", action="store_true", help="Generate temporary synthetic latents and run full pipeline in CPU memory.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        # Keep this script strictly CPU-only even if caller forgot to mask CUDA.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if args.synthetic_self_test:
        with tempfile.TemporaryDirectory(prefix="p3c_ridge_selftest_") as td:
            syn_root = generate_synthetic_latents_dir(Path(td) / "latents")
            loaded = load_all_checkpoints(latents_root=syn_root, verify_meta=True)
            res = run_probe_from_loaded(loaded, source_label="synthetic_self_test")
            md = render_markdown(res)
            if args.out_json is not None:
                C.atomic_write_json(args.out_json, res, stop_at=args.out_json.parent)
            if args.out_md is not None:
                args.out_md.parent.mkdir(parents=True, exist_ok=True)
                args.out_md.write_text(md, encoding="utf-8")
            print(json.dumps({
                "synthetic_self_test": True,
                "finite_all": res["finite_all"],
                "both_seeds_pass": res["preregistered_criterion_check"]["both_seeds_pass"],
                "seed42_dedup": res["seeds"]["42"]["deduplication"]["dedup_count"],
                "seed43_dedup": res["seeds"]["43"]["deduplication"]["dedup_count"],
            }, indent=2))
            return 0

    out_json = args.out_json or DEFAULT_OUT_JSON
    out_md = args.out_md or DEFAULT_OUT_MD
    loaded = load_all_checkpoints(latents_root=args.latents_root, verify_meta=not args.no_verify_meta)
    res = run_probe_from_loaded(loaded, source_label="real_frozen_latents")
    md = render_markdown(res)
    C.atomic_write_json(out_json, res)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "out_json": str(out_json),
        "out_md": str(out_md),
        "finite_all": res["finite_all"],
        "both_seeds_pass": res["preregistered_criterion_check"]["both_seeds_pass"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
