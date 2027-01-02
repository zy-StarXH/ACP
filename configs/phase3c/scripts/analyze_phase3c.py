#!/usr/bin/env python3
"""Phase 3C Task T3-C: Strict Preregistered Adjudication, Tables, Figures & Manifest.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`,
Matplotlib `Agg` backend). Reads frozen Phase 3C protocol (`v1_2`), lock,
repeat control, budget ledger, T1 gradient diagnostics, T2 WM validity,
T2 Ridge probe, and failure-episode forensics; writes ONLY inside
`artifacts/phase3c/T3_analysis/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# Enforce CPU-only & Agg backend before importing matplotlib.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# --------------------------------------------------------------------------- paths & constants
REPO_ROOT = Path(__file__).resolve().parents[3]
P3C_ROOT = REPO_ROOT / "artifacts" / "phase3c"
DEFAULT_OUT_DIR = P3C_ROOT / "T3_analysis"

BRANCH_A = "PROPOSE_SINGLE_LOWER_WEIGHT_CANDIDATE"
BRANCH_B = "STOP_IR_TUNING_AND_PIVOT_TO_DELIVERABLE"

SEEDS = (42, 43)
ITERS = (2000, 4000)
POOLS = ("pooled", "from_B", "from_Dp")
CHECKPOINT_ORDER = (
    "B42-D_2000",
    "B42-D_4000",
    "D'42_2000",
    "D'42_4000",
    "B43-D_2000",
    "B43-D_4000",
    "D'43_2000",
    "D'43_4000",
)
TRAIN8 = (636, 310, 621, 812, 45, 831, 846, 62)
WM_PHYS_METRICS = (
    "pelvis_pos_l2_m",
    "pelvis_rot_l2_rad",
    "lin_vel_l2_mps",
    "ang_vel_l2_radps",
    "joint_q_mae_rad",
    "joint_qd_mae_radps",
)


# --------------------------------------------------------------------------- utilities
def utc_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def is_finite_num(x: Any) -> bool:
    if isinstance(x, bool) or x is None:
        return False
    if isinstance(x, (int, float)):
        return math.isfinite(float(x))
    return False


def find_nonfinite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(find_nonfinite(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj}")
    return bad


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    bad = find_nonfinite(payload)
    if bad:
        raise FloatingPointError(f"Refusing to write non-finite JSON to {path}: {bad[:10]}")
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, text)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            clean = {}
            for k in fieldnames:
                v = row.get(k)
                if isinstance(v, float) and not math.isfinite(v):
                    raise FloatingPointError(f"Non-finite CSV value in {path.name} col {k}: {v}")
                clean[k] = "" if v is None else v
            writer.writerow(clean)
    os.replace(tmp, path)


def fmt_num(v: Any, digits: int = 4) -> str:
    if not is_finite_num(v):
        return "—"
    return f"{float(v):.{digits}f}"


def fmt_pct(v: Any, digits: int = 2) -> str:
    if not is_finite_num(v):
        return "—"
    return f"{float(v):+.{digits}f}%"


def rel_pct(val: Any, ref: Any, zero_denom_thr: float = 1e-12) -> tuple[float | None, str | None]:
    """Compute 100 * (val - ref) / ref with explicit missing/non-finite/zero-denom guard."""
    if not is_finite_num(val) or not is_finite_num(ref):
        return None, "missing_or_nonfinite"
    r = float(ref)
    if r <= zero_denom_thr:
        return None, f"denom_le_{zero_denom_thr}"
    out = 100.0 * (float(val) - r) / r
    if not math.isfinite(out):
        return None, "nonfinite_result"
    return out, None


def nearest_log_grid(
    weight: float | None,
    grid: Sequence[float] = (0.01, 0.02, 0.05, 0.1, 0.2),
    tie_tol: float = 1e-12,
) -> float | None:
    """Snap positive weight to nearest grid value in log-space; exact ties choose lower."""
    if not is_finite_num(weight) or float(weight) <= 0.0:
        return None
    g_sorted = sorted(float(x) for x in grid if is_finite_num(x) and float(x) > 0.0)
    if not g_sorted:
        return None
    lw = math.log(float(weight))
    best_g = g_sorted[0]
    best_d = abs(lw - math.log(best_g))
    for g in g_sorted[1:]:
        d = abs(lw - math.log(g))
        if d < best_d - tie_tol:
            best_d = d
            best_g = g
        # Ties (|d - best_d| <= tie_tol) keep the earlier (lower) g.
    return float(best_g)


def compute_weight_derivation(
    r42: float | None,
    r43: float | None,
    grid: Sequence[float],
    label: str,
) -> dict[str, Any]:
    if not (is_finite_num(r42) and is_finite_num(r43) and float(r42) > 0.0 and float(r43) > 0.0):
        return {
            "label": label,
            "r_s42": float(r42) if is_finite_num(r42) else None,
            "r_s43": float(r43) if is_finite_num(r43) else None,
            "r_geo": None,
            "w_exact_inv_r_geo": None,
            "w_log_grid": None,
            "valid": False,
        }
    r_geo = math.sqrt(float(r42) * float(r43))
    w_exact = 1.0 / r_geo
    w_grid = nearest_log_grid(w_exact, grid)
    return {
        "label": label,
        "r_s42": float(r42),
        "r_s43": float(r43),
        "r_geo": float(r_geo),
        "w_exact_inv_r_geo": float(w_exact),
        "w_log_grid": float(w_grid) if w_grid is not None else None,
        "valid": True,
    }


def _dict_stats(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Cannot summarize empty or non-finite array")
    q10, q25, q50, q75, q90 = [float(x) for x in np.percentile(arr, [10, 25, 50, 75, 90])]
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "p10": q10,
        "p25": q25,
        "p50": q50,
        "p75": q75,
        "p90": q90,
        "max": float(arr.max()),
        "iqr": float(q75 - q25),
    }


# --------------------------------------------------------------------------- extraction helpers
def extract_t1_summary_metric(t1_data: Mapping[str, Any], ck_key: str, pool: str, metric_key: str) -> dict[str, Any] | None:
    ck = t1_data["checkpoints"].get(ck_key)
    if ck is None:
        return None
    return ck["summary"][pool]["metrics"].get(metric_key)


def extract_t1_batch_values(t1_data: Mapping[str, Any], ck_key: str, pool: str, getter) -> list[float]:
    ck = t1_data["checkpoints"][ck_key]
    vals: list[float] = []
    for b in ck["batches"]:
        if pool != "pooled" and b["kind"] != pool:
            continue
        v = getter(b)
        if is_finite_num(v):
            vals.append(float(v))
    return vals


def extract_wm_pool_scalar(wm_data: Mapping[str, Any], ck_key: str, pool: str, metric: str) -> float | None:
    ck = wm_data["checkpoints"].get(ck_key)
    if ck is None:
        return None
    p = ck["summary"][pool]
    if metric == "recon_l1":
        return p["recon_l1"]["mean"]
    if metric == "wm_dynamics_loss":
        return p["wm_physical_error"]["wm_dynamics_loss"]["mean"]
    if metric == "contact_bce":
        return p["contact"]["contact_bce"]["masked_mean"]["mean"]
    if metric == "contact_bce_runner_exact":
        return p["contact"]["runner_bce_exact"]["mean"]
    if metric == "e_last_masked_mean":
        return p["wm_physical_error"]["e_last_masked_mean"]["mean"]
    raise ValueError(f"Unknown WM scalar metric: {metric}")


def verify_wm_means_match_batches(wm_data: Mapping[str, Any]) -> dict[str, float]:
    """Cross-check summary means against direct batch arithmetic means."""
    max_diff: dict[str, float] = {"recon_l1": 0.0, "wm_dynamics_loss": 0.0, "contact_bce": 0.0}
    for ck_key, ck in wm_data["checkpoints"].items():
        for pool in POOLS:
            bs = [b for b in ck["batches"] if pool == "pooled" or b["kind"] == pool]
            r_mean = float(np.mean([b["recon_l1"] for b in bs]))
            d_mean = float(np.mean([b["wm_physical_error"]["wm_dynamics_loss"] for b in bs]))
            c_mean = float(np.mean([b["contact"]["contact_bce"]["masked_mean"] for b in bs]))
            max_diff["recon_l1"] = max(max_diff["recon_l1"], abs(r_mean - extract_wm_pool_scalar(wm_data, ck_key, pool, "recon_l1")))
            max_diff["wm_dynamics_loss"] = max(max_diff["wm_dynamics_loss"], abs(d_mean - extract_wm_pool_scalar(wm_data, ck_key, pool, "wm_dynamics_loss")))
            max_diff["contact_bce"] = max(max_diff["contact_bce"], abs(c_mean - extract_wm_pool_scalar(wm_data, ck_key, pool, "contact_bce")))
    return max_diff


# --------------------------------------------------------------------------- strict decision adjudication
def adjudicate_decision(
    *,
    protocol: Mapping[str, Any],
    t1_metrics: Mapping[str, Any],
    wm_metrics: Mapping[str, Any],
    probe_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate exact verbatim `preregistered_protocol_p3c.json` (`v1_2`) criteria.

    Args:
        protocol: Full parsed `preregistered_protocol_p3c.json`.
        t1_metrics: Dict indexed by `(seed, iter)` -> `{
            "R_raw_pooled_med": float|None,
            "R_raw_from_B_med": float|None,
            "R_raw_from_Dp_med": float|None,
            "R_adam_pooled_med": float|None,
            "R_adam_from_B_med": float|None,
            "R_adam_from_Dp_med": float|None,
            "R_raw_conv_pooled_med": float|None,
        }` (keys can also be string `"{seed}_{iter}"`).
        wm_metrics: Dict indexed by `str(seed)` -> `{pool: {metric: {"dp": float|None, "b": float|None}}}`.
        probe_metrics: Dict indexed by `str(seed)` -> `{pool: {
            "dp_ridge": {"overall_mae_m": ..., "edge_mae_m": ...},
            "bd_ridge": {"overall_mae_m": ..., "edge_mae_m": ...},
            "const_zero": {"overall_mae_m": ..., "edge_mae_m": ...},
            "fit_mean": {"overall_mae_m": ..., "edge_mae_m": ...},
        }}`.
    """
    crit = protocol["preregistered_decision_criteria"]["criteria_for_branch_a"]
    zero_thr = float(crit["zero_denom_threshold"])
    r_raw_min = float(crit["t1_persistent_raw_grad_ratio_min"])
    r_adam_min = float(crit["t1_persistent_adam_precond_ratio_min"])
    r_adam_pool_min = float(crit["t1_per_pool_adam_precond_ratio_min"])
    wm_specs = list(crit["t2_wm_same_endpoint_both_seeds_or"])
    p_edge_thr = -float(crit["t2_probe_heldout_edge_mae_rel_improvement_min_pct"])
    p_ov_thr = -float(crit["t2_probe_heldout_overall_mae_rel_improvement_min_pct"])
    p_base_thr = -float(crit["t2_probe_beat_both_baselines_rel_min_pct"])
    grid = [float(x) for x in crit["candidate_weight_grid"]]

    veto_reasons: list[str] = []
    rows: list[dict[str, Any]] = []

    def _add_row(
        cid: str,
        domain: str,
        description: str,
        threshold_str: str,
        s42_val: Any,
        s43_val: Any,
        s42_pass: bool,
        s43_pass: bool,
        unit: str = "",
        note: str = "",
    ) -> None:
        rows.append({
            "criterion_id": cid,
            "domain": domain,
            "description": description,
            "unit": unit,
            "threshold": threshold_str,
            "s42_value": round(float(s42_val), 6) if is_finite_num(s42_val) else None,
            "s43_value": round(float(s43_val), 6) if is_finite_num(s43_val) else None,
            "s42_pass": bool(s42_pass),
            "s43_pass": bool(s43_pass),
            "overall_pass": bool(s42_pass and s43_pass),
            "note": note,
        })

    # -------------------- C1: T1 Persistent Late Aux Gradient Dominance --------------------
    c1_checks: dict[str, bool] = {}
    c1_details: dict[str, Any] = {}
    for it in crit["t1_checkpoints_required"]:
        for field, thr, label in (
            ("R_raw_pooled_med", r_raw_min, f"C1_iter{it}_R_raw_pooled"),
            ("R_adam_pooled_med", r_adam_min, f"C1_iter{it}_R_adam_pooled"),
            ("R_adam_from_B_med", r_adam_pool_min, f"C1_iter{it}_R_adam_from_B"),
            ("R_adam_from_Dp_med", r_adam_pool_min, f"C1_iter{it}_R_adam_from_Dp"),
        ):
            vals: dict[int, float | None] = {}
            passes: dict[int, bool] = {}
            for s in SEEDS:
                rec = t1_metrics.get(f"{s}_{it}")
                v = None if rec is None else rec.get(field)
                if not is_finite_num(v):
                    veto_reasons.append(f"missing_or_nonfinite:{label}_s{s}")
                    vals[s] = None
                    passes[s] = False
                else:
                    vals[s] = float(v)
                    passes[s] = bool(float(v) >= thr)
            c1_checks[label] = bool(passes[42] and passes[43])
            c1_details[label] = {"threshold": thr, "s42": vals[42], "s43": vals[43], "s42_pass": passes[42], "s43_pass": passes[43], "pass": c1_checks[label]}
            _add_row(
                label,
                "C1_T1_grads",
                f"D'@{it} {field} >= {thr:.1f}",
                f">= {thr:.1f}",
                vals[42],
                vals[43],
                passes[42],
                passes[43],
                unit="ratio",
            )
    c1_pass = all(c1_checks.values())

    # -------------------- C2: T2-WM Paired Degradation at iter 4000 --------------------
    c2_endpoints: dict[str, Any] = {}
    for idx, spec in enumerate(wm_specs, start=1):
        metric = str(spec["metric"])
        thr_pct = float(spec["rel_increase_min_pct"])
        eid = f"W{idx}"
        per_seed: dict[str, Any] = {}
        for s in SEEDS:
            sk = str(s)
            p_res: dict[str, Any] = {}
            for pool in POOLS:
                rec = wm_metrics.get(sk, {}).get(pool, {}).get(metric, {})
                dp_v = rec.get("dp")
                b_v = rec.get("b")
                rp, err = rel_pct(dp_v, b_v, zero_denom_thr=zero_thr)
                if err is not None:
                    veto_reasons.append(f"{err}:C2_{eid}_{metric}_{pool}_s{s}")
                p_res[pool] = {"dp": float(dp_v) if is_finite_num(dp_v) else None, "b": float(b_v) if is_finite_num(b_v) else None, "rel_pct": rp, "error": err}
            pool_ok = (p_res["pooled"]["rel_pct"] is not None) and (p_res["pooled"]["rel_pct"] >= thr_pct)
            fb_ok = (p_res["from_B"]["rel_pct"] is not None) and (p_res["from_B"]["rel_pct"] > 0.0)
            fd_ok = (p_res["from_Dp"]["rel_pct"] is not None) and (p_res["from_Dp"]["rel_pct"] > 0.0)
            per_seed[sk] = {
                "pools": p_res,
                "pooled_pass": bool(pool_ok),
                "from_B_pos": bool(fb_ok),
                "from_Dp_pos": bool(fd_ok),
                "seed_pass": bool(pool_ok and fb_ok and fd_ok),
            }
        ep_pass = bool(per_seed["42"]["seed_pass"] and per_seed["43"]["seed_pass"])
        c2_endpoints[eid] = {"metric": metric, "threshold_pct": thr_pct, "per_seed": per_seed, "pass": ep_pass}
        _add_row(
            f"C2_{eid}_{metric}_pooled",
            "C2_T2_WM",
            f"WM@4000 {metric} pooled (D'-B)/B >= +{thr_pct:.1f}%",
            f">= +{thr_pct:.1f}%",
            per_seed["42"]["pools"]["pooled"]["rel_pct"],
            per_seed["43"]["pools"]["pooled"]["rel_pct"],
            per_seed["42"]["pooled_pass"],
            per_seed["43"]["pooled_pass"],
            unit="pct",
        )
        _add_row(
            f"C2_{eid}_{metric}_from_B_pos",
            "C2_T2_WM",
            f"WM@4000 {metric} from_B (D'-B)/B > 0%",
            "> 0.0%",
            per_seed["42"]["pools"]["from_B"]["rel_pct"],
            per_seed["43"]["pools"]["from_B"]["rel_pct"],
            per_seed["42"]["from_B_pos"],
            per_seed["43"]["from_B_pos"],
            unit="pct",
        )
        _add_row(
            f"C2_{eid}_{metric}_from_Dp_pos",
            "C2_T2_WM",
            f"WM@4000 {metric} from_Dp (D'-B)/B > 0%",
            "> 0.0%",
            per_seed["42"]["pools"]["from_Dp"]["rel_pct"],
            per_seed["43"]["pools"]["from_Dp"]["rel_pct"],
            per_seed["42"]["from_Dp_pos"],
            per_seed["43"]["from_Dp_pos"],
            unit="pct",
        )
    # Same endpoint must pass on BOTH seeds.
    c2_pass = any(ep["pass"] for ep in c2_endpoints.values())

    # -------------------- C3: T2-Probe Retained Geometry Gain at iter 4000 --------------------
    c3_checks: dict[str, bool] = {}
    c3_details: dict[str, Any] = {}

    def _probe_rel_check(cid: str, desc: str, pool: str, ref_name: str, metric: str, thr_pct: float | None, strict_lt: bool = False) -> None:
        vals: dict[int, float | None] = {}
        passes: dict[int, bool] = {}
        for s in SEEDS:
            sk = str(s)
            prec = probe_metrics.get(sk, {}).get(pool, {})
            dp_v = prec.get("dp_ridge", {}).get(metric)
            ref_v = prec.get(ref_name, {}).get(metric)
            rp, err = rel_pct(dp_v, ref_v, zero_denom_thr=zero_thr)
            if err is not None:
                veto_reasons.append(f"{err}:{cid}_s{s}")
                vals[s] = None
                passes[s] = False
            else:
                vals[s] = rp
                if strict_lt:
                    passes[s] = bool(float(dp_v) < float(ref_v))
                else:
                    assert thr_pct is not None
                    passes[s] = bool(rp <= thr_pct)
        ok = bool(passes[42] and passes[43])
        c3_checks[cid] = ok
        c3_details[cid] = {"s42_rel_pct": vals[42], "s43_rel_pct": vals[43], "s42_pass": passes[42], "s43_pass": passes[43], "pass": ok}
        thr_label = "< 0.0% (D'<B)" if strict_lt else f"<= {thr_pct:+.1f}%"
        _add_row(cid, "C3_T2_Probe", desc, thr_label, vals[42], vals[43], passes[42], passes[43], unit="pct")

    _probe_rel_check("C3_pooled_edge_vs_BD", "Probe@4000 pooled heldout edge MAE vs B-D <= -5.0%", "pooled", "bd_ridge", "edge_mae_m", p_edge_thr)
    _probe_rel_check("C3_pooled_overall_vs_BD", "Probe@4000 pooled heldout overall MAE vs B-D <= -5.0%", "pooled", "bd_ridge", "overall_mae_m", p_ov_thr)
    _probe_rel_check("C3_pooled_overall_vs_zero", "Probe@4000 pooled heldout overall MAE vs const_zero <= -5.0%", "pooled", "const_zero", "overall_mae_m", p_base_thr)
    _probe_rel_check("C3_pooled_edge_vs_zero", "Probe@4000 pooled heldout edge MAE vs const_zero <= -5.0%", "pooled", "const_zero", "edge_mae_m", p_base_thr)
    _probe_rel_check("C3_pooled_overall_vs_mean", "Probe@4000 pooled heldout overall MAE vs fit_mean <= -5.0%", "pooled", "fit_mean", "overall_mae_m", p_base_thr)
    _probe_rel_check("C3_pooled_edge_vs_mean", "Probe@4000 pooled heldout edge MAE vs fit_mean <= -5.0%", "pooled", "fit_mean", "edge_mae_m", p_base_thr)
    _probe_rel_check("C3_from_B_overall_lt_BD", "Probe@4000 from_B heldout overall MAE D' < B-D", "from_B", "bd_ridge", "overall_mae_m", None, strict_lt=True)
    _probe_rel_check("C3_from_B_edge_lt_BD", "Probe@4000 from_B heldout edge MAE D' < B-D", "from_B", "bd_ridge", "edge_mae_m", None, strict_lt=True)
    _probe_rel_check("C3_from_Dp_overall_lt_BD", "Probe@4000 from_Dp heldout overall MAE D' < B-D", "from_Dp", "bd_ridge", "overall_mae_m", None, strict_lt=True)
    _probe_rel_check("C3_from_Dp_edge_lt_BD", "Probe@4000 from_Dp heldout edge MAE D' < B-D", "from_Dp", "bd_ridge", "edge_mae_m", None, strict_lt=True)
    c3_pass = all(c3_checks.values())

    all_finite_ok = len(veto_reasons) == 0
    branch_a_pass = bool(c1_pass and c2_pass and c3_pass and all_finite_ok)
    verdict = BRANCH_A if branch_a_pass else BRANCH_B

    # Candidate weight derivation (transparent regardless of verdict, labeled by status!).
    raw_deriv = compute_weight_derivation(
        t1_metrics.get("42_4000", {}).get("R_raw_pooled_med"),
        t1_metrics.get("43_4000", {}).get("R_raw_pooled_med"),
        grid,
        "R_raw_total_pooled_med_4000",
    )
    adam_deriv = compute_weight_derivation(
        t1_metrics.get("42_4000", {}).get("R_adam_pooled_med"),
        t1_metrics.get("43_4000", {}).get("R_adam_pooled_med"),
        grid,
        "R_adam_precond_total_pooled_med_4000",
    )
    conv_deriv = compute_weight_derivation(
        t1_metrics.get("42_4000", {}).get("R_raw_conv_pooled_med"),
        t1_metrics.get("43_4000", {}).get("R_raw_conv_pooled_med"),
        grid,
        "R_raw_conv_pooled_med_4000",
    )

    return {
        "protocol_schema": protocol["schema_version"],
        "verdict": verdict,
        "branch_a_pass": branch_a_pass,
        "all_finite_and_denom_ok": all_finite_ok,
        "veto_reasons": veto_reasons,
        "criteria_summary": {
            "C1_t1_persistent_dominance": c1_pass,
            "C2_t2_wm_same_endpoint_degradation": c2_pass,
            "C2_triggered_endpoints": [k for k, v in c2_endpoints.items() if v["pass"]],
            "C3_t2_probe_retained_geometry_gain": c3_pass,
            "all_finite_and_denom_ok": all_finite_ok,
        },
        "C1_details": c1_details,
        "C2_details": c2_endpoints,
        "C3_details": c3_details,
        "candidate_weight_status": "formal_proposal" if branch_a_pass else "counterfactual_diagnostic_only_NOT_proposed",
        "candidate_weight_grid": grid,
        "candidate_weights": {
            "primary_R_raw": raw_deriv,
            "diagnostic_R_adam_precond": adam_deriv,
            "diagnostic_R_raw_conv": conv_deriv,
        },
        "decision_matrix_rows": rows,
        "epistemic_notes": list(protocol["preregistered_decision_criteria"]["epistemic_notes"]),
    }


def extract_adjudication_inputs(
    t1_data: Mapping[str, Any],
    wm_data: Mapping[str, Any],
    probe_data: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    t1_in: dict[str, Any] = {}
    for s in SEEDS:
        for it in ITERS:
            ck = f"D'{s}_{it}"
            t1_in[f"{s}_{it}"] = {
                "R_raw_pooled_med": extract_t1_summary_metric(t1_data, ck, "pooled", "enc_grads.R_raw.total")["p50"],
                "R_raw_from_B_med": extract_t1_summary_metric(t1_data, ck, "from_B", "enc_grads.R_raw.total")["p50"],
                "R_raw_from_Dp_med": extract_t1_summary_metric(t1_data, ck, "from_Dp", "enc_grads.R_raw.total")["p50"],
                "R_adam_pooled_med": extract_t1_summary_metric(t1_data, ck, "pooled", "adam_diag.R_adam_precond.total")["p50"],
                "R_adam_from_B_med": extract_t1_summary_metric(t1_data, ck, "from_B", "adam_diag.R_adam_precond.total")["p50"],
                "R_adam_from_Dp_med": extract_t1_summary_metric(t1_data, ck, "from_Dp", "adam_diag.R_adam_precond.total")["p50"],
                "R_raw_conv_pooled_med": extract_t1_summary_metric(t1_data, ck, "pooled", "enc_grads.R_raw.conv")["p50"],
            }

    wm_in: dict[str, Any] = {}
    for s in SEEDS:
        sk = str(s)
        wm_in[sk] = {}
        dp_k = f"D'{s}_4000"
        bd_k = f"B{s}-D_4000"
        for pool in POOLS:
            wm_in[sk][pool] = {}
            for m in ("recon_l1", "wm_dynamics_loss", "contact_bce"):
                wm_in[sk][pool][m] = {
                    "dp": extract_wm_pool_scalar(wm_data, dp_k, pool, m),
                    "b": extract_wm_pool_scalar(wm_data, bd_k, pool, m),
                }

    probe_in: dict[str, Any] = {}
    for s in SEEDS:
        sk = str(s)
        probe_in[sk] = {}
        dp_k = f"D'{s}_4000"
        bd_k = f"B{s}-D_4000"
        for pool in POOLS:
            pv = probe_data["seeds"][sk]["primary_views"][pool]["checkpoints"]
            probe_in[sk][pool] = {
                "dp_ridge": pv[dp_k]["heldout"]["ridge_probe"],
                "bd_ridge": pv[bd_k]["heldout"]["ridge_probe"],
                "const_zero": pv[dp_k]["heldout"]["baseline_const_zero"],
                "fit_mean": pv[dp_k]["heldout"]["baseline_fit_mean"],
            }
    return t1_in, wm_in, probe_in


# --------------------------------------------------------------------------- CSV builders
def build_t1_csv_rows(t1_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    metrics_spec = [
        ("R_raw_total", "enc_grads.R_raw.total", True),
        ("R_raw_conv", "enc_grads.R_raw.conv", True),
        ("R_raw_mlp", "enc_grads.R_raw.mlp", True),
        ("R_adam_precond_total", "adam_diag.R_adam_precond.total", True),
        ("R_adam_precond_conv", "adam_diag.R_adam_precond.conv", True),
        ("R_adam_precond_mlp", "adam_diag.R_adam_precond.mlp", True),
        ("cos_aux_recon_total", "enc_grads.cos_aux_recon.total", True),
        ("cos_aux_recon_conv", "enc_grads.cos_aux_recon.conv", True),
        ("cos_aux_recon_mlp", "enc_grads.cos_aux_recon.mlp", True),
        ("cos_u_aux_u_recon_total", "adam_diag.cos_u_aux_u_recon.total", True),
        ("cos_delta_combined_recon_total", "adam_diag.cos_delta_combined_recon.total", True),
        ("cos_delta_combined_aux_total", "adam_diag.cos_delta_combined_aux.total", True),
        ("clip_scale", "wm_grads.clip.clip_scale", False),
        ("pre_clip_global_norm_total", "wm_grads.clip.pre_clip_global_norm_total", False),
        ("g_total_enc_total", "enc_grads.g_total_enc.total", False),
        ("u_recon_total_l2", "adam_diag.u_recon.total_l2", False),
        ("u_aux_total_l2", "adam_diag.u_aux.total_l2", True),
        ("delta_theta_recon_only_total_l2", "adam_diag.delta_theta_recon_only.total_l2", False),
        ("delta_theta_aux_only_total_l2", "adam_diag.delta_theta_aux_only.total_l2", True),
        ("delta_theta_combined_total_l2", "adam_diag.delta_theta_combined.total_l2", True),
    ]
    rows: list[dict[str, Any]] = []
    for ck_key in CHECKPOINT_ORDER:
        ck = t1_data["checkpoints"][ck_key]
        meta = ck["checkpoint"]
        is_dp = ck_key.startswith("D'")
        for pool in POOLS:
            bs = [b for b in ck["batches"] if pool == "pooled" or b["kind"] == pool]
            # Standard metrics from summary.
            for label, mkey, aux_only in metrics_spec:
                if aux_only and not is_dp:
                    continue
                st = ck["summary"][pool]["metrics"].get(mkey)
                if st is None:
                    continue
                vals = [float(b_val) for b_val in _extract_t1_batch_metric_by_key(bs, mkey)]
                n_pos = sum(1 for v in vals if v > 0.0)
                n_neg = sum(1 for v in vals if v < 0.0)
                n_zero = sum(1 for v in vals if v == 0.0)
                rows.append({
                    "checkpoint": ck_key,
                    "arm": meta["arm"],
                    "seed": meta["train_seed"],
                    "iter": meta["iteration"],
                    "pool": pool,
                    "metric": label,
                    "n_batches": int(st["n"]),
                    "mean": st["mean"],
                    "std": st["std"],
                    "median": st["p50"],
                    "iqr": st["p75"] - st["p25"],
                    "p10": st["p10"],
                    "p25": st["p25"],
                    "p50": st["p50"],
                    "p75": st["p75"],
                    "p90": st["p90"],
                    "min": st["min"],
                    "max": st["max"],
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "n_zero": n_zero,
                })
            # Direct g_recon / g_aux norms (not flattened in summary dict under .total_l2).
            for label, path_fn, aux_only in (
                ("g_recon_total", lambda b: b["enc_grads"]["g_recon"]["unweighted"]["total"], False),
                ("g_recon_conv", lambda b: b["enc_grads"]["g_recon"]["unweighted"]["conv"], False),
                ("g_recon_mlp", lambda b: b["enc_grads"]["g_recon"]["unweighted"]["mlp"], False),
                ("g_aux_total", lambda b: b["enc_grads"]["g_aux"]["unweighted"]["total"], True),
                ("g_aux_conv", lambda b: b["enc_grads"]["g_aux"]["unweighted"]["conv"], True),
                ("g_aux_mlp", lambda b: b["enc_grads"]["g_aux"]["unweighted"]["mlp"], True),
            ):
                if aux_only and not is_dp:
                    continue
                vals = [float(path_fn(b)) for b in bs]
                st = _dict_stats(vals)
                rows.append({
                    "checkpoint": ck_key,
                    "arm": meta["arm"],
                    "seed": meta["train_seed"],
                    "iter": meta["iteration"],
                    "pool": pool,
                    "metric": label,
                    "n_batches": st["n"],
                    "mean": st["mean"],
                    "std": st["std"],
                    "median": st["p50"],
                    "iqr": st["iqr"],
                    "p10": st["p10"],
                    "p25": st["p25"],
                    "p50": st["p50"],
                    "p75": st["p75"],
                    "p90": st["p90"],
                    "min": st["min"],
                    "max": st["max"],
                    "n_pos": sum(1 for v in vals if v > 0.0),
                    "n_neg": sum(1 for v in vals if v < 0.0),
                    "n_zero": sum(1 for v in vals if v == 0.0),
                })
    return rows


def _extract_t1_batch_metric_by_key(batches: Sequence[Mapping[str, Any]], dotted_key: str) -> list[float]:
    parts = dotted_key.split(".")
    out: list[float] = []
    for b in batches:
        cur: Any = b
        for p in parts:
            cur = cur[p]
        out.append(float(cur))
    return out


def build_wm_csv_rows(wm_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ck_key in CHECKPOINT_ORDER:
        ck = wm_data["checkpoints"][ck_key]
        meta = ck["checkpoint"]
        s = meta["train_seed"]
        it = meta["iteration"]
        is_dp = ck_key.startswith("D'")
        paired_bd = f"B{s}-D_{it}" if is_dp else None
        for pool in POOLS:
            p = ck["summary"][pool]
            p_bd = wm_data["checkpoints"][paired_bd]["summary"][pool] if paired_bd else None

            def _add(metric: str, val: float, ref: float | None, scope: str, note: str = "") -> None:
                rp = None
                if ref is not None:
                    rp, _ = rel_pct(val, ref)
                rows.append({
                    "checkpoint": ck_key,
                    "arm": meta["arm"],
                    "seed": s,
                    "iter": it,
                    "pool": pool,
                    "scope": scope,
                    "metric": metric,
                    "mean": val,
                    "bd_mean": ref,
                    "dp_minus_bd_abs": (val - ref) if ref is not None else None,
                    "dp_minus_bd_rel_pct": rp,
                    "note": note,
                })

            _add("recon_l1", p["recon_l1"]["mean"], p_bd["recon_l1"]["mean"] if p_bd else None, "recon")
            _add("wm_dynamics_loss", p["wm_physical_error"]["wm_dynamics_loss"]["mean"], p_bd["wm_physical_error"]["wm_dynamics_loss"]["mean"] if p_bd else None, "dynamics")
            _add("e_last_masked_mean", p["wm_physical_error"]["e_last_masked_mean"]["mean"], p_bd["wm_physical_error"]["e_last_masked_mean"]["mean"] if p_bd else None, "dynamics")
            for pm in WM_PHYS_METRICS:
                _add(f"{pm}_k1", p["wm_physical_error"][pm]["k1"]["mean"], p_bd["wm_physical_error"][pm]["k1"]["mean"] if p_bd else None, "k1")
                _add(f"{pm}_masked_k1to8", p["wm_physical_error"][pm]["masked_mean"]["mean"], p_bd["wm_physical_error"][pm]["masked_mean"]["mean"] if p_bd else None, "k1to8")
            for cm in ("contact_bce", "brier", "acc", "f1"):
                _add(f"{cm}_k1", p["contact"][cm]["k1"]["mean"], p_bd["contact"][cm]["k1"]["mean"] if p_bd else None, "k1")
                _add(f"{cm}_masked_k1to8", p["contact"][cm]["masked_mean"]["mean"], p_bd["contact"][cm]["masked_mean"]["mean"] if p_bd else None, "k1to8")
            # Within-model latent rollout stats (NO cross-model delta on latent coordinates).
            _add("latent_loss_within_model", p["latent"]["latent_loss"]["mean"], None, "within_model_only", "NOT cross-model comparable")
            _add("z_scale_within_model", p["latent"]["z_scale"]["mean"], None, "within_model_only", "NOT cross-model comparable")
            _add("z_dispersion_within_model", p["latent"]["z_dispersion_z_tgt_std_per_horizon_mean"]["mean"], None, "within_model_only", "NOT cross-model comparable")
            for k_idx, lv in enumerate(p["latent"]["lz_by_k_mean"], start=1):
                _add(f"lz_k{k_idx}_within_model", float(lv), None, "within_model_only", "NOT cross-model comparable")
    return rows


def build_probe_csv_rows(probe_data: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    per_clip_rows: list[dict[str, Any]] = []

    for s in SEEDS:
        sk = str(s)
        sdata = probe_data["seeds"][sk]
        for pool in POOLS:
            pv = sdata["primary_views"][pool]
            for ck_key in sdata["checkpoint_keys"]:
                it = 2000 if ck_key.endswith("_2000") else 4000
                is_dp = ck_key.startswith("D'")
                bd_k = f"B{s}-D_{it}"
                ck_obj = pv["checkpoints"][ck_key]
                bd_obj = pv["checkpoints"][bd_k]
                alpha = ck_obj["selected_alpha"]
                for split_name in ("fit", "heldout"):
                    sp = ck_obj[split_name]
                    bd_sp = bd_obj[split_name]
                    for model_kind in ("ridge_probe", "baseline_const_zero", "baseline_fit_mean", "trained_nonlinear_height_head"):
                        m = sp.get(model_kind)
                        if m is None:
                            continue
                        ov_rel = ed_rel = None
                        if is_dp and model_kind == "ridge_probe":
                            ov_rel, _ = rel_pct(m["overall_mae_m"], bd_sp["ridge_probe"]["overall_mae_m"])
                            ed_rel, _ = rel_pct(m["edge_mae_m"], bd_sp["ridge_probe"]["edge_mae_m"])
                        summary_rows.append({
                            "seed": s,
                            "checkpoint": ck_key,
                            "iter": it,
                            "pool": pool,
                            "split": split_name,
                            "model_kind": model_kind,
                            "n_samples": sp["n_samples"],
                            "n_episodes": sp["n_episodes"],
                            "selected_alpha": alpha if model_kind == "ridge_probe" else None,
                            "overall_mae_m": m["overall_mae_m"],
                            "flat_mae_m": m["flat_mae_m"],
                            "edge_mae_m": m["edge_mae_m"],
                            "overall_mae_norm": m["overall_mae_norm"],
                            "flat_mae_norm": m["flat_mae_norm"],
                            "edge_mae_norm": m["edge_mae_norm"],
                            "r2_overall": m["r2_overall"],
                            "r2_flat": m["r2_flat"],
                            "r2_edge": m["r2_edge"],
                            "dp_vs_bd_overall_rel_pct": ov_rel,
                            "dp_vs_bd_edge_rel_pct": ed_rel,
                        })
        # Secondary LOCO 8-fold CV macro summary.
        loco = sdata["secondary_loco_cv"]
        for ck_key in sdata["checkpoint_keys"]:
            it = 2000 if ck_key.endswith("_2000") else 4000
            is_dp = ck_key.startswith("D'")
            bd_k = f"B{s}-D_{it}"
            mm = loco["checkpoints"][ck_key]["macro_mean"]
            bd_mm = loco["checkpoints"][bd_k]["macro_mean"]
            for model_kind in ("ridge_probe", "baseline_const_zero", "baseline_fit_mean", "trained_nonlinear_height_head"):
                m = mm.get(model_kind)
                if m is None:
                    continue
                ov_rel = ed_rel = None
                if is_dp and model_kind == "ridge_probe":
                    ov_rel, _ = rel_pct(m["overall_mae_m"], bd_mm["ridge_probe"]["overall_mae_m"])
                    ed_rel, _ = rel_pct(m["edge_mae_m"], bd_mm["ridge_probe"]["edge_mae_m"])
                summary_rows.append({
                    "seed": s,
                    "checkpoint": ck_key,
                    "iter": it,
                    "pool": "pooled",
                    "split": "LOCO_8fold_macro",
                    "model_kind": model_kind,
                    "n_samples": None,
                    "n_episodes": None,
                    "selected_alpha": None,
                    "overall_mae_m": m["overall_mae_m"],
                    "flat_mae_m": m["flat_mae_m"],
                    "edge_mae_m": m["edge_mae_m"],
                    "overall_mae_norm": m["overall_mae_norm"],
                    "flat_mae_norm": m["flat_mae_norm"],
                    "edge_mae_norm": m["edge_mae_norm"],
                    "r2_overall": m["r2_overall"],
                    "r2_flat": m["r2_flat"],
                    "r2_edge": m["r2_edge"],
                    "dp_vs_bd_overall_rel_pct": ov_rel,
                    "dp_vs_bd_edge_rel_pct": ed_rel,
                })
        # Per-clip breakdown at iter 4000 (pooled heldout & LOCO 8-fold).
        pv_ck = sdata["primary_views"]["pooled"]["checkpoints"]
        loco_ck = loco["checkpoints"]
        bd_k = f"B{s}-D_4000"
        dp_k = f"D'{s}_4000"
        for cid in TRAIN8:
            ck_str = str(cid)
            for split_label, src in (("heldout_pooled", pv_ck), ("LOCO_8fold", loco_ck)):
                for ck_key in (bd_k, dp_k):
                    cobj = src[ck_key]["heldout_per_clip"][ck_str] if split_label == "heldout_pooled" else src[ck_key]["per_clip"][ck_str]
                    bobj = src[bd_k]["heldout_per_clip"][ck_str] if split_label == "heldout_pooled" else src[bd_k]["per_clip"][ck_str]
                    rp = cobj["ridge_probe"]
                    brp = bobj["ridge_probe"]
                    is_dp = ck_key == dp_k
                    ov_rel, _ = rel_pct(rp["overall_mae_m"], brp["overall_mae_m"]) if is_dp else (None, None)
                    ed_rel, _ = rel_pct(rp["edge_mae_m"], brp["edge_mae_m"]) if is_dp else (None, None)
                    nl = cobj.get("trained_nonlinear_height_head")
                    per_clip_rows.append({
                        "seed": s,
                        "iter": 4000,
                        "split": split_label,
                        "clip_id": cid,
                        "checkpoint": ck_key,
                        "n_samples": cobj["n_samples"],
                        "n_episodes": cobj["n_episodes"],
                        "ridge_overall_mae_m": rp["overall_mae_m"],
                        "ridge_flat_mae_m": rp["flat_mae_m"],
                        "ridge_edge_mae_m": rp["edge_mae_m"],
                        "ridge_r2_overall": rp["r2_overall"],
                        "const_zero_overall_mae_m": cobj["baseline_const_zero"]["overall_mae_m"],
                        "fit_mean_overall_mae_m": cobj["baseline_fit_mean"]["overall_mae_m"],
                        "nl_head_overall_mae_m": nl["overall_mae_m"] if nl else None,
                        "nl_head_edge_mae_m": nl["edge_mae_m"] if nl else None,
                        "dp_vs_bd_overall_rel_pct": ov_rel,
                        "dp_vs_bd_edge_rel_pct": ed_rel,
                    })
    return summary_rows, per_clip_rows


# --------------------------------------------------------------------------- figures (200 DPI)
PALETTE = {
    "bd": "#2B6CB0",       # slate blue
    "dp": "#D97706",       # amber orange
    "h1024": "#64748B",    # cool gray
    "conv": "#B91C1C",     # crimson
    "mlp": "#0F766E",      # teal
    "total": "#1E293B",    # charcoal
    "pass": "#15803D",     # forest green
    "fail": "#B91C1C",     # red
    "pool_b": "#2563EB",
    "pool_dp": "#EA580C",
    "s42": "#1D4ED8",
    "s43": "#7C3AED",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig1_t1_gradients(t1_data: Mapping[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=200)
    labels = ["D'42\n@2000", "D'42\n@4000", "D'43\n@2000", "D'43\n@4000"]
    cks = ["D'42_2000", "D'42_4000", "D'43_2000", "D'43_4000"]
    x = np.arange(len(cks))

    # Panel A: R_raw total / conv / mlp + individual batch points for total
    ax = axes[0]
    w = 0.25
    tot_m = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"] for k in cks]
    conv_m = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.conv"]["p50"] for k in cks]
    mlp_m = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.mlp"]["p50"] for k in cks]
    b1 = ax.bar(x - w, tot_m, width=w, color=PALETTE["total"], alpha=0.9, label="Total (median)")
    b2 = ax.bar(x, conv_m, width=w, color=PALETTE["conv"], alpha=0.85, label="Conv layers")
    b3 = ax.bar(x + w, mlp_m, width=w, color=PALETTE["mlp"], alpha=0.85, label="MLP head")
    for i, k in enumerate(cks):
        pts = [b["enc_grads"]["R_raw"]["total"] for b in t1_data["checkpoints"][k]["batches"]]
        jitter = np.linspace(-0.07, 0.07, len(pts))
        ax.scatter(np.full(len(pts), x[i] - w) + jitter, pts, s=14, color="#F8FAFC", edgecolor="#0F172A", linewidth=0.6, zorder=4)
    ax.axhline(5.0, color="#DC2626", linestyle="--", linewidth=1.3, label="C1 raw thr = 5.0×")
    for i, (rect, v) in enumerate(zip(b1, tot_m)):
        color = "#B91C1C" if v < 5.0 else "#0F172A"
        pts = [b["enc_grads"]["R_raw"]["total"] for b in t1_data["checkpoints"][cks[i]]["batches"]]
        y_txt = max(v, max(pts)) + 0.35 if v < 5.0 else v + 0.65
        ax.text(
            rect.get_x() + rect.get_width() / 2, y_txt, f"{v:.2f}",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=color,
            zorder=6, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Gradient Norm Ratio  ||g_aux||₂ / ||g_recon||₂")
    ax.set_title("A. Raw Gradient Ratio (R_raw, pooled n=8)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(conv_m) * 1.24)
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")
    _style_ax(ax)

    # Panel B: R_adam_precond pooled median + IQR + from_B / from_Dp markers
    ax = axes[1]
    adam_p = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["adam_diag.R_adam_precond.total"]["p50"] for k in cks]
    adam_q25 = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["adam_diag.R_adam_precond.total"]["p25"] for k in cks]
    adam_q75 = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["adam_diag.R_adam_precond.total"]["p75"] for k in cks]
    adam_b = [t1_data["checkpoints"][k]["summary"]["from_B"]["metrics"]["adam_diag.R_adam_precond.total"]["p50"] for k in cks]
    adam_d = [t1_data["checkpoints"][k]["summary"]["from_Dp"]["metrics"]["adam_diag.R_adam_precond.total"]["p50"] for k in cks]
    bars = ax.bar(x, adam_p, width=0.46, color=PALETTE["dp"], alpha=0.82, label="Pooled median (n=8)")
    yerr_lo = [m - q for m, q in zip(adam_p, adam_q25)]
    yerr_hi = [q - m for m, q in zip(adam_p, adam_q75)]
    ax.errorbar(x, adam_p, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#1E293B", elinewidth=1.2, capsize=4, label="Pooled IQR")
    ax.scatter(x - 0.14, adam_b, s=48, marker="o", color=PALETTE["pool_b"], edgecolor="white", linewidth=0.7, zorder=5, label="from_B med (n=4)")
    ax.scatter(x + 0.14, adam_d, s=52, marker="s", color=PALETTE["pass"], edgecolor="white", linewidth=0.7, zorder=5, label="from_Dp med (n=4)")
    ax.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.3, label="C1 Adam thr = 2.0×")
    for rect, v in zip(bars, adam_p):
        ax.text(rect.get_x() + rect.get_width() / 2, max(adam_q75) * 1.03, f"{v:.2f}×", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F172A")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Adam-Preconditioned Ratio  ||u_aux||₂ / ||u_recon||₂")
    ax.set_title("B. Adam Preconditioned Ratio (from saved v_t)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(adam_q75) * 1.28)
    ax.legend(fontsize=7.5, frameon=True, loc="lower right")
    _style_ax(ax)

    # Panel C: Cosine similarities (raw g_aux vs g_recon, u_aux vs u_recon, Δθ_comb vs Δθ_recon)
    ax = axes[2]
    cos_raw_tot = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["enc_grads.cos_aux_recon.total"]["p50"] for k in cks]
    cos_raw_conv = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["enc_grads.cos_aux_recon.conv"]["p50"] for k in cks]
    cos_u_tot = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["adam_diag.cos_u_aux_u_recon.total"]["p50"] for k in cks]
    cos_dt_rec = [t1_data["checkpoints"][k]["summary"]["pooled"]["metrics"]["adam_diag.cos_delta_combined_recon.total"]["p50"] for k in cks]
    w2 = 0.19
    ax.bar(x - 1.5 * w2, cos_raw_tot, width=w2, color=PALETTE["total"], alpha=0.88, label="cos(g_aux, g_recon) total")
    ax.bar(x - 0.5 * w2, cos_raw_conv, width=w2, color=PALETTE["conv"], alpha=0.82, label="cos(g_aux, g_recon) conv")
    ax.bar(x + 0.5 * w2, cos_u_tot, width=w2, color=PALETTE["dp"], alpha=0.85, label="cos(u_aux, u_recon) total")
    ax.bar(x + 1.5 * w2, cos_dt_rec, width=w2, color=PALETTE["pass"], alpha=0.82, label="cos(Δθ_comb, Δθ_recon)*")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Cosine Similarity (median over 8 batches)")
    ax.set_title("C. Gradient Alignment & Momentum Step*", fontsize=10.5, fontweight="bold")
    ax.set_ylim(-0.35, 1.38)
    ax.legend(fontsize=7.3, frameon=True, loc="upper left", ncol=1)
    _style_ax(ax)

    fig.suptitle(
        "Phase 3C T1: Frozen Late-Stage Gradient Diagnostics on Shared Train-8 Snapshots (Zero Updates)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    dp42_r_raw_fig = t1_data["checkpoints"]["D'42_4000"]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"]
    fig.text(
        0.5, -0.02,
        f"*Δθ counterfactuals use saved opt_wm.adam m_t, v_t, step with fixed clip_scale (read-only). D'42@4000 R_raw={dp42_r_raw_fig:.3f} (margin vs 5.0×: {dp42_r_raw_fig - 5.0:+.3f}). B-D has no aux head (omitted by design).",
        ha="center", fontsize=8.0, color="#475569",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig2_ridge_probe(probe_data: Mapping[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), dpi=200)

    # Panel A: Heldout pooled MAE (m) at iter 4000 across models for Seed 42 & Seed 43
    ax = axes[0]
    groups = ["S42\nOverall", "S42\nEdge", "S43\nOverall", "S43\nEdge"]
    gx = np.arange(len(groups))
    w = 0.16
    vals_bd, vals_dp, vals_z, vals_m, vals_nl = [], [], [], [], []
    for s in SEEDS:
        pv = probe_data["seeds"][str(s)]["primary_views"]["pooled"]["checkpoints"]
        bd_h = pv[f"B{s}-D_4000"]["heldout"]
        dp_h = pv[f"D'{s}_4000"]["heldout"]
        for metric in ("overall_mae_m", "edge_mae_m"):
            vals_bd.append(bd_h["ridge_probe"][metric])
            vals_dp.append(dp_h["ridge_probe"][metric])
            vals_z.append(dp_h["baseline_const_zero"][metric])
            vals_m.append(dp_h["baseline_fit_mean"][metric])
            vals_nl.append(dp_h["trained_nonlinear_height_head"][metric])
    ax.bar(gx - 2 * w, vals_z, width=w, color="#CBD5E1", edgecolor="#64748B", linewidth=0.5, label="const_zero baseline")
    ax.bar(gx - 1 * w, vals_m, width=w, color="#94A3B8", edgecolor="#475569", linewidth=0.5, label="fit_mean baseline")
    ax.bar(gx + 0 * w, vals_bd, width=w, color=PALETTE["bd"], label="B-D Ridge (linear)")
    ax.bar(gx + 1 * w, vals_dp, width=w, color=PALETTE["dp"], label="D' Ridge (linear)")
    ax.bar(gx + 2 * w, vals_nl, width=w, color="#9333EA", alpha=0.82, hatch="//", label="D' trained NL head*")
    for i, (vb, vd) in enumerate(zip(vals_bd, vals_dp)):
        ax.text(gx[i] + w, vd + 0.008, f"{vd:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90, color="#92400E")
        ax.text(gx[i], vb + 0.008, f"{vb:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90, color="#1E3A8A")
    ax.set_xticks(gx, groups)
    ax.set_ylabel("Heldout MAE (m, lower is better)")
    ax.set_title("A. Iter 4000 Heldout Pooled MAE", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(vals_z + vals_m) * 1.28)
    ax.legend(fontsize=7.2, frameon=True, loc="upper left")
    _style_ax(ax)

    # Panel B: Relative delta (D' - B-D) / B-D across pools & LOCO
    ax = axes[1]
    p_labels = ["S42\npooled", "S42\nfrom_B", "S42\nfrom_Dp", "S42\nLOCO", "S43\npooled", "S43\nfrom_B", "S43\nfrom_Dp", "S43\nLOCO"]
    px = np.arange(len(p_labels))
    ov_deltas, ed_deltas = [], []
    for s in SEEDS:
        sd = probe_data["seeds"][str(s)]
        for pool in ("pooled", "from_B", "from_Dp"):
            hd = sd["primary_views"][pool]["paired_dp_minus_bd"]["iter_4000"]["heldout_ridge_delta"]
            ov_deltas.append(hd["overall_mae_m"]["rel_pct"])
            ed_deltas.append(hd["edge_mae_m"]["rel_pct"])
        ld = sd["secondary_loco_cv"]["paired_dp_minus_bd"]["iter_4000"]["macro_ridge_delta"]
        ov_deltas.append(ld["overall_mae_m"]["rel_pct"])
        ed_deltas.append(ld["edge_mae_m"]["rel_pct"])
    bw = 0.34
    ax.bar(px - bw / 2, ov_deltas, width=bw, color=PALETTE["mlp"], alpha=0.88, label="Overall MAE Δ%")
    ax.bar(px + bw / 2, ed_deltas, width=bw, color=PALETTE["conv"], alpha=0.85, label="Edge MAE Δ%")
    ax.axhline(-5.0, color="#15803D", linestyle="--", linewidth=1.3, label="C3 threshold ≤ -5.0%")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax.set_xticks(px, p_labels, fontsize=7.6)
    ax.set_ylabel("Relative Δ%  (D' − B-D) / B-D  (negative = D' better)")
    ax.set_title("B. D' vs B-D Ridge Δ% (Iter 4000)", fontsize=10.5, fontweight="bold")
    lo = min(min(ov_deltas + ed_deltas), -8.0) * 1.18
    hi = max(max(ov_deltas + ed_deltas), 4.0) * 1.25
    ax.set_ylim(lo, hi)
    ax.legend(fontsize=7.3, frameon=True, loc="lower left")
    _style_ax(ax)

    # Panel C: Per-clip Train-8 breakdown (pooled heldout, D' vs B-D edge MAE rel %)
    ax = axes[2]
    cx = np.arange(len(TRAIN8))
    c_labels = [f"c{c}" for c in TRAIN8]
    c_ov42, c_ov43, c_ed42, c_ed43 = [], [], [], []
    for cid in TRAIN8:
        cs = str(cid)
        for s, lst_ov, lst_ed in ((42, c_ov42, c_ed42), (43, c_ov43, c_ed43)):
            pc = probe_data["seeds"][str(s)]["primary_views"]["pooled"]["checkpoints"]
            d_c = pc[f"D'{s}_4000"]["heldout_per_clip"][cs]["ridge_probe"]
            b_c = pc[f"B{s}-D_4000"]["heldout_per_clip"][cs]["ridge_probe"]
            ro, _ = rel_pct(d_c["overall_mae_m"], b_c["overall_mae_m"])
            re, _ = rel_pct(d_c["edge_mae_m"], b_c["edge_mae_m"])
            lst_ov.append(ro if ro is not None else 0.0)
            lst_ed.append(re if re is not None else 0.0)
    bw3 = 0.2
    ax.bar(cx - 1.5 * bw3, c_ov42, width=bw3, color="#60A5FA", label="S42 overall")
    ax.bar(cx - 0.5 * bw3, c_ov43, width=bw3, color="#A78BFA", label="S43 overall")
    ax.bar(cx + 0.5 * bw3, c_ed42, width=bw3, color="#1D4ED8", label="S42 edge")
    ax.bar(cx + 1.5 * bw3, c_ed43, width=bw3, color="#6D28D9", label="S43 edge")
    ax.axhline(-5.0, color="#15803D", linestyle="--", linewidth=1.1, label="-5.0% ref")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.text(1 + bw3, -2.2, "flat\n(no edge)", ha="center", va="top", fontsize=5.8, color="#64748B")
    ax.set_xticks(cx, c_labels, fontsize=8.2)
    ax.set_ylabel("Heldout Ridge Δ%  (D' − B-D) / B-D")
    ax.set_title("C. Per-Clip Heldout Breakdown (Train-8)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=6.9, frameon=True, loc="best", ncol=2)
    _style_ax(ax)

    fig.suptitle(
        "Phase 3C T2-Probe: Episode-Disjoint Linear/Ridge Height Geometry Readout (Train-8 Only, Zero Unseen-4)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.text(
        0.5, -0.02,
        "*D' trained nonlinear height_head is shown separately for reference and is NOT comparable as a linear probe. Edge cells use Phase 3B y-major [7,9] 4-neighbor |Δh| ≥ 0.05 m definition.",
        ha="center", fontsize=8.0, color="#475569",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig3_wm_validity(wm_data: Mapping[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)

    # Panel A: C2 WM relative deltas at iter 4000 (W1 recon_l1, W2 wm_dynamics_loss, W3 contact_bce)
    ax = axes[0, 0]
    cats = ["W1: recon_l1\n(thr +5%)", "W2: wm_dyn_loss\n(thr +3%)", "W3: contact_bce\n(thr +3%)"]
    metrics = ["recon_l1", "wm_dynamics_loss", "contact_bce"]
    cx = np.arange(len(cats))
    bw = 0.13
    series = [
        ("S42 pooled", 42, "pooled", "#1D4ED8", 1.0),
        ("S42 from_B", 42, "from_B", "#60A5FA", 0.85),
        ("S42 from_Dp", 42, "from_Dp", "#93C5FD", 0.85),
        ("S43 pooled", 43, "pooled", "#B45309", 1.0),
        ("S43 from_B", 43, "from_B", "#F59E0B", 0.85),
        ("S43 from_Dp", 43, "from_Dp", "#FCD34D", 0.85),
    ]
    for i, (lbl, s, pool, col, alp) in enumerate(series):
        vals = []
        for m in metrics:
            d = extract_wm_pool_scalar(wm_data, f"D'{s}_4000", pool, m)
            b = extract_wm_pool_scalar(wm_data, f"B{s}-D_4000", pool, m)
            rp, _ = rel_pct(d, b)
            vals.append(rp if rp is not None else 0.0)
        offset = (i - 2.5) * bw
        ax.bar(cx + offset, vals, width=bw, color=col, alpha=alp, label=lbl, edgecolor="#334155", linewidth=0.35)
    # Threshold segments
    ax.plot([-0.42, 0.42], [5.0, 5.0], color="#DC2626", linestyle="--", linewidth=1.4, label="W1/W2/W3 thr")
    ax.plot([0.58, 1.42], [3.0, 3.0], color="#DC2626", linestyle="--", linewidth=1.4)
    ax.plot([1.58, 2.42], [3.0, 3.0], color="#DC2626", linestyle="--", linewidth=1.4)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(cx, cats)
    ax.set_ylabel("Relative Δ%  (D' − B-D) / B-D  (+ = worse)")
    ax.set_title("A. C2 Endpoints @ Iter 4000 (Pool Breakdown)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.0, frameon=True, loc="upper right", ncol=2)
    _style_ax(ax)

    ks = np.arange(1, 9)

    # Panel B: pelvis_pos_l2_m by horizon k=1..8
    ax = axes[0, 1]
    for ck, col, ls, mk, lbl in (
        ("B42-D_4000", PALETTE["bd"], "-", "o", "B42-D@4000"),
        ("D'42_4000", PALETTE["dp"], "-", "s", "D'42@4000"),
        ("B43-D_4000", PALETTE["bd"], "--", "^", "B43-D@4000"),
        ("D'43_4000", PALETTE["dp"], "--", "D", "D'43@4000"),
    ):
        ys = [1000.0 * v for v in wm_data["checkpoints"][ck]["summary"]["pooled"]["wm_physical_error"]["pelvis_pos_l2_m"]["by_k_mean"]]
        ax.plot(ks, ys, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5, label=lbl)
    ax.set_xticks(ks)
    ax.set_xlabel("Rollout Horizon Step k")
    ax.set_ylabel("Pelvis Position L2 Error (mm)")
    ax.set_title("B. Physical State Rollout Error (k=1..8, pooled)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, loc="upper left")
    _style_ax(ax)

    # Panel C: contact_bce by horizon k=1..8
    ax = axes[1, 0]
    for ck, col, ls, mk, lbl in (
        ("B42-D_4000", PALETTE["bd"], "-", "o", "B42-D@4000"),
        ("D'42_4000", PALETTE["dp"], "-", "s", "D'42@4000"),
        ("B43-D_4000", PALETTE["bd"], "--", "^", "B43-D@4000"),
        ("D'43_4000", PALETTE["dp"], "--", "D", "D'43@4000"),
    ):
        ys = wm_data["checkpoints"][ck]["summary"]["pooled"]["contact"]["contact_bce"]["by_k_mean"]
        ax.plot(ks, ys, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5, label=lbl)
    ax.set_xticks(ks)
    ax.set_xlabel("Rollout Horizon Step k")
    ax.set_ylabel("Contact BCE (per step-link)")
    ax.set_title("C. Contact Prediction Rollout BCE (k=1..8, pooled)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, loc="upper left")
    _style_ax(ax)

    # Panel D: Within-model self-normalized lz(k)
    ax = axes[1, 1]
    for ck, col, ls, mk, lbl in (
        ("B42-D_4000", PALETTE["bd"], "-", "o", "B42-D@4000 (z_scale={:.2f})".format(wm_data["checkpoints"]["B42-D_4000"]["summary"]["pooled"]["latent"]["z_scale"]["mean"])),
        ("D'42_4000", PALETTE["dp"], "-", "s", "D'42@4000 (z_scale={:.2f})".format(wm_data["checkpoints"]["D'42_4000"]["summary"]["pooled"]["latent"]["z_scale"]["mean"])),
        ("B43-D_4000", PALETTE["bd"], "--", "^", "B43-D@4000 (z_scale={:.2f})".format(wm_data["checkpoints"]["B43-D_4000"]["summary"]["pooled"]["latent"]["z_scale"]["mean"])),
        ("D'43_4000", PALETTE["dp"], "--", "D", "D'43@4000 (z_scale={:.2f})".format(wm_data["checkpoints"]["D'43_4000"]["summary"]["pooled"]["latent"]["z_scale"]["mean"])),
    ):
        ys = wm_data["checkpoints"][ck]["summary"]["pooled"]["latent"]["lz_by_k_mean"]
        ax.plot(ks, ys, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5, label=lbl)
    ax.set_xticks(ks)
    ax.set_xlabel("Rollout Horizon Step k")
    ax.set_ylabel("Within-Model Self-Normalized lz(k)")
    ax.set_title("D. Within-Model Latent Rollout Error (NOT Cross-Model!)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.3, frameon=True, loc="upper left")
    _style_ax(ax)

    fig.suptitle(
        "Phase 3C T2-WM: Paired World-Model Rollout Validity at Iter 4000 (Identical Saved Windows & Masks)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.text(
        0.5, -0.015,
        "Panel D shows within-model variance-normalized latent prediction error only; NEVER interpret as cross-model distance in latent coordinate space.",
        ha="center", fontsize=8.0, color="#475569",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig4_forensics(forensics: Mapping[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=200)
    arms = ["B42-D", "D'42", "B42-H1024", "B43-D", "D'43", "B43-H1024"]
    arm_colors = [PALETTE["bd"], PALETTE["dp"], PALETTE["h1024"], PALETTE["bd"], PALETTE["dp"], PALETTE["h1024"]]
    x = np.arange(len(arms))

    # Panel A: c310 clean_f0_es42 vs physics_only_clean_es42 success rate
    ax = axes[0, 0]
    w = 0.36
    c310_cf0 = [100.0 * forensics["clip_condition_stats"]["c310"]["conditions"]["clean_f0_es42"]["arms"][a]["success_rate"] for a in arms]
    c310_poc = [100.0 * forensics["clip_condition_stats"]["c310"]["conditions"]["physics_only_clean_es42"]["arms"][a]["success_rate"] for a in arms]
    b1 = ax.bar(x - w / 2, c310_cf0, width=w, color=PALETTE["total"], alpha=0.88, label="clean_f0_es42 (n=32)")
    b2 = ax.bar(x + w / 2, c310_poc, width=w, color="#0284C7", alpha=0.82, label="physics_only_clean_es42 (n=32)")
    for rect, v in zip(b1, c310_cf0):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for rect, v in zip(b2, c310_poc):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.7, color="#0369A1")
    ax.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_xticks(x, arms, fontsize=8.0, rotation=15)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("A. c310 (jog_turn): Seed-Mirrored Clean Flip", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, loc="upper center")
    _style_ax(ax)

    # Panel B: c310 clean_f0_es42 terminal pelvis XY error vs 0.50 m cutoff
    ax = axes[0, 1]
    term_xy_med = [forensics["trajectory_forensics"]["c310"]["clean_f0_es42"]["arm_summaries"][a]["terminal_xy"]["median"] for a in arms]
    term_xy_q25 = [forensics["trajectory_forensics"]["c310"]["clean_f0_es42"]["arm_summaries"][a]["terminal_xy"]["q25"] for a in arms]
    term_xy_q75 = [forensics["trajectory_forensics"]["c310"]["clean_f0_es42"]["arm_summaries"][a]["terminal_xy"]["q75"] for a in arms]
    bars = ax.bar(x, term_xy_med, width=0.55, color=arm_colors, alpha=0.88, edgecolor="#1E293B", linewidth=0.5)
    yerr_lo = [max(0.0, m - q) for m, q in zip(term_xy_med, term_xy_q25)]
    yerr_hi = [max(0.0, q - m) for m, q in zip(term_xy_med, term_xy_q75)]
    ax.errorbar(x, term_xy_med, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#0F172A", capsize=4)
    ax.axhline(0.50, color="#DC2626", linestyle="--", linewidth=1.3, label="base_xy_too_far = 0.50 m")
    for rect, v in zip(bars, term_xy_med):
        y_lbl = v + 0.032 if 0.45 <= v < 0.50 else v + 0.018
        ax.text(rect.get_x() + rect.get_width() / 2, y_lbl, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_xticks(x, arms, fontsize=8.0, rotation=15)
    ax.set_ylabel("Terminal Pelvis XY Error (m, median & IQR)")
    ax.set_ylim(0, 0.63)
    ax.set_title("B. c310 clean_f0: Identical Failure Mode Across Arms", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")
    _style_ax(ax)

    # Panel C: c62 clean_f0_es42 success vs strict success
    ax = axes[1, 0]
    c62_succ = [100.0 * forensics["clip_condition_stats"]["c62"]["conditions"]["clean_f0_es42"]["arms"][a]["success_rate"] for a in arms]
    c62_strict = [100.0 * forensics["clip_condition_stats"]["c62"]["conditions"]["clean_f0_es42"]["arms"][a]["strict_success_rate"] for a in arms]
    b1 = ax.bar(x - w / 2, c62_succ, width=w, color=PALETTE["bd"], alpha=0.88, label="success")
    b2 = ax.bar(x + w / 2, c62_strict, width=w, color="#F59E0B", alpha=0.88, label="strict_success (|z_err| ≤ 0.35 m)")
    for rect, v in zip(b1, c62_succ):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9)
    for rect, v in zip(b2, c62_strict):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, color="#92400E")
    ax.annotate(
        "D'43: 25/29 breach\nright_wrist_yaw\n@ med phase 0.585",
        xy=(4 + w / 2, c62_strict[4] + 8.0),
        xytext=(3.2, 44),
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.1},
        fontsize=6.9,
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
    )
    ax.axvline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_xticks(x, arms, fontsize=8.0, rotation=15)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("C. c62 (climb_58) clean_f0: Strict-Success Gap", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.4, frameon=True, loc="lower left")
    _style_ax(ax)

    # Panel D: robust_pooled_es42_43_44 success rates for c310, c62, c621, c812
    ax = axes[1, 1]
    clips = ["c310", "c62", "c621", "c812"]
    cx = np.arange(len(clips))
    bw4 = 0.13
    for i, (a, col) in enumerate(zip(arms, arm_colors)):
        hatch = "//" if "43" in a else ""
        ys = []
        for c in clips:
            conds = forensics["clip_condition_stats"][c]["conditions"]
            if "robust_pooled_es42_43_44" in conds:
                sr = conds["robust_pooled_es42_43_44"]["arms"][a]["success_rate"]
            else:
                sr = float(np.mean([conds[k]["arms"][a]["success_rate"] for k in ("robust_es42", "robust_es43", "robust_es44")]))
            ys.append(100.0 * sr)
        ax.bar(cx + (i - 2.5) * bw4, ys, width=bw4, color=col, alpha=0.86, hatch=hatch, edgecolor="#1E293B", linewidth=0.4, label=a)
    ax.set_xticks(cx, ["c310\n(jog_turn)", "c62\n(climb_58)", "c621\n(gap_30cm)", "c812\n(box_50cm)"])
    ax.set_ylabel("Robust Pooled Success Rate (%, n=96)")
    ax.set_ylim(0, 102)
    ax.set_title("D. Robust Pooled Success (es42/43/44, Descriptive)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=6.9, frameon=True, loc="upper right", ncol=2)
    _style_ax(ax)

    fig.suptitle(
        "Phase 3C T2-Forensics: Archived Paired-Start Trajectory Analysis (Purely Descriptive, No Causal Claim)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.text(
        0.5, -0.015,
        "All B-D vs D' pairs start from bit-identical init_qpos/init_qvel/f_pre[0] (max_abs_diff = 0.0). c310 clean_f0 flips symmetrically across seeds (D'42 0/32 vs B42-D 32/32; D'43 32/32 vs B43-D 0/32).",
        ha="center", fontsize=8.0, color="#475569",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig5_decision_matrix(adjudication: Mapping[str, Any], out_path: Path) -> None:
    rows = list(adjudication["decision_matrix_rows"])
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(15.5, 0.44 * n_rows + 3.4), dpi=200)
    ax.axis("off")

    verdict = adjudication["verdict"]
    v_color = "#15803D" if adjudication["branch_a_pass"] else "#B91C1C"
    v_bg = "#F0FDF4" if adjudication["branch_a_pass"] else "#FEF2F2"

    # Top verdict banner
    banner = mpatches.FancyBboxPatch(
        (0.01, 0.88), 0.98, 0.105,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=v_bg, edgecolor=v_color, linewidth=2.2,
        transform=ax.transAxes,
    )
    ax.add_patch(banner)
    ax.text(0.50, 0.952, f"FORMAL PREREGISTERED VERDICT (v1_2):  {verdict}",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=v_color, transform=ax.transAxes)
    cs = adjudication["criteria_summary"]
    cw = adjudication["candidate_weights"]["primary_R_raw"]
    c_status = "FORMAL PROPOSAL" if adjudication["branch_a_pass"] else "COUNTERFACTUAL DIAGNOSTIC ONLY — NOT PROPOSED"
    sub_line = (
        f"C1 (T1 grads): {'PASS' if cs['C1_t1_persistent_dominance'] else 'FAIL'}   |   "
        f"C2 (WM deg.): {'PASS' if cs['C2_t2_wm_same_endpoint_degradation'] else 'FAIL'} "
        f"(triggered: {cs['C2_triggered_endpoints'] or 'none'})   |   "
        f"C3 (Ridge probe): {'PASS' if cs['C3_t2_probe_retained_geometry_gain'] else 'FAIL'}   |   "
        f"Finite/denom ok: {'YES' if cs['all_finite_and_denom_ok'] else 'NO'}"
    )
    ax.text(0.50, 0.908, sub_line, ha="center", va="center", fontsize=9.2, color="#1E293B", transform=ax.transAxes)

    # Table body
    col_labels = ["Criterion", "Domain", "Threshold", "Seed 42", "Seed 43", "S42", "S43", "Overall"]
    cell_text = []
    cell_colors = []
    for r in rows:
        unit = r["unit"]
        if unit == "pct":
            s42_s = fmt_pct(r["s42_value"])
            s43_s = fmt_pct(r["s43_value"])
        elif unit == "ratio":
            s42_s = f"{r['s42_value']:.3f}×" if is_finite_num(r["s42_value"]) else "—"
            s43_s = f"{r['s43_value']:.3f}×" if is_finite_num(r["s43_value"]) else "—"
        else:
            s42_s = fmt_num(r["s42_value"])
            s43_s = fmt_num(r["s43_value"])
        cell_text.append([
            r["criterion_id"],
            r["domain"].replace("_", " "),
            r["threshold"],
            s42_s,
            s43_s,
            "PASS" if r["s42_pass"] else "FAIL",
            "PASS" if r["s43_pass"] else "FAIL",
            "PASS" if r["overall_pass"] else "FAIL",
        ])
        row_bg = "#FFFFFF" if len(cell_text) % 2 == 0 else "#F8FAFC"
        c_row = [row_bg] * 5 + [
            "#DCFCE7" if r["s42_pass"] else "#FEE2E2",
            "#DCFCE7" if r["s43_pass"] else "#FEE2E2",
            "#DCFCE7" if r["overall_pass"] else "#FEE2E2",
        ]
        cell_colors.append(c_row)

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellColours=cell_colors,
        colColours=["#1E293B"] * len(col_labels),
        colWidths=[0.27, 0.12, 0.14, 0.105, 0.105, 0.08, 0.08, 0.10],
        loc="center",
        bbox=[0.01, 0.115, 0.98, 0.74],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.7)
    for (ri, ci), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        if ri == 0:
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif ci in (5, 6, 7):
            txt = cell.get_text().get_text()
            cell.get_text().set_color("#166534" if txt == "PASS" else "#991B1B")
            cell.get_text().set_fontweight("bold")
        elif ci == 0:
            cell.get_text().set_ha("left")

    # Footer box: candidate weight transparency + epistemic disclosure
    footer = mpatches.FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.085,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0,
        transform=ax.transAxes,
    )
    ax.add_patch(footer)
    adam_cw = adjudication["candidate_weights"]["diagnostic_R_adam_precond"]
    conv_cw = adjudication["candidate_weights"]["diagnostic_R_raw_conv"]
    line1 = (
        f"Candidate Weight Formula [{c_status}]:  "
        f"R_geo_raw = {fmt_num(cw['r_geo'], 3)}× → 1/R = {fmt_num(cw['w_exact_inv_r_geo'], 4)} → log-grid {cw['w_log_grid']}   |   "
        f"R_geo_adam = {fmt_num(adam_cw['r_geo'], 3)}× → grid {adam_cw['w_log_grid']}   |   "
        f"R_geo_conv = {fmt_num(conv_cw['r_geo'], 3)}× → grid {conv_cw['w_log_grid']}"
    )
    line2 = (
        "Epistemic bounds: Zero post-hoc threshold changes. H1 & H3 can coexist. n_train_seeds=2 and single physics repeat control cannot identify H2 training variance or establish causation. "
        "No training is run in Phase 3C."
    )
    ax.text(0.50, 0.064, line1, ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0F172A", transform=ax.transAxes)
    ax.text(0.50, 0.030, line2, ha="center", va="center", fontsize=7.4, color="#475569", transform=ax.transAxes)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- hypothesis contrast & report
def build_hypothesis_contrast(
    t1_data: Mapping[str, Any],
    wm_data: Mapping[str, Any],
    probe_data: Mapping[str, Any],
    forensics: Mapping[str, Any],
    repeat_ctrl: Mapping[str, Any],
    adjudication: Mapping[str, Any],
) -> list[dict[str, Any]]:
    r42_2k = t1_data["checkpoints"]["D'42_2000"]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"]
    r42_4k = t1_data["checkpoints"]["D'42_4000"]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"]
    r43_2k = t1_data["checkpoints"]["D'43_2000"]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"]
    r43_4k = t1_data["checkpoints"]["D'43_4000"]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"]
    a42_4k = t1_data["checkpoints"]["D'42_4000"]["summary"]["pooled"]["metrics"]["adam_diag.R_adam_precond.total"]["p50"]
    a43_4k = t1_data["checkpoints"]["D'43_4000"]["summary"]["pooled"]["metrics"]["adam_diag.R_adam_precond.total"]["p50"]

    rec42, _ = rel_pct(extract_wm_pool_scalar(wm_data, "D'42_4000", "pooled", "recon_l1"), extract_wm_pool_scalar(wm_data, "B42-D_4000", "pooled", "recon_l1"))
    rec43, _ = rel_pct(extract_wm_pool_scalar(wm_data, "D'43_4000", "pooled", "recon_l1"), extract_wm_pool_scalar(wm_data, "B43-D_4000", "pooled", "recon_l1"))
    dyn42, _ = rel_pct(extract_wm_pool_scalar(wm_data, "D'42_4000", "pooled", "wm_dynamics_loss"), extract_wm_pool_scalar(wm_data, "B42-D_4000", "pooled", "wm_dynamics_loss"))
    dyn43, _ = rel_pct(extract_wm_pool_scalar(wm_data, "D'43_4000", "pooled", "wm_dynamics_loss"), extract_wm_pool_scalar(wm_data, "B43-D_4000", "pooled", "wm_dynamics_loss"))
    bce42, _ = rel_pct(extract_wm_pool_scalar(wm_data, "D'42_4000", "pooled", "contact_bce"), extract_wm_pool_scalar(wm_data, "B42-D_4000", "pooled", "contact_bce"))
    bce43, _ = rel_pct(extract_wm_pool_scalar(wm_data, "D'43_4000", "pooled", "contact_bce"), extract_wm_pool_scalar(wm_data, "B43-D_4000", "pooled", "contact_bce"))

    p42 = probe_data["seeds"]["42"]["primary_views"]["pooled"]["paired_dp_minus_bd"]["iter_4000"]["heldout_ridge_delta"]
    p43 = probe_data["seeds"]["43"]["primary_views"]["pooled"]["paired_dp_minus_bd"]["iter_4000"]["heldout_ridge_delta"]

    return [
        {
            "hypothesis": "H1: Late gradient / capacity competition",
            "status_summary": "Partially supported / mixed under strict v1_2 threshold",
            "key_evidence": (
                f"R_raw medians: D'42@2k={r42_2k:.3f}×, D'42@4k={r42_4k:.3f}× (below 5.0× by -0.087×), "
                f"D'43@2k={r43_2k:.3f}×, D'43@4k={r43_4k:.3f}×; "
                f"R_adam_precond@4k: D'42={a42_4k:.3f}×, D'43={a43_4k:.3f}× (both >= 2.0× across pools); "
                f"WM@4k recon_l1 deltas: S42 {fmt_pct(rec42)}, S43 {fmt_pct(rec43)}; "
                f"wm_dynamics_loss: S42 {fmt_pct(dyn42)}, S43 {fmt_pct(dyn43)}; "
                f"contact_bce: S42 {fmt_pct(bce42)}, S43 {fmt_pct(bce43)}."
            ),
            "c1_pass": adjudication["criteria_summary"]["C1_t1_persistent_dominance"],
            "c2_pass": adjudication["criteria_summary"]["C2_t2_wm_same_endpoint_degradation"],
        },
        {
            "hypothesis": "H2: Run-to-run / seed variance",
            "status_summary": "UNIDENTIFIED (cannot be ruled in or out with n_train_seeds=2)",
            "key_evidence": (
                f"c310 clean_f0_es42 flips symmetrically across seeds (D'42 0/32 vs B42-D 32/32; D'43 32/32 vs B43-D 0/32; "
                f"B42-H1024 also 0/32 with identical lateral drift mode). Single repeat-control shows MuJoCo/Warp "
                f"physics collection is non-bitwise-reproducible (max_abs_diff={repeat_ctrl['summary']['max_abs_diff_all_float_keys']:.3f}). "
                f"With n_train_seeds=2 and 1 physics repeat, training variance is NOT identified and causation is NOT established."
            ),
            "c1_pass": None,
            "c2_pass": None,
        },
        {
            "hypothesis": "H3: Geometry representation improved vs dynamics/control unimproved or degraded",
            "status_summary": (
                "Supported on linear geometry readout"
                if adjudication["criteria_summary"]["C3_t2_probe_retained_geometry_gain"]
                else "Not supported on strict C3 linear geometry readout"
            ),
            "key_evidence": (
                f"Ridge probe@4k pooled heldout D' vs B-D: "
                f"S42 overall {fmt_pct(p42['overall_mae_m']['rel_pct'])}, edge {fmt_pct(p42['edge_mae_m']['rel_pct'])}; "
                f"S43 overall {fmt_pct(p43['overall_mae_m']['rel_pct'])}, edge {fmt_pct(p43['edge_mae_m']['rel_pct'])}. "
                f"Note: H1 and H3 can coexist; WM dynamics & contact losses are higher or mixed on D' vs B-D."
            ),
            "c3_pass": adjudication["criteria_summary"]["C3_t2_probe_retained_geometry_gain"],
        },
    ]


def render_report(
    *,
    protocol: Mapping[str, Any],
    adjudication: Mapping[str, Any],
    hypotheses: Sequence[Mapping[str, Any]],
    t1_data: Mapping[str, Any],
    wm_data: Mapping[str, Any],
    probe_data: Mapping[str, Any],
    repeat_ctrl: Mapping[str, Any],
    ledger: Mapping[str, Any],
    wm_mean_check: Mapping[str, float],
) -> str:
    cs = adjudication["criteria_summary"]
    cw_raw = adjudication["candidate_weights"]["primary_R_raw"]
    cw_adam = adjudication["candidate_weights"]["diagnostic_R_adam_precond"]
    cw_conv = adjudication["candidate_weights"]["diagnostic_R_raw_conv"]

    lines: list[str] = [
        "# Phase 3C Task T3-C Analysis Report: Strict Preregistered Adjudication & Synthesis",
        "",
        f"- **Generated at**: `{utc_iso()}`",
        f"- **Protocol**: `{protocol['schema_version']}` (zero post-hoc threshold modifications)",
        f"- **Execution mode**: Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`, Matplotlib `Agg`)",
        f"- **Formal Preregistered Verdict**: **`{adjudication['verdict']}`**",
        f"- **Candidate Weight Status**: **`{adjudication['candidate_weight_status']}`**",
        "",
        "## 1. Executive Summary & Formal Verdict",
        "",
        "| Criterion | Result | Notes |",
        "| :--- | :---: | :--- |",
        f"| **C1**: T1 Persistent Late Aux Dominance (iter 2000 & 4000, both seeds) | **{'PASS' if cs['C1_t1_persistent_dominance'] else 'FAIL'}** | `R_raw >= 5.0×`, `R_adam_precond >= 2.0×`, both pools `R_adam_precond >= 2.0×` |",
        f"| **C2**: T2-WM Same-Endpoint Degradation @ iter 4000 (both seeds & pools > 0) | **{'PASS' if cs['C2_t2_wm_same_endpoint_degradation'] else 'FAIL'}** | Triggered endpoints: `{cs['C2_triggered_endpoints'] or 'none'}` |",
        f"| **C3**: T2-Probe Retained Geometry Gain @ iter 4000 (heldout pooled + baselines + pools) | **{'PASS' if cs['C3_t2_probe_retained_geometry_gain'] else 'FAIL'}** | `<= -5.0%` vs `B-D` & both baselines on overall & edge; per-pool `D' < B-D` |",
        f"| **Veto Check**: Missing / Non-finite / Zero-denom (`<= 1e-12`) | **{'OK' if cs['all_finite_and_denom_ok'] else 'VETO'}** | Reasons: `{adjudication['veto_reasons'] or 'none'}` |",
        f"| **Formal Verdict** | **`{adjudication['verdict']}`** | Branch A iff C1 & C2 & C3 & finite/denom ok on both seeds |",
        "",
        "## 2. Full Preregistered Decision Matrix (Verbatim `v1_2`)",
        "",
        "| Criterion ID | Domain | Threshold | Seed 42 | Seed 43 | S42 | S43 | Overall |",
        "| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: |",
    ]
    for r in adjudication["decision_matrix_rows"]:
        u = r["unit"]
        s42_s = fmt_pct(r["s42_value"]) if u == "pct" else (f"{r['s42_value']:.4f}×" if is_finite_num(r["s42_value"]) else "—")
        s43_s = fmt_pct(r["s43_value"]) if u == "pct" else (f"{r['s43_value']:.4f}×" if is_finite_num(r["s43_value"]) else "—")
        lines.append(
            f"| `{r['criterion_id']}` | `{r['domain']}` | `{r['threshold']}` | {s42_s} | {s43_s} "
            f"| {'PASS' if r['s42_pass'] else 'FAIL'} | {'PASS' if r['s43_pass'] else 'FAIL'} | **{'PASS' if r['overall_pass'] else 'FAIL'}** |"
        )

    lines.extend([
        "",
        "## 3. Candidate Weight Derivation (Transparent Diagnostic)",
        "",
        f"> **Status**: **`{adjudication['candidate_weight_status']}`** — "
        + ("Eligible for external approval before any training." if adjudication["branch_a_pass"] else "**NOT formally proposed** because Branch A did not pass all preregistered criteria."),
        "",
        "| Ratio Basis (iter 4000 pooled median) | S42 | S43 | Geometric Mean `R_geo` | `1 / R_geo` | Log-Grid Snap (`[0.01, 0.02, 0.05, 0.1, 0.2]`, tie→lower) | Role |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| `R_raw` (total) | {fmt_num(cw_raw['r_s42'], 4)}× | {fmt_num(cw_raw['r_s43'], 4)}× | {fmt_num(cw_raw['r_geo'], 4)}× | {fmt_num(cw_raw['w_exact_inv_r_geo'], 4)} | **`{cw_raw['w_log_grid']}`** | {'Formal rule' if adjudication['branch_a_pass'] else 'Counterfactual only'} |",
        f"| `R_adam_precond` (total) | {fmt_num(cw_adam['r_s42'], 4)}× | {fmt_num(cw_adam['r_s43'], 4)}× | {fmt_num(cw_adam['r_geo'], 4)}× | {fmt_num(cw_adam['w_exact_inv_r_geo'], 4)} | `{cw_adam['w_log_grid']}` | Diagnostic |",
        f"| `R_raw` (conv layers) | {fmt_num(cw_conv['r_s42'], 4)}× | {fmt_num(cw_conv['r_s43'], 4)}× | {fmt_num(cw_conv['r_geo'], 4)}× | {fmt_num(cw_conv['w_exact_inv_r_geo'], 4)} | `{cw_conv['w_log_grid']}` | Diagnostic |",
        "",
        "## 4. Key Empirical Findings by Module",
        "",
        "### 4.1 T1 Frozen Late-Stage Gradient Diagnostics (`pooled`, n=8 paired batches)",
        "",
        "| Checkpoint | `R_raw` total (med / IQR) | `R_raw` conv (med) | `R_raw` mlp (med) | `R_adam_precond` total (med / IQR) | `cos(g_aux,g_recon)` total (med) | `cos(Δθ_comb,Δθ_recon)` (med) | `clip_scale` (med) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ck in ("D'42_2000", "D'42_4000", "D'43_2000", "D'43_4000"):
        m = t1_data["checkpoints"][ck]["summary"]["pooled"]["metrics"]
        rr = m["enc_grads.R_raw.total"]
        ra = m["adam_diag.R_adam_precond.total"]
        lines.append(
            f"| `{ck}` | {rr['p50']:.4f} / {rr['p75']-rr['p25']:.4f} | {m['enc_grads.R_raw.conv']['p50']:.4f} | {m['enc_grads.R_raw.mlp']['p50']:.4f} "
            f"| {ra['p50']:.4f} / {ra['p75']-ra['p25']:.4f} | {m['enc_grads.cos_aux_recon.total']['p50']:+.4f} "
            f"| {m['adam_diag.cos_delta_combined_recon.total']['p50']:+.4f} | {m['wm_grads.clip.clip_scale']['p50']:.4f} |"
        )

    lines.extend([
        "",
        "### 4.2 T2-Probe Offline Linear/Ridge Height Geometry (`iter 4000`, `pooled` heldout & `LOCO_8fold`)",
        "",
        "> Note on parity: `run_p3c_ridge_probe.py`'s internal summary check only verified `dp < baseline` on overall MAE, whereas this report enforces the exact verbatim `v1_2` protocol requiring `>= 5.0%` improvement over BOTH `const_zero` and `fit_mean` on BOTH `overall_mae_m` and `edge_mae_m`, plus per-pool `D' < B-D` strictly on both metrics.",
        "",
        "| Seed | Split | Model | Overall MAE (m) | Flat MAE (m) | Edge MAE (m) | R² overall | `D' vs B-D` overall Δ% | `D' vs B-D` edge Δ% |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s in SEEDS:
        sk = str(s)
        pv = probe_data["seeds"][sk]["primary_views"]["pooled"]["checkpoints"]
        bd_h = pv[f"B{s}-D_4000"]["heldout"]
        dp_h = pv[f"D'{s}_4000"]["heldout"]
        hd = probe_data["seeds"][sk]["primary_views"]["pooled"]["paired_dp_minus_bd"]["iter_4000"]["heldout_ridge_delta"]
        lines.append(f"| {s} | `heldout_pooled` | `B{s}-D` Ridge | {bd_h['ridge_probe']['overall_mae_m']:.4f} | {bd_h['ridge_probe']['flat_mae_m']:.4f} | {bd_h['ridge_probe']['edge_mae_m']:.4f} | {bd_h['ridge_probe']['r2_overall']:.4f} | — | — |")
        lines.append(f"| {s} | `heldout_pooled` | `D'{s}` Ridge | {dp_h['ridge_probe']['overall_mae_m']:.4f} | {dp_h['ridge_probe']['flat_mae_m']:.4f} | {dp_h['ridge_probe']['edge_mae_m']:.4f} | {dp_h['ridge_probe']['r2_overall']:.4f} | {fmt_pct(hd['overall_mae_m']['rel_pct'])} | {fmt_pct(hd['edge_mae_m']['rel_pct'])} |")
        lines.append(f"| {s} | `heldout_pooled` | `const_zero` | {dp_h['baseline_const_zero']['overall_mae_m']:.4f} | {dp_h['baseline_const_zero']['flat_mae_m']:.4f} | {dp_h['baseline_const_zero']['edge_mae_m']:.4f} | {dp_h['baseline_const_zero']['r2_overall']:.4f} | — | — |")
        lines.append(f"| {s} | `heldout_pooled` | `fit_mean` | {dp_h['baseline_fit_mean']['overall_mae_m']:.4f} | {dp_h['baseline_fit_mean']['flat_mae_m']:.4f} | {dp_h['baseline_fit_mean']['edge_mae_m']:.4f} | {dp_h['baseline_fit_mean']['r2_overall']:.4f} | — | — |")
        nl = dp_h["trained_nonlinear_height_head"]
        lines.append(f"| {s} | `heldout_pooled` | `D'{s}` NL head* | {nl['overall_mae_m']:.4f} | {nl['flat_mae_m']:.4f} | {nl['edge_mae_m']:.4f} | {nl['r2_overall']:.4f} | — | — |")
        lc = probe_data["seeds"][sk]["secondary_loco_cv"]
        lb = lc["checkpoints"][f"B{s}-D_4000"]["macro_mean"]["ridge_probe"]
        ld = lc["checkpoints"][f"D'{s}_4000"]["macro_mean"]["ridge_probe"]
        lpd = lc["paired_dp_minus_bd"]["iter_4000"]["macro_ridge_delta"]
        lines.append(f"| {s} | `LOCO_8fold_macro` | `B{s}-D` Ridge | {lb['overall_mae_m']:.4f} | {lb['flat_mae_m']:.4f} | {lb['edge_mae_m']:.4f} | {lb['r2_overall']:.4f} | — | — |")
        lines.append(f"| {s} | `LOCO_8fold_macro` | `D'{s}` Ridge | {ld['overall_mae_m']:.4f} | {ld['flat_mae_m']:.4f} | {ld['edge_mae_m']:.4f} | {ld['r2_overall']:.4f} | {fmt_pct(lpd['overall_mae_m']['rel_pct'])} | {fmt_pct(lpd['edge_mae_m']['rel_pct'])} |")

    lines.extend([
        "",
        "### 4.3 T2-WM Rollout Validity Summary (`iter 4000`, `pooled` mean check max diff = "
        f"`{max(wm_mean_check.values()):.2e}`)",
        "",
        "| Seed | Metric | `B-D` | `D'` | `pooled` Δ% | `from_B` Δ% | `from_Dp` Δ% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s in SEEDS:
        for m in ("recon_l1", "wm_dynamics_loss", "contact_bce"):
            vals = {}
            for pool in POOLS:
                dv = extract_wm_pool_scalar(wm_data, f"D'{s}_4000", pool, m)
                bv = extract_wm_pool_scalar(wm_data, f"B{s}-D_4000", pool, m)
                rp, _ = rel_pct(dv, bv)
                vals[pool] = (bv, dv, rp)
            lines.append(
                f"| {s} | `{m}` | {vals['pooled'][0]:.5f} | {vals['pooled'][1]:.5f} "
                f"| {fmt_pct(vals['pooled'][2])} | {fmt_pct(vals['from_B'][2])} | {fmt_pct(vals['from_Dp'][2])} |"
            )

    lines.extend([
        "",
        "## 5. Competing Hypotheses Contrast (H1 / H2 / H3)",
        "",
        "| Hypothesis | Assessment | Key Quantitative Evidence |",
        "| :--- | :--- | :--- |",
    ])
    for h in hypotheses:
        lines.append(f"| **{h['hypothesis']}** | {h['status_summary']} | {h['key_evidence']} |")

    dp42_k = "D'42_4000"
    dp42_r_raw = t1_data["checkpoints"][dp42_k]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.total"]["p50"]
    dp42_r_conv = t1_data["checkpoints"][dp42_k]["summary"]["pooled"]["metrics"]["enc_grads.R_raw.conv"]["p50"]
    dp42_r_margin = dp42_r_raw - 5.0
    lines.extend([
        "",
        "## 6. Sensitivity Notes (Strictly Separated from Formal Verdict)",
        "",
        "> These diagnostic notes do **NOT** modify or override the formal preregistered verdict above.",
        "",
        f"- **Near-threshold margin on C1 (`D'42_4000` `R_raw`)**: `D'42_4000` pooled median `R_raw = {dp42_r_raw:.4f}×` "
        f"(margin vs locked `>= 5.0×`: `{dp42_r_margin:+.4f}×`; `conv` layer median ratio is `{dp42_r_conv:.3f}×`).",
        "- **Repeat-control nondeterminism**: Same-seed `B42-D_4000` re-collection (`pool_s42_from_B` vs `pool_s42_from_B_rep2`) is NOT bitwise identical under native MuJoCo/Warp "
        f"(`max_abs_diff_all_float_keys = {repeat_ctrl['summary']['max_abs_diff_all_float_keys']:.3f}`, `total_depth0_diff_elements = {repeat_ctrl['summary']['total_depth0_diff_elements']}`), confirming why cross-model evaluation strictly shares the exact saved disk snapshot tensors.",
        "- **Phase 3C GPU accounting**: `phase3c_gpu_used_s = "
        f"{ledger['phase3c_budget']['phase3c_gpu_used_s']:.2f}` s (`{ledger['phase3c_budget']['phase3c_gpu_used_h']:.4f}` GPU-h); "
        f"project cumulative = `{ledger['phase3c_budget']['project_total_gpu_used_h']:.4f}` GPU-h; "
        f"rental wall-clock tracked separately (`{ledger['server_rental_tracking']['phase3c_rental_wall_h']:.4f}` h at last ledger write).",
        "- **Epistemic limits**: `n_train_seeds = 2` and a single physics repeat cannot identify H2 training variance or establish causation. H1 and H3 can coexist.",
        "",
        "## 7. Generated Artifacts & Figures (200 DPI)",
        "",
        "- CSV tables: `p3c_t1_grads_table.csv`, `p3c_t2_wm_table.csv`, `p3c_t2_probe_table.csv`, `p3c_t2_probe_per_clip.csv`, `p3c_decision_matrix.csv`",
        "- Figures: `fig1_t1_late_gradients_raw_vs_adam.png`, `fig2_t2_ridge_probe_geometry.png`, `fig3_t2_wm_validity_k1_to_k8.png`, `fig4_t2_failure_forensics_c310_c62.png`, `fig5_t3_preregistered_decision_matrix.png`",
        "- Structured summary: `analysis_summary_p3c.json` (`phase3c_analysis_summary_v1`)",
        "- Non-self-hashing manifest: `phase3c_artifact_manifest.json`",
        "",
    ])
    return "\n".join(lines)


# --------------------------------------------------------------------------- manifest builder
def build_manifest(p3c_root: Path, out_dir: Path, manifest_path: Path) -> dict[str, Any]:
    """Build non-self-hashing manifest of all Phase 3C protocol, lock, T1, T2, T3 & script files."""
    manifest_resolved = manifest_path.resolve()
    entries: list[dict[str, Any]] = []
    include_roots = [
        p3c_root / "T0_protocol",
        p3c_root / "T1_grads",
        p3c_root / "T2_probe_wm",
        out_dir,
        p3c_root / "scripts",
        p3c_root / "budget_ledger.json",
    ]
    seen: set[Path] = set()
    for root in include_roots:
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for fp in files:
            rp = fp.resolve()
            if rp == manifest_resolved or rp in seen:
                continue
            if "__pycache__" in rp.parts or rp.suffix in (".pyc", ".tmp", ".lock"):
                continue
            seen.add(rp)
            try:
                rel = rp.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                rel = rp.as_posix()
            entries.append({
                "path": rel,
                "bytes": int(rp.stat().st_size),
                "sha256": sha256_file(rp),
            })
    entries.sort(key=lambda e: e["path"])
    # Explicit invariant: manifest MUST NOT hash itself.
    manifest_rel = manifest_resolved.relative_to(REPO_ROOT).as_posix() if manifest_resolved.is_relative_to(REPO_ROOT) else manifest_resolved.as_posix()
    assert all(e["path"] != manifest_rel for e in entries), "Manifest must be non-self-hashing!"
    return {
        "schema_version": "phase3c_artifact_manifest_v1",
        "generated_at": utc_iso(),
        "self_excluded": True,
        "manifest_path": manifest_rel,
        "file_count": len(entries),
        "total_bytes": int(sum(e["bytes"] for e in entries)),
        "artifacts": entries,
    }


# --------------------------------------------------------------------------- main
def run_analysis(p3c_root: Path = P3C_ROOT, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = load_json(p3c_root / "T0_protocol" / "preregistered_protocol_p3c.json")
    frozen_lock = load_json(p3c_root / "T0_protocol" / "frozen_lock_p3c.json")
    repeat_ctrl = load_json(p3c_root / "T0_protocol" / "repeat_control_nondeterminism.json")
    t1_data = load_json(p3c_root / "T1_grads" / "t1_grad_diagnostics.json")
    wm_data = load_json(p3c_root / "T2_probe_wm" / "t2_wm_validity.json")
    probe_data = load_json(p3c_root / "T2_probe_wm" / "t2_ridge_probe.json")
    forensics = load_json(p3c_root / "T2_probe_wm" / "failure_episode_forensics.json")
    ledger = load_json(p3c_root / "budget_ledger.json")

    assert protocol["schema_version"] == "phase3c_preregistered_protocol_v1_2", f"Unexpected protocol: {protocol['schema_version']}"
    assert frozen_lock.get("overall_pass") is True, "Frozen lock did not pass!"
    assert probe_data.get("finite_all") is True, "Ridge probe finite_all != True!"

    wm_mean_check = verify_wm_means_match_batches(wm_data)
    assert max(wm_mean_check.values()) < 1e-12, f"WM mean mismatch vs batches: {wm_mean_check}"

    t1_in, wm_in, probe_in = extract_adjudication_inputs(t1_data, wm_data, probe_data)
    adjudication = adjudicate_decision(protocol=protocol, t1_metrics=t1_in, wm_metrics=wm_in, probe_metrics=probe_in)
    hypotheses = build_hypothesis_contrast(t1_data, wm_data, probe_data, forensics, repeat_ctrl, adjudication)

    # Write 5 CSV tables
    t1_rows = build_t1_csv_rows(t1_data)
    write_csv(
        out_dir / "p3c_t1_grads_table.csv",
        t1_rows,
        ["checkpoint", "arm", "seed", "iter", "pool", "metric", "n_batches", "mean", "std", "median", "iqr", "p10", "p25", "p50", "p75", "p90", "min", "max", "n_pos", "n_neg", "n_zero"],
    )
    wm_rows = build_wm_csv_rows(wm_data)
    write_csv(
        out_dir / "p3c_t2_wm_table.csv",
        wm_rows,
        ["checkpoint", "arm", "seed", "iter", "pool", "scope", "metric", "mean", "bd_mean", "dp_minus_bd_abs", "dp_minus_bd_rel_pct", "note"],
    )
    probe_rows, probe_clip_rows = build_probe_csv_rows(probe_data)
    write_csv(
        out_dir / "p3c_t2_probe_table.csv",
        probe_rows,
        ["seed", "checkpoint", "iter", "pool", "split", "model_kind", "n_samples", "n_episodes", "selected_alpha", "overall_mae_m", "flat_mae_m", "edge_mae_m", "overall_mae_norm", "flat_mae_norm", "edge_mae_norm", "r2_overall", "r2_flat", "r2_edge", "dp_vs_bd_overall_rel_pct", "dp_vs_bd_edge_rel_pct"],
    )
    write_csv(
        out_dir / "p3c_t2_probe_per_clip.csv",
        probe_clip_rows,
        ["seed", "iter", "split", "clip_id", "checkpoint", "n_samples", "n_episodes", "ridge_overall_mae_m", "ridge_flat_mae_m", "ridge_edge_mae_m", "ridge_r2_overall", "const_zero_overall_mae_m", "fit_mean_overall_mae_m", "nl_head_overall_mae_m", "nl_head_edge_mae_m", "dp_vs_bd_overall_rel_pct", "dp_vs_bd_edge_rel_pct"],
    )
    write_csv(
        out_dir / "p3c_decision_matrix.csv",
        adjudication["decision_matrix_rows"],
        ["criterion_id", "domain", "description", "unit", "threshold", "s42_value", "s43_value", "s42_pass", "s43_pass", "overall_pass", "note"],
    )

    # Render 5 figures at 200 DPI
    make_fig1_t1_gradients(t1_data, out_dir / "fig1_t1_late_gradients_raw_vs_adam.png")
    make_fig2_ridge_probe(probe_data, out_dir / "fig2_t2_ridge_probe_geometry.png")
    make_fig3_wm_validity(wm_data, out_dir / "fig3_t2_wm_validity_k1_to_k8.png")
    make_fig4_forensics(forensics, out_dir / "fig4_t2_failure_forensics_c310_c62.png")
    make_fig5_decision_matrix(adjudication, out_dir / "fig5_t3_preregistered_decision_matrix.png")

    # Summary JSON
    summary_payload = {
        "schema_version": "phase3c_analysis_summary_v1",
        "generated_at": utc_iso(),
        "cpu_only": True,
        "protocol_schema": protocol["schema_version"],
        "wm_summary_vs_batch_max_abs_diff": wm_mean_check,
        "ridge_probe_dedup_summary": {
            sk: probe_data["seeds"][sk]["deduplication"] for sk in ("42", "43")
        },
        "ridge_probe_episode_overlap": {
            sk: probe_data["seeds"][sk]["primary_split_meta"]["episode_overlap_count"] for sk in ("42", "43")
        },
        "ridge_probe_script_criterion_note": (
            "run_p3c_ridge_probe.py's internal summary flag only checks dp_ov < baseline_ov; "
            "this analysis_summary_p3c.json enforces the verbatim v1_2 rule (>= 5.0% improvement over BOTH "
            "const_zero and fit_mean on BOTH overall_mae_m and edge_mae_m, plus per-pool D' < B-D strictly)."
        ),
        "repeat_control_summary": repeat_ctrl["summary"],
        "budget_summary": {
            "phase3c_gpu_used_s": ledger["phase3c_budget"]["phase3c_gpu_used_s"],
            "phase3c_gpu_used_h": ledger["phase3c_budget"]["phase3c_gpu_used_h"],
            "project_total_gpu_used_h": ledger["phase3c_budget"]["project_total_gpu_used_h"],
            "phase3c_rental_wall_h": ledger["server_rental_tracking"]["phase3c_rental_wall_h"],
            "sum_check_passed": ledger["phase3c_budget"]["sum_check_passed"],
        },
        "adjudication": adjudication,
        "hypothesis_contrast": hypotheses,
        "sensitivity_notes_separated_from_verdict": [
            "D'42_4000 R_raw pooled median vs 5.0x threshold is reported purely as a diagnostic margin; formal verdict strictly enforces >= 5.0x.",
            "R_geo_adam and R_geo_conv candidate weights are reported for transparency alongside R_geo_raw; formal rule uses R_geo_raw only.",
            "n_train_seeds=2 and single physics repeat control cannot identify H2 training variance or establish causation.",
        ],
        "finite_all": True,
    }
    atomic_write_json(out_dir / "analysis_summary_p3c.json", summary_payload)

    # Markdown report
    report_md = render_report(
        protocol=protocol,
        adjudication=adjudication,
        hypotheses=hypotheses,
        t1_data=t1_data,
        wm_data=wm_data,
        probe_data=probe_data,
        repeat_ctrl=repeat_ctrl,
        ledger=ledger,
        wm_mean_check=wm_mean_check,
    )
    atomic_write_text(out_dir / "t3_c_analysis_report.md", report_md)

    # Non-self-hashing manifest (written LAST!)
    manifest_path = out_dir / "phase3c_artifact_manifest.json"
    manifest = build_manifest(p3c_root, out_dir, manifest_path)
    atomic_write_json(manifest_path, manifest)

    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3C Task T3-C analysis, figures & manifest (CPU-only).")
    parser.add_argument("--p3c-root", type=Path, default=P3C_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    summary = run_analysis(args.p3c_root, args.out_dir)
    adj = summary["adjudication"]
    print(f"[T3-C] Verdict: {adj['verdict']}")
    print(f"[T3-C] Criteria: {adj['criteria_summary']}")
    cw = adj["candidate_weights"]["primary_R_raw"]
    print(f"[T3-C] Candidate weight ({adj['candidate_weight_status']}): R_geo_raw={cw['r_geo']}, w_exact={cw['w_exact_inv_r_geo']}, w_grid={cw['w_log_grid']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
