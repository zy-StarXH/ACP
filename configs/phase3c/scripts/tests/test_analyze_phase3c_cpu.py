#!/usr/bin/env python3
"""CPU unit tests for `artifacts/phase3c/scripts/analyze_phase3c.py`."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = REPO_ROOT / "artifacts" / "phase3c" / "scripts"
P3C_ROOT = REPO_ROOT / "artifacts" / "phase3c"
OUT_DIR = P3C_ROOT / "T3_analysis"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_phase3c as A  # noqa: E402


def _load_protocol() -> dict:
    with (P3C_ROOT / "T0_protocol" / "preregistered_protocol_p3c.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _passing_inputs() -> tuple[dict, dict, dict]:
    t1 = {
        f"{s}_{it}": {
            "R_raw_pooled_med": 5.0,
            "R_raw_from_B_med": 5.0,
            "R_raw_from_Dp_med": 5.0,
            "R_adam_pooled_med": 2.0,
            "R_adam_from_B_med": 2.0,
            "R_adam_from_Dp_med": 2.0,
            "R_raw_conv_pooled_med": 8.0,
        }
        for s in (42, 43)
        for it in (2000, 4000)
    }
    wm = {
        str(s): {
            pool: {
                "recon_l1": {"dp": 21.0, "b": 20.0},          # +5.0% exact in IEEE-754
                "wm_dynamics_loss": {"dp": 0.20, "b": 0.20},  # 0.0%
                "contact_bce": {"dp": 0.04, "b": 0.04},       # 0.0%
            }
            for pool in ("pooled", "from_B", "from_Dp")
        }
        for s in (42, 43)
    }
    probe = {
        str(s): {
            pool: {
                "dp_ridge": {"overall_mae_m": 19.0, "edge_mae_m": 19.0},
                "bd_ridge": {"overall_mae_m": 20.0, "edge_mae_m": 20.0},
                "const_zero": {"overall_mae_m": 40.0, "edge_mae_m": 40.0},
                "fit_mean": {"overall_mae_m": 20.0, "edge_mae_m": 20.0},
            }
            for pool in ("pooled", "from_B", "from_Dp")
        }
        for s in (42, 43)
    }
    return t1, wm, probe


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- decision-tree edge cases
def test_exact_boundary_all_pass_branch_a():
    proto = _load_protocol()
    t1, wm, probe = _passing_inputs()
    res = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res["verdict"] == A.BRANCH_A
    assert res["branch_a_pass"] is True
    assert res["all_finite_and_denom_ok"] is True
    assert res["candidate_weight_status"] == "formal_proposal"
    assert res["criteria_summary"]["C2_triggered_endpoints"] == ["W1"]


def test_r_raw_4_99_fails_vs_5_00_passes():
    proto = _load_protocol()
    t1, wm, probe = _passing_inputs()
    t1["42_4000"]["R_raw_pooled_med"] = 4.99
    res_fail = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res_fail["criteria_summary"]["C1_t1_persistent_dominance"] is False
    assert res_fail["verdict"] == A.BRANCH_B
    assert res_fail["candidate_weight_status"] == "counterfactual_diagnostic_only_NOT_proposed"

    t1["42_4000"]["R_raw_pooled_med"] = 5.00
    res_pass = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res_pass["criteria_summary"]["C1_t1_persistent_dominance"] is True
    assert res_pass["verdict"] == A.BRANCH_A


def test_c1_per_pool_adam_reversal_vetoes():
    proto = _load_protocol()
    t1, wm, probe = _passing_inputs()
    t1["43_2000"]["R_adam_from_Dp_med"] = 1.999
    res = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res["criteria_summary"]["C1_t1_persistent_dominance"] is False
    assert res["verdict"] == A.BRANCH_B


def test_c2_pool_reversal_and_different_endpoint_veto():
    proto = _load_protocol()
    t1, wm, probe = _passing_inputs()
    # Pool reversal on W1 for seed 43
    wm["43"]["from_Dp"]["recon_l1"] = {"dp": 0.099, "b": 0.100}
    res_rev = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res_rev["criteria_summary"]["C2_t2_wm_same_endpoint_degradation"] is False
    assert res_rev["verdict"] == A.BRANCH_B

    # Different endpoints across seeds (W2 on s42, W3 on s43) must NOT pass C2
    t1, wm, probe = _passing_inputs()
    for pool in ("pooled", "from_B", "from_Dp"):
        wm["42"][pool]["recon_l1"] = {"dp": 0.100, "b": 0.100}
        wm["43"][pool]["recon_l1"] = {"dp": 0.100, "b": 0.100}
        wm["42"][pool]["wm_dynamics_loss"] = {"dp": 0.210, "b": 0.200}  # +5% on s42
        wm["43"][pool]["contact_bce"] = {"dp": 0.042, "b": 0.040}       # +5% on s43
    res_diff = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res_diff["criteria_summary"]["C2_t2_wm_same_endpoint_degradation"] is False
    assert res_diff["verdict"] == A.BRANCH_B


def test_c3_baseline_5pct_and_pool_reversal_veto():
    proto = _load_protocol()
    t1, wm, probe = _passing_inputs()
    # D' beats fit_mean by only ~4.5% on edge (should fail verbatim v1_2!)
    probe["43"]["pooled"]["fit_mean"]["edge_mae_m"] = 19.9
    res_base = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res_base["criteria_summary"]["C3_t2_probe_retained_geometry_gain"] is False
    assert res_base["verdict"] == A.BRANCH_B

    # Pool reversal on from_B edge
    t1, wm, probe = _passing_inputs()
    probe["42"]["from_B"]["dp_ridge"]["edge_mae_m"] = 20.1
    res_pool = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res_pool["criteria_summary"]["C3_t2_probe_retained_geometry_gain"] is False
    assert res_pool["verdict"] == A.BRANCH_B


@pytest.mark.parametrize("bad_denom", [0.0, 1e-12, -0.05, float("nan"), None])
def test_zero_or_nonfinite_denominator_vetoes(bad_denom):
    proto = _load_protocol()
    t1, wm, probe = _passing_inputs()
    wm["42"]["pooled"]["recon_l1"]["b"] = bad_denom
    res = A.adjudicate_decision(protocol=proto, t1_metrics=t1, wm_metrics=wm, probe_metrics=probe)
    assert res["all_finite_and_denom_ok"] is False
    assert len(res["veto_reasons"]) > 0
    assert res["verdict"] == A.BRANCH_B


def test_log_grid_tie_breaks_to_lower():
    grid = [0.01, 0.02, 0.05, 0.1, 0.2]
    # Exact geometric midpoint between 0.05 and 0.10
    mid_05_10 = math.sqrt(0.05 * 0.10)
    assert A.nearest_log_grid(mid_05_10, grid) == 0.05
    # Exact geometric midpoint between 0.10 and 0.20
    mid_10_20 = math.sqrt(0.10 * 0.20)
    assert A.nearest_log_grid(mid_10_20, grid) == 0.10
    # Exact geometric midpoint between 0.01 and 0.02
    mid_01_02 = math.sqrt(0.01 * 0.02)
    assert A.nearest_log_grid(mid_01_02, grid) == 0.01
    # Slightly above midpoint snaps higher
    assert A.nearest_log_grid(mid_10_20 * 1.01, grid) == 0.20
    # Non-positive / NaN -> None
    assert A.nearest_log_grid(0.0, grid) is None
    assert A.nearest_log_grid(float("nan"), grid) is None


# --------------------------------------------------------------------------- real disk artifact checks
def test_real_outputs_manifest_pngs_csvs_and_ridge_probe():
    summary_path = OUT_DIR / "analysis_summary_p3c.json"
    manifest_path = OUT_DIR / "phase3c_artifact_manifest.json"
    probe_path = P3C_ROOT / "T2_probe_wm" / "t2_ridge_probe.json"

    assert summary_path.is_file()
    assert manifest_path.is_file()
    assert probe_path.is_file()

    # No NaN/Inf in summary or ridge probe
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    assert A.find_nonfinite(summary) == []
    assert A.find_nonfinite(probe) == []
    assert summary["schema_version"] == "phase3c_analysis_summary_v1"
    assert summary["protocol_schema"] == "phase3c_preregistered_protocol_v1_2"
    assert probe["finite_all"] is True
    assert summary["adjudication"]["verdict"] in (A.BRANCH_A, A.BRANCH_B)

    # Zero episode leakage in ridge probe
    for sk in ("42", "43"):
        assert probe["seeds"][sk]["primary_split_meta"]["episode_overlap_count"] == 0
        assert probe["seeds"][sk]["deduplication"]["dedup_count"] <= probe["seeds"][sk]["deduplication"]["raw_count"]

    # Non-self-hashing manifest & SHA-256 verification of EVERY listed file
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["self_excluded"] is True
    rel_manifest = manifest_path.resolve().relative_to(REPO_ROOT).as_posix()
    listed_paths = [e["path"] for e in manifest["artifacts"]]
    assert rel_manifest not in listed_paths
    assert len(listed_paths) == len(set(listed_paths))
    for entry in manifest["artifacts"]:
        fp = REPO_ROOT / entry["path"]
        assert fp.is_file(), f"Missing manifest artifact: {entry['path']}"
        assert fp.stat().st_size == entry["bytes"], f"Byte mismatch: {entry['path']}"
        assert _sha256(fp) == entry["sha256"], f"SHA-256 mismatch: {entry['path']}"

    # All 5 CSVs exist and are non-empty with valid rows
    for csv_name in (
        "p3c_t1_grads_table.csv",
        "p3c_t2_wm_table.csv",
        "p3c_t2_probe_table.csv",
        "p3c_t2_probe_per_clip.csv",
        "p3c_decision_matrix.csv",
    ):
        cp = OUT_DIR / csv_name
        assert cp.is_file() and cp.stat().st_size > 100
        with cp.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) > 0, f"Empty CSV: {csv_name}"
        for r in rows:
            for k, v in r.items():
                assert v not in ("nan", "NaN", "inf", "-inf", "Infinity", "-Infinity"), f"Non-finite in {csv_name}.{k}"

    # All 5 PNGs decode cleanly, non-empty, >= 1000 px wide
    for png_name in (
        "fig1_t1_late_gradients_raw_vs_adam.png",
        "fig2_t2_ridge_probe_geometry.png",
        "fig3_t2_wm_validity_k1_to_k8.png",
        "fig4_t2_failure_forensics_c310_c62.png",
        "fig5_t3_preregistered_decision_matrix.png",
    ):
        pp = OUT_DIR / png_name
        assert pp.is_file() and pp.stat().st_size > 10_000
        with Image.open(pp) as im:
            im.verify()
        with Image.open(pp) as im:
            w, h = im.size
            assert w >= 1000 and h >= 600, f"Unexpected size for {png_name}: {w}x{h}"
