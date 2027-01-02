#!/usr/bin/env python3
"""Pure-CPU unit tests for Phase 3C offline linear/Ridge geometry probe."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge as SklearnRidge

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import p3c_common as C  # noqa: E402
import run_p3c_ridge_probe as RP  # noqa: E402

PYTHON = sys.executable


# --------------------------------------------------------------------------- 1. Episode-disjoint split
def test_stratified_episode_split_zero_leakage_and_exact_union() -> None:
    pool_names, kinds, clip_ids, ep_uids = [], [], [], []
    # Reuse the SAME integer episode_uid range across pools (unique per clip within each pool)
    # to prove split & leakage keys are scoped by (pool_name, episode_uid).
    for pool_name, kind in (("pool_s42_from_B", "from_B"), ("pool_s42_from_Dp", "from_Dp")):
        for ci, cid in enumerate(C.TRAIN8):
            for local_u in range(1, 11):  # 10 episodes per (pool, clip) -> 7 fit, 3 heldout
                uid = ci * 100 + local_u
                for _ in range(4):
                    pool_names.append(pool_name)
                    kinds.append(kind)
                    clip_ids.append(cid)
                    ep_uids.append(uid)

    pn = np.asarray(pool_names, dtype=object)
    kd = np.asarray(kinds, dtype=object)
    cl = np.asarray(clip_ids, dtype=np.int64)
    ep = np.asarray(ep_uids, dtype=np.int64)

    sp1 = RP.build_stratified_episode_split(pn, kd, cl, ep)
    sp2 = RP.build_stratified_episode_split(pn, kd, cl, ep)

    # Deterministic across repeated calls.
    assert np.array_equal(sp1["is_fit"], sp2["is_fit"])
    assert np.array_equal(sp1["is_heldout"], sp2["is_heldout"])
    assert sp1["episode_overlap_count"] == 0
    assert sp1["warnings"] == []

    # Exact zero overlap of (pool_name, episode_uid) globally and within every view.
    for vname in RP.VIEWS:
        f_idx = sp1["views"][vname]["fit_idx"]
        h_idx = sp1["views"][vname]["heldout_idx"]
        f_eps = {(str(pn[i]), int(ep[i])) for i in f_idx.tolist()}
        h_eps = {(str(pn[i]), int(ep[i])) for i in h_idx.tolist()}
        assert len(f_eps & h_eps) == 0
        # Every Train-8 clip present in both fit and heldout.
        assert set(cl[f_idx].tolist()) == set(C.TRAIN8)
        assert set(cl[h_idx].tolist()) == set(C.TRAIN8)

    # Exact 7/3 episode split inside every (pool, clip) stratum.
    for st in sp1["strata"].values():
        assert st["n_episodes"] == 10
        assert st["n_fit_episodes"] == 7
        assert st["n_heldout_episodes"] == 3

    # Exact union property: pooled == from_B ∪ from_Dp.
    assert set(sp1["views"]["pooled"]["fit_idx"].tolist()) == (
        set(sp1["views"]["from_B"]["fit_idx"].tolist()) | set(sp1["views"]["from_Dp"]["fit_idx"].tolist())
    )
    assert set(sp1["views"]["pooled"]["heldout_idx"].tolist()) == (
        set(sp1["views"]["from_B"]["heldout_idx"].tolist()) | set(sp1["views"]["from_Dp"]["heldout_idx"].tolist())
    )


    # Verify the zero-leakage guard raises if a single (pool_name, episode_uid) ever spans two clips.
    pn_bad = np.asarray(["pool_s42_from_B"] * 40, dtype=object)
    kd_bad = np.asarray(["from_B"] * 40, dtype=object)
    cl_bad = np.asarray([C.TRAIN8[0]] * 20 + [C.TRAIN8[1]] * 20, dtype=np.int64)
    ep_bad = np.asarray(list(range(20)) + list(range(20)), dtype=np.int64)
    with pytest.raises(RuntimeError, match="episode leakage detected"):
        RP.build_stratified_episode_split(pn_bad, kd_bad, cl_bad, ep_bad)


def test_stratified_split_warns_when_stratum_has_single_episode() -> None:
    pn = np.asarray(["pool_s42_from_B"] * 5, dtype=object)
    kd = np.asarray(["from_B"] * 5, dtype=object)
    cl = np.asarray([C.TRAIN8[0]] * 5, dtype=np.int64)
    ep = np.asarray([99] * 5, dtype=np.int64)
    sp = RP.build_stratified_episode_split(pn, kd, cl, ep)
    assert any("only 1 episode" in w for w in sp["warnings"])
    assert int(sp["is_fit"].sum()) == 5
    assert int(sp["is_heldout"].sum()) == 0


# --------------------------------------------------------------------------- 2. Paired alignment & deduplication
def test_paired_deduplication_identical_and_mismatch_raises(tmp_path: Path) -> None:
    syn_root = RP.generate_synthetic_latents_dir(
        tmp_path / "latents",
        samples_per_batch=32,
        episodes_per_clip_per_pool=4,
        duplicate_pairs_per_pool=5,
    )
    loaded = RP.load_all_checkpoints(latents_root=syn_root, verify_meta=True)
    aligned = RP.align_and_deduplicate_seed_records(42, loaded)

    dd = aligned["dedup"]
    assert dd["raw_count"] == 8 * 32
    assert dd["duplicates_removed"] == 10  # 5 duplicates injected per pool * 2 pools
    assert dd["dedup_count"] == 8 * 32 - 10
    assert dd["identical_across_checkpoints"] == aligned["checkpoint_keys"]
    assert len(aligned["checkpoint_keys"]) == 4
    for k in aligned["checkpoint_keys"]:
        assert aligned["z_by_key"][k].shape == (dd["dedup_count"], 64)

    # Corrupt one checkpoint's aux_height_tgt -> must raise ValueError immediately.
    bad_loaded = {k: dict(v) for k, v in loaded.items()}
    bad_payload = dict(loaded["D'42_4000"]["payload"])
    bad_batches = [dict(b) for b in bad_payload["batches"]]
    bad_batches[0] = dict(bad_batches[0])
    bad_batches[0]["aux_height_tgt"] = bad_batches[0]["aux_height_tgt"].clone()
    bad_batches[0]["aux_height_tgt"][0, 0] += 1e-3
    bad_payload["batches"] = bad_batches
    bad_loaded["D'42_4000"]["payload"] = bad_payload

    with pytest.raises(ValueError, match="alignment value mismatch on aux_height_tgt"):
        RP.align_and_deduplicate_seed_records(42, bad_loaded)

    # Corrupt one checkpoint's episode_uid -> must raise ValueError immediately.
    bad_loaded2 = {k: dict(v) for k, v in loaded.items()}
    bad_payload2 = dict(loaded["B42-D_2000"]["payload"])
    bad_batches2 = [dict(b) for b in bad_payload2["batches"]]
    bad_batches2[1] = dict(bad_batches2[1])
    bad_batches2[1]["episode_uid"] = bad_batches2[1]["episode_uid"].clone()
    bad_batches2[1]["episode_uid"][2] += 1
    bad_payload2["batches"] = bad_batches2
    bad_loaded2["B42-D_2000"]["payload"] = bad_payload2

    with pytest.raises(ValueError, match="alignment value mismatch on episode_uid"):
        RP.align_and_deduplicate_seed_records(42, bad_loaded2)


def test_meta_sha_tamper_raises(tmp_path: Path) -> None:
    syn_root = RP.generate_synthetic_latents_dir(
        tmp_path / "latents", samples_per_batch=16, episodes_per_clip_per_pool=4, duplicate_pairs_per_pool=0
    )
    meta_p = syn_root / "B42-D_4000" / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["latents_pt_sha256"] = "0" * 64
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        RP.load_all_checkpoints(latents_root=syn_root, verify_meta=True)


# --------------------------------------------------------------------------- 3. Closed-form Ridge accuracy & baselines
def test_ridge_matches_sklearn_and_analytic_and_beats_baselines() -> None:
    rng = np.random.default_rng(123)
    n_fit, n_test, d, m = 400, 150, 64, 63
    X_fit = rng.normal(3.0, 2.5, size=(n_fit, d))
    X_fit[:, 7] = 5.0  # constant feature must be clamped cleanly by std_min
    X_test = rng.normal(3.0, 2.5, size=(n_test, d))
    X_test[:, 7] = 5.0

    W_true = rng.normal(0.0, 0.4, size=(d, m))
    b_true = rng.normal(0.5, 0.2, size=(1, m))
    Y_fit = X_fit @ W_true + b_true + rng.normal(0.0, 0.1, size=(n_fit, m))
    Y_test = X_test @ W_true + b_true + rng.normal(0.0, 0.1, size=(n_test, m))

    for alpha in (1e-3, 1.0, 100.0):
        m_svd = RP.fit_ridge_closed_form(X_fit, Y_fit, alpha, solver="svd")
        m_sol = RP.fit_ridge_closed_form(X_fit, Y_fit, alpha, solver="solve")
        p_svd = RP.predict_ridge(m_svd, X_test)
        p_sol = RP.predict_ridge(m_sol, X_test)

        # Match sklearn Ridge fitted on identically standardized features.
        x_mean, x_std = RP.fit_standardizer(X_fit)
        Xs_fit = RP.apply_standardizer(X_fit, x_mean, x_std)
        Xs_test = RP.apply_standardizer(X_test, x_mean, x_std)
        sk = SklearnRidge(alpha=alpha, fit_intercept=True, solver="svd")
        sk.fit(Xs_fit, Y_fit)
        p_sk = sk.predict(Xs_test)

        np.testing.assert_allclose(p_svd, p_sol, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(p_svd, p_sk, rtol=1e-9, atol=1e-9)

    # Verify linear Ridge beats const_zero and fit_mean decisively on heldout data.
    best = RP.fit_ridge_closed_form(X_fit, Y_fit, 1e-2)
    pred_m = RP.predict_ridge(best, X_test) * C.HEIGHT_TARGET_SCALE_M
    tgt_m = Y_test * C.HEIGHT_TARGET_SCALE_M
    mean_m = np.broadcast_to(Y_fit.mean(axis=0, keepdims=True) * C.HEIGHT_TARGET_SCALE_M, tgt_m.shape)

    mr = RP.compute_height_metrics(pred_m, tgt_m)
    mz = RP.compute_height_metrics(np.zeros_like(tgt_m), tgt_m)
    mm = RP.compute_height_metrics(mean_m, tgt_m)
    assert mr["overall_mae_m"] < 0.05 * mz["overall_mae_m"]
    assert mr["overall_mae_m"] < 0.05 * mm["overall_mae_m"]
    assert mr["r2_overall"] > 0.99


# --------------------------------------------------------------------------- 4. Inner CV & zero heldout leakage
def test_inner_cv_selects_sensible_alpha_without_touching_heldout() -> None:
    rng = np.random.default_rng(77)
    n, d, m = 320, 32, 16
    groups = [("p", i // 8) for i in range(n)]  # 40 episodes

    # Low-noise linear signal -> small alpha should be selected.
    X_lin = rng.normal(0.0, 1.0, size=(n, d))
    W_true = rng.normal(0.0, 0.5, size=(d, m))
    Y_lin = X_lin @ W_true + rng.normal(0.0, 0.02, size=(n, m))
    cv_lin = RP.select_alpha_group_cv(X_lin, Y_lin, groups)
    assert cv_lin["selected_alpha"] <= 1.0
    assert cv_lin["inner_cv_n_folds"] == 5

    # Pure random noise -> largest alpha should be preferred to shrink toward fit mean.
    X_noise = rng.normal(0.0, 1.0, size=(n, d))
    Y_noise = rng.normal(0.0, 1.0, size=(n, m))
    cv_noise = RP.select_alpha_group_cv(X_noise, Y_noise, groups)
    assert cv_noise["selected_alpha"] >= 100.0

    # End-to-end heldout invariance: wildly corrupt heldout X and Y in one view -> fit stats & alpha* MUST NOT change.
    pn = np.asarray(["pool_s42_from_B"] * 240, dtype=object)
    kd = np.asarray(["from_B"] * 240, dtype=object)
    # 8 clips × 10 distinct episodes per clip × 3 frames per episode = 240 samples.
    cl = np.asarray([C.TRAIN8[i // 30] for i in range(240)], dtype=np.int64)
    ep = np.asarray([(i // 3) for i in range(240)], dtype=np.int64)
    sp = RP.build_stratified_episode_split(pn, kd, cl, ep)
    fit_idx = sp["views"]["pooled"]["fit_idx"]
    held_idx = sp["views"]["pooled"]["heldout_idx"]

    X_all = rng.normal(0.0, 1.0, size=(240, 64))
    Y_m_all = (X_all @ rng.normal(0.0, 0.05, size=(64, 63)))
    edge, flat = RP.edge_flat_masks_y_major(Y_m_all)
    aligned = {
        "z_by_key": {"B42-D_4000": X_all.copy()},
        "aux_m": Y_m_all.copy(),
        "aux_norm": Y_m_all / C.HEIGHT_TARGET_SCALE_M,
        "edge_mask": edge,
        "flat_mask": flat,
        "clip_id": cl,
        "pool_name": pn,
        "episode_uid": ep,
        "pred_h_by_key": {"B42-D_4000": None},
    }
    res_clean = RP._evaluate_split_bundle(aligned, "B42-D_4000", fit_idx, held_idx)

    # Poison heldout split aggressively.
    aligned_poison = dict(aligned)
    X_poison = X_all.copy()
    Y_poison = Y_m_all.copy()
    X_poison[held_idx] = 1e4
    Y_poison[held_idx] = -50.0
    aligned_poison["z_by_key"] = {"B42-D_4000": X_poison}
    aligned_poison["aux_m"] = Y_poison
    aligned_poison["aux_norm"] = Y_poison / C.HEIGHT_TARGET_SCALE_M
    res_poison = RP._evaluate_split_bundle(aligned_poison, "B42-D_4000", fit_idx, held_idx)

    assert res_clean["selected_alpha"] == res_poison["selected_alpha"]
    assert res_clean["inner_cv"]["inner_cv_mse_by_alpha"] == res_poison["inner_cv"]["inner_cv_mse_by_alpha"]
    assert res_clean["standardization"] == res_poison["standardization"]
    assert res_clean["fit"]["ridge_probe"] == res_poison["fit"]["ridge_probe"]


# --------------------------------------------------------------------------- 5. Unseen-4 rejection
@pytest.mark.parametrize("unseen_cid", list(C.UNSEEN4))
def test_unseen4_clip_raises_immediately(tmp_path: Path, unseen_cid: int) -> None:
    syn_root = RP.generate_synthetic_latents_dir(
        tmp_path / f"latents_{unseen_cid}",
        samples_per_batch=16,
        episodes_per_clip_per_pool=4,
        duplicate_pairs_per_pool=0,
        inject_unseen_clip=unseen_cid,
    )
    loaded = RP.load_all_checkpoints(latents_root=syn_root, verify_meta=True)
    with pytest.raises(ValueError, match="forbidden UNSEEN clip"):
        RP.run_probe_from_loaded(loaded)


# --------------------------------------------------------------------------- 6. Flat / edge mask exact match
def test_edge_flat_mask_matches_p3c_common_exactly() -> None:
    rng = np.random.default_rng(999)
    # Mix random grids with an exact 0.05 m step boundary and asymmetric y vs x gradients.
    grids = rng.normal(0.0, 0.04, size=(12, 7, 9)).astype(np.float32)
    grids[0] = 0.0
    grids[0, 3:, :] = 0.05  # exact threshold boundary in y
    grids[1] = 0.0
    grids[1, :, 5:] = 0.0499  # strictly below threshold in x
    grids[2] = 0.0
    grids[2, 2, 7] = 0.12  # single spike -> center + 4 neighbors flagged

    target_m = grids.reshape(12, 63)
    edge_np, flat_np = RP.edge_flat_masks_y_major(target_m)
    edge_ref = C.edge_flags_y_major(torch.from_numpy(grids)).numpy().reshape(12, 63)
    flat_ref = ~edge_ref

    assert np.array_equal(edge_np, edge_ref)
    assert np.array_equal(flat_np, flat_ref)
    assert np.all(edge_np ^ flat_np)
    # Verify exact boundary semantics on synthetic samples 0, 1, 2.
    assert edge_np[0].sum() == 2 * 9  # rows 2 and 3 across all 9 columns
    assert edge_np[1].sum() == 0
    assert edge_np[2].sum() == 5  # spike + 4 orthogonal neighbors


# --------------------------------------------------------------------------- 7. Full end-to-end synthetic pipeline
def test_end_to_end_synthetic_pipeline_json_md_and_separation(tmp_path: Path) -> None:
    syn_root = RP.generate_synthetic_latents_dir(
        tmp_path / "latents",
        rng_seed=2027,
        samples_per_batch=128,
        episodes_per_clip_per_pool=6,
        duplicate_pairs_per_pool=6,
        dp_noise_std=0.08,
        bd_noise_std=0.45,
    )
    loaded = RP.load_all_checkpoints(latents_root=syn_root, verify_meta=True)
    res = RP.run_probe_from_loaded(loaded, source_label="pytest_synthetic")

    assert res["schema_version"] == RP.SCHEMA_VERSION
    assert res["finite_all"] is True
    assert res["cpu_only"] is True
    assert res["allowed_motion_ids"] == list(C.TRAIN8)
    assert res["forbidden_heldout_motion_ids"] == list(C.UNSEEN4)
    assert res["preregistered_criterion_check"]["both_seeds_pass"] is True

    # Write strict JSON (allow_nan=False) & Markdown and validate round-trip.
    out_json = tmp_path / "t2_ridge_probe.json"
    out_md = tmp_path / "t2_ridge_probe.md"
    C.atomic_write_json(out_json, res, stop_at=tmp_path)
    md = RP.render_markdown(res)
    out_md.write_text(md, encoding="utf-8")

    reloaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert reloaded["finite_all"] is True
    assert "Preregistered Criterion Check" in md
    assert "D' Trained NL Head" in md
    assert "LOCO 8-Fold CV" in md

    for sk in ("42", "43"):
        sd = reloaded["seeds"][sk]
        assert sd["primary_split_meta"]["episode_overlap_count"] == 0
        assert sd["deduplication"]["duplicates_removed"] == 12
        for vname in RP.VIEWS:
            pv = sd["primary_views"][vname]
            assert set(pv["checkpoints"].keys()) == set(sd["checkpoint_keys"])
            for ck_key, ck_val in pv["checkpoints"].items():
                is_dp = ck_key.startswith("D'")
                h = ck_val["heldout"]
                # Verify separation of nonlinear head from linear ridge probe.
                if is_dp:
                    assert h["trained_nonlinear_height_head"]["label"] == "nonlinear_trained_head_not_comparable_as_linear_probe"
                    assert math.isfinite(h["trained_nonlinear_height_head"]["overall_mae_m"])
                else:
                    assert h["trained_nonlinear_height_head"] is None
                # Per-clip Train-8 breakdown complete.
                assert set(ck_val["heldout_per_clip"].keys()) == {str(c) for c in C.TRAIN8}
                # Check finite metrics.
                for mkey in ("overall_mae_m", "flat_mae_m", "edge_mae_m", "overall_mae_norm", "flat_mae_norm", "edge_mae_norm"):
                    assert math.isfinite(h["ridge_probe"][mkey])
                    assert math.isfinite(h["baseline_const_zero"][mkey])
                    assert math.isfinite(h["baseline_fit_mean"][mkey])

        # Verify LOCO 8-fold CV complete.
        loco = sd["secondary_loco_cv"]
        for ck_key, lck in loco["checkpoints"].items():
            assert lck["macro_mean"]["ridge_probe"]["n_clips"] == 8
            assert set(lck["per_clip"].keys()) == {str(c) for c in C.TRAIN8}
            assert math.isfinite(lck["macro_mean"]["ridge_probe"]["overall_mae_m"])


def test_end_to_end_criterion_fails_when_dp_not_better(tmp_path: Path) -> None:
    syn_root = RP.generate_synthetic_latents_dir(
        tmp_path / "latents_equal",
        rng_seed=3030,
        samples_per_batch=96,
        episodes_per_clip_per_pool=6,
        duplicate_pairs_per_pool=2,
        dp_noise_std=0.45,
        bd_noise_std=0.10,
    )
    loaded = RP.load_all_checkpoints(latents_root=syn_root, verify_meta=True)
    res = RP.run_probe_from_loaded(loaded, source_label="pytest_negative_control")
    assert res["finite_all"] is True
    assert res["preregistered_criterion_check"]["both_seeds_pass"] is False
    for sk in ("42", "43"):
        assert res["preregistered_criterion_check"]["per_seed"][sk]["seed_pass"] is False


def test_cli_synthetic_self_test(tmp_path: Path) -> None:
    out_json = tmp_path / "cli_out.json"
    out_md = tmp_path / "cli_out.md"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [PYTHON, str(SCRIPTS_DIR / "run_p3c_ridge_probe.py"), "--synthetic-self-test", "--out-json", str(out_json), "--out-md", str(out_md)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["synthetic_self_test"] is True
    assert summary["finite_all"] is True
    assert out_json.is_file()
    assert out_md.is_file()
