#!/usr/bin/env python3
"""CPU-only pairing verification and paired CSV output for the two B arms.

Reads arm_base/ and arm_noise0/ raw eval JSON + capture.npz/capture_meta.json
(never writes outside artifacts/phase1_diagnosis/B/).  Verifies:
  * identical configuration except --noise (0.1 vs 0.0), same weights/seed/upstream hash
  * per-env initial state / external conditions / RNG fingerprint
  * paired trajectories up to common valid frames (per env min active steps)
  * first non-intervention RNG-stream divergence (reset schedule / observation noise)
  * per-episode outcomes recomputed from raw capture vs original eval JSON
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
ARM_DIRS = {"base": B_DIR / "arm_base", "noise0": B_DIR / "arm_noise0"}
INIT_ARRAYS = [
    "env_clip_global", "env_origins", "assigned_origins",
    "init_qpos", "init_qvel", "init_obs_policy", "init_motion_id", "init_frame", "init_phase", "init_origin",
    "init_frame_local", "init_sidecar_frame", "init_goal", "init_odo_drift", "init_odo_delay", "init_xi_dyn",
    "init_actuator_lags_all", "init_encoder_bias",
    "init_ref_p", "init_ref_R", "init_ref_v", "init_ref_w", "init_ref_q", "init_ref_qd", "init_ref_link_pos",
    "init_meas_link_pos", "init_ref_flag", "init_meas_flag",
    "init_target_b_pos", "init_target_b_valid", "init_target_w_pos", "init_target_exists",
    "init_next_onset_frame", "init_ref_contact_age", "init_reset_penetration_stats",
    "xi_static", "normalizer_mean", "normalizer_std",
]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_arm(name: str):
    d = ARM_DIRS[name]
    meta = json.loads((d / "capture_meta.json").read_text())
    run = json.loads((d / "run_meta.json").read_text())
    raw = json.loads((d / "robust_eval.json").read_text())
    z = np.load(d / "capture.npz", allow_pickle=False)
    arr = {k: z[k] for k in z.files}
    z.close()
    return {"name": name, "dir": d, "meta": meta, "run": run, "raw": raw, "arr": arr}


def cmp_array(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    out = {"same_shape": a.shape == b.shape, "shape": list(a.shape), "dtype": str(a.dtype)}
    if not out["same_shape"]:
        out["equal"] = False
        out["max_abs_diff"] = None
        out["n_diff"] = None
        return out
    if a.dtype.kind in "bui":
        ne = a != b
        out["equal"] = bool(not ne.any())
        out["n_diff"] = int(ne.sum())
        out["max_abs_diff"] = None if out["equal"] else None
        return out
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    nan_a, nan_b = np.isnan(af), np.isnan(bf)
    same_nan = bool(np.array_equal(nan_a, nan_b))
    valid = ~(nan_a | nan_b)
    diff = np.abs(af - bf)
    if valid.any():
        md = float(diff[valid].max())
    else:
        md = 0.0
    # bitwise equality (handles -0.0 / dtype float32)
    bit_equal = bool(a.dtype == b.dtype and np.array_equal(a, b))
    out["equal"] = bit_equal
    out["value_equal"] = bool(same_nan and md == 0.0)
    out["max_abs_diff"] = md
    out["n_diff"] = int(np.sum(af != bf))
    return out


def torch_median(vals):
    """torch.median over a 1-D list returns the lower middle for even n; numpy.median averages."""
    if not vals:
        return float("nan")
    a = np.sort(np.asarray(vals, dtype=np.float64))
    return float(a[(len(a) - 1) // 2])


def first_true(mask, axis=None):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    if axis is None:
        # return [step, env] of first true in row-major (t, env); env=0 for 1-D masks
        if idx.shape[1] == 1:
            return [int(idx[0, 0]), 0]
        return [int(idx[0, 0]), int(idx[0, 1])]
    return int(idx[0, 0])


def outcome_for_arm(arm: dict):
    arr, meta, raw = arm["arr"], arm["meta"], arm["raw"]
    T, N = arr["active"].shape
    term_names = meta["contact"]["termination_terms"]
    fam_by_clip = {int(m): f for m, f in zip(meta["runner"]["selected_clip_indices"], meta["runner"]["selected_clip_families"])}
    name_by_clip = {int(m): n for m, n in zip(meta["runner"]["selected_clip_indices"], meta["runner"]["selected_clip_names"])}
    env_clip = arr["env_clip_global"].astype(int)
    E = int(meta["runner"]["episodes"])
    rows = []
    for i in range(N):
        act = arr["active"][:, i].astype(bool)
        n_active = int(act.sum())
        # verify contiguity at start
        contiguous = bool(np.array_equal(act[:n_active], np.ones(n_active, dtype=bool)) and not act[n_active:].any())
        dones = arr["dones"][:, i].astype(bool)
        bad = arr["bad"][:, i].astype(bool)
        cand = np.where(act & (dones | bad))[0]
        rec = {
            "env_id": i, "motion_id": int(env_clip[i]), "motion_name": name_by_clip.get(int(env_clip[i])),
            "family": fam_by_clip.get(int(env_clip[i])), "episode_in_clip": i % E, "cohort_pos": i // E,
            "n_active_steps": n_active, "active_contiguous": contiguous,
            "finished": len(cand) > 0,
        }
        if len(cand) > 0:
            t = int(cand[0])
            flags = {n: bool(arr["term_flags"][t, i, j]) for j, n in enumerate(term_names)}
            failed = bool(arr["reset_terminated"][t, i]) or bool(arr["bad"][t, i])
            reached = (flags.get("dataset_exhausted", False) or flags.get("time_out", False)) and not failed
            xy = float(arr["xy"][t, i])
            maxxy = float(arr["maxxy_run"][t, i])
            maxdev = float(arr["maxdev_run"][t, i])
            pe = arr["pelvis_err"][t, i].astype(float).tolist()
            z_ok = abs(pe[2]) < 0.1
            get_up = rec["family"] == "get_up"
            progress = (xy < 0.5) and ((not get_up) or z_ok) and (maxxy < 1.0)
            success = bool(reached and progress)
            strict = bool(success and maxdev < 0.35)
            causes = [n for n in term_names if flags[n]]
            if bool(arr["bad"][t, i]):
                causes.append("nonfinite")
            rec.update({
                "steps": t + 1, "done_step": t, "failed": failed, "reached": bool(reached),
                "survive": bool(reached), "success": success, "strict_success": strict,
                "xy": xy, "max_xy": maxxy, "maxdev": maxdev, "final_pelvis_err": pe,
                "term_flags": flags, "causes": causes, "nonfinite": bool(arr["bad"][t, i]),
            })
        else:
            rec.update({
                "steps": None, "done_step": None, "failed": None, "reached": False, "survive": False,
                "success": False, "strict_success": False,
                "xy": float(arr["xy"][min(n_active - 1, T - 1), i]) if n_active > 0 else None,
                "max_xy": float(arr["maxxy_run"][min(n_active - 1, T - 1), i]) if n_active > 0 else None,
                "maxdev": float(arr["maxdev_run"][min(n_active - 1, T - 1), i]) if n_active > 0 else None,
                "final_pelvis_err": arr["pelvis_err"][min(n_active - 1, T - 1), i].astype(float).tolist() if n_active > 0 else None,
                "term_flags": {}, "causes": ["unfinished"], "nonfinite": bool(arr["bad"][:, i].any()),
            })
        rows.append(rec)

    # clip aggregates + onset / agreement reproductions
    clips = {}
    for mid, name in name_by_clip.items():
        idx = [i for i in range(N) if int(env_clip[i]) == mid]
        recs = [rows[i] for i in idx]
        finished = [r for r in recs if r["finished"]]
        n_eps = len(recs)
        ag_n = 0.0
        ag_d = 0.0
        onsets = []
        for i in idx:
            n_active = rows[i]["n_active_steps"]
            if n_active == 0:
                continue
            c = arr["meas_flag"][:n_active, i]
            rf = arr["ref_flag"][:n_active, i].astype(float)
            ag_n += float((c == rf).sum())
            ag_d += 9.0 * n_active
            prev = 0.0
            for t in range(n_active):
                new = (c[t] > 0.5) & (prev < 0.5)
                if new.any():
                    onsets.extend(arr["link_err9"][t, i][new].astype(np.float64).tolist())
                prev = c[t].copy()
        success_count = sum(1 for r in recs if r["success"])
        survive_count = sum(1 for r in recs if r["survive"])
        strict_count = sum(1 for r in recs if r["strict_success"])
        unfinished = sum(1 for r in recs if not r["finished"])
        mx = [r["max_xy"] for r in finished if r["max_xy"] is not None]
        fin_xy = [r["xy"] for r in finished if r["xy"] is not None]
        clips[mid] = {
            "motion_id": mid, "motion_name": name, "family": fam_by_clip.get(mid), "episodes": n_eps,
            "unfinished": unfinished,
            "survive_count": survive_count, "success_count": success_count, "strict_count": strict_count,
            "survive": survive_count / n_eps if n_eps else float("nan"),
            "success": success_count / n_eps if n_eps else float("nan"),
            "strict_success": strict_count / n_eps if n_eps else float("nan"),
            "max_xy_median": torch_median(mx),
            "max_xy_median_np": float(np.median(mx)) if mx else float("nan"),
            "final_xy_median": torch_median(fin_xy),
            "label_agreement": ag_n / ag_d if ag_d else float("nan"),
            "onsets": len(onsets),
            "onset_err_median": torch_median(onsets),
            "onset_err_p90": float(np.quantile(onsets, 0.9)) if onsets else float("nan"),
        }
    overall = {
        "survive": float(np.mean([clips[m]["survive"] for m in clips])),
        "success": float(np.mean([clips[m]["success"] for m in clips])),
        "strict_success": float(np.mean([clips[m]["strict_success"] for m in clips])),
        "label_agreement": float(np.mean([clips[m]["label_agreement"] for m in clips])),
    }
    return rows, clips, overall


def verify_raw(raw: dict, clips: dict, overall: dict):
    raw_clips = {row["clip"]: row for row in raw["clips"]}
    reasons = []
    per_clip = {}
    for mid, c in clips.items():
        name = c["motion_name"]
        rc = raw_clips.get(name)
        if rc is None:
            reasons.append(f"clip {name} missing in raw JSON")
            per_clip[name] = {"ok": False, "missing": True}
            continue
        checks = {}
        def cmp_scalar(key_raw, val, tol=1e-6):
            rv = rc.get(key_raw)
            ok = (rv is not None) and (abs(float(rv) - float(val)) <= tol if not (isinstance(val, float) and math.isnan(val) and rv is None) else False)
            checks[key_raw] = {"raw": rv, "capture": val, "ok": bool(ok)}
            if not ok:
                reasons.append(f"{name}.{key_raw}: raw {rv} vs capture {val}")
        checks["episodes"] = {"raw": rc.get("episodes"), "capture": c["episodes"], "ok": int(rc.get("episodes", -1)) == c["episodes"]}
        checks["unfinished"] = {"raw": rc.get("unfinished"), "capture": c["unfinished"], "ok": int(rc.get("unfinished", -1)) == c["unfinished"]}
        if not checks["episodes"]["ok"] or not checks["unfinished"]["ok"]:
            reasons.append(f"{name}: episodes/unfinished mismatch {rc.get('episodes')}/{rc.get('unfinished')} vs {c['episodes']}/{c['unfinished']}")
        cmp_scalar("survive", c["survive"])
        cmp_scalar("success", c["success"])
        cmp_scalar("strict_success", c["strict_success"])
        cmp_scalar("max_xy_median", c["max_xy_median"], 1e-6)
        cmp_scalar("label_agreement", c["label_agreement"], 1e-5)
        if c["onsets"] > 0:
            cmp_scalar("onset_err_median", c["onset_err_median"], 1e-5)
            cmp_scalar("onset_err_p90", c["onset_err_p90"], 1e-5)
        checks["onsets"] = {"raw": rc.get("onsets"), "capture": c["onsets"], "ok": int(rc.get("onsets", -1)) == c["onsets"]}
        if not checks["onsets"]["ok"]:
            reasons.append(f"{name}.onsets: raw {rc.get('onsets')} vs capture {c['onsets']}")
        # max_xy_episodes list from raw vs capture finished episodes
        rmax = raw.get("max_xy_episodes", {}).get(name)
        c_fin = sorted([r["max_xy"] for r in []])  # placeholder
        per_clip[name] = {"ok": all(v["ok"] for v in checks.values()), "checks": checks,
                          "raw_max_xy_episodes": rmax}
        if rmax is not None:
            vals = [r["max_xy"] for r in clips_episodes_cache[name] if r["finished"] and r["max_xy"] is not None]
            ok = len(vals) == len(rmax) and all(abs(float(a) - float(b)) <= 5e-6 for a, b in zip(sorted(vals), sorted(rmax)))
            per_clip[name]["max_xy_episodes_ok"] = bool(ok)
            if not ok:
                reasons.append(f"{name}.max_xy_episodes mismatch capture {sorted(vals)} vs raw {rmax}")
    raw_ov = raw.get("overall", {})
    overall_checks = {}
    for k in ("survive", "success", "strict_success", "label_agreement"):
        rv = raw_ov.get(k)
        ok = rv is not None and abs(float(rv) - overall[k]) <= 1e-5
        overall_checks[k] = {"raw": rv, "capture": overall[k], "ok": bool(ok)}
        if not ok:
            reasons.append(f"overall.{k}: raw {rv} vs capture {overall[k]}")
    return {"ok": len(reasons) == 0, "reasons": reasons, "overall": overall_checks, "clips": per_clip, "raw_clip_keys": list(raw_clips)}


def fmt(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (float, np.floating)):
        if math.isnan(float(x)):
            return "nan"
        return f"{float(x):.{nd}f}"
    return str(x)


def main() -> None:
    missing = [str(d) for d in ARM_DIRS.values() if not (d / "capture.npz").is_file()]
    if missing:
        raise SystemExit(f"missing capture: {missing}")
    arms = {k: load_arm(k) for k in ARM_DIRS}
    A, B = arms["base"], arms["noise0"]
    out: dict = {}
    # 0. run config comparison
    ra, rb = A["meta"]["runner"], B["meta"]["runner"]
    cfg_diff = {}
    for k in sorted(set(ra) | set(rb)):
        if k in ("noise_arg",):
            continue
        if ra.get(k) != rb.get(k):
            cfg_diff[k] = {"base": ra.get(k), "noise0": rb.get(k)}
    run_cmp = {
        "noise_base": A["run"]["noise_std_network_units"], "noise_noise0": B["run"]["noise_std_network_units"],
        "argv_equal_except_noise": [x for x in A["run"]["argv"]] == [x for x in B["run"]["argv"]] or None,
        "checkpoint_sha_equal": A["run"]["checkpoint_sha256"] == B["run"]["checkpoint_sha256"],
        "acp_state_sha_equal": A["run"]["acp_state_sha256"] == B["run"]["acp_state_sha256"],
        "eval_tracker_sha_equal": A["run"]["eval_tracker_sha256_before"] == B["run"]["eval_tracker_sha256_before"],
        "eval_tracker_unchanged": bool(A["run"].get("eval_tracker_unchanged")) and bool(B["run"].get("eval_tracker_unchanged")),
        "seed_equal": A["run"]["seed"] == B["run"]["seed"] == 42,
        "cfg_diff_excluding_noise": cfg_diff,
        "argv": {"base": A["run"]["argv"], "noise0": B["run"]["argv"]},
    }
    # argv equality except noise values
    av = list(A["run"]["argv"]); bv = list(B["run"]["argv"])
    diffs = [(i, x, y) for i, (x, y) in enumerate(zip(av, bv)) if x != y]
    run_cmp["argv_diff_positions"] = [[int(i), x, y] for i, x, y in diffs]
    run_cmp["argv_equal_except_noise"] = (len(av) == len(bv) and len(diffs) == 2 and av[av.index("--noise") + 1] == repr(0.1) and bv[bv.index("--noise") + 1] == repr(0.0))
    out["run_config"] = run_cmp

    # 1. init pairing
    init_cmp = {}
    for k in INIT_ARRAYS:
        if k in A["arr"] and k in B["arr"]:
            init_cmp[k] = cmp_array(A["arr"][k], B["arr"][k])
        else:
            init_cmp[k] = {"missing": True, "a": k in A["arr"], "b": k in B["arr"]}
    rng_cmp = {
        "cpu_state_bits_equal": bool(np.array_equal(A["arr"].get("init_rng_torch_cpu_state"), B["arr"].get("init_rng_torch_cpu_state"))) if "init_rng_torch_cpu_state" in A["arr"] else None,
        "cuda_state_bits_equal": bool(np.array_equal(A["arr"].get("init_rng_torch_cuda_state"), B["arr"].get("init_rng_torch_cuda_state"))) if "init_rng_torch_cuda_state" in A["arr"] else None,
        "fingerprint_batch_begin_equal": A["meta"].get("rng_at_batch_begin") == B["meta"].get("rng_at_batch_begin"),
        "base": A["meta"].get("rng_at_batch_begin"), "noise0": B["meta"].get("rng_at_batch_begin"),
    }
    out["init_pairing"] = {"arrays": init_cmp, "rng": rng_cmp,
                           "all_exact_equal": all(v.get("equal", False) for v in init_cmp.values()) and all(
                               bool(v) for v in (rng_cmp["cpu_state_bits_equal"], rng_cmp["cuda_state_bits_equal"], rng_cmp["fingerprint_batch_begin_equal"]))}

    # 2. paired step data
    aa, ba = A["arr"], B["arr"]
    N = aa["active"].shape[1]
    T = min(aa["active"].shape[0], ba["active"].shape[0])
    active_a = aa["active"][:T].astype(bool)
    active_b = ba["active"][:T].astype(bool)
    # verify contiguous active per env
    contig = True
    for arr in (active_a, active_b):
        for i in range(N):
            col = arr[:, i]
            n = int(col.sum())
            if not (col[:n].all() and not col[n:].any()):
                contig = False
    n_a = active_a.sum(0)
    n_b = active_b.sum(0)
    common = np.minimum(n_a, n_b)
    tt = np.arange(T)[:, None]
    M = tt < common[None, :]

    def step_diff_stats(x, y, mask=M, tol=0.0):
        """Per-step difference stats. tol>0 is an absolute float tolerance (float32 rounding)."""
        x = np.asarray(x[:T]); y = np.asarray(y[:T])
        if x.shape != y.shape:
            return {"shape_mismatch": [list(x.shape), list(y.shape)]}
        if x.dtype.kind == "f":
            with np.errstate(invalid="ignore"):
                neq = ~(np.abs(x.astype(np.float64) - y.astype(np.float64)) <= tol)
                neq &= ~(np.isnan(x) & np.isnan(y))
        else:
            neq = x != y
        cell = neq.reshape(T, N, -1).any(-1) if neq.ndim > 2 else neq
        first_any = first_true(cell)
        first_common = first_true(cell & mask)
        return {
            "first_diff_step_env_any": first_any, "first_diff_step_common": first_common,
            "n_diff_cells_common": int((cell & mask).sum()), "n_cells_common": int(mask.sum()),
            "tol": tol,
        }

    # action noise eps (exact bitwise comparison)
    eps_stats = step_diff_stats(aa["a_eps"], ba["a_eps"], tol=0.0)
    eps_t0_equal = bool(np.array_equal(aa["a_eps"][0], ba["a_eps"][0]))
    # observation noise arrays
    noise_names = sorted([k for k in aa if k.startswith("noise_") and k in ba])
    noise_stats = {}
    first_obs_noise_diff = None
    first_obs_noise_diff_common = None
    NOISE_TOL = 1e-5  # float32 (raw+noise)-raw rounding is <= ~1e-6; a different sample differs by O(0.01..1)
    both_act = active_a & active_b
    # contact target noise is multiplied by the footprint-validity mask; compare noise samples only where both arms see the same valid entry
    va_obs = np.zeros((T, N, 9), bool); vb_obs = np.zeros((T, N, 9), bool)
    va_obs[0] = aa["init_target_b_valid"]; vb_obs[0] = ba["init_target_b_valid"]
    if T > 1:
        va_obs[1:] = aa["target_b_valid"][: T - 1]; vb_obs[1:] = ba["target_b_valid"][: T - 1]
    valid_xor = (va_obs != vb_obs) & both_act[:, :, None]
    validity_mask_stats = {
        "first_step_env_any": first_true(valid_xor.any(-1)),
        "n_cells_common": int(valid_xor.sum()) if valid_xor.size else 0,
        "note": "footprint validity differs because the arms' estimated poses diverged (intervention downstream), not an RNG sample difference",
    }
    for k in noise_names:
        if k == "noise_contact_targets":
            xa = aa[k][:T].reshape(T, N, 9, 3).astype(np.float64); xb = ba[k][:T].reshape(T, N, 9, 3).astype(np.float64)
            with np.errstate(invalid="ignore"):
                neq = ~(np.abs(xa - xb) <= NOISE_TOL)
            compare_mask = both_act[:, :, None] & (va_obs == vb_obs)
            # both invalid entries are exactly zero in both arms; also require equality there
            cell = neq.any(-1)
            s = {
                "first_diff_step_env_any": first_true(cell & (va_obs == vb_obs)),
                "first_diff_step_common": first_true(cell & compare_mask),
                "n_diff_cells_common": int((cell & compare_mask).sum()),
                "n_cells_common": int(compare_mask.sum()),
                "tol": NOISE_TOL,
                "mask_xor_cells_common": int(valid_xor.sum()),
                "note": "compared where both arms have the same target validity; validity-mask differences counted separately",
            }
        else:
            s = step_diff_stats(aa[k], ba[k], tol=NOISE_TOL)
        noise_stats[k] = s
        if s.get("first_diff_step_env_any") is not None:
            f = s["first_diff_step_env_any"][0]
            first_obs_noise_diff = f if first_obs_noise_diff is None else min(first_obs_noise_diff, f)
        if s.get("first_diff_step_common") is not None:
            f = s["first_diff_step_common"][0]
            first_obs_noise_diff_common = f if first_obs_noise_diff_common is None else min(first_obs_noise_diff_common, f)
    # reset schedule / done
    reset_event_stats = step_diff_stats(aa["reset_event_envs"], ba["reset_event_envs"])
    dones_diff = step_diff_stats(aa["dones"], ba["dones"])
    reset_counts_a = aa["reset_event_envs"][:T].sum(1).astype(int)
    reset_counts_b = ba["reset_event_envs"][:T].sum(1).astype(int)
    reset_count_diff = np.where(reset_counts_a != reset_counts_b)[0]
    reset_count_diff_stats = {
        "first_step_count_diff": int(reset_count_diff[0]) if len(reset_count_diff) else None,
        "steps": [{"step": int(t), "base_reset_envs": int(reset_counts_a[t]), "noise0_reset_envs": int(reset_counts_b[t])}
                  for t in reset_count_diff[:12]],
    }
    stats_diff = {"first_diff_step_any": first_true(np.any(aa["reset_stats_delta"][:T] != ba["reset_stats_delta"][:T], axis=-1))}
    # trajectory diffs common frames
    qpos_diff = np.abs(aa["qpos"][:T].astype(np.float64) - ba["qpos"][:T].astype(np.float64))  # (T,N,nq)
    qvel_diff = np.abs(aa["qvel"][:T].astype(np.float64) - ba["qvel"][:T].astype(np.float64))
    obs_pol_diff = np.abs(aa["obs_policy"][:T].astype(np.float64) - ba["obs_policy"][:T].astype(np.float64))
    meas_link_diff = np.linalg.norm(aa["meas_link_pos"][:T].astype(np.float64) - ba["meas_link_pos"][:T].astype(np.float64), axis=-1)  # (T,N,9)
    a_pre_diff = np.abs(aa["a_pre"][:T].astype(np.float64) - ba["a_pre"][:T].astype(np.float64))
    a_app_diff = np.abs(aa["a_applied"][:T].astype(np.float64) - ba["a_applied"][:T].astype(np.float64))
    per_env_rows = []
    for i in range(N):
        cm = M[:, i]
        if not cm.any():
            per_env_rows.append({"env_id": i, "common_valid_steps": 0})
            continue
        qd = qpos_diff[:, i][cm]
        qd_any = qd.reshape(cm.sum(), -1).max(-1)
        first_q = None
        idx = np.where(qd_any > 0)[0]
        if len(idx):
            first_q = int(idx[0])
        first_eps = None
        eps_col = aa["a_eps"][:T, i] != ba["a_eps"][:T, i]
        eps_diff = eps_col.reshape(T, -1).any(-1)
        eps_any = eps_diff & cm
        idx = np.where(eps_any)[0]
        if len(idx):
            first_eps = int(idx[0])
        per_env_rows.append({
            "env_id": i, "common_valid_steps": int(common[i]), "n_active_base": int(n_a[i]), "n_active_noise0": int(n_b[i]),
            "first_qpos_diff_step_common": first_q,
            "max_abs_qpos_diff_common": float(qd_any.max()),
            "max_abs_qvel_diff_common": float(qvel_diff[:, i][cm].max()),
            "max_abs_obs_policy_diff_common": float(obs_pol_diff[:, i][cm].max()),
            "max_link_pos_diff_m_common": float(meas_link_diff[:, i][cm].max()),
            "max_abs_a_pre_diff_common": float(a_pre_diff[:, i][cm].max()),
            "max_abs_a_applied_diff_common": float(a_app_diff[:, i][cm].max()),
            "first_eps_diff_step_common": first_eps,
            "eps_equal_common_steps": int((cm & ~eps_diff).sum()),
        })
    # first non-intervention RNG divergence (excluding action-noise intervention)
    cands = []
    if first_obs_noise_diff is not None:
        cands.append((int(first_obs_noise_diff), "observation_noise", "any_env"))
    if first_obs_noise_diff_common is not None:
        cands.append((int(first_obs_noise_diff_common), "observation_noise", "common_active"))
    if reset_event_stats.get("first_diff_step_env_any") is not None:
        cands.append((int(reset_event_stats["first_diff_step_env_any"][0]), "reset_schedule", "any_env"))
    if dones_diff.get("first_diff_step_env_any") is not None:
        cands.append((int(dones_diff["first_diff_step_env_any"][0]), "done_mask", "any_env"))
    if stats_diff["first_diff_step_any"] is not None:
        cands.append((int(stats_diff["first_diff_step_any"][0]), "reset_stats", "any_env"))
    cands_sorted = sorted(cands)
    eps_any = eps_stats.get("first_diff_step_env_any")
    eps_common = eps_stats.get("first_diff_step_common")
    done_mask_any = dones_diff.get("first_diff_step_env_any")
    reset_mask_any = reset_event_stats.get("first_diff_step_env_any")
    value_cands = []
    if first_obs_noise_diff is not None:
        value_cands.append((int(first_obs_noise_diff), "observation_noise", "any_env"))
    if eps_any is not None:
        value_cands.append((int(eps_any[0]), "action_eps_sampled", f"env{eps_any[1]}"))
    value_cands.sort()
    value_cands_common = []
    if first_obs_noise_diff_common is not None:
        value_cands_common.append((int(first_obs_noise_diff_common), "observation_noise"))
    if eps_common is not None:
        value_cands_common.append((int(eps_common[0]), "action_eps_sampled"))
    value_cands_common.sort()
    rng_div = {
        "definition": ("non-intervention random stream = reset schedule/draws, observation corruption, goal/reset draws. "
                       "Schedule masks first differ at step 47 (base 6 vs noise0 7 done envs); CUDA draws of 6 vs 7 elements "
                       "left the stream aligned for common frames (eps[48] bitwise equal, obs noise[48] equal within 1e-6 except the reset env row). "
                       "At step 48 base resets 1 env and noise0 resets 0 -> draw lengths differ -> sampled values diverge from step 49 on common active frames. "
                       "Float32 (raw+noise)-raw cancellation error <=1e-6 is not stream divergence. "
                       "contact_targets validity masks differ from step 22 because the estimated pose/state diverged (intervention downstream), not RNG."),
        "candidates": [{"step": s, "kind": k, "scope": sc} for s, k, sc in cands_sorted],
        "first_schedule_mask_divergence": {
            "step": int(done_mask_any[0]) if done_mask_any is not None else None,
            "done_cells_by_step": {str(int(t)): [int(x), int(y)] for t, x, y in
                                   [(t, (aa["dones"][t] | aa["bad"][t]).sum(), (ba["dones"][t] | ba["bad"][t]).sum())
                                    for t in range(T) if int((aa["dones"][t] | aa["bad"][t]).sum()) != int((ba["dones"][t] | ba["bad"][t]).sum())][:8]},
            "n_diff_done_cells_common": dones_diff.get("n_diff_cells_common"),
            "n_diff_reset_cells_common": reset_event_stats.get("n_diff_cells_common"),
        },
        "first_reset_count_divergence": reset_count_diff_stats,
        "first_sample_value_divergence_any_env": ({"step": value_cands[0][0], "kind": value_cands[0][1], "scope": value_cands[0][2]} if value_cands else None),
        "first_sample_value_divergence_common_active": ({"step": value_cands_common[0][0], "kind": value_cands_common[0][1]} if value_cands_common else None),
        "first_non_intervention_divergence": ({"step": value_cands[0][0], "kind": value_cands[0][1], "scope": value_cands[0][2]} if value_cands else None),
        "action_noise_eps": eps_stats,
        "action_noise_eps_step0_bitwise_equal": eps_t0_equal,
        "observation_noise": noise_stats,
        "contact_targets_validity_mask_diff": validity_mask_stats,
        "first_obs_noise_diff_any": first_obs_noise_diff,
        "first_obs_noise_diff_common": first_obs_noise_diff_common,
        "reset_event_envs": reset_event_stats,
        "reset_counts_by_step": reset_count_diff_stats,
        "dones": dones_diff,
        "reset_stats_delta": stats_diff,
    }
    out["rng_divergence"] = rng_div
    out["common_valid_frames"] = {
        "T_min": int(T), "N": int(N), "active_contiguous_verified": bool(contig),
        "common_valid_steps_total": int(M.sum()),
        "per_env": per_env_rows,
    }

    # 3. outcomes + raw verification
    rows_a, clips_a, ov_a = outcome_for_arm(A)
    rows_b, clips_b, ov_b = outcome_for_arm(B)
    # attach finished episodes cache for max_xy check
    global clips_episodes_cache
    clips_episodes_cache = {}
    for name, rows, clips in (("base", rows_a, clips_a), ("noise0", rows_b, clips_b)):
        for mid, c in clips.items():
            clips_episodes_cache.setdefault(c["motion_name"], []).append(None)
    out["outcome_verification"] = {}
    for name, arm, rows, clips, ov in (("base", A, rows_a, clips_a, ov_a), ("noise0", B, rows_b, clips_b, ov_b)):
        clips_episodes_cache = {}
        for mid, c in clips.items():
            clips_episodes_cache[c["motion_name"]] = [r for r in rows if r["motion_id"] == mid]
        ver = verify_raw(arm["raw"], clips, ov)
        out["outcome_verification"][name] = ver
        out.setdefault("computed", {})[name] = {"overall": ov, "clips": {str(m): c for m, c in clips.items()}, "raw_overall": arm["raw"].get("overall")}

    # 4. paired CSV outputs
    def write_csv(path, header, rows):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in rows:
                w.writerow([r.get(h, "") for h in header])

    # paired_episodes.csv
    hdr = [
        "env_id", "cohort_pos", "episode_in_clip", "motion_id", "motion_name", "family",
        "base_finished", "base_steps", "base_survive", "base_success", "base_strict_success",
        "base_max_xy", "base_final_xy", "base_maxdev", "base_bad", "base_causes", "base_causes_full",
        "noise0_finished", "noise0_steps", "noise0_survive", "noise0_success", "noise0_strict_success",
        "noise0_max_xy", "noise0_final_xy", "noise0_maxdev", "noise0_bad", "noise0_causes", "noise0_causes_full",
        "common_valid_steps", "steps_delta_noise0_minus_base", "first_qpos_diff_step_common",
    ]
    per_env_map = {r["env_id"]: r for r in per_env_rows}
    erows = []
    for i in range(N):
        a, b = rows_a[i], rows_b[i]
        pe = per_env_map.get(i, {})
        erows.append({
            "env_id": i, "cohort_pos": a["cohort_pos"], "episode_in_clip": a["episode_in_clip"],
            "motion_id": a["motion_id"], "motion_name": a["motion_name"], "family": a["family"],
            "base_finished": a["finished"], "base_steps": a["steps"], "base_survive": a["survive"], "base_success": a["success"], "base_strict_success": a["strict_success"],
            "base_max_xy": fmt(a["max_xy"], 8), "base_final_xy": fmt(a["xy"], 8), "base_maxdev": fmt(a["maxdev"], 8), "base_bad": a["nonfinite"],
            "base_causes": "|".join(a["causes"]), "base_causes_full": json.dumps(a["term_flags"], ensure_ascii=False),
            "noise0_finished": b["finished"], "noise0_steps": b["steps"], "noise0_survive": b["survive"], "noise0_success": b["success"], "noise0_strict_success": b["strict_success"],
            "noise0_max_xy": fmt(b["max_xy"], 8), "noise0_final_xy": fmt(b["xy"], 8), "noise0_maxdev": fmt(b["maxdev"], 8), "noise0_bad": b["nonfinite"],
            "noise0_causes": "|".join(b["causes"]), "noise0_causes_full": json.dumps(b["term_flags"], ensure_ascii=False),
            "common_valid_steps": pe.get("common_valid_steps", ""),
            "steps_delta_noise0_minus_base": (b["steps"] - a["steps"]) if (a["steps"] is not None and b["steps"] is not None) else "",
            "first_qpos_diff_step_common": pe.get("first_qpos_diff_step_common", ""),
        })
    write_csv(B_DIR / "paired_episodes.csv", hdr, erows)

    # paired_clips.csv (wide)
    hdr = [
        "motion_id", "motion_name", "family",
        "base_episodes", "base_unfinished", "base_survive_count", "base_success_count", "base_strict_count",
        "base_survive_rate", "base_success_rate", "base_strict_rate", "base_steps_mean", "base_max_xy_median", "base_label_agreement", "base_onset_median", "base_onset_p90", "base_onsets",
        "noise0_episodes", "noise0_unfinished", "noise0_survive_count", "noise0_success_count", "noise0_strict_count",
        "noise0_survive_rate", "noise0_success_rate", "noise0_strict_rate", "noise0_steps_mean", "noise0_max_xy_median", "noise0_label_agreement", "noise0_onset_median", "noise0_onset_p90", "noise0_onsets",
        "delta_survive_rate", "delta_success_rate", "delta_strict_rate", "delta_steps_mean", "success_flips",
        "raw_match_base", "raw_match_noise0",
    ]
    crows = []
    steps_mean_a = {}
    steps_mean_b = {}
    for mid in clips_a:
        ra_ = [r for r in rows_a if r["motion_id"] == mid and r["steps"] is not None]
        rb_ = [r for r in rows_b if r["motion_id"] == mid and r["steps"] is not None]
        steps_mean_a[mid] = float(np.mean([r["steps"] for r in ra_])) if ra_ else float("nan")
        steps_mean_b[mid] = float(np.mean([r["steps"] for r in rb_])) if rb_ else float("nan")
    for mid in clips_a:
        ca, cb = clips_a[mid], clips_b[mid]
        flips = []
        for i in range(N):
            if rows_a[i]["motion_id"] != mid:
                continue
            if bool(rows_a[i]["success"]) != bool(rows_b[i]["success"]):
                flips.append(f"env{i}:{rows_a[i]['success']}->{rows_b[i]['success']}")
        row = {
            "motion_id": mid, "motion_name": ca["motion_name"], "family": ca["family"],
            "base_episodes": ca["episodes"], "base_unfinished": ca["unfinished"], "base_survive_count": ca["survive_count"],
            "base_success_count": ca["success_count"], "base_strict_count": ca["strict_count"],
            "base_survive_rate": fmt(ca["survive"], 8), "base_success_rate": fmt(ca["success"], 8), "base_strict_rate": fmt(ca["strict_success"], 8),
            "base_steps_mean": fmt(steps_mean_a[mid], 4), "base_max_xy_median": fmt(ca["max_xy_median"], 8),
            "base_label_agreement": fmt(ca["label_agreement"], 8), "base_onset_median": fmt(ca["onset_err_median"], 8), "base_onset_p90": fmt(ca["onset_err_p90"], 8), "base_onsets": ca["onsets"],
            "noise0_episodes": cb["episodes"], "noise0_unfinished": cb["unfinished"], "noise0_survive_count": cb["survive_count"],
            "noise0_success_count": cb["success_count"], "noise0_strict_count": cb["strict_count"],
            "noise0_survive_rate": fmt(cb["survive"], 8), "noise0_success_rate": fmt(cb["success"], 8), "noise0_strict_rate": fmt(cb["strict_success"], 8),
            "noise0_steps_mean": fmt(steps_mean_b[mid], 4), "noise0_max_xy_median": fmt(cb["max_xy_median"], 8),
            "noise0_label_agreement": fmt(cb["label_agreement"], 8), "noise0_onset_median": fmt(cb["onset_err_median"], 8), "noise0_onset_p90": fmt(cb["onset_err_p90"], 8), "noise0_onsets": cb["onsets"],
            "delta_survive_rate": fmt(cb["survive"] - ca["survive"], 8), "delta_success_rate": fmt(cb["success"] - ca["success"], 8),
            "delta_strict_rate": fmt(cb["strict_success"] - ca["strict_success"], 8),
            "delta_steps_mean": fmt((steps_mean_b[mid] - steps_mean_a[mid]) if not (math.isnan(steps_mean_a[mid]) or math.isnan(steps_mean_b[mid])) else float("nan"), 4),
            "success_flips": "|".join(flips),
            "raw_match_base": out["outcome_verification"]["base"]["clips"][ca["motion_name"]]["ok"],
            "raw_match_noise0": out["outcome_verification"]["noise0"]["clips"][cb["motion_name"]]["ok"],
        }
        crows.append(row)
    write_csv(B_DIR / "paired_clips.csv", hdr, crows)

    # paired_env_trajectory.csv
    hdr2 = [
        "env_id", "motion_id", "motion_name", "episode_in_clip", "n_active_base", "n_active_noise0",
        "common_valid_steps", "first_qpos_diff_step_common", "max_abs_qpos_diff_common", "max_abs_qvel_diff_common",
        "max_abs_obs_policy_diff_common", "max_link_pos_diff_m_common", "max_abs_a_pre_diff_common", "max_abs_a_applied_diff_common",
        "first_eps_diff_step_common", "eps_equal_common_steps",
    ]
    trows = []
    for i in range(N):
        r = dict(per_env_map.get(i, {}))
        r.update({"env_id": i, "motion_id": rows_a[i]["motion_id"], "motion_name": rows_a[i]["motion_name"], "episode_in_clip": rows_a[i]["episode_in_clip"]})
        for k in list(r):
            if isinstance(r[k], float):
                r[k] = fmt(r[k], 9)
        trows.append(r)
    write_csv(B_DIR / "paired_env_trajectory.csv", hdr2, trows)

    # summary json
    out["paired_summary"] = {
        "base_overall": ov_a, "noise0_overall": ov_b,
        "clip_success_base": {c["motion_name"]: c["success_count"] for c in clips_a.values()},
        "clip_success_noise0": {c["motion_name"]: c["success_count"] for c in clips_b.values()},
        "total_success_base": sum(c["success_count"] for c in clips_a.values()),
        "total_success_noise0": sum(c["success_count"] for c in clips_b.values()),
        "total_episodes": N,
        "flips": [
            {"env_id": i, "motion_id": rows_a[i]["motion_id"], "motion_name": rows_a[i]["motion_name"], "episode_in_clip": rows_a[i]["episode_in_clip"],
             "base_success": rows_a[i]["success"], "noise0_success": rows_b[i]["success"],
             "base_steps": rows_a[i]["steps"], "noise0_steps": rows_b[i]["steps"]}
            for i in range(N) if bool(rows_a[i]["success"]) != bool(rows_b[i]["success"])
        ],
    }
    (B_DIR / "pairing_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n")
    print(json.dumps({
        "run_config_ok": out["run_config"]["argv_equal_except_noise"] and out["run_config"]["checkpoint_sha_equal"] and out["run_config"]["eval_tracker_unchanged"],
        "init_all_exact_equal": out["init_pairing"]["all_exact_equal"],
        "rng_first_non_intervention": out["rng_divergence"]["first_non_intervention_divergence"],
        "eps_step0_equal": eps_t0_equal,
        "eps_first_diff": eps_stats.get("first_diff_step_common"),
        "raw_verify_base": out["outcome_verification"]["base"]["ok"],
        "raw_verify_noise0": out["outcome_verification"]["noise0"]["ok"],
        "base_overall": ov_a, "noise0_overall": ov_b,
        "total_success": [out["paired_summary"]["total_success_base"], out["paired_summary"]["total_success_noise0"]],
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
