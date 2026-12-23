#!/usr/bin/env python3
"""D independent CPU check of B's paired capture (read-only).

A. capture timing (pre-reset), B. termination thresholds (foot 0.5 / pelvis z 0.25 / xy 0.5) and overlapping flags,
C. non-intervention differences between the arms, D. received contact targets vs estimated pose.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
B = ROOT / "artifacts/phase1_diagnosis/B"
OUT = ROOT / "artifacts/phase1_diagnosis/D/pair/evidence"
ARMS = ("base", "noise0")
FEET = (3, 4)
PELVIS = 2


def load(arm):
    z = np.load(B / f"arm_{arm}/capture.npz")
    meta = json.loads((B / f"arm_{arm}/capture_meta.json").read_text())
    return z, meta


def quat_yaw(q):  # wxyz
    w, x, y, zq = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))


def first_episode_mask(active, first_done):
    """(T,N) True for the steps of the first episode of each env (up to and including its first completion)."""
    T, N = active.shape
    m = np.zeros((T, N), bool)
    for n in range(N):
        idx = np.flatnonzero(first_done[:, n])
        end = idx[0] if len(idx) else T - 1
        m[: end + 1, n] = active[: end + 1, n]
    return m


def check_arm(arm):
    z, meta = load(arm)
    terms = meta["contact"]["termination_terms"]
    ti = {n: i for i, n in enumerate(terms)}
    act = z["active"]
    T, N = act.shape
    fd = z["first_done_active"]
    flags = z["term_flags"]
    bad = z["bad"]
    res = {"T": int(T), "N": int(N), "bad_active": int((bad & act).sum())}

    # ---- A. pre-reset capture: qpos pelvis == FK pelvis used by the evaluator; criteria reproduce flags at the done step
    qp = z["qpos"]
    pel_fk = z["meas_link_pos"][:, :, PELVIS]
    d = np.abs(qp[..., :3] - pel_fk)[act]
    res["A_qpos_vs_fk_pelvis_max_abs"] = float(d.max())
    # pelvis error reconstructed from qpos and the reference pelvis link at f1
    pe = qp[..., :3] - z["ref_link_pos"][:, :, PELVIS]
    res["A_pelvis_err_vs_qpos_minus_refpelvis_max_abs"] = float(np.abs(pe - z["pelvis_err"])[act].max())
    # done step: next step's qpos (post reset + one step) must jump back near the reference if the done-step qpos was pre-reset
    jumps = []
    for t, n in zip(*np.nonzero(fd)):
        if t + 1 < T:
            jumps.append(float(np.linalg.norm(z["pelvis_err"][t, n, :2])))
    res["A_done_step_pelvis_xy_err_median"] = float(np.median(jumps)) if jumps else None

    # ---- B. thresholds on the pre-reset active steps
    zerr = np.abs(z["pelvis_err"][..., 2])
    xy = z["xy"]
    foot = z["link_err9"][:, :, list(FEET)].max(-1)
    crit = {"base_pos_too_far": (zerr, 0.25), "base_xy_too_far": (xy, 0.5), "foot_pos_too_far": (foot, 0.5)}
    B_res = {}
    for name, (val, thr) in crit.items():
        f = flags[..., ti[name]]
        pred = val > thr
        m = act
        tp, fp = int((pred & f & m).sum()), int((pred & ~f & m).sum())
        fn, tn = int((~pred & f & m).sum()), int((~pred & ~f & m).sum())
        dis = m & (pred != f)
        margin = np.abs(val - thr)[dis]
        # first crossing step vs first flag step per env (first episode)
        lag = []
        for n in range(N):
            ft = np.flatnonzero(f[:, n] & act[:, n])
            pt = np.flatnonzero(pred[:, n] & act[:, n])
            if len(ft) and len(pt):
                lag.append(int(ft[0] - pt[0]))
        B_res[name] = {
            "threshold": thr, "flag_and_crit": tp, "crit_only": fp, "flag_only": fn, "neither": tn,
            "disagree_margin_max_m": float(margin.max()) if margin.size else 0.0,
            "disagree_margin_p50_m": float(np.median(margin)) if margin.size else 0.0,
            "first_flag_minus_first_crit_steps": {str(k): lag.count(k) for k in sorted(set(lag))},
        }
    res["B_thresholds"] = B_res
    # overlapping failure flags at the first completion of an episode (what eval cause[] counts)
    fail = ["base_pos_too_far", "base_pg_too_far", "base_xy_too_far", "foot_pos_too_far", "contact_violation"]
    combos = {}
    for t, n in zip(*np.nonzero(fd)):
        on = [k for k in terms if flags[t, n, ti[k]]] + (["nonfinite"] if bad[t, n] else [])
        key = "+".join(on) if on else "(none)"
        combos[key] = combos.get(key, 0) + 1
    res["B_first_done_flag_combos"] = combos
    res["B_first_done_overlap_count"] = int(sum(v for k, v in combos.items() if sum(x in fail for x in k.split("+")) >= 2))
    res["B_exhausted_with_failure"] = int(sum(v for k, v in combos.items() if "dataset_exhausted" in k and any(x in fail for x in k.split("+"))))
    # flags that never fired anywhere on active steps
    res["B_flag_counts_active"] = {k: int((flags[..., ti[k]] & act).sum()) for k in terms}

    # ---- action timing: last_action newest slot of obs[t+1] == a_applied[t] (no reset in between)
    la = slice(260 + 4 * 23, 375)
    ok = act[1:] & act[:-1] & ~z["reset_event_envs"][:-1]
    dla = np.abs(z["obs_policy"][1:, :, la] - z["a_applied"][:-1])[ok]
    res["A_last_action_slot_vs_applied_max_abs"] = float(dla.max())
    res["A_applied_vs_clamp_formula_max_abs"] = float(np.abs(np.clip(z["a_pre"] + meta["runner"]["noise_arg"] * z["a_eps"], -20, 20) - z["a_applied"])[act].max())
    res["A_init_obs_equals_step0_obs"] = bool(np.array_equal(z["init_obs_policy"], z["obs_policy"][0]))

    # ---- D. received contact targets: obs slice vs noise-free targets; noise-free targets vs estimated pose from qpos history
    ct = z["obs_policy"][..., 438:465].reshape(T, N, 9, 3)
    tb, tv = z["target_b_pos"], z["target_b_valid"]
    fem = first_episode_mask(act, fd)
    # obs_policy[t] was computed at the end of step t-1: compare with the targets stored post-step t-1 (same env episode, no reset in between)
    m1 = fem[1:] & ~z["reset_event_envs"][:-1]
    dn = ct[1:] - tb[:-1]
    v1 = tv[:-1]
    res["D_obs_t_minus_target_tm1_valid_absmax"] = float(np.abs(dn[m1][v1[m1]]).max())
    res["D_obs_t_invalid_absmax"] = float(np.abs(ct[1:][m1][~v1[m1]]).max())
    res["D_raw_contact_targets_t_vs_target_b_tm1_absmax"] = float(np.abs(z["raw_contact_targets"][1:].reshape(T - 1, N, 9, 3) - tb[:-1])[m1].max())
    res["D_misaligned_same_index_absmax(expected_large)"] = float(np.abs(ct - tb)[act][tv[act]].max())
    for name, (val, thr) in crit.items():
        f = flags[..., ti[name]]
        nonf = act & ~f
        res["B_thresholds"][name]["closest_nonflag_value_below_thr"] = float(val[nonf].max()) if nonf.any() else None
        res["B_thresholds"][name]["smallest_flag_value"] = float(val[act & f].min()) if (act & f).any() else None
    est_err_pos, est_err_ok, n_used = [], 0, 0
    delay, drift = z["odo_delay"], z["odo_drift"]
    tw = z["target_w_pos"]
    for n in range(N):
        for t in np.flatnonzero(fem[:, n]):
            # obs at step t: newest sensed pose = qpos[t-1] (or the post-reset pose = init_qpos at t == 0)
            hist = []
            for k in range(6):
                s = t - 1 - k
                hist.append(qp[s, n, :7] if s >= 0 else z["init_qpos"][n, :7])
            hist = np.stack(hist)
            lag = np.clip(delay[t - 1, n] if t > 0 else z["init_odo_delay"][n], 0, 5) / 0.02
            lag = min(lag, 5.0)
            lo = int(np.floor(lag)); hi = min(lo + 1, 5); fr = lag - lo
            dr = drift[t - 1, n] if t > 0 else z["init_odo_drift"][n]
            pos = (1 - fr) * hist[lo, :3] + fr * hist[hi, :3] + dr
            q0, q1 = hist[lo, 3:], hist[hi, 3:]
            if np.dot(q0, q1) < 0:
                q1 = -q1
            q = (1 - fr) * q0 + fr * q1
            q /= np.linalg.norm(q)
            yaw = quat_yaw(q)
            c, s_ = np.cos(yaw), np.sin(yaw)
            # targets at obs time t were computed at the end of step t-1: target_w_pos[t-1] (or init)
            w = tw[t - 1, n] if t > 0 else z["init_target_w_pos"][n]
            v = tv[t - 1, n] if t > 0 else z["init_target_b_valid"][n]
            b_ref = tb[t - 1, n] if t > 0 else z["init_target_b_pos"][n]
            p = w - pos
            pb = np.stack([c * p[:, 0] + s_ * p[:, 1], -s_ * p[:, 0] + c * p[:, 1], p[:, 2]], -1)
            if v.any():
                est_err_pos.append(np.abs(pb[v] - b_ref[v]).max())
                n_used += 1
    e = np.array(est_err_pos)
    res["D_target_from_qpos_history_est_pose"] = {
        "env_steps_with_valid_targets": n_used,
        "max_abs_m": float(e.max()) if e.size else None,
        "p99_abs_m": float(np.quantile(e, 0.99)) if e.size else None,
        "frac_below_1mm": float((e < 1e-3).mean()) if e.size else None,
    }
    return res, z, meta


def compare_arms(za, zb):
    """C. non-intervention differences: envs active in both arms, step by step."""
    Ta, Tb = za["active"].shape[0], zb["active"].shape[0]
    T = min(Ta, Tb)
    both = za["active"][:T] & zb["active"][:T]
    out = {}
    static_keys = [k for k in za.files if k.startswith("init_") and k in zb.files]
    out["init_arrays_equal"] = {k: bool(np.array_equal(za[k], zb[k])) for k in static_keys}
    out["init_all_equal"] = all(out["init_arrays_equal"].values())
    out["step0_obs_equal"] = bool(np.array_equal(za["obs_policy"][0], zb["obs_policy"][0]))
    out["step0_a_pre_equal"] = bool(np.array_equal(za["a_pre"][0], zb["a_pre"][0]))
    out["step0_a_eps_equal"] = bool(np.array_equal(za["a_eps"][0], zb["a_eps"][0]))

    def first_diff(key, tol=0.0):
        for t in range(T):
            m = both[t]
            if not m.any():
                continue
            d = np.abs(za[key][t][m].astype(np.float64) - zb[key][t][m].astype(np.float64))
            if d.max() > tol:
                return t, float(d.max())
        return None, 0.0

    for key in ("a_eps", "noise_tracker_height_scan", "noise_goal_command", "noise_contact_targets", "noise_joint_pos", "noise_base_ang_vel", "noise_joint_vel", "noise_projected_gravity"):
        t, v = first_diff(key)
        t5, v5 = first_diff(key, 1e-5)
        out[f"first_diff_{key}"] = {"step_exact": t, "max_abs_exact": v, "step_tol1e-5": t5, "max_abs_tol1e-5": v5}
    # done / reset masks over all envs
    for key in ("dones", "reset_event_envs", "first_done_active"):
        dd = [t for t in range(T) if not np.array_equal(za[key][t], zb[key][t])]
        out[f"first_diff_{key}"] = dd[0] if dd else None
    # per-step count of resets (RNG draw length) for the reset sampler
    ra = za["reset_event_envs"][:T].sum(1)
    rb = zb["reset_event_envs"][:T].sum(1)
    dr = np.flatnonzero(ra != rb)
    out["first_reset_count_diff_step"] = int(dr[0]) if dr.size else None
    out["reset_counts_around"] = {int(t): [int(ra[t]), int(rb[t])] for t in range(max(0, (dr[0] if dr.size else 0) - 2), min(T, (dr[0] if dr.size else 0) + 3))}
    # a_eps equality on the common envs before / after the first reset-count divergence
    if dr.size:
        t0 = int(dr[0])
        eq_before = all(np.array_equal(za["a_eps"][t][both[t]], zb["a_eps"][t][both[t]]) for t in range(t0 + 1))
        out["a_eps_equal_up_to_first_reset_count_diff"] = bool(eq_before)
    # state divergence starts at step 0 (intervention); obs noise equal at step 0 (same RNG before the first action)
    out["step0_qpos_max_abs_diff"] = float(np.abs(za["qpos"][0] - zb["qpos"][0]).max())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    zs = {}
    for arm in ARMS:
        r, z, meta = check_arm(arm)
        report[arm] = r
        zs[arm] = z
        print(arm, json.dumps(r, indent=1, default=str)[:4000], flush=True)
    report["pair"] = compare_arms(zs["base"], zs["noise0"])
    print(json.dumps(report["pair"], indent=1, default=str)[:3000])
    (OUT / "check_capture.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    sys.exit(main())
