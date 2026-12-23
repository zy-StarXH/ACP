#!/usr/bin/env python3
"""Supplementary CPU evidence tables from the two B capture files (no GPU, no new runs)."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
ARMS = {"base": B_DIR / "arm_base", "noise0": B_DIR / "arm_noise0"}
OVF = {0: "NEFC", 1: "NJMAX_NNZ", 2: "BROADPHASE", 3: "NARROWPHASE", 4: "CCD", 5: "HFIELD", 6: "CONTACT_MATCH", 7: "NVMAX", 8: "EPA_HORIZON", 9: "ITERATIONS", 10: "LS_ITERATIONS", 11: "TACTILE"}


def load(name):
    d = ARMS[name]
    meta = json.loads((d / "capture_meta.json").read_text())
    z = np.load(d / "capture.npz", allow_pickle=False)
    return meta, {k: z[k] for k in z.files}


def arm_evidence(name):
    meta, a = load(name)
    T, N = a["active"].shape
    act = a["active"].astype(bool)
    cells = int(act.sum())
    res = {"arm": name, "steps_T": int(T), "active_cells": cells}
    # observation noise ranges vs config
    noise_stats = {}
    for k in sorted(k for k in a if k.startswith("noise_")):
        v = a[k][act]
        noise_stats[k] = {"min": float(v.min()), "max": float(v.max()), "std": float(v.std()), "abs_max": float(np.abs(v).max())}
    res["obs_noise_active"] = noise_stats
    # target visibility at the state where targets are computed (post-step arrays)
    valid = a["target_b_valid"].astype(bool)
    exists = a["target_exists"].astype(bool)
    nof = a["next_onset_frame"]
    va, ex = valid[act], exists[act]
    res["targets_overall"] = {
        "link_cells": int(va.size),
        "exists_frac": float(ex.mean()),
        "footprint_valid_frac": float(va.mean()),
        "valid_given_exists": float(va.sum() / max(ex.sum(), 1)),
        "invisible_exists_frac": float((ex & ~va).sum() / max(ex.sum(), 1)),
        "next_onset_ge0_equals_exists": bool(((nof >= 0) == exists).all()),
        "target_invalid_position_zero": bool((a["target_b_pos"][~valid] == 0).all()),
        "target_invalid_actual_obs_zero": None,
    }
    # actual obs targets vs pre-noise targets at the same state:
    # obs_policy[t] is built at state s_t; target_b_pos[t-1] was computed at s_t (for active t>=1)
    both = np.zeros_like(act); both[1:] = act[1:] & act[:-1]
    obs_t = a["obs_policy"][..., 438:465].reshape(T, N, 9, 3)
    noise_t = a["noise_contact_targets"].reshape(T, N, 9, 3)
    raw_from_obs = obs_t - noise_t
    # invalid entries of obs at step t correspond to post-step state t-1 validity for consecutive active cells
    inv_mask = (~valid[:-1]) & both[1:][..., None]
    res["targets_overall"]["target_invalid_actual_obs_zero"] = bool((np.abs(raw_from_obs[1:][inv_mask]) == 0).all())
    res["targets_overall"]["received_targets_minus_pre_noise_max_abs"] = float(np.abs(raw_from_obs[1:][both[1:]] - a["target_b_pos"][:-1][both[1:]]).max())
    res["targets_overall"]["noise_on_invalid_max_abs"] = float(np.abs(noise_t[1:][inv_mask]).max()) if inv_mask.any() else 0.0
    # next onset distance from sidecar frame (post-step paired)
    dist = nof.astype(np.int64) - a["sidecar_frame"].astype(np.int64)[:, :, None]
    dm = dist[act]
    exa = ex
    res["targets_next_onset_delay_frames"] = {
        "min": int(dm[exa].min()), "median": float(np.median(dm[exa])), "max": int(dm[exa].max()),
        "invalid_value_counts": {int(k): int(v) for k, v in zip(*np.unique(nof[~exists], return_counts=True))} if (~exists).any() else {},
    }
    # per clip / per link visibility
    clips = {}
    for mid, cname in zip(meta["runner"]["selected_clip_indices"], meta["runner"]["selected_clip_names"]):
        idx = np.where(a["env_clip_global"] == mid)[0]
        if len(idx) == 0:
            continue
        vk = valid[:, idx][act[:, idx]]; ek = exists[:, idx][act[:, idx]]
        clips[str(mid)] = {"motion_name": cname, "active_cells": int(act[:, idx].sum()), "exists_frac": float(ek.mean()),
                           "footprint_valid_frac": float(vk.mean()), "valid_given_exists": float(vk.sum() / max(ek.sum(), 1))}
    res["targets_per_clip"] = clips
    links = meta["contact"]["contact_links"]
    res["targets_per_link"] = {
        n: {"exists_frac": float(ex[..., j].mean()), "footprint_valid_frac": float(va[..., j].mean())} for j, n in enumerate(links)
    }
    # contact flags consistency
    calc_flag = (np.abs(a["acp_force_history"][..., 2]).max(-1) > 1.0).astype(np.float32)
    res["contacts"] = {
        "meas_flag_equals_force_gt_1N": bool((calc_flag == a["meas_flag"]).all()),
        "meas_flag_true_frac_active": float((a["meas_flag"][act] > 0.5).mean()),
        "ref_flag_true_frac_active": float(a["ref_flag"][act].mean()),
        "agreement_active": float((a["meas_flag"][act] == a["ref_flag"][act].astype(np.float32)).mean()),
    }
    # action / delay response
    lags = a["actuator_lags_all"]
    lag_l = lags[..., 0].astype(int)
    groups_equal = bool((lags == lags[..., :1]).all())
    vals, cnts = np.unique(lag_l[act], return_counts=True)
    jpt = a["joint_pos_target"]
    ctrl = a["ctrl"]
    # ctrl layout: per group pos targets then vel targets in group's target_names order; build global pos columns by mapping
    act_names = meta["model"]["action_target_names"]
    joint_names = meta["model"]["robot_joint_names"]
    # ctrl columns: cumulative offsets per group (each group n targets -> n pos then n vel)
    pos_cols = []  # (ctrl_col, robot_joint_index)
    col = 0
    for tnames in meta["model"]["actuator_names"]:
        n = len(tnames)
        for i, tnm in enumerate(tnames):
            pos_cols.append((col + i, tnm))
        col += 2 * n
    assert col == ctrl.shape[-1]
    # compare ctrl pos target at step t to joint_pos_target at t and t-1 (lag semantics; action targets mapped by joint name)
    for i, (cc, jn) in enumerate(pos_cols):
        pass
    # map jpt order = robot_joint_names
    jidx = [joint_names.index(jn) for _, jn in pos_cols]
    ccols = [cc for cc, _ in pos_cols]
    vel_cols = []
    col = 0
    for tnames in meta["model"]["actuator_names"]:
        n = len(tnames)
        vel_cols.extend(range(col + n, col + 2 * n))
        col += 2 * n
    same = np.abs(ctrl[:, :, ccols][act] - jpt[:, :, jidx][act])
    prev_j = np.zeros_like(jpt); prev_j[1:] = jpt[:-1]
    prevsame = np.abs(ctrl[:, :, ccols][act] - prev_j[:, :, jidx][act])
    # breakdown by lag (final substep: lag<=3 -> same control step, lag==4 -> previous control step)
    by_lag = {}
    lag_cells = lag_l[act]
    for lv in sorted(np.unique(lag_cells).tolist()):
        m = lag_cells == lv
        by_lag[str(int(lv))] = {
            "cells": int(m.sum()),
            "same_step_exact_frac": float((same[m] == 0).mean()),
            "prev_step_exact_frac": float((prevsame[m] == 0).mean()),
        }
    res["action_response"] = {
        "lag_values": {int(v): int(c) for v, c in zip(vals, cnts)},
        "all_8_actuator_groups_share_lag": groups_equal,
        "ctrl_pos_matches_joint_target_same_step_max_abs": float(same.max()),
        "ctrl_pos_matches_joint_target_prev_step_max_abs": float(prevsame.max()),
        "ctrl_pos_same_step_frac_exact": float((same == 0).mean()),
        "ctrl_pos_prev_step_frac_exact": float((prevsame == 0).mean()),
        "ctrl_pos_by_lag": by_lag,
        "joint_vel_target_max_abs": float(np.abs(a["joint_vel_target"]).max()),
        "ctrl_vel_part_max_abs": float(np.abs(ctrl[:, :, vel_cols][act]).max()),
        "qfrc_actuator_abs_max": float(np.abs(a["qfrc_actuator"]).max()),
        "processed_eq_default_plus_scale_action_minus_bias_max_abs": float(np.abs(a["joint_pos_target"] - (a["processed_action"] - a["encoder_bias"])).max()),
    }
    # solver overflow bits
    ov = a["overflow"][act].astype(np.int64)
    bits = {}
    for k, nm in OVF.items():
        cnt = int((((ov >> k) & 1) != 0).sum())
        if cnt:
            bits[nm] = cnt
    res["solver"] = {
        "overflow_bit_counts_active": bits,
        "capacity_overflow_bits_present": sorted(set(bits) & {"NEFC", "NJMAX_NNZ", "BROADPHASE", "NARROWPHASE", "CCD", "HFIELD", "CONTACT_MATCH", "NVMAX", "EPA_HORIZON"}),
        "nacon_min_max": [int(a["nacon"].min()), int(a["nacon"].max())],
        "ncollision_min_max": [int(a["ncollision"].min()), int(a["ncollision"].max())],
        "nefc_min_max_active": [int(a["nefc"][act].min()), int(a["nefc"][act].max())],
        "solver_niter_max_active": int(a["solver_niter"][act].max()),
    }
    # termination cause counts among first completions
    tn = meta["contact"]["termination_terms"]
    tf = a["term_flags"]
    fd = a["first_done_active"].astype(bool)
    res["termination_first_completions"] = {n: int((tf[..., j][fd]).sum()) for j, n in enumerate(tn)}
    res["termination_first_completions"]["count"] = int(fd.sum())
    return res


def main():
    out = {name: arm_evidence(name) for name in ARMS if (ARMS[name] / "capture.npz").is_file()}
    (B_DIR / "evidence_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    # CSV target visibility per clip per arm
    rows = []
    for name, r in out.items():
        for mid, c in r["targets_per_clip"].items():
            rows.append({"arm": name, "motion_id": mid, **c})
    if rows:
        with open(B_DIR / "target_visibility.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print(json.dumps({k: {"targets": v["targets_overall"], "solver": v["solver"], "action_response": {kk: v["action_response"][kk] for kk in ("lag_values", "all_8_actuator_groups_share_lag", "ctrl_pos_matches_joint_target_same_step_max_abs", "ctrl_pos_matches_joint_target_prev_step_max_abs", "ctrl_pos_same_step_frac_exact", "ctrl_pos_prev_step_frac_exact")}} for k, v in out.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
