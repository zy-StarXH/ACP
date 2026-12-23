#!/usr/bin/env python3
"""Open-loop H0-30000 world-model diagnosis on the existing base capture (CPU only).

Rollouts start from real valid states/actions/external conditions, feed the
captured real actions and nuisance context, never correct the predicted state
and never cross a reset.  Two evaluation designs:
  * terminal horizons: starts 1/8/16/32 steps before each episode end, all
    predicting the SAME final frame;
  * common-start horizons: from a shared real start state (grid u=0,16,... with
    u+32<=S) roll 32 steps and score horizons 1/8/16/32.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
import numpy as np
import torch

import wm_common as wc
import wm_metrics as wmm

OUT = wc.WM_DIR
EVID = OUT / "evidence"
EVID.mkdir(parents=True, exist_ok=True)
TERMINAL_K = (1, 8, 16, 32)
COMMON_H = (1, 8, 16, 32)
COMMON_STRIDE = 16
COMMON_MAX_STEPS = 32


def fmt(x):
    if isinstance(x, (np.floating, float)):
        if math.isnan(float(x)):
            return "nan"
        return f"{float(x):.9g}"
    return x


def write_csv(path: Path, rows: list[dict], fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})


@torch.no_grad()
def gather_refs(refs, mid_t, env, local, origin):
    B = len(env)
    out = None
    for mid in wc.MOTION_IDS:
        sel = torch.where(mid_t[env] == int(mid))[0]
        if len(sel) == 0:
            continue
        g = refs[int(mid)].gather(local[sel], origin[sel])
        if out is None:
            out = {k: torch.zeros((B,) + tuple(v.shape[1:]), dtype=v.dtype) for k, v in g.items()}
        for k, v in g.items():
            out[k][sel] = v
    return out


@torch.no_grad()
def eval_batch(S_pred, logits, env, k_state, ctxd):
    """Evaluate predicted states/logits [B,...] against real state at state index k_state."""
    sa, kin, refs, torso_sdf, mid_t, softness = ctxd["sa"], ctxd["kin"], ctxd["refs"], ctxd["torso_sdf"], ctxd["mid_t"], ctxd["softness"]
    S_real = sa.state_index(env, k_state)
    fk_pred = kin.forward_all(*S_pred)
    fk_real = kin.forward_all(*S_real)
    fm = wmm.fk_metrics(fk_pred, fk_real)
    cm = wmm.contact_metrics(logits, sa.meas_flag[env, k_state], sa.ref_flag[env, k_state])
    local = sa.local_frame[env, k_state]
    phase = sa.phase[env, k_state]
    origin = sa.origin[env, k_state]
    rg = gather_refs(refs, mid_t, env, local, origin)
    ref_links = rg["contact_links_pos_w"]
    ref_pelR = rg["link_R"][:, 2]
    ref_torso_p = rg["track_pos_w"][:, 9]
    ref_torso_R = rg["track_R"][:, 9]
    sp = wmm.soft_termination_terms(S_pred, fk_pred, ref_links, ref_pelR, ref_torso_p, ref_torso_R, env, origin, torso_sdf, softness)
    sr = wmm.soft_termination_terms(S_real, fk_real, ref_links, ref_pelR, ref_torso_p, ref_torso_R, env, origin, torso_sdf, softness)
    return {"fk": fm, "contact": cm, "soft_pred": sp, "soft_real": sr, "ref": rg, "fk_pred": fk_pred, "fk_real": fk_real}


@torch.no_grad()
def rollout(ctxd, env, start_u, n_steps, keep_all=True, tag=""):
    wm, kin, scan, sa = ctxd["wm"], ctxd["kin"], ctxd["scan"], ctxd["sa"]
    B = len(env)
    S_hat = sa.state_index(env, start_u)
    origins = sa.origin[env, 0]
    rec = {k: [] for k in ("p", "R", "v", "w", "q", "qd", "logits", "a", "t")} if keep_all else None
    logits = None
    for j in range(n_steps):
        t = start_u + j
        a = sa.a[env, t]
        a_prev = sa.a_prev[env, t]
        xi_n = wm.normalize_xi(sa.xi_full_pre[env, t])
        ctx, fk = wc.wm_context(kin, scan, S_hat, env, origins, a_prev, pelvis_idx=2)
        S_hat, logits = wm.step(S_hat, a, xi_n, ctx)
        if keep_all:
            for i, k in enumerate(("p", "R", "v", "w", "q", "qd")):
                rec[k].append(S_hat[i].clone())
            rec["logits"].append(logits.clone())
            rec["a"].append(a.clone())
            rec["t"].append(t.clone())
    if keep_all:
        out = {k: torch.stack(v, 0) for k, v in rec.items()}  # [n_steps, B, ...]
        out["env"] = env.clone()
        out["start_u"] = start_u.clone()
        return out
    return S_hat, logits


def summarize(vals):
    import numpy as np
    x = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=np.float64)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
            "max": float(x.max()), "min": float(x.min())}


def main():
    t_start = time.time()
    wm = wc.LoadedWM()
    meta, cap = wc.load_base()
    sa = wc.StateArrays(meta, cap)
    from instinct_mj.rl.acp.kinematics import ACPKinematics
    from instinct_mj.rl.acp.planner import TRACKED_LINKS
    xml = wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_10eaff2a5a01.xml"
    kin = ACPKinematics("cpu", meta["model"]["robot_joint_names"], list(TRACKED_LINKS), str(xml), num_primary=9)
    refs = {mid: wc.RefMotion(mid, meta["model"]["robot_joint_names"], kin) for mid in wc.MOTION_IDS}
    scan = wc.ScanByEnv(sa.env_clip)
    torso_segs = wmm.load_torso_segments(True)
    torso_sdf = wmm.TorsoSDF(scan, torso_segs, sa.env_clip)
    mid_t = torch.as_tensor(sa.env_clip, dtype=torch.long)
    env_yaml = wc.yaml.safe_load((wc.CKPT_DIR / "params/env.yaml").read_text())
    agent_yaml = wc.yaml.safe_load((wc.CKPT_DIR / "params/agent.yaml").read_text())
    softness = float(agent_yaml.get("soft_term_softness", 0.05))
    ctxd = {"wm": wm, "kin": kin, "scan": scan, "sa": sa, "refs": refs, "torso_sdf": torso_sdf, "mid_t": mid_t, "softness": softness}
    # episode metadata
    episode_terms = [sa.final_terms(e) for e in range(sa.N)]
    motion_names = {int(m): n for m, n in zip(meta["runner"]["selected_clip_indices"], meta["runner"]["selected_clip_names"])}
    names_by_env = [motion_names[int(m)] for m in sa.env_clip]
    # real outcome per env from base capture success rule (same as B compare): dataset_exhausted/time_out & not failed + xy/maxxy
    # compute using captured final arrays (base captured outcomes already verified); derive success label from final terms + xy/maxxy capture
    def real_success(e):
        # capture final state index S -> step t=S-1; use eval_tracker rule with captured xy/maxxy
        t = int(sa.S[e]) - 1
        f = sa.final_terms(e)
        xy = float(cap["xy"][t, e]); maxxy = float(cap["maxxy_run"][t, e]); maxdev = float(cap["maxdev_run"][t, e])
        prog = (xy < 0.5) and (maxxy < 1.0)
        success = bool(f["reached"] and prog)
        strict = bool(success and maxdev < 0.35)
        return {"success": success, "strict": strict, "xy": xy, "maxxy": maxxy, "maxdev": maxdev}
    real_labels = [real_success(e) for e in range(sa.N)]

    all_rows = []
    contact_rows = []
    pred_npz = {}
    terminal_meta = []

    # ---------------- 1. terminal horizons: starts S-k -> predict common final frame S ----------------
    for k in TERMINAL_K:
        env = torch.where(torch.as_tensor(sa.S) >= k)[0]
        start_u = torch.as_tensor(sa.S)[env] - k
        t0 = time.time()
        rec = rollout(ctxd, env, start_u, k, keep_all=True, tag=f"term{k}")
        S_final = {kk: rec[kk][-1] for kk in ("p", "R", "v", "w", "q", "qd")}
        logits_final = rec["logits"][-1]
        k_state = torch.as_tensor(sa.S)[env]  # state index S
        ev = eval_batch(tuple(S_final[kk] for kk in ("p", "R", "v", "w", "q", "qd")), logits_final, env, k_state, ctxd)
        for b in range(len(env)):
            e = int(env[b]); rl = real_labels[e]; ft = episode_terms[e]
            row = {
                "scope": "terminal", "env_id": e, "motion_id": int(sa.env_clip[e]), "motion_name": names_by_env[e],
                "episode_success": rl["success"], "episode_strict_success": rl["strict"],
                "episode_reached": ft["reached"], "episode_failed": ft["failed"], "episode_causes": "|".join(ft["causes"]),
                "episode_steps": int(sa.S[e]), "rollout_start_state": int(start_u[b]), "target_state_index": int(k_state[b]),
                "horizon": int(k), "target_is_episode_final": True,
            }
            for kk in ("pelvis_3d", "pelvis_xy", "pelvis_z", "pelvis_rot_rad", "left_foot_3d", "left_foot_xy", "left_foot_z",
                       "right_foot_3d", "right_foot_xy", "right_foot_z", "feet_max_3d", "links9_mean_3d", "links9_max_3d"):
                v = ev["fk"][kk]
                row[kk + "_m" if kk not in ("pelvis_rot_rad",) else kk] = float(v[b])
            for kk in ("bce_mean9", "acc9", "abs_err_mean9", "true_count", "pred_count", "bce_ref_mean9", "acc_ref9"):
                if ev["contact"][kk] is not None:
                    row["contact_" + kk] = float(ev["contact"][kk][b])
            for pf, sfx in (("soft_pred", "pred"), ("soft_real", "real")):
                s = ev[pf]
                for kk in ("e_z", "e_pg", "e_xy", "e_foot", "worst_ratio", "p_geom", "violation_dist", "p_violation", "soft_risk"):
                    row[f"{kk}_{sfx}"] = float(s[kk][b])
                row[f"dominant_{sfx}"] = s["dominant_names"][int(s["dominant"][b])]
                row[f"violation_active"] = bool(s["violation_active"][b])
            row["real_capture_term_flags"] = json.dumps({n: bool(sa.term_flags[int(k_state[b]) - 1, e, j]) for j, n in enumerate(sa.termination_terms)})
            row["contact_probs"] = ev["contact"]["probs"][b].numpy().round(6).tolist()
            row["contact_labels_measured"] = sa.meas_flag[e, int(k_state[b])].numpy().astype(int).tolist()
            row["contact_labels_ref"] = sa.ref_flag[e, int(k_state[b])].numpy().astype(int).tolist()
            all_rows.append(row)
        # save rollout trajectory
        for kk in ("p", "R", "v", "w", "q", "qd", "logits", "a", "t"):
            pred_npz[f"terminal_k{k}_{kk}"] = rec[kk].numpy()
        pred_npz[f"terminal_k{k}_env"] = env.numpy()
        pred_npz[f"terminal_k{k}_start_u"] = start_u.numpy()
        print(f"[terminal k={k}] n={len(env)} steps={k} time={time.time()-t0:.2f}s", flush=True)

    # ---------------- 2. common-start four horizons (starts grid 0,16,... with u+32<=S) ----------------
    env_l, start_l = [], []
    for e in range(sa.N):
        S = int(sa.S[e])
        for u in range(0, S - COMMON_MAX_STEPS + 1, COMMON_STRIDE):
            env_l.append(e); start_l.append(u)
    env_c = torch.tensor(env_l, dtype=torch.long)
    start_c = torch.tensor(start_l, dtype=torch.long)
    t0 = time.time()
    rec_c = rollout(ctxd, env_c, start_c, COMMON_MAX_STEPS, keep_all=True, tag="common")
    print(f"[common] starts={len(env_c)} steps={COMMON_MAX_STEPS} rollout_time={time.time()-t0:.2f}s", flush=True)
    for kk in ("p", "R", "v", "w", "q", "qd", "logits", "a", "t"):
        pred_npz[f"common_{kk}"] = rec_c[kk].numpy()
    pred_npz["common_env"] = env_c.numpy(); pred_npz["common_start_u"] = start_c.numpy()
    for h in COMMON_H:
        t0 = time.time()
        S_h = tuple(rec_c[kk][h - 1] for kk in ("p", "R", "v", "w", "q", "qd"))
        logits_h = rec_c["logits"][h - 1]
        k_state = start_c + h
        ev = eval_batch(S_h, logits_h, env_c, k_state, ctxd)
        for b in range(len(env_c)):
            e = int(env_c[b]); rl = real_labels[e]; ft = episode_terms[e]
            row = {
                "scope": "common_start", "env_id": e, "motion_id": int(sa.env_clip[e]), "motion_name": names_by_env[e],
                "episode_success": rl["success"], "episode_strict_success": rl["strict"],
                "episode_reached": ft["reached"], "episode_failed": ft["failed"], "episode_causes": "|".join(ft["causes"]),
                "episode_steps": int(sa.S[e]), "rollout_start_state": int(start_c[b]), "target_state_index": int(k_state[b]),
                "horizon": int(h), "target_is_episode_final": bool(int(k_state[b]) == int(sa.S[e])),
            }
            for kk in ("pelvis_3d", "pelvis_xy", "pelvis_z", "pelvis_rot_rad", "left_foot_3d", "left_foot_xy", "left_foot_z",
                       "right_foot_3d", "right_foot_xy", "right_foot_z", "feet_max_3d", "links9_mean_3d", "links9_max_3d"):
                v = ev["fk"][kk]
                row[kk + "_m" if kk not in ("pelvis_rot_rad",) else kk] = float(v[b])
            for kk in ("bce_mean9", "acc9", "abs_err_mean9", "true_count", "pred_count", "bce_ref_mean9", "acc_ref9"):
                if ev["contact"][kk] is not None:
                    row["contact_" + kk] = float(ev["contact"][kk][b])
            for pf, sfx in (("soft_pred", "pred"), ("soft_real", "real")):
                s = ev[pf]
                for kk in ("e_z", "e_pg", "e_xy", "e_foot", "worst_ratio", "p_geom", "violation_dist", "p_violation", "soft_risk"):
                    row[f"{kk}_{sfx}"] = float(s[kk][b])
                row[f"dominant_{sfx}"] = s["dominant_names"][int(s["dominant"][b])]
                row["violation_active"] = bool(s["violation_active"][b])
            row["real_capture_term_flags"] = json.dumps({n: bool(sa.term_flags[int(k_state[b]) - 1, e, j]) for j, n in enumerate(sa.termination_terms)}) if int(k_state[b]) >= 1 else "{}"
            row["contact_probs"] = ev["contact"]["probs"][b].numpy().round(6).tolist()
            row["contact_labels_measured"] = sa.meas_flag[e, int(k_state[b])].numpy().astype(int).tolist()
            row["contact_labels_ref"] = sa.ref_flag[e, int(k_state[b])].numpy().astype(int).tolist()
            all_rows.append(row)
        print(f"[common h={h}] n={len(env_c)} time={time.time()-t0:.2f}s", flush=True)

    # ---------------- outputs ----------------
    write_csv(OUT / "paired_openloop_predictions.csv", all_rows)
    # per-horizon/scope aggregates
    summary = {"meta": {"task": "H0-30000 WM open-loop diagnosis", "scope": ["terminal", "common_start"],
                        "terminal_horizons_steps": list(TERMINAL_K), "common_horizons_steps": list(COMMON_H),
                        "common_start_stride": COMMON_STRIDE, "common_start_rule": "u = 0,16,... with u+32<=S (real episode length)",
                        "n_episodes": int(sa.N), "n_episode_success": int(sum(r["success"] for r in real_labels)),
                        "n_episode_failure": int(sa.N - sum(r["success"] for r in real_labels)),
                        "no_state_correction": True, "no_reset_crossing": True,
                        "real_actions_fed": "captured a_applied[t] (joint order)",
                        "context": "pelvis z + exact box critic scan at predicted pelvis pose (validated vs capture) + previous real action; xi_n = sidecar-normalized full DR context",
                        "softness": softness, "torso_sdf": {"links": ["torso_link"], "n_segments": torso_segs["n_segments"], "simplified": torso_segs["simplified"]},
                        "checks": {"setup_ok": True, "experiment": "see evidence/setup_verification.json"}},
               "groups": {}}
    metric_cols = ["pelvis_3d_m", "pelvis_xy_m", "pelvis_z_m", "pelvis_rot_rad", "left_foot_3d_m", "left_foot_xy_m", "left_foot_z_m",
                   "right_foot_3d_m", "right_foot_xy_m", "right_foot_z_m", "feet_max_3d_m", "links9_mean_3d_m", "links9_max_3d_m",
                   "contact_bce_mean9", "contact_acc9", "contact_abs_err9", "contact_bce_ref_mean9", "contact_acc_ref9",
                   "soft_risk_pred", "soft_risk_real", "worst_ratio_pred", "worst_ratio_real",
                   "e_z_pred", "e_z_real", "e_pg_pred", "e_pg_real", "e_xy_pred", "e_xy_real", "e_foot_pred", "e_foot_real",
                   "violation_dist_pred", "violation_dist_real", "p_violation_pred", "p_violation_real"]
    for scope in ("terminal", "common_start"):
        rows = [r for r in all_rows if r["scope"] == scope]
        for h in (TERMINAL_K if scope == "terminal" else COMMON_H):
            sub = [r for r in rows if r["horizon"] == h]
            g = {"n": len(sub), "n_success_episodes": sum(1 for r in sub if r["episode_success"]),
                 "n_failure_episodes": sum(1 for r in sub if not r["episode_success"]), "metrics": {}, "by_outcome": {}}
            g["metrics"] = {c: summarize([r[c] for r in sub]) for c in metric_cols if c in sub[0]}
            # contact per link
            probs = np.array([r["contact_probs"] for r in sub]); labs = np.array([r["contact_labels_measured"] for r in sub])
            refs_l = np.array([r["contact_labels_ref"] for r in sub])
            g["metrics"]["contact_prob_mae_per_link"] = (np.abs(probs - labs).mean(0).round(6).tolist())
            g["metrics"]["contact_acc_per_link"] = (((probs >= 0.5) == (labs > 0.5)).mean(0).astype(float).round(6).tolist())
            g["metrics"]["contact_true_rate_per_link"] = labs.mean(0).round(6).tolist()
            g["metrics"]["contact_pred_rate_per_link"] = (probs >= 0.5).mean(0).round(6).tolist()
            g["metrics"]["contact_bce_per_link"] = (-(labs * np.log(np.clip(probs, 1e-9, 1)) + (1 - labs) * np.log(np.clip(1 - probs, 1e-9, 1)))).mean(0).round(6).tolist()
            for out_label, sel in (("success_episodes", [r for r in sub if r["episode_success"]]), ("failure_episodes", [r for r in sub if not r["episode_success"]])):
                if sel:
                    g["by_outcome"][out_label] = {c: summarize([r[c] for r in sel]) for c in
                                                  ("pelvis_3d_m", "feet_max_3d_m", "contact_acc9", "contact_bce_mean9", "soft_risk_pred", "soft_risk_real", "worst_ratio_pred")}
            # terminal soft risk by real termination result (failed vs reached) and at final frame only
            if scope == "terminal":
                fin = [r for r in sub if r["target_is_episode_final"]]
                g["terminal_final_soft_risk"] = {
                    "n": len(fin),
                    "pred_vs_real_mae": float(np.mean([abs(r["soft_risk_pred"] - r["soft_risk_real"]) for r in fin])),
                    "pred_vs_real_max_abs": float(np.max([abs(r["soft_risk_pred"] - r["soft_risk_real"]) for r in fin])),
                    "failed_episodes": {"n": sum(1 for r in fin if r["episode_failed"]),
                                        "soft_risk_pred": summarize([r["soft_risk_pred"] for r in fin if r["episode_failed"]]),
                                        "soft_risk_real": summarize([r["soft_risk_real"] for r in fin if r["episode_failed"]]),
                                        "n_pred_ge_0.5": sum(1 for r in fin if r["episode_failed"] and r["soft_risk_pred"] >= 0.5)},
                    "reached_episodes": {"n": sum(1 for r in fin if not r["episode_failed"]),
                                         "soft_risk_pred": summarize([r["soft_risk_pred"] for r in fin if not r["episode_failed"]]),
                                         "soft_risk_real": summarize([r["soft_risk_real"] for r in fin if not r["episode_failed"]]),
                                         "n_pred_ge_0.5": sum(1 for r in fin if not r["episode_failed"] and r["soft_risk_pred"] >= 0.5)},
                }
            summary["groups"][f"{scope}_h{h}"] = g
    # save prediction trajectories & per-sample contact arrays
    np.savez_compressed(OUT / "rollout_predictions.npz", **pred_npz)
    wc.save_json(OUT / "openloop_summary.json", summary)
    # per-link contact CSV for terminal and common
    crows = []
    for scope in ("terminal", "common_start"):
        rows = [r for r in all_rows if r["scope"] == scope]
        for h in (TERMINAL_K if scope == "terminal" else COMMON_H):
            sub = [r for r in rows if r["horizon"] == h]
            probs = np.array([r["contact_probs"] for r in sub]); labs = np.array([r["contact_labels_measured"] for r in sub]); refs_l = np.array([r["contact_labels_ref"] for r in sub])
            for j, link in enumerate(meta["contact"]["contact_links"]):
                pj = probs[:, j]; yj = labs[:, j]; rj = refs_l[:, j]
                bce = float(-(yj * np.log(np.clip(pj, 1e-9, 1)) + (1 - yj) * np.log(np.clip(1 - pj, 1e-9, 1))).mean())
                crows.append({"scope": scope, "horizon": h, "link_index": j, "link": link, "n": len(sub),
                              "true_rate": float(yj.mean()), "pred_rate_0.5": float((pj >= 0.5).mean()),
                              "acc_0.5": float(((pj >= 0.5) == (yj > 0.5)).mean()), "bce": bce,
                              "mae": float(np.abs(pj - yj).mean()), "ref_true_rate": float(rj.mean()),
                              "acc_vs_ref_0.5": float(((pj >= 0.5) == (rj > 0.5)).mean())})
    write_csv(OUT / "contact_link_summary.csv", crows)
    elapsed = time.time() - t_start
    summary["elapsed_s"] = elapsed
    wc.save_json(OUT / "openloop_summary.json", summary)
    print(f"[done] rows={len(all_rows)} elapsed={elapsed:.1f}s outputs={OUT}")


if __name__ == "__main__":
    main()
