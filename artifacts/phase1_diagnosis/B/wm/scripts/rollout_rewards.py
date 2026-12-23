#!/usr/bin/env python3
"""Terminal-horizon reward / soft-termination / return comparison for H0-30000 open-loop rollouts.

For each terminal horizon k in 1/8/16/32 (starts S-k, predicts the same final frame S), evaluates:
  * imagination path (ACPMDP formulas on PREDICTED states, WM contact probabilities, real actions/context/reference time)
  * real env path (source env reward formulas on REAL states, measured contact flags, captured ctrl/qfrc)
  * real MDP path (ACPMDP formulas on REAL states with measured contacts) for same-state alignment
Reports per-step final reward, discounted return, soft-termination-survival-weighted return, and final-frame
soft risk; lists missing conditions explicitly.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
import numpy as np, torch

import wm_common as wc
import wm_metrics as wmm
import wm_reward as wr

OUT = wc.WM_DIR
EVID = OUT / "evidence"
TERMINAL_K = (1, 8, 16, 32)
GAMMA = 0.99


def summ(x):
    x = np.asarray([float(v) for v in x], dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)), "max": float(x.max()), "min": float(x.min())}


@torch.no_grad()
def main():
    t0 = time.time()
    meta, cap = wc.load_base()
    sa = wc.StateArrays(meta, cap)
    from instinct_mj.rl.acp.kinematics import ACPKinematics
    from instinct_mj.rl.acp.planner import TRACKED_LINKS
    xml = next(p for p in [wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_10eaff2a5a01.xml",
                           wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_5a5c355d245e.xml"] if p.is_file())
    kin = ACPKinematics("cpu", meta["model"]["robot_joint_names"], list(TRACKED_LINKS), str(xml), num_primary=9)
    refs = {mid: wc.RefMotion(mid, meta["model"]["robot_joint_names"], kin) for mid in wc.MOTION_IDS}
    mid_t = torch.as_tensor(sa.env_clip, dtype=torch.long)
    env_yaml = wc.yaml.safe_load((wc.CKPT_DIR / "params/env.yaml").read_text())
    agent_yaml = wc.yaml.safe_load((wc.CKPT_DIR / "params/agent.yaml").read_text())
    eng = wr.RewardEngine({"sa": sa, "kin": kin, "refs": refs, "mid_t": mid_t}, meta, cap, env_yaml, agent_yaml)
    scan = wc.ScanByEnv(sa.env_clip)
    torso_sdf = wmm.TorsoSDF(scan, wmm.load_torso_segments(True), sa.env_clip)
    softness = float(agent_yaml.get("soft_term_softness", 0.05))
    motion_names = {int(m): n for m, n in zip(meta["runner"]["selected_clip_indices"], meta["runner"]["selected_clip_names"])}
    # episode outcomes from capture (same rule as B/report)
    def episode_info(e):
        t = int(sa.S[e]) - 1
        ft = sa.final_terms(e)
        xy = float(cap["xy"][t, e]); maxxy = float(cap["maxxy_run"][t, e]); maxdev = float(cap["maxdev_run"][t, e])
        success = bool(ft["reached"] and xy < 0.5 and maxxy < 1.0)
        strict = bool(success and maxdev < 0.35)
        return {"success": success, "strict": strict, "reached": ft["reached"], "failed": ft["failed"], "causes": "|".join(ft["causes"]), "steps": int(sa.S[e])}

    rp = np.load(OUT / "rollout_predictions.npz", allow_pickle=False)
    rows = []
    term_rows = []
    for k in TERMINAL_K:
        env = torch.as_tensor(rp[f"terminal_k{k}_env"], dtype=torch.long)
        start_u = torch.as_tensor(rp[f"terminal_k{k}_start_u"], dtype=torch.long)
        B = len(env)
        pred = {kk: torch.as_tensor(rp[f"terminal_k{k}_{kk}"], dtype=torch.float32) for kk in ("p", "R", "v", "w", "q", "qd")}
        logits_all = torch.as_tensor(rp[f"terminal_k{k}_logits"], dtype=torch.float32)
        t_all = torch.as_tensor(rp[f"terminal_k{k}_t"], dtype=torch.long)
        # accumulate per-step reward and risk
        step_reward_imag = torch.zeros(k, B); step_reward_real_env = torch.zeros(k, B); step_reward_real_mdp = torch.zeros(k, B)
        risk_imag = torch.zeros(k, B); risk_real = torch.zeros(k, B)
        final_terms = None
        for j in range(k):
            t = t_all[j]
            k_state = t + 1
            S_end_p = tuple(pred[kk][j] for kk in ("p", "R", "v", "w", "q", "qd"))
            if j == 0:
                S_start_p = sa.state_index(env, start_u)
            else:
                S_start_p = tuple(pred[kk][j - 1] for kk in ("p", "R", "v", "w", "q", "qd"))
            S_end_r = sa.state_index(env, k_state)
            S_start_r = sa.state_index(env, t)
            fk_end_p = kin.forward_all(*S_end_p); fk_start_p = kin.forward_all(*S_start_p)
            fk_end_r = kin.forward_all(*S_end_r); fk_start_r = kin.forward_all(*S_start_r)
            a, ap, ap2 = sa.a[env, t], sa.a_prev[env, t], sa.a_prev2[env, t]
            xi = sa.xi_full_pre[env, t]
            rg = eng._gather_refs(env, k_state)
            contact_imag = torch.sigmoid(logits_all[j])
            contact_real = sa.meas_flag[env, k_state]
            extra = {"ctrl_pos": eng.ctrl_pos[t, env], "ctrl_vel": eng.ctrl_vel[t, env], "qfrc_joint": eng.qfrc_act_joint[t, env]}
            oi = eng.terms(S_end=S_end_p, S_start=S_start_p, fk_end=fk_end_p, fk_start=fk_start_p, a=a, a_prev=ap, a_prev2=ap2,
                           xi_full=xi, contact=contact_imag, env_ids=env, k_state=k_state, t_transition=t, mode="mdp", rg=rg)
            or_e = eng.terms(S_end=S_end_r, S_start=S_start_r, fk_end=fk_end_r, fk_start=fk_start_r, a=a, a_prev=ap, a_prev2=ap2,
                             xi_full=xi, contact=contact_real, env_ids=env, k_state=k_state, t_transition=t, mode="env", extra_ctrl=extra, rg=rg)
            or_m = eng.terms(S_end=S_end_r, S_start=S_start_r, fk_end=fk_end_r, fk_start=fk_start_r, a=a, a_prev=ap, a_prev2=ap2,
                             xi_full=xi, contact=contact_real, env_ids=env, k_state=k_state, t_transition=t, mode="mdp", extra_ctrl=extra, rg=rg)
            step_reward_imag[j] = oi["reward"]; step_reward_real_env[j] = or_e["reward"]; step_reward_real_mdp[j] = or_m["reward"]
            # soft termination risk at each predicted/real end state (reference at the same state-time frame)
            ref_links = rg["contact_links_pos_w"]; ref_pelR = rg["link_R"][:, 2]
            ref_torso_p = rg["track_pos_w"][:, 9]; ref_torso_R = rg["track_R"][:, 9]
            origin = sa.origin[env, k_state]
            sp = wmm.soft_termination_terms(S_end_p, fk_end_p, ref_links, ref_pelR, ref_torso_p, ref_torso_R, env, origin, torso_sdf, softness)
            sr = wmm.soft_termination_terms(S_end_r, fk_end_r, ref_links, ref_pelR, ref_torso_p, ref_torso_R, env, origin, torso_sdf, softness)
            risk_imag[j] = sp["soft_risk"]; risk_real[j] = sr["soft_risk"]
            if j == k - 1:
                final_terms = (oi, or_e, or_m)
        # returns
        def returns(step_r, step_risk):
            simple = (GAMMA ** torch.arange(k, dtype=torch.float32)[:, None] * step_r).sum(0)
            alive = torch.cumprod(1 - step_risk, 0)
            w = torch.cat((torch.ones(1, B), alive[:-1]), 0)
            surv = (GAMMA ** torch.arange(k, dtype=torch.float32)[:, None] * w * step_r).sum(0)
            return simple, surv
        imag_simple, imag_surv = returns(step_reward_imag, risk_imag)
        real_simple, real_surv = returns(step_reward_real_env, risk_real)
        mdp_simple, _ = returns(step_reward_real_mdp, risk_real)
        oi, or_e, or_m = final_terms
        for b in range(B):
            e = int(env[b]); info = episode_info(e)
            row = {
                "scope": "terminal_return", "env_id": e, "motion_id": int(sa.env_clip[e]), "motion_name": motion_names[int(sa.env_clip[e])],
                "episode_success": info["success"], "episode_strict_success": info["strict"],
                "episode_reached": info["reached"], "episode_failed": info["failed"], "episode_causes": info["causes"], "episode_steps": info["steps"],
                "horizon": k, "rollout_start_state": int(start_u[b]),
                "imag_final_step_reward": float(oi["reward"][b]),
                "real_env_final_step_reward": float(or_e["reward"][b]),
                "real_mdp_final_step_reward": float(or_m["reward"][b]),
                "imag_discounted_return": float(imag_simple[b]),
                "real_env_discounted_return": float(real_simple[b]),
                "real_mdp_discounted_return": float(mdp_simple[b]),
                "imag_survival_weighted_return": float(imag_surv[b]),
                "real_env_survival_weighted_return": float(real_surv[b]),
                "imag_final_soft_risk": float(risk_imag[k - 1, b]),
                "real_final_soft_risk": float(risk_real[k - 1, b]),
            }
            rows.append(row)
            for term in wr.TERM_ORDER:
                term_rows.append({
                    "env_id": e, "motion_id": int(sa.env_clip[e]), "motion_name": motion_names[int(sa.env_clip[e])],
                    "horizon": k, "episode_success": info["success"], "episode_failed": info["failed"], "term": term,
                    "weight": eng.weights.get(term, 0.0), "dt": eng.dt,
                    "imag_term": float(oi["terms"][term][b]),
                    "real_env_term": float(or_e["terms"][term][b]),
                    "real_mdp_term": float(or_m["terms"][term][b]),
                    "imag_weighted_contribution": float(oi["weighted"][term][b]),
                    "real_env_weighted_contribution": float(or_e["weighted"][term][b]),
                    "delta_imag_minus_real_env_term": float(oi["terms"][term][b] - or_e["terms"][term][b]),
                    "delta_imag_minus_real_mdp_term": float(oi["terms"][term][b] - or_m["terms"][term][b]),
                })
        print(f"[k={k}] steps={k} n={B} elapsed={time.time()-t0:.1f}s", flush=True)
    # write CSVs
    with open(OUT / "terminal_rollout_returns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / "terminal_final_reward_terms_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(term_rows[0].keys())); w.writeheader()
        for r in term_rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})
    # summaries
    summary = {"scope": "terminal horizons on base capture; predicted states open-loop from real state S-k with real actions/context, same final frame S",
               "n_envs": 48, "horizons": list(TERMINAL_K), "gamma": GAMMA,
               "units": "reward = dt(0.02) * sum_i weight_i * term_i; returns = discounted sum over transitions j=0..k-1 of step reward; survival-weighted multiplies transition j by prod_{l<j}(1-soft_risk_l) as in ACPRunner._policy_step",
               "groups": {}, "term_final_step": {}}
    for k in TERMINAL_K:
        sub = [r for r in rows if r["horizon"] == k]
        g = {"n": len(sub), "n_success_episodes": sum(1 for r in sub if r["episode_success"]), "n_failure_episodes": sum(1 for r in sub if r["episode_failed"])}
        cols = ["imag_final_step_reward", "real_env_final_step_reward", "real_mdp_final_step_reward",
                "imag_discounted_return", "real_env_discounted_return", "real_mdp_discounted_return",
                "imag_survival_weighted_return", "real_env_survival_weighted_return",
                "imag_final_soft_risk", "real_final_soft_risk"]
        g["metrics"] = {c: summ([r[c] for r in sub]) for c in cols}
        g["by_outcome"] = {}
        for name, sel in (("success", [r for r in sub if r["episode_success"]]), ("failure", [r for r in sub if not r["episode_success"]])):
            if sel:
                g["by_outcome"][name] = {"n": len(sel), **{c: summ([r[c] for r in sel]) for c in cols}}
        # differences
        g["imag_minus_real_env_final_reward"] = summ([r["imag_final_step_reward"] - r["real_env_final_step_reward"] for r in sub])
        g["imag_minus_real_env_return"] = summ([r["imag_discounted_return"] - r["real_env_discounted_return"] for r in sub])
        summary["groups"][f"k{k}"] = g
        # per-term final-step mean/abs diff
        ts = [r for r in term_rows if r["horizon"] == k]
        summary["term_final_step"][f"k{k}"] = {}
        for term in wr.TERM_ORDER:
            tt = [r for r in ts if r["term"] == term]
            summary["term_final_step"][f"k{k}"][term] = {
                "mean_imag_term": float(np.mean([r["imag_term"] for r in tt])),
                "mean_real_env_term": float(np.mean([r["real_env_term"] for r in tt])),
                "mean_delta_imag_minus_real_env": float(np.mean([r["delta_imag_minus_real_env_term"] for r in tt])),
                "mean_abs_delta_imag_minus_real_env": float(np.mean([abs(r["delta_imag_minus_real_env_term"]) for r in tt])),
                "mean_imag_contrib": float(np.mean([r["imag_weighted_contribution"] for r in tt])),
                "mean_real_env_contrib": float(np.mean([r["real_env_weighted_contribution"] for r in tt])),
            }
    summary["elapsed_s"] = time.time() - t0
    summary["missing_conditions"] = [
        "live env per-term reward buffer not captured; real_env terms are source-formula recomputations on captured real states/actions/ctrl/qfrc_actuator (see evidence/reward_formula_alignment.json for same-state formula parity)",
        "for predicted states there are no simulated actuator qfrc_actuator / ctrl measurements; env-path torque terms cannot be evaluated on predicted states, so imagined terms use the analytic ACPMDP formulas only and are compared against real-state formulas (not substituted with real intermediate states)",
        "imagination contact input = WM contact-head sigmoid probabilities at predicted states; real env contact input = measured |Fz|max>1N flags at real states",
        "reference time: evaluated at the captured real state-time reference frame/phase/origin for each state index k (same external reference for predicted and real paths); ACPRunner imagination keeps the start state's fractional phase while captured phase follows the simulator clock",
        "soft termination risk uses ACPMDP formula (4 geometric ratios + torso-terrain SDF hazard) on predicted/real states at the same reference frame; the real env termination itself is the hard captured termination flags; env contact_violation uses force>1N while imagination uses SDF hazard",
    ]
    wc.save_json(OUT / "terminal_return_summary.json", summary)
    print("[done]", json.dumps({"elapsed_s": summary["elapsed_s"], "rows": len(rows)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
