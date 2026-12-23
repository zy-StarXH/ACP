#!/usr/bin/env python3
"""Same-state reward-term alignment: environment formulas vs imagination analytic MDP.

Uses all real transitions of the base capture (t=0..S-1, no reset crossing) with identical state, action,
previous actions, xi context, reference time/flag and an identical contact input (measured contact flags).
The live env reward_manager per-term buffer was NOT captured; env-path terms are recomputed offline from the
source formulas and captured quantities.  Differences/missing conditions are reported explicitly.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
import numpy as np, torch

import wm_common as wc
import wm_metrics as wmm
import wm_reward as wr

OUT = wc.WM_DIR / "evidence"
OUT.mkdir(parents=True, exist_ok=True)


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
    # all real transitions t=0..S_e-1
    el, tl = [], []
    for e in range(sa.N):
        S = int(sa.S[e]); el.append(torch.full((S,), e, dtype=torch.long)); tl.append(torch.arange(S))
    E = torch.cat(el); T = torch.cat(tl); B = len(E)
    terms = list(wr.TERM_ORDER)
    abs_diff = {k: [] for k in terms}
    rel_mag = {k: [] for k in terms}
    weighted_diff = {k: [] for k in terms}
    rewards_m, rewards_e = [], []
    # also collect per-term means over all
    vals_m = {k: [] for k in terms}; vals_e = {k: [] for k in terms}
    CH = 1024
    for s in range(0, B, CH):
        sl = slice(s, min(B, s + CH))
        env = E[sl]; t = T[sl]
        S_end = sa.state_index(env, t + 1); S_start = sa.state_index(env, t)
        fk_end = kin.forward_all(*S_end); fk_start = kin.forward_all(*S_start)
        contact = sa.meas_flag[env, t + 1]
        xi = sa.xi_full_pre[env, t]
        a, ap, ap2 = sa.a[env, t], sa.a_prev[env, t], sa.a_prev2[env, t]
        extra = {"ctrl_pos": eng.ctrl_pos[t, env], "ctrl_vel": eng.ctrl_vel[t, env], "qfrc_joint": eng.qfrc_act_joint[t, env]}
        rg = eng._gather_refs(env, t + 1)
        om = eng.terms(S_end=S_end, S_start=S_start, fk_end=fk_end, fk_start=fk_start, a=a, a_prev=ap, a_prev2=ap2,
                       xi_full=xi, contact=contact, env_ids=env, k_state=t + 1, t_transition=t, mode="mdp", extra_ctrl=extra, rg=rg)
        oe = eng.terms(S_end=S_end, S_start=S_start, fk_end=fk_end, fk_start=fk_start, a=a, a_prev=ap, a_prev2=ap2,
                       xi_full=xi, contact=contact, env_ids=env, k_state=t + 1, t_transition=t, mode="env", extra_ctrl=extra, rg=rg)
        for k in terms:
            vm, ve = om["terms"][k], oe["terms"][k]
            d = (vm - ve).abs()
            abs_diff[k].append(d)
            rel_mag[k].append(torch.maximum(vm.abs(), ve.abs()))
            weighted_diff[k].append((om["weighted"][k] - oe["weighted"][k]).abs())
            vals_m[k].append(vm); vals_e[k].append(ve)
        rewards_m.append(om["reward"]); rewards_e.append(oe["reward"])
    rows = []
    summary = {}
    for k in terms:
        d = torch.cat(abs_diff[k]); mag = torch.cat(rel_mag[k]); wd = torch.cat(weighted_diff[k])
        vm = torch.cat(vals_m[k]); ve = torch.cat(vals_e[k])
        summary[k] = {
            "n": int(len(d)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
            "p99_abs_diff": float(d.quantile(0.99)), "max_rel_diff": float((d / mag.clamp(min=1e-9)).max()),
            "max_abs_weighted_diff": float(wd.max()),
            "mean_mdp": float(vm.mean()), "mean_env": float(ve.mean()),
            "nonzero_env": int((ve.abs() > 1e-12).sum()), "weight": eng.weights.get(k, 0.0),
            "parity": bool(float(d.max()) <= 1e-4 * max(1.0, float(mag.max()))),
        }
        rows.append({"term": k, "weight": eng.weights.get(k, 0.0), **{kk: vv for kk, vv in summary[k].items() if kk != "weight"}})
    rm = torch.cat(rewards_m); re_ = torch.cat(rewards_e)
    rdiff = (rm - re_).abs()
    wrows = list(csv.DictReader(open(wc.WM_DIR / "paired_openloop_predictions.csv")))  # unused
    out = {
        "scope": "all real transitions of base capture (48 envs, t=0..S-1, 9791 transitions), no reset crossing",
        "n_transitions": int(B), "dt": eng.dt, "dt_source": "sim.mujoco.timestep(0.005) * decimation(4)",
        "units": "raw term values dimensionless (exp kernels); weighted per-step contribution = weight * dt * term; reward = sum weighted contributions",
        "reference_alignment": "both paths use the same captured state-time reference frame index, sidecar frame (phase for target lookup) and origin; reference positions/quats reconstructed from motion npz + source FK/velocity estimator and validated (setup_verification.json)",
        "contact_input_alignment": "identical input passed to both paths: measured |Fz|max>1N contact flags at the transition end state (for imagined prediction the model contact probability is used instead; not in this alignment)",
        "terms": summary, "weighted_total": {
            "max_abs_diff": float(rdiff.max()), "mean_abs_diff": float(rdiff.mean()), "p99_abs_diff": float(rdiff.quantile(0.99)),
            "corr": float(torch.corrcoef(torch.stack((rm, re_)))[0, 1]),
            "mean_mdp_reward": float(rm.mean()), "mean_env_reward": float(re_.mean()),
            "note": "difference dominated by joint_torque: env uses captured qfrc_actuator; mdp reconstructs applied PD torque from state/action/xi",
        },
        "notes": eng.notes,
        "missing_conditions": [
            "live env RewardManager._termwise_reward_buf per-term values were not captured in base capture; env-path terms are recomputed offline from source formulas using captured state/actions/ctrl/qfrc_actuator, reconstructed reference/FK and measured contact flags",
            "robot body_link_lin_vel_w / body_link_ang_vel_w per step were not captured; reconstructed by ACPKinematics from captured qpos/qvel (FK positions validated to 3.1e-5 m vs capture; initial reference v/w/q/qd validated)",
            "reference tracked-body quaternions/velocities (14 bodies) are reconstructed with the source motion loader velocity estimator (frontbackward) and FK; reference 9 contact-link positions validated to 3.8e-4 m and flags exactly, initial pelvis R/v/w/q/qd validated",
            "env torque_limit_excess needs compiled-model actuator_gainprm after DR; reconstructed from nominal config gains x xi_static kp/kd scales and config effort limits",
            "env joint_torque uses captured qfrc_actuator; mdp joint_torque reconstructs PD applied torque; these are different sources (quantified above)",
            "track_planned_contact has weight 0.0 in Stage 1; RewardManager skips it, so its env-path value is only recomputed analytically",
            "contact_violation is an env termination using contact force >1N, while the imagination soft termination uses a torso-terrain SDF hazard; they are aligned in role only, not identical judge",
        ],
    }
    wc.save_json(OUT / "reward_formula_alignment.json", out)
    with open(OUT / "reward_formula_alignment.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: {"max": summary[k]["max_abs_diff"], "mean": summary[k]["mean_abs_diff"], "parity": summary[k]["parity"], "nz": summary[k]["nonzero_env"]} for k in terms}, indent=1, default=str))
    print("total reward diff", out["weighted_total"])
    print("elapsed", time.time() - t0)


if __name__ == "__main__":
    main()
