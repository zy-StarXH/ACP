#!/usr/bin/env python3
"""CPU verification of H0-30000 WM sidecar, normalization load and input alignment."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np, torch
import wm_common as wc

EVID = wc.WM_DIR / "evidence"
EVID.mkdir(parents=True, exist_ok=True)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.no_grad()
def main():
    t0 = time.time()
    out = {"checks": {}}
    # ---- 1. checkpoint / sidecar identity & config ----
    meta, cap = wc.load_base()
    ck = wc.LoadedWM()
    mpt = torch.load(wc.MODEL_PT, map_location="cpu", weights_only=True)
    agent_yaml = json.loads(json.dumps(wc.yaml.safe_load((wc.CKPT_DIR / "params/agent.yaml").read_text())))
    sc = ck.ck
    cfg = sc["cfg"]
    cfg_checks = {}
    for key in ("wm_scan", "wm_physics_inputs", "wm_ref_contacts", "wm_contact_feedback", "wm_window", "wm_batch",
                "horizon", "pi_batch", "action_noise", "exact_scan", "heightmap_resolution", "lazy_exact_heightmap",
                "contact_source", "term_source", "imagine_action_noise", "readout"):
        if key in cfg and key in agent_yaml:
            cfg_checks[key] = {"sidecar": cfg[key], "agent_yaml": agent_yaml[key], "equal": cfg[key] == agent_yaml[key]}
    md = wc.yaml.safe_load((wc.DATASET / "metadata.yaml").read_text())
    ds_names = [str(Path(e["motion_file"]).with_suffix("").name) for e in md["motion_files"]]
    denorm = ck.wm.denormalize_output
    out["identity"] = {
        "model_pt": str(wc.MODEL_PT), "model_sha256": sha(wc.MODEL_PT), "model_iter": int(mpt["iter"]),
        "model_has_planner": bool(mpt.get("has_planner", False)),
        "actor_shape_check": [list(mpt["model_state_dict"]["actor.0.weight"].shape), list(mpt["model_state_dict"]["actor.6.weight"].shape)],
        "sidecar": str(wc.STATE_PT), "sidecar_sha256": sha(wc.STATE_PT), "sidecar_iter": ck.iteration,
        "iter_match": int(mpt["iter"]) == ck.iteration == 30000,
        "motion_names_len": len(sc["motion_names"]), "motion_names_match_dataset_order": list(sc["motion_names"]) == ds_names,
        "cfg_key_checks": cfg_checks,
        "cfg_key_missing_in_agent": sorted(set(cfg.keys()) - set(agent_yaml.keys()))[:20],
        "denormalize_output": bool(denorm),
        "wm_scan": cfg.get("wm_scan"), "exact_scan": cfg.get("exact_scan"), "lazy_exact_heightmap": cfg.get("lazy_exact_heightmap"),
    }
    out["wm_load"] = ck.load_info
    out["xi_norm"] = {
        "xi_mean_shape": list(ck.xi_mean.shape), "xi_scale_shape": list(ck.xi_scale.shape),
        "xi_mean_finite": bool(torch.isfinite(ck.xi_mean).all()), "xi_scale_min": float(ck.xi_scale.min()),
        "xi_scale_finite": bool(torch.isfinite(ck.xi_scale).all()),
        "xi_mean_range": [float(ck.xi_mean.min()), float(ck.xi_mean.max())],
        "xi_scale_range": [float(ck.xi_scale.min()), float(ck.xi_scale.max())],
        "xi_mean_sha256": hashlib.sha256(ck.xi_mean.numpy().tobytes()).hexdigest(),
        "xi_scale_sha256": hashlib.sha256(ck.xi_scale.numpy().tobytes()).hexdigest(),
    }
    # ---- 2. states / FK table ----
    sa = wc.StateArrays(meta, cap)
    from instinct_mj.rl.acp.kinematics import ACPKinematics
    from instinct_mj.rl.acp.planner import TRACKED_LINKS
    xmls = [wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_10eaff2a5a01.xml",
            wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_5a5c355d245e.xml",
            wc.PROJECT / ".cache/instinct_mj/acp_g1_10eaff2a5a01.xml"]
    xml = next((p for p in xmls if p.is_file()), None)
    if xml is None:
        raise RuntimeError("cached ACP G1 MJCF not found")
    kin = ACPKinematics("cpu", meta["model"]["robot_joint_names"], list(TRACKED_LINKS), str(xml), num_primary=9)
    # manifest action mapping
    action_map = {
        "action_target_ids": meta["model"]["action_target_ids"],
        "action_names_equal_robot_names": meta["model"]["action_target_names"] == meta["model"]["robot_joint_names"],
        "action_target_ids_identity": meta["model"]["action_target_ids"] == list(range(23)),
    }
    # real FK vs captured meas_link_pos for all active env states k=1..S
    max_fk = 0.0; n_fk = 0; max_root_vs_pelvis = 0.0
    # reference bundle
    refs = {mid: wc.RefMotion(mid, meta["model"]["robot_joint_names"], kin) for mid in wc.MOTION_IDS}
    max_refpos = 0.0; max_refR = 0.0; n_ref = 0; flag_total = 0; flag_match = 0
    ref_init_diffs = {k: 0.0 for k in ("p", "R", "v", "w", "q", "qd", "link_pos")}
    for e in range(sa.N):
        S = int(sa.S[e]); mid = int(sa.env_clip[e])
        for chunk0 in range(0, S, 256):
            ks = torch.arange(chunk0 + 1, min(S, chunk0 + 256) + 1)
            S_t = sa.state_index(torch.full((len(ks),), e), ks)
            fk = kin.forward_all(*S_t)
            d = (fk[0][:, :9] - sa.meas_link_pos[e, ks]).abs().max().item()
            max_fk = max(max_fk, d); n_fk += int(d >= 0)
            max_root_vs_pelvis = max(max_root_vs_pelvis, (fk[0][:, 2] - S_t[0]).abs().max().item())
            local = sa.local_frame[e, ks]; origin = sa.origin[e, ks]
            r = refs[mid].gather(local, origin)
            max_refpos = max(max_refpos, (r["contact_links_pos_w"] - sa.ref_link_pos[e, ks]).abs().max().item())
            n_ref += len(ks)
            # ref flag via sidecar table at current sidecar frame
            fl = refs[mid].flag[sa.sidecar_frame[e, ks]]
            flag_match += int((fl == sa.ref_flag[e, ks]).sum()); flag_total += int(fl.numel())
        # initial ref fields
        l0 = int(sa.local_frame[e, 0]); o0 = sa.origin[e, 0]
        r0 = refs[mid].gather(torch.tensor([l0]), o0.unsqueeze(0))
        ref_init_diffs["p"] = max(ref_init_diffs["p"], float((r0["base_pos_w"][0] - cap["init_ref_p"][e]).abs().max()))
        ref_init_diffs["R"] = max(ref_init_diffs["R"], float((r0["base_R"][0] - cap["init_ref_R"][e].reshape(3, 3)).abs().max()))
        ref_init_diffs["v"] = max(ref_init_diffs["v"], float((r0["link_v"][0, 2] - cap["init_ref_v"][e]).abs().max()))
        ref_init_diffs["w"] = max(ref_init_diffs["w"], float((r0["link_w"][0, 2] - cap["init_ref_w"][e]).abs().max()))
        ref_init_diffs["q"] = max(ref_init_diffs["q"], float((r0["q"][0] - cap["init_ref_q"][e]).abs().max()))
        ref_init_diffs["qd"] = max(ref_init_diffs["qd"], float((r0["qd"][0] - cap["init_ref_qd"][e]).abs().max()))
        ref_init_diffs["link_pos"] = max(ref_init_diffs["link_pos"], float((r0["contact_links_pos_w"][0] - cap["init_ref_link_pos"][e]).abs().max()))
    out["fk_and_reference"] = {
        "xml_path": str(xml), "xml_sha256": sha(xml),
        "fk_vs_capture_meas_link_pos_max_abs": max_fk, "n_states_checked": int(sa.S.sum()),
        "pelvis_fk_minus_root_p_max_abs": max_root_vs_pelvis,
        "ref_link_pos_max_abs": max_refpos, "n_ref_states_checked": n_ref,
        "ref_flag_match_frac": flag_match / max(flag_total, 1), "n_flag_cells": flag_total,
        "init_ref_max_abs": ref_init_diffs,
        "action_input_alignment": action_map,
    }
    # scan validation against capture raw_tracker_height_scan (estimated pose reconstruction)
    from instinct_mj.rl.supermimic.rotations import quat_to_mat, mat_to_quat
    scan_by_env = wc.ScanByEnv(sa.env_clip)
    boxes = scan_by_env.boxes
    max_scan_diff = 0.0; n_scan = 0; worst = None
    err_list = []
    S_max = int(sa.S.max())
    for k in range(S_max):
        # active states at index k: envs where S > k
        es = torch.where(torch.as_tensor(sa.S) > k)[0]
        if len(es) == 0:
            continue
        # build history states s_k, s_{k-1},...,s_{k-5} clamped >=0
        hist_p, hist_q = [], []
        for j in range(6):
            kk = k - j
            if kk >= 0:
                hist_p.append(sa.p[es, kk]); hist_q.append(mat_to_quat(sa.R[es, kk].float()))
            else:
                # backfilled initial state s_0 (same as observation history reset backfill)
                hist_p.append(sa.p[es, 0]); hist_q.append(mat_to_quat(sa.R[es, 0].float()))
        hp = torch.stack(hist_p, 1).double(); hq = torch.stack(hist_q, 1).double()
        delay = sa.odo_delay[es].double(); drift = sa.odo_drift[es].double()
        lag = (delay / 0.02).clamp(0, 5.0)
        lower = lag.floor().long(); upper = (lower + 1).clamp(max=5); frac = (lag - lower).unsqueeze(-1)
        env = torch.arange(len(es))
        est = (1 - frac) * hp[env, lower] + frac * hp[env, upper] + drift
        q0, q1 = hq[env, lower], hq[env, upper]
        q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0, -q1, q1)
        q = (1 - frac) * q0 + frac * q1
        q = q / q.norm(dim=-1, keepdim=True)
        Re = quat_to_mat(q.float())
        sc = scan_by_env.scan_world(est.float(), Re, es, sa.origin[es, k])
        central = sc.view(-1, 11, 17)[:, 2:9, 4:13].reshape(len(es), 63)
        raw = torch.as_tensor(cap["raw_tracker_height_scan"][k, es.numpy()], dtype=torch.float32)
        d = (central - raw).abs().max(-1).values
        m = float(d.max()); n_scan += len(es)
        if m > max_scan_diff:
            max_scan_diff = m; worst = {"state_k": int(k), "env": int(es[d.argmax()]), "diff": m}
        err_list.append(d)
    all_err = torch.cat(err_list)
    out["scan_validation"] = {
        "method": "analytic box raycast at odometry-estimated pelvis pose reconstructed from true state history + captured odo drift/delay; compared with captured raw_tracker_height_scan (63 cells) for every active state",
        "n_env_states": n_scan, "max_abs_diff": max_scan_diff, "median_abs_diff": float(all_err.median()),
        "p99_abs_diff": float(all_err.quantile(0.99)), "worst": worst,
        "boxes_per_mid": {int(m): {"kept": boxes[m]["n_geoms_kept"], "yaml": boxes[m]["n_geoms_yaml"], "terrain_id": boxes[m]["terrain_id"]} for m in wc.MOTION_IDS},
    }
    # ---- 3. xi normalization stats & one-step WM input alignment ----
    es_list, t_list = [], []
    for e in range(sa.N):
        S = int(sa.S[e]); es_list.append(torch.full((S,), e, dtype=torch.long)); t_list.append(torch.arange(S))
    E = torch.cat(es_list); T = torch.cat(t_list)
    xi_n = ck.normalize_xi(sa.xi_full_pre[E, T])
    out["xi_n_pre"] = {
        "n_transitions": int(len(E)), "min": float(xi_n.min()), "max": float(xi_n.max()),
        "frac_abs_le_1": float((xi_n.abs() <= 1.0).float().mean()),
        "frac_abs_gt_1_001": float((xi_n.abs() > 1.001).float().mean()),
        "mean_abs": float(xi_n.abs().mean()),
    }
    # gather transitions
    S0 = sa.state_index(E, T)
    S1 = sa.state_index(E, T + 1)
    a = sa.a[E, T]; a_prev = sa.a_prev[E, T]
    env_orig = sa.origin[E, 0]
    # precompute scans at real S0 pelvis pose (FK) grouped
    fk0 = kin.forward_all(*S0)
    pel_p0 = fk0[0][:, 2]; pel_R0 = fk0[1][:, 2]
    scans0 = scan_by_env.scan_world(pel_p0, pel_R0, E, env_orig)
    B = len(E)
    # WM inputs build; verify normalizer equality
    from instinct_mj.rl.supermimic.mdp import invariant_features
    ctx0 = torch.cat((fk0[0][:, 2, 2:3], scans0, a_prev), -1)
    x_in = torch.cat((invariant_features(S0), a, xi_n, ctx0), -1)
    norm_mod = ck.wm.in_norm(x_in)
    std = ck.wm.in_norm.std()
    norm_man = (x_in - ck.wm.in_norm.mean) / std
    norm_man = torch.where(ck.wm.in_norm.passthrough, x_in, norm_man)
    norm_eq_max = float((norm_mod - norm_man).abs().max())
    # one-step predictions in chunks
    pred_parts = {k: [] for k in ("p", "R", "v", "w", "q", "qd")}
    logit_parts = []
    for s in range(0, B, 1024):
        sl = slice(s, min(B, s + 1024))
        Sn, lg = ck.step(tuple(x[sl] for x in S0), a[sl], xi_n[sl], ctx0[sl])
        for i, k in enumerate(("p", "R", "v", "w", "q", "qd")):
            pred_parts[k].append(Sn[i])
        logit_parts.append(lg)
    P = {k: torch.cat(v, 0) for k, v in pred_parts.items()}
    logits = torch.cat(logit_parts, 0)
    probs = torch.sigmoid(logits)

    def state_err(P, G):
        p_err = (P["p"] - G[0]).norm(dim=-1)
        R_rel = torch.einsum("bij,bik->bjk", G[1], P["R"])
        cos = ((R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]) - 1) / 2
        ang = torch.acos(cos.clamp(-1, 1))
        return {
            "p_3d_m": p_err, "p_xy_m": (P["p"] - G[0])[:, :2].norm(dim=-1), "p_z_m": (P["p"] - G[0])[:, 2].abs(),
            "R_angle_rad": ang,
            "v_rmse": ((P["v"] - G[2]) ** 2).sum(-1).sqrt(), "w_rmse": ((P["w"] - G[3]) ** 2).sum(-1).sqrt(),
            "q_max": (P["q"] - G[4]).abs().max(-1).values, "qd_max": (P["qd"] - G[5]).abs().max(-1).values,
        }

    err_pred = state_err(P, S1)
    # identity baseline = persistence S0 vs S1
    names6 = ("p", "R", "v", "w", "q", "qd")
    P_id = {k: S0[i] for i, k in enumerate(names6)}
    err_id = state_err(P_id, S1)
    y_meas = sa.meas_flag[E, T + 1].float()
    y_ref = sa.ref_flag[E, T + 1].float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y_meas)
    acc = ((probs >= 0.5).float() == y_meas).float().mean()
    # FK positions of predicted vs real next state
    fk1_real = kin.forward_all(*S1)
    P_t = tuple(P[k] for k in names6)
    fk1_pred = kin.forward_all(*P_t)
    feet_idx = [3, 4]
    fk_link_err = (fk1_pred[0] - fk1_real[0]).norm(dim=-1)  # [B,9]
    # controls: shuffled actions (across batch), shuffled scans
    perm = torch.randperm(B, generator=torch.Generator().manual_seed(0))
    ctx_shuf_scan = ctx0.clone(); ctx_shuf_scan[:, 1:188] = ctx0[perm, 1:188]
    Ss, _ = ck.step(S0, a, xi_n, ctx_shuf_scan)
    err_shuf_scan = state_err({k: Ss[i] for i, k in enumerate(names6)}, S1)
    Sa, _ = ck.step(S0, a[perm], xi_n, ctx0)
    err_shuf_act = state_err({k: Sa[i] for i, k in enumerate(names6)}, S1)

    def summ(v):
        return {"mean": float(v.mean()), "median": float(v.median()), "p90": float(v.quantile(0.9)), "max": float(v.max())}
    out["one_step_alignment"] = {
        "n_transitions": int(B), "norm_module_vs_manual_max_abs": norm_eq_max,
        "input_x_abs_max": float(x_in.abs().max()), "xi_ctx_passthrough_check": float((norm_mod[:, 81:191] - x_in[:, 81:191]).abs().max()),
        "pred_p_3d_m": summ(err_pred["p_3d_m"]), "pred_R_angle_rad": summ(err_pred["R_angle_rad"]),
        "pred_foot_pos_err_m": summ(fk_link_err[:, feet_idx].reshape(-1)), "pred_contact_links_mean_err_m": float(fk_link_err.mean()),
        "persistence_p_3d_m": summ(err_id["p_3d_m"]), "persistence_R_angle_rad": summ(err_id["R_angle_rad"]),
        "shuffled_scan_p_3d_m": summ(err_shuf_scan["p_3d_m"]), "shuffled_scan_R_angle_rad": summ(err_shuf_scan["R_angle_rad"]),
        "shuffled_action_p_3d_m": summ(err_shuf_act["p_3d_m"]), "shuffled_action_R_angle_rad": summ(err_shuf_act["R_angle_rad"]),
        "contact_logits_vs_measured": {
            "bce": float(bce), "accuracy_0.5": float(acc), "positive_frac": float(y_meas.mean()),
            "prob_mean": float(probs.mean()), "prob_abs_err_mean": float((probs - y_meas).abs().mean()),
            "bce_vs_ref_flag": float(torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y_ref)),
        },
        "q_worst": summ(err_pred["q_max"]), "qd_worst": summ(err_pred["qd_max"]),
    }
    out["elapsed_s"] = time.time() - t0
    out["ok"] = bool(out["identity"]["iter_match"] and out["identity"]["motion_names_match_dataset_order"]
                     and out["fk_and_reference"]["fk_vs_capture_meas_link_pos_max_abs"] < 1e-4
                     and out["fk_and_reference"]["ref_flag_match_frac"] == 1.0
                     and out["fk_and_reference"]["ref_link_pos_max_abs"] < 1e-3
                     and out["scan_validation"]["max_abs_diff"] < 1e-4
                     and out["one_step_alignment"]["norm_module_vs_manual_max_abs"] == 0.0)
    wc.save_json(EVID / "setup_verification.json", out)
    print(json.dumps({k: out[k] for k in ("identity", "wm_load", "xi_norm", "fk_and_reference", "scan_validation", "xi_n_pre", "one_step_alignment", "ok")}, ensure_ascii=False, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
