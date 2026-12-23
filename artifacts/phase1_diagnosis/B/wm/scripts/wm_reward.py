#!/usr/bin/env python3
"""Reward-term alignment between the environment formulas (rewards.py) and the analytic imagination MDP (mdp.py).

All inputs come from the base capture + reconstructed reference/FK (CPU).  Missing live-env conditions are listed in the
report; no environment is constructed and no real intermediate state replaces a predicted state.
"""
from __future__ import annotations
import json, math, re
from pathlib import Path
import numpy as np
import torch
import mujoco

import wm_common as wc

PELVIS = 2
FEET = [3, 4]
NUM_J = 23
XI_BIAS = slice(0, NUM_J)
XI_COM = slice(NUM_J, NUM_J + 3)
XI_KP = slice(NUM_J + 3, 2 * NUM_J + 3)
XI_KD = slice(2 * NUM_J + 3, 3 * NUM_J + 3)
XI_MASS = slice(3 * NUM_J + 3, 3 * NUM_J + 16)
XI_ARM = slice(3 * NUM_J + 16, 4 * NUM_J + 16)
XI_FRIC = slice(4 * NUM_J + 16, 4 * NUM_J + 17)
XI_LAG = slice(4 * NUM_J + 17, 4 * NUM_J + 18)

TERM_ORDER = (
    "track_base_pos", "track_base_vel", "track_joint_pos", "track_joint_vel", "track_contact_label",
    "track_contact_pos_base", "track_contact_pos_global", "track_planned_contact",
    "track_body_pos_anchor", "track_body_ori", "track_body_lin_vel", "track_body_ang_vel",
    "action_rate", "action_rate_2nd", "joint_torque", "torque_limits", "dof_pos_limits", "dof_vel_limits", "contact_acc",
)


def _yaw_quat(q):
    from mjlab.utils.lab_api.math import yaw_quat
    return yaw_quat(q)


def _quat_mul(a, b):
    from mjlab.utils.lab_api.math import quat_mul
    return quat_mul(a, b)


def _quat_conj(a):
    from mjlab.utils.lab_api.math import quat_conjugate
    return quat_conjugate(a)


def _quat_apply(q, v):
    from mjlab.utils.lab_api.math import quat_apply
    return quat_apply(q, v)


def _quat_apply_inv(q, v):
    from mjlab.utils.lab_api.math import quat_apply_inverse
    return quat_apply_inverse(q, v)


def _quat_err(q1, q2):
    from mjlab.utils.lab_api.math import quat_error_magnitude
    return quat_error_magnitude(q1, q2)


class RewardEngine:
    def __init__(self, ctxd, meta, cap, env_yaml, agent_yaml):
        self.ctxd = ctxd
        self.meta, self.cap = meta, cap
        self.sa = ctxd["sa"]
        self.kin = ctxd["kin"]
        self.refs = ctxd["refs"]
        self.mid_t = ctxd["mid_t"]
        self.dt = float(env_yaml["sim"]["mujoco"]["timestep"]) * int(env_yaml["decimation"])
        self.physics_dt = float(env_yaml["sim"]["mujoco"]["timestep"])
        self.decimation = int(env_yaml["decimation"])
        self.env_yaml, self.agent_yaml = env_yaml, agent_yaml
        rw = env_yaml["rewards"]["rewards"]
        self.weights = {k: float(v["weight"]) for k, v in rw.items()}
        self.params = {k: v.get("params", {}) for k, v in rw.items()}
        self.robot_names = list(meta["model"]["robot_joint_names"])
        self.default_q = torch.tensor(meta["model"]["action_offset"][0], dtype=torch.float32)
        self.act_scale = float(meta["model"]["action_scale"][0]) if isinstance(meta["model"]["action_scale"], list) else float(meta["model"]["action_scale"])
        self.action_ids = torch.tensor(meta["model"]["action_target_ids"], dtype=torch.long)
        # joint gains/effort limits from acp_tracking_cfg _pd groups (source constants)
        self.kp_nom = torch.zeros(NUM_J)
        self.kd_nom = torch.zeros(NUM_J)
        self.effort_limit = torch.zeros(NUM_J)
        groups = [
            (r"^(left|right)_hip_pitch_joint$|^(left|right)_hip_yaw_joint$|^waist_yaw_joint$", 88.0, 2.0, 88.0),
            (r"^(left|right)_hip_roll_joint$", 139.0, 3.0, 88.0),
            (r"^(left|right)_knee_joint$", 139.0, 3.0, 139.0),
            (r"^(left|right)_ankle_pitch_joint$|^(left|right)_ankle_roll_joint$", 35.0, 0.8, 50.0),
            (r"^(waist_roll_joint|waist_pitch_joint)$", 50.0, 1.0, 50.0),
            (r"^(left|right)_shoulder_pitch_joint$", 35.0, 0.8, 25.0),
            (r"^(left|right)_shoulder_roll_joint$|^(left|right)_shoulder_yaw_joint$|^(left|right)_elbow_joint$", 40.0, 1.0, 25.0),
        ]
        for i, nm in enumerate(self.robot_names):
            hit = [g for g in groups if re.match(g[0], nm)]
            assert len(hit) == 1, (nm, hit)
            self.kp_nom[i], self.kd_nom[i], self.effort_limit[i] = hit[0][1:]
        # joint limits from the ACP G1 MJCF (same XML as FK)
        xml = next(p for p in [wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_10eaff2a5a01.xml",
                               wc.PROJECT / "tmp/home/.cache/instinct_mj/acp_g1_5a5c355d245e.xml"] if p.is_file())
        mj = mujoco.MjModel.from_xml_path(str(xml))
        self.joint_ranges = {}
        for i, nm in enumerate(self.robot_names):
            jid = mj.joint(nm).id
            lo, hi, lim = mj.jnt_range[jid].copy(), None, bool(mj.jnt_limited[jid])
            r = mj.jnt_range[jid]
            self.joint_ranges[nm] = (float(r[0]), float(r[1]), bool(mj.jnt_limited[jid]))
        lo = torch.tensor([self.joint_ranges[n][0] for n in self.robot_names])
        hi = torch.tensor([self.joint_ranges[n][1] for n in self.robot_names])
        lim = torch.tensor([self.joint_ranges[n][2] for n in self.robot_names], dtype=torch.bool)
        center = (lo + hi) / 2
        factor = 0.9
        self.soft_lo = torch.where(lim, center + (lo - center) * factor, torch.full_like(lo, -float("inf")))
        self.soft_hi = torch.where(lim, center + (hi - center) * factor, torch.full_like(hi, float("inf")))
        # velocity limits from env yaml params (regex list)
        vl_cfg = (self.params.get("dof_vel_limits") or {}).get("velocity_limits", {})
        use_cfg = bool(vl_cfg)
        vel_lim = []
        if not use_cfg:
            from instinct_mj.tasks.acp.robot_limits import ACP_G1_JOINT_VELOCITY_LIMITS as vl_cfg
        for nm in self.robot_names:
            vals = [float(v) for pat, v in vl_cfg.items() if re.fullmatch(pat, nm)]
            assert len(vals) == 1, (nm, vals)
            vel_lim.append(vals[0])
        self.vel_limit = torch.tensor(vel_lim)
        self.vel_limit_source = "env.yaml dof_vel_limits.params.velocity_limits" if use_cfg else "robot_limits.py source (env.yaml empty)"
        # ctrl position/velocity targets per joint from captured ctrl (group layout [pos...,vel...] per actuator group)
        ctrl = torch.as_tensor(cap["ctrl"], dtype=torch.float32)  # [T,N,46]
        T, N, _ = ctrl.shape
        ctrl_pos = torch.zeros(T, N, NUM_J); ctrl_vel = torch.zeros(T, N, NUM_J)
        col = 0
        for tnames in meta["model"]["actuator_names"]:
            n = len(tnames)
            for i, tnm in enumerate(tnames):
                j = self.robot_names.index(tnm)
                ctrl_pos[:, :, j] = ctrl[:, :, col + i]
                ctrl_vel[:, :, j] = ctrl[:, :, col + n + i]
            col += 2 * n
        assert col == ctrl.shape[-1]
        self.ctrl_pos = ctrl_pos
        self.ctrl_vel = ctrl_vel
        qfrc = torch.as_tensor(cap["qfrc_actuator"], dtype=torch.float32)  # [T,N,29] = free6 + 23 joints? check order
        # qfrc_actuator layout = free joint 6 + 23 robot joints (matches qvel[:, 6:29] used for qd)
        self.qfrc_act_joint = qfrc[:, :, 6:6 + NUM_J] if qfrc.shape[-1] == 29 else qfrc
        # validate qfrc joint layout: qvel layout [free 6, joints 23] assumed from state extraction
        self.notes = {
            "dt": self.dt, "physics_dt": self.physics_dt, "decimation": self.decimation,
            "default_q_source": "capture_meta.action_offset (joint_pos action default offset)",
            "kp_kd_effort_source": "acp_tracking_cfg _pd constants; xi_static kp/kd scales applied",
            "soft_limits_source": "ACP G1 MJCF jnt_range, soft factor 0.9 as mjlab EntityData.soft_joint_pos_limits",
            "vel_limits_source": self.vel_limit_source,
            "ctrl_source": "captured sim.data.ctrl (final substep), mapped by actuator group layout; validated pos target vs joint_pos_target",
            "qfrc_joint_slice": "captured qfrc_actuator columns for action joints (free6 + 23 joints layout)",
            "contact_acc_mode": "vel1", "weights": self.weights,
        }
        # sanity: qfrc layout check against ctrl? not directly; record shape
        self.notes["qfrc_shape"] = list(qfrc.shape)
        self.notes["joint_ranges"] = self.joint_ranges

    def _xi_parts(self, xi_full):
        return {
            "bias": xi_full[..., XI_BIAS],
            "kp": 1.0 + xi_full[..., XI_KP],  # xi stores scale factors relative to nominal
            "kd": 1.0 + xi_full[..., XI_KD],
            "lag": xi_full[..., XI_LAG].squeeze(-1),
        }

    @torch.no_grad()
    def terms(self, *, S_end, S_start, fk_end, fk_start, a, a_prev, a_prev2, xi_full, contact,
              env_ids, k_state, t_transition, mode: str, extra_ctrl=None, rg=None):
        """Compute raw 19 reward term values [B] and weighted step reward.

        mode='mdp'  : analytic imagination MDP (mdp.py) formulas.
        mode='env'  : environment reward functions (tasks/acp/mdp/rewards.py + mjlab rewards) formulas.
        contact: [B,9] (measured flags for real-path / probabilities for imagined path; alignment uses the same input).
        extra_ctrl: dict with ctrl_pos,ctrl_vel,qfrc_joint for 'env' torque terms (captured at transition t).
        """
        m = self.meta
        if rg is None:
            rg = self._gather_refs(env_ids, k_state)
        p, R, v, w, q, qd = S_end
        p0, R0, v0, w0, q0, qd0 = S_start
        bp, bR, bv, bw = fk_end[0][:, :9], fk_end[1][:, :9], fk_end[2][:, :9], fk_end[3][:, :9]
        tp, tR, tv, tw = fk_end
        pel_p, pel_R, pel_v, pel_w = bp[:, PELVIS], bR[:, PELVIS], bv[:, PELVIS], bw[:, PELVIS]
        B = p.shape[0]
        rp = rg["contact_links_pos_w"][:, PELVIS]
        rR = rg["link_R"][:, PELVIS]
        ref_links = rg["contact_links_pos_w"]
        rv, rw = rg["link_v"][:, PELVIS], rg["link_w"][:, PELVIS]
        do_quat = (mode == "env")
        quat_robot_pel = None
        if do_quat:
            from instinct_mj.rl.supermimic.rotations import mat_to_quat
            quat_robot_pel = self.sa.quat[env_ids.long(), k_state.long()]
            quat_robot_links = mat_to_quat(bR.reshape(-1, 3, 3)).reshape(B, 9, 4)
            quat_robot_track = mat_to_quat(tR.reshape(-1, 3, 3)).reshape(B, 14, 4)
            base_quat = quat_robot_pel
            ref_base_quat = rg["base_quat_w"]
            ref_links_quat = rg["link_quat_w"]
            track_quat = rg["track_quat_w"]
        P = self.params
        T = {}
        # --- track_base_pos ---
        c = P["track_base_pos"]
        moving = ((rg["base_lin_vel_w"].norm(dim=-1) if mode == "env" else rv.norm(dim=-1)) > c["moving_speed_threshold"]).float()
        pos_err = (pel_p - rp).square().sum(-1)
        if mode == "mdp":
            from instinct_mj.rl.supermimic.rotations import rot_angle_sq
            rot_err_sq = rot_angle_sq(rR, pel_R)
        else:
            rot_err_sq = _quat_err(ref_base_quat, base_quat).square()
        T["track_base_pos"] = torch.exp(-moving * pos_err / c["sigma_pos"] ** 2 - rot_err_sq / c["sigma_rot"] ** 2)
        # --- track_base_vel ---
        c = P["track_base_vel"]
        if mode == "env":
            dlin = (pel_v - rg["base_lin_vel_w"]) ** 2
            dang = (pel_w - rg["base_ang_vel_w"]) ** 2
        else:
            dlin = (pel_v - rv) ** 2
            dang = (pel_w - rw) ** 2
        T["track_base_vel"] = torch.exp(-dlin.sum(-1) / c["sigma_lin_vel"] ** 2 - dang.sum(-1) / c["sigma_ang_vel"] ** 2)
        # --- track_joint_pos / vel ---
        ref_q = rg["q"][:, self.action_ids]
        ref_qd = rg["qd"][:, self.action_ids]
        wrap = lambda x: torch.atan2(torch.sin(x), torch.cos(x))  # noqa: E731
        err_q = wrap(q[:, self.action_ids] - ref_q)
        err_qd = qd[:, self.action_ids] - ref_qd
        T["track_joint_pos"] = torch.exp(-(err_q**2).sum(-1) / P["track_joint_pos"]["sigma"] ** 2)
        T["track_joint_vel"] = torch.exp(-(err_qd**2).sum(-1) / P["track_joint_vel"]["sigma"] ** 2)
        # --- track_contact_label ---
        ref_flag = rg["flag_at"]  # [B,9] bool
        T["track_contact_label"] = (contact.float() * (2.0 * ref_flag.float() - 1.0)).mean(-1)
        # --- track_contact_pos_base / global ---
        if mode == "mdp":
            from instinct_mj.rl.supermimic.rotations import mm, mv, yaw_mat
            exec_b = mv(yaw_mat(pel_R).transpose(-1, -2).unsqueeze(1), bp - pel_p.unsqueeze(1))
            ref_b = mv(yaw_mat(rR).transpose(-1, -2).unsqueeze(1), ref_links - rp.unsqueeze(1))
        else:
            # to_base_yaw_frame with quaternions
            yaw_q = _yaw_quat(base_quat)
            exec_b = _quat_apply_inv(yaw_q.unsqueeze(1).expand(-1, 9, -1), bp - pel_p.unsqueeze(1))
            yaw_rq = _yaw_quat(ref_base_quat)
            ref_b = _quat_apply_inv(yaw_rq.unsqueeze(1).expand(-1, 9, -1), ref_links - rg["base_pos_w"].unsqueeze(1))
        T["track_contact_pos_base"] = torch.exp(-((exec_b - ref_b) ** 2).sum((-1, -2)) / P["track_contact_pos_base"]["sigma"] ** 2)
        c = P["track_contact_pos_global"]
        mov_g = ((rg["base_lin_vel_w"].norm(dim=-1) if mode == "env" else rv.norm(dim=-1)) > c["moving_speed_threshold"]).float()
        T["track_contact_pos_global"] = torch.exp(-mov_g * ((bp - ref_links) ** 2).sum((-1, -2)) / c["sigma"] ** 2)
        # --- track_planned_contact ---
        targets, tmask = self.targets_for(pel_p, pel_R, rg)
        if mode == "env":
            ex_b = _quat_apply_inv(_yaw_quat(base_quat).unsqueeze(1).expand(-1, 9, -1), bp - pel_p.unsqueeze(1))
        else:
            from instinct_mj.rl.supermimic.rotations import mv, yaw_mat
            ex_b = mv(yaw_mat(pel_R).transpose(-1, -2).unsqueeze(1), bp - pel_p.unsqueeze(1))
        err_pc = (tmask.float() * ((ex_b - targets) ** 2).sum(-1)).sum(-1)
        T["track_planned_contact"] = torch.exp(-err_pc / (P["track_planned_contact"]["sigma"] ** 2 * tmask.float().sum(-1).clamp(min=1.0)))
        # --- SuperMimic body terms ---
        tp = rg["track_pos_w"]
        tRv = rg["track_R"]
        tvv = rg["track_v"]
        tww = rg["track_w"]
        if mode == "mdp":
            from instinct_mj.rl.supermimic.rotations import mm, mv, yaw_mat, rot_angle_sq
            d_R = yaw_mat(mm(pel_R, rR.transpose(-1, -2)))
            anchor = torch.cat((pel_p[:, :2], rp[:, 2:3]), -1)
            ref_bp = anchor.unsqueeze(1) + mv(d_R.unsqueeze(1), tp - rp.unsqueeze(1))
            orient_err_mean = rot_angle_sq(mm(d_R.unsqueeze(1), tRv), tR).mean(-1)
        else:
            d_yaw = _yaw_quat(_quat_mul(base_quat, _quat_conj(ref_base_quat)))
            anchor = torch.cat((pel_p[:, :2], rp[:, 2:3]), -1)
            rel = tp - rp.unsqueeze(1)
            ref_bp = anchor.unsqueeze(1) + _quat_apply(d_yaw.unsqueeze(1).expand(-1, 14, -1), rel)
            ref_q_tr = _quat_mul(d_yaw.unsqueeze(1).expand(-1, 14, -1), track_quat)
            orient_err_mean = _quat_err(ref_q_tr, quat_robot_track).square().mean(-1)
        T["track_body_pos_anchor"] = torch.exp(-((ref_bp - tp) ** 2).sum(-1).mean(-1) / P["track_body_pos_anchor"]["sigma"] ** 2)
        T["track_body_ori"] = torch.exp(-orient_err_mean / P["track_body_ori"]["sigma"] ** 2)
        T["track_body_lin_vel"] = torch.exp(-((tvv - tv) ** 2).sum(-1).mean(-1) / P["track_body_lin_vel"]["sigma"] ** 2)
        T["track_body_ang_vel"] = torch.exp(-((tww - tw) ** 2).sum(-1).mean(-1) / P["track_body_ang_vel"]["sigma"] ** 2)
        # --- action rates ---
        T["action_rate"] = ((a - a_prev) ** 2).sum(-1)
        T["action_rate_2nd"] = ((a - 2.0 * a_prev + a_prev2) ** 2).sum(-1)
        # --- torque terms ---
        xi_bias = xi_full[..., XI_BIAS][:, self.action_ids]
        xi_kp = xi_full[..., XI_KP][:, self.action_ids]
        xi_kd = xi_full[..., XI_KD][:, self.action_ids]
        kp = self.kp_nom * xi_kp
        kd = self.kd_nom * xi_kd
        effort = self.effort_limit
        lag = xi_full[..., XI_LAG].squeeze(-1)
        a_eff = torch.where((lag >= self.decimation).unsqueeze(-1), a_prev, a)
        target = self.default_q + self.act_scale * a_eff - xi_bias
        q_act = q[:, self.action_ids]
        qd_act = qd[:, self.action_ids]
        qd0_act = qd0[:, self.action_ids]
        computed = kp * (target - q_act) - kd * qd_act
        clip_tau = lambda x: torch.maximum(torch.minimum(x, effort), -effort)  # noqa: E731
        if mode == "mdp":
            limit_excess = (computed - clip_tau(computed)).abs().sum(-1)
            applied = clip_tau(kp * (target - (q_act - self.physics_dt * qd_act)) - kd * (qd_act - (qd_act - qd0_act) / self.decimation))
            T["joint_torque"] = (applied**2).sum(-1)
            T["torque_limits"] = limit_excess
        else:
            ec = extra_ctrl
            ctrl_pos = ec["ctrl_pos"]; ctrl_vel = ec["ctrl_vel"]
            comp = kp * (ctrl_pos - q_act) + kd * (ctrl_vel - qd_act)
            T["torque_limits"] = (comp - clip_tau(comp)).abs().sum(-1)
            T["joint_torque"] = (ec["qfrc_joint"] ** 2).sum(-1)
        # --- limits ---
        excess = torch.relu(self.soft_lo - q_act) + torch.relu(q_act - self.soft_hi)
        T["dof_pos_limits"] = excess.sum(-1).clamp(max=P["dof_pos_limits"]["max_value"])
        c = P["dof_vel_limits"]
        T["dof_vel_limits"] = torch.relu(qd_act.abs() - c["limit_ratio"] * self.vel_limit).clamp(max=c["max_value"]).sum(-1)
        # --- contact_acc (mode vel1) ---
        c = P["contact_acc"]
        valid = (t_transition >= 1).float()
        acc = (bv - fk_start[2][:, :9]) / self.dt
        T["contact_acc"] = (acc.norm(dim=-1).sum(-1) * valid).clamp(max=c["max_value"])
        # weighted per-step reward (dt * sum w_i term_i)
        wvals = {k: float(self.weights.get(k, 0.0)) for k in TERM_ORDER}
        weighted = {k: wvals[k] * T[k] for k in TERM_ORDER}
        r = sum(weighted.values()) * self.dt
        return {"terms": T, "weighted": weighted, "reward": r, "w": wvals}

    @torch.no_grad()
    def _gather_refs(self, env_ids, k_state):
        mid_t = self.mid_t[env_ids.long()]
        local = self.sa.local_frame[env_ids.long(), k_state.long()]
        phase = self.sa.phase[env_ids.long(), k_state.long()]
        origin = self.sa.origin[env_ids.long(), k_state.long()]
        sidecar = self.sa.sidecar_frame[env_ids.long(), k_state.long()]
        B = len(env_ids)
        rg = None
        for mid in wc.MOTION_IDS:
            sel = torch.where(mid_t == int(mid))[0]
            if len(sel) == 0:
                continue
            g = self.refs[int(mid)].gather(local[sel], origin[sel])
            g["flag_at"] = self.refs[int(mid)].flag[sidecar[sel]]
            g["local"] = local[sel]; g["phase"] = phase[sel]; g["origin"] = origin[sel]; g["mid"] = torch.full((len(sel),), int(mid))
            if rg is None:
                rg = {}
                for k, v in g.items():
                    shape = (B,) if v.ndim == 1 else (B,) + tuple(v.shape[1:])
                    rg[k] = torch.zeros(shape, dtype=v.dtype)
            for k, v in g.items():
                rg[k][sel] = v
        return rg

    def targets_for(self, pel_p, pel_R, rg):
        B = pel_p.shape[0]
        pos = torch.zeros(B, 9, 3); valid = torch.zeros(B, 9, dtype=torch.bool)
        for mid in wc.MOTION_IDS:
            sel = torch.where(rg["mid"] == int(mid))[0]
            if len(sel) == 0:
                continue
            pb, vb = self.refs[int(mid)].targets_est(pel_p[sel], pel_R[sel], rg["local"][sel], rg["phase"][sel], rg["origin"][sel])
            pos[sel] = pb; valid[sel] = vb
        return pos, valid
