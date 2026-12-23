#!/usr/bin/env python3
"""Shared CPU-only helpers for the B/wm open-loop world-model diagnosis.

Reads the existing base capture (artifacts/phase1_diagnosis/B/arm_base) and the
H0 30000 checkpoint/sidecar read-only.  No environment is constructed, no
simulation is stepped, no weights are updated, and outputs stay in B/wm/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

PROJECT = Path("/root/gpufree-data/ACP")
WM_DIR = PROJECT / "artifacts/phase1_diagnosis/B/wm"
BASE_DIR = PROJECT / "artifacts/phase1_diagnosis/B/arm_base"
DATASET = PROJECT / "datasets/raw/unitree_g1_parkour_94201b8e"
CKPT_DIR = PROJECT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic"
MODEL_PT = CKPT_DIR / "model_30000.pt"
STATE_PT = CKPT_DIR / "acp_state_30000.pt"
MOTION_IDS = (67, 208, 418, 636, 829, 831)
CONTACT_BODIES_ORDER = ("left_knee_link", "right_knee_link", "pelvis", "left_ankle_roll_link", "right_ankle_roll_link",
                        "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link")

sys.path.insert(0, str(PROJECT / "InstinctMJ/src"))

# ---------------------------------------------------------------------------
# JSON / small helpers
# ---------------------------------------------------------------------------
def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def load_base():
    meta = json.loads((BASE_DIR / "capture_meta.json").read_text())
    z = np.load(BASE_DIR / "capture.npz", allow_pickle=False)
    cap = {k: z[k] for k in z.files}
    z.close()
    return meta, cap


def load_sidecar():
    ck = torch.load(STATE_PT, map_location="cpu", weights_only=False)
    return ck


# ---------------------------------------------------------------------------
# World model (source classes + ScanFloorRunningNorm reimplementation)
# ---------------------------------------------------------------------------
class ScanFloorNorm(nn.Module):
    """Exact reimplementation of instinct_mj.rl.acp.rays.ScanFloorRunningNorm (no warp import)."""

    def __init__(self, dim: int, scan_slice: slice, scan_floor: float = 0.05, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("floor", torch.zeros(dim))
        self.floor[scan_slice] = scan_floor
        self.register_buffer("passthrough", torch.zeros(dim, dtype=torch.bool), persistent=False)
        self.eps = eps

    def set_passthrough(self, channels: slice) -> None:
        self.passthrough[:] = False
        self.passthrough[channels] = True

    def std(self) -> torch.Tensor:
        return torch.sqrt(torch.maximum(self.var, self.floor**2) + self.eps**2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (x - self.mean) / self.std()
        return torch.where(self.passthrough, x, y)


def scan_slices(act_dim: int = 23, num_j=23, critic_scan_dim: int = 187, wm_extra: int = 0):
    """Runner.setup_training: wm_in (context dim passed to WorldModel) = 1+187+23+extra; total input = 58+23+110+wm_in."""
    wm_in = 1 + critic_scan_dim + act_dim + wm_extra
    total = 12 + 2 * num_j + num_j + (4 * num_j + 18) + wm_in
    xi0 = 12 + 3 * num_j
    xi_dim = 4 * num_j + 18
    scan_slice = slice(total - critic_scan_dim - act_dim - wm_extra, total - act_dim - wm_extra)
    pass_slice = slice(xi0, xi0 + xi_dim)
    return wm_in, total, scan_slice, pass_slice


class LoadedWM:
    def __init__(self, device: str = "cpu"):
        from instinct_mj.rl.supermimic.networks import WorldModel

        self.device = torch.device(device)
        self.ck = load_sidecar()
        ck = self.ck
        self.cfg = ck["cfg"]
        self.xi_mean = ck["xi_mean"].float().to(self.device)
        self.xi_scale = ck["xi_scale"].float().to(self.device)
        self.iteration = int(ck["iteration"])
        # constants of the Stage-1 tracker task
        self.act_dim = 23
        self.num_j = 23
        self.num_contact = 9
        self.critic_scan_dim = 187
        ctx_dim, self.wm_in, self.scan_slice, self.pass_slice = scan_slices()
        self.ctx_dim = ctx_dim
        self.wm = WorldModel(ctx_dim, self.num_contact, int(self.xi_mean.numel()), z_dim=0, num_joints=self.num_j, act=nn.GELU)
        # runner replaces the input normalizer AFTER building and BEFORE loading the sidecar
        self.wm.in_norm = ScanFloorNorm(self.wm.in_dim, self.scan_slice)
        self.wm.in_norm.set_passthrough(self.pass_slice)
        sd = ck["wm"]
        # strict state-dict load (proves architecture / buffers match the saved sidecar)
        self.wm.load_state_dict(sd, strict=True)
        self.wm.denormalize_output = False  # ACPRunner.setup_training
        self.wm.set_integrator("semi_implicit", dt=0.02, decimation=4)
        self.wm.eval()
        for p in self.wm.parameters():
            p.requires_grad_(False)
        self.load_info = {
            "wm_context_dim": self.ctx_dim,
            "wm_in_dim": self.wm.in_dim,
            "wm_out_dim": self.wm.wm_out + self.num_contact,
            "xi_dim": int(self.xi_mean.numel()),
            "scan_slice": [self.scan_slice.start, self.scan_slice.stop],
            "passthrough_slice": [self.pass_slice.start, self.pass_slice.stop],
            "in_norm_eps": self.wm.in_norm.eps,
            "in_norm_floor_scan_unique": torch.unique(self.wm.in_norm.floor[self.scan_slice]).tolist(),
            "in_norm_floor_other_max": float(self.wm.in_norm.floor[: self.scan_slice.start].abs().max()) if self.scan_slice.start > 0 else 0.0,
            "in_norm_count": float(ck["wm"]["in_norm.count"]),
            "integrator": self.wm.integrator,
            "dt": self.wm.dt,
            "substep_c": self.wm.substep_c,
            "denormalize_output": self.wm.denormalize_output,
            "strict_state_dict_load": True,
            "state_keys": list(ck["wm"].keys()),
            "out_norm_used": False,
        }

    def normalize_xi(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.xi_mean) / self.xi_scale

    @torch.no_grad()
    def step(self, S, a_joint: torch.Tensor, xi_n: torch.Tensor, ctx: torch.Tensor):
        """Exact WorldModel.step (returns S_next tuple, contact logits [B,9])."""
        S_next, logits, _ = self.wm.step(S, a_joint, xi_n, ctx, None)
        return S_next, logits

    def input_tensor(self, S, a_joint, xi_n, ctx):
        return self.wm.inputs(S, a_joint, xi_n, ctx)


# ---------------------------------------------------------------------------
# Reference motions (dataset npz + same velocity estimation as AMASS loader)
# ---------------------------------------------------------------------------
def _quat_to_mat_np(q):
    return q  # unused


class RefMotion:
    """Reconstructed reference motion data for one clip (motion-local positions, world velocities).

    Mirrors instinct_mj.motion_reference.motion_files.amass_motion._pack_retargetted_motion_sequence and
    MotionLib: link arrays are in TRACKED_LINKS order (14 bodies; first 9 are CONTACT_LINKS).
    """

    def __init__(self, mid: int, robot_joint_names: list[str], kin):
        from instinct_mj.motion_reference.utils import estimate_velocity, estimate_angular_velocity
        from instinct_mj.rl.supermimic.rotations import quat_to_mat, mat_to_quat
        from instinct_mj.rl.acp.planner import TRACKED_LINKS, CONTACT_BODIES

        md = yaml.safe_load((DATASET / "metadata.yaml").read_text())
        entry = md["motion_files"][mid]
        d = np.load(DATASET / entry["motion_file"])
        jn = [str(x) for x in d["joint_names"]]
        perm = [jn.index(n) for n in robot_joint_names]
        self.q = torch.as_tensor(np.asarray(d["joint_pos"], dtype=np.float32)[:, perm]).contiguous()
        self.base_pos_w = torch.as_tensor(np.asarray(d["base_pos_w"], dtype=np.float32)).contiguous()
        self.base_quat_w = torch.as_tensor(np.asarray(d["base_quat_w"], dtype=np.float32)).contiguous()
        self.fps = float(d["framerate"])
        self.frames = int(self.q.shape[0])
        dt = 1.0 / self.fps
        self.qd = estimate_velocity(self.q.unsqueeze(0), dt, "frontbackward").squeeze(0).contiguous()
        self.base_lin_vel_w = estimate_velocity(self.base_pos_w.unsqueeze(0), dt, "frontbackward").squeeze(0).contiguous()
        self.base_ang_vel_w = estimate_angular_velocity(self.base_quat_w.unsqueeze(0), dt, "frontbackward").squeeze(0).contiguous()
        Rroot = quat_to_mat(self.base_quat_w)
        self.base_R = Rroot.contiguous()
        zeros = torch.zeros_like(self.base_pos_w)
        fk = kin.forward_all(self.base_pos_w, Rroot, zeros, zeros, self.q, torch.zeros_like(self.q))
        self.link_pos = fk[0].contiguous()  # [F,14,3] motion-local
        self.link_R = fk[1].contiguous()
        self.link_quat = mat_to_quat(self.link_R.reshape(-1, 3, 3)).reshape(self.frames, -1, 4).contiguous()
        perm_f = lambda x: x.permute(1, 0, 2).contiguous()  # noqa: E731
        self.link_v = estimate_velocity(perm_f(self.link_pos), dt, "frontbackward").permute(1, 0, 2).contiguous()
        self.link_w = estimate_angular_velocity(perm_f(self.link_quat), dt, "frontbackward").permute(1, 0, 2).contiguous()
        # contact sidecar / next-onset tables (same rule as AcpReferenceContacts._build_tables)
        stem = os.path.splitext(entry["motion_file"])[0]
        cd = np.load(DATASET / (stem + ".contacts.npz"))
        flag = torch.as_tensor(cd["contact_flag"], dtype=torch.bool)
        pos = torch.as_tensor(cd["contact_pos_w"], dtype=torch.float32)
        self.flag = flag
        self.contact_pos = pos
        T = flag.shape[0]
        lookahead_s = 1.5
        hr = int(math.floor(lookahead_s * float(cd["framerate"]) + 1e-6))
        prev = torch.ones((1, 9), dtype=torch.bool)
        onset = flag & ~torch.cat((prev, flag[:-1]), 0)
        frames = torch.arange(T).unsqueeze(-1).expand(T, 9)
        big = T + hr + 2
        onset_idx = torch.where(onset, frames, torch.full_like(frames, big))
        after = torch.cat((onset_idx[1:], torch.full((1, 9), big, dtype=torch.long)), 0)
        next_onset = torch.flip(torch.cummin(torch.flip(after, [0]), dim=0).values, [0])
        valid = (next_onset < T) & (next_onset - frames <= hr)
        self.next_onset = next_onset
        self.next_valid = valid
        self.next_pos = torch.gather(pos, 0, next_onset.clamp(max=T - 1).unsqueeze(-1).expand(-1, -1, 3))
        self.next_fps = float(cd["framerate"])
        self.horizon = hr
        assert T == self.frames, (T, self.frames)
        assert list(map(str, cd["body_names"])) == [str(x) for x in CONTACT_BODIES]

    def sidecar_frame(self, local_frame: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        t = (local_frame.double() + phase.double()) / self.fps
        fr = torch.floor(t * self.next_fps + 1e-3).long()
        return fr.clamp(min=0, max=self.frames - 1)

    def gather(self, local: torch.Tensor, origin: torch.Tensor) -> dict:
        """Reference quantities at integer clip-local frames `local` (B,) and per-env world origin (B,3)."""
        local = local.long().to("cpu")
        o = origin.float().to("cpu")
        return {
            "base_pos_w": self.base_pos_w[local] + o,
            "base_R": self.base_R[local],
            "base_quat_w": self.base_quat_w[local],
            "base_lin_vel_w": self.base_lin_vel_w[local],
            "base_ang_vel_w": self.base_ang_vel_w[local],
            "q": self.q[local],
            "qd": self.qd[local],
            "link_pos_w": self.link_pos[local] + o[:, None, :],
            "link_R": self.link_R[local],
            "link_quat_w": self.link_quat[local],
            "link_v": self.link_v[local],
            "link_w": self.link_w[local],
            "track_pos_w": self.link_pos[local] + o[:, None, :],
            "track_R": self.link_R[local],
            "track_quat_w": self.link_quat[local],
            "track_v": self.link_v[local],
            "track_w": self.link_w[local],
            "contact_links_pos_w": (self.link_pos[local] + o[:, None, :])[:, :9],
            "contact_links_R": self.link_R[local][:, :9],
        }

    def targets_est(self, base_p, base_R, local, phase, origin):
        """mdp.targets equivalent: next onset world pos + origin rotated to pelvis yaw frame; valid & footprint."""
        fr = self.sidecar_frame(local, phase)
        pos_w = self.next_pos[fr] + origin[:, None, :].float()
        valid0 = self.next_valid[fr]
        yaw = torch.atan2(base_R[:, 1, 0], base_R[:, 0, 0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        d = pos_w - base_p.unsqueeze(1)
        x = c[:, None] * d[..., 0] + s[:, None] * d[..., 1]
        y = -s[:, None] * d[..., 0] + c[:, None] * d[..., 1]
        # mdp.targets uses mv(yaw_mat(R)^T, pos_w - base_p): yaw_mat(R) maps base→world; transpose maps world→base:
        # Rz(yaw)^T = [[c, s],[-s,c]] matches above.
        pos_b = torch.stack((x, y, d[..., 2]), -1)
        valid = valid0 & (pos_b[..., 0].abs() <= 0.8) & (pos_b[..., 1].abs() <= 0.5)
        return pos_b * valid.unsqueeze(-1), valid

    def flag_at(self, local, phase):
        return self.flag[self.sidecar_frame(local, phase)]


# ---------------------------------------------------------------------------
# Real-state arrays from the base capture
# ---------------------------------------------------------------------------
def clip_starts_from_capture(meta, cap):
    from instinct_mj.rl.acp.planner import CONTACT_LINKS  # noqa: F401
    env_clip = cap["env_clip_global"].astype(int)
    starts = {}
    for e in range(len(env_clip)):
        mid = int(env_clip[e])
        act = cap["active"][:, e].astype(bool)
        ts = np.where(act)[0]
        if len(ts) == 0:
            continue
        vals = (cap["f1"][ts, e] - cap["frame_local1"][ts, e]).astype(int)
        u = np.unique(vals)
        if len(u) != 1:
            raise RuntimeError(f"env {e} clip_start not unique: {u}")
        starts.setdefault(mid, int(u[0]))
        if starts[mid] != int(u[0]):
            raise RuntimeError(f"clip {mid} clip_start mismatch across envs")
    return starts


class StateArrays:
    """Padded real state arrays per env, state index k=0..S_e (k=0 initial, k>=1 post-step k-1)."""

    def __init__(self, meta, cap):
        from instinct_mj.rl.supermimic.rotations import quat_to_mat

        self.meta, self.cap = meta, cap
        self.N = int(cap["active"].shape[1])
        self.env_clip = cap["env_clip_global"].astype(int)
        n_act = cap["active"].sum(0).astype(int)
        # verify contiguous prefix
        for e in range(self.N):
            col = cap["active"][:, e].astype(bool)
            if not (col[: n_act[e]].all() and not col[n_act[e]:].any()):
                raise RuntimeError(f"active not contiguous for env {e}")
        self.S = n_act  # episode length in steps
        self.Kmax = int(self.S.max())
        self.starts = clip_starts_from_capture(meta, cap)
        dry = np.zeros((self.N, self.Kmax + 1), dtype=np.float32)
        self.p = torch.zeros(self.N, self.Kmax + 1, 3)
        self.R = torch.zeros(self.N, self.Kmax + 1, 3, 3)
        self.v = torch.zeros(self.N, self.Kmax + 1, 3)
        self.w = torch.zeros(self.N, self.Kmax + 1, 3)
        self.q = torch.zeros(self.N, self.Kmax + 1, 23)
        self.qd = torch.zeros(self.N, self.Kmax + 1, 23)
        self.quat = torch.zeros(self.N, self.Kmax + 1, 4)
        self.local_frame = torch.zeros(self.N, self.Kmax + 1, dtype=torch.long)
        self.phase = torch.zeros(self.N, self.Kmax + 1)
        self.origin = torch.zeros(self.N, self.Kmax + 1, 3)
        self.sidecar_frame = torch.zeros(self.N, self.Kmax + 1, dtype=torch.long)
        self.meas_flag = torch.zeros(self.N, self.Kmax + 1, 9)
        self.ref_flag = torch.zeros(self.N, self.Kmax + 1, 9, dtype=torch.bool)
        self.ref_link_pos = torch.zeros(self.N, self.Kmax + 1, 9, 3)
        self.meas_link_pos = torch.zeros(self.N, self.Kmax + 1, 9, 3)
        # k=0
        qpos0 = torch.as_tensor(cap["init_qpos"], dtype=torch.float32)
        qvel0 = torch.as_tensor(cap["init_qvel"], dtype=torch.float32)
        self._fill_state(0, qpos0, qvel0)
        self.quat[:, 0] = qpos0[:, 3:7]
        self.local_frame[:, 0] = torch.as_tensor(cap["init_frame"], dtype=torch.long) - torch.tensor([self.starts[int(m)] for m in self.env_clip])
        self.phase[:, 0] = torch.as_tensor(cap["init_phase"], dtype=torch.float32)
        self.origin[:, 0] = torch.as_tensor(cap["init_origin"], dtype=torch.float32)
        self.sidecar_frame[:, 0] = torch.as_tensor(cap["init_sidecar_frame"], dtype=torch.long)
        self.meas_flag[:, 0] = torch.as_tensor(cap["init_meas_flag"], dtype=torch.float32)
        self.ref_flag[:, 0] = torch.as_tensor(cap["init_ref_flag"], dtype=torch.bool)
        self.ref_link_pos[:, 0] = torch.as_tensor(cap["init_ref_link_pos"], dtype=torch.float32)
        self.meas_link_pos[:, 0] = torch.as_tensor(cap["init_meas_link_pos"], dtype=torch.float32)
        # k>=1
        for e in range(self.N):
            S = int(self.S[e])
            if S == 0:
                continue
            ts = np.arange(S)
            qpos = torch.as_tensor(cap["qpos"][ts, e], dtype=torch.float32)
            qvel = torch.as_tensor(cap["qvel"][ts, e], dtype=torch.float32)
            self._fill_state_slice(e, 1, qpos, qvel)
            self.quat[e, 1 : S + 1] = qpos[:, 3:7]
            self.local_frame[e, 1 : S + 1] = torch.as_tensor(cap["frame_local1"][ts, e], dtype=torch.long)
            self.phase[e, 1 : S + 1] = torch.as_tensor(cap["phase1"][ts, e], dtype=torch.float32)
            self.origin[e, 1 : S + 1] = torch.as_tensor(cap["origin1"][ts, e], dtype=torch.float32)
            self.sidecar_frame[e, 1 : S + 1] = torch.as_tensor(cap["sidecar_frame"][ts, e], dtype=torch.long)
            self.meas_flag[e, 1 : S + 1] = torch.as_tensor(cap["meas_flag"][ts, e], dtype=torch.float32)
            self.ref_flag[e, 1 : S + 1] = torch.as_tensor(cap["ref_flag"][ts, e], dtype=torch.bool)
            self.ref_link_pos[e, 1 : S + 1] = torch.as_tensor(cap["ref_link_pos"][ts, e], dtype=torch.float32)
            self.meas_link_pos[e, 1 : S + 1] = torch.as_tensor(cap["meas_link_pos"][ts, e], dtype=torch.float32)
        # actions / previous actions for transition k (k=0..Kmax-1), zero-padded
        self.a = torch.zeros(self.N, self.Kmax, 23)
        self.a_prev = torch.zeros(self.N, self.Kmax, 23)
        self.a_prev2 = torch.zeros(self.N, self.Kmax, 23)
        self.a_prev2_prev = torch.zeros(self.N, self.Kmax, 23)
        a_np = torch.as_tensor(np.transpose(cap["a_applied"], (1, 0, 2)), dtype=torch.float32)  # [N,T,23]
        self.a[:, : self.Kmax] = a_np[:, : self.Kmax]
        self.a_prev[:, 1:] = a_np[:, : self.Kmax - 1]
        self.a_prev2[:, 2:] = a_np[:, : self.Kmax - 2]
        self.a_prev2_prev[:, 3:] = a_np[:, : self.Kmax - 3]
        # xi (static + bias + per-transition pre-state lag), normalized by sidecar
        self.xi_static = torch.as_tensor(cap["xi_static"], dtype=torch.float32)  # [N,86]
        self.xi_bias = torch.as_tensor(cap["init_xi_dyn"][:, :23], dtype=torch.float32)
        self.xi_dyn_post = torch.as_tensor(np.transpose(cap["xi_dyn"], (1, 0, 2)), dtype=torch.float32)  # [N,T,24]
        self.xi_lag_pre = torch.zeros(self.N, self.Kmax, dtype=torch.float32)
        for e in range(self.N):
            S = int(self.S[e])
            if S > 1:
                self.xi_lag_pre[e, 1:S] = self.xi_dyn_post[e, : S - 1, 23]
        self.xi_full_pre = torch.cat(
            (self.xi_bias[:, None, :].expand(-1, self.Kmax, -1), self.xi_static[:, None, :].expand(-1, self.Kmax, -1), self.xi_lag_pre[..., None]),
            -1,
        )
        self.odo_drift = torch.as_tensor(cap["init_odo_drift"], dtype=torch.float32)
        self.odo_delay = torch.as_tensor(cap["init_odo_delay"], dtype=torch.float32)
        self.termination_terms = meta["contact"]["termination_terms"]
        self.final_done = torch.as_tensor(cap["dones"], dtype=torch.bool)  # [T,N]
        self.term_flags = torch.as_tensor(cap["term_flags"], dtype=torch.bool)  # [T,N,terms]
        self.reset_terminated = torch.as_tensor(cap["reset_terminated"], dtype=torch.bool)
        self.bad = torch.as_tensor(cap["bad"], dtype=torch.bool)

    @staticmethod
    def _state_from_qpos(qpos, qvel):
        from instinct_mj.rl.supermimic.rotations import quat_to_mat

        p = qpos[:, :3]
        R = quat_to_mat(qpos[:, 3:7])
        v = qvel[:, :3]
        w = torch.einsum("bij,bj->bi", R, qvel[:, 3:6])
        q = qpos[:, 7:30]
        qd = qvel[:, 6:29]
        return p, R, v, w, q, qd

    def _fill_state(self, k, qpos, qvel):
        p, R, v, w, q, qd = self._state_from_qpos(qpos, qvel)
        self.p[:, k], self.R[:, k], self.v[:, k], self.w[:, k], self.q[:, k], self.qd[:, k] = p, R, v, w, q, qd

    def _fill_state_slice(self, e, k0, qpos, qvel):
        p, R, v, w, q, qd = self._state_from_qpos(qpos, qvel)
        n = qpos.shape[0]
        self.p[e, k0 : k0 + n], self.R[e, k0 : k0 + n], self.v[e, k0 : k0 + n], self.w[e, k0 : k0 + n] = p, R, v, w
        self.q[e, k0 : k0 + n], self.qd[e, k0 : k0 + n] = q, qd

    def state_index(self, env_idx: torch.Tensor, k: torch.Tensor):
        """Gather state tuple S=(p,R,v,w,q,qd) at state index k for env_idx."""
        e = env_idx.long()
        k = k.long()
        return (self.p[e, k], self.R[e, k], self.v[e, k], self.w[e, k], self.q[e, k], self.qd[e, k])

    def env_origin(self, env_idx: torch.Tensor) -> torch.Tensor:
        return self.origin[env_idx.long(), 0]

    def final_terms(self, e: int):
        """Termination record of the first completion of env e (base: all finished)."""
        S = int(self.S[e])
        t = S - 1
        flags = {n: bool(self.term_flags[t, e, j]) for j, n in enumerate(self.termination_terms)}
        bad = bool(self.bad[t, e])
        failed = bool(self.reset_terminated[t, e]) or bad
        reached = (flags.get("dataset_exhausted", False) or flags.get("time_out", False)) and not failed
        return {"env_id": e, "episode_steps": S, "final_step_index": t,
                "term_flags": flags, "bad": bad, "failed": failed, "reached": reached,
                "causes": [n for n, v in flags.items() if v] + (["nonfinite"] if bad else [])}


# ---------------------------------------------------------------------------
# Terrain primitive boxes and exact downward ray scan (validated against capture)
# ---------------------------------------------------------------------------
_OFFSETS = None


def scanner_offsets(size=(1.6, 1.0), res=0.1):
    global _OFFSETS
    if _OFFSETS is None:
        sx, sy = size
        x = torch.arange(-sx / 2, sx / 2 + res * 0.5, res, dtype=torch.float64)
        y = torch.arange(-sy / 2, sy / 2 + res * 0.5, res, dtype=torch.float64)
        gx, gy = torch.meshgrid(x, y, indexing="xy")
        _OFFSETS = torch.stack((gx.flatten(), gy.flatten()), -1)
    return _OFFSETS


def build_terrain_boxes(mid: int):
    """Replicate MotionMatchedTerrainCfg primitive-geom placement (clipped boxes, tile local relative to origin)."""
    import mujoco

    md = yaml.safe_load((DATASET / "metadata.yaml").read_text())
    tid = md["motion_files"][mid]["terrain_id"]
    tt = [x for x in md["terrains"] if int(x["terrain_id"]) == int(tid)][0]
    ents = yaml.safe_load((DATASET / tt["terrain_geoms"]).read_text())
    half_tile = np.array([14.5, 9.0])  # TILE_SIZE / 2
    pos_l, rot_l, size_l, kinds = [], [], [], []
    for i, e in enumerate(ents):
        kind = e["type"]
        if kind not in ("box", "cylinder", "capsule"):
            raise ValueError(f"unexpected primitive {kind}")
        pos = np.asarray(e["pos"], dtype=np.float64)
        quat = np.asarray(e.get("quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        size = np.asarray(e["size"], dtype=np.float64)
        quat = quat / np.linalg.norm(quat)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        if kind == "box":
            ext = np.abs(R) @ size
        elif kind == "cylinder":
            ext = np.abs(R[:, 2]) * size[1] + size[0] * np.sqrt(np.clip(1 - R[:, 2] ** 2, 0, 1))
        else:
            ext = np.abs(R[:, 2]) * size[1] + size[0]
        lo, hi = pos[:2] - ext[:2], pos[:2] + ext[:2]
        if np.any(hi <= -half_tile) or np.any(lo >= half_tile):
            continue
        if kind == "box" and np.allclose(R, np.eye(3), atol=1e-6):
            lo, hi = np.maximum(lo, -half_tile), np.minimum(hi, half_tile)
            pos[:2], size[:2] = (lo + hi) / 2, (hi - lo) / 2
        elif np.any(lo < -half_tile - 0.02) or np.any(hi > half_tile + 0.02):
            raise ValueError(f"primitive {i} outside tile")
        pos_l.append(pos)
        rot_l.append(R)
        size_l.append(size)
        kinds.append(kind)
    # all six selected terrains are boxes; keep explicit check for unexpected shapes in the analytic scan
    if any(k != "box" for k in kinds):
        raise NotImplementedError("analytic scan implemented for box terrains only")
    return {
        "mid": mid,
        "terrain_id": int(tid),
        "n_geoms_yaml": len(ents),
        "n_geoms_kept": len(pos_l),
        "kinds": kinds,
        "pos": torch.tensor(np.array(pos_l), dtype=torch.float64),
        "rot": torch.tensor(np.array(rot_l), dtype=torch.float64),
        "size": torch.tensor(np.array(size_l), dtype=torch.float64),
    }


def ray_scan(p: torch.Tensor, R: torch.Tensor, origin: torch.Tensor, boxes: dict, ray_offset=5.0, max_distance=10.0, scan_offset=0.5):
    """Exact-height-scanner equivalent (boxes only): returns [B,187] scan = clamp(p_z - ground, max=10) - 0.5.

    p,R: pelvis pose in world; origin: terrain origin (B,3) or (3,); boxes local to origin.
    """
    from instinct_mj.tasks.acp.mdp.observations import fill_scan_misses

    p = torch.as_tensor(p, dtype=torch.float64)
    R = torch.as_tensor(R, dtype=torch.float64)
    if p.ndim == 1:
        p = p[None]
        R = R[None]
    origin = torch.as_tensor(origin, dtype=torch.float64)
    if origin.ndim == 1:
        origin = origin[None]
    B = p.shape[0]
    if origin.shape[0] == 1 and B > 1:
        origin = origin.expand(B, 3)
    off = scanner_offsets()
    K = off.shape[0]
    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    H = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -2)  # [B,2,2] yaw_mat
    xy = p[:, None, :2] + torch.einsum("bij,kj->bki", H, off)
    oz = p[:, None, 2] + ray_offset
    origins_local = torch.cat((xy - origin[:, None, :2], oz[..., None].expand(-1, K, 1) - origin[:, None, 2:3]), -1)
    pos_t, rot_t, size_t = boxes["pos"], boxes["rot"], boxes["size"]
    d_out = torch.full((B, K), 1e9, dtype=torch.float64)
    down_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
    for bi in range(len(pos_t)):
        R_b = rot_t[bi]
        oc = origins_local - pos_t[bi][None, None, :]
        o_l = torch.einsum("ji,bkj->bki", R_b, oc)
        d_l = R_b.transpose(0, 1) @ down_world  # R_b^T d_world
        h = size_t[bi]
        tmin = torch.full((B, K), -1e9, dtype=torch.float64)
        tmax = torch.full((B, K), 1e9, dtype=torch.float64)
        valid = torch.ones((B, K), dtype=torch.bool)
        for ax in range(3):
            da = d_l[ax]
            if abs(float(da)) < 1e-12:
                valid &= o_l[..., ax].abs() <= h[ax]
            else:
                t1 = (-h[ax] - o_l[..., ax]) / da
                t2 = (h[ax] - o_l[..., ax]) / da
                tmin = torch.maximum(tmin, torch.minimum(t1, t2))
                tmax = torch.minimum(tmax, torch.maximum(t1, t2))
        hit = valid & (tmax >= tmin) & (tmax >= 0)
        dist = torch.where(hit, torch.clamp(tmin, min=0.0), torch.full_like(tmin, 1e9))
        d_out = torch.minimum(d_out, dist)
    dist = torch.where(d_out < 1e8, d_out, torch.full_like(d_out, -1.0))
    height = (dist - ray_offset).view(-1, 11, 17)
    miss = dist.view(-1, 11, 17) < 0
    h = fill_scan_misses(height, miss, max_distance - ray_offset)
    scan = torch.clamp(h, max=max_distance) - scan_offset
    return scan.reshape(B, 187).float(), miss


def boxes_by_mid():
    return {mid: build_terrain_boxes(mid) for mid in MOTION_IDS}


# ---------------------------------------------------------------------------
# Batch helpers: FK context and exact scan for mixed motions
# ---------------------------------------------------------------------------
class ScanByEnv:
    def __init__(self, env_clip_np):
        self.env_clip = torch.as_tensor(np.asarray(env_clip_np, dtype=np.int64))
        self.boxes = boxes_by_mid()

    @torch.no_grad()
    def __call__(self, p: torch.Tensor, R: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        mid_of_env = self.env_clip[env_ids.long()]
        out = torch.zeros(p.shape[0], 187, dtype=torch.float32)
        for mid in MOTION_IDS:
            sel = torch.where(mid_of_env == int(mid))[0]
            if len(sel) == 0:
                continue
            s, _ = ray_scan(p[sel], R[sel], torch.zeros((len(sel), 3), dtype=torch.float64), self.boxes[int(mid)])
            # NOTE: p must be passed RELATIVE to the env origin by caller? No: ray_scan expects world p and origin
            out[sel] = s
        return out

    def scan_world(self, p: torch.Tensor, R: torch.Tensor, env_ids: torch.Tensor, env_origin: torch.Tensor) -> torch.Tensor:
        mid_of_env = self.env_clip[env_ids.long()]
        out = torch.zeros(p.shape[0], 187, dtype=torch.float32)
        for mid in MOTION_IDS:
            sel = torch.where(mid_of_env == int(mid))[0]
            if len(sel) == 0:
                continue
            s, _ = ray_scan(p[sel], R[sel], env_origin[sel], self.boxes[int(mid)])
            out[sel] = s
        return out


def fk_all(kin, S):
    return kin.forward_all(*S)


def wm_context(kin, scan_by_env, S, env_ids, env_origin, a_prev, pelvis_idx=2):
    """Runner._ctx: [pelvis_z(1), critic_scan(187 true pelvis pose), a_prev(23)] -> (ctx, fk)."""
    fk = kin.forward_all(*S)
    pel_p = fk[0][:, pelvis_idx]
    pel_R = fk[1][:, pelvis_idx]
    scan = scan_by_env.scan_world(pel_p, pel_R, env_ids, env_origin)
    ctx = torch.cat((pel_p[:, 2:3], scan, a_prev), -1)
    return ctx, fk
