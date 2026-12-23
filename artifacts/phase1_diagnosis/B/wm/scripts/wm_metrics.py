#!/usr/bin/env python3
"""CPU metrics for open-loop predictions: FK-set errors, contact flags, soft termination (with torso SDF)."""
from __future__ import annotations
import json
import torch
import wm_common as wc

PELVIS = 2  # CONTACT_LINKS / TRACKED_LINKS order
FEET = [3, 4]  # left_ankle_roll_link, right_ankle_roll_link
TORSO_TRACKED = 9  # TRACKED_LINKS index of torso_link
VIOLATION_D = 0.002
VIOLATION_TAU = 0.002
VIOLATION_REF_CLEARANCE = 0.05
SOFTNESS_DEFAULT = 0.05
_INV_PHI = 0.6180339887498949
_ITERS = 24


def load_torso_segments(simplified: bool = True, env_yaml_path=None):
    from instinct_mj.rl.acp import body_spheres
    seg = body_spheres.segments(simplified=simplified, links=("torso_link",))["torso_link"]
    return {
        "a": torch.tensor(seg[0], dtype=torch.float64),
        "b": torch.tensor(seg[1], dtype=torch.float64),
        "r": torch.tensor(seg[2], dtype=torch.float64),
        "simplified": bool(simplified),
        "n_segments": int(len(seg[2])),
    }


def _box_sdf_local(l, size):
    q = l.abs() - size
    qc = q.clamp(min=0.0)
    return torch.sqrt((qc * qc).sum(-1) + 1e-12) + q.max(-1).values.clamp(max=0.0)


def _seg_box_min_dist(A, B, center, R, size):
    """min over t in [0,1] of box SDF(A + t(B-A)); A,B [N,3]; exact box SDF, golden-section 24 iters (source _seg_pair_kernel)."""
    # box local coordinates: l = R^T (x - center)
    Al = torch.einsum("ij,nj->ni", R, A - center)
    Bl = torch.einsum("ij,nj->ni", R, B - center)
    D = Bl - Al

    def f(t):
        return _box_sdf_local(Al + t.unsqueeze(-1) * D, size)

    lo = torch.zeros(A.shape[0], dtype=torch.float64)
    hi = torch.ones(A.shape[0], dtype=torch.float64)
    pc = hi - _INV_PHI * (hi - lo)
    pd = lo + _INV_PHI * (hi - lo)
    fc = f(pc)
    fd = f(pd)
    for _ in range(_ITERS):
        old_pc, old_pd, old_fc, old_fd = pc, pd, fc, fd
        left = old_fc < old_fd
        hi = torch.where(left, old_pd, hi)
        lo = torch.where(left, lo, old_pc)
        pn = torch.where(left, hi - _INV_PHI * (hi - lo), lo + _INV_PHI * (hi - lo))
        fn = f(pn)
        pc = torch.where(left, pn, old_pd)
        fc = torch.where(left, fn, old_fd)
        pd = torch.where(left, old_pc, pn)
        fd = torch.where(left, old_fc, fn)
    t = 0.5 * (lo + hi)
    return f(t)


class TorsoSDF:
    """Exact capsule-terrain distance for torso_link, against the env's primitive boxes (own tile)."""

    def __init__(self, scan_by_env: wc.ScanByEnv, segments: dict, env_clip_np):
        self.scan_by_env = scan_by_env
        self.boxes = scan_by_env.boxes
        self.env_clip = torch.as_tensor(env_clip_np, dtype=torch.long)
        self.seg_a = segments["a"]
        self.seg_b = segments["b"]
        self.seg_r = segments["r"]

    @torch.no_grad()
    def distance(self, torso_p: torch.Tensor, torso_R: torch.Tensor, env_ids: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
        """torso_p [B,3], torso_R [B,3,3], env_ids [B], origins [B,3] -> distance [B] (min over 4 capsules - radius)."""
        B = torso_p.shape[0]
        out = torch.full((B,), 1e9, dtype=torch.float64)
        S = self.seg_a.shape[0]
        mid_of = torch.as_tensor(self.env_clip)[env_ids.long()]
        for mid in wc.MOTION_IDS:
            sel = torch.where(mid_of == int(mid))[0]
            if len(sel) == 0:
                continue
            A = torso_p[sel].double()[:, None, :] + torch.einsum("bij,sj->bsi", torso_R[sel].double(), self.seg_a)
            Bp = torso_p[sel].double()[:, None, :] + torch.einsum("bij,sj->bsi", torso_R[sel].double(), self.seg_b)
            r = self.seg_r[None, :].expand(len(sel), S)
            o = origins[sel].double()
            boxes = self.boxes[int(mid)]
            dmin = torch.full((len(sel), S), 1e9, dtype=torch.float64)
            for bi in range(boxes["pos"].shape[0]):
                Aflat = (A - o[:, None, :]).reshape(-1, 3)
                Bflat = (Bp - o[:, None, :]).reshape(-1, 3)
                # center in local (relative origin) coordinates = boxes pos
                d = _seg_box_min_dist(Aflat, Bflat, boxes["pos"][bi], boxes["rot"][bi], boxes["size"][bi])
                d = d.view(len(sel), S) - r
                dmin = torch.minimum(dmin, d)
            d_link = dmin.min(dim=1).values
            out[sel] = d_link
        return out


def soft_termination_terms(
    S,
    fk,
    ref_link_pos: torch.Tensor,
    ref_pelvis_R: torch.Tensor,
    ref_torso_pos: torch.Tensor,
    ref_torso_R: torch.Tensor,
    env_ids: torch.Tensor,
    origins: torch.Tensor,
    torso_sdf: TorsoSDF,
    softness: float,
):
    """Replicates ACPMDP.soft_termination (mdp.py) with exact torso-terrain violation hazard."""
    bp = fk[0][:, :9]
    bR = fk[1][:, :9]
    pel_p = bp[:, PELVIS]
    pel_R = bR[:, PELVIS]
    e_z = (pel_p[:, 2] - ref_link_pos[:, PELVIS, 2]).abs()
    # projected_gravity_error z_only: abs(-bR[2,2] + ref_R[2,2])
    e_pg = (-pel_R[:, 2, 2] + ref_pelvis_R[:, 2, 2]).abs()
    e_xy = (pel_p[:, :2] - ref_link_pos[:, PELVIS, :2]).norm(dim=-1)
    e_foot = (bp[:, FEET] - ref_link_pos[:, FEET]).norm(dim=-1).max(-1).values
    worst = torch.maximum(
        torch.maximum(e_z / 0.25, e_pg / 0.8),
        torch.maximum(e_xy / 0.5, e_foot / 0.5),
    )
    p_geom = torch.sigmoid((worst - 1.0) / softness)
    # violation hazard: torso_link
    torso_p = fk[0][:, TORSO_TRACKED]
    torso_R = fk[1][:, TORSO_TRACKED]
    d_v = torso_sdf.distance(torso_p, torso_R, env_ids, origins)
    d_ref = torso_sdf.distance(ref_torso_pos, ref_torso_R, env_ids, origins)
    active = d_ref > VIOLATION_REF_CLEARANCE
    p_viol = torch.sigmoid((VIOLATION_D - d_v) / VIOLATION_TAU) * active.float()
    alive = (1 - p_geom) * (1 - p_viol)
    risk = 1 - alive
    # dominant term of worst ratio
    ratios = torch.stack((e_z / 0.25, e_pg / 0.8, e_xy / 0.5, e_foot / 0.5), -1)
    dom = ratios.argmax(-1)
    names = ["base_pos_too_far", "base_pg_too_far", "base_xy_too_far", "foot_pos_too_far"]
    return {
        "e_z": e_z, "e_pg": e_pg, "e_xy": e_xy, "e_foot": e_foot,
        "worst_ratio": worst, "p_geom": p_geom,
        "violation_dist": d_v, "violation_ref_dist": d_ref, "violation_active": active.float(),
        "p_violation": p_viol, "soft_risk": risk,
        "dominant": dom, "dominant_names": names,
    }


@torch.no_grad()
def fk_metrics(fk_pred, fk_real):
    """Position errors of pelvis/feet/all 9 contact links + pelvis rotation error; inputs from ACPKinematics.forward_all."""
    pp, pR = fk_pred[0][:, :9], fk_pred[1][:, :9]
    rp, rR = fk_real[0][:, :9], fk_real[1][:, :9]
    err = (pp - rp).norm(dim=-1)  # [B,9]
    pel = err[:, PELVIS]
    pel_xyz = (pp[:, PELVIS] - rp[:, PELVIS]).abs()
    feet = {}
    for idx, nm in zip(FEET, ("left", "right")):
        d = pp[:, idx] - rp[:, idx]
        feet[nm] = {"3d": d.norm(dim=-1), "xy": d[:, :2].norm(dim=-1), "z": d[:, 2].abs()}
    Rrel = torch.einsum("bij,bik->bjk", rR[:, PELVIS], pR[:, PELVIS])
    cos = ((Rrel[:, 0, 0] + Rrel[:, 1, 1] + Rrel[:, 2, 2]) - 1) / 2
    pel_rot = torch.acos(cos.clamp(-1.0, 1.0))
    return {
        "pelvis_3d": pel, "pelvis_xy": pel_xyz[:, :2].norm(dim=-1), "pelvis_z": pel_xyz[:, 2], "pelvis_xyz_abs": pel_xyz,
        "pelvis_rot_rad": pel_rot,
        "left_foot_3d": feet["left"]["3d"], "left_foot_xy": feet["left"]["xy"], "left_foot_z": feet["left"]["z"],
        "right_foot_3d": feet["right"]["3d"], "right_foot_xy": feet["right"]["xy"], "right_foot_z": feet["right"]["z"],
        "feet_max_3d": torch.maximum(feet["left"]["3d"], feet["right"]["3d"]),
        "links9_mean_3d": err.mean(-1), "links9_max_3d": err.max(-1).values,
        "link_err9": err,
    }


@torch.no_grad()
def contact_metrics(logits: torch.Tensor, y_meas: torch.Tensor, y_ref: torch.Tensor | None = None):
    probs = torch.sigmoid(logits.float())
    y = y_meas.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    return {
        "probs": probs,
        "bce_mean9": bce.mean(-1),
        "abs_err_mean9": (probs - y).abs().mean(-1),
        "acc9": ((probs >= 0.5).float() == y).float().mean(-1),
        "true_count": y.sum(-1),
        "pred_count": (probs >= 0.5).float().sum(-1),
        "bce_ref_mean9": torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y_ref.float(), reduction="none").mean(-1) if y_ref is not None else None,
        "acc_ref9": ((probs >= 0.5).float() == y_ref.float()).float().mean(-1) if y_ref is not None else None,
    }
