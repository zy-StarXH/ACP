#!/usr/bin/env python3
"""CPU export of complete per-step state/action/external-condition history for WM open-loop replay.

Reads arm_*/capture.npz only; writes arm_*/wm_openloop_state.npz and updates export metadata.
State tuple matches ACPSimReader.state(): (p, R, v, w, q, qd), qpos=[3 pos,4 quat(wxyz),23 joints],
qvel=[3 world linear vel,3 body ang vel,23 joints]; v=qvel[:3], w=R @ qvel[3:6].
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

B = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")


def quat_to_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(q.shape[:-1] + (3, 3))
    return R


def main():
    out = {}
    for arm in ("base", "noise0"):
        d = B / f"arm_{arm}"
        if not (d / "capture.npz").is_file():
            continue
        meta = json.loads((d / "capture_meta.json").read_text())
        z = np.load(d / "capture.npz", allow_pickle=False)
        qpos = z["qpos"].astype(np.float32)
        qvel = z["qvel"].astype(np.float32)
        p = qpos[..., :3]
        quat_raw = qpos[..., 3:7]
        quat = quat_raw / np.maximum(np.linalg.norm(quat_raw, axis=-1, keepdims=True), 1e-12)
        R = quat_to_mat(quat)
        v = qvel[..., :3]
        w = np.einsum("tnij,tnj->tni", R, qvel[..., 3:6]).astype(np.float32)
        q = qpos[..., 7:30]
        qd = qvel[..., 6:29]
        a_action = z["a_applied"].astype(np.float32)  # raw action sent to env (action-term order)
        at_names = meta["model"]["action_target_names"]
        rj_names = meta["model"]["robot_joint_names"]
        perm = [at_names.index(n) for n in rj_names]
        a_joint = a_action[..., perm]
        a_prev = np.zeros_like(a_joint)
        if a_joint.shape[0] > 1:
            a_prev[1:] = a_joint[:-1]
        # reset mask: envs reset at end of previous step -> previous action is 0 (action_manager.reset zeros)
        rmask = z["reset_event_envs"].astype(bool)
        if a_joint.shape[0] > 1:
            a_prev[1:][rmask[:-1]] = 0.0
        # helper: unnormalized xi full context = [bias(23), static(86), lag(1)] matching mdp.make_xi
        xi_dyn = z["xi_dyn"].astype(np.float32)  # [T,N,24] = bias + lag
        xi_full = np.concatenate([xi_dyn[..., :23], z["xi_static"][None].repeat(xi_dyn.shape[0], 0), xi_dyn[..., 23:24]], axis=-1)
        arrays = {
            "p": p, "quat_wxyz": quat, "R": R.astype(np.float32), "v": v, "w": w, "q": q, "qd": qd,
            "a_action_order": a_action, "a_joint_order": a_joint, "a_prev_joint_order": a_prev,
            "action_target_names": np.array(at_names), "robot_joint_names": np.array(rj_names),
            "xi_full": xi_full.astype(np.float32), "xi_static": z["xi_static"].astype(np.float32),
            "f0": z["f0"], "phase0": z["phase0"], "origin0": z["origin0"],
            "f1": z["f1"], "phase1": z["phase1"], "origin1": z["origin1"],
            "frame_local1": z["frame_local1"], "sidecar_frame": z["sidecar_frame"], "motion_id": z["motion_id"],
            "goal": z["goal"], "odo_drift": z["odo_drift"], "odo_delay": z["odo_delay"],
            "active": z["active"], "dones": z["dones"], "reset_terminated": z["reset_terminated"],
            "reset_time_outs": z["reset_time_outs"], "bad": z["bad"], "first_done_active": z["first_done_active"],
            "term_flags": z["term_flags"], "term_names": np.array(meta["contact"]["termination_terms"]),
            "contact_links": np.array(meta["contact"]["contact_links"]),
            "ref_link_pos": z["ref_link_pos"], "meas_link_pos": z["meas_link_pos"],
            "ref_flag": z["ref_flag"], "meas_flag": z["meas_flag"],
            "target_w_pos": z["target_w_pos"], "target_exists": z["target_exists"],
            "target_b_pos": z["target_b_pos"], "target_b_valid": z["target_b_valid"],
            "next_onset_frame": z["next_onset_frame"], "ref_contact_age": z["ref_contact_age"],
            "env_clip_global": z["env_clip_global"], "env_origins": z["env_origins"],
            "assigned_origins": z["assigned_origins"], "init_qpos": z["init_qpos"], "init_qvel": z["init_qvel"],
        }
        path = d / "wm_openloop_state.npz"
        np.savez(path, **arrays)
        out[arm] = {"path": str(path), "bytes": path.stat().st_size, "shape_TN": list(active_shape := list(z["active"].shape)),
                    "n_arrays": len(arrays), "note": "state tuple (p,R,v,w,q,qd) + actions (action/joint order, a_prev) + xi_full + reference/time/origin/goal/odo + contacts/targets/termination; terrain via dataset+motion_id+origin; height scans reconstructable from state+terrain; raw tracker scan in capture.npz"}
    (B / "wm_openloop_export.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "note"} for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
