#!/usr/bin/env python3
"""E04: real MuJoCo Warp GPU stepping of the InstinctMJ ACP Unitree G1 model.

Builds the unmodified InstinctMJ ACP G1 MJCF (get_acp_g1_spec, 23 hinges), adds a
ground plane and 23 torque motors, compiles with MuJoCo 4.0.1, runs mujoco_warp on
cuda:0 with the ACP task physics settings (200 Hz implicitfast Newton, 10/20
iterations, pyramidal, sparse, 128 CCD iterations) and a PD controller, then writes
real step values (qpos/qvel/ctrl/contacts/time) to artifacts/phase0/gpu/.

No training, no dataset required, no writes outside the project.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_common import ROOT, ensure_nvidia_lib_path, sandbox_home  # noqa: E402

ensure_nvidia_lib_path()
sandbox_home()
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

sys.path.insert(0, str(ROOT / "InstinctMJ" / "src"))

OUT_DIR = ROOT / "artifacts" / "phase0" / "gpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# PD gains/effort limits copied from InstinctMJ acp_tracking_cfg.py (deploy config).
def pd_gains(joint_name: str) -> tuple[float, float, float]:
    if joint_name.endswith(("hip_pitch_joint", "hip_yaw_joint")):
        return 88.0, 2.0, 88.0
    if joint_name.endswith("hip_roll_joint"):
        return 139.0, 3.0, 88.0
    if joint_name.endswith("knee_joint"):
        return 139.0, 3.0, 139.0
    if joint_name.endswith(("ankle_pitch_joint", "ankle_roll_joint")):
        return 35.0, 0.8, 50.0
    if joint_name == "waist_yaw_joint":
        return 88.0, 2.0, 88.0
    if joint_name in ("waist_roll_joint", "waist_pitch_joint"):
        return 50.0, 1.0, 50.0
    if joint_name.endswith("shoulder_pitch_joint"):
        return 35.0, 0.8, 25.0
    if joint_name.endswith(("shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint")):
        return 40.0, 1.0, 25.0
    raise KeyError(joint_name)


TRACKED_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400)


def main() -> int:
    import mujoco
    import mujoco_warp as mjwarp
    import numpy as np
    import torch
    import warp as wp
    from instinct_mj.assets.acp_g1 import ACP_G1_XML, get_acp_g1_spec

    rec: dict = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "mujoco_warp": getattr(mjwarp, "__version__", None),
        "warp": wp.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model_source": str(Path(ACP_G1_XML).relative_to(ROOT)),
        "simplified_collision": False,
        "articulated_wrists": False,
    }

    spec = get_acp_g1_spec(simplified_collision=False, articulated_wrists=False)

    # Ground plane (not part of the stripped robot asset).
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size[:] = [10.0, 10.0, 0.1]
    floor.friction[:] = [1.0, 0.005, 1e-4]
    floor.condim = 3
    floor.contype = 1
    floor.conaffinity = 1
    floor.priority = 1

    # Add one torque motor per hinge joint (the ACP asset strips the 23 <motor>s;
    # mjlab's entity layer adds its own motors; we add equivalent <motor>s here).
    hinge_joints = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    joint_names = [j.name for j in hinge_joints]
    limits = []
    for j in hinge_joints:
        act = spec.add_actuator(name=j.name, target=j.name)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_NONE
        act.gear[0] = 1.0
        lim = float(max(abs(j.actfrcrange[0]), abs(j.actfrcrange[1])))
        limits.append(lim)
        act.forcelimited = True
        act.forcerange[:] = [-lim, lim]
        act.ctrllimited = True
        act.ctrlrange[:] = [-lim, lim]

    # Physics matching InstinctMJ acp_env_cfg.make_sim().
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 10
    spec.option.tolerance = 1e-8
    spec.option.ls_iterations = 20
    spec.option.ls_tolerance = 0.01
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    spec.option.impratio = 1.0
    spec.option.gravity[:] = [0.0, 0.0, -9.81]
    spec.option.ccd_iterations = 128

    mj_model = spec.compile()
    rec["compiled_model"] = {
        "nq": int(mj_model.nq),
        "nv": int(mj_model.nv),
        "nu": int(mj_model.nu),
        "nbody": int(mj_model.nbody),
        "ngeom": int(mj_model.ngeom),
        "njnt": int(mj_model.njnt),
        "timestep": float(mj_model.opt.timestep),
        "integrator": int(mj_model.opt.integrator),
        "solver": int(mj_model.opt.solver),
        "iterations": int(mj_model.opt.iterations),
        "ls_iterations": int(mj_model.opt.ls_iterations),
        "cone": int(mj_model.opt.cone),
        "jacobian": int(mj_model.opt.jacobian),
        "gravity": mj_model.opt.gravity.tolist(),
    }

    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = mj_model.qpos0
    mj_data.qpos[0:3] = [0.0, 0.0, 0.78]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    # G1_CFG.InitialStateCfg joint_pos patterns from acp_tracking_cfg.py.
    pose_patterns = {
        "hip_pitch_joint": -0.3,
        "knee_joint": 0.62,
        "ankle_pitch_joint": -0.33,
        "shoulder_pitch_joint": 0.35,
        "left_shoulder_roll_joint": 0.16,
        "right_shoulder_roll_joint": -0.16,
        "elbow_joint": 0.30,
    }
    qpos_adr = {}
    qvel_adr = {}
    targets = []
    for ji in range(mj_model.njnt):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, ji)
        if name not in joint_names:
            continue
        qa = int(mj_model.jnt_qposadr[ji])
        va = int(mj_model.jnt_dofadr[ji])
        qpos_adr[name] = qa
        qvel_adr[name] = va
    for name in joint_names:
        val = 0.0
        for pat, pv in pose_patterns.items():
            if name == pat or name.endswith("_" + pat) or name.endswith(pat):
                val = pv
                break
        mj_data.qpos[qpos_adr[name]] = val
        targets.append(val)
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    rec["initial_state"] = {
        "qpos_base": mj_data.qpos[0:7].tolist(),
        "joint_targets": {n: t for n, t in zip(joint_names, targets)},
        "cpu_ncon": int(mj_data.ncon),
        "cpu_qpos_base_z": float(mj_data.qpos[2]),
    }

    wp.set_device("cuda:0")
    t_put0 = time.perf_counter()
    wp_model = mjwarp.put_model(mj_model)
    wp_data = mjwarp.put_data(mj_model, mj_data, nworld=1, nconmax=128, njmax=700)
    put_elapsed = time.perf_counter() - t_put0

    qpos_t = wp.to_torch(wp_data.qpos)
    qvel_t = wp.to_torch(wp_data.qvel)
    ctrl_t = wp.to_torch(wp_data.ctrl)
    device = qpos_t.device
    torch_stream = torch.cuda.current_stream(device)
    wp_stream = wp.stream_from_torch(torch_stream)
    rec["streams"] = {"torch_current_stream": int(torch_stream.cuda_stream), "warp_stream": int(wp_stream.cuda_stream)}
    rec["warp_setup"] = {
        "put_model_data_seconds": round(put_elapsed, 3),
        "qpos_shape": list(qpos_t.shape),
        "qvel_shape": list(qvel_t.shape),
        "ctrl_shape": list(ctrl_t.shape),
        "tensor_device": str(device),
    }

    q_idx = torch.tensor([qpos_adr[n] for n in joint_names], dtype=torch.long, device=device)
    v_idx = torch.tensor([qvel_adr[n] for n in joint_names], dtype=torch.long, device=device)
    gains = [pd_gains(n) for n in joint_names]
    kp = torch.tensor([g[0] for g in gains], dtype=torch.float32, device=device)
    kd = torch.tensor([g[1] for g in gains], dtype=torch.float32, device=device)
    lim_t = torch.tensor(limits, dtype=torch.float32, device=device)
    tgt = torch.tensor(targets, dtype=torch.float32, device=device)

    def snapshot(step: int) -> dict:
        qpos_np = qpos_t[0].detach().cpu().numpy().astype(np.float64)
        qvel_np = qvel_t[0].detach().cpu().numpy().astype(np.float64)
        ctrl_np = ctrl_t[0].detach().cpu().numpy().astype(np.float64)
        try:
            nacon = int(wp_data.nacon.numpy()[0])
        except Exception:  # noqa: BLE001
            nacon = None
        try:
            time_s = float(wp_data.time.numpy()[0])
        except Exception:  # noqa: BLE001
            time_s = None
        return {
            "step": step,
            "time_s": time_s,
            "base_pos": qpos_np[0:3].tolist(),
            "base_quat": qpos_np[3:7].tolist(),
            "root_linvel": qvel_np[0:3].tolist(),
            "root_angvel": qvel_np[3:6].tolist(),
            "joint_qpos_min": float(qpos_np[7:].min()),
            "joint_qpos_max": float(qpos_np[7:].max()),
            "joint_qpos_norm": float(np.linalg.norm(qpos_np[7:])),
            "joint_qvel_norm": float(np.linalg.norm(qvel_np[6:])),
            "ctrl_norm": float(np.linalg.norm(ctrl_np)),
            "ctrl_max_abs": float(np.abs(ctrl_np).max()),
            "nacon": nacon,
            "all_finite": bool(np.isfinite(qpos_np).all() and np.isfinite(qvel_np).all() and np.isfinite(ctrl_np).all()),
        }

    steps = 400  # 2.0 s at dt=0.005; step 1 includes any cold Warp kernel compile
    snapshots = []
    first_step_seconds = None
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        q = qpos_t[0, q_idx]
        qd = qvel_t[0, v_idx]
        tau = torch.clamp(kp * (tgt - q) - kd * qd, -lim_t, lim_t)
        ctrl_t[:] = tau[None, :]
        # Run MuJoCo Warp on the same CUDA stream as the Torch PD-controller ops.
        with wp.ScopedStream(wp_stream):
            mjwarp.step(wp_model, wp_data)
        if step == 1:
            torch.cuda.synchronize()
            first_step_seconds = time.perf_counter() - t0
        if step in TRACKED_STEPS:
            torch.cuda.synchronize()
            snapshots.append(snapshot(step))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    final = snapshot(steps)

    rec["steps_run"] = steps
    rec["tracked_steps"] = list(TRACKED_STEPS)
    rec["first_step_seconds"] = round(first_step_seconds or 0.0, 3)
    rec["wall_seconds_total"] = round(elapsed, 4)
    rec["sim_time_seconds"] = rec.get("compiled_model", {}).get("timestep", 0.005) * steps
    rec["steps_per_second_wall"] = round(steps / elapsed, 1)
    rec["snapshots"] = snapshots
    rec["final"] = final
    dt = float(mj_model.opt.timestep)
    rec["checks"] = {
        "all_finite": all(s["all_finite"] for s in snapshots) and final["all_finite"],
        "time_matches": bool(final["time_s"] is not None and abs(final["time_s"] - dt * steps) < 1e-4),
        "base_dropped_or_moved": bool(abs(final["base_pos"][2] - 0.77975) > 1e-6 or abs(final["base_pos"][0]) > 1e-8),
        "nonzero_contacts_seen": any((s["nacon"] or 0) > 0 for s in snapshots + [final]),
        "ctrl_nonzero": final["ctrl_norm"] > 0.0,
    }
    rec["ok"] = all(rec["checks"].values())

    (OUT_DIR / "mujoco_warp_g1_step.json").write_text(json.dumps(rec, indent=2) + "\n")
    lines = [
        f"E04 MuJoCo Warp GPU G1 step {rec['timestamp']}",
        f"python {rec['python']}",
        f"torch {rec['torch']} mujoco {rec['mujoco']} mujoco_warp {rec['mujoco_warp']} warp {rec['warp']} device={rec['device']}",
        f"model {rec['model_source']} simplified_collision=False articulated_wrists=False",
        f"compiled: nq={mj_model.nq} nv={mj_model.nv} nu={mj_model.nu} nbody={mj_model.nbody} ngeom={mj_model.ngeom} timestep={mj_model.opt.timestep}",
        f"warp setup {rec['warp_setup']}",
        f"initial base z={rec['initial_state']['cpu_qpos_base_z']:.6f} cpu_ncon={rec['initial_state']['cpu_ncon']}",
        f"first_step_seconds={rec['first_step_seconds']} (includes cold Warp compile) total_seconds={rec['wall_seconds_total']} steps_per_s={rec['steps_per_second_wall']}",
        f"ran {steps} MuJoCo Warp steps = {rec['sim_time_seconds']:.3f} s sim time",
        "snapshots:",
    ]
    for s in snapshots:
        lines.append(
            "  step {:3d} t={:.3f} base_pos={} root_linvel={} ctrl_norm={:.3f} nacon={} finite={}".format(
                s["step"],
                s["time_s"] if s["time_s"] is not None else float("nan"),
                [round(x, 6) for x in s["base_pos"]],
                [round(x, 5) for x in s["root_linvel"]],
                s["ctrl_norm"],
                s["nacon"],
                s["all_finite"],
            )
        )
    lines.append(f"final: {json.dumps(final)}")
    lines.append(f"checks: {json.dumps(rec['checks'])}")
    lines.append(f"ok={rec['ok']}")
    (OUT_DIR / "mujoco_warp_g1_step.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
