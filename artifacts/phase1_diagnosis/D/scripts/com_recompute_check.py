"""D: CPU check of the compat patch that dropped ``recompute=RecomputeLevel.set_const`` from ``randomize_rigid_body_com``.

Old mjlab (before c855b31): the decorator level ``set_const`` -> ``mjwarp.set_const`` (FIXED + qpos0 groups).
Current mjlab 447b0ed: groups are inferred from the fields, body_ipos -> KIN0|INERT0, body_iquat -> INERT0 (no FIXED).
At the real startup the same ``apply("startup")`` also fires ``body_mass`` (ALL), so the union is ALL in both versions.

Reference: MuJoCo C (float64) ``mj_setConst`` per world. Candidates: mujoco_warp on the CPU device (float32), nworld worlds with
the fields expanded as in the training log. Compares derived constants and 1 / 4 physics steps from an identical state.
No GPU, no env, no training; writes only to the output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

OUT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evidence", "com_recompute_check.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--nworld", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    d_root = os.path.abspath(os.path.join(out_dir, ".."))
    os.environ["HOME"] = os.path.join(d_root, "home")  # write_acp_g1 caches stay inside D/
    os.makedirs(os.environ["HOME"], exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import mujoco
    import warp as wp

    wp.config.kernel_cache_dir = os.path.join(d_root, ".warp_cache")
    wp.config.quiet = True
    import mujoco_warp as mjw
    from mjlab.managers.event_manager import recompute_groups
    from mjlab.sim.randomization import expand_model_fields

    from instinct_mj.assets.acp_g1 import get_acp_g1_spec

    t0 = time.time()
    spec = get_acp_g1_spec(simplified_collision=True)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], contype=1, conaffinity=1)
    o = spec.option
    o.timestep, o.integrator, o.impratio = 0.005, mujoco.mjtIntegrator.mjINT_IMPLICITFAST, 1.0
    o.cone, o.jacobian, o.solver = mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtSolver.mjSOL_NEWTON
    o.iterations, o.tolerance, o.ls_iterations, o.ls_tolerance, o.ccd_iterations = 10, 1e-8, 20, 0.01, 128
    m0 = spec.compile()
    NW = args.nworld
    rng = np.random.default_rng(args.seed)

    def bid(name):
        return mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, name)

    torso = bid("torso_link")
    leg_re = [r".*_hip_.*_link", r".*_knee_link", r".*_ankle_.*_link"]
    names = [mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m0.nbody)]
    legs = [i for i, n in enumerate(names) if n and any(re.fullmatch(p, n) for p in leg_re)]

    # DR draws of the startup events (acp_env_cfg.make_events ranges)
    dr = []
    for _ in range(NW):
        dm = rng.uniform(-2.0, 4.0)
        alpha = 0.5 * np.log(rng.uniform(0.85, 1.15, size=len(legs)))
        com = np.array([rng.uniform(-0.025, 0.025), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)])
        arm = rng.uniform(0.9, 1.1, size=m0.nv)
        dr.append(dict(dm=dm, alpha=alpha, com=com, arm=arm))

    def modified_fields(w: int, which: str) -> dict[str, np.ndarray]:
        f = {k: getattr(m0, k).copy() for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "dof_armature")}
        g = dr[w]
        if which in ("all",):
            f["body_mass"][torso] += g["dm"]
            for k, b in enumerate(legs):
                s = np.exp(2 * g["alpha"][k])
                f["body_mass"][b] *= s
                f["body_inertia"][b] *= s
            f["dof_armature"][6:] *= g["arm"][6:]
        if which in ("all", "com"):
            f["body_ipos"][torso] += g["com"]
        return f

    # ---------- MuJoCo C reference ----------
    def c_model(w: int, which: str, setconst: bool) -> mujoco.MjModel:
        m = spec.compile()
        for k, v in modified_fields(w, which).items():
            getattr(m, k)[:] = v
        if setconst:
            mujoco.mj_setConst(m, mujoco.MjData(m))
        return m

    derived = ("body_subtreemass", "dof_invweight0", "body_invweight0")
    # identical initial state for all worlds / cases
    q0 = m0.qpos0.copy()
    q0[2] = 0.772  # pelvis slightly below the 0.78 standing height: the feet touch the floor
    v0 = rng.normal(0, 0.2, size=m0.nv)
    tau = rng.normal(0, 5.0, size=m0.nv)
    tau[:6] = 0.0

    def c_roll(m: mujoco.MjModel, nsteps: int):
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:], d.qfrc_applied[:] = q0, v0, tau
        mujoco.mj_forward(m, d)
        qacc0 = d.qacc.copy()
        for _ in range(nsteps):
            mujoco.mj_step(m, d)
        return qacc0, d.qpos.copy(), d.qvel.copy(), int(d.ncon)

    # ---------- mujoco_warp (CPU) ----------
    dr_fields = ["geom_friction", "body_mass", "body_subtreemass", "tendon_length0", "eq_data", "cam_pos0", "cam_poscom0", "cam_mat0",
                 "light_pos0", "light_poscom0", "light_dir0", "dof_invweight0", "body_invweight0", "tendon_invweight0", "actuator_acc0",
                 "body_ipos", "body_inertia", "body_iquat", "dof_armature"]  # the training log's "Domain Randomization Fields" (minus the actuator fields: nu = 0 here)

    def w_case(which: str, groups, nsteps_list=(1, 4)):
        with wp.ScopedDevice("cpu"):
            mw = mjw.put_model(m0)
            expand_model_fields(mw, NW, [f for f in dr_fields if getattr(m0, f).size > 0])
            for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "dof_armature"):
                arr = getattr(mw, k)
                host = arr.numpy()
                for w in range(NW):
                    host[w] = modified_fields(w, which)[k]
                arr.assign(host)
            d = mjw.make_data(m0, nworld=NW, nconmax=128, njmax=700)
            if groups:
                mjw.set_const(mw, d, groups=groups)
            derived_vals = {k: getattr(mw, k).numpy().copy() for k in derived}
            bounds = {k: getattr(mw, k).numpy().copy() for k in ("geom_aabb", "geom_rbound")}
            res = {}
            for n in nsteps_list:
                d = mjw.make_data(m0, nworld=NW, nconmax=128, njmax=700)
                d.qpos.assign(np.tile(q0, (NW, 1)).astype(np.float32))
                d.qvel.assign(np.tile(v0, (NW, 1)).astype(np.float32))
                d.qfrc_applied.assign(np.tile(tau, (NW, 1)).astype(np.float32))
                mjw.forward(mw, d)
                qacc0 = d.qacc.numpy().copy()
                for _ in range(n):
                    mjw.step(mw, d)
                res[n] = (qacc0, d.qpos.numpy().copy(), d.qvel.numpy().copy(), d.nacon.numpy().copy())
            return derived_vals, bounds, res

    G = mjw.SetConstGroup
    new_com = recompute_groups(("body_ipos", "body_iquat"), m0)
    union_startup = G.NONE
    for flds in [("geom_friction",), ("body_mass",), ("body_mass", "body_ipos", "body_inertia", "body_iquat"), ("body_ipos", "body_iquat"),
                 ("dof_armature",), ("actuator_gainprm", "actuator_biasprm")]:
        union_startup |= recompute_groups(flds, m0)
    report = dict(
        model=dict(nbody=m0.nbody, nv=m0.nv, ngeom=m0.ngeom, torso_body=torso, leg_bodies=[names[b] for b in legs]),
        groups=dict(new_randomize_rigid_body_com=str(new_com), startup_union_new=str(union_startup), old_set_const="FIXED|KIN0|INERT0 (mjwarp.set_const)"),
        dr_draws=[{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in g.items() if k != "arm"} for g in dr],
        state=dict(pelvis_z=float(q0[2]), qvel_std=0.2, qfrc_std=5.0, seed=args.seed),
        cases={},
    )

    cases = {
        # name: (which DR, warp groups, reference with set_const?)
        "startup_all_union_ALL": ("all", union_startup, True),
        "com_only_new_KIN0_INERT0": ("com", new_com, True),
        "com_only_old_ALL": ("com", G.ALL, True),
        "all_dr_no_recompute_NEG": ("all", G.NONE, True),
        "com_only_no_recompute_NEG": ("com", G.NONE, True),
    }
    stored = {}
    for name, (which, groups, _) in cases.items():
        dv, bounds, res = w_case(which, groups)
        stored[name] = (dv, res)
        entry = {"warp_groups": str(groups), "derived_max_abs_vs_C": {}, "derived_max_rel_vs_C": {}, "dynamics_vs_C": {}}
        for w in range(NW):
            mc = c_model(w, which, True)
            for k in derived:
                ref = getattr(mc, k)
                diff = np.abs(dv[k][w].reshape(ref.shape) - ref)
                entry["derived_max_abs_vs_C"][k] = max(entry["derived_max_abs_vs_C"].get(k, 0.0), float(diff.max()))
                entry["derived_max_rel_vs_C"][k] = max(entry["derived_max_rel_vs_C"].get(k, 0.0), float((diff / np.maximum(np.abs(ref), 1e-9)).max()))
            for n in (1, 4):
                qacc_c, qpos_c, qvel_c, ncon = c_roll(mc, n)
                qacc_w, qpos_w, qvel_w, nacon = res[n]
                e = entry["dynamics_vs_C"].setdefault(f"{n}_steps", {"qacc0_max_abs": 0.0, "qpos_max_abs": 0.0, "qvel_max_abs": 0.0, "c_ncon": []})
                e["qacc0_max_abs"] = max(e["qacc0_max_abs"], float(np.abs(qacc_w[w] - qacc_c).max()))
                e["qpos_max_abs"] = max(e["qpos_max_abs"], float(np.abs(qpos_w[w] - qpos_c).max()))
                e["qvel_max_abs"] = max(e["qvel_max_abs"], float(np.abs(qvel_w[w] - qvel_c).max()))
                e["c_ncon"].append(ncon)
                e["warp_nacon_total"] = int(np.asarray(nacon).sum())
        report["cases"][name] = entry
        print(name, json.dumps(entry)[:600], flush=True)

    # direct new-vs-old comparison of the isolated COM event (same DR, same state)
    dn, rn = stored["com_only_new_KIN0_INERT0"]
    do, ro = stored["com_only_old_ALL"]
    report["com_only_new_vs_old"] = {
        "derived_max_abs": {k: float(np.abs(dn[k] - do[k]).max()) for k in derived},
        "dynamics_max_abs": {f"{n}_steps": {lbl: float(np.abs(rn[n][i] - ro[n][i]).max()) for i, lbl in ((0, "qacc0"), (1, "qpos"), (2, "qvel"))} for n in (1, 4)},
    }
    # bounds: compile-time (C) vs warp after FIXED (_set_bound): the reason the batched reset rejection compares unequal
    _, b_fixed, _ = w_case("com", G.FIXED, nsteps_list=())
    report["geom_bounds_warp_FIXED_vs_compiled"] = {
        k: {"max_abs": float(np.abs(b_fixed[k].reshape(-1, *getattr(m0, k).shape)[0] - getattr(m0, k)).max()),
            "num_unequal_float32": int((b_fixed[k].reshape(-1, *getattr(m0, k).shape)[0] != getattr(m0, k).astype(np.float32)).sum())}
        for k in ("geom_aabb", "geom_rbound")
    }
    report["seconds"] = time.time() - t0
    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps(report["com_only_new_vs_old"], indent=1))
    print(json.dumps(report["geom_bounds_warp_FIXED_vs_compiled"], indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
