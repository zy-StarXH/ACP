#!/usr/bin/env python3
"""E10: real Instinct-ACP-Track-G1-v1 / Depth-Track training environment integration test.

- Uses the repository's ``ACP_DATASET`` mechanism (same override as
  ``instinct_mj.scripts.acp.train_on_dataset``) before loading the task cfg.
- Never starts training.
- Default dataset view is a fully paired subset of real metadata entries
  (terrain_ids 88,118,570,706; one real motion + sidecar each), built under
  ``tmp/e10_paired_subset`` with symlinks to the original dataset files. The full
  metadata (815 terrains / 863 motions) is also statically audited. Reason for the
  subset is documented in docs/integration.md (per-tile metadata parse + LegalStarts
  scanning all 400,135 reference frames at num_envs=4).
- Runtime patches applied before Instantiation:
    * InstinctMJ origin: MotionReferenceManager normalizes pytorch_kinematics
      JOINT_TYPE_MAP keys to int (MuJoCo 4 np.int32 joint.type[0]).
    * mjlab 447b0ed local compatibility: restore _create_scene hook and
      Actuator.delay_buffer accessor (recorded in artifacts/phase0/integration).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_common import ensure_nvidia_lib_path, sandbox_home  # noqa: E402

ensure_nvidia_lib_path()
sandbox_home()
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
os.environ.setdefault("PYTHONNOUSERSITE", "1")

DEFAULT_DATASET = ROOT / "datasets" / "raw" / "unitree_g1_parkour_94201b8e"
DEFAULT_TERRAIN_IDS = "88,118,570,706"
OUT_DIR = ROOT / "artifacts" / "phase0" / "integration"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_paired_subset(dataset: Path, subset_dir: Path, terrain_ids: list[int]) -> dict:
    import yaml

    dataset = dataset.resolve()
    meta = yaml.safe_load((dataset / "metadata.yaml").read_text())
    terrains = meta["terrains"]
    motions = meta["motion_files"]
    sel_terrains = [t for t in terrains if int(t["terrain_id"]) in terrain_ids]
    sel_motions = [m for m in motions if int(m["terrain_id"]) in terrain_ids]
    assert [int(t["terrain_id"]) for t in sel_terrains] == [
        int(t["terrain_id"]) for t in terrains if int(t["terrain_id"]) in terrain_ids
    ]
    assert len(sel_terrains) == len(terrain_ids), f"missing terrains: {terrain_ids} vs {sel_terrains}"
    # every selected terrain must have at least one selected motion
    for tid in terrain_ids:
        assert any(int(m["terrain_id"]) == tid for m in sel_motions), f"terrain {tid} has no motion"

    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    subset_dir.mkdir(parents=True)
    out_meta = dict(meta)
    out_meta["terrains"] = sel_terrains
    out_meta["motion_files"] = sel_motions
    out_meta["num_terrains"] = len(sel_terrains)
    out_meta["num_clips"] = len(sel_motions)
    total_frames = 0
    motion_audit = []
    for m in sel_motions:
        mp = dataset / m["motion_file"]
        cp = mp.with_name(mp.stem + ".contacts.npz")
        import numpy as np

        with np.load(mp) as z:
            T = int(z["joint_pos"].shape[0])
            joint_names = [str(x) for x in z["joint_names"]]
            framerate = float(z["framerate"]) if "framerate" in z else None
        total_frames += T
        motion_audit.append(
            {
                "motion_file": m["motion_file"],
                "terrain_id": int(m["terrain_id"]),
                "group": m.get("group"),
                "frames": T,
                "framerate": framerate,
                "joint_names": joint_names,
                "source_npz": str(mp),
                "source_contacts": str(cp),
                "exists_npz": mp.is_file(),
                "exists_contacts": cp.is_file(),
                "sha256_npz": sha256_file(mp),
                "sha256_contacts": sha256_file(cp),
            }
        )
    out_meta["total_frames"] = total_frames
    out_meta["e10_subset_note"] = (
        "E10 fully paired subset: terrains/motions copied verbatim from the source metadata; "
        "file directories are symlinks to the original dataset."
    )
    (subset_dir / "metadata.yaml").write_text(yaml.safe_dump(out_meta, sort_keys=False, allow_unicode=True))
    for name in ("robot", "terrains", "motions", "metadata"):
        (subset_dir / name).symlink_to(dataset / name, target_is_directory=True)

    terrain_audit = []
    for t in sel_terrains:
        tp = dataset / t["terrain_file"]
        gp = dataset / t["terrain_geoms"]
        geoms = yaml.safe_load(gp.read_text()) if gp.is_file() else []
        terrain_audit.append(
            {
                "terrain_id": int(t["terrain_id"]),
                "terrain_file": t["terrain_file"],
                "terrain_geoms": t["terrain_geoms"],
                "exists_terrain_file": tp.is_file(),
                "exists_geoms": gp.is_file(),
                "num_primitives": len(geoms) if isinstance(geoms, list) else None,
                "primitive_types": sorted({str(g.get("type")) for g in (geoms or []) if isinstance(g, dict)}),
                "sha256_terrain_file": sha256_file(tp) if tp.is_file() else None,
                "sha256_geoms": sha256_file(gp) if gp.is_file() else None,
            }
        )
    manifest = {
        "source_dataset": str(dataset),
        "subset_dir": str(subset_dir),
        "subset_metadata": str(subset_dir / "metadata.yaml"),
        "subset_metadata_sha256": sha256_file(subset_dir / "metadata.yaml"),
        "terrain_ids": terrain_ids,
        "num_terrains": len(sel_terrains),
        "num_motions": len(sel_motions),
        "total_frames": total_frames,
        "terrains": terrain_audit,
        "motions": motion_audit,
        "symlinks": {name: str((subset_dir / name).resolve()) for name in ("robot", "terrains", "motions", "metadata")},
        "metadata_entries_verbatim": True,
    }
    return manifest


def audit_full_dataset(dataset: Path) -> dict:
    import yaml

    meta = yaml.safe_load((dataset / "metadata.yaml").read_text())
    terrains = meta["terrains"]
    motions = meta["motion_files"]
    missing_motion = []
    missing_contacts = []
    for m in motions:
        mp = dataset / m["motion_file"]
        cp = mp.with_name(mp.stem + ".contacts.npz")
        if not mp.is_file():
            missing_motion.append(m["motion_file"])
        if not cp.is_file():
            missing_contacts.append(str(cp))
    missing_terrain = []
    missing_geoms = []
    for t in terrains:
        if not (dataset / t["terrain_file"]).is_file():
            missing_terrain.append(t["terrain_file"])
        if not (dataset / t["terrain_geoms"]).is_file():
            missing_geoms.append(t["terrain_geoms"])
    return {
        "source_dataset": str(dataset),
        "metadata_sha256": sha256_file(dataset / "metadata.yaml"),
        "terraform_declared": len(terrains),
        "motion_files_declared": len(motions),
        "declared_total_frames": meta.get("total_frames"),
        "distinct_terrain_ids": len({int(t["terrain_id"]) for t in terrains}),
        "distinct_motion_terrain_ids": len({int(m["terrain_id"]) for m in motions}),
        "missing_motion_files": len(missing_motion),
        "missing_contact_sidecars": len(missing_contacts),
        "missing_terrain_files": len(missing_terrain),
        "missing_terrain_geoms": len(missing_geoms),
        "robot_model_exists": (dataset / str(meta.get("robot_model", ""))).is_file(),
        "framerate_hz": meta.get("framerate_hz"),
    }


def as_np(x):
    import numpy as np
    import torch

    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        t = x
    elif hasattr(x, "_tensor"):
        t = x._tensor
    elif hasattr(x, "detach"):
        t = x.detach()
    else:
        try:
            t = torch.as_tensor(x)
        except Exception:  # noqa: BLE001
            return None
    return t.detach().float().cpu().numpy()


def arr_stats(x, with_samples: bool = False) -> dict | None:
    import numpy as np

    a = as_np(x)
    if a is None:
        return None
    finite = np.isfinite(a)
    out = {
        "shape": list(a.shape),
        "dtype": str(getattr(x, "dtype", "?")),
        "finite": bool(finite.all()),
        "num_nonfinite": int((~finite).sum()),
    }
    if a.size > 0 and finite.any():
        af = a[finite]
        out.update(
            {
                "min": float(af.min()),
                "max": float(af.max()),
                "mean": float(af.mean()),
                "std": float(af.std()),
                "nonzero_fraction": float((af != 0).mean()),
            }
        )
    if with_samples and a.size > 0:
        out["sample_first"] = a.reshape(-1)[: min(8, a.size)].tolist()
    return out


def obs_summary(obs: dict) -> dict:
    out = {}
    for group, val in obs.items():
        if isinstance(val, dict):
            out[group] = {"terms": {k: arr_stats(v) for k, v in val.items()}}
        else:
            out[group] = arr_stats(val)
    return out


def obs_all_finite(obs: dict) -> bool:
    ok = True
    for val in obs.values():
        if isinstance(val, dict):
            for v in val.values():
                s = arr_stats(v)
                ok = ok and bool(s and s["finite"])
        else:
            s = arr_stats(val)
            ok = ok and bool(s and s["finite"])
    return ok


def depth_summary(obs: dict) -> dict:
    import numpy as np

    pol = obs.get("policy")
    if not isinstance(pol, dict) or "depth_image" not in pol:
        return {"present": False, "policy_is_dict": isinstance(pol, dict), "policy_keys": list(pol.keys()) if isinstance(pol, dict) else None}
    a = as_np(pol["depth_image"])
    finite = np.isfinite(a)
    af = a[finite]
    per_env = []
    for i in range(a.shape[0]):
        ai = a[i]
        per_env.append(
            {
                "env": i,
                "min": float(ai.min()),
                "max": float(ai.max()),
                "mean": float(ai.mean()),
                "std": float(ai.std()),
                "zero_fraction": float((ai == 0).mean()),
                "one_fraction": float((ai == 1).mean()),
            }
        )
    # temporal/history variation: compare oldest vs newest frame
    oldest_last_diff = None
    if a.ndim == 4 and a.shape[1] >= 2:
        oldest_last_diff = {
            "mean_abs_diff_frame0_last": float(np.abs(a[:, 0] - a[:, -1]).mean()),
            "mean_abs_diff_adjacent_frames": float(np.abs(np.diff(a, axis=1)).mean()),
        }
    return {
        "present": True,
        "policy_keys": list(pol.keys()),
        "shape": list(a.shape),
        "dtype": str(getattr(pol["depth_image"], "dtype", "?")),
        "finite": bool(finite.all()),
        "num_nonfinite": int((~finite).sum()),
        "min": float(af.min()),
        "max": float(af.max()),
        "mean": float(af.mean()),
        "std": float(af.std()),
        "in_unit_interval_tol_1e-4": bool((af >= -1e-4).all() and (af <= 1.0 + 1e-4).all()),
        "zero_fraction": float((af == 0).mean()),
        "one_fraction": float((af == 1.0).mean()),
        "distinct_values": int(np.unique(af[: min(af.size, 2_000_000)]).size),
        "per_env": per_env,
        "history_variation": oldest_last_diff,
    }


def describe_space(space) -> dict:
    d = {"class": type(space).__name__}
    if hasattr(space, "shape"):
        d["shape"] = list(space.shape)
    if hasattr(space, "low") and hasattr(space, "high"):
        try:
            import numpy as np

            lo, hi = np.asarray(space.low), np.asarray(space.high)
            d["low_min"] = float(lo.min()) if lo.size and np.isfinite(lo.min()) else None
            d["high_max"] = float(hi.max()) if hi.size and np.isfinite(hi.max()) else None
            d["low_is_neg_inf"] = bool(np.isneginf(lo).all()) if lo.size else None
            d["high_is_pos_inf"] = bool(np.isposinf(hi).all()) if hi.size else None
        except Exception:  # noqa: BLE001
            pass
    if hasattr(space, "spaces") and isinstance(space.spaces, dict):
        d["spaces"] = {k: describe_space(v) for k, v in space.spaces.items()}
    return d


def nvidia_mem_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10
        ).strip().splitlines()[0]
        return float(out)
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Instinct-ACP-Track-G1-v1")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--terrain-ids", default=DEFAULT_TERRAIN_IDS)
    ap.add_argument("--subset-dir", default=str(ROOT / "tmp" / "e10_paired_subset"))
    ap.add_argument("--full-dataset", action="store_true", help="use the full dataset (slow LegalStarts/build; not recommended)")
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trigger-auto-reset-steps", type=int, default=50)
    ap.add_argument("--trigger-action-scale", type=float, default=1.5)
    args = ap.parse_args()

    task = args.task
    is_depth = "Depth" in task
    default_out = OUT_DIR / ("e10_depth_track.json" if is_depth else "e10_track.json")
    out_path = Path(args.out) if args.out else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = Path(os.path.expanduser(args.dataset)).resolve()
    terrain_ids = [int(x) for x in str(args.terrain_ids).split(",") if x.strip()]

    rec: dict = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "task": task,
        "is_depth": is_depth,
        "python": sys.executable,
        "host": os.uname().nodename,
        "num_envs_requested": args.num_envs,
        "steps_requested": args.steps,
        "seed_requested": args.seed,
        "device": args.device,
        "mode": "full_dataset" if args.full_dataset else "paired_real_subset",
        "out": str(out_path),
        "status": "running",
    }
    try:
        import torch
        import numpy as np
        import warp as wp
        import yaml

        rec["torch"] = torch.__version__
        rec["cuda_available"] = bool(torch.cuda.is_available())
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        # ---- 1) dataset audit + paired subset view (real metadata entries / real files) ----
        t_audit = time.perf_counter()
        rec["full_dataset_audit"] = audit_full_dataset(dataset)
        if not args.full_dataset:
            subset_dir = Path(args.subset_dir).resolve()
            rec["subset_manifest"] = build_paired_subset(dataset, subset_dir, terrain_ids)
            acp_dataset_dir = subset_dir
            manifest_path = out_path.resolve().parent / "e10_paired_subset_manifest.json"
            manifest_path.write_text(json.dumps(rec["subset_manifest"], indent=2) + "\n")
            rec["subset_manifest_file"] = str(manifest_path.relative_to(ROOT))
        else:
            acp_dataset_dir = dataset
            rec["subset_manifest"] = None
        rec["dataset_audit_seconds"] = round(time.perf_counter() - t_audit, 3)

        # ---- 2) repository ACP_DATASET mechanism (identical to train_on_dataset.py) ----
        os.environ["ACP_DATASET"] = str(acp_dataset_dir)
        import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

        if os.environ.get("ACP_DATASET"):
            _dataset = os.path.expanduser(os.environ["ACP_DATASET"])
            _buf_cfg = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
            _buf_cfg.path = _dataset
            _buf_cfg.metadata_yaml = os.path.join(_dataset, "metadata.yaml")
        rec["acp_dataset_mechanism"] = {
            "env_ACP_DATASET": os.environ.get("ACP_DATASET"),
            "module_override_same_as_train_on_dataset": True,
            "buffer_path": acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"].path,
            "buffer_metadata_yaml": acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"].metadata_yaml,
            "source_reference": "InstinctMJ/src/instinct_mj/scripts/acp/train_on_dataset.py lines 8-13",
        }
        rec["subset_dir_used"] = str(acp_dataset_dir)

        # ---- 3) persistent PK compatibility check + registry/task cfg ----
        import pytorch_kinematics.mjcf as pk_mjcf

        rec["pk_joint_type_map_before_env_init"] = {str(k): v for k, v in pk_mjcf.JOINT_TYPE_MAP.items()}
        rec["pk_joint_type_map_key_types_before"] = sorted({type(k).__name__ for k in pk_mjcf.JOINT_TYPE_MAP})
        wp.set_device(args.device)

        import mjlab
        import instinct_mj.tasks  # noqa: F401
        from instinct_mj.rl.acp.planner import CONTACT_BODIES, CONTACT_LINKS, TRACKED_LINKS
        from instinct_mj.tasks.registry import (
            load_env_cfg,
            load_env_cls,
            load_instinct_rl_cfg,
            load_runner_cls,
            load_vecenv_cls,
        )

        agent_cfg = load_instinct_rl_cfg(task)
        seed = int(args.seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        cfg = load_env_cfg(task, play=False)
        cfg.seed = seed
        cfg.scene.num_envs = int(args.num_envs)
        rec["config"] = {
            "class": f"{type(cfg).__module__}.{type(cfg).__qualname__}",
            "run_name": getattr(cfg, "run_name", None),
            "seed_set": cfg.seed,
            "agent_seed_default": getattr(agent_cfg, "seed", None),
            "agent_experiment_name": getattr(agent_cfg, "experiment_name", None),
            "num_envs": int(cfg.scene.num_envs),
            "env_spacing": float(cfg.scene.env_spacing),
            "decimation": int(cfg.decimation),
            "episode_length_s": float(cfg.episode_length_s),
            "tracker_perception": getattr(cfg, "tracker_perception", None),
            "simplified_collision": getattr(cfg, "simplified_collision", None),
            "sim": {
                "nconmax": int(cfg.sim.nconmax),
                "njmax": int(cfg.sim.njmax),
                "contact_sensor_maxmatch": int(cfg.sim.contact_sensor_maxmatch),
                "mujoco": {
                    k: getattr(cfg.sim.mujoco, k)
                    for k in (
                        "timestep",
                        "integrator",
                        "solver",
                        "iterations",
                        "ls_iterations",
                        "tolerance",
                        "ls_tolerance",
                        "cone",
                        "jacobian",
                        "impratio",
                        "gravity",
                        "ccd_iterations",
                    )
                },
            },
            "terrain_generator": {
                "class_type": str(getattr(cfg.scene.terrain.terrain_generator, "class_type", None)),
                "num_rows": int(cfg.scene.terrain.terrain_generator.num_rows),
                "num_cols": int(cfg.scene.terrain.terrain_generator.num_cols),
                "curriculum": bool(cfg.scene.terrain.terrain_generator.curriculum),
                "size": list(cfg.scene.terrain.terrain_generator.size),
                "sub_terrains": {
                    k: {
                        "class": f"{type(v).__module__}.{type(v).__qualname__}",
                        "path": str(getattr(v, "path", None)),
                        "metadata_yaml": str(getattr(v, "metadata_yaml", None)),
                        "use_input_origin_frame": bool(getattr(v, "use_input_origin_frame", False)),
                    }
                    for k, v in cfg.scene.terrain.terrain_generator.sub_terrains.items()
                },
            },
            "robot_cfg": {
                "spec_fn": f"{cfg.scene.entities['robot'].spec_fn.__module__}.{cfg.scene.entities['robot'].spec_fn.__name__}",
                "num_actuator_cfgs": len(cfg.scene.entities["robot"].articulation.actuators),
                "actuator_cfg_classes": sorted({type(a).__name__ for a in cfg.scene.entities["robot"].articulation.actuators}),
            },
            "sensors_configured": [getattr(s, "name", type(s).__name__) for s in cfg.scene.sensors],
            "observation_policy_terms": list(cfg.observations["policy"].terms.keys()),
            "observation_groups": {
                g: {
                    "terms": list(v.terms.keys()),
                    "concatenate_terms": bool(v.concatenate_terms),
                    "enable_corruption": bool(v.enable_corruption),
                }
                for g, v in cfg.observations.items()
            },
            "depth_cfg": (
                {
                    "depth_shape": list(cfg.depth_shape),
                    "depth_history_frames": int(cfg.depth_history_frames),
                    "depth_history_skip": int(cfg.depth_history_skip),
                    "depth_delay_range": list(cfg.depth_delay_range),
                    "depth_range": list(cfg.depth_range),
                    "depth_noise": bool(cfg.depth_noise),
                }
                if is_depth
                else None
            ),
            "num_reward_terms": sum(len(v) for v in cfg.rewards.values()) if isinstance(cfg.rewards, dict) else None,
            "reward_groups": list(cfg.rewards.keys()) if isinstance(cfg.rewards, dict) else None,
            "num_termination_terms": len(cfg.terminations),
            "num_event_terms": len(cfg.events),
            "curriculum_episode_start_mode": cfg.curriculum.get("episode_start").params.get("mode")
            if "episode_start" in cfg.curriculum
            else None,
        }
        rec["registry"] = {
            "env_cls": f"{load_env_cls(task).__module__}.{load_env_cls(task).__qualname__}",
            "vecenv_cls": f"{load_vecenv_cls(task).__module__}.{load_vecenv_cls(task).__qualname__}",
            "runner_cls": str(load_runner_cls(task)),
            "contact_bodies": list(CONTACT_BODIES),
            "contact_links": list(CONTACT_LINKS),
            "tracked_links": list(TRACKED_LINKS),
        }

        # ---- 4) build the real environment on CUDA ----
        torch.cuda.reset_peak_memory_stats()
        gpu_mem_before_build = nvidia_mem_mib()
        mem_info_before_build = [int(x) for x in torch.cuda.mem_get_info()]
        env_cls = load_env_cls(task)
        t0 = time.perf_counter()
        env = env_cls(cfg=cfg, device=args.device, render_mode=None)
        build_seconds = time.perf_counter() - t0
        torch.cuda.synchronize()
        rec["env_build_seconds"] = round(build_seconds, 3)
        rec["env_device"] = str(env.device)
        rec["num_envs_actual"] = int(env.num_envs)
        rec["step_dt"] = float(env.step_dt)
        rec["physics_dt"] = float(env.physics_dt)
        rec["max_episode_length"] = int(env.max_episode_length)

        # PK persistent patch evidence (set inside MotionReferenceManager._initialize_robot_kinematics)
        rec["pk_joint_type_map_after_env_init"] = {str(k): v for k, v in pk_mjcf.JOINT_TYPE_MAP.items()}
        rec["pk_joint_type_map_key_types_after"] = sorted({type(k).__name__ for k in pk_mjcf.JOINT_TYPE_MAP})
        try:
            rec["pk_chain_joint_names"] = list(
                env.scene["motion_reference"]._robot_kinematics_chain.get_joint_parameter_names()
            )
        except Exception as exc:  # noqa: BLE001
            rec["pk_chain_joint_names_error"] = f"{type(exc).__name__}: {exc}"

        # ---- 5) compiled model / solver warning check ----
        mjm = env.sim.mj_model
        rec["compiled_model"] = {
            "nq": int(mjm.nq),
            "nv": int(mjm.nv),
            "nu": int(mjm.nu),
            "nbody": int(mjm.nbody),
            "njnt": int(mjm.njnt),
            "ngeom": int(mjm.ngeom),
            "nmesh": int(mjm.nmesh),
            "nq_3d": "not-an-attr" if not hasattr(mjm, "nq") else "ok",
            "opt": {
                "timestep": float(mjm.opt.timestep),
                "integrator": int(mjm.opt.integrator),
                "solver": int(mjm.opt.solver),
                "iterations": int(mjm.opt.iterations),
                "ls_iterations": int(mjm.opt.ls_iterations),
                "tolerance": float(mjm.opt.tolerance),
                "ls_tolerance": float(mjm.opt.ls_tolerance),
                "cone": int(mjm.opt.cone),
                "jacobian": int(mjm.opt.jacobian),
                "impratio": float(mjm.opt.impratio),
                "gravity": mjm.opt.gravity.tolist(),
                "ccd_iterations": int(mjm.opt.ccd_iterations),
            },
        }
        rec["solver_iterations_warning"] = {
            "warning": "mjlab Scene attach: Entity 'robot' non-default <option> iterations=50 not attached; parent default 100 used at scene compile. Simulation then applies cfg.sim.mujoco (iterations=10, ls_iterations=20, etc.).",
            "impact": "Final compiled model uses cfg.sim.mujoco values (see compiled_model.opt); ACP make_sim() sets iterations=10 explicitly. The XML option iterations=50 is not used by the env, matching the repo's explicit SimulationCfg (docs mention authors' MJCF 50 vs v1 keeps mjlab 10/20).",
            "final_iterations": int(mjm.opt.iterations),
            "final_ls_iterations": int(mjm.opt.ls_iterations),
            "final_timestep": float(mjm.opt.timestep),
        }

        # ---- 6) G1 robot verification ----
        robot = env.scene["robot"]
        robot_joint_names = list(robot.joint_names)
        rec["robot"] = {
            "class": f"{type(robot).__module__}.{type(robot).__qualname__}",
            "num_joints": int(robot.num_joints),
            "num_bodies": int(getattr(robot, "num_bodies", -1)),
            "joint_names": robot_joint_names,
            "num_actuator_groups": len(getattr(robot, "actuators", [])),
            "num_actuators": len(getattr(robot, "actuators", [])),
            "actuator_note": "Entity exposes 8 SharedDelayPdActuator groups (from acp_tracking_cfg PD configs) covering 23 joints; each BuiltinPdActuator adds 2 MuJoCo actuators (position+velocity) -> compiled nu=46.",
            "compiled_mj_actuators": int(mjm.nu),
            "actuator_classes": sorted({type(a).__name__ for a in getattr(robot, "actuators", [])}),
            "body_names_sample": list(getattr(robot, "body_names", []))[:8],
            "data_joint_pos_shape": list(as_np(robot.data.joint_pos).shape),
            "data_root_link_pos_shape": list(as_np(robot.data.root_link_pos_w).shape),
        }
        # compare with motion file joint order (first selected motion)
        if rec.get("subset_manifest"):
            file_joint_names = rec["subset_manifest"]["motions"][0]["joint_names"]
            rec["robot"]["motion_file_joint_names_match_exact"] = robot_joint_names == file_joint_names
            rec["robot"]["num_joints_matches_motion_file"] = len(robot_joint_names) == len(file_joint_names) == 23
            rec["robot"]["motion_file_joint_names"] = file_joint_names
            rec["robot"]["pk_chain_matches_robot"] = set(rec.get("pk_chain_joint_names", [])) == set(robot_joint_names)

        # ---- 7) terrain loading verification ----
        terrain = env.scene.terrain
        sub_cfgs = list(terrain.subterrain_specific_cfgs or [])
        origins = as_np(terrain.terrain_origins)
        env_origins = as_np(terrain.env_origins)
        subset_meta = yaml.safe_load((Path(rec["subset_dir_used"]) / "metadata.yaml").read_text())
        terrains_yaml = subset_meta["terrains"]
        terrain_rows = []
        for r in range(origins.shape[0]):
            for c in range(origins.shape[1]):
                idx_cfg = r * origins.shape[1] + c
                if idx_cfg >= len(sub_cfgs):
                    break
                sc = sub_cfgs[idx_cfg]
                difficulty = float(getattr(sc, "difficulty", 0.0))
                tidx = int(min(max(difficulty * len(terrains_yaml), 0), len(terrains_yaml) - 1))
                entry = terrains_yaml[tidx]
                terrain_rows.append(
                    {
                        "row": r,
                        "col": c,
                        "difficulty": difficulty,
                        "terrain_idx": tidx,
                        "terrain_id": int(entry["terrain_id"]),
                        "origin": origins[r, c].tolist(),
                        "terrain_file": entry["terrain_file"],
                        "terrain_geoms": entry["terrain_geoms"],
                        "subclass": type(sc).__name__,
                    }
                )
        # count model terrain geoms
        terr_body_id = -1
        terrain_geom_count = None
        try:
            import mujoco

            terr_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "terrain")
            if terr_body_id < 0:
                for bid in range(mjm.nbody):
                    bn = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                    if "terrain" in bn:
                        terr_body_id = bid
                        break
            if terr_body_id >= 0:
                terrain_geom_count = int((mjm.geom_bodyid == terr_body_id).sum())
        except Exception as exc:  # noqa: BLE001
            rec["terrain_geom_count_error"] = f"{type(exc).__name__}: {exc}"
        expected_prims = sum(t["num_primitives"] or 0 for t in rec["subset_manifest"]["terrains"]) if rec.get("subset_manifest") else None
        rec["terrain"] = {
            "class": f"{type(terrain).__module__}.{type(terrain).__qualname__}",
            "terrain_origins_shape": list(origins.shape),
            "env_origins_shape": list(env_origins.shape),
            "env_origins": env_origins.tolist(),
            "num_subterrain_cfgs": len(sub_cfgs),
            "rows": terrain_rows,
            "terrain_body_id": terr_body_id,
            "model_terrain_geom_count": terrain_geom_count,
            "expected_primitive_geoms_from_selected_yaml": expected_prims,
            "all_built_terrain_ids": sorted({x["terrain_id"] for x in terrain_rows}),
            "all_built_files_exist": all(
                (Path(rec["subset_dir_used"]) / x["terrain_file"]).is_file()
                and (Path(rec["subset_dir_used"]) / x["terrain_geoms"]).is_file()
                for x in terrain_rows
            ),
            "terrain_loaded_geoms_ok": bool(
                terrain_geom_count is not None and expected_prims is not None and terrain_geom_count >= expected_prims and expected_prims > 0
            ),
        }

        # ---- 8) motion reference + contact sidecars verification ----
        mref = env.scene["motion_reference"]
        mbuf = next(iter(mref.motion_buffers.values()))
        motion_files = [str(p) for p in mbuf._all_motion_files]
        motion_terrain_ids = [int(x) for x in as_np(mbuf._all_motion_terrain_ids).astype(int).tolist()]
        selectable = as_np(mbuf._all_motion_num_selectable_origins)
        rec["motion_reference"] = {
            "class": f"{type(mref).__module__}.{type(mref).__qualname__}",
            "buffer_class": f"{type(mbuf).__module__}.{type(mbuf).__qualname__}",
            "num_trajectories": int(mbuf.num_trajectories),
            "motion_files": motion_files,
            "motion_terrain_ids": motion_terrain_ids,
            "sim_joint_names": list(mref.sim_joint_names),
            "sim_joint_names_match_robot": list(mref.sim_joint_names) == robot_joint_names,
            "selectable_origins_per_motion": selectable.tolist(),
            "all_motions_have_origins": bool((selectable > 0).all()),
            "all_motion_terrain_ids_built": set(motion_terrain_ids).issubset(set(rec["terrain"]["all_built_terrain_ids"])),
            "all_motion_files_exist": all(Path(p).is_file() for p in motion_files),
            "all_contact_sidecars_exist": all(Path(p).with_name(Path(p).stem + ".contacts.npz").is_file() for p in motion_files),
            "reference_frame_link_pos_w_shape": list(as_np(mref.reference_frame.link_pos_w).shape),
            "reference_frame_link_quat_w_shape": list(as_np(mref.reference_frame.link_quat_w).shape),
            "pk_joint_order_sim_to_pk": as_np(mref._joint_order_sim_to_pk).astype(int).tolist(),
        }
        # sidecar audit for selected motions
        sidecar_audit = []
        for mp, tid in zip(motion_files, motion_terrain_ids):
            mp = Path(mp)
            cp = mp.with_name(mp.stem + ".contacts.npz")
            with np.load(mp) as z, np.load(cp) as c:
                m_frames = int(z["joint_pos"].shape[0])
                c_frames = int(c["contact_flag"].shape[0])
                body_names = [str(x) for x in c["body_names"]]
                flags = c["contact_flag"]
                pos = c["contact_pos_w"]
                sidecar_audit.append(
                    {
                        "motion_file": str(mp),
                        "contacts_file": str(cp),
                        "motion_frames": m_frames,
                        "contact_frames": c_frames,
                        "framerate_motion": float(z["framerate"]) if "framerate" in z else None,
                        "framerate_contacts": float(c["framerate"]) if "framerate" in c else None,
                        "joint_names_match_robot": [str(x) for x in z["joint_names"]] == robot_joint_names,
                        "body_names_match_contact_bodies": body_names == list(CONTACT_BODIES),
                        "contact_flag_shape": list(flags.shape),
                        "contact_pos_shape": list(pos.shape),
                        "contact_finite": bool(np.isfinite(pos).all()),
                        "frames_match": m_frames == c_frames,
                        "contact_frames_per_body": flags.sum(axis=0).astype(int).tolist(),
                    }
                )
        rec["motion_reference"]["sidecar_audit"] = sidecar_audit
        rec["motion_reference"]["sidecars_ok"] = all(
            x["frames_match"]
            and x["joint_names_match_robot"]
            and x["body_names_match_contact_bodies"]
            and x["contact_finite"]
            and x["contact_flag_shape"][1] == len(CONTACT_BODIES)
            for x in sidecar_audit
        )

        # ---- 9) command / contact table verification helpers ----
        contacts_term = env.command_manager.get_term("acp_reference_contacts")
        goal_term = env.command_manager.get_term("acp_goal")
        rec["commands"] = {
            "active_terms": list(getattr(env.command_manager, "active_terms", [])),
            "contacts_class": f"{type(contacts_term).__module__}.{type(contacts_term).__qualname__}",
            "goal_class": f"{type(goal_term).__module__}.{type(goal_term).__qualname__}",
            "lookahead_s": float(contacts_term.cfg.lookahead_s),
            "require_full_clip": bool(contacts_term.cfg.require_full_clip),
            "allow_label_collision_mismatch": bool(contacts_term.cfg.allow_label_collision_mismatch),
            "max_clip_length_s": float(contacts_term.max_clip_length_s),
            "table_num_frames": as_np(contacts_term.table_num_frames).astype(int).tolist(),
            "table_fps": as_np(contacts_term.table_fps).tolist(),
            "table_flag_shape": list(as_np(contacts_term.table_flag).shape),
            "table_valid_shape": list(as_np(contacts_term.table_valid).shape),
            "table_pos_w_shape": list(as_np(contacts_term.table_pos_w).shape),
            "goal_command_shape": list(as_np(goal_term.command).shape) if hasattr(goal_term, "command") else None,
        }

        # ---- 10) spaces, action manager, observation manager ----
        rec["spaces"] = {
            "observation_space": describe_space(env.observation_space),
            "single_observation_space": describe_space(env.single_observation_space),
            "action_space": describe_space(env.action_space),
            "single_action_space": describe_space(env.single_action_space),
            "observation_manager": {
                "active_terms": {g: list(v) for g, v in env.observation_manager.active_terms.items()},
                "group_obs_dim": {
                    g: (list(d) if isinstance(d, tuple) else d) for g, d in env.observation_manager.group_obs_dim.items()
                },
                "group_obs_term_dim": {
                    g: [[list(x) if isinstance(x, tuple) else x for x in ds] for ds in dims]
                    for g, dims in env.observation_manager.group_obs_term_dim.items()
                },
                "group_obs_concatenate": dict(env.observation_manager.group_obs_concatenate),
            },
            "action_manager": {
                "total_action_dim": int(env.action_manager.total_action_dim),
                "active_terms": list(getattr(env.action_manager, "active_terms", [])),
                "term_names": list(getattr(env.action_manager, "_term_names", []) or getattr(env.action_manager, "active_terms", [])),
            },
        }

        # ---- 11) wrapper (training path) and reset ----
        wrapper_cls = load_vecenv_cls(task)
        t0 = time.perf_counter()
        vec_env = wrapper_cls(
            env,
            policy_group=agent_cfg.policy_observation_group,
            critic_group=agent_cfg.critic_observation_group,
        )
        wrapper_seconds = time.perf_counter() - t0
        torch.cuda.synchronize()
        rec["wrapper"] = {
            "class": f"{type(vec_env).__module__}.{type(vec_env).__qualname__}",
            "init_seconds_including_first_reset": round(wrapper_seconds, 3),
            "num_envs": int(vec_env.num_envs),
            "num_obs": int(vec_env.num_obs),
            "num_critic_obs": int(vec_env.num_critic_obs) if vec_env.num_critic_obs is not None else None,
            "num_actions": int(vec_env.num_actions),
            "max_episode_length": int(vec_env.max_episode_length),
            "observation_space": describe_space(vec_env.observation_space),
            "action_space": describe_space(vec_env.action_space),
            "obs_format": {k: {t: list(d) for t, d in v.items()} for k, v in vec_env.get_obs_format().items()},
        }

        obs_reset = env.obs_buf  # set by env.reset() inside wrapper __init__
        rec["reset"] = {
            "obs_summary": obs_summary(obs_reset),
            "all_finite": obs_all_finite(obs_reset),
        }
        if is_depth:
            rec["reset"]["depth"] = depth_summary(obs_reset)
            cam = env.scene["camera"]
            rec["camera_sensor"] = {
                "class": f"{type(cam).__module__}.{type(cam).__qualname__}",
                "cfg_data_types": list(getattr(cam.cfg, "data_types", [])),
                "cfg_data_histories": dict(getattr(cam.cfg, "data_histories", {})),
                "cfg_update_period": getattr(cam.cfg, "update_period", None),
                "output_keys": list(getattr(cam._camera_data, "output", {}).keys())
                if getattr(cam, "_camera_data", None) is not None
                else None,
                "image_shape": getattr(getattr(cam, "_camera_data", None), "image_shape", None),
            }
            try:
                out = cam._camera_data.output
                rec["camera_sensor"]["output_shapes"] = {
                    k: [list(v.shape) if hasattr(v, "shape") else type(v).__name__ for v in [out[k]]][0]
                    for k in out.keys()
                }
                for key in ("distance_to_image_plane", "distance_to_image_plane_noised", "distance_to_image_plane_noised_history"):
                    if key in out:
                        rec["camera_sensor"][key] = arr_stats(out[key])
            except Exception as exc:  # noqa: BLE001
                rec["camera_sensor"]["output_error"] = f"{type(exc).__name__}: {exc}"

        # record legal_starts / reset diagnostics after reset
        if hasattr(env, "legal_starts"):
            ls = env.legal_starts
            rec["legal_starts"] = {
                "num_clips": int(ls.num_clips),
                "total_frames_measured": int(ls.depth.numel()),
                "illegal_frames": int((~ls.legal).sum().item()),
                "illegal_fraction": float((~ls.legal).float().mean().item()),
                "clips_without_legal_start": int(ls.dead_clip.sum().item()),
                "illegal_clips": ls.illegal_clips,
            }
        if hasattr(env, "legal_start_stats"):
            rec["legal_start_stats"] = as_np(env.legal_start_stats).tolist()
        if hasattr(env, "reset_penetration_stats"):
            rec["reset_penetration_stats"] = as_np(env.reset_penetration_stats).tolist()

        # ---- helpers for assignment / pair validation ----
        def tensor_list(x):
            a = as_np(x)
            return a.astype(int).tolist() if a is not None else None

        n_envs = env.num_envs
        env_ids = torch.arange(n_envs, dtype=torch.long, device=env.device)
        built_terrain_ids = set(rec["terrain"]["all_built_terrain_ids"])
        terrain_row_by_tid = {r["terrain_id"]: r for r in rec["terrain"]["rows"]}
        assigned_ids = mbuf.env_ids_to_assigned_ids(env_ids)

        def assignment_state(step_label: str) -> dict:
            motion_ids = tensor_list(mbuf._assigned_env_motion_selection[assigned_ids])
            start_times = as_np(mbuf._motion_buffer_start_time_s[assigned_ids]).tolist()
            env_origins_m = mbuf._get_motion_based_origin(mref.env_origins, env_ids)
            origins_m = as_np(env_origins_m)
            # reference frame (N, 1, num_links, 3/4) and pelvis index
            lpos = as_np(mref.reference_frame.link_pos_w)
            lquat = as_np(mref.reference_frame.link_quat_w)
            pelvis_idx = list(mref.cfg.link_of_interests).index("pelvis")
            per_env = []
            for e in range(n_envs):
                mid = int(motion_ids[e])
                mp = Path(motion_files[mid])
                tid = int(motion_terrain_ids[mid])
                cp = mp.with_name(mp.stem + ".contacts.npz")
                row = terrain_row_by_tid.get(tid)
                # current sidecar frame from command term for this env
                try:
                    frame = int(tensor_list(contacts_term.frame_index)[e])
                    motion_time = float(as_np(contacts_term.motion_time)[e])
                except Exception:  # noqa: BLE001
                    frame, motion_time = None, None
                sidecar_flags = None
                ref_pos_diff = None
                ref_quat_diff = None
                direct_flag_match = None
                sidecar_pos_match = None
                if mp.is_file() and cp.is_file() and frame is not None:
                    with np.load(mp) as z, np.load(cp) as c:
                        T = int(c["contact_flag"].shape[0])
                        f = max(0, min(frame, T - 1))
                        sidecar_flags = c["contact_flag"][f].astype(bool)
                        table_flag_env = as_np(contacts_term.table_flag[mid, f]).astype(bool)
                        direct_flag_match = bool((sidecar_flags == table_flag_env).all())
                        # reference base pose vs file base_pos_w[frame] + assigned origin
                        try:
                            exp_pos = np.asarray(z["base_pos_w"][f], dtype=np.float64) + origins_m[e]
                            got_pos = lpos[e, 0, pelvis_idx].astype(np.float64)
                            ref_pos_diff = float(np.abs(exp_pos - got_pos).max())
                        except Exception:  # noqa: BLE001
                            ref_pos_diff = None
                        try:
                            exp_q = np.asarray(z["base_quat_w"][f], dtype=np.float64)
                            got_q = lquat[e, 0, pelvis_idx].astype(np.float64)
                            # compare up to sign
                            ref_quat_diff = float(min(np.abs(exp_q - got_q).max(), np.abs(exp_q + got_q).max()))
                        except Exception:  # noqa: BLE001
                            ref_quat_diff = None
                origin_matches = None
                if row is not None:
                    origin_matches = bool(np.allclose(origins_m[e], np.asarray(row["origin"]), atol=1e-4))
                valid_contact_file = cp.is_file()
                per_env.append(
                    {
                        "env": e,
                        "motion_id": mid,
                        "motion_file": str(mp),
                        "terrain_id": tid,
                        "terrain_is_built": tid in built_terrain_ids,
                        "terrain_row_origin_matches": origin_matches,
                        "contact_file_exists": valid_contact_file,
                        "frame_index": frame,
                        "motion_time": motion_time,
                        "motion_start_time_s": float(start_times[e]) if start_times else None,
                        "assigned_origin": origins_m[e].tolist(),
                        "table_flag_matches_sidecar": direct_flag_match,
                        "sidecar_ref_contact_flag_count": int(sidecar_flags.sum()) if sidecar_flags is not None else None,
                        "ref_base_pos_max_abs_diff": ref_pos_diff,
                        "ref_base_quat_max_abs_diff": ref_quat_diff,
                    }
                )
            ok_pairs = all(
                x["terrain_is_built"] and x["contact_file_exists"] and x["terrain_row_origin_matches"] is True
                and x["table_flag_matches_sidecar"] is not False
                for x in per_env
            )
            return {"label": step_label, "envs": per_env, "all_pairs_valid": bool(ok_pairs)}

        assign_reset = assignment_state("reset")
        rec["assignment_reset"] = assign_reset

        # tables vs sidecars for all selected motions (loaded by AcpReferenceContacts._build_tables)
        table_check = []
        for i, mp in enumerate(motion_files):
            cp = Path(mp).with_name(Path(mp).stem + ".contacts.npz")
            with np.load(cp) as c:
                flag = c["contact_flag"].astype(bool)
            T = flag.shape[0]
            table_flag = as_np(contacts_term.table_flag[i, :T]).astype(bool)
            table_valid = as_np(contacts_term.table_valid[i, :T]).astype(bool)
            table_check.append(
                {
                    "motion_id": i,
                    "motion_file": mp,
                    "sidecar_frames": T,
                    "table_num_frames": int(tensor_list(contacts_term.table_num_frames)[i]),
                    "flag_exact_match": bool((flag == table_flag).all()),
                    "valid_frames": int(table_valid.sum()),
                }
            )
        rec["command_table_check"] = table_check

        # ---- 12) run control steps ----
        num_actions = int(env.action_manager.total_action_dim)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 1000)
        actions_log = []
        step_records = []
        reset_events = []
        qpos0 = None
        qvel0 = None
        max_qpos_delta = 0.0
        max_qvel_delta = 0.0
        total_reward = torch.zeros((n_envs,), device=env.device)
        reward_finite_all = True
        obs_finite_all = True
        physics_finite_all = True
        contact_found_max = 0
        contact_force_max = 0.0
        unique_motions_seen = set()
        unique_terrain_ids_seen = set()
        invalid_assignment_steps = []
        done_events_total = 0
        depth_stats_steps = []
        t_steps0 = time.perf_counter()
        if rec.get("subset_manifest"):
            unique_motions_seen.update(x["motion_id"] for x in assign_reset["envs"])
            unique_terrain_ids_seen.update(x["terrain_id"] for x in assign_reset["envs"])

        for step in range(1, args.steps + 1):
            actions = (torch.randn((n_envs, num_actions), generator=gen, dtype=torch.float32) * 0.05).to(env.device)
            t_s = time.perf_counter()
            obs_policy, rewards, dones, extras = vec_env.step(actions)
            torch.cuda.synchronize()
            step_seconds = time.perf_counter() - t_s
            if step == 1:
                actions_log.append(actions.detach().cpu().numpy().tolist())
            obs_now = env.obs_buf
            rew_t = as_np(rewards)
            term_np = as_np(env.reset_terminated).astype(bool) if hasattr(env, "reset_terminated") else None
            trunc_np = as_np(env.reset_time_outs).astype(bool) if hasattr(env, "reset_time_outs") else None
            dones_np = as_np(dones).astype(bool)
            qpos = as_np(env.sim.data.qpos).reshape(n_envs, -1)
            qvel = as_np(env.sim.data.qvel).reshape(n_envs, -1)
            if qpos0 is None:
                qpos0 = qpos.copy()
                qvel0 = qvel.copy()
            dq = float(np.abs(qpos - qpos0).max())
            dv = float(np.abs(qvel - qvel0).max())
            max_qpos_delta = max(max_qpos_delta, dq)
            max_qvel_delta = max(max_qvel_delta, dv)
            finite_obs = obs_all_finite(obs_now)
            finite_rew = bool(rew_t is not None and np.isfinite(rew_t).all())
            finite_phys = bool(np.isfinite(qpos).all() and np.isfinite(qvel).all())
            obs_finite_all = obs_finite_all and finite_obs
            reward_finite_all = reward_finite_all and finite_rew
            physics_finite_all = physics_finite_all and finite_phys
            total_reward += torch.as_tensor(rewards, dtype=torch.float32, device=env.device).reshape(n_envs, -1).sum(-1)
            # contacts via ContactData
            cont_rec = {}
            try:
                cs = env.scene["acp_contact_points"]
                cd = cs.data
                found = as_np(cd.found)
                force = as_np(cd.force)
                if found is not None:
                    contact_found_max = max(contact_found_max, int((found > 0).sum()))
                if force is not None and force.size:
                    contact_force_max = max(contact_force_max, float(np.abs(force).max()))
                cont_rec = {
                    "found_shape": list(found.shape) if found is not None else None,
                    "found_count": int((found > 0).sum()) if found is not None else None,
                    "force_max_abs": float(np.abs(force).max()) if force is not None and force.size else None,
                    "force_finite": bool(np.isfinite(force).all()) if force is not None else None,
                }
            except Exception as exc:  # noqa: BLE001
                cont_rec = {"error": f"{type(exc).__name__}: {exc}"}
            # assignment validation at every step (including auto-reset envs)
            st = assignment_state(f"step_{step}")
            if not st["all_pairs_valid"]:
                invalid_assignment_steps.append(step)
            for x in st["envs"]:
                unique_motions_seen.add(x["motion_id"])
                unique_terrain_ids_seen.add(x["terrain_id"])
            if dones_np.any():
                done_events_total += int(dones_np.sum())
                reset_events.append(
                    {
                        "step": step,
                        "dones": [int(i) for i in np.nonzero(dones_np)[0]],
                        "terminated": [int(i) for i in np.nonzero(term_np)[0]] if term_np is not None else None,
                        "truncated": [int(i) for i in np.nonzero(trunc_np)[0]] if trunc_np is not None else None,
                    }
                )
            depth_info = depth_summary(obs_now) if is_depth else None
            if is_depth and step in (1, 5, args.steps):
                depth_stats_steps.append({"step": step, **depth_info})
            if step in (1, 2, 5, 10, 25, 50, 75, 100, args.steps):
                qpos_mean = qpos.mean(axis=0)
                step_records.append(
                    {
                        "step": step,
                        "step_seconds": round(step_seconds, 4),
                        "reward_shape": list(rew_t.shape) if rew_t is not None else None,
                        "reward_mean": float(rew_t.mean()) if rew_t is not None and rew_t.size else None,
                        "reward_min": float(rew_t.min()) if rew_t is not None and rew_t.size else None,
                        "reward_max": float(rew_t.max()) if rew_t is not None and rew_t.size else None,
                        "dones_count": int(dones_np.sum()),
                        "terminated_count": int(term_np.sum()) if term_np is not None else None,
                        "truncated_count": int(trunc_np.sum()) if trunc_np is not None else None,
                        "obs_finite": finite_obs,
                        "reward_finite": finite_rew,
                        "physics_finite": finite_phys,
                        "qpos_time": float(as_np(env.sim.data.time).reshape(-1)[0]) if as_np(env.sim.data.time) is not None else None,
                        "episode_length_buf": tensor_list(env.episode_length_buf),
                        "qpos_base_pos": qpos[:, :3].tolist(),
                        "qvel_root_lin": qvel[:, :3].tolist(),
                        "qpos_abs_max": float(np.abs(qpos).max()),
                        "qvel_abs_max": float(np.abs(qvel).max()),
                        "qpos_delta_from_reset_max": dq,
                        "qvel_delta_from_reset_max": dv,
                        "contacts": cont_rec,
                        "assignment_all_valid": st["all_pairs_valid"],
                        "depth": depth_info if is_depth else None,
                    }
                )
        steps_seconds = time.perf_counter() - t_steps0
        rec["steps"] = {
            "count": args.steps,
            "wall_seconds": round(steps_seconds, 3),
            "ms_per_step": round(1000.0 * steps_seconds / max(args.steps, 1), 2),
            "records": step_records,
            "done_events_total": done_events_total,
            "reset_events": reset_events,
            "invalid_assignment_steps": invalid_assignment_steps,
            "unique_motions_seen": sorted(unique_motions_seen),
            "unique_terrain_ids_seen": sorted(unique_terrain_ids_seen),
            "assignment_all_valid_every_step": len(invalid_assignment_steps) == 0,
            "obs_finite_all_steps": obs_finite_all,
            "reward_finite_all_steps": reward_finite_all,
            "physics_finite_all_steps": physics_finite_all,
            "max_qpos_delta_from_reset": max_qpos_delta,
            "max_qvel_delta_from_reset": max_qvel_delta,
            "physics_changed": bool(max_qpos_delta > 1e-6 and max_qvel_delta > 1e-6),
            "contact_found_max": contact_found_max,
            "contact_force_max_abs": contact_force_max,
            "total_reward_per_env": as_np(total_reward).tolist(),
            "actions_stats": {
                "shape": [n_envs, num_actions],
                "first_step_min": float(as_np(torch.tensor(actions_log[0])).min()) if actions_log else None,
                "first_step_max": float(as_np(torch.tensor(actions_log[0])).max()) if actions_log else None,
                "first_step_row0": actions_log[0][0] if actions_log else None,
                "generator_seed": seed + 1000,
            },
        }
        if is_depth:
            rec["steps"]["depth_snapshots"] = depth_stats_steps
        if "actions" in dir() and hasattr(env.action_manager, "action"):
            try:
                rec["last_action_buffer"] = {
                    "shape": list(as_np(env.action_manager.action).shape),
                    "matches_last_input_max_abs_diff": float(
                        np.abs(as_np(env.action_manager.action) - as_np(actions)).max()
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                rec["last_action_buffer_error"] = f"{type(exc).__name__}: {exc}"

        # ---- 12b) explicit partial reset (training runner resets subsets) ----
        assign_before_partial = assignment_state("before_partial_reset")
        partial_ids = torch.tensor([0, n_envs - 1], dtype=torch.long, device=env.device)
        t_pr = time.perf_counter()
        obs_partial, _ = env.reset(env_ids=partial_ids)
        torch.cuda.synchronize()
        partial_seconds = time.perf_counter() - t_pr
        assign_partial = assignment_state("partial_reset")
        rec["partial_reset"] = {
            "env_ids": partial_ids.detach().cpu().tolist(),
            "seconds": round(partial_seconds, 4),
            "obs_shapes": {k: (list(v.shape) if hasattr(v, "shape") else {kk: list(vv.shape) for kk, vv in v.items()})
                           for k, v in obs_partial.items()},
            "obs_all_finite": obs_all_finite(obs_partial),
            "motions_before": [x["motion_id"] for x in assign_before_partial["envs"]],
            "motions_after": [x["motion_id"] for x in assign_partial["envs"]],
            "assignment": assign_partial,
        }
        if is_depth:
            rec["partial_reset"]["depth"] = depth_summary(obs_partial)

        # ---- 12c) auto-reset probe: larger deterministic actions until at least one done/reset ----
        auto_events = []
        auto_steps = 0
        auto_invalid_steps = []
        auto_finite = True
        gen2 = torch.Generator(device="cpu")
        gen2.manual_seed(seed + 5000)
        if args.trigger_auto_reset_steps > 0:
            for j in range(1, args.trigger_auto_reset_steps + 1):
                a_big = (torch.randn((n_envs, num_actions), generator=gen2, dtype=torch.float32) * args.trigger_action_scale).to(env.device)
                o_b, r_b, term_b, trunc_b, _ = env.step(a_big)
                torch.cuda.synchronize()
                auto_steps = j
                auto_finite = auto_finite and obs_all_finite(env.obs_buf)
                tn = as_np(term_b).astype(bool)
                qn = as_np(trunc_b).astype(bool)
                dn = tn | qn
                st = assignment_state(f"auto_probe_step_{j}")
                if not st["all_pairs_valid"]:
                    auto_invalid_steps.append(j)
                if dn.any():
                    auto_events.append(
                        {
                            "step": j,
                            "action_scale": args.trigger_action_scale,
                            "dones": [int(i) for i in np.nonzero(dn)[0]],
                            "terminated": [int(i) for i in np.nonzero(tn)[0]],
                            "truncated": [int(i) for i in np.nonzero(qn)[0]],
                            "assignment": st,
                        }
                    )
                    break
        rec["auto_reset_probe"] = {
            "steps_run": auto_steps,
            "max_steps": args.trigger_auto_reset_steps,
            "action_scale": args.trigger_action_scale,
            "triggered": len(auto_events) > 0,
            "events": auto_events,
            "invalid_assignment_steps": auto_invalid_steps,
            "obs_finite": auto_finite,
        }

        # ---- 13) final assignment + CUDA memory ----
        assign_final = assignment_state("final")
        rec["assignment_final"] = assign_final
        torch.cuda.synchronize()
        mem_info_final = [int(x) for x in torch.cuda.mem_get_info()]
        rec["cuda_memory"] = {
            "torch_mem_get_info_before_build_free_total": mem_info_before_build,
            "torch_mem_get_info_final_free_total": mem_info_final,
            "nvidia_smi_used_delta_MiB": (nvidia_mem_mib() - gpu_mem_before_build) if gpu_mem_before_build is not None else None,
            "torch_allocator_note": "Warp/mujoco_warp allocates directly via CUDA runtime outside torch caching allocator; nvidia-smi delta is the meaningful GPU footprint measure.",
            "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
            "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
            "torch_max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "torch_max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "torch_allocated_GiB": round(torch.cuda.memory_allocated() / 2**30, 3),
            "torch_reserved_GiB": round(torch.cuda.memory_reserved() / 2**30, 3),
            "torch_max_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "torch_max_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "nvidia_smi_used_before_build_MiB": gpu_mem_before_build,
            "nvidia_smi_used_after_MiB": nvidia_mem_mib(),
            "device_name": torch.cuda.get_device_name(0),
        }

        # ---- 14) checks ----
        expected_policy_dim = 468 if not is_depth else None
        checks = {
            "g1_23_joints": rec["robot"]["num_joints"] == 23 and len(robot_joint_names) == 23,
            "g1_joint_order_matches_motion": rec["robot"].get("motion_file_joint_names_match_exact", False) is True,
            "pk_critical_joint_type_map_int_keys": all(isinstance(k, int) for k in pk_mjcf.JOINT_TYPE_MAP),
            "pk_chain_joint_names_match_g1": rec["robot"].get("pk_chain_matches_robot", False) is True,
            "terrain_built_and_loaded": rec["terrain"]["terrain_loaded_geoms_ok"]
            and rec["terrain"]["all_built_files_exist"]
            and len(rec["terrain"]["rows"]) == len(rec["subset_manifest"]["terrains"]),
            "motions_and_contacts_loaded": rec["motion_reference"]["all_motion_files_exist"]
            and rec["motion_reference"]["all_contact_sidecars_exist"]
            and rec["motion_reference"]["all_motions_have_origins"]
            and rec["motion_reference"]["all_motion_terrain_ids_built"]
            and rec["motion_reference"]["sidecars_ok"],
            "command_tables_match_sidecars": all(x["flag_exact_match"] for x in table_check),
            "reset_pairs_valid": assign_reset["all_pairs_valid"] is True,
            "reset_all_finite": rec["reset"]["all_finite"] is True,
            "spaces_and_dims": rec["spaces"]["action_manager"]["total_action_dim"] == 23
            and describe_space(env.single_action_space).get("shape") == [23]
            and describe_space(env.single_observation_space).get("spaces", {}).get("planner", {}).get("shape") == [561]
            and describe_space(env.single_observation_space).get("spaces", {}).get("critic", {}).get("shape") == [353]
            and (
                describe_space(env.single_observation_space).get("spaces", {}).get("policy", {}).get("shape") == [expected_policy_dim]
                if not is_depth
                else (
                    describe_space(env.single_observation_space).get("spaces", {}).get("policy", {}).get("class")
                    in ("Dict", "DictSpace")
                    and describe_space(env.single_observation_space)
                    .get("spaces", {})
                    .get("policy", {})
                    .get("spaces", {})
                    .get("depth_image", {})
                    .get("shape")
                    == [8, 20, 30]
                )
            ),
            "wrapper_contract": rec["wrapper"]["num_envs"] == n_envs
            and rec["wrapper"]["num_actions"] == 23
            and rec["wrapper"]["num_obs"] > 0
            and (rec["wrapper"]["num_critic_obs"] or 0) > 0,
            "steps_ran": len(step_records) > 0 and step_records[-1]["step"] == args.steps,
            "obs_reward_physics_finite_all_steps": obs_finite_all and reward_finite_all and physics_finite_all,
            "physics_changed_on_cuda": rec["steps"]["physics_changed"]
            and str(env.device).startswith("cuda")
            and rec["cuda_memory"]["torch_max_allocated_bytes"] > 0,
            "all_assignments_valid_every_step": rec["steps"]["assignment_all_valid_every_step"],
            "partial_reset_pairs_valid": rec["partial_reset"]["assignment"]["all_pairs_valid"] is True
            and rec["partial_reset"]["obs_all_finite"] is True,
            "auto_reset_probe_valid": (not rec["auto_reset_probe"]["triggered"])
            or (
                len(rec["auto_reset_probe"]["invalid_assignment_steps"]) == 0
                and rec["auto_reset_probe"]["obs_finite"] is True
            ),
            "both_reset_and_steps_cuda": rec["cuda_memory"]["torch_allocated_bytes"] > 0,
        }
        if is_depth:
            dep = rec["reset"].get("depth", {})
            dep_steps = [d for d in depth_stats_steps if d.get("present")]
            checks["depth_obs_shape_8x20x30"] = dep.get("present") is True and dep.get("shape") == [n_envs, 8, 20, 30]
            checks["depth_obs_finite_unit_interval"] = dep.get("finite") is True and dep.get("in_unit_interval_tol_1e-4") is True
            checks["depth_obs_nontrivial_values"] = bool(dep.get("std", 0.0) > 0.0 and dep.get("distinct_values", 0) > 1)
            checks["depth_obs_camera_sensor_present"] = "camera" in env.scene.sensors and rec.get("camera_sensor") is not None
            checks["depth_steps_present"] = len(dep_steps) >= 2
        rec["checks"] = checks
        rec["ok"] = all(bool(v) for v in checks.values())
        rec["status"] = "ok" if rec["ok"] else "failed_checks"

        # cleanup
        try:
            vec_env.close()
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        rec["ok"] = False

    out_path.write_text(json.dumps(rec, indent=2, default=str, allow_nan=False) + "\n")
    txt_path = out_path.with_suffix(".txt")
    lines = [
        f"E10 {rec['task']} {rec['timestamp']}",
        f"python={rec.get('python')} mode={rec['mode']} num_envs={rec.get('num_envs_actual', args.num_envs)} steps={args.steps} seed={args.seed}",
        f"status={rec.get('status')} ok={rec.get('ok')}",
    ]
    if rec.get("error"):
        lines.append("ERROR: " + rec["error"])
        lines.append(rec.get("traceback", ""))
    else:
        lines.append(f"dataset={rec.get('subset_dir_used')} full_dataset_audit={json.dumps(rec.get('full_dataset_audit'))}")
        lines.append(f"subset={json.dumps({k: rec['subset_manifest'][k] for k in ('terrain_ids','num_terrains','num_motions','total_frames') if rec.get('subset_manifest')})}")
        lines.append(f"env_build_seconds={rec.get('env_build_seconds')} wrapper_init_seconds={rec.get('wrapper',{}).get('init_seconds_including_first_reset')}")
        lines.append(f"compiled_model={json.dumps(rec.get('compiled_model',{}))}")
        lines.append(f"robot joints={rec.get('robot',{}).get('num_joints')} match_motion={rec.get('robot',{}).get('motion_file_joint_names_match_exact')} actuators={rec.get('robot',{}).get('num_actuators')}")
        lines.append(f"terrain={json.dumps({k: rec['terrain'][k] for k in ('terrain_origins_shape','env_origins','all_built_terrain_ids','model_terrain_geom_count','expected_primitive_geoms_from_selected_yaml','terrain_loaded_geoms_ok')})}")
        lines.append(f"motion_reference={json.dumps({k: rec['motion_reference'][k] for k in ('num_trajectories','motion_terrain_ids','selectable_origins_per_motion','all_motions_have_origins','all_motion_terrain_ids_built','all_motion_files_exist','all_contact_sidecars_exist','sidecars_ok')})}")
        lines.append(f"commands={json.dumps(rec.get('commands'))}")
        lines.append(f"spaces={json.dumps(rec.get('spaces',{}).get('single_observation_space'))} action={json.dumps(rec.get('spaces',{}).get('single_action_space'))}")
        lines.append(f"wrapper={json.dumps({k: rec['wrapper'][k] for k in ('class','num_envs','num_obs','num_critic_obs','num_actions')})}")
        lines.append(f"reset_all_finite={rec.get('reset',{}).get('all_finite')} obs={json.dumps(rec.get('reset',{}).get('obs_summary'))}")
        if is_depth:
            lines.append(f"reset_depth={json.dumps(rec.get('reset',{}).get('depth'))}")
            lines.append(f"camera_sensor={json.dumps(rec.get('camera_sensor'))}")
            lines.append(f"depth_snapshots={json.dumps(rec.get('steps',{}).get('depth_snapshots'))}")
        lines.append(f"assignment_reset={json.dumps(rec.get('assignment_reset'))}")
        lines.append(f"steps_summary={json.dumps({k: rec.get('steps',{}).get(k) for k in ('count','wall_seconds','ms_per_step','done_events_total','reset_events','invalid_assignment_steps','unique_motions_seen','unique_terrain_ids_seen','obs_finite_all_steps','reward_finite_all_steps','physics_finite_all_steps','max_qpos_delta_from_reset','max_qvel_delta_from_reset','physics_changed','contact_found_max','contact_force_max_abs','total_reward_per_env')})}")
        lines.append(f"step_records={json.dumps(rec.get('steps',{}).get('records'))}")
        lines.append(f"partial_reset={json.dumps({k: rec['partial_reset'][k] for k in ('env_ids','seconds','obs_all_finite','motions_before','motions_after')})} valid={rec['partial_reset']['assignment']['all_pairs_valid']}")
        lines.append(f"auto_reset_probe={json.dumps({k: rec['auto_reset_probe'][k] for k in ('steps_run','triggered','invalid_assignment_steps','obs_finite')})}")
        lines.append(f"solver_iterations_warning={json.dumps(rec.get('solver_iterations_warning'))}")
        lines.append(f"cuda_memory={json.dumps(rec.get('cuda_memory'))}")
        lines.append(f"checks={json.dumps(rec.get('checks'))}")
    txt_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
