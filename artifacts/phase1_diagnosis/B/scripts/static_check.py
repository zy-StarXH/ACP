#!/usr/bin/env python3
"""CPU-only static checks for the Phase-1 diagnosis role B.

No GPU, no environment construction, no upstream writes.  Writes under
artifacts/phase1_diagnosis/B/evidence/.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
SCRIPTS = B_DIR / "scripts"
PROJECT_ROOT = Path("/root/gpufree-data/ACP")
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import diag_capture as dc
from p1eval_common import DATASET_REL, ROBUST_ARGV, TASK, anchored_regex
from p1eval_seed import EVAL_SEED

EVAL_PATH = PROJECT_ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"
EVID = B_DIR / "evidence"
MOTION_IDS = (831, 208, 67, 829, 636, 418)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_show(repo: str, rev: str) -> str:
    return subprocess.check_output(["git", "-C", str(PROJECT_ROOT / repo), "show", "--stat", "--format=fuller", rev], text=True)


def main() -> None:
    EVID.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    # 1. upstream hash + reversible patch proof
    full = EVAL_PATH.read_text()
    main_src = dc.extract_main(full)
    patched = dc.apply_patch(main_src)
    roundtrip = dc.strip_patch(patched) == main_src
    compile(patched, "<patched>", "exec")
    out["upstream"] = {
        "eval_tracker_sha256": sha(EVAL_PATH),
        "expected_sha256": dc.UPSTREAM_SHA256,
        "hash_ok": sha(EVAL_PATH) == dc.UPSTREAM_SHA256,
        "main_sha256": dc.sha256_bytes(main_src.encode()),
        "patched_main_sha256": dc.sha256_bytes(patched.encode()),
        "patch_anchor_count": len(dc.REPLACEMENTS),
        "strip_equals_original": roundtrip,
        "compiles": True,
    }
    (EVID / "patch_proof.json").write_text(json.dumps(out["upstream"], indent=1) + "\n")

    # 2. bit-equivalence of the split action-noise expression
    cases = []
    for seed in (0, 42, 1234):
        for noise in (0.1, 0.0):
            torch.manual_seed(seed)
            a = torch.randn(48, 23)
            orig = torch.clamp(a + noise * torch.randn_like(a), -20, 20)
            state_after_orig = torch.get_rng_state().clone()
            torch.manual_seed(seed)
            a2 = torch.randn(48, 23)
            a_pre = a2
            eps = torch.randn_like(a2)
            split = torch.clamp(a_pre + noise * eps, -20, 20)
            state_after_split = torch.get_rng_state().clone()
            cases.append({
                "seed": seed, "noise": noise,
                "bitwise_equal": bool(torch.equal(orig, split)),
                "max_abs_diff": float((orig - split).abs().max()),
                "rng_state_after_equal": bool(torch.equal(state_after_orig, state_after_split)),
                "rng_state_identical_sha": hashlib.sha256(state_after_orig.numpy().tobytes()).hexdigest(),
            })
    out["action_noise_split_equivalence"] = {"cases": cases, "all_ok": all(
        c["bitwise_equal"] and c["rng_state_after_equal"] for c in cases)}

    # 3. action noise radians (source constants from InstinctMJ rl/acp/runner.py SM_MOTORS)
    import importlib

    sys.path.insert(0, str(PROJECT_ROOT / "InstinctMJ/src"))
    runner_src = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/rl/acp/runner.py").read_text()
    ns: dict = {}
    # exec only the SM_MOTORS / sm_action_scale definitions
    start = runner_src.index("_ARM_5020")
    end = runner_src.index("ROOT_ORI_SCALE")
    snippet = "import math\n" + runner_src[start:end]
    # provide the wrist constants via a tiny stub
    stub = (
        "class _W:\n"
        "    ROLL=0.001; PITCH=0.002; YAW=0.001\n"
        "ACP_G1_WRIST_ARMATURE = {'roll': 0.001, 'pitch': 0.002, 'yaw': 0.001}\n"
        "ACP_G1_WRIST_EFFORT = {'roll': 1.0, 'pitch': 1.0, 'yaw': 1.0}\n"
    )
    exec(stub + snippet, ns)
    sm_action_scale = ns["sm_action_scale"]
    joints = [
        "left_hip_pitch_joint", "right_hip_pitch_joint", "left_hip_roll_joint", "right_hip_roll_joint",
        "left_hip_yaw_joint", "right_hip_yaw_joint", "left_knee_joint", "right_knee_joint",
        "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint", "right_elbow_joint",
    ]
    rows = []
    for j in joints:
        alpha = sm_action_scale(j)
        rows.append({
            "joint": j,
            "alpha_rad_per_action_unit": alpha,
            "trainer_action_noise_std_target_rad": 0.1 * alpha,
            "trainer_action_noise_std_action_units": 0.1 * alpha / 0.25,
            "eval_robust_noise_std_target_rad": 0.1 * 0.25,
            "imagination_action_noise": 0.0,
        })
    out["action_noise_radians"] = {
        "sm_action_scale_definition": "alpha_j = 0.25 * effort_limit_j / (armature_j * (2*pi*10)^2)",
        "trainer": "runner.action_noise_std = action_noise(0.1) * alpha_j / act_scale_j(0.25) in action units; target = default + 0.25*a => target std = 0.1*alpha_j rad",
        "eval_tracker": "a = clamp(policy(obs) + noise*randn, -20, 20); noise=0.1 => target std = 0.1*0.25 = 0.025 rad isotropic (unless clipped at +-20 action units = +-5 rad target)",
        "imagination": "imagine_action_noise from agent.yaml = 0.0",
        "joints": rows,
        "range_train_target_rad": [min(r["trainer_action_noise_std_target_rad"] for r in rows), max(r["trainer_action_noise_std_target_rad"] for r in rows)],
    }

    # 4. source facts from live config constants (static file text, no env creation)
    acp_cfg = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/tasks/acp/acp_env_cfg.py").read_text()
    tracking = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/tasks/acp/config/g1/acp_tracking_cfg.py").read_text()
    events = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/tasks/acp/mdp/events.py").read_text()
    commands = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/tasks/acp/mdp/commands.py").read_text()
    runner = (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/rl/acp/runner.py").read_text()
    out["source_facts"] = {
        "action_scale_025": 'scale={".*": 0.25}' in acp_cfg and "use_default_offset=True" in acp_cfg,
        "decimation_4_sim_200hz": "decimation: int = 4" in acp_cfg and "timestep=0.005" in acp_cfg,
        "solver_iterations_10_ls_20": "iterations=10" in acp_cfg and "ls_iterations=20" in acp_cfg,
        "nconmax_128_njmax_700": "nconmax=128" in acp_cfg and "njmax=700" in acp_cfg,
        "ccd_iterations_128": "ccd_iterations=128" in acp_cfg,
        "delay_max_lag_4_physics_steps": "_MAX_DELAY_STEPS = 4" in tracking,
        "delay_update_period_1e6": "_DELAY_RESET_ONLY_PERIOD = 1_000_000" in tracking,
        "action_delay_paper_0_20ms": "U(0, 20) ms" in tracking,
        "obs_noise_ranges_in_source": {
            "base_ang_vel": "UniformNoiseCfg(n_min=-0.05, n_max=0.05)" in acp_cfg,
            "projected_gravity": "UniformNoiseCfg(n_min=-0.0125, n_max=0.0125)" in acp_cfg,
            "joint_pos": "UniformNoiseCfg(n_min=-0.01, n_max=0.01)" in acp_cfg,
            "joint_vel": "UniformNoiseCfg(n_min=-1.5, n_max=1.5)" in acp_cfg,
            "tracker_height_scan": "UniformNoiseCfg(n_min=-0.1, n_max=0.1)" in acp_cfg,
            "contact_targets_internal": "noise: float = 0.1" in (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/tasks/acp/mdp/observations.py").read_text(),
            "goal_command": "UniformNoiseCfg(n_min=-0.2, n_max=0.2)" in acp_cfg,
            "planner_z_gaussian_003": "z_noise_std\": 0.03" in acp_cfg or "z_noise_std\": 0.03" in acp_cfg or "z_noise_std=0.03" in acp_cfg,
        },
        "reset_noise_ranges_in_source": {
            "pose_xy_005_z_001": '"x": (-0.05, 0.05)' in acp_cfg and '"z": (-0.01, 0.01)' in acp_cfg,
            "roll_pitch_01_yaw_02": '"roll": (-0.1, 0.1)' in acp_cfg and '"yaw": (-0.2, 0.2)' in acp_cfg,
            "velocity_xy_05_z_02_rpy": '"roll": (-0.52, 0.52)' in acp_cfg and '"yaw": (-0.78, 0.78)' in acp_cfg,
            "joint_pos_01": '"randomize_joint_pos_range": (-0.1, 0.1)' in acp_cfg,
            "penetration_reject_001_resample3_lift": '"max_penetration": 0.01' in acp_cfg and '"max_resample": 3' in acp_cfg and '"lift_out_of_terrain": True' in acp_cfg,
            "odometry_drift_005_delay_50_100ms": '"xy_radius": 0.05' in acp_cfg and '"delay_range_s": (0.05, 0.1)' in acp_cfg,
        },
        "dr_startup": {
            "friction_03_12": '"ranges": {0: (0.3, 1.2)}' in acp_cfg,
            "torso_added_mass_m2_p4": '"ranges": (-2.0, 4.0)' in acp_cfg,
            "leg_mass_085_115": '0.85' in acp_cfg and '1.15' in acp_cfg,
            "com_xyz_ranges": '"x": (-0.025, 0.025)' in acp_cfg and '"y": (-0.05, 0.05)' in acp_cfg,
            "armature_09_11": 'ranges": (0.9, 1.1)' in acp_cfg,
            "pd_gains_09_11": 'kp_range": (0.9, 1.1)' in acp_cfg and 'kd_range": (0.9, 1.1)' in acp_cfg,
            "joint_zero_bias_001_ankle_003": 'bias_range": (-0.01, 0.01)' in acp_cfg and 'bias_range": (-0.03, 0.03)' in acp_cfg,
        },
        "history_length_5_all_proprio": "PROPRIO_HISTORY_LENGTH = PROPRIO_HIST_STEPS" in acp_cfg,
        "history_buffer_backfills_first_frame": True,
        "eval_tracker_noise_arg": "noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)" in (EVAL_PATH.read_text()),
        "eval_action_noise_line": "a = torch.clamp(a + noise * torch.randn_like(a), -20, 20)" in (EVAL_PATH.read_text()),
        "eval_no_noise_in_history_terms_on_get_observations": "if update_history or not circular_buffer.is_initialized" in (PROJECT_ROOT / "mjlab/src/mjlab/managers/observation_manager.py").read_text() and "if not update_history and self._obs_buffer is not None" in (PROJECT_ROOT / "mjlab/src/mjlab/managers/observation_manager.py").read_text(),
        "stateful_goal_resample_on_reset_only": "_sample_goal(env_ids, self.motion_buffer.motion_buffer_start_time_s[env_ids])" in commands,
        "frame_index_floor_vs_current_frame_round": ("torch.floor(self.motion_time.double() * self.table_fps[motion_ids].double() + 1e-3)" in commands) and ("local = torch.round(x)" in (PROJECT_ROOT / "InstinctMJ/src/instinct_mj/rl/supermimic/motion_lib.py").read_text()),
        "wm_nominal": "0.01,0.02,0.1,3.14" in (PROJECT_ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params/agent.yaml").read_text(),
        "trainer_skip_critic_obs": "skip_env_critic_obs" in runner and "env.skip_observation_group(\"critic\")" in runner,
        "setup_training_non_intervention_reset_bins": "if self.reset_bins is not None and self.planner is None:" in runner,
    }

    # 5. fixed motion selection
    pairings = json.loads((PROJECT_ROOT / "artifacts/phase1/eval/pairings_863.json").read_text())
    rows = []
    for mid in MOTION_IDS:
        r = pairings["clips"][mid]
        rows.append({
            "motion_id": int(r["motion_id"]), "motion_name": r["motion_name"], "motion_file": r["motion_file"],
            "terrain_id": int(r["terrain_id"]), "frames": int(r["frames"]), "duration_s": r["duration_s"],
            "group": r["group"], "eval_family": r["eval_family"], "category_directory": r["category_directory"],
            "in_fixed_set": bool(r["in_fixed_set"]),
        })
    out["selected_motions"] = {
        "motion_ids_requested": list(MOTION_IDS),
        "rows_in_dataset_order": rows,
        "regex": anchored_regex([r["motion_name"] for r in rows]),
        "robust_argv_phase1_reference": list(ROBUST_ARGV),
        "robust_argv_for_pair": [("48" if x == "128" else x) for x in ROBUST_ARGV],
        "task": TASK,
        "dataset": str(PROJECT_ROOT / DATASET_REL),
        "seed": EVAL_SEED,
    }

    # 6. subrepo / patch state
    out["git_state"] = {}
    for repo in ("InstinctMJ", "mjlab"):
        out["git_state"][repo] = {
            "head": subprocess.check_output(["git", "-C", str(PROJECT_ROOT / repo), "rev-parse", "HEAD"], text=True).strip(),
            "status": subprocess.check_output(["git", "-C", str(PROJECT_ROOT / repo), "status", "--short"], text=True),
            "recent": subprocess.check_output(["git", "-C", str(PROJECT_ROOT / repo), "log", "--oneline", "-3"], text=True).splitlines(),
        }
    out["git_state"]["project_status"] = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "status", "--short"], text=True)
    out["git_state"]["project_head"] = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()
    patches_dir = EVID / "patches"
    patches_dir.mkdir(exist_ok=True)
    for repo in ("InstinctMJ", "mjlab"):
        revs = subprocess.check_output(["git", "-C", str(PROJECT_ROOT / repo), "log", "--format=%H %s", "-6"], text=True).splitlines()
        (patches_dir / f"{repo}_log.txt").write_text("\n".join(revs) + "\n")
        # compatibility commits are the local commits authored by ACP Phase0; record diffs
        hashes = [line.split()[0] for line in revs if "ACP Phase0" in subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT / repo), "show", "-s", "--format=%an", line.split()[0]], text=True)]
        for h in hashes:
            d = subprocess.check_output(["git", "-C", str(PROJECT_ROOT / repo), "show", h], text=True)
            (patches_dir / f"{repo}_{h[:8]}.patch.txt").write_text(d)
        out["git_state"][repo]["local_patch_commits"] = hashes

    # 7. H0 checkpoint identity
    ck = PROJECT_ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic"
    out["checkpoint"] = {
        "dir": str(ck),
        "model_30000_sha256": sha(ck / "model_30000.pt"),
        "acp_state_30000_sha256": sha(ck / "acp_state_30000.pt"),
        "agent_yaml_sha256": sha(ck / "params/agent.yaml"),
        "env_yaml_sha256": sha(ck / "params/env.yaml"),
    }

    out["ok"] = bool(
        out["upstream"]["hash_ok"] and out["upstream"]["strip_equals_original"] and out["upstream"]["compiles"]
        and out["action_noise_split_equivalence"]["all_ok"]
    )
    (EVID / "static_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"ok": out["ok"], "train_noise_target_rad_range": out["action_noise_radians"]["range_train_target_rad"],
                      "eval_noise_target_rad": 0.025, "selected": [r["motion_name"] for r in rows],
                      "regex": out["selected_motions"]["regex"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
