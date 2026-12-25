#!/usr/bin/env python3
"""Independent CPU verification of the A831 serial evaluation outputs (no GPU)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
EVAL = ROOT / "artifacts/A831/B/eval"
NODES = ["A831_1000", "A831_2000", "A831_3000", "H0_3000", "H0_30000"]
EXPECTED_CLIP = "box_jump_on_180_001__A361"
CLIP_START = 391467
CLIP_END = 391683
A831_COMPLETION = ROOT / "artifacts/A831/B/run/completion_report.json"
H0_PREFLIGHT = ROOT / "artifacts/A831/A/preflight.json"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def expected_ckpt_hashes():
    out = {}
    cr = json.loads(A831_COMPLETION.read_text(encoding="utf-8"))
    for c in cr["checkpoints"]:
        out[f"A831_{c['it']}"] = {
            "model": (ROOT / c["model"]).resolve(),
            "model_sha256": c["model_sha256"],
            "sidecar": (ROOT / c["sidecar"]).resolve(),
            "sidecar_sha256": c["sidecar_sha256"],
        }
    h0 = json.loads(H0_PREFLIGHT.read_text(encoding="utf-8"))
    sh = h0["sha256"]
    for it in (3000, 30000):
        mp = next((ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42").rglob(f"model_{it}.pt"))
        sp = mp.with_name(f"acp_state_{it}.pt")
        key_model = [k for k in sh if k.endswith(f"model_{it}.pt")][0]
        key_state = [k for k in sh if k.endswith(f"acp_state_{it}.pt")][0]
        out[f"H0_{it}"] = {
            "model": mp.resolve(), "model_sha256": sh[key_model],
            "sidecar": sp.resolve(), "sidecar_sha256": sh[key_state],
        }
    return out


def main():
    out = {"ts": time.time(), "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ok": False, "nodes": {}, "errors": []}
    exp = expected_ckpt_hashes()
    for node in NODES:
        d = EVAL / node
        errs = []
        info = {"dir": str(d), "errors": errs}
        out["nodes"][node] = info
        try:
            val = json.loads((d / "output_validation.json").read_text(encoding="utf-8"))
            sup = json.loads((d / "supervisor.json").read_text(encoding="utf-8"))
            rm = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
            raw = json.loads((d / "robust_eval.json").read_text(encoding="utf-8"))
            cm = json.loads((d / "capture_meta.json").read_text(encoding="utf-8"))
            seed = json.loads((d / "robust_eval.json.seed.json").read_text(encoding="utf-8"))
            cache = json.loads((d / "metadata_cache_verification.json").read_text(encoding="utf-8"))
            proof = json.loads((d / "patch/patch_proof.json").read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errs.append(f"load: {type(exc).__name__}: {exc}")
            continue
        info["validation"] = {"ok": val.get("ok"), "errors": val.get("errors"), "n_errors": len(val.get("errors") or [])}
        info["supervisor"] = {k: sup.get(k) for k in ("status", "exitcode", "timed_out", "paused_detected", "wall_s", "time_limit_s")}
        info["run_meta"] = {k: rm.get(k) for k in ("status", "error", "seed", "pythonhashseed", "eval_tracker_unchanged", "isolation", "observed_seed", "wall_s", "checkpoint", "model_sha256", "acp_state_sha256", "gpu_processes_before", "gpu_processes_after")}
        info["seed_sidecar"] = {"seed": seed.get("seed"), "pythonhashseed": seed.get("pythonhashseed"), "noise": seed.get("noise"), "node": seed.get("node")}
        info["metadata_cache"] = {k: cache.get(k) for k in ("total_metadata_loads", "hits", "misses")} | {
            "lossless_verified": (cache.get("verification") or {}).get("lossless_verified"),
            "raw_sha256": (cache.get("verification") or {}).get("raw_sha256"),
            "canonical_equal": (cache.get("verification") or {}).get("canonical_sha256_parse1") == (cache.get("verification") or {}).get("canonical_sha256_parse2"),
        }
        info["patch_proof"] = {"upstream_sha256": proof.get("upstream_sha256"), "strip_equals_original": proof.get("strip_equals_original")}
        row = (raw.get("clips") or [{}])[0]
        info["native_scores"] = {
            "task": raw.get("task"), "mode": raw.get("mode"), "overall": raw.get("overall"),
            "clip": row.get("clip"), "family": row.get("family"), "episodes": row.get("episodes"),
            "unfinished": row.get("unfinished"), "survive": row.get("survive"), "success": row.get("success"),
            "strict_success": row.get("strict_success"), "max_xy_median": row.get("max_xy_median"),
            "label_agreement": row.get("label_agreement"), "onset_err_median": row.get("onset_err_median"),
            "onset_err_p90": row.get("onset_err_p90"),
        }
        if val.get("ok") is not True:
            errs.append(f"E output_validation not ok: {val.get('errors')}")
        if sup.get("status") != "returned" or sup.get("exitcode") != 0 or sup.get("timed_out") or sup.get("paused_detected"):
            errs.append(f"supervisor abnormal: {info['supervisor']}")
        if rm.get("status") != "returned" or rm.get("error"):
            errs.append(f"run_meta abnormal: {rm.get('status')} {rm.get('error')}")
        if rm.get("seed") != 42 or str(rm.get("pythonhashseed")) != "42":
            errs.append("seed mismatch")
        obs = rm.get("observed_seed") or {}
        if obs.get("cfg_seed_assigned") != 42 or obs.get("cfg_seed_after_init") != 42:
            errs.append(f"observed seed mismatch: {obs}")
        if rm.get("eval_tracker_unchanged") is not True:
            errs.append("eval_tracker changed")
        if (rm.get("isolation") or {}).get("ok") is not True:
            errs.append("isolation not ok")
        if raw.get("task") != "Instinct-ACP-Track-G1-v1" or raw.get("mode") != "robust":
            errs.append("raw task/mode")
        if row.get("clip") != EXPECTED_CLIP or row.get("family") != "stepping" or int(row.get("episodes", -1)) != 8 or int(row.get("unfinished", -1)) != 0:
            errs.append("raw clip/episodes/unfinished mismatch")
        if cache.get("total_metadata_loads") != 815 or cache.get("misses") != 1 or cache.get("hits") != 814 or (cache.get("verification") or {}).get("lossless_verified") is not True:
            errs.append("metadata cache verification mismatch")
        if proof.get("strip_equals_original") is not True or proof.get("upstream_sha256") != "9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e":
            errs.append("patch proof mismatch")
        # checkpoint hashes
        e = exp[node]
        mp, sp = Path(rm.get("checkpoint", "")), Path(rm.get("acp_state", ""))
        h_m, h_s = sha_file(mp) if mp.is_file() else None, sha_file(sp) if sp.is_file() else None
        info["checkpoint"] = {
            "model": str(mp), "model_expected": str(e["model"]),
            "model_hash_match": h_m == e["model_sha256"] and mp.resolve() == e["model"],
            "sidecar": str(sp), "sidecar_expected": str(e["sidecar"]),
            "sidecar_hash_match": h_s == e["sidecar_sha256"] and sp.resolve() == e["sidecar"],
            "model_sha256": h_m, "sidecar_sha256": h_s,
        }
        if not info["checkpoint"]["model_hash_match"] or not info["checkpoint"]["sidecar_hash_match"]:
            errs.append("checkpoint identity/hash mismatch")
        # capture verification
        npz = d / "capture.npz"
        sha_ok = cm.get("npz_sha256") == sha_file(npz) and cm.get("npz_bytes") == npz.stat().st_size
        info["capture_meta"] = {
            "steps_used": cm.get("steps_used"), "errors": cm.get("errors"), "npz_sha_match": sha_ok,
            "batch_clips": (cm.get("batch") or {}).get("clips"),
            "batch_end": cm.get("batch_end"),
            "runner_subset": {k: (cm.get("runner") or {}).get(k) for k in (
                "mode", "noise_arg", "episodes_arg", "num_envs_arg", "max_steps_arg", "seed_cfg",
                "xy_end", "xy_max", "z_end", "strict_eps", "get_up_xy", "auto_reset",
                "selected_clip_indices", "selected_clip_names", "selected_clip_families")},
        }
        if not sha_ok or cm.get("errors") or (cm.get("batch") or {}).get("clips") != [831]:
            errs.append("capture meta mismatch")
        with np.load(npz, allow_pickle=False) as z:
            keys = set(z.files)
            T, N = z["active"].shape
            arr = {
                "num_arrays": len(keys), "T": int(T), "N": int(N),
                "all_float_arrays_finite": all(bool(np.isfinite(z[k]).all()) for k in keys if z[k].dtype.kind == "f"),
                "init_motion_ids": np.unique(z["init_motion_id"]).tolist(),
                "env_clip_global": np.unique(z["env_clip_global"]).tolist(),
                "motion_id": np.unique(z["motion_id"]).tolist(),
                "init_frame": np.unique(z["init_frame"]).tolist(),
                "init_frame_local": np.unique(z["init_frame_local"]).tolist(),
                "init_phase": np.unique(z["init_phase"]).tolist(),
                "init_sidecar_frame": np.unique(z["init_sidecar_frame"]).tolist(),
                "active_steps_per_env": z["active"].astype(bool).sum(0).tolist(),
                "active0_all": bool(z["active"][0].astype(bool).all()),
                "dones_total": int(z["dones"].sum()),
                "first_done_active_total": int(z["first_done_active"].sum()),
                "unfinished_active_total": int(z["unfinished_active"].sum()),
                "reset_event_total": int(z["reset_event_envs"].sum()),
                "bad_total": int(z["bad"].sum()) if "bad" in keys else None,
                "f0_range": [int(z["f0"].min()), int(z["f0"].max())],
                "f1_range": [int(z["f1"].min()), int(z["f1"].max())],
                "frame_local1_range": [int(z["frame_local1"].min()), int(z["frame_local1"].max())],
                "frame_local1_matches_f1": bool(np.array_equal(z["frame_local1"], z["f1"] - CLIP_START)),
                "init_reset_penetration_stats": z["init_reset_penetration_stats"].tolist(),
                "final_reset_penetration_stats": z["final_reset_penetration_stats"].tolist(),
                "contact_force_history_shape": list(z["acp_force_history"].shape),
                "contact_force_max_abs_fz": float(np.abs(z["acp_force_history"][..., 2]).max()),
                "meas_flag_range": [float(z["meas_flag"].min()), float(z["meas_flag"].max())],
                "ref_flag_true": int(z["ref_flag"].sum()),
                "meas_flag_true": int((z["meas_flag"] > 0.5).sum()),
                "link_err9_max": float(z["link_err9"].max()),
                "solver_niter_range": [int(z["solver_niter"].min()), int(z["solver_niter"].max())],
                "nefc_range": [int(z["nefc"].min()), int(z["nefc"].max())],
                "overflow_max": int(z["overflow"].max()),
                "nacon_range": [int(z["nacon"].min()), int(z["nacon"].max())],
                "init_state": {
                    "init_ref_q_vs_qpos_joint_offset_max_abs": float(np.max(np.abs(z["init_qpos"][:, 7:] - z["init_ref_q"]))),
                    "init_joint_offset_nonzero_std": float((z["init_qpos"][:, 7:] - z["init_ref_q"]).std()),
                    "init_root_xy_offset_max_abs_m": float(np.max(np.abs(z["init_qpos"][:, :2] - z["init_ref_p"][:, :2]))),
                    "init_root_z_offset_max_abs_m": float(np.max(np.abs(z["init_qpos"][:, 2] - z["init_ref_p"][:, 2]))),
                    "init_qvel_nonzero_std": float(z["init_qvel"].std()),
                    "init_ref_link_pos_finite": bool(np.isfinite(z["init_ref_link_pos"]).all()),
                    "init_meas_link_pos_finite": bool(np.isfinite(z["init_meas_link_pos"]).all()),
                    "init_target_b_valid_true": int(z["init_target_b_valid"].sum()),
                    "init_target_exists_true": int(z["init_target_exists"].sum()),
                    "init_ref_flag_true": int(z["init_ref_flag"].sum()),
                    "init_meas_flag_true": int(z["init_meas_flag"].sum()),
                },
                "perturbations": {
                    "init_odo_drift_std": float(z["init_odo_drift"].std()),
                    "init_odo_drift_xy_norm_max": float(np.linalg.norm(z["init_odo_drift"][:, :2], axis=1).max()),
                    "init_odo_drift_z_abs_max": float(np.abs(z["init_odo_drift"][:, 2]).max()),
                    "init_odo_delay_range": [float(z["init_odo_delay"].min()), float(z["init_odo_delay"].max())],
                    "init_xi_dyn_std": float(z["init_xi_dyn"].std()),
                    "init_encoder_bias_std": float(z["init_encoder_bias"].std()),
                    "xi_dyn_std": float(z["xi_dyn"].std()),
                    "odo_drift_std": float(z["odo_drift"].std()),
                    "odo_delay_range": [float(z["odo_delay"].min()), float(z["odo_delay"].max())],
                    "actuator_lags_range": [float(z["actuator_lags_all"].min()), float(z["actuator_lags_all"].max())],
                    "encoder_bias_std": float(z["encoder_bias"].std()),
                },
                "action_noise": {
                    "a_eps_std": float(z["a_eps"].std()),
                    "a_eps_max_abs": float(np.max(np.abs(z["a_eps"]))),
                    "a_applied_eq_clamp_a_pre_plus_0.1_a_eps_max_abs_diff": float(np.max(np.abs(z["a_applied"] - np.clip(z["a_pre"] + 0.1 * z["a_eps"], -20.0, 20.0)))),
                    "a_applied_min_max": [float(z["a_applied"].min()), float(z["a_applied"].max())],
                    "trainer_noise_std_units_range": [float(z["trainer_action_noise_std_action_units"].min()), float(z["trainer_action_noise_std_action_units"].max())],
                },
                "observation_noise": {},
                "trajectory": {
                    "qpos_finite": bool(np.isfinite(z["qpos"]).all()),
                    "qvel_finite": bool(np.isfinite(z["qvel"]).all()),
                    "ctrl_finite": bool(np.isfinite(z["ctrl"]).all()),
                    "joint_pos_target_finite": bool(np.isfinite(z["joint_pos_target"]).all()),
                    "trajectory_episode_ends_first_done": int(z["first_done_active"].sum()),
                    "traj_steps": int(T), "envs": int(N),
                },
            }
            for k, lim in (
                ("noise_base_ang_vel", 0.05), ("noise_projected_gravity", 0.0125), ("noise_joint_pos", 0.01),
                ("noise_joint_vel", 1.5), ("noise_tracker_height_scan", 0.1), ("noise_contact_targets", 0.1),
                ("noise_goal_command", 0.2),
            ):
                a = z[k]
                mx = float(np.max(np.abs(a)))
                arr["observation_noise"][k] = {"std": float(a.std()), "max_abs": mx, "within_expected_bound": mx <= lim * 1.001}
            info["capture_arrays"] = arr
        a = info["capture_arrays"]
        if a["init_motion_ids"] != [831] or a["env_clip_global"] != [831] or a["motion_id"] != [831]:
            errs.append("motion/clip ids not only 831")
        if a["init_frame_local"] != [0] or a["init_phase"] != [0.0] or a["init_sidecar_frame"] != [0]:
            errs.append("not phase0/frame0 start")
        if not a["active0_all"] or any(v <= 0 for v in a["active_steps_per_env"]) or a["first_done_active_total"] != 8 or a["unfinished_active_total"] != 0 or a["bad_total"] != 0:
            errs.append("trajectory cohort/active/unfinished/bad mismatch")
        if not a["all_float_arrays_finite"] or not a["frame_local1_matches_f1"]:
            errs.append("non-finite arrays or frame_local1 mismatch")
        if not (CLIP_START <= a["f0_range"][0] <= a["f0_range"][1] <= CLIP_END and CLIP_START <= a["f1_range"][0] <= a["f1_range"][1] <= CLIP_END):
            errs.append("frame range outside clip")
        if a["action_noise"]["a_applied_eq_clamp_a_pre_plus_0.1_a_eps_max_abs_diff"] != 0.0 or a["action_noise"]["a_eps_std"] < 0.9:
            errs.append("action noise relation invalid")
        if any(not v["within_expected_bound"] for v in a["observation_noise"].values()):
            errs.append("observation noise outside expected range")
        if not (a["init_state"]["init_joint_offset_nonzero_std"] > 0 and a["init_state"]["init_root_xy_offset_max_abs_m"] > 0 and a["init_state"]["init_root_z_offset_max_abs_m"] > 0):
            errs.append("initial reset perturbation absent")
        if not (a["perturbations"]["init_odo_drift_std"] > 0 and a["perturbations"]["init_xi_dyn_std"] > 0 and a["perturbations"]["xi_dyn_std"] > 0 and a["perturbations"]["actuator_lags_range"][1] > 0):
            errs.append("DR/perturbation arrays absent")
        if a["contact_force_history_shape"] != [a["T"], 8, 9, 4, 3] or a["contact_force_max_abs_fz"] <= 1.0:
            errs.append("contact history shape/force invalid")
        out["nodes"][node] = info
    # global checks / budget / environment
    led = json.loads((EVAL / "eval_sequence_ledger.json").read_text(encoding="utf-8"))
    summ = json.loads((EVAL / "sequence_summary.json").read_text(encoding="utf-8"))
    out["sequence"] = {
        "status": summ.get("status"), "elapsed_s": summ.get("elapsed_s"),
        "hard_limit_s": summ.get("hard_limit_s"), "exit_reserve_s": summ.get("exit_reserve_s"),
        "prior_gpu_used_s": summ.get("prior_gpu_used_s"),
        "cumulative_gpu_wall_s": summ.get("cumulative_gpu_wall_s"),
        "within_hard_limit": summ.get("within_hard_limit"),
        "mandatory_ok": summ.get("mandatory_ok"),
        "attempts": [{k: a.get(k) for k in ("node", "state", "timeout_s", "wall_actual_s", "supervisor_wall_s", "validation_ok", "validation_errors")} for a in summ.get("attempts", [])],
        "skipped": summ.get("skipped"),
        "state_gates": {k: led.get(k) for k in led if k.startswith("state_gate_before_")},
        "orca_checks": {k: {kk: led[k].get(kk) for kk in ("ok", "reason")} for k in led if k.startswith("orca_check_before_")},
        "gpu_before": led.get("gpu_before"), "gpu_after": led.get("gpu_after"),
    }
    out["budget"] = {
        "extra_hard_limit_s": 2021.0,
        "extra_used_wall_s": summ.get("elapsed_s"),
        "within_extra_limit": float(summ.get("elapsed_s") or 1e9) <= 2021.0,
        "prior_gpu_used_s": summ.get("prior_gpu_used_s"),
        "cumulative_gpu_wall_s": summ.get("cumulative_gpu_wall_s"),
        "gpu_limit_s": 9360.0,
        "remaining_gpu_s": 9360.0 - float(summ.get("cumulative_gpu_wall_s") or 0),
        "sum_node_supervisor_wall_s": sum(float(a.get("supervisor_wall_s") or 0) for a in summ.get("attempts", [])),
        "failures": [a for a in summ.get("attempts", []) if a.get("state") != "completed"],
    }
    # reviewed/upstream immutability evidence recorded during eval
    out["evidence_integrity"] = {
        "eval_tracker_sha256": sha_file(ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"),
        "metadata_hook_sha256": sha_file(ROOT / "artifacts/phase1/eval_queue/hook/sitecustomize.py"),
        "E_script_sha256": sha_file(ROOT / "artifacts/A831/E/run_a831_eval.py"),
        "A831_weights_hashes_match": all(out["nodes"][n]["checkpoint"]["model_hash_match"] and out["nodes"][n]["checkpoint"]["sidecar_hash_match"] for n in ("A831_1000", "A831_2000", "A831_3000") if "checkpoint" in out["nodes"][n]),
        "H0_weights_hashes_match": all(out["nodes"][n]["checkpoint"]["model_hash_match"] and out["nodes"][n]["checkpoint"]["sidecar_hash_match"] for n in ("H0_3000", "H0_30000") if "checkpoint" in out["nodes"][n]),
        "B_preflight_source_hashes_current": {},
    }
    pre = ROOT / "artifacts/A831/B/evidence/cpu_preflight.json"
    if pre.is_file():
        pj = json.loads(pre.read_text(encoding="utf-8"))
        cur = {k: sha_file(ROOT / "artifacts/A831/B" / k) for k in pj["provenance"]["hook_files"]}
        out["evidence_integrity"]["B_preflight_source_hashes_current"] = {
            "match_preflight": cur == pj["provenance"]["hook_files"],
            "changed": sorted(k for k in cur if cur[k] != pj["provenance"]["hook_files"].get(k)),
            "current_hashes": cur,
        }
    # any errors?
    for node, info in out["nodes"].items():
        if info.get("errors"):
            out["errors"].append({"node": node, "errors": info["errors"]})
    if out["sequence"]["status"] != "completed" or not out["sequence"]["within_hard_limit"] or not out["sequence"]["mandatory_ok"] or out["sequence"]["skipped"]:
        out["errors"].append({"sequence": out["sequence"]})
    if not out["budget"]["within_extra_limit"] or out["budget"]["failures"]:
        out["errors"].append({"budget": out["budget"]})
    if out["evidence_integrity"]["eval_tracker_sha256"] != "9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e":
        out["errors"].append({"eval_tracker_sha": out["evidence_integrity"]["eval_tracker_sha256"]})
    if not out["evidence_integrity"]["metadata_hook_sha256"] == "b1642e61c8f2e552e0125f456fbadd578112870461fdef535d0bf594a9a557ae":
        out["errors"].append({"metadata_hook_sha": out["evidence_integrity"]["metadata_hook_sha256"]})
    out["ok"] = not out["errors"]
    (EVAL / "verification_report.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # markdown
    lines = [
        "# A831 串行原生 robust 评估：B 独立核验报告",
        "",
        f"- 时间：{out['ts_iso']}（CPU-only 后验核验，未占 GPU）",
        f"- 总判定：**{'PASS' if out['ok'] else 'FAIL'}**；errors={len(out['errors'])}",
        f"- 评估序列：status={out['sequence']['status']}，5 节点成功（含可选 H0_3000/H0_30000），skipped={out['sequence']['skipped']}，failures={len(out['budget']['failures'])}",
        f"- 预算：额外墙钟 {out['budget']['extra_used_wall_s']:.2f} s / 硬限 2021 s；节点 supervisor 墙钟合计 {out['budget']['sum_node_supervisor_wall_s']:.2f} s；先前已用 {out['budget']['prior_gpu_used_s']:.3f} s，累计 {out['budget']['cumulative_gpu_wall_s']:.3f} s / 9360 s，剩余 {out['budget']['remaining_gpu_s']:.3f} s",
        "",
        "## 节点原生评分（eval_tracker robust，8 回合，unfinished=0）",
        "",
        "| 节点 | wall_s | episodes | survive | success | strict | label_agree | max_xy_median | onset med/p90 | T×N | steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for n in NODES:
        info = out["nodes"][n]
        s = info.get("native_scores", {})
        a = info.get("capture_arrays", {})
        sup = info.get("supervisor", {})
        lines.append(
            f"| {n} | {sup.get('wall_s', 0):.1f} | {s.get('episodes')} | {s.get('survive')} | {s.get('success')} | {s.get('strict_success')} | "
            f"{s.get('label_agreement')} | {s.get('max_xy_median')} | {s.get('onset_err_median')}/{s.get('onset_err_p90')} | {a.get('T')}×{a.get('N')} | {info.get('capture_meta', {}).get('steps_used')} |"
        )
    lines += ["", "## 每节点核验要点", ""]
    for n in NODES:
        info = out["nodes"][n]
        a = info.get("capture_arrays", {})
        lines += [
            f"### {n}",
            f"- errors={info.get('errors')}；E output_validation={info.get('validation')}；checkpoint 双哈希匹配={info.get('checkpoint', {}).get('model_hash_match')}/{info.get('checkpoint', {}).get('sidecar_hash_match')}",
            f"- 初态：相位={a.get('init_phase')} 帧本地={a.get('init_frame_local')} sidecar={a.get('init_sidecar_frame')} 全局帧={a.get('init_frame')} clip={a.get('init_motion_ids')}；关节扰动 max/σ={a.get('init_state', {}).get('init_ref_q_vs_qpos_joint_offset_max_abs', 0):.4f}/{a.get('init_state', {}).get('init_joint_offset_nonzero_std', 0):.4f} rad；根部 xy/z max={a.get('init_state', {}).get('init_root_xy_offset_max_abs_m', 0):.4f}/{a.get('init_state', {}).get('init_root_z_offset_max_abs_m', 0):.4f} m；重置统计 {a.get('init_reset_penetration_stats')}",
            f"- 扰动：odo_drift σ={a.get('perturbations', {}).get('init_odo_drift_std', 0):.4f} xy_max={a.get('perturbations', {}).get('init_odo_drift_xy_norm_max', 0):.4f} delay={a.get('perturbations', {}).get('init_odo_delay_range')}；xi_dyn σ={a.get('perturbations', {}).get('xi_dyn_std', 0):.4f}；actuator_lag={a.get('perturbations', {}).get('actuator_lags_range')}；obs noise 最大值均≤规定界：{all(v['within_expected_bound'] for v in a.get('observation_noise', {}).values())}；动作噪声 σ/关系 diff={a.get('action_noise', {}).get('a_eps_std', 0):.4f}/{a.get('action_noise', {}).get('a_applied_eq_clamp_a_pre_plus_0.1_a_eps_max_abs_diff')}",
            f"- 轨迹：active0全真={a.get('active0_all')}，各环境步数={a.get('active_steps_per_env')}，首次完成={a.get('first_done_active_total')}/8，未完成={a.get('unfinished_active_total')}，bad={a.get('bad_total')}，f0/f1/帧范围={a.get('f0_range')}/{a.get('f1_range')}/{a.get('frame_local1_range')} 且 frame_local1=f1-{CLIP_START}；接触力 shape={a.get('contact_force_history_shape')} max|Fz|={a.get('contact_force_max_abs_fz', 0):.1f}；solver nefc={a.get('nefc_range')} niter={a.get('solver_niter_range')} overflow_max={a.get('overflow_max')}",
            f"- 缓存：{info.get('metadata_cache')}；patch_proof={info.get('patch_proof')}",
            "",
        ]
    lines += [
        "## 预算/竞争/边界",
        f"- orchestrator ledger：`artifacts/A831/B/eval/eval_sequence_ledger.json`；summary：`artifacts/A831/B/eval/sequence_summary.json`；日志：`artifacts/A831/B/eval/logs/orchestrator.log`。",
        f"- 每节点前状态门与 Orca 检查：{out['sequence']['state_gates']} / {out['sequence']['orca_checks']}。",
        f"- GPU 前后（容器外 593MiB 进程仅记录未干预）：before={out['sequence']['gpu_before']} after={out['sequence']['gpu_after']}。",
        f"- 证据完整性：{out['evidence_integrity']}。",
    ]
    (EVAL / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"ok": out["ok"], "errors": out["errors"], "budget": out["budget"], "sequence_status": out["sequence"]["status"],
                      "scores": {n: out["nodes"][n].get("native_scores") for n in NODES}}, indent=1, default=str))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
