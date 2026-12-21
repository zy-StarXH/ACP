#!/usr/bin/env python3
"""Reconstruct structured run1 evidence from the preserved raw log, monitor trace, TFEvents and checkpoints.

Run1 attempt2 completed training successfully (exit 0) and wrote model_23.pt / acp_state_23.pt, but the
driver's finalize raised KeyError('reward_sum') (record key is env_reward_sum) before writing result.json.
This parser only reads the raw stdout log, monitor.jsonl, the TensorBoard event file and checkpoint files;
it does not invent values: fields not present in the raw log are left null with an explicit note.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--log", default=str(ROOT / "artifacts/phase0_supplement/smoke_test/run1_train.log"))
    ap.add_argument("--monitor", default=str(ROOT / "artifacts/phase0_supplement/smoke_test/run1_monitor.jsonl"))
    ap.add_argument("--run-dir", default=str(ROOT / "experiments/phase0_supplement/smoke_test/run1"))
    ap.add_argument("--exitcode-file", default=str(ROOT / "artifacts/phase0_supplement/smoke_test/run1_train.exitcode"))
    ap.add_argument("--out", default=str(ROOT / "artifacts/phase0_supplement/smoke_test/run1_result_reconstructed.json"))
    args = ap.parse_args()

    log_path = Path(args.log)
    text = log_path.read_text(errors="replace")
    lines = text.splitlines()
    run_dir = Path(args.run_dir)

    rec = {
        "tag": args.tag,
        "status": "completed",
        "evidence_source": "RECONSTRUCTED from raw stdout log + monitor.jsonl + TFEvents + checkpoint files by scripts/smoke_parse_logs.py; driver finalize crashed with KeyError('reward_sum') before writing result.json. No values are fabricated; unavailable per-call fields are null with notes.",
        "raw_log": {"path": str(log_path), "size_bytes": log_path.stat().st_size, "sha256": sha256_file(log_path)},
        "exitcode": int(Path(args.exitcode_file).read_text().strip()) if Path(args.exitcode_file).is_file() else None,
        "collect_calls": [],
        "wm_printed_calls": [],
        "policy_calls": [],
        "runner_iter_lines": [],
        "save_calls": [],
        "notes": [],
    }

    def parse_kv_pairs(s: str) -> dict:
        out = {}
        for m in re.finditer(r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", s):
            pass
        return out

    for ln in lines:
        if ln.startswith("[SMOKE] start "):
            m = re.match(r"\[SMOKE\] start tag=(\S+) pid=(\d+) time=(\S+) deadline_epoch=(\S+) argv=(.*)$", ln)
            if m:
                rec["start"] = {
                    "tag": m.group(1),
                    "pid": int(m.group(2)),
                    "time": m.group(3),
                    "deadline_epoch": float(m.group(4)),
                    "argv": m.group(5),
                }
        elif ln.startswith("[SMOKE] dataset="):
            rec["dataset_line"] = ln
        elif ln.startswith("[SMOKE] task="):
            rec["task_line"] = ln
            m = re.search(r"effective_overrides=(\{.*\})$", ln)
            if m:
                try:
                    rec["overrides_from_task_defaults"] = json.loads(m.group(1))
                except Exception:
                    pass
        elif ln.startswith("[SMOKE] build done "):
            m = re.match(r"\[SMOKE\] build done env=([\d.]+)s wrapper=([\d.]+)s runner=([\d.]+)s", ln)
            if m:
                rec["build"] = {"env_build_s": float(m.group(1)), "wrapper_init_s": float(m.group(2)), "runner_init_s": float(m.group(3))}
        elif ln.startswith("[SMOKE] setup_training done "):
            m = re.match(r"\[SMOKE\] setup_training done in ([\d.]+)s training_ready=(\w+) initial_opt_steps=(.*)$", ln)
            if m:
                rec["setup_training"] = {
                    "elapsed_s": float(m.group(1)),
                    "training_ready": m.group(2) == "True",
                    "initial_optimizer_steps": json.loads(m.group(3)),
                }
        elif ln.startswith("[SMOKE] collect call="):
            m = re.match(
                r"\[SMOKE\] collect call=(\d+) (warmup|iter (\d+)) n_vec=(\d+) env_steps=(\d+) ([\d.]+)s "
                r"rew_mean=([\d.eE+-]+) done=(\d+) buf_size=(\d+) reset_ids=(\d+) finite=(\w+)/(\w+)",
                ln,
            )
            if m:
                rec["collect_calls"].append(
                    {
                        "call": int(m.group(1)),
                        "is_initial_warmup": m.group(2) == "warmup",
                        "iter_num": None if m.group(2) == "warmup" else int(m.group(3)),
                        "n_vec_steps": int(m.group(4)),
                        "real_env_steps": int(m.group(5)),
                        "elapsed_s": float(m.group(6)),
                        "env_reward_mean_per_env_step": float(m.group(7)),
                        "env_step_done_sum": float(m.group(8)),
                        "buffer_size_after": int(m.group(9)),
                        "reset_env_ids": int(m.group(10)),
                        "obs_reward_actions_finite": m.group(11) == "True",
                        "written_replay_finite": m.group(12) == "True",
                    }
                )
        elif ln.startswith("[SMOKE] wm call="):
            m = re.match(
                r"\[SMOKE\] wm call=(\d+) iter=(\d+) loss=(\S+) e8=(\S+) bce=(\S+) grad_l2=(\S+) delta_l2=(\S+) cap=(\d+)->(\d+) ([\d.]+)ms finite=(\w+)",
                ln,
            )
            if m:
                rec["wm_printed_calls"].append(
                    {
                        "call": int(m.group(1)),
                        "iter_num": int(m.group(2)),
                        "printed_loss_label": m.group(3),
                        "printed_e8_label": m.group(4),
                        "printed_bce_label": m.group(5),
                        "note": "loss/e8/bce printed labels are nan in run1 because the running process used old print keys (wm_loss vs wm); true values are in runner_iter_lines (per-iteration means) and TFEvents",
                        "grad_l2_clipped": float(m.group(6)),
                        "delta_l2": float(m.group(7)),
                        "capture_before": int(m.group(8)),
                        "capture_after": int(m.group(9)),
                        "captured_this_call": int(m.group(9)) > int(m.group(8)),
                        "elapsed_ms": float(m.group(10)),
                        "finite": m.group(11) == "True",
                    }
                )
        elif ln.startswith("[SMOKE] policy call="):
            m = re.match(
                r"\[SMOKE\] policy call=(\d+) iter=(\d+) loss=(\S+) v=(\S+) imag_r=(\S+) surv=(\S+) gn=(\S+) "
                r"actor_dl2=(\S+) actor_grad_l2=(\S+) critic_dl2=(\S+) critic_grad_l2=(\S+) cap=(\d+)->(\d+) ([\d.]+)ms finite=(\w+)",
                ln,
            )
            if m:
                call = int(m.group(1))
                cap_b, cap_a = int(m.group(12)), int(m.group(13))
                mode = "eager_warmup" if cap_b == 0 and cap_a == 0 else ("capture" if cap_a > cap_b else "replay")
                rec["policy_calls"].append(
                    {
                        "call": call,
                        "iter_num": int(m.group(2)),
                        "pi_loss": float(m.group(3)),
                        "critic_value_loss": float(m.group(4)),
                        "imagination_reward": float(m.group(5)),
                        "imagination_survival": float(m.group(6)),
                        "actor_grad_norm_reported": float(m.group(7)),
                        "actor_delta_l2": float(m.group(8)),
                        "actor_grad_l2": float(m.group(9)),
                        "critic_delta_l2": float(m.group(10)),
                        "critic_grad_l2": float(m.group(11)),
                        "capture_count_before": cap_b,
                        "capture_count_after": cap_a,
                        "captured_this_call": cap_a > cap_b,
                        "graph_mode": mode,
                        "elapsed_ms": float(m.group(14)),
                        "finite": m.group(15) == "True",
                    }
                )
        elif re.match(r"^it \d+ \|", ln):
            m = re.match(
                r"^it (\d+) \| ([\d.]+) h \| wm (\S+) e8 (\S+) bce (\S+) \| pi (\S+) v (\S+) imag_r (\S+) surv (\S+) \| "
                r"ep_len (\S+) term (\S+) eta (\S+)/(\S+) (?:pen (\S+)/(\S+) )?\| ([\d.]+) it/s mem (\d+\.\d+)G(?: \| skipped (\d+))?",
                ln,
            )
            if m:
                def fl(x):
                    return None if x in ("nan", "NaN", "None") else float(x)
                rec["runner_iter_lines"].append(
                    {
                        "it": int(m.group(1)),
                        "wall_h": float(m.group(2)),
                        "wm_loss": fl(m.group(3)),
                        "wm_err_8step": fl(m.group(4)),
                        "wm_contact_bce": fl(m.group(5)),
                        "policy_loss": fl(m.group(6)),
                        "critic_value_loss": fl(m.group(7)),
                        "imagination_reward": fl(m.group(8)),
                        "imagination_survival": fl(m.group(9)),
                        "episode_length": fl(m.group(10)),
                        "terminated_fraction": fl(m.group(11)),
                        "eta_obs": fl(m.group(12)),
                        "eta_rew": fl(m.group(13)),
                        "it_per_s": float(m.group(16)),
                        "implied_iter_s": (1.0 / float(m.group(16))) if float(m.group(16)) > 0 else None,
                        "max_mem_gb_reported": float(m.group(17)),
                    }
                )
        elif ln.startswith("[SMOKE] save call="):
            m = re.match(
                r"\[SMOKE\] save call=(\d+) iter=(\d+) ([\d.]+)s model_(\d+)\.pt=(\d+)B acp_state_(\d+)\.pt=(\d+)B iter_match=(\w+)",
                ln,
            )
            if m:
                rec["save_calls"].append(
                    {
                        "call": int(m.group(1)),
                        "iter": int(m.group(2)),
                        "elapsed_s": float(m.group(3)),
                        "model_pt_bytes": int(m.group(5)),
                        "acp_state_pt_bytes": int(m.group(7)),
                        "iter_match": m.group(8) == "True",
                    }
                )
        elif ln.startswith("[SMOKE] learn returned/raised "):
            rec["learn_returned_line"] = ln
        elif ln.startswith("[SMOKE] DONE "):
            m = re.match(
                r"\[SMOKE\] DONE tag=(\S+) it=(\d+) sim_steps=(\d+) collect_calls=(\d+) wm_calls=(\d+) policy_calls=(\d+) saves=(\d+) learn_wall_s=([\d.]+)",
                ln,
            )
            if m:
                rec["done"] = {
                    "tag": m.group(1),
                    "final_iter": int(m.group(2)),
                    "sim_steps": int(m.group(3)),
                    "collect_calls": int(m.group(4)),
                    "wm_calls": int(m.group(5)),
                    "policy_calls": int(m.group(6)),
                    "saves": int(m.group(7)),
                    "learn_wall_s": float(m.group(8)),
                }
        elif ln.startswith("[SMOKE] finalize error:"):
            rec["finalize_error"] = ln

    # derived summaries
    if rec["collect_calls"]:
        real = sum(r["real_env_steps"] for r in rec["collect_calls"])
        rew_sum = sum(r["env_reward_mean_per_env_step"] * r["real_env_steps"] for r in rec["collect_calls"])
        rec["collect_summary"] = {
            "calls": len(rec["collect_calls"]),
            "total_real_env_steps": real,
            "total_vec_steps": sum(r["n_vec_steps"] for r in rec["collect_calls"]),
            "total_env_reward_sum_from_rounded_means": rew_sum,
            "mean_env_reward_per_env_step": rew_sum / real if real else None,
            "total_done_flags_from_env_step": sum(r["env_step_done_sum"] for r in rec["collect_calls"]),
            "total_reset_env_ids": sum(r["reset_env_ids"] for r in rec["collect_calls"]),
            "all_obs_reward_actions_finite": all(r["obs_reward_actions_finite"] for r in rec["collect_calls"]),
            "all_written_replay_finite": all(r["written_replay_finite"] for r in rec["collect_calls"]),
            "warmup": next((r for r in rec["collect_calls"] if r["is_initial_warmup"]), None),
        }
    if rec["runner_iter_lines"]:
        it_lines = rec["runner_iter_lines"]
        wm_only = [r for r in it_lines if r["it"] <= 8]
        policy_iters = [r for r in it_lines if r["it"] >= 9]
        rec["runner_iter_summary"] = {
            "iterations": len(it_lines),
            "wm_only_iterations": [r["it"] for r in wm_only],
            "policy_iterations": [r["it"] for r in policy_iters],
            "wm_loss_first": it_lines[0]["wm_loss"],
            "wm_loss_last": it_lines[-1]["wm_loss"],
            "wm_err_8step_first": it_lines[0]["wm_err_8step"],
            "wm_err_8step_last": it_lines[-1]["wm_err_8step"],
            "wm_contact_bce_first": it_lines[0]["wm_contact_bce"],
            "wm_contact_bce_last": it_lines[-1]["wm_contact_bce"],
            "policy_loss_first": policy_iters[0]["policy_loss"] if policy_iters else None,
            "policy_loss_last": policy_iters[-1]["policy_loss"] if policy_iters else None,
            "imagination_reward_first": policy_iters[0]["imagination_reward"] if policy_iters else None,
            "imagination_reward_last": policy_iters[-1]["imagination_reward"] if policy_iters else None,
            "all_finite": all(r["wm_loss"] is not None and math.isfinite(r["wm_loss"]) for r in it_lines),
            "wm_only_stable_iters": [r for r in wm_only if r["it"] >= 2],
            "implied_iter_s_wm_only_stable_mean": (
                sum(r["implied_iter_s"] for r in wm_only if r["it"] >= 2 and r["implied_iter_s"]) / max(len([r for r in wm_only if r["it"] >= 2 and r["implied_iter_s"]]), 1)
            ),
            "implied_iter_s_policy_replay_mean": (
                sum(r["implied_iter_s"] for r in policy_iters if r["it"] >= 13 and r["implied_iter_s"]) / max(len([r for r in policy_iters if r["it"] >= 13 and r["implied_iter_s"]]), 1)
            ),
        }
    if rec["policy_calls"]:
        rec["policy_summary"] = {
            "calls": len(rec["policy_calls"]),
            "all_finite": all(p["finite"] for p in rec["policy_calls"]),
            "all_actor_delta_positive": all(p["actor_delta_l2"] > 0 for p in rec["policy_calls"]),
            "all_critic_delta_positive": all(p["critic_delta_l2"] > 0 for p in rec["policy_calls"]),
            "modes": {m: sum(1 for p in rec["policy_calls"] if p["graph_mode"] == m) for m in ("eager_warmup", "capture", "replay")},
        }
    if rec["wm_printed_calls"]:
        rec["wm_summary"] = {
            "wm_printed_lines": len(rec["wm_printed_calls"]),
            "wm_total_calls_from_done": rec.get("done", {}).get("wm_calls"),
            "capture_line": next((w for w in rec["wm_printed_calls"] if w["captured_this_call"]), None),
            "all_printed_finite": all(w["finite"] for w in rec["wm_printed_calls"]),
            "all_printed_delta_positive": all(w["delta_l2"] > 0 for w in rec["wm_printed_calls"]),
            "all_printed_grad_l2_eq_1": all(abs(w["grad_l2_clipped"] - 1.0) < 1e-6 for w in rec["wm_printed_calls"]),
            "per_call_metrics_note": "Only calls 0,1,2,3 and %10==9 were printed by the driver; all 230 calls ran (done.wm_calls). Per-iteration mean metrics are in runner_iter_lines and TFEvents.",
        }

    # timing summary from available raw log fields
    if rec.get("build") and rec.get("setup_training"):
        warm = rec["collect_summary"]["warmup"] if rec.get("collect_summary") else None
        pol = rec["policy_calls"]
        wm = rec["wm_printed_calls"]
        rec["timing_summary"] = {
            "build": rec["build"],
            "setup_training_s": rec["setup_training"]["elapsed_s"],
            "warmup_collect_s": warm["elapsed_s"] if warm else None,
            "warmup_collect_real_env_steps": warm["real_env_steps"] if warm else None,
            "warmup_collect_vec_steps_per_s": (warm["n_vec_steps"] / warm["elapsed_s"]) if warm else None,
            "initial_compile": {
                "wm_first_call_ms": next((w["elapsed_ms"] for w in wm if w["call"] == 0), None),
                "wm_capture_call_ms": next((w["elapsed_ms"] for w in wm if w["captured_this_call"]), None),
                "policy_first_call_ms": pol[0]["elapsed_ms"] if pol else None,
                "policy_eager_call2_ms": pol[1]["elapsed_ms"] if len(pol) > 1 else None,
                "policy_eager_call3_ms": pol[2]["elapsed_ms"] if len(pol) > 2 else None,
                "policy_capture_call_ms": next((p["elapsed_ms"] for p in pol if p["captured_this_call"]), None),
                "policy_replay_call_ms_first": next((p["elapsed_ms"] for p in pol if p["graph_mode"] == "replay"), None),
            },
            "steady_policy_replay_ms": {
                "collect": sorted(r["elapsed_s"] * 1e3 for r in rec["collect_calls"] if not r["is_initial_warmup"])[len(rec["collect_calls"]) // 2 - 1] if rec["collect_calls"] else None,
                "policy_replay_mean_ms": (
                    sum(p["elapsed_ms"] for p in pol if p["graph_mode"] == "replay") / max(sum(1 for p in pol if p["graph_mode"] == "replay"), 1)
                ),
                "implied_iter_s_policy_replay_mean": rec.get("runner_iter_summary", {}).get("implied_iter_s_policy_replay_mean"),
                "implied_iter_s_wm_only_stable_mean": rec.get("runner_iter_summary", {}).get("implied_iter_s_wm_only_stable_mean"),
            },
            "learn_wall_s": rec.get("done", {}).get("learn_wall_s"),
            "note": "Raw log has all 24 collect times, all 15 policy times, 27/230 wm print lines; per-iteration total time uses runner's printed it/s (1/it_per_s). Resume run2 has full structured timing in run2_resume_result.json.",
        }

    # TFEvents scalars
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ev_files = sorted(run_dir.glob("events.out.tfevents.*"))
        if ev_files:
            ea = EventAccumulator(str(ev_files[0]), size_guidance={"scalars": 0})
            ea.Reload()
            tags = sorted(ea.Tags().get("scalars", []))
            scalars = {}
            for tag in tags:
                vals = ea.Scalars(tag)
                scalars[tag] = [{"step": int(v.step), "value": float(v.value)} for v in vals]
            rec["tfevents"] = {
                "file": str(ev_files[0]),
                "size_bytes": ev_files[0].stat().st_size,
                "tags": tags,
                "scalars": scalars,
            }
    except Exception as e:
        rec["tfevents_error"] = repr(e)

    # monitor summary
    mon_path = Path(args.monitor)
    if mon_path.is_file():
        try:
            mon_lines = [json.loads(x) for x in mon_path.read_text().splitlines() if x.strip()]

            def keyvals(k):
                return [x[k] for x in mon_lines if isinstance(x.get(k), (int, float))]

            def s(vals):
                if not vals:
                    return None
                return {"n": len(vals), "mean": float(sum(vals) / len(vals)), "min": float(min(vals)), "max": float(max(vals)), "last": float(vals[-1])}

            rec["monitor_summary"] = {
                "trace_path": str(mon_path),
                "trace_sha256": sha256_file(mon_path),
                "samples": len(mon_lines),
                "duration_s": mon_lines[-1]["elapsed_s"] - mon_lines[0]["elapsed_s"],
                "gpu_name": next((x.get("gpu_name") for x in mon_lines if x.get("gpu_name")), None),
                "gpu_mem_total_mib": next((x.get("gpu_mem_total_mib") for x in mon_lines if x.get("gpu_mem_total_mib")), None),
                "gpu_baseline_mem_used_mib": mon_lines[0].get("gpu_mem_used_mib"),
                "gpu_mem_used_mib": s(keyvals("gpu_mem_used_mib")),
                "gpu_util_pct": s(keyvals("gpu_util_pct")),
                "gpu_power_w": s(keyvals("gpu_power_w")),
                "main_vmrss_kb": s(keyvals("main_vmrss_kb")),
                "main_vmhwm_kb": s(keyvals("main_vmhwm_kb")),
                "pgrp_rss_kb": s(keyvals("pgrp_rss_kb")),
                "log_bytes_trace": s(keyvals("log_bytes")),
                "phase_samples": {},
            }
            phases = {}
            for x in mon_lines:
                p = x.get("phase")
                phases[p] = phases.get(p, 0) + 1
            rec["monitor_summary"]["phase_samples"] = phases
        except Exception as e:
            rec["monitor_summary_error"] = repr(e)

    # checkpoint manifests
    ckpts = []
    for pattern in ("model_*.pt", "acp_state_*.pt"):
        for f in sorted(run_dir.glob(pattern)):
            if f.is_file():
                ckpts.append({"path": str(f), "name": f.name, "size_bytes": f.stat().st_size, "sha256": sha256_file(f)})
    rec["checkpoint_files"] = ckpts
    if (run_dir / "params").is_dir():
        rec["params_files"] = [{"path": str(f), "size_bytes": f.stat().st_size} for f in sorted((run_dir / "params").glob("*.yaml"))]
    rec["params_env_yaml"] = str(run_dir / "params" / "env.yaml")
    rec["params_agent_yaml"] = str(run_dir / "params" / "agent.yaml")

    out = Path(args.out)
    out.write_text(json.dumps(json_clean(rec), indent=2, allow_nan=False))
    # copy to run dir as result_reconstructed.json
    try:
        (run_dir / "result_reconstructed.json").write_text(json.dumps(json_clean(rec), indent=2, allow_nan=False))
    except Exception:
        pass
    print(json.dumps(json_clean({k: rec[k] for k in ("done", "collect_summary", "runner_iter_summary", "policy_summary", "wm_summary", "timing_summary", "monitor_summary", "checkpoint_files") if k in rec}), indent=2))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
