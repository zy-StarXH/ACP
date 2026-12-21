#!/usr/bin/env python3
"""Parse benchmark raw logs + hooks + monitor traces into structured evidence.

Reads only real artefacts produced by ``scripts/p1bench_supervisor.py``:
  * ``<tag>_train.log`` (original train_on_dataset stdout/stderr)
  * ``<tag>_meta.json``, ``<tag>_train.exitcode``
  * ``<tag>_monitor.jsonl`` (1 Hz GPU / CPU / RSS samples with parsed it markers)
  * ``<tag>_log_events.jsonl`` (timestamped log markers)
  * ``<tag>_hooks/dataset_validation.json`` and ``<tag>_hooks/hook_summary.json``
  * run directory params/env.yaml, params/agent.yaml and checkpoint files

Writes ``<tag>_result.json`` and aggregates ``summary.json``. No values are
invented; fields not present in raw evidence are null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fl(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def stats(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    p95 = s[min(n - 1, int(math.ceil(0.95 * n)) - 1)]
    return {
        "n": n,
        "min": s[0],
        "p50": s[n // 2],
        "mean": mean,
        "std": math.sqrt(var),
        "p95": p95,
        "max": s[-1],
        "sum": sum(s),
    }


ITER_RE = re.compile(
    r"^it (\d+) \| ([\d.eE+-]+) h \| wm (\S+) e8 (\S+) bce (\S+) \| pi (\S+) v (\S+) imag_r (\S+) surv (\S+) \| "
    r"ep_len (\S+) term (\S+) eta (\S+)/(\S+) .*?\| ([\d.eE+-]+) it/s mem ([\d.eE+-]+)G(?: \| skipped (\d+))?"
)
PHASE_RE = re.compile(
    r"^  phases it (\d+) collect_ms ([\d.eE+-]+) wm_term_ms ([\d.eE+-]+) policy_critic_ms ([\d.eE+-]+)"
    r"(?: policy_graph_captures (\d+) mode (\S+))?"
)
COLLECT_RE = re.compile(
    r"^  collect it (\d+) pre_ms ([\d.eE+-]+) env_step_ms ([\d.eE+-]+) post_ms ([\d.eE+-]+) wm_stats_ms ([\d.eE+-]+)"
)


def parse_log(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    iter_rows = []
    phase_rows = {}
    collect_rows = {}
    markers = []
    nonfinite_tokens = []
    for ln in lines:
        m = ITER_RE.match(ln)
        if m:
            it = int(m.group(1))
            row = {
                "it": it,
                "wall_h": fl(m.group(2)),
                "wm_loss": fl(m.group(3)),
                "wm_err_8step": fl(m.group(4)),
                "wm_contact_bce": fl(m.group(5)),
                "policy_loss": fl(m.group(6)),
                "critic_value_loss": fl(m.group(7)),
                "imagination_reward": fl(m.group(8)),
                "imagination_survival": fl(m.group(9)),
                "ep_len": fl(m.group(10)),
                "terminated_fraction": fl(m.group(11)),
                "eta_obs": fl(m.group(12)),
                "eta_rew": fl(m.group(13)),
                "it_per_s": fl(m.group(14)),
                "max_mem_gb": fl(m.group(15)),
                "skipped": int(m.group(16)) if m.group(16) else 0,
                "raw_line": ln,
            }
            # sim_steps is not in the concise line; parse from raw if present
            ms = re.search(r"perf/sim_steps", ln)
            iter_rows.append(row)
            continue
        m = PHASE_RE.match(ln)
        if m:
            phase_rows[int(m.group(1))] = {
                "collect_ms": fl(m.group(2)),
                "wm_term_ms": fl(m.group(3)),
                "policy_critic_ms": fl(m.group(4)),
                "policy_graph_captures": int(m.group(5)) if m.group(5) is not None else None,
                "policy_mode": m.group(6),
                "raw_line": ln,
            }
            continue
        m = COLLECT_RE.match(ln)
        if m:
            collect_rows[int(m.group(1))] = {
                "pre_ms": fl(m.group(2)),
                "env_step_ms": fl(m.group(3)),
                "post_ms": fl(m.group(4)),
                "wm_stats_ms": fl(m.group(5)),
            }
            continue
        if (
            ln.startswith("[AMASS Motion]")
            or ln.startswith("[P1BENCH]")
            or ln.startswith("[schedule]")
            or ln.startswith("[world model]")
            or ln.startswith("[policy graph]")
            or ln.startswith("[xi]")
            or ln.startswith("[exact scan]")
            or ln.startswith("[AMP]")
            or ln.startswith("[INFO]")
            or ln.startswith("[WARN]")
            or ln.startswith("[wm]")
            or ln.startswith("Warning: Terrain")
            or "motion files loaded" in ln
        ):
            markers.append(ln[:500])
        low = ln.lower()
        if ("nan" in low or " inf" in low or low.endswith(" inf")) and not ln.startswith("[P1BENCH]"):
            nonfinite_tokens.append(ln[:300])
    return {
        "line_count": len(lines),
        "iter_rows": iter_rows,
        "phase_rows": phase_rows,
        "collect_rows": collect_rows,
        "markers": markers,
        "lines_with_nan_or_inf_tokens": nonfinite_tokens,
        "raw_text_sha256": hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest(),
    }


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


def load_params(run_dir: Path) -> dict:
    out = {}
    env_p = run_dir / "params" / "env.yaml"
    agent_p = run_dir / "params" / "agent.yaml"
    if env_p.exists():
        try:
            env = yaml.safe_load(env_p.read_text(encoding="utf-8")) or {}
            out["env_keys_top"] = sorted(env.keys())
            out["env_scene_num_envs"] = env.get("scene", {}).get("num_envs") if isinstance(env.get("scene"), dict) else None
            out["env_seed"] = env.get("seed")
            out["env_episode_length_s"] = env.get("episode_length_s")
            out["env_run_name"] = env.get("run_name")
            out["env_simplified_collision"] = env.get("simplified_collision")
            out["env_params_path"] = str(env_p)
            out["env_params_bytes"] = env_p.stat().st_size
        except Exception as exc:  # noqa: BLE001
            out["env_params_error"] = str(exc)
    if agent_p.exists():
        try:
            agent = yaml.safe_load(agent_p.read_text(encoding="utf-8")) or {}
            keys = [
                "seed", "max_iterations", "save_interval", "log_interval", "wm_only_iters",
                "profile_phases", "compile", "compile_policy", "cuda_graph_wm", "cuda_graph_policy",
                "exact_scan", "lazy_exact_heightmap", "warmup_steps", "replay_ratio", "buffer_steps",
                "wm_batches", "wm_batch", "wm_window", "pi_batch", "horizon", "policy_updates_per_iter",
                "lr", "gamma", "lam", "action_noise", "wm_scan", "term_source", "contact_source",
                "experiment_name", "run_name", "device", "resume", "load_run",
            ]
            out["agent_params"] = {k: agent.get(k) for k in keys if k in agent}
            out["agent_params_path"] = str(agent_p)
            out["agent_params_bytes"] = agent_p.stat().st_size
        except Exception as exc:  # noqa: BLE001
            out["agent_params_error"] = str(exc)
    return out


def summarize_monitor(samples: list[dict], steady_start_it: int | None) -> dict:
    def summ(rows, name):
        if not rows:
            return None
        d = {"n": len(rows), "t_first": rows[0].get("t"), "t_last": rows[-1].get("t"), "elapsed_s_first": rows[0].get("elapsed_s"), "elapsed_s_last": rows[-1].get("elapsed_s")}
        for key, scale, label in [
            ("gpu_mem_used_mib", 1.0, "gpu_mem_used_mib"),
            ("gpu_util_pct", 1.0, "gpu_util_pct"),
            ("gpu_mem_util_pct", 1.0, "gpu_mem_util_pct"),
            ("gpu_power_w", 1.0, "gpu_power_w"),
            ("gpu_temp_c", 1.0, "gpu_temp_c"),
            ("main_vmrss_kb", 1.0 / 1024.0, "main_rss_mb"),
            ("main_vmhwm_kb", 1.0 / 1024.0, "main_hwm_mb"),
            ("pgrp_rss_kb", 1.0 / 1024.0, "pgrp_rss_mb"),
            ("main_cpu_util_pct", 1.0, "main_cpu_util_pct"),
            ("pgrp_cpu_util_pct", 1.0, "pgrp_cpu_util_pct"),
            ("sys_cpu_util_pct", 1.0, "sys_cpu_util_pct"),
            ("sys_mem_used_kb", 1.0 / 1024.0, "sys_mem_used_mb"),
            ("log_bytes", 1.0, "log_bytes"),
        ]:
            vals = [r[key] * scale for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
            if vals:
                d[label] = stats(vals)
        return d

    out = {"overall": summ(samples, "overall")}
    if steady_start_it is not None:
        steady = [
            r for r in samples
            if isinstance(r.get("last_it"), (int, float)) and r["last_it"] >= steady_start_it
        ]
        out["steady_window_last_it_ge"] = steady_start_it
        out["steady"] = summ(steady, "steady")
        early = [
            r for r in samples
            if not isinstance(r.get("last_it"), (int, float)) or r["last_it"] < steady_start_it
        ]
        out["pre_steady"] = summ(early, "pre_steady")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--evidence-dir", default=str(ROOT / "artifacts/phase1/bench"))
    args = ap.parse_args()
    meta_path = Path(args.meta).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tag = meta["tag"]
    log_path = Path(meta["log_path"])
    monitor_path = Path(meta["monitor_path"])
    hooks_dir = Path(meta["hooks_dir"])
    log_events = load_jsonl(Path(meta.get("log_events_path", evidence_dir / f"{tag}_log_events.jsonl")))
    samples = load_jsonl(monitor_path)
    validation = load_json(hooks_dir / "dataset_validation.json")
    hook_summary = load_json(hooks_dir / "hook_summary.json")
    parsed = parse_log(log_path) if log_path.exists() else {"iter_rows": [], "phase_rows": {}, "collect_rows": {}, "markers": []}
    iterations = parsed.get("iter_rows", []) if isinstance(parsed, dict) and "iter_rows" in parsed else parsed.get("iter_rows", [])
    phase_rows = parsed.get("phase_rows", {})
    collect_rows = parsed.get("collect_rows", {})

    # effective params from run dir params files (fall back to hook summary)
    params = {}
    for rd in meta.get("run_dirs", []):
        p = load_params(Path(rd["path"]))
        if p:
            params = p
            params["run_dir"] = rd["path"]
            params["files"] = rd.get("files", {})
            break

    n = int(meta["num_envs"])
    wm_only = int(meta.get("wm_only_iters", 8))
    max_it = int(meta.get("max_iterations", 34))
    iters_seen = sorted({int(r["it"]) for r in iterations})
    joint_iters = [i for i in iters_seen if i > wm_only]
    wm_only_iters_seen = [i for i in iters_seen if i <= wm_only]

    # CUDA graph capture timing: prefer hook events (runner_it 0-based -> log_it = runner_it+1), fallback to log phases counter
    cap_events = (hook_summary or {}).get("captured_update_events", [])
    policy_caps = [e for e in cap_events if e.get("kind") == "_policy_graph_step" and e.get("mode") == "capture"]
    wm_caps = [e for e in cap_events if e.get("kind") == "_wm_graph_step" and e.get("mode") == "capture"]
    policy_capture_it = None
    if policy_caps:
        policy_capture_it = policy_caps[0].get("log_it")
    else:
        for it in sorted(phase_rows):
            pc = phase_rows[it].get("policy_graph_captures")
            if pc is not None and pc >= 1:
                policy_capture_it = it
                break
    wm_capture_it = wm_caps[0].get("log_it") if wm_caps else 1
    steady_start_it = (policy_capture_it + 1) if policy_capture_it is not None else None
    steady_joint_iters = [i for i in joint_iters if steady_start_it is not None and i >= steady_start_it]
    stable_wm_only_iters = [i for i in wm_only_iters_seen if i >= 2]

    # build per-iteration merged rows
    rows = []
    for r in sorted(iterations, key=lambda x: x["it"]):
        it = r["it"]
        ph = phase_rows.get(it, {})
        co = collect_rows.get(it, {})
        total_ms = None
        if all(k in ph for k in ("collect_ms", "wm_term_ms", "policy_critic_ms")):
            total_ms = ph["collect_ms"] + ph["wm_term_ms"] + ph["policy_critic_ms"]
        row = dict(r)
        row.update(
            {
                "phase_collect_ms": ph.get("collect_ms"),
                "phase_wm_term_ms": ph.get("wm_term_ms"),
                "phase_policy_critic_ms": ph.get("policy_critic_ms"),
                "phase_total_ms": total_ms,
                "policy_graph_captures": ph.get("policy_graph_captures"),
                "policy_mode": ph.get("policy_mode"),
                "collect_pre_ms": co.get("pre_ms"),
                "collect_env_step_ms": co.get("env_step_ms"),
                "collect_post_ms": co.get("post_ms"),
                "collect_wm_stats_ms": co.get("wm_stats_ms"),
                "kind": "wm_only" if it <= wm_only else "joint_update",
                "is_steady_joint": it in steady_joint_iters,
                "is_stable_wm_only": it in stable_wm_only_iters,
                "has_compile_or_capture_in_update": it in {
                    x for x in [wm_capture_it, policy_capture_it] if x is not None
                } or (it == 9 and it in joint_iters),
            }
        )
        rows.append(row)
    row_by_it = {r["it"]: r for r in rows}

    # finiteness checks from parsed log:
    #  - it <= wm_only: wm/e8/bce/ep_len/term/ips/mem finite; pi/v/imag_r/surv are expected nan (no policy update)
    #  - joint iterations: every numeric metric finite
    #  - phases/collect rows finite
    bad_log_numeric = []
    expected_nan_wm_only = []
    for r in rows:
        it = r["it"]
        wm_keys = ["wm_loss", "wm_err_8step", "wm_contact_bce", "ep_len", "terminated_fraction", "it_per_s", "max_mem_gb"]
        pi_keys = ["policy_loss", "critic_value_loss", "imagination_reward", "imagination_survival"]
        for k in wm_keys:
            if not math.isfinite(r[k]):
                bad_log_numeric.append({"it": it, "field": k, "value": r[k]})
        if it <= wm_only:
            for k in pi_keys:
                if math.isnan(r[k]):
                    expected_nan_wm_only.append({"it": it, "field": k})
                elif not math.isfinite(r[k]):
                    bad_log_numeric.append({"it": it, "field": k, "value": r[k]})
        else:
            for k in pi_keys:
                if not math.isfinite(r[k]):
                    bad_log_numeric.append({"it": it, "field": k, "value": r[k]})
        for k in ("phase_collect_ms", "phase_wm_term_ms", "phase_policy_critic_ms", "phase_total_ms"):
            v = r.get(k)
            if v is not None and not math.isfinite(v):
                bad_log_numeric.append({"it": it, "field": k, "value": v})
        for k in ("collect_pre_ms", "collect_env_step_ms", "collect_post_ms", "collect_wm_stats_ms"):
            v = r.get(k)
            if v is not None and not math.isfinite(v):
                bad_log_numeric.append({"it": it, "field": k, "value": v})

    finiteness = {
        "log_bad_numeric": bad_log_numeric,
        "log_all_iteration_metrics_finite": len(bad_log_numeric) == 0,
        "expected_nan_policy_fields_in_wm_only_iters": len(expected_nan_wm_only),
        "expected_nan_policy_fields_note": "WM-only iterations train no policy, so pi/v/imag_r/surv are logged as nan by the original runner; not a non-finite update.",
        "hook_wm_returns_all_finite": None if hook_summary is None else hook_summary.get("finite_accumulators", {}).get("wm_returns_all_finite"),
        "hook_policy_returns_all_finite": None if hook_summary is None else hook_summary.get("finite_accumulators", {}).get("policy_returns_all_finite"),
        "hook_params_all_finite": None if hook_summary is None else hook_summary.get("params_all_finite"),
        "hook_optimizer_states_all_finite": None if hook_summary is None else hook_summary.get("optimizer_states_all_finite"),
        "log_lines_with_nan_or_inf_tokens_count": len(parsed.get("lines_with_nan_or_inf_tokens", [])) if isinstance(parsed, dict) else None,
        "all_ok": bool(
            len(bad_log_numeric) == 0
            and (hook_summary is None or all(bool(x) for x in [
                hook_summary.get("finite_accumulators", {}).get("wm_returns_all_finite"),
                hook_summary.get("finite_accumulators", {}).get("policy_returns_all_finite"),
                hook_summary.get("params_all_finite"),
                hook_summary.get("optimizer_states_all_finite"),
            ]))
        ),
    }

    def phase_summary(keys_iters: list[int]):
        selected = [row_by_it[i] for i in keys_iters if i in row_by_it]
        if not selected:
            return None
        out = {"iters": [r["it"] for r in selected], "n": len(selected)}
        for k in (
            "phase_collect_ms",
            "phase_wm_term_ms",
            "phase_policy_critic_ms",
            "phase_total_ms",
            "collect_pre_ms",
            "collect_env_step_ms",
            "collect_post_ms",
            "collect_wm_stats_ms",
            "it_per_s",
            "max_mem_gb",
            "ep_len",
            "terminated_fraction",
            "wm_loss",
            "wm_err_8step",
            "wm_contact_bce",
            "policy_loss",
            "critic_value_loss",
            "imagination_reward",
            "imagination_survival",
        ):
            vals = [r.get(k) for r in selected if r.get(k) is not None and math.isfinite(float(r.get(k)))]
            if vals:
                out[k] = stats(vals)
        tot = out.get("phase_total_ms")
        itps = out.get("it_per_s")
        if tot and tot["mean"] > 0:
            out["phase_total_it_per_s_from_sync_ms"] = 1000.0 / tot["mean"]
            out["phase_total_iters_per_s"] = 1000.0 / tot["mean"]
            out["phase_share_pct"] = {
                "collect": 100.0 * (out.get("phase_collect_ms", {}).get("mean", 0.0)) / tot["mean"],
                "wm_term": 100.0 * (out.get("phase_wm_term_ms", {}).get("mean", 0.0)) / tot["mean"],
                "policy_critic": 100.0 * (out.get("phase_policy_critic_ms", {}).get("mean", 0.0)) / tot["mean"],
            }
            # env steps per iteration for the synchronized steady loop
            utd = n * 16.0 / (10 * 2048 * 8)  # same formula as ACPRunner.setup_training (defaults)
            n_vec_steps = int(1.0 / utd)
            env_steps_per_iter = n_vec_steps * n
            out["env_steps_per_iter_nominal"] = env_steps_per_iter
            out["env_steps_per_s_from_sync_ms"] = env_steps_per_iter / (tot["mean"] / 1000.0)
            out["vec_steps_per_iter_nominal"] = n_vec_steps
        return out

    steady_stats = phase_summary(steady_joint_iters)
    wm_only_stats = phase_summary(stable_wm_only_iters)
    all_joint_stats = phase_summary(joint_iters)
    first_joint_iter = joint_iters[0] if joint_iters else None
    compile_capture_overhead = {}
    for label, it in [("first_joint_iter", first_joint_iter), ("wm_capture_iter", wm_capture_it), ("policy_capture_iter", policy_capture_it)]:
        if it is not None and it in row_by_it:
            r = row_by_it[it]
            compile_capture_overhead[label] = {
                "it": it,
                "phase_collect_ms": r.get("phase_collect_ms"),
                "phase_wm_term_ms": r.get("phase_wm_term_ms"),
                "phase_policy_critic_ms": r.get("phase_policy_critic_ms"),
                "phase_total_ms": r.get("phase_total_ms"),
                "policy_graph_captures": r.get("policy_graph_captures"),
            }

    # expected sim steps from original runner loop: warmup_steps + sum(int(1/utd)) per iteration
    utd = n * 16.0 / (10 * 2048 * 8)
    n_vec_steps = int(1.0 / utd)
    warmup = 64
    expected_sim_steps = (warmup + max_it * n_vec_steps) * n
    final_it = (hook_summary or {}).get("final_it")
    sim_steps = (hook_summary or {}).get("sim_steps")
    update_calls = (hook_summary or {}).get("update_calls", {})

    # checkpoints
    checkpoints = {}
    for rd in meta.get("run_dirs", []):
        for name in ("model_34.pt", "acp_state_34.pt", f"model_{max_it}.pt", f"acp_state_{max_it}.pt"):
            p = Path(rd["path"]) / name
            if p.exists() and name not in checkpoints:
                checkpoints[name] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    monitor_summary = summarize_monitor(samples, steady_start_it)
    log_event_counts = {}
    for e in log_events:
        log_event_counts[e.get("type", "?")] = log_event_counts.get(e.get("type", "?"), 0) + 1
    first_log_ts = log_events[0]["ts"] if log_events else None
    last_log_ts = log_events[-1]["ts"] if log_events else None

    result = {
        "tag": tag,
        "num_envs": n,
        "meta": meta,
        "raw_log": {
            "path": str(log_path),
            "size_bytes": log_path.stat().st_size if log_path.exists() else None,
            "sha256": sha256_file(log_path) if log_path.exists() else None,
            "line_count": parsed.get("line_count") if isinstance(parsed, dict) else None,
        },
        "dataset_validation": validation,
        "params_effective": params,
        "hook_summary_compact": None if hook_summary is None else {
            k: hook_summary.get(k)
            for k in (
                "status", "error", "runner_init_s", "setup_training_s", "learn_wall_s", "final_it",
                "sim_steps", "num_skipped_iterations", "wall_offset_s", "N", "utd", "cfg_effective",
                "update_calls", "finite_accumulators", "host_call_times_ms", "captured_update_counts",
                "param_state_dicts", "optimizer_states", "terrain_geom_parse", "params_all_finite",
                "optimizer_states_all_finite",
            )
            if k in hook_summary
        },
        "hook_capture_events": cap_events,
        "iterations": {
            "expected_max_iterations": max_it,
            "wm_only_iters": wm_only,
            "observed_iters": iters_seen,
            "observed_iteration_lines": len(rows),
            "wm_only_iters_seen": wm_only_iters_seen,
            "joint_iters_seen": joint_iters,
            "joint_update_count": len(joint_iters),
            "contiguous_1_to_max": bool(iters_seen == list(range(1, max_it + 1))),
            "final_it_hook": final_it,
            "skipped_iterations_hook": (hook_summary or {}).get("num_skipped_iterations"),
        },
        "compile_and_graph_capture": {
            "wm_graph_capture_log_it": wm_capture_it,
            "policy_graph_capture_log_it": policy_capture_it,
            "policy_graph_captures_from_log": {
                str(it): phase_rows[it].get("policy_graph_captures") for it in sorted(phase_rows)
                if phase_rows[it].get("policy_graph_captures") is not None
            },
            "capture_event_counts": (hook_summary or {}).get("captured_update_counts"),
            "warmup_names": sorted({f"{e.get('kind')}:{e.get('log_it')}" for e in cap_events if e.get("mode") == "warmup"}),
            "capture_names": sorted({f"{e.get('kind')}:{e.get('log_it')}" for e in cap_events if e.get("mode") == "capture"}),
            "overhead_iterations": compile_capture_overhead,
            "steady_joint_start_log_it": steady_start_it,
            "steady_joint_iterations": steady_joint_iters,
            "steady_joint_count": len(steady_joint_iters),
            "requirement_20_plus_after_compile_capture": bool(len(steady_joint_iters) >= 20),
            "stable_wm_only_iterations": stable_wm_only_iters,
        },
        "timing": {
            "steady_joint_updates": steady_stats,
            "stable_wm_only_iters": wm_only_stats,
            "all_joint_updates": all_joint_stats,
            "note": "phase timings are the original ACPRunner profile_phases=True synchronized per-iteration measurements (torch.cuda.synchronize around collect / WM+term / policy+critic).",
        },
        "throughput": {
            "steady_joint_it_per_s_sync": None if not steady_stats else 1000.0 / steady_stats["phase_total_ms"]["mean"],
            "steady_joint_it_per_s_logged": None if not steady_stats else steady_stats.get("it_per_s", {}).get("mean"),
            "steady_joint_env_steps_per_s": None if not steady_stats else steady_stats.get("env_steps_per_s_from_sync_ms"),
            "steady_joint_vec_steps_per_iter_nominal": n_vec_steps,
            "steady_joint_env_steps_per_iter_nominal": n_vec_steps * n,
            "wm_only_it_per_s_sync": None if not wm_only_stats else 1000.0 / wm_only_stats["phase_total_ms"]["mean"],
            "utd_formula": "num_envs * replay_ratio / (wm_batches * wm_batch * wm_window) = N*16/(10*2048*8)",
            "utd": utd,
            "expected_sim_steps_formula": "(warmup_steps + max_iterations * int(1/utd)) * num_envs",
            "expected_sim_steps": expected_sim_steps,
            "hook_sim_steps": sim_steps,
            "sim_steps_matches_expected": None if sim_steps is None else bool(int(sim_steps) == expected_sim_steps),
            "final_logged_wall_h": rows[-1]["wall_h"] if rows else None,
            "final_logged_it_per_s": rows[-1]["it_per_s"] if rows else None,
        },
        "finiteness": finiteness,
        "update_call_checks": {
            "hook_update_calls": update_calls,
            "expected_wm_calls": max_it * 10,
            "expected_policy_calls": max_it - wm_only,
            "wm_calls_match": None if not update_calls else bool(update_calls.get("wm_calls") == max_it * 10 and update_calls.get("wm_none_returns", 0) == 0),
            "policy_calls_match": None if not update_calls else bool(update_calls.get("policy_calls") == max_it - wm_only),
        },
        "monitor_summary": monitor_summary,
        "monitor_raw_samples": len(samples),
        "log_event_counts": log_event_counts,
        "log_first_ts": first_log_ts,
        "log_last_ts": last_log_ts,
        "checkpoints": checkpoints,
        "iteration_rows": rows,
        "markers": parsed.get("markers", []) if isinstance(parsed, dict) else [],
    }
    out_path = evidence_dir / f"{tag}_result.json"
    write_json(out_path, result)
    print(
        f"[ANALYZE] {tag} N={n} exit={meta.get('exitcode')} wall_s={meta.get('wall_s')} "
        f"iters={len(rows)} joint={len(joint_iters)} steady_joint={len(steady_joint_iters)} "
        f"steady_it_s={result['throughput']['steady_joint_it_per_s_sync']} "
        f"finite_ok={finiteness['all_ok']} validation_ok={(validation or {}).get('ok')} "
        f"wm_calls={(update_calls or {}).get('wm_calls')} pi_calls={(update_calls or {}).get('policy_calls')}"
    )

    # aggregate summary across all available per-run results
    all_results = []
    for p in sorted(evidence_dir.glob("env*_result.json")):
        d = load_json(p)
        if not d:
            continue
        all_results.append(
            {
                "tag": d.get("tag"),
                "num_envs": d.get("num_envs"),
                "exitcode": d.get("meta", {}).get("exitcode"),
                "wall_s": d.get("meta", {}).get("wall_s"),
                "start_time": d.get("meta", {}).get("start_time"),
                "end_time": d.get("meta", {}).get("end_time"),
                "pid": d.get("meta", {}).get("pid"),
                "command": d.get("meta", {}).get("command"),
                "dataset_validation_ok": (d.get("dataset_validation") or {}).get("ok"),
                "final_it": d.get("iterations", {}).get("final_it_hook"),
                "observed_iteration_lines": d.get("iterations", {}).get("observed_iteration_lines"),
                "joint_update_count": d.get("iterations", {}).get("joint_update_count"),
                "steady_joint_start_log_it": d.get("compile_and_graph_capture", {}).get("steady_joint_start_log_it"),
                "steady_joint_count": d.get("compile_and_graph_capture", {}).get("steady_joint_count"),
                "steady_joint_20_plus": d.get("compile_and_graph_capture", {}).get("requirement_20_plus_after_compile_capture"),
                "steady_joint_it_per_s_sync": d.get("throughput", {}).get("steady_joint_it_per_s_sync"),
                "steady_joint_it_per_s_logged": d.get("throughput", {}).get("steady_joint_it_per_s_logged"),
                "steady_joint_env_steps_per_s": d.get("throughput", {}).get("steady_joint_env_steps_per_s"),
                "steady_phase_ms": {
                    k: (d.get("timing", {}).get("steady_joint_updates") or {}).get(k)
                    for k in ("phase_collect_ms", "phase_wm_term_ms", "phase_policy_critic_ms", "phase_total_ms")
                },
                "steady_gpu": {
                    k: ((d.get("monitor_summary") or {}).get("steady") or {}).get(k)
                    for k in ("gpu_util_pct", "gpu_mem_used_mib", "gpu_power_w", "gpu_temp_c", "main_rss_mb", "main_hwm_mb", "main_cpu_util_pct", "pgrp_cpu_util_pct")
                },
                "overall_gpu": {
                    k: ((d.get("monitor_summary") or {}).get("overall") or {}).get(k)
                    for k in ("gpu_util_pct", "gpu_mem_used_mib", "gpu_power_w", "main_rss_mb", "main_hwm_mb", "main_cpu_util_pct")
                },
                "finiteness_all_ok": d.get("finiteness", {}).get("all_ok"),
                "update_call_checks": d.get("update_call_checks"),
                "checkpoints": d.get("checkpoints"),
                "result_path": str(p),
            }
        )
    write_json(
        evidence_dir / "summary.json",
        {
            "updated_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
            "runs": all_results,
        },
    )


if __name__ == "__main__":
    main()
