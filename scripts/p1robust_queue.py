#!/usr/bin/env python3
"""Serial evaluation queue for formal H0_S1_HeightMap_Seed42 (CPU-safe dry-run default).

Default action (no --execute) is read-only dry-run: prints and writes the plan,
preflight readiness, exact commands, output paths, validation contract and cost
estimate under artifacts/phase1/eval_queue/. It never starts an evaluation or
touches the GPU.

Explicit --execute runs the existing scripts/p1eval_select.py --execute (seed
42, robust defaults, 8 episodes/clip, 128 envs, max-steps 2500) strictly
serially:
  fixed 55 clips x 8 episodes at iterations 1000,5000,10000,15000,20000,25000,30000
  then full 863 clips x 8 episodes at iteration 30000
and scripts/p1eval_aggregate.py for every raw JSON. Raw JSON, wrapper seed
sidecar, aggregate JSON, raw stdout log, timeline, per-step metadata and a
validation report are preserved per step. Existing outputs are never
overwritten (completed steps are skipped; incomplete/conflicting output dirs
require --attempt-label).

Only a minimal metadata.yaml parse cache hook is written under
artifacts/phase1/eval_queue/hook/ (lossless double-parse verification, no
training/benchmark probes). No model, environment, seed or success rule is
changed; C's scripts and upstream files are never edited.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/gpufree-data/ACP")
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
EVAL_DIR = ROOT / "artifacts/phase1/eval"
QUEUE_DIR = ROOT / "artifacts/phase1/eval_queue"
RESULTS_DEFAULT = QUEUE_DIR / "results"
HOOK_DIR = QUEUE_DIR / "hook"
HOOK_FILE = HOOK_DIR / "sitecustomize.py"
FORMAL_DIR = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42"
TRAIN_META = ROOT / "artifacts/phase1/train/launch_meta.json"
TRAIN_EXITCODE = ROOT / "artifacts/phase1/train/train.exitcode"
TRAIN_PASSIVE_FINAL = ROOT / "artifacts/phase1/train/passive/passive_final.json"
TRAIN_LOG_DEFAULT = FORMAL_DIR / "train.log"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"

TASK = "Instinct-ACP-Track-G1-v1"
SEED = 42
EPISODES = 8
NUM_ENVS = 128
MAX_STEPS = 2500
PER_BATCH = NUM_ENVS // EPISODES  # 16 clips per internal eval_tracker batch
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
CHECKPOINT_ITERS = [1000, 5000, 10000, 15000, 20000, 25000, 30000]
STEP_SPECS = [
    ("01_fixed_1000", 1000, "fixed"),
    ("02_fixed_5000", 5000, "fixed"),
    ("03_fixed_10000", 10000, "fixed"),
    ("04_fixed_15000", 15000, "fixed"),
    ("05_fixed_20000", 20000, "fixed"),
    ("06_fixed_25000", 25000, "fixed"),
    ("07_fixed_30000", 30000, "fixed"),
    ("08_full_30000", 30000, "full"),
]
ROBUST_ARGS = {
    "--task": TASK,
    "--mode": "robust",
    "--episodes": str(EPISODES),
    "--num-envs": str(NUM_ENVS),
    "--max-steps": str(MAX_STEPS),
    "--xy-end": "0.5",
    "--xy-max": "1.0",
    "--z-end": "0.1",
    "--strict-eps": "0.35",
}
BATCH_RE = re.compile(r"^batch (\d+) of (\d+): (\d+) steps, unfinished (\d+)\s*$")
OVERALL_RE = re.compile(
    r"^overall \(mean over (\d+) clips, (\d+) episodes, (\d+) unfinished\): "
    r"survive ([\d.eE+-]+) success ([\d.eE+-]+) strict ([\d.eE+-]+) label agreement ([\d.eE+-]+)\s*$"
)
RATE_KEYS = ("survive", "success", "strict_success", "label_agreement")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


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


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_rate(x) -> bool:
    return is_num(x) and 0.0 <= float(x) <= 1.0


def load_manifests() -> dict:
    fixed = load_json(EVAL_DIR / "fixed_seed42.json")
    pair = load_json(EVAL_DIR / "pairings_863.json")
    if not fixed or not pair:
        raise SystemExit("missing eval manifest files under artifacts/phase1/eval")
    pair_rows = pair["clips"]
    fixed_rows = fixed["clips"]
    all_names = [r["motion_name"] for r in pair_rows]
    fixed_names_manifest = [r["motion_name"] for r in fixed_rows]
    fixed_ids = [r["motion_id"] for r in fixed_rows]
    pair_ids = [r["motion_id"] for r in pair_rows]
    errors = []
    if len(pair_rows) != 863 or pair_ids != list(range(863)):
        errors.append("pairings_863 must have 863 motion_id 0..862 in order")
    if len(fixed_rows) != 55 or fixed_ids != sorted(fixed_ids):
        errors.append("fixed_seed42 must have 55 clips in motion_id order")
    if [all_names[i] for i in fixed_ids] != fixed_names_manifest:
        errors.append("fixed_seed42 order does not equal metadata/pairing order at those motion_ids")
    if len(set(all_names)) != len(all_names) or len(set(fixed_names_manifest)) != len(fixed_names_manifest):
        errors.append("duplicate motion names in manifests")
    pair_by_name = {r["motion_name"]: r for r in pair_rows}
    missing = [n for n in fixed_names_manifest if n not in pair_by_name]
    if missing:
        errors.append(f"fixed clips missing from pairings: {missing[:5]}")
    fixed_set = set(fixed_names_manifest)
    expected_names = {
        "fixed": [n for n in all_names if n in fixed_set],
        "full": list(all_names),
    }
    if expected_names["fixed"] != fixed_names_manifest:
        errors.append("fixed regex-selected order mismatch")
    if errors:
        raise SystemExit("manifest errors: " + "; ".join(errors))
    return {
        "fixed": fixed,
        "pairings": pair,
        "pair_by_name": pair_by_name,
        "all_names": all_names,
        "fixed_names": fixed_names_manifest,
        "expected_names": expected_names,
        "fixed_regex": fixed["clip_regex"],
        "fixed_required_categories": sorted({r["category_directory"] for r in fixed_rows}),
        "all_categories": sorted({r["category_directory"] for r in pair_rows}),
        "manifest_sha256": {
            "fixed_seed42.json": sha256_file(EVAL_DIR / "fixed_seed42.json"),
            "pairings_863.json": sha256_file(EVAL_DIR / "pairings_863.json"),
        },
    }


def cohort_plan(manifests: dict, cohort: str) -> dict:
    names = manifests["expected_names"][cohort]
    pair_by_name = manifests["pair_by_name"]
    rows = [pair_by_name[n] for n in names]
    batches = []
    total_upper_steps = 0
    for i in range(0, len(names), PER_BATCH):
        bnames = names[i : i + PER_BATCH]
        frames = [int(pair_by_name[n]["frames"]) for n in bnames]
        # Upper bound on rollout steps for this internal batch: all cohort envs
        # run to the clip end (early failures only reduce steps); cap MAX_STEPS.
        upper_steps = min(MAX_STEPS, max(frames))
        total_upper_steps += upper_steps
        batches.append(
            {
                "batch_index": i // PER_BATCH + 1,
                "clip_ids": bnames,
                "clips": len(bnames),
                "episodes_expected": len(bnames) * EPISODES,
                "max_clip_frames": max(frames),
                "upper_bound_steps": upper_steps,
            }
        )
    return {
        "cohort": cohort,
        "clips": len(names),
        "episodes_expected": len(names) * EPISODES,
        "batches": batches,
        "num_batches": len(batches),
        "upper_bound_rollout_steps": total_upper_steps,
        "frames_selected_sum": sum(int(r["frames"]) for r in rows),
        "category_counts": dict(Counter(r["category_directory"] for r in rows)),
    }


def ensure_hook() -> dict:
    if not HOOK_FILE.is_file():
        raise SystemExit(
            f"metadata cache hook missing: {HOOK_FILE} (prepare artifacts/phase1/eval_queue/hook/sitecustomize.py first)"
        )
    src = HOOK_FILE.read_text(encoding="utf-8")
    forbidden = ["p1train_hook", "p1bench_hook", "ACPRunner", "p1train", "p1bench", "train_on_dataset"]
    bad = [x for x in forbidden if x in src]
    if bad:
        raise SystemExit(f"metadata cache hook contains forbidden probe references: {bad}")
    # syntax check without importing (py_compile writes bytecode next to file; use compile() in memory)
    compile(src, str(HOOK_FILE), "exec")
    return {"path": str(HOOK_FILE), "sha256": sha256_file(HOOK_FILE), "size_bytes": len(src.encode())}


def resolve_run_dir(override: str | None) -> dict:
    if override:
        rd = Path(override).resolve()
        return {"run_dir": rd, "candidates": [str(rd)], "source": "override"}
    base = FORMAL_DIR / "logs" / "instinct_rl" / "g1AcpTrackV1"
    cands = sorted([p for p in base.iterdir() if p.is_dir()]) if base.is_dir() else []
    if not cands:
        raise SystemExit(f"no formal run dir under {base}")
    if len(cands) == 1:
        return {"run_dir": cands[0], "candidates": [str(cands[0])], "source": "single_scan"}
    # prefer the unique directory containing model_30000 or model_25000
    preferred = [p for p in cands if (p / "model_30000.pt").exists() or (p / "model_25000.pt").exists()]
    if len(preferred) == 1:
        return {"run_dir": preferred[0], "candidates": [str(p) for p in cands], "source": "scan_unique_checkpoint_dir"}
    raise SystemExit(f"multiple formal run dirs found; pass --run-dir explicitly: {[str(p) for p in cands]}")


def build_steps(manifests: dict, run_dir: Path, results_root: Path, only: list[str] | None) -> list[dict]:
    steps = []
    for sid, it, cohort in STEP_SPECS:
        if only and sid not in only:
            continue
        ckpt = run_dir / f"model_{it}.pt"
        acp_state = run_dir / f"acp_state_{it}.pt"
        params = run_dir / "params" / "agent.yaml"
        out_dir = results_root / sid
        raw_name = f"robust_{cohort}_seed42.json"
        raw = out_dir / raw_name
        sidecar = out_dir / (raw_name + ".seed.json")
        bycat = out_dir / (raw_name + ".by_category.json")
        log = out_dir / "eval.log"
        aggregate_log = out_dir / "aggregate.log"
        timeline = out_dir / "timeline.json"
        step_json = out_dir / "step.json"
        validation = out_dir / "validation.json"
        cache_ver = out_dir / "metadata_cache_verification.json"
        cmd = [
            sys.executable, "scripts/p1eval_select.py",
            "--cohort", cohort,
            "--checkpoint", str(ckpt),
            "--out", str(raw),
            "--execute",
        ]
        agg_cmd = [
            sys.executable, "scripts/p1eval_aggregate.py",
            "--eval", str(raw),
            "--out", str(bycat),
        ]
        env_set = {
            "ACP_DATASET": str(DATASET),
            "HOME": str(ROOT / "tmp/home"),
            "PYTHONHASHSEED": str(SEED),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(HOOK_DIR),
            "P1EVAL_META_CACHE_LOG": str(cache_ver),
            "WANDB_MODE": "disabled",
        }
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_set.items())
        shell_cmd = (
            f"cd {shlex.quote(str(ROOT))} && source scripts/setup_project_env.sh && {env_prefix} "
            + " ".join(shlex.quote(x) for x in cmd)
        )
        steps.append(
            {
                "id": sid,
                "cohort": cohort,
                "iteration": it,
                "checkpoint": str(ckpt),
                "acp_state": str(acp_state),
                "params_yaml": str(params),
                "out_dir": str(out_dir),
                "raw_json": str(raw),
                "seed_sidecar": str(sidecar),
                "by_category": str(bycat),
                "eval_log": str(log),
                "aggregate_log": str(aggregate_log),
                "timeline": str(timeline),
                "step_json": str(step_json),
                "validation_json": str(validation),
                "metadata_cache_log": str(cache_ver),
                "command": cmd,
                "aggregate_command": agg_cmd,
                "shell_command": shell_cmd,
                "env_overrides": env_set,
                "cwd": str(ROOT),
                "expected_clips": len(manifests["expected_names"][cohort]),
                "expected_episodes": len(manifests["expected_names"][cohort]) * EPISODES,
            }
        )
    return steps


def _ancestor_pids() -> set[int]:
    out = set()
    pid = os.getpid()
    for _ in range(8):
        out.add(pid)
        try:
            st = Path(f"/proc/{pid}/stat").read_text()
            rp = st.rfind(")")
            ppid = int(st[rp + 2 :].split()[1])
        except Exception:
            break
        if ppid <= 1 or ppid == pid:
            break
        pid = ppid
    return out


def scan_processes() -> dict:
    ancestors = _ancestor_pids()
    training, eval_procs, queue_procs = [], [], []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        if pid in ancestors:
            continue
        try:
            st = (d / "stat").read_text()
            rp = st.rfind(")")
            state = st[rp + 2 :].split()[0]
            if state == "Z":
                continue
            cmd = (d / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except Exception:
            continue
        if not cmd:
            continue
        rec = {"pid": pid, "cmdline": cmd[:500]}
        if "instinct_mj.scripts.acp.train_on_dataset" in cmd or "instinct_mj/scripts/acp/train_on_dataset.py" in cmd:
            training.append(rec)
        if "eval_tracker.py" in cmd or "p1eval_select.py" in cmd:
            eval_procs.append(rec)
        if "p1robust_queue.py" in cmd:
            queue_procs.append(rec)
    return {"training": training, "eval": eval_procs, "p1robust_queue_other": queue_procs, "ancestor_pids": sorted(ancestors)}


def gpu_compute_apps() -> list[str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as exc:  # noqa: BLE001
        return [f"query_error:{exc}"]


def read_project_state() -> dict:
    try:
        d = load_json(PROJECT_STATE) or {}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "status": None, "pause_reason": None}
    status = str(d.get("status", ""))
    pause_reason = d.get("pause_reason")
    paused = status.upper() in PAUSE_STATES or (isinstance(pause_reason, str) and pause_reason.upper() in PAUSE_STATES)
    allows = status == "RUNNING" and not paused and not pause_reason
    return {
        "ok": True,
        "status": status,
        "pause_reason": pause_reason,
        "paused": bool(paused),
        "allows_running": bool(allows),
        "updated_at": d.get("updated_at"),
        "gpu_budget_seconds": d.get("gpu_budget_seconds"),
        "gpu_used_seconds_estimate": d.get("gpu_used_seconds_estimate"),
        "experiment": d.get("experiment"),
        "state_path": str(PROJECT_STATE),
    }


def _pid_alive(pid: int) -> bool:
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        rp = st.rfind(")")
        return st[rp + 2 :].split()[0] != "Z"
    except Exception:
        return False


def read_train_tail(log_path: Path, max_bytes: int = 2_000_000) -> dict:
    out = {"path": str(log_path), "exists": log_path.exists(), "size_bytes": None, "last_it": None, "last_it_line": None}
    if not log_path.exists():
        return out
    try:
        size = log_path.stat().st_size
        out["size_bytes"] = size
        with open(log_path, "rb") as f:
            f.seek(max(0, size - max_bytes))
            data = f.read()
        last = None
        for raw in data.decode("utf-8", errors="replace").splitlines():
            if raw.startswith("it "):
                m = re.match(r"^it (\d+) \|", raw)
                if m:
                    last = (int(m.group(1)), raw[:400])
        if last:
            out["last_it"], out["last_it_line"] = last
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out


def checkpoint_probe(run_dir: Path, iterations: list[int]) -> dict:
    params = run_dir / "params" / "agent.yaml"
    rows = {}
    for it in iterations:
        rec = {}
        for kind, name in (("model", f"model_{it}.pt"), ("acp_state", f"acp_state_{it}.pt")):
            p = run_dir / name
            if p.is_file():
                st = p.stat()
                rec[kind] = {"path": str(p), "exists": True, "size_bytes": st.st_size, "mtime_iso": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"), "nonzero": st.st_size > 0}
            else:
                rec[kind] = {"path": str(p), "exists": False, "size_bytes": 0, "nonzero": False}
        rec["pair_complete"] = bool(rec["model"]["nonzero"] and rec["acp_state"]["nonzero"])
        rows[str(it)] = rec
    return {
        "run_dir": str(run_dir),
        "params_yaml": {"path": str(params), "exists": params.is_file(), "size_bytes": params.stat().st_size if params.is_file() else 0},
        "iterations": rows,
        "all_pairs_complete": all(r["pair_complete"] for r in rows.values()) and params.is_file(),
        "final_30000_pair_complete": bool(rows.get("30000", {}).get("pair_complete", False)),
    }


def classify_step_output(step: dict) -> dict:
    out_dir = Path(step["out_dir"])
    if not out_dir.exists():
        return {"state": "absent"}
    names = []
    try:
        names = sorted(p.name for p in out_dir.iterdir())
    except Exception:
        pass
    raw = Path(step["raw_json"])
    sidecar = Path(step["seed_sidecar"])
    bycat = Path(step["by_category"])
    validation = Path(step["validation_json"])
    step_json = Path(step["step_json"])
    if raw.is_file() and sidecar.is_file() and bycat.is_file() and validation.is_file() and step_json.is_file():
        try:
            val = load_json(validation) or {}
            meta = load_json(step_json) or {}
            if val.get("ok") is True and meta.get("status") == "completed":
                return {"state": "complete_existing", "out_dir": str(out_dir), "files": names, "validation_ok": True}
        except Exception:
            pass
    return {"state": "conflict", "out_dir": str(out_dir), "files": names, "validation_ok": False}


def preflight_readiness(args, manifests: dict, run_info: dict, steps: list[dict], execute_mode: bool) -> dict:
    state = read_project_state()
    procs = scan_processes()
    meta = load_json(TRAIN_META) or {}
    log_path = Path(meta.get("log_path") or TRAIN_LOG_DEFAULT)
    train_tail = read_train_tail(log_path)
    exitcode = None
    exit_file_present = TRAIN_EXITCODE.is_file()
    if exit_file_present:
        try:
            exitcode = int(TRAIN_EXITCODE.read_text().strip())
        except Exception:
            exitcode = None
    if meta.get("exitcode") is not None:
        exitcode = int(meta["exitcode"])
    passive_final = load_json(TRAIN_PASSIVE_FINAL)
    meta_pid = int(meta.get("pid", 0) or 0)
    meta_pid_alive = _pid_alive(meta_pid) if meta_pid else False
    training_alive = bool(procs["training"]) or meta_pid_alive
    final_it = int(train_tail.get("last_it") or 0)
    passive_final_present = isinstance(passive_final, dict)
    passive_final_ok = (not passive_final_present) or (
        passive_final.get("status") == "completed" and int(passive_final.get("final_it", -1)) >= 30000
    )
    train_exit_ok = bool(not training_alive and exitcode == 0 and final_it >= 30000 and passive_final_ok)
    required_iters = sorted({int(s["iteration"]) for s in steps} | {30000})
    ckpt = checkpoint_probe(Path(run_info["run_dir"]), required_iters)
    selected_ckpt_ok = ckpt["all_pairs_complete"]
    final_weights_ok = ckpt["final_30000_pair_complete"]
    outputs = {s["id"]: classify_step_output(s) for s in steps}
    conflicts = [sid for sid, v in outputs.items() if v["state"] == "conflict"]
    complete_existing = [sid for sid, v in outputs.items() if v["state"] == "complete_existing"]
    disk = os.statvfs(ROOT)
    disk_free_gib = disk.f_bavail * disk.f_frsize / 2**30
    disk_ok = disk_free_gib >= 5.0
    hook = ensure_hook()
    eval_procs = procs["eval"]
    queue_other = procs["p1robust_queue_other"]
    concurrent_eval = bool(eval_procs or queue_other)
    gpu_apps = gpu_compute_apps() if execute_mode else None
    gpu_busy = None
    if gpu_apps is not None:
        gpu_busy = any(not a.startswith("query_error:") for a in gpu_apps)
    reasons = []
    if not state.get("ok"):
        reasons.append(f"PROJECT_STATE unreadable: {state.get('error')}")
    elif not state.get("allows_running"):
        reasons.append(f"PROJECT_STATE not RUNNING/allowed: status={state.get('status')!r} pause_reason={state.get('pause_reason')!r}")
    if training_alive:
        reasons.append(f"training still running (meta_pid={meta_pid}, alive={meta_pid_alive}, procs={len(procs['training'])})")
    if not train_exit_ok:
        reasons.append(
            f"training normal-exit evidence incomplete: exitcode={exitcode}, exitcode_file={exit_file_present}, last_it={final_it}, "
            f"passive_final_status={(passive_final or {}).get('status') if passive_final_present else None}, "
            f"passive_final_it={(passive_final or {}).get('final_it') if passive_final_present else None}"
        )
    if not final_weights_ok:
        reasons.append("final paired weights model_30000.pt + acp_state_30000.pt incomplete/missing")
    if not selected_ckpt_ok:
        missing = [it for it, r in ckpt["iterations"].items() if not r["pair_complete"]]
        reasons.append(f"paired checkpoints incomplete/missing (model+acp_state+params): {missing}")
    if concurrent_eval:
        reasons.append(f"concurrent evaluation/queue process detected: eval={eval_procs} p1robust_queue={queue_other}")
    if conflicts:
        reasons.append(f"existing output dirs conflict/partial (no overwrite): {conflicts}")
    if not disk_ok:
        reasons.append(f"disk free {disk_free_gib:.2f} GiB < 5 GiB")
    if gpu_busy:
        reasons.append(f"GPU compute apps present before evaluation: {gpu_apps}")
    return {
        "checked_at": now_iso(),
        "execute_mode": bool(execute_mode),
        "project_state": state,
        "processes": {
            "training_procs": procs["training"],
            "eval_procs": eval_procs,
            "p1robust_queue_other_procs": queue_other,
            "meta_pid": meta_pid,
            "meta_pid_alive": meta_pid_alive,
            "gpu_compute_apps": gpu_apps,
        },
        "train_log": train_tail,
        "train_exit": {
            "exitcode": exitcode,
            "exitcode_file": str(TRAIN_EXITCODE),
            "exitcode_file_present": exit_file_present,
            "meta_exitcode": meta.get("exitcode"),
            "passive_final": passive_final,
            "normal_exit_ok": train_exit_ok,
            "final_it": final_it,
        },
        "checkpoints": ckpt,
        "final_weights_complete": final_weights_ok,
        "selected_checkpoints_complete": selected_ckpt_ok,
        "outputs": outputs,
        "complete_existing_steps": complete_existing,
        "conflict_steps": conflicts,
        "hook": hook,
        "lock_path": str(QUEUE_DIR / "queue.lock"),
        "disk": {"free_gib": round(disk_free_gib, 2), "ok": disk_ok, "root": str(ROOT)},
        "ready_for_execute": len(reasons) == 0,
        "blocking_reasons": reasons,
        "note": (
            "Dry-run preflight does not acquire the queue lock and never launches evaluation/GPU work. "
            "Execute re-checks all conditions and additionally requires an exclusive flock and no GPU compute process."
        ),
    }


def build_estimate(manifests: dict, init_s: float = 150.0) -> dict:
    fixed = cohort_plan(manifests, "fixed")
    full = cohort_plan(manifests, "full")
    rows = []
    for ms in (20, 30, 50, 80, 100, 120, 150):
        fixed_rollout_h = fixed["upper_bound_rollout_steps"] * ms / 1000.0 / 3600.0
        full_rollout_h = full["upper_bound_rollout_steps"] * ms / 1000.0 / 3600.0
        fixed_each_h = fixed_rollout_h + init_s / 3600.0
        full_h = full_rollout_h + init_s / 3600.0
        total_h = 7 * fixed_each_h + full_h
        rows.append(
            {
                "per_step_ms": ms,
                "fixed_one_rollout_h": round(fixed_rollout_h, 3),
                "fixed_one_total_h": round(fixed_each_h, 3),
                "full_rollout_h": round(full_rollout_h, 3),
                "full_total_h": round(full_h, 3),
                "all_8_total_h": round(total_h, 3),
            }
        )
    state = read_project_state()
    budget = None
    if state.get("gpu_budget_seconds") is not None:
        used = float(state.get("gpu_used_seconds_estimate") or 0.0)
        budget_s = float(state["gpu_budget_seconds"])
        budget = {
            "gpu_budget_h": round(budget_s / 3600.0, 3),
            "gpu_used_seconds_estimate_at_dry_run": used,
            "gpu_used_h_at_dry_run": round(used / 3600.0, 3),
            "gpu_remaining_h_at_dry_run": round(max(0.0, budget_s - used) / 3600.0, 3),
            "note": "snapshot from PROJECT_STATE.json at dry-run time; training still consumes budget until exit",
        }
    return {
        "basis": {
            "init_s_per_eval_assumption": init_s,
            "init_basis": "Formal run launch 16:40:09 -> setup record 16:42:38 (~149 s) with verified metadata cache; used as conservative ~150 s per eval process init estimate. Without metadata cache, 815 repeated metadata.yaml parses ~0.49 s each (~400 s) would add ~7 min per eval.",
            "rollout_steps_basis": "Upper bound per internal 16-clip batch = min(--max-steps 2500, max clip frames); assumes every cohort member runs to clip end (early failures only reduce steps). Actual steps are logged per batch by eval_tracker.",
            "per_step_sensitivity_note": "No GPU evaluation was run during CPU preparation, so 128-env eval step cost is not directly measured; table gives sensitivity 20-150 ms/step. Benchmark measured ~140 ms/vec-step at 512 envs and ~414 ms/vec-step at 2048 envs for training collect (including post-processing); evals at 128 envs are expected below that. The queue records measured batch timestamps/durations and refines estimates after each step.",
        },
        "fixed": {k: fixed[k] for k in ("clips", "episodes_expected", "num_batches", "upper_bound_rollout_steps", "frames_selected_sum")},
        "full": {k: full[k] for k in ("clips", "episodes_expected", "num_batches", "upper_bound_rollout_steps", "frames_selected_sum")},
        "sensitivity_upper_bound": rows,
        "budget_snapshot": budget,
        "video_time_note": "Even the conservative 150 ms/step upper bound for all 8 evals plus ~3.4 h training remaining at dry-run is well within the 36 GPU-hour budget snapshot; A can use the table to reserve video/analysis time.",
    }


def build_plan(args, manifests: dict, run_info: dict, steps: list[dict], readiness: dict) -> dict:
    return {
        "ts": now_iso(),
        "mode": "execute" if args.execute else "dry-run",
        "dry_run_only": not args.execute,
        "script": str(Path(__file__).resolve()),
        "python": sys.executable,
        "root": str(ROOT),
        "dataset": str(DATASET),
        "task": TASK,
        "seed": SEED,
        "robust_arguments": ROBUST_ARGS,
        "protocol": {
            "episodes_per_clip": EPISODES,
            "num_envs": NUM_ENVS,
            "clips_per_batch": PER_BATCH,
            "max_steps": MAX_STEPS,
            "success_rule": "upstream eval_tracker robust defaults unchanged; wrapper p1eval_select.py --execute pins seed 42 via PYTHONHASHSEED/random/numpy/torch/cfg.seed",
            "manifest_sha256": manifests["manifest_sha256"],
            "fixed_clip_count": len(manifests["fixed_names"]),
            "full_clip_count": len(manifests["all_names"]),
            "fixed_categories": len(manifests["fixed_required_categories"]),
            "full_categories": len(manifests["all_categories"]),
        },
        "run_dir": run_info,
        "results_root": str(Path(steps[0]["out_dir"]).parent if steps else (QUEUE_DIR / "attempts" / args.attempt_label / "results" if args.attempt_label else RESULTS_DEFAULT)),
        "metadata_cache_hook": ensure_hook(),
        "steps": steps,
        "cohort_plan": {"fixed": cohort_plan(manifests, "fixed"), "full": cohort_plan(manifests, "full")},
        "readiness": readiness,
        "estimate": build_estimate(manifests, args.init_estimate_s),
        "validation_contract": [
            "raw JSON clips exactly equal expected cohort clip IDs in manifest/metadata order (55 fixed / 863 full), unique",
            "every clip episodes==8 denominator; totals 440 fixed / 6904 full; unfinished 0..8 each; sum unfinished matches batch logs",
            "batch log lines: expected internal batch count (4 fixed / 54 full), sequential indices, steps<=2500, per-batch log unfinished == sum raw unfinished of those 16 (or last 7/15) clip IDs",
            "required rates survive/success/strict_success/label_agreement finite in [0,1]; overall and family rates recomputed; optional NaNs allowed only when finished==0 or onsets==0",
            "max_xy_episodes keys/lengths equal finished episodes per clip and all values finite",
            "wrapper seed sidecar status=returned, seed 42, cohort/checkpoint/out exact, robust argv unchanged, PYTHONHASHSEED=42, observed cfg_seed=42",
            "p1eval_aggregate.py output: 28 categories, clips=55/863, episodes=440/6904, unfinished sum, per-category rates equal independent recalculation, clip_family_degeneration_preserved",
            "metadata cache verification lossless_verified=true with equal canonical parse hashes; hook marker in log; no traceback/OOM in log",
        ],
    }


def validate_raw_document(raw: dict, step: dict, manifests: dict, expected_names: list[str]) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    optional_nan: list[dict] = []
    unexpected_nonfinite: list[dict] = []
    rows = raw.get("clips")
    if not isinstance(rows, list):
        return {"ok": False, "errors": ["raw JSON has no clips list"], "warnings": []}
    for key in ("checkpoint", "task", "mode", "overall", "families", "clips", "max_xy_episodes"):
        if key not in raw:
            errors.append(f"raw JSON missing required key {key}")
    if raw.get("checkpoint") != step["checkpoint"]:
        errors.append(f"raw checkpoint {raw.get('checkpoint')!r} != {step['checkpoint']!r}")
    if raw.get("task") != TASK:
        errors.append(f"raw task {raw.get('task')!r} != {TASK!r}")
    if raw.get("mode") != "robust":
        errors.append(f"raw mode {raw.get('mode')!r} != robust")
    got_names = [r.get("clip") for r in rows if isinstance(r, dict)]
    if len(rows) != len(expected_names):
        errors.append(f"clip count {len(rows)} != expected {len(expected_names)}")
    if got_names != expected_names:
        missing = sorted(set(expected_names) - set(got_names))
        extra = sorted(set(got_names) - set(expected_names))
        errors.append(f"clip IDs/order mismatch (missing={missing[:5]}, extra={extra[:5]}, got={len(got_names)})")
    if len(set(got_names)) != len(got_names):
        errors.append("duplicate clip IDs in raw JSON")
    max_xy = raw.get("max_xy_episodes") if isinstance(raw.get("max_xy_episodes"), dict) else {}
    row_summaries = []
    total_episodes = 0
    total_unfinished = 0
    total_finished = 0
    for row in rows:
        if not isinstance(row, dict):
            errors.append("non-dict clip row")
            continue
        name = row.get("clip")
        ep = row.get("episodes")
        unf = row.get("unfinished")
        if not isinstance(ep, int) or isinstance(ep, bool) or ep != EPISODES:
            errors.append(f"{name}: episodes={ep!r} != {EPISODES}")
        if not isinstance(unf, int) or isinstance(unf, bool) or not (0 <= unf <= EPISODES):
            errors.append(f"{name}: unfinished={unf!r} outside 0..{EPISODES}")
            unf_i = 0
        else:
            unf_i = unf
        ep_i = ep if isinstance(ep, int) and not isinstance(ep, bool) else 0
        finished = ep_i - unf_i
        total_episodes += ep_i
        total_unfinished += unf_i
        total_finished += max(0, finished)
        for k in RATE_KEYS:
            v = row.get(k)
            if not is_rate(v):
                errors.append(f"{name}: {k}={v!r} not finite rate in [0,1]")
        if row.get("family") != "stepping":
            warnings.append(f"{name}: family={row.get('family')!r} (expected stepping)")
        mx = row.get("max_xy_median")
        if finished > 0:
            if not is_num(mx):
                errors.append(f"{name}: max_xy_median={mx!r} non-finite with finished={finished}")
        else:
            if isinstance(mx, float) and math.isnan(mx):
                optional_nan.append({"clip": name, "field": "max_xy_median", "reason": "finished==0"})
            else:
                errors.append(f"{name}: max_xy_median={mx!r} unexpected with finished==0")
        onsets = row.get("onsets")
        if not isinstance(onsets, int) or isinstance(onsets, bool) or onsets < 0:
            errors.append(f"{name}: onsets={onsets!r} invalid")
            onsets_i = 0
        else:
            onsets_i = onsets
        for k in ("onset_err_median", "onset_err_p90"):
            v = row.get(k)
            if onsets_i > 0:
                if not is_num(v) or float(v) < 0:
                    errors.append(f"{name}: {k}={v!r} invalid with onsets={onsets_i}")
            else:
                if isinstance(v, float) and math.isnan(v):
                    optional_nan.append({"clip": name, "field": k, "reason": "onsets==0"})
                else:
                    errors.append(f"{name}: {k}={v!r} unexpected with onsets==0")
        if finished > 0:
            vals = max_xy.get(name)
            if not isinstance(vals, list) or len(vals) != finished:
                errors.append(f"{name}: max_xy_episodes length {len(vals) if isinstance(vals, list) else vals!r} != finished {finished}")
            elif not all(is_num(v) and float(v) >= 0 for v in vals):
                errors.append(f"{name}: max_xy_episodes contains non-finite/negative value")
        else:
            if name in max_xy:
                warnings.append(f"{name}: max_xy_episodes present for zero finished episodes")
        row_summaries.append(
            {
                "clip": name,
                "episodes": ep_i,
                "unfinished": unf_i,
                "finished": max(0, finished),
                "survive": row.get("survive"),
                "success": row.get("success"),
                "strict_success": row.get("strict_success"),
                "label_agreement": row.get("label_agreement"),
                "max_xy_median": mx if is_num(mx) else None,
                "onsets": onsets_i,
            }
        )
    expected_total = len(expected_names) * EPISODES
    if total_episodes != expected_total:
        errors.append(f"total episodes {total_episodes} != expected {expected_total}")
    if total_unfinished > total_episodes:
        errors.append(f"total unfinished {total_unfinished} > episodes {total_episodes}")
    valid_rows = [r for r in rows if isinstance(r, dict) and r.get("episodes", 0) > 0]
    overall = raw.get("overall")
    overall_recomputed = {}
    if not isinstance(overall, dict):
        errors.append("raw overall missing/not dict")
    else:
        for k in RATE_KEYS:
            v = overall.get(k)
            if not is_rate(v):
                errors.append(f"overall {k}={v!r} not finite rate")
            if valid_rows:
                rec = sum(float(r[k]) for r in valid_rows) / len(valid_rows) if all(is_rate(r.get(k)) for r in valid_rows) else None
                overall_recomputed[k] = rec
                if rec is None or not is_num(v) or abs(float(v) - rec) > 1e-9:
                    errors.append(f"overall {k}={v!r} != recomputed {rec!r}")
    families = raw.get("families")
    expected_family_set = {"stepping"}
    family_report = {}
    if not isinstance(families, dict):
        errors.append("raw families missing/not dict")
    else:
        if set(families.keys()) != expected_family_set:
            errors.append(f"families keys {sorted(families.keys())} != {sorted(expected_family_set)}")
        for fam_name, fam in families.items():
            if not isinstance(fam, dict):
                errors.append(f"family {fam_name} not dict")
                continue
            if fam.get("clips") != len(rows):
                errors.append(f"family {fam_name} clips {fam.get('clips')} != {len(rows)}")
            if fam.get("episodes") != total_finished:
                errors.append(f"family {fam_name} episodes {fam.get('episodes')} != finished episodes {total_finished}")
            for k in RATE_KEYS:
                v = fam.get(k)
                if not is_rate(v):
                    errors.append(f"family {fam_name} {k}={v!r} not finite rate")
                else:
                    rec = sum(float(r[k]) for r in valid_rows) / len(valid_rows) if valid_rows and all(is_rate(r.get(k)) for r in valid_rows) else None
                    if rec is None or abs(float(v) - rec) > 1e-9:
                        errors.append(f"family {fam_name} {k}={v!r} != recomputed {rec!r}")
            q = fam.get("max_xy_median_p90_p99")
            if not isinstance(q, list) or len(q) != 3 or not all(is_num(x) for x in q):
                errors.append(f"family {fam_name} max_xy_median_p90_p99 invalid: {q!r}")
            oq = fam.get("onset_err_median_p90")
            if not isinstance(oq, list) or len(oq) != 2:
                errors.append(f"family {fam_name} onset_err_median_p90 invalid: {oq!r}")
            elif all(is_num(x) for x in oq):
                pass
            elif all(isinstance(x, float) and math.isnan(x) for x in oq):
                optional_nan.append({"clip": fam_name, "field": "family_onset_err", "reason": "no onsets"})
            else:
                errors.append(f"family {fam_name} onset_err_median_p90 has unexpected non-finite: {oq!r}")
            fmx = fam.get("final_xy_median")
            if total_finished > 0:
                if not is_num(fmx):
                    errors.append(f"family {fam_name} final_xy_median={fmx!r} non-finite with finished={total_finished}")
            elif isinstance(fmx, float) and math.isnan(fmx):
                optional_nan.append({"clip": fam_name, "field": "final_xy_median", "reason": "finished==0"})
            else:
                errors.append(f"family {fam_name} final_xy_median={fmx!r} unexpected")
            ended = fam.get("ended_by")
            if not isinstance(ended, dict):
                errors.append(f"family {fam_name} ended_by not dict")
            else:
                for k, v in ended.items():
                    if not is_num(v) or float(v) < 0:
                        errors.append(f"family {fam_name} ended_by[{k}]={v!r} invalid")
            family_report[fam_name] = {
                "clips": fam.get("clips"),
                "episodes": fam.get("episodes"),
                "survive": fam.get("survive"),
                "success": fam.get("success"),
                "strict_success": fam.get("strict_success"),
                "label_agreement": fam.get("label_agreement"),
                "ended_by": ended if isinstance(ended, dict) else None,
            }
    expected_mx_keys = {r["clip"] for r in rows if isinstance(r, dict) and isinstance(r.get("unfinished"), int) and r["unfinished"] < EPISODES}
    got_mx_keys = set(max_xy.keys())
    if got_mx_keys != expected_mx_keys:
        errors.append(f"max_xy_episodes keys mismatch: missing={sorted(expected_mx_keys - got_mx_keys)[:5]}, extra={sorted(got_mx_keys - expected_mx_keys)[:5]}")
    return {
        "ok": len(errors) == 0,
        "errors": errors[:50],
        "error_count": len(errors),
        "warnings": warnings[:30],
        "expected_clips": len(expected_names),
        "observed_clips": len(rows),
        "clip_ids_match_expected_order": got_names == expected_names,
        "expected_episodes_denominator": expected_total,
        "observed_episodes_sum": total_episodes,
        "finished_episodes_sum": total_finished,
        "unfinished_sum": total_unfinished,
        "episodes_per_clip_all_8": all(isinstance(r.get("episodes"), int) and not isinstance(r.get("episodes"), bool) and r.get("episodes") == EPISODES for r in rows),
        "required_rates_finite": not any("not finite rate" in e or "invalid" in e for e in errors),
        "optional_na_n_allowed_count": len(optional_nan),
        "optional_na_n_examples": optional_nan[:10],
        "unexpected_nonfinite": unexpected_nonfinite,
        "overall_recomputed": overall_recomputed,
        "overall": overall,
        "families": family_report,
        "rows_summary": row_summaries,
    }


def validate_sidecar(step: dict, fixed_regex: str) -> dict:
    errors = []
    path = Path(step["seed_sidecar"])
    if not path.is_file():
        return {"ok": False, "errors": [f"missing seed sidecar {path}"], "path": str(path)}
    try:
        sc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": [f"sidecar parse error: {exc}"], "path": str(path)}
    if sc.get("seed") != SEED:
        errors.append(f"sidecar seed {sc.get('seed')!r} != {SEED}")
    if sc.get("cohort") != step["cohort"]:
        errors.append(f"sidecar cohort {sc.get('cohort')!r} != {step['cohort']!r}")
    if sc.get("checkpoint") != step["checkpoint"]:
        errors.append(f"sidecar checkpoint mismatch")
    if sc.get("out") != step["raw_json"]:
        errors.append("sidecar out mismatch")
    if sc.get("status") != "returned":
        errors.append(f"sidecar status {sc.get('status')!r} != returned")
    if sc.get("pythonhashseed") != str(SEED):
        errors.append(f"sidecar pythonhashseed {sc.get('pythonhashseed')!r} != {SEED}")
    hs = sc.get("host_seed") or {}
    if hs.get("seed") != SEED:
        errors.append(f"sidecar host_seed.seed {hs.get('seed')!r} != {SEED}")
    if hs.get("cuda_available") is not True:
        errors.append(f"sidecar host_seed.cuda_available {hs.get('cuda_available')!r} != True")
    obs = sc.get("observed") or {}
    if obs.get("cfg_seed_assigned") != SEED:
        errors.append(f"sidecar observed.cfg_seed_assigned {obs.get('cfg_seed_assigned')!r} != {SEED}")
    if obs.get("cfg_seed_after_init") != SEED:
        errors.append(f"sidecar observed.cfg_seed_after_init {obs.get('cfg_seed_after_init')!r} != {SEED}")
    expected_argv = [
        step["checkpoint"], "--task", TASK, "--mode", "robust", "--episodes", str(EPISODES),
        "--num-envs", str(NUM_ENVS), "--max-steps", str(MAX_STEPS), "--xy-end", "0.5",
        "--xy-max", "1.0", "--z-end", "0.1", "--strict-eps", "0.35", "--out", step["raw_json"],
    ]
    if step["cohort"] == "fixed":
        expected_argv.extend(["--clip-regex", fixed_regex])
    got_argv = sc.get("argv_tail")
    if got_argv != expected_argv:
        errors.append(f"sidecar argv_tail mismatch: got={got_argv!r} expected={expected_argv!r}")
    return {"ok": len(errors) == 0, "errors": errors, "path": str(path), "status": sc.get("status"), "seed": sc.get("seed"), "cohort": sc.get("cohort"), "observed": obs, "host_seed": hs, "limitations": sc.get("limitations")}


def validate_aggregate(bycat_path: Path, raw: dict, row_names: list[str], pair_by_name: dict, expected_categories: list[str]) -> dict:
    errors = []
    if not bycat_path.is_file():
        return {"ok": False, "errors": [f"missing aggregate {bycat_path}"]}
    try:
        agg = json.loads(bycat_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": [f"aggregate parse error: {exc}"]}
    rows = raw.get("clips") or []
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        meta = pair_by_name.get(row.get("clip")) if isinstance(row, dict) else None
        if meta is None:
            errors.append(f"raw clip {row.get('clip') if isinstance(row, dict) else row!r} not in pairings")
            continue
        buckets[meta["category_directory"]].append(row)
    cats = agg.get("categories")
    if not isinstance(cats, list):
        return {"ok": False, "errors": ["aggregate categories missing"], "errors_count": len(errors)}
    if len(cats) != 28:
        errors.append(f"aggregate categories {len(cats)} != 28")
    got_dirs = [c.get("category_directory") for c in cats if isinstance(c, dict)]
    if got_dirs != sorted(expected_categories):
        errors.append(f"aggregate category directories mismatch")
    got_by_dir = {c.get("category_directory"): c for c in cats if isinstance(c, dict)}
    cat_details = []
    for directory in sorted(buckets):
        members = buckets[directory]
        exp = {
            "clips": len(members),
            "episodes": sum(int(r["episodes"]) for r in members),
            "unfinished": sum(int(r["unfinished"]) for r in members),
        }
        for k in RATE_KEYS:
            exp[k] = sum(float(r[k]) for r in members) / len(members)
        got = got_by_dir.get(directory)
        if got is None:
            errors.append(f"aggregate missing category {directory}")
            continue
        for k in ("clips", "episodes", "unfinished"):
            if got.get(k) != exp[k]:
                errors.append(f"aggregate {directory} {k}={got.get(k)!r} != recomputed {exp[k]!r}")
        for k in RATE_KEYS:
            v = got.get(k)
            if not is_rate(v):
                errors.append(f"aggregate {directory} {k}={v!r} not finite rate")
            elif abs(float(v) - exp[k]) > 1e-9:
                errors.append(f"aggregate {directory} {k}={v!r} != recomputed {exp[k]!r}")
        cat_details.append({"category_directory": directory, **exp})
    # totals
    clips_sum = sum(int(c.get("clips", 0)) for c in cats if isinstance(c, dict))
    eps_sum = sum(int(c.get("episodes", 0)) for c in cats if isinstance(c, dict))
    unf_sum = sum(int(c.get("unfinished", 0)) for c in cats if isinstance(c, dict))
    if clips_sum != len(rows):
        errors.append(f"aggregate clips sum {clips_sum} != {len(rows)}")
    if eps_sum != sum(int(r["episodes"]) for r in rows):
        errors.append(f"aggregate episodes sum {eps_sum} != raw episodes sum")
    if unf_sum != sum(int(r["unfinished"]) for r in rows):
        errors.append(f"aggregate unfinished sum {unf_sum} != raw unfinished sum")
    for k in ("clip_family_degeneration_preserved",):
        if agg.get(k) is not True:
            errors.append(f"aggregate {k}={agg.get(k)!r}")
    if agg.get("native_family_counts") != {"stepping": len(rows)}:
        errors.append(f"aggregate native_family_counts={agg.get('native_family_counts')!r}")
    if agg.get("max_xy_episodes_joinable") is not True:
        errors.append("aggregate max_xy_episodes_joinable != True")
    return {
        "ok": len(errors) == 0,
        "errors": errors[:50],
        "error_count": len(errors),
        "categories_count": len(cats),
        "clips_sum": clips_sum,
        "episodes_sum": eps_sum,
        "unfinished_sum": unf_sum,
        "clip_family_degeneration_preserved": agg.get("clip_family_degeneration_preserved"),
        "native_family_counts": agg.get("native_family_counts"),
        "categories": cat_details,
    }


def validate_log(log_path: Path, step: dict, cohort_info: dict, raw: dict | None) -> dict:
    errors = []
    warnings = []
    if not log_path.is_file():
        return {"ok": False, "errors": [f"missing eval log {log_path}"]}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    batch_events = []
    malformed_batch = 0
    for ln in lines:
        m = BATCH_RE.match(ln)
        if m:
            batch_events.append(
                {
                    "batch": int(m.group(1)),
                    "total_batches": int(m.group(2)),
                    "steps": int(m.group(3)),
                    "unfinished": int(m.group(4)),
                }
            )
        elif ln.startswith("batch "):
            malformed_batch += 1
    error_lines = [
        ln[:300] for ln in lines
        if any(x in ln for x in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "torch.OutOfMemoryError"))
    ]
    cache_markers = [ln[:300] for ln in lines if "[P1EVAL_META_CACHE]" in ln]
    overall_events = []
    for ln in lines:
        m = OVERALL_RE.match(ln)
        if m:
            overall_events.append(
                {
                    "clips": int(m.group(1)),
                    "episodes": int(m.group(2)),
                    "unfinished": int(m.group(3)),
                    "survive": float(m.group(4)),
                    "success": float(m.group(5)),
                    "strict_success": float(m.group(6)),
                    "label_agreement": float(m.group(7)),
                    "raw_line": ln[:400],
                }
            )
    expected_batches = cohort_info["batches"]
    if malformed_batch:
        errors.append(f"{malformed_batch} malformed batch lines")
    if len(batch_events) != len(expected_batches):
        errors.append(f"batch log lines {len(batch_events)} != expected {len(expected_batches)}")
    raw_rows = raw.get("clips") if isinstance(raw, dict) else None
    raw_by_name = {r.get("clip"): r for r in raw_rows} if isinstance(raw_rows, list) else {}
    batch_rows = []
    log_unfinished_total = 0
    log_steps_total = 0
    for idx, exp in enumerate(expected_batches):
        got = batch_events[idx] if idx < len(batch_events) else None
        expected_names = exp["clip_ids"]
        raw_unfinished = 0
        raw_episodes = 0
        missing_in_raw = []
        for name in expected_names:
            r = raw_by_name.get(name)
            if r is None:
                missing_in_raw.append(name)
                continue
            raw_unfinished += int(r.get("unfinished", 0))
            raw_episodes += int(r.get("episodes", 0))
        rec = {
            "batch_index": idx + 1,
            "expected_clip_count": len(expected_names),
            "expected_episodes": len(expected_names) * EPISODES,
            "expected_upper_steps": exp["upper_bound_steps"],
            "expected_clip_ids": expected_names,
            "raw_unfinished_sum": raw_unfinished,
            "raw_episodes_sum": raw_episodes,
            "raw_clips_present": len(expected_names) - len(missing_in_raw),
            "missing_in_raw": missing_in_raw,
        }
        if got is None:
            errors.append(f"batch {idx+1}: missing log line")
            batch_rows.append(rec)
            continue
        rec.update({"log_batch": got["batch"], "log_total_batches": got["total_batches"], "log_steps": got["steps"], "log_unfinished": got["unfinished"]})
        if got["batch"] != idx + 1:
            errors.append(f"batch line index {got['batch']} != {idx+1}")
        if got["total_batches"] != len(expected_batches):
            errors.append(f"batch {idx+1}: total_batches {got['total_batches']} != {len(expected_batches)}")
        if not (1 <= got["steps"] <= MAX_STEPS):
            errors.append(f"batch {idx+1}: steps {got['steps']} outside 1..{MAX_STEPS}")
        if got["unfinished"] != raw_unfinished:
            errors.append(f"batch {idx+1}: log unfinished {got['unfinished']} != raw clip unfinished sum {raw_unfinished}")
        if got["unfinished"] > len(expected_names) * EPISODES:
            errors.append(f"batch {idx+1}: unfinished > episodes")
        if missing_in_raw:
            errors.append(f"batch {idx+1}: clips missing in raw: {missing_in_raw[:5]}")
        rec["unfinished_matches_raw"] = got["unfinished"] == raw_unfinished
        log_unfinished_total += got["unfinished"]
        log_steps_total += got["steps"]
        batch_rows.append(rec)
    total_episodes = expected_batches[-1]["batch_index"] * 0 if not expected_batches else sum(b["clips"] * EPISODES for b in expected_batches)
    if expected_batches:
        total_episodes = sum(len(b["clip_ids"]) * EPISODES for b in expected_batches)
    if log_unfinished_total > total_episodes:
        errors.append(f"log unfinished total {log_unfinished_total} > episodes {total_episodes}")
    if overall_events:
        ov = overall_events[-1]
        rec = {
            "clips": ov["clips"],
            "episodes": ov["episodes"],
            "unfinished": ov["unfinished"],
            "expected_clips": sum(len(b["clip_ids"]) for b in expected_batches),
            "expected_episodes": total_episodes,
        }
        if ov["clips"] != rec["expected_clips"]:
            errors.append(f"overall line clips {ov['clips']} != {rec['expected_clips']}")
        if ov["episodes"] != total_episodes:
            errors.append(f"overall line episodes {ov['episodes']} != {total_episodes}")
        if raw_rows is not None:
            raw_total_unfinished = sum(int(r.get("unfinished", 0)) for r in raw_rows if isinstance(r, dict))
            if ov["unfinished"] != raw_total_unfinished:
                errors.append(f"overall line unfinished {ov['unfinished']} != raw sum {raw_total_unfinished}")
            raw_overall = raw.get("overall") or {}
            for k_ln, k_raw in (("survive", "survive"), ("success", "success"), ("strict_success", "strict_success"), ("label_agreement", "label_agreement")):
                if not is_num(raw_overall.get(k_raw)):
                    errors.append(f"raw overall {k_raw} missing for log comparison")
                else:
                    printed = ov[k_ln]
                    if not is_num(printed) or abs(printed - float(raw_overall[k_raw])) > 0.0006:
                        errors.append(f"overall line {k_ln}={printed} vs raw {raw_overall[k_raw]} (beyond 3-decimal print tolerance)")
    else:
        rec = None
        errors.append("no overall summary line found in log")
    if error_lines:
        errors.append(f"error markers in eval log: {error_lines[:2]}")
    return {
        "ok": len(errors) == 0,
        "errors": errors[:50],
        "error_count": len(errors),
        "warnings": warnings,
        "log_lines": len(lines),
        "batch_lines_found": len(batch_events),
        "expected_batches": len(expected_batches),
        "sum_log_steps": log_steps_total,
        "sum_log_unfinished": log_unfinished_total,
        "expected_total_episodes": total_episodes,
        "overall_line": overall_events[-1] if overall_events else None,
        "overall_matches_raw": rec,
        "batch_details": batch_rows,
        "log_error_lines": error_lines[:10],
        "cache_markers": cache_markers[:5],
    }


def validate_cache(cache_path: Path, log_path: Path) -> dict:
    errors = []
    warnings = []
    rec = {"path": str(cache_path), "exists": cache_path.is_file()}
    if not cache_path.is_file():
        return {"ok": False, "errors": [f"missing metadata cache verification {cache_path}"], "warnings": []}
    try:
        d = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": [f"cache verification parse error: {exc}"], "warnings": []}
    ver = d.get("verification") or {}
    if ver.get("lossless_verified") is not True:
        errors.append(f"cache lossless_verified={ver.get('lossless_verified')!r}")
    if not ver.get("canonical_sha256_parse1") or ver.get("canonical_sha256_parse1") != ver.get("canonical_sha256_parse2"):
        errors.append("cache canonical parse hashes missing/different")
    hits = int(d.get("hits", 0))
    misses = int(d.get("misses", 0))
    if misses < 1:
        errors.append("cache misses<1 (first load not recorded)")
    if hits < 1:
        warnings.append("cache hits==0 (metadata cache proxy may not have been hit)")
    elif hits < 800:
        warnings.append(f"cache hits={hits} < 800 (expected ~814 repeated tile parses)")
    log_marker = False
    if log_path.is_file():
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                for _ in range(4000):
                    ln = f.readline()
                    if not ln:
                        break
                    if "[P1EVAL_META_CACHE] first_load" in ln:
                        log_marker = True
                        break
        except Exception:
            pass
    if not log_marker:
        errors.append("log missing [P1EVAL_META_CACHE] first_load marker")
    rec.update(
        {
            "hits": hits,
            "misses": misses,
            "total_metadata_loads": int(d.get("total_metadata_loads", hits + misses)),
            "lossless_verified": ver.get("lossless_verified"),
            "canonical_sha256_parse1": ver.get("canonical_sha256_parse1"),
            "canonical_sha256_parse2": ver.get("canonical_sha256_parse2"),
            "raw_sha256": ver.get("raw_sha256"),
            "size_bytes": ver.get("size_bytes"),
            "log_marker": log_marker,
            "warnings": warnings,
            "ok": len(errors) == 0,
            "errors": errors,
        }
    )
    rec["warnings"] = warnings
    return rec


def validate_step(step: dict, manifests: dict, run_info: dict, cohort_info: dict) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    raw_path = Path(step["raw_json"])
    log_path = Path(step["eval_log"])
    agg_path = Path(step["by_category"])
    cache_path = Path(step["metadata_cache_log"])
    raw = None
    raw_text = None
    if not raw_path.is_file():
        errors.append(f"missing raw JSON {raw_path}")
    else:
        try:
            raw_text = raw_path.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"raw JSON parse error: {exc}")
    raw_report = None
    if raw is not None:
        raw_report = validate_raw_document(raw, step, manifests, manifests["expected_names"][step["cohort"]])
        errors.extend(raw_report["errors"])
        warnings.extend(raw_report.get("warnings", []))
    log_report = validate_log(log_path, step, cohort_info, raw)
    errors.extend(log_report["errors"])
    sidecar_report = validate_sidecar(step, manifests["fixed_regex"])
    errors.extend(sidecar_report["errors"])
    agg_report = validate_aggregate(agg_path, raw or {}, manifests["expected_names"][step["cohort"]], manifests["pair_by_name"], manifests["all_categories"])
    errors.extend(agg_report["errors"])
    cache_report = validate_cache(cache_path, log_path)
    errors.extend(cache_report.get("errors", []))
    warnings.extend(cache_report.get("warnings", []))
    # File/checkpoint provenance hashes
    files_info = {}
    for label, p in (
        ("raw_json", raw_path),
        ("seed_sidecar", Path(step["seed_sidecar"])),
        ("by_category", agg_path),
        ("eval_log", log_path),
        ("aggregate_log", Path(step["aggregate_log"])),
        ("metadata_cache_verification", cache_path),
    ):
        if p.is_file():
            st = p.stat()
            files_info[label] = {"path": str(p), "size_bytes": st.st_size, "sha256": sha256_file(p)}
        else:
            files_info[label] = {"path": str(p), "exists": False}
    ckpt_info = {}
    for label, p in (
        ("model_checkpoint", Path(step["checkpoint"])),
        ("acp_state_sidecar", Path(step["acp_state"])),
        ("params_agent_yaml", Path(step["params_yaml"])),
    ):
        if p.is_file():
            st = p.stat()
            ckpt_info[label] = {"path": str(p), "size_bytes": st.st_size, "sha256": sha256_file(p)}
        else:
            ckpt_info[label] = {"path": str(p), "exists": False}
            errors.append(f"missing checkpoint provenance file {p}")
    nan_literal_count = 0
    if raw_text:
        nan_literal_count = len(re.findall(r"(?<![A-Za-z])NaN(?![A-Za-z])", raw_text))
    report = {
        "ok": len(errors) == 0,
        "validated_at": now_iso(),
        "step_id": step["id"],
        "cohort": step["cohort"],
        "iteration": step["iteration"],
        "raw_json": raw_report,
        "log": log_report,
        "seed_sidecar": sidecar_report,
        "aggregate": agg_report,
        "metadata_cache": cache_report,
        "finiteness": {
            "all_required_rates_finite": bool(raw_report and raw_report.get("required_rates_finite")),
            "overall_and_family_rates_finite": bool(
                raw_report and isinstance(raw_report.get("overall"), dict) and all(is_rate(raw_report["overall"].get(k)) for k in RATE_KEYS)
            ),
            "optional_na_n_allowed_count": (raw_report or {}).get("optional_na_n_allowed_count"),
            "unexpected_nonfinite_count": len((raw_report or {}).get("unexpected_nonfinite", [])),
            "raw_nan_literal_count": nan_literal_count,
            "note": "upstream json.dump may emit NaN only for optional fields when finished==0 / onsets==0; required rates/overall/family/max_xy_episodes must be finite.",
        },
        "coverage": {
            "expected_clips": len(manifests["expected_names"][step["cohort"]]),
            "observed_clips": (raw_report or {}).get("observed_clips"),
            "clip_ids_match_expected_order": (raw_report or {}).get("clip_ids_match_expected_order"),
            "expected_episodes_denominator": (raw_report or {}).get("expected_episodes_denominator"),
            "observed_episodes_sum": (raw_report or {}).get("observed_episodes_sum"),
            "finished_episodes_sum": (raw_report or {}).get("finished_episodes_sum"),
            "unfinished_sum": (raw_report or {}).get("unfinished_sum"),
            "batch_lines_found": log_report.get("batch_lines_found"),
            "expected_batches": log_report.get("expected_batches"),
        },
        "provenance": {"files": files_info, "checkpoints": ckpt_info},
        "errors": errors[:80],
        "error_count": len(errors),
        "warnings": warnings[:60],
        "warning_count": len(warnings),
    }
    return report


_QUEUE_STOP = {"signal": None}


def _child_env(step: dict) -> dict:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith(("P1TRAIN_", "P1BENCH_", "P1EVAL_HASH_REEXEC")):
            env.pop(k, None)
    env.update(step["env_overrides"])
    return env


def _aggregate_env() -> dict:
    """Sanitized env for the non-evaluation aggregate process.

    It must NOT inherit P1EVAL_META_CACHE_LOG / P1CAPTURE* / PYTHONPATH hook:
    otherwise its Python startup imports sitecustomize and overwrites the
    evaluation's metadata_cache_verification.json with zero reads at exit.
    """
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith(("P1TRAIN_", "P1BENCH_", "P1EVAL_", "P1CAPTURE")):
            env.pop(k, None)
    hook_abs = str(HOOK_DIR.resolve())
    raw_pp = env.get("PYTHONPATH", "")
    kept = []
    for part in raw_pp.split(os.pathsep):
        if not part:
            continue
        try:
            if os.path.abspath(part) == hook_abs:
                continue
        except Exception:
            pass
        kept.append(part)
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)
    return env


def _run_aggregate(step: dict) -> dict:
    raw = Path(step["raw_json"])
    bycat = Path(step["by_category"])
    agg_log = Path(step["aggregate_log"])
    if not raw.is_file():
        return {"ran": False, "reason": "raw JSON missing", "exitcode": None}
    t0 = time.time()
    try:
        with open(agg_log, "wb") as f:
            r = subprocess.run(
                step["aggregate_command"],
                cwd=ROOT,
                env=_aggregate_env(),
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=False,
            )
        rc = int(r.returncode)
    except Exception as exc:  # noqa: BLE001
        rc = -1
        try:
            with open(agg_log, "ab") as f:
                f.write(f"\n[queue] aggregate exception: {type(exc).__name__}: {exc}\n".encode())
        except Exception:
            pass
    return {
        "ran": True,
        "command": step["aggregate_command"],
        "exitcode": rc,
        "duration_s": round(time.time() - t0, 3),
        "log": str(agg_log),
        "by_category_exists": bycat.is_file(),
    }


def _timing_from_timeline(timeline: list[dict]) -> dict:
    batches = [ev for ev in timeline if ev.get("type") == "batch"]
    out = {"batch_events": len(batches), "sum_logged_steps": sum(int(b.get("steps", 0)) for b in batches)}
    if len(batches) >= 2:
        first, last = batches[0], batches[-1]
        dt = float(last["t_relative_s"]) - float(first["t_relative_s"])
        steps_b2n = sum(int(b.get("steps", 0)) for b in batches[1:])
        if dt > 0 and steps_b2n > 0:
            rate_s_per_step = dt / steps_b2n
            ms_per_step = rate_s_per_step * 1000.0
            init_est = float(first["t_relative_s"]) - int(first.get("steps", 0)) * rate_s_per_step
            out.update(
                {
                    "measured_from_batch_lines_2_to_n": True,
                    "rollout_window_s": round(dt, 3),
                    "rollout_window_steps": steps_b2n,
                    "measured_ms_per_step": round(ms_per_step, 3),
                    "measured_init_estimate_s": round(init_est, 3),
                }
            )
    return out


def execute_step(step: dict, manifests: dict, cohort_info: dict, args) -> dict:
    out_dir = Path(step["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=False)
    eval_log = Path(step["eval_log"])
    timeline_path = Path(step["timeline"])
    progress_path = out_dir / "progress.json"
    t0 = time.time()
    start_iso = now_iso()
    timeline: list[dict] = []
    timeline_lock = threading.Lock()
    started_evt = {"first_output_t": None}

    try:
        proc = subprocess.Popen(
            step["command"],
            cwd=ROOT,
            env=_child_env(step),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            bufsize=0,
        )
    except Exception as exc:  # noqa: BLE001
        rec = {
            "step_id": step["id"], "status": "failed", "error": f"spawn failed: {type(exc).__name__}: {exc}",
            "start_time": start_iso, "end_time": now_iso(), "duration_s": round(time.time() - t0, 3),
            "command": step["command"], "exitcode": None,
        }
        atomic_json(Path(step["step_json"]), rec)
        return rec
    pgid = os.getpgid(proc.pid)
    pid = proc.pid
    timeline.append({"type": "start", "t_relative_s": 0.0, "ts": time.time(), "pid": pid, "pgid": pgid})
    print(f"[QUEUE] STEP START {step['id']} pid={pid} out={out_dir}", flush=True)

    def _reader():
        try:
            with open(eval_log, "wb") as lf:
                for raw_line in iter(proc.stdout.readline, b""):
                    lf.write(raw_line)
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    tr = round(time.time() - t0, 3)
                    if started_evt["first_output_t"] is None:
                        started_evt["first_output_t"] = tr
                    m = BATCH_RE.match(line)
                    if m:
                        ev = {
                            "type": "batch", "t_relative_s": tr, "batch": int(m.group(1)),
                            "total_batches": int(m.group(2)), "steps": int(m.group(3)), "unfinished": int(m.group(4)),
                        }
                        with timeline_lock:
                            timeline.append(ev)
                        lf.flush()
                        try:
                            atomic_json(
                                progress_path,
                                {"step_id": step["id"], "ts": now_iso(), "elapsed_s": tr, "batch": ev["batch"],
                                 "total_batches": ev["total_batches"], "steps": ev["steps"], "unfinished": ev["unfinished"]},
                            )
                        except Exception:
                            pass
                    elif OVERALL_RE.match(line):
                        with timeline_lock:
                            timeline.append({"type": "overall", "t_relative_s": tr, "line": line[:400]})
                        lf.flush()
                    elif "[P1EVAL_META_CACHE] first_load" in line:
                        with timeline_lock:
                            timeline.append({"type": "cache_marker", "t_relative_s": tr, "line": line[:400]})
                        lf.flush()
                    if started_evt["first_output_t"] is not None and tr < 5.0:
                        lf.flush()
        except Exception as exc:  # noqa: BLE001
            with timeline_lock:
                timeline.append({"type": "reader_error", "t_relative_s": round(time.time() - t0, 3), "error": str(exc)})
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    reader = threading.Thread(target=_reader, name=f"eval-reader-{step['id']}", daemon=True)
    reader.start()
    timeout_hit = False
    pause_hit = None
    signal_hit = None
    sent_term = False
    while True:
        rc = proc.poll()
        if rc is not None:
            break
        now = time.time()
        elapsed = now - t0
        if elapsed > args.step_timeout_s and not sent_term:
            timeout_hit = True
            sent_term = True
            try:
                os.killpg(pgid, signal.SIGINT)
            except Exception:
                pass
            timeline.append({"type": "timeout_sigint", "t_relative_s": round(elapsed, 3)})
        elif not sent_term:
            st = read_project_state()
            if st.get("paused") or (st.get("ok") and not st.get("allows_running")):
                pause_hit = {"status": st.get("status"), "pause_reason": st.get("pause_reason")}
                sent_term = True
                try:
                    os.killpg(pgid, signal.SIGINT)
                except Exception:
                    pass
                timeline.append({"type": "pause_sigint", "t_relative_s": round(elapsed, 3), "state": pause_hit})
            elif _QUEUE_STOP["signal"] is not None:
                signal_hit = _QUEUE_STOP["signal"]
                sent_term = True
                try:
                    os.killpg(pgid, signal.SIGINT)
                except Exception:
                    pass
                timeline.append({"type": "signal_sigint", "t_relative_s": round(elapsed, 3), "signal": signal_hit})
        if sent_term:
            grace = 20.0
            t_send = now
            while proc.poll() is None and time.time() - t_send < grace:
                time.sleep(0.5)
            if proc.poll() is None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except Exception:
                    pass
            break
        time.sleep(1.0)
    exitcode = proc.wait()
    reader.join(timeout=15.0)
    end_iso = now_iso()
    duration = time.time() - t0
    timeline.append({"type": "finish", "t_relative_s": round(time.time() - t0, 3), "exitcode": exitcode})
    atomic_json(timeline_path, timeline)
    timing = _timing_from_timeline(timeline)
    agg = _run_aggregate(step)
    validation = validate_step(step, manifests, {}, cohort_info)
    atomic_json(Path(step["validation_json"]), validation)
    full_ok = bool(exitcode == 0 and not timeout_hit and pause_hit is None and signal_hit is None and agg.get("exitcode") == 0 and validation.get("ok"))
    status = "completed" if full_ok else "failed"
    if timeout_hit:
        status = "timeout"
    elif pause_hit is not None:
        status = "paused_stopped"
    elif signal_hit is not None:
        status = "signal_stopped"
    rec = {
        "step_id": step["id"],
        "cohort": step["cohort"],
        "iteration": step["iteration"],
        "status": status,
        "exitcode": exitcode,
        "timed_out": timeout_hit,
        "pause_detected": pause_hit,
        "queue_signal": signal_hit,
        "start_time": start_iso,
        "end_time": end_iso,
        "start_epoch": t0,
        "end_epoch": time.time(),
        "duration_s": round(duration, 3),
        "pid": pid,
        "pgid": pgid,
        "command": step["command"],
        "shell_command": step["shell_command"],
        "env_overrides": step["env_overrides"],
        "cwd": str(ROOT),
        "eval_log": step["eval_log"],
        "timeline": step["timeline"],
        "timeline_events": timeline,
        "aggregate": agg,
        "validation_ok": bool(validation.get("ok")),
        "validation_error_count": validation.get("error_count"),
        "validation_errors": validation.get("errors", [])[:10],
        "validation_warnings": validation.get("warnings", [])[:10],
        "measured_timing": timing,
        "paths": {k: step[k] for k in (
            "raw_json", "seed_sidecar", "by_category", "eval_log", "aggregate_log",
            "metadata_cache_log", "validation_json", "step_json",
        )},
    }
    atomic_json(Path(step["step_json"]), rec)
    print(
        f"[QUEUE] STEP END {step['id']} status={status} exit={exitcode} duration_s={duration:.1f} "
        f"validation_ok={rec['validation_ok']} measured_ms_per_step={timing.get('measured_ms_per_step')}",
        flush=True,
    )
    return rec


def execute_queue(args, manifests: dict, run_info: dict, steps: list[dict], readiness: dict, plan: dict) -> int:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = QUEUE_DIR / "queue.lock"
    lock_f = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[QUEUE] refuse: queue lock held: {lock_path}", flush=True)
        return 2
    lock_f.seek(0)
    lock_f.truncate()
    lock_f.write(f"{os.getpid()} {now_iso()}\n")
    lock_f.flush()
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = QUEUE_DIR / "queue_runs" / run_ts
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "plan_at_start.json", plan)
    queue_state_path = QUEUE_DIR / "queue_state.json"
    state = {
        "run_id": run_ts,
        "queue_pid": os.getpid(),
        "mode": "execute",
        "started_time": now_iso(),
        "start_epoch": time.time(),
        "status": "running",
        "results_root": plan["results_root"],
        "steps_total": len(steps),
        "steps_completed": [],
        "steps_skipped_existing": [],
        "steps_failed": [],
        "step_results": [],
        "refusal_reasons": [],
        "events": [],
    }
    atomic_json(queue_state_path, state)
    cohort_plans = {"fixed": cohort_plan(manifests, "fixed"), "full": cohort_plan(manifests, "full")}
    all_ok = True
    for step in steps:
        st = read_project_state()
        if st.get("paused") or not st.get("allows_running"):
            state["status"] = "stopped_paused_or_state_disallows"
            state["events"].append({"ts": now_iso(), "event": "stop_before_step", "state": st, "step": step["id"]})
            all_ok = False
            break
        procs = scan_processes()
        if procs["training"] or procs["eval"] or procs["p1robust_queue_other"]:
            state["status"] = "stopped_concurrent_process"
            state["events"].append({"ts": now_iso(), "event": "concurrent_process", "procs": procs, "step": step["id"]})
            all_ok = False
            break
        cls = classify_step_output(step)
        if cls["state"] == "complete_existing":
            state["steps_skipped_existing"].append(step["id"])
            state["events"].append({"ts": now_iso(), "event": "skip_complete_existing", "step": step["id"], "out_dir": step["out_dir"]})
            print(f"[QUEUE] SKIP existing complete {step['id']} ({step['out_dir']})", flush=True)
            atomic_json(queue_state_path, state)
            continue
        if cls["state"] == "conflict":
            state["status"] = "stopped_output_conflict"
            state["events"].append({"ts": now_iso(), "event": "output_conflict", "step": step["id"], "out_dir": step["out_dir"]})
            state["steps_failed"].append({"step": step["id"], "error": "output directory conflict", "out_dir": step["out_dir"]})
            all_ok = False
            break
        res = execute_step(step, manifests, cohort_plans[step["cohort"]], args)
        state["step_results"].append({k: res.get(k) for k in ("step_id", "status", "exitcode", "duration_s", "validation_ok", "measured_timing", "errors")})
        state["events"].append({"ts": now_iso(), "event": "step_finished", "step": step["id"], "status": res.get("status"), "validation_ok": res.get("validation_ok")})
        if res.get("status") == "completed":
            state["steps_completed"].append(step["id"])
        else:
            state["steps_failed"].append({"step": step["id"], "status": res.get("status"), "validation_errors": res.get("validation_errors")})
            all_ok = False
            atomic_json(queue_state_path, state)
            break
        # empirical refinement using measured rollout step rate
        mt = res.get("measured_timing") or {}
        if mt.get("measured_ms_per_step"):
            ms = float(mt["measured_ms_per_step"])
            fixed_steps = cohort_plans["fixed"]["upper_bound_rollout_steps"]
            full_steps = cohort_plans["full"]["upper_bound_rollout_steps"]
            remaining_fixed = len([s for s in steps if s["cohort"] == "fixed" and s["id"] not in state["steps_completed"] and s["id"] not in state["steps_skipped_existing"]])
            remaining_full = len([s for s in steps if s["cohort"] == "full" and s["id"] not in state["steps_completed"] and s["id"] not in state["steps_skipped_existing"]])
            init_s = float(mt.get("measured_init_estimate_s") or args.init_estimate_s)
            remaining_h = ((remaining_fixed * fixed_steps + remaining_full * full_steps) * ms / 1000.0 + (remaining_fixed + remaining_full) * init_s) / 3600.0
            state["measured_refinement"] = {
                "measured_ms_per_step": ms,
                "measured_init_estimate_s": round(init_s, 3),
                "remaining_upper_bound_estimate_h": round(remaining_h, 3),
                "note": "upper-bound step counts; empirical batch-line timing; updated after completed step",
            }
        atomic_json(queue_state_path, state)
    state["end_time"] = now_iso()
    state["duration_s"] = round(time.time() - state.get("start_epoch", time.time()), 3) if state.get("start_epoch") else None
    state["status"] = "completed" if all_ok and not state["steps_failed"] else state.get("status", "failed")
    if state["status"] == "running":
        state["status"] = "completed" if all_ok else "failed"
    atomic_json(queue_state_path, state)
    atomic_json(run_dir / "queue.json", state)
    try:
        lock_f.close()
    except Exception:
        pass
    print(f"[QUEUE] finished status={state['status']} completed={state['steps_completed']} skipped={state['steps_skipped_existing']} failed={state['steps_failed']}", flush=True)
    return 0 if state["status"] == "completed" else 1


def self_check(args) -> int:
    """CPU-only static + synthetic validation self-test; never launches eval/GPU."""
    result = {"mode": "self-check", "ts": now_iso(), "checks": {}, "errors": []}
    manifests = load_manifests()
    result["checks"]["manifest"] = {
        "fixed_clips": len(manifests["fixed_names"]),
        "full_clips": len(manifests["all_names"]),
        "fixed_categories": len(manifests["fixed_required_categories"]),
        "all_categories": len(manifests["all_categories"]),
        "manifest_sha256": manifests["manifest_sha256"],
        "ok": len(manifests["fixed_names"]) == 55 and len(manifests["all_names"]) == 863 and len(manifests["all_categories"]) == 28,
    }
    hook = ensure_hook()
    hook_src = HOOK_FILE.read_text(encoding="utf-8")
    result["checks"]["hook"] = {**hook, "targets_only_mesh_terrains": "instinct_mj.terrains.trimesh.mesh_terrains" in hook_src, "no_probe_refs": all(x not in hook_src for x in ("p1train", "p1bench", "ACPRunner", "train_on_dataset"))}
    # existing C scripts static checks (CPU-only, no torch/GPU import)
    for name, cmd in (
        ("p1eval_select_check", [sys.executable, "scripts/p1eval_select.py", "--check"]),
        ("p1eval_aggregate_self_check", [sys.executable, "scripts/p1eval_aggregate.py", "--self-check"]),
    ):
        try:
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
            payload = json.loads(r.stdout) if r.stdout.strip().startswith("{") else None
            result["checks"][name] = {"exitcode": r.returncode, "ok": bool(r.returncode == 0 and isinstance(payload, dict) and payload.get("ok") is True), "stdout_head": r.stdout[:300], "stderr": r.stderr[:300]}
        except Exception as exc:  # noqa: BLE001
            result["checks"][name] = {"ok": False, "error": str(exc)}
    run_info = resolve_run_dir(args.run_dir)
    results_root = QUEUE_DIR / "attempts" / args.attempt_label / "results" if args.attempt_label else RESULTS_DEFAULT
    steps = build_steps(manifests, Path(run_info["run_dir"]), results_root, None)
    fixed_plan = cohort_plan(manifests, "fixed")
    full_plan = cohort_plan(manifests, "full")
    result["checks"]["queue_plan"] = {
        "steps": [(s["id"], s["cohort"], s["iteration"]) for s in steps],
        "fixed_batches": fixed_plan["num_batches"],
        "full_batches": full_plan["num_batches"],
        "fixed_episodes": fixed_plan["episodes_expected"],
        "full_episodes": full_plan["episodes_expected"],
        "ok": [s["id"] for s in steps] == [sid for sid, _, _ in STEP_SPECS] and fixed_plan["num_batches"] == 4 and full_plan["num_batches"] == 54 and fixed_plan["episodes_expected"] == 440 and full_plan["episodes_expected"] == 6904,
    }
    # Synthetic fixed-cohort fixture to exercise validate_step CPU-only
    tmp = QUEUE_DIR / "self_check_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        step = dict(steps[0])
        for k in ("out_dir", "raw_json", "seed_sidecar", "by_category", "eval_log", "aggregate_log", "timeline", "step_json", "validation_json", "metadata_cache_log"):
            step[k] = str(tmp / Path(step[k]).name)
        out_dir = tmp
        names = manifests["expected_names"]["fixed"]
        pair_by_name = manifests["pair_by_name"]
        rows = []
        max_xy = {}
        for n in names:
            rows.append(
                {
                    "clip": n, "family": "stepping", "episodes": EPISODES, "unfinished": 0,
                    "survive": 0.5, "success": 0.5, "strict_success": 0.5, "label_agreement": 0.5,
                    "max_xy_median": 0.2, "onset_err_median": 0.01, "onset_err_p90": 0.01, "onsets": 8,
                }
            )
            max_xy[n] = [0.2] * EPISODES
        raw = {
            "checkpoint": step["checkpoint"], "task": TASK, "mode": "robust",
            "overall": {"survive": 0.5, "success": 0.5, "strict_success": 0.5, "label_agreement": 0.5},
            "families": {"stepping": {"survive": 0.5, "success": 0.5, "strict_success": 0.5, "label_agreement": 0.5, "clips": 55, "max_xy_median_p90_p99": [0.2, 0.2, 0.2], "episodes": 440, "onset_err_median_p90": [0.01, 0.01], "final_xy_median": 0.2, "ended_by": {"time_out": 1.0}}},
            "clips": rows, "max_xy_episodes": max_xy,
        }
        Path(step["raw_json"]).write_text(json.dumps(raw, indent=1), encoding="utf-8")
        log_lines = ["[P1EVAL_META_CACHE] first_load path=x size=227291 lossless_verified=True canonical_sha256=x"]
        for b in fixed_plan["batches"]:
            log_lines.append(f"batch {b['batch_index']} of {fixed_plan['num_batches']}: {b['upper_bound_steps']} steps, unfinished 0")
        log_lines.append("overall (mean over 55 clips, 440 episodes, 0 unfinished): survive 0.500 success 0.500 strict 0.500 label agreement 0.500")
        Path(step["eval_log"]).write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        expected_argv = [
            step["checkpoint"], "--task", TASK, "--mode", "robust", "--episodes", str(EPISODES),
            "--num-envs", str(NUM_ENVS), "--max-steps", str(MAX_STEPS), "--xy-end", "0.5",
            "--xy-max", "1.0", "--z-end", "0.1", "--strict-eps", "0.35", "--out", step["raw_json"],
            "--clip-regex", manifests["fixed_regex"],
        ]
        sidecar = {
            "seed": 42, "pythonhashseed": "42", "cohort": "fixed", "dataset": str(DATASET),
            "checkpoint": step["checkpoint"], "out": step["raw_json"], "argv_tail": expected_argv,
            "success_rule": "upstream eval_tracker robust defaults; wrapper does not change thresholds",
            "limitations": [], "status": "returned",
            "host_seed": {"seed": 42, "random": True, "numpy": True, "torch_manual_seed": True, "cuda_available": True},
            "observed": {"cfg_seed_assigned": 42, "cfg_seed_after_init": 42},
        }
        Path(step["seed_sidecar"]).write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        cache = {
            "hits": 814, "misses": 1, "total_metadata_loads": 815,
            "verification": {"lossless_verified": True, "canonical_sha256_parse1": "a", "canonical_sha256_parse2": "a", "raw_sha256": "b", "size_bytes": 227291},
        }
        Path(step["metadata_cache_log"]).write_text(json.dumps(cache, indent=1), encoding="utf-8")
        # run real aggregator on synthetic raw (CPU-only)
        agg_cmd = [sys.executable, "scripts/p1eval_aggregate.py", "--eval", step["raw_json"], "--out", step["by_category"]]
        ragg = subprocess.run(agg_cmd, cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
        Path(step["aggregate_log"]).write_text(ragg.stdout + ragg.stderr, encoding="utf-8")
        rep_ok = validate_step(step, manifests, run_info, fixed_plan)
        result["checks"]["synthetic_validator_pass"] = {"ok": rep_ok["ok"], "errors": rep_ok["errors"][:5], "coverage": rep_ok.get("coverage")}
        # mutate one episode denominator to check failure detection
        raw_bad = json.loads(json.dumps(raw))
        raw_bad["clips"][0]["episodes"] = 7
        Path(step["raw_json"]).write_text(json.dumps(raw_bad, indent=1), encoding="utf-8")
        rep_bad = validate_step(step, manifests, run_info, fixed_plan)
        result["checks"]["synthetic_validator_detects_bad_denominator"] = {"ok": not rep_bad["ok"], "error_count": rep_bad["error_count"], "first_errors": rep_bad["errors"][:3]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ok_checks = {
        "manifest": result["checks"]["manifest"]["ok"],
        "hook": result["checks"]["hook"].get("targets_only_mesh_terrains") and result["checks"]["hook"].get("no_probe_refs"),
        "p1eval_select_check": result["checks"]["p1eval_select_check"]["ok"],
        "p1eval_aggregate_self_check": result["checks"]["p1eval_aggregate_self_check"]["ok"],
        "queue_plan": result["checks"]["queue_plan"]["ok"],
        "synthetic_validator_pass": result["checks"]["synthetic_validator_pass"]["ok"],
        "synthetic_validator_detects_bad_denominator": result["checks"]["synthetic_validator_detects_bad_denominator"]["ok"],
    }
    result["ok"] = all(ok_checks.values())
    result["ok_checks"] = ok_checks
    result["errors"] = [k for k, v in ok_checks.items() if not v]
    atomic_json(QUEUE_DIR / "self_check.json", result)
    print(json.dumps(result["ok_checks"], indent=1))
    print(f"[SELF-CHECK] ok={result['ok']} wrote {QUEUE_DIR / 'self_check.json'}", flush=True)
    return 0 if result["ok"] else 1


def print_dry_run_summary(plan: dict, args) -> None:
    print(f"[DRY-RUN] p1robust_queue plan (no evaluation/GPU started) ts={plan['ts']}")
    print(f"  run_dir={plan['run_dir']['run_dir']} (source={plan['run_dir']['source']})")
    print(f"  results_root={plan['results_root']} dataset={plan['dataset']} seed={SEED} robust_args={ROBUST_ARGS}")
    print(f"  metadata_cache_hook={plan['metadata_cache_hook']['path']} sha256={plan['metadata_cache_hook']['sha256']}")
    rd = plan["readiness"]
    print(f"  preflight ready_for_execute={rd['ready_for_execute']} blocking_reasons={rd['blocking_reasons']}")
    print(f"  project_state status={rd['project_state'].get('status')} pause={rd['project_state'].get('pause_reason')} allows_running={rd['project_state'].get('allows_running')}")
    print(f"  training_alive={rd['processes']['meta_pid_alive']} final_it={rd['train_exit']['final_it']} exitcode={rd['train_exit']['exitcode']} final_weights_complete={rd['final_weights_complete']}")
    print(f"  existing_complete={rd['complete_existing_steps']} conflicts={rd['conflict_steps']} disk_free_gib={rd['disk']['free_gib']}")
    print("  steps:")
    for s in plan["steps"]:
        cls = rd["outputs"].get(s["id"], {}).get("state")
        ck_exists = Path(s["checkpoint"]).is_file()
        sc_exists = Path(s["acp_state"]).is_file()
        print(f"    {s['id']}: cohort={s['cohort']} iter={s['iteration']} checkpoint_exists={ck_exists} acp_state_exists={sc_exists} out_state={cls} out={s['raw_json']}")
        print(f"      command: {s['shell_command']}")
    print("  estimate (upper-bound rollout steps; includes ~150 s init per eval; no GPU eval measured yet):")
    for row in plan["estimate"]["sensitivity_upper_bound"]:
        print(f"    per_step_ms={row['per_step_ms']:>3}: fixed_one={row['fixed_one_total_h']:.2f}h full={row['full_total_h']:.2f}h all8={row['all_8_total_h']:.2f}h")
    b = plan["estimate"]["budget_snapshot"]
    if b:
        print(f"  budget_snapshot: used_h={b['gpu_used_h_at_dry_run']} remaining_h={b['gpu_remaining_h_at_dry_run']} of {b['gpu_budget_h']}h (training still running)")
    print(f"  plan_written={QUEUE_DIR / 'plan.json'}" if not args.no_write_plan else "  plan_not_rewritten=--no-write-plan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="explicitly run the serial evaluation queue (default: dry-run only)")
    ap.add_argument("--check-execute-preconditions", action="store_true", help="CPU-only print execute preflight readiness/refusals; launches nothing")
    ap.add_argument("--self-check", action="store_true", help="CPU-only static and synthetic validation self-test; launches nothing")
    ap.add_argument("--run-dir", default=None, help="formal run directory containing model_<it>.pt checkpoints")
    ap.add_argument("--only", default=None, help="comma-separated step ids subset (default all 8)")
    ap.add_argument("--attempt-label", default=None, help="write results under artifacts/phase1/eval_queue/attempts/<label>/results instead of results/")
    ap.add_argument("--init-estimate-s", type=float, default=150.0, help="per-eval init overhead estimate seconds (default 150)")
    ap.add_argument("--step-timeout-s", type=float, default=21600.0, help="per-step timeout seconds (default 6h)")
    ap.add_argument("--no-write-plan", action="store_true", help="dry-run: do not update artifacts/phase1/eval_queue/plan.json")
    args = ap.parse_args()
    if args.execute and (args.check_execute_preconditions or args.self_check):
        raise SystemExit("--execute cannot be combined with --check-execute-preconditions/--self-check")
    if args.self_check:
        return self_check(args)
    manifests = load_manifests()
    run_info = resolve_run_dir(args.run_dir)
    only = None
    if args.only:
        only = [x.strip() for x in args.only.split(",") if x.strip()]
        valid_ids = [sid for sid, _, _ in STEP_SPECS]
        bad = [x for x in only if x not in valid_ids]
        if bad:
            raise SystemExit(f"unknown --only step ids {bad}; valid={valid_ids}")
    results_root = QUEUE_DIR / "attempts" / args.attempt_label / "results" if args.attempt_label else RESULTS_DEFAULT
    steps = build_steps(manifests, Path(run_info["run_dir"]), results_root, only)
    if not steps:
        raise SystemExit("no steps selected")
    # Only a real --execute queries GPU compute apps; pure CPU checks never touch nvidia-smi/GPU.
    preflight_mode = bool(args.execute)
    readiness = preflight_readiness(args, manifests, run_info, steps, execute_mode=preflight_mode)
    plan = build_plan(args, manifests, run_info, steps, readiness)
    if args.check_execute_preconditions:
        out = {"mode": "check-execute-preconditions", "ts": now_iso(), "ready_for_execute": readiness["ready_for_execute"], "blocking_reasons": readiness["blocking_reasons"], "readiness": readiness, "estimate": plan["estimate"]}
        atomic_json(QUEUE_DIR / "precheck_execute.json", out)
        print(json.dumps({"ready_for_execute": readiness["ready_for_execute"], "blocking_reasons": readiness["blocking_reasons"], "ready_check_written": str(QUEUE_DIR / "precheck_execute.json")}, ensure_ascii=False, indent=1))
        return 0 if readiness["ready_for_execute"] else 2
    if args.execute:
        if not readiness["ready_for_execute"]:
            refusal = {"mode": "execute-refused", "ts": now_iso(), "blocking_reasons": readiness["blocking_reasons"], "readiness": readiness}
            atomic_json(QUEUE_DIR / "execute_refused.json", refusal)
            print("[QUEUE] REFUSE execute; preconditions not met:")
            for rsn in readiness["blocking_reasons"]:
                print("  -", rsn)
            print(f"  wrote {QUEUE_DIR / 'execute_refused.json'}; no evaluation started.")
            return 2

        def _on_sig(signum, _frame):
            _QUEUE_STOP["signal"] = signum

        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)
        return execute_queue(args, manifests, run_info, steps, readiness, plan)
    if not args.no_write_plan:
        atomic_json(QUEUE_DIR / "plan.json", plan)
    print_dry_run_summary(plan, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
