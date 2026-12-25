#!/usr/bin/env python3
"""Single-instance launcher for A831_S1_HeightMap_Seed42 (worker B).

Default action is a read-only dry-run (no experiment directory, no GPU, no
child process).  ``--execute --authorized-by-a`` launches the ORIGINAL H0
``instinct_mj.scripts.acp.train_on_dataset`` CLI from scratch with the isolated
A831 hook on PYTHONPATH, holds an exclusive flock for the whole run, writes
launch meta / PID / log paths, and supervises the child together with the
detached monitor.  Any existing training process, existing weights or
non-empty train.log refuses the launch (no duplicate / accidental resume).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
B_DIR = ROOT / "artifacts/A831/B"
HOOK_DIR = B_DIR / "hook"
EVID_DIR = B_DIR / "run"
EXPERIMENT_DIR = ROOT / "experiments/phase1/A831_S1_HeightMap_Seed42"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
H0_PARAMS = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"
H0_ENV_SHA = "816151e76f57345850721daf57b2ad2325590784745c2752fb94ecc0941b25f5"
H0_AGENT_SHA = "89a6edf6a5c797051e23f09eace1341d7a9ff17f1acd5c3fb1000b9604515c76"
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
PAUSE_MARKER_NAME = "pause_marker.json"
TASK = "Instinct-ACP-Track-G1-v1"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, allow_nan=False)
    os.replace(tmp, path)


def append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line.rstrip("\n") + "\n")


def read_pause_marker(evidence_dir: Path) -> dict | None:
    p = Path(evidence_dir) / PAUSE_MARKER_NAME
    if not p.is_file():
        return None
    try:
        body = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        body = {"error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(body, dict):
        body = {"value": body}
    out = dict(body)
    out["path"] = str(p)
    return out


def stop_for_pause_marker(evidence_dir: Path, pgid: int, worker_log: Path, meta: dict | None = None, meta_path: Path | None = None) -> dict | None:
    marker = read_pause_marker(evidence_dir)
    if marker is None:
        return None
    reason = marker.get("reason") or marker.get("kind") or "unspecified"
    append_log(worker_log, f"[{now_iso()}] PAUSE MARKER {marker['path']} reason={reason} event={marker.get('notify_event')}: SIGINT pgid {pgid} (priority check)")
    ok = False
    err = None
    try:
        os.killpg(int(pgid), signal.SIGINT)
        ok = True
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        append_log(worker_log, f"[{now_iso()}] PAUSE MARKER SIGINT failed: {err}")
    if meta is not None:
        meta["pause_marker_stop_sigint_sent"] = ok
        meta["pause_marker_stop_reason"] = reason
        meta["pause_marker_path"] = marker["path"]
        meta["pause_marker_stop_ts"] = now_iso()
        if err:
            meta["pause_marker_stop_error"] = err
        if meta_path is not None:
            atomic_json(meta_path, meta)
    return marker


def scan_training_procs() -> list[dict]:
    out = []
    mypid = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == mypid:
            continue
        try:
            raw = Path(f"/proc/{d}/cmdline").read_bytes()
            parts = [x.decode("utf-8", errors="replace") for x in raw.split(b"\x00") if x]
        except Exception:
            continue
        if not parts:
            continue
        exe = os.path.basename(parts[0])
        if not (exe.startswith("python") or exe in ("accelerate", "torchrun")):
            continue
        is_train = "instinct_mj.scripts.acp.train_on_dataset" in parts
        is_launcher = any(p.endswith("a831_launch.py") for p in parts) and "--execute" in parts
        if is_train or is_launcher:
            out.append({"pid": int(d), "cmdline": " ".join(parts)[:400]})
    return out


def gpu_compute_apps() -> list[str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as exc:  # noqa: BLE001
        return [f"query_error: {exc}"]


def git_cmd(repo: Path, *a) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *a], text=True).strip()


def check_preconditions(args) -> tuple[list[str], dict]:
    errors = []
    info = {}
    # Explicit pause marker (quota-safe-stop) is checked FIRST, before state/GPU/process checks.
    pause_marker = read_pause_marker(Path(args.evidence_dir).resolve())
    info["pause_marker"] = pause_marker
    if pause_marker is not None:
        errors.append(f"explicit pause marker present (priority check): {pause_marker['path']} reason={pause_marker.get('reason') or pause_marker.get('kind')} event={pause_marker.get('notify_event')}")
    try:
        state = json.loads(Path(args.project_state).read_text(encoding="utf-8"))
        info["project_state_status"] = state.get("status")
        info["project_state_updated_at"] = state.get("updated_at")
        info["a831_gpu_used_s_state"] = state.get("a831_gpu_used_s")
        status = str(state.get("status", ""))
        pause = str(state.get("pause_reason", "") or "")
        if status.upper() in PAUSE_STATES or pause.upper() in PAUSE_STATES:
            errors.append(f"PROJECT_STATE pause state status={status!r} pause_reason={pause!r}")
        if status != "RUNNING":
            errors.append(f"PROJECT_STATE status is {status!r}, expected RUNNING")
        info["state"] = {"status": status, "pause_reason": state.get("pause_reason"), "updated_at": state.get("updated_at")}
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cannot read PROJECT_STATE.json: {exc}")

    procs = scan_training_procs()
    if procs:
        errors.append(f"duplicate training/launcher process(es) already running: {procs}")
    info["existing_procs"] = procs

    if args.execute or args.check_gpu:
        apps = gpu_compute_apps()
        info["gpu_compute_apps"] = apps
        if any(not a.startswith("query_error") for a in apps):
            errors.append(f"GPU has existing compute process(es): {apps}")
        elif apps and apps[0].startswith("query_error"):
            errors.append(f"GPU process query failed: {apps}")
    else:
        info["gpu_compute_apps"] = "skipped_in_cpu_dry_run"

    experiment_dir = Path(args.experiment_dir).resolve()
    historical = []
    if experiment_dir.exists():
        for pat in ("model_*.pt", "acp_state_*.pt"):
            historical += [str(p) for p in experiment_dir.rglob(pat)]
        if (experiment_dir / "logs/instinct_rl").exists():
            historical += [str(p) for p in (experiment_dir / "logs/instinct_rl").rglob("model_*.pt")]
        tl = experiment_dir / "train.log"
        if tl.exists() and tl.stat().st_size > 0:
            errors.append(f"experiment train.log already exists non-empty: {tl}")
    if historical:
        errors.append(f"existing A831 weights under {experiment_dir}: {historical[:5]}")
    info["existing_weights"] = historical[:10]
    info["experiment_dir_exists"] = experiment_dir.exists()

    free = os.statvfs(ROOT).f_bavail * os.statvfs(ROOT).f_frsize
    info["disk_free_gib"] = free / 2**30
    if free < 5 * 1024**3:
        errors.append(f"disk free {free / 2**30:.2f} GiB < 5 GiB")

    info["prefix"] = sys.prefix
    if str(Path(sys.prefix).resolve()) != str(ROOT / ".conda/acp"):
        errors.append(f"sys.prefix {sys.prefix} != project prefix")

    try:
        info["instinct_mj_head"] = git_cmd(ROOT / "InstinctMJ", "rev-parse", "HEAD")
        info["instinct_mj_clean"] = git_cmd(ROOT / "InstinctMJ", "status", "--porcelain") == ""
        info["mjlab_head"] = git_cmd(ROOT / "mjlab", "rev-parse", "HEAD")
        info["mjlab_clean"] = git_cmd(ROOT / "mjlab", "status", "--porcelain") == ""
        if not info["instinct_mj_head"].startswith("bfe11a7") or not info["instinct_mj_clean"]:
            errors.append("InstinctMJ not clean bfe11a7")
        if not info["mjlab_head"].startswith("ffdc192") or not info["mjlab_clean"]:
            errors.append("mjlab not clean ffdc192")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"git checks failed: {exc}")

    try:
        info["h0_env_sha256"] = sha256_file(H0_PARAMS / "env.yaml")
        info["h0_agent_sha256"] = sha256_file(H0_PARAMS / "agent.yaml")
        if info["h0_env_sha256"] != H0_ENV_SHA or info["h0_agent_sha256"] != H0_AGENT_SHA:
            errors.append("H0 env/agent params hash changed")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"H0 params check failed: {exc}")

    hook_files = {
        "hook/sitecustomize.py": HOOK_DIR / "sitecustomize.py",
        "hook/a831_lock.py": HOOK_DIR / "a831_lock.py",
        "monitor_a831.py": B_DIR / "monitor_a831.py",
    }
    info["hook_hashes"] = {}
    for name, p in hook_files.items():
        if not p.is_file():
            errors.append(f"missing hook file {p}")
        else:
            info["hook_hashes"][name] = sha256_file(p)

    pre = None
    pf = B_DIR / "evidence/cpu_preflight.json"
    if pf.is_file():
        try:
            pre = json.loads(pf.read_text(encoding="utf-8"))
        except Exception:
            pre = None
    info["cpu_preflight_ok"] = bool(isinstance(pre, dict) and pre.get("ok"))
    info["cpu_preflight_path"] = str(pf)
    if args.execute and not info["cpu_preflight_ok"]:
        errors.append("CPU preflight evidence missing or not ok; refusing GPU launch")

    # budget plan
    prior = args.prior_gpu_used_s
    if prior is None:
        try:
            prior = float(json.loads(Path(args.project_state).read_text(encoding="utf-8")).get("a831_gpu_used_s", 0.0) or 0.0)
        except Exception:
            prior = 0.0
    if args.prior_gpu_used_s is not None:
        prior = float(args.prior_gpu_used_s)
    train_cap = max(0.0, float(args.budget_limit_s) - prior - float(args.eval_reserve_s))
    info["budget"] = {
        "gpu_wall_limit_s": float(args.budget_limit_s),
        "prior_gpu_used_s": prior,
        "eval_reserve_s": float(args.eval_reserve_s),
        "training_wall_cap_s": train_cap,
        "budget_stop_margin_s": float(args.budget_stop_margin_s),
        "soft_stop_threshold_s": max(0.0, train_cap - float(args.budget_stop_margin_s)),
        "hard_remaining_s": max(0.0, float(args.budget_limit_s) - prior),
        "note": "cumulative GPU wall from launch includes init/compile/train; hook saves paired checkpoint at complete iteration boundary before collect when elapsed >= training_wall_cap - margin (default 60s); SIGINT at training_wall_cap is fallback only; evaluation reserve is protected",
    }
    if info["budget"]["hard_remaining_s"] <= 0:
        errors.append("no GPU budget remaining")
    if info["budget"]["training_wall_cap_s"] <= 0:
        errors.append("no training wall budget left after prior usage and evaluation reserve")
    info["command"] = build_command(args)
    info["command_string"] = " ".join(info["command"])
    info["env_overrides"] = build_env_overrides(args)
    info["planned_experiment_dir"] = str(experiment_dir)
    info["requires_execute_flag"] = "--execute --authorized-by-a"
    return errors, info


def build_command(args) -> list[str]:
    return [
        sys.executable, "-u", "-m", "instinct_mj.scripts.acp.train_on_dataset", args.task,
        "--num-envs", str(args.num_envs),
        "--device", args.device,
        "--agent.seed", str(args.seed),
        "--agent.max-iterations", str(args.max_iterations),
        "--agent.wm-only-iters", str(args.wm_only_iters),
        "--agent.save-interval", str(args.save_interval),
        "--agent.log-interval", str(args.log_interval),
    ]


def build_env_overrides(args) -> dict:
    return {
        "HOME": str((ROOT / "tmp/home").resolve()),
        "ACP_DATASET": str(DATASET.resolve()),
        "A831_TAG": "A831_S1_HeightMap_Seed42",
        "A831_PASSIVE_DIR": str((Path(args.evidence_dir).resolve() / "passive")),
        "A831_METADATA_CACHE": "1",
        "A831_H0_PARAMS_DIR": str(H0_PARAMS),
        "PYTHONPATH_prefix": str(HOOK_DIR.resolve()),
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": "<unset>",
        "cleared_env_prefixes": ["P1TRAIN_", "P1BENCH_", "P1CAPTURE"],
        "A831_FORCE_HOOK": "<unset>",
        "A831_BUDGET_STOP_MARGIN_S": str(getattr(args, "budget_stop_margin_s", 60.0)),
        "A831_TRAIN_WALL_CAP_S": "<set from budget.training_wall_cap_s at execute>",
        "A831_BUDGET_HARD_LIMIT_WALL_S": "<set from budget.hard_remaining_s at execute>",
        "A831_LAUNCH_EPOCH": "<set at execute right before Popen>",
    }


def clean_child_env(args) -> dict:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE")):
            continue
        if k in ("A831_FORCE_HOOK", "CUDA_VISIBLE_DEVICES"):
            continue
        env[k] = v
    ov = build_env_overrides(args)
    env["HOME"] = ov["HOME"]
    env["ACP_DATASET"] = ov["ACP_DATASET"]
    env["A831_TAG"] = ov["A831_TAG"]
    env["A831_PASSIVE_DIR"] = ov["A831_PASSIVE_DIR"]
    env["A831_METADATA_CACHE"] = "1"
    env["A831_H0_PARAMS_DIR"] = ov["A831_H0_PARAMS_DIR"]
    env["PYTHONUNBUFFERED"] = "1"
    env["A831_BUDGET_STOP_MARGIN_S"] = str(getattr(args, "budget_stop_margin_s", 60.0))
    pp = [str(HOOK_DIR.resolve())]
    for p in env.get("PYTHONPATH", "").split(":"):
        if p and "p1train_hook" not in p and "p1bench_hook" not in p and p not in pp:
            pp.append(p)
    env["PYTHONPATH"] = ":".join(pp)
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", help="actually launch (default: read-only dry-run)")
    ap.add_argument("--authorized-by-a", action="store_true", help="required with --execute after A sends launch signal")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-iterations", type=int, default=3000)
    ap.add_argument("--wm-only-iters", type=int, default=500)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--experiment-dir", default=str(EXPERIMENT_DIR))
    ap.add_argument("--evidence-dir", default=str(EVID_DIR))
    ap.add_argument("--project-state", default=str(PROJECT_STATE))
    ap.add_argument("--lock-file", default=None)
    ap.add_argument("--budget-limit-s", type=float, default=9360.0)
    ap.add_argument("--eval-reserve-s", type=float, default=1200.0)
    ap.add_argument("--budget-stop-margin-s", type=float, default=60.0)
    ap.add_argument("--prior-gpu-used-s", type=float, default=None)
    ap.add_argument("--monitor-interval", type=float, default=5.0)
    ap.add_argument("--check-gpu", action="store_true")
    ap.add_argument("--no-monitor", action="store_true")
    ap.add_argument("--no-orca", action="store_true")
    ap.add_argument("--orca-from", default=os.environ.get("ORCA_TERMINAL_HANDLE", ""))
    ap.add_argument("--task-id", default="")
    ap.add_argument("--dispatch-id", default="")
    args = ap.parse_args()

    evid = Path(args.evidence_dir).resolve()
    evid.mkdir(parents=True, exist_ok=True)
    lock_path = Path(args.lock_file).resolve() if args.lock_file else (evid / "train.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    lock_f = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        msg = f"[{now_iso()}] REFUSE duplicate launch: lock {lock_path} held by another process"
        print(msg, flush=True)
        append_log(evid / "worker.log", msg)
        return 2
    lock_f.seek(0)
    lock_f.truncate()
    lock_f.write(f"{os.getpid()} {now_iso()}\n")
    lock_f.flush()

    errors, info = check_preconditions(args)
    if args.execute and not args.authorized_by_a:
        errors.append("--execute requires --authorized-by-a (wait for A launch signal)")
    mode = "execute" if args.execute else "dry_run"
    report = {
        "ts": now_iso(),
        "mode": mode,
        "errors": errors,
        "ready": len(errors) == 0,
        "info": info,
        "lock_file": str(lock_path),
        "pid": os.getpid(),
    }
    atomic_json(evid / ("launch_refused.json" if errors else ("launch_check.json" if not args.execute else "launch_request.json")), report)
    if errors:
        print(f"[A831LAUNCH] REFUSE ({mode}): " + " | ".join(errors), flush=True)
        append_log(evid / "worker.log", f"[{now_iso()}] REFUSE ({mode}): " + " | ".join(errors))
        lock_f.close()
        return 3
    if not args.execute:
        print(json.dumps({"mode": "dry_run", "ready": True, "plan": {
            "command": info["command"],
            "experiment_dir": info["planned_experiment_dir"],
            "evidence_dir": str(evid),
            "passive_dir": str(evid / "passive"),
            "budget": info["budget"],
            "env_overrides": info["env_overrides"],
            "requires": "--execute --authorized-by-a",
        }}, indent=2))
        lock_f.close()
        return 0

    # ---------------- execute ----------------
    experiment_dir = Path(args.experiment_dir).resolve()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    passive_dir = evid / "passive"
    passive_dir.mkdir(parents=True, exist_ok=True)
    log_path = experiment_dir / "train.log"
    meta_path = evid / "launch_meta.json"
    exitcode_path = evid / "train.exitcode"
    worker_log = evid / "worker.log"
    if exitcode_path.exists():
        exitcode_path.unlink()
    env = clean_child_env(args)
    env["A831_TRAIN_WALL_CAP_S"] = f"{float(info['budget']['training_wall_cap_s']):.6f}"
    env["A831_BUDGET_HARD_LIMIT_WALL_S"] = f"{float(info['budget']['hard_remaining_s']):.6f}"
    env["A831_BUDGET_STOP_MARGIN_S"] = f"{float(args.budget_stop_margin_s):.6f}"
    cmd = info["command"]
    log_f = open(log_path, "ab")
    t_start = time.time()
    env["A831_LAUNCH_EPOCH"] = f"{t_start:.6f}"
    proc = subprocess.Popen(
        cmd, cwd=str(experiment_dir), env=env, stdin=subprocess.DEVNULL,
        stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
    )
    meta = {
        "experiment": "A831_S1_HeightMap_Seed42",
        "task": args.task,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "wm_only_iters": args.wm_only_iters,
        "save_interval": args.save_interval,
        "log_interval": args.log_interval,
        "seed": args.seed,
        "device": args.device,
        "command": cmd,
        "command_string": " ".join(cmd),
        "formal_dir": str(experiment_dir),
        "log_path": str(log_path),
        "passive_dir": str(passive_dir),
        "python": sys.executable,
        "dataset": str(DATASET.resolve()),
        "home": env["HOME"],
        "env_overrides": info["env_overrides"],
        "pid": proc.pid,
        "pgid": os.getpgid(proc.pid),
        "supervisor_pid": os.getpid(),
        "start_time": now_iso(),
        "start_epoch": t_start,
        "state_status_at_launch": info["state"]["status"],
        "state_updated_at_at_launch": info["state"]["updated_at"],
        "instinct_mj_head": info["instinct_mj_head"],
        "instinct_mj_clean": info["instinct_mj_clean"],
        "mjlab_head": info["mjlab_head"],
        "mjlab_clean": info["mjlab_clean"],
        "h0_env_sha256": info["h0_env_sha256"],
        "h0_agent_sha256": info["h0_agent_sha256"],
        "hook_hashes": info["hook_hashes"],
        "lock_file": str(lock_path),
        "exitcode_file": str(exitcode_path),
        "project_state": str(Path(args.project_state).resolve()),
        "budget_limit_s": float(args.budget_limit_s),
        "prior_gpu_used_s": float(info["budget"]["prior_gpu_used_s"]),
        "eval_reserve_s": float(args.eval_reserve_s),
        "budget_stop_margin_s": float(args.budget_stop_margin_s),
        "soft_stop_threshold_s": float(info["budget"]["soft_stop_threshold_s"]),
        "train_wall_cap_s": float(info["budget"]["training_wall_cap_s"]),
        "hard_limit_wall_s": float(info["budget"]["hard_remaining_s"]),
        "env_budget": {
            "A831_TRAIN_WALL_CAP_S": env.get("A831_TRAIN_WALL_CAP_S"),
            "A831_BUDGET_HARD_LIMIT_WALL_S": env.get("A831_BUDGET_HARD_LIMIT_WALL_S"),
            "A831_BUDGET_STOP_MARGIN_S": env.get("A831_BUDGET_STOP_MARGIN_S"),
            "A831_LAUNCH_EPOCH": env.get("A831_LAUNCH_EPOCH"),
        },
        "monitor_interval_s": args.monitor_interval,
        "orca_from": args.orca_from,
        "task_id": args.task_id,
        "dispatch_id": args.dispatch_id,
        "no_orca": bool(args.no_orca),
        "worker_log": str(worker_log),
    }
    atomic_json(meta_path, meta)
    append_log(worker_log, f"[{now_iso()}] START A831 pid={proc.pid} pgid={meta['pgid']} supervisor={os.getpid()} cwd={experiment_dir} log={log_path} cmd={' '.join(cmd)}")
    print(f"[A831LAUNCH] START pid={proc.pid} cmd={' '.join(cmd)} log={log_path}", flush=True)

    monitor_pid = None
    if not args.no_monitor:
        mon_log = open(evid / "monitor_daemon.log", "ab")
        mon_cmd = [sys.executable, "-u", str(B_DIR / "monitor_a831.py"), "--meta", str(meta_path), "--interval", str(args.monitor_interval)]
        mon = subprocess.Popen(mon_cmd, cwd=str(ROOT), env=env.copy(), stdin=subprocess.DEVNULL, stdout=mon_log, stderr=subprocess.STDOUT, start_new_session=True)
        monitor_pid = mon.pid
        meta["monitor_pid"] = monitor_pid
        meta["monitor_command"] = mon_cmd
        meta["monitor_log"] = str(evid / "monitor_daemon.log")
        atomic_json(meta_path, meta)
        append_log(worker_log, f"[{now_iso()}] MONITOR start pid={monitor_pid} interval_s={args.monitor_interval}")

    stop_sig = {"sig": None}

    def _on_sig(signum, _frame):
        stop_sig["sig"] = signum
        try:
            os.killpg(meta["pgid"], signal.SIGINT)
        except Exception:
            pass

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    budget_stopped = False
    budget_fallback_sigint = False
    pause_marker_stopped = False
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            # Explicit monitor quota pause marker has priority over state/budget checks.
            if not pause_marker_stopped:
                marker = stop_for_pause_marker(evid, meta["pgid"], worker_log, meta, meta_path)
                if marker is not None:
                    pause_marker_stopped = True
            now = time.time()
            elapsed = now - t_start
            # pause state check
            try:
                st = json.loads(Path(args.project_state).read_text(encoding="utf-8"))
                status = str(st.get("status", ""))
                pause = str(st.get("pause_reason", "") or "")
                if (status.upper() in PAUSE_STATES or pause.upper() in PAUSE_STATES) and not budget_stopped:
                    budget_stopped = True
                    append_log(worker_log, f"[{now_iso()}] PAUSE state {status!r}/{pause!r}: SIGINT pgid {meta['pgid']}")
                    try:
                        os.killpg(meta["pgid"], signal.SIGINT)
                    except Exception:
                        pass
            except Exception:
                pass
            # Budget: the hook saves a paired checkpoint at a complete iteration boundary
            # when elapsed >= cap - margin (default 60 s before cap).  The SIGINT at cap is
            # only a fallback if the hook did not stop safely in time.
            cap = float(info["budget"]["training_wall_cap_s"])
            hard = float(info["budget"]["hard_remaining_s"])
            if elapsed >= cap and not budget_stopped:
                budget_stopped = True
                budget_fallback_sigint = True
                append_log(worker_log, f"[{now_iso()}] BUDGET FALLBACK SIGINT (hook soft stop did not exit before cap) elapsed={elapsed:.1f}s >= {cap:.1f}s: SIGINT pgid {meta['pgid']}")
                atomic_json(meta_path, meta)
                try:
                    os.killpg(meta["pgid"], signal.SIGINT)
                except Exception:
                    pass
            if elapsed >= hard - 15.0:
                append_log(worker_log, f"[{now_iso()}] BUDGET hard limit fallback elapsed={elapsed:.1f}s >= {hard - 15.0:.1f}s: SIGKILL pgid {meta['pgid']}")
                try:
                    os.killpg(meta["pgid"], signal.SIGKILL)
                except Exception:
                    pass
            time.sleep(2.0)
    finally:
        rc = proc.wait()
        end_time = now_iso()
        exitcode_path.write_text(f"{rc}\n", encoding="utf-8")
        meta.update({
            "end_time": end_time,
            "end_epoch": time.time(),
            "wall_s": time.time() - t_start,
            "exitcode": rc,
            "supervisor_stop_signal": stop_sig["sig"],
            "pause_marker_stopped": bool(pause_marker_stopped),
        })
        atomic_json(meta_path, meta)
        passive_final = None
        try:
            pf = passive_dir / "passive_final.json"
            if pf.is_file():
                passive_final = json.loads(pf.read_text(encoding="utf-8"))
        except Exception:
            passive_final = None
        exit_status = (passive_final or {}).get("status")
        atomic_json(evid / "budget.json", {
            "budget_limit_s": meta["budget_limit_s"],
            "prior_gpu_used_s": meta["prior_gpu_used_s"],
            "eval_reserve_s": meta["eval_reserve_s"],
            "budget_stop_margin_s": meta.get("budget_stop_margin_s"),
            "soft_stop_threshold_s": meta.get("soft_stop_threshold_s"),
            "training_wall_cap_s": meta["train_wall_cap_s"],
            "hard_limit_wall_s": meta["hard_limit_wall_s"],
            "this_run_wall_s": meta["wall_s"],
            "cumulative_gpu_wall_after_run_s": meta["prior_gpu_used_s"] + meta["wall_s"],
            "within_hard_limit": (meta["prior_gpu_used_s"] + meta["wall_s"]) <= meta["budget_limit_s"],
            "exitcode": rc,
            "exit_status": exit_status,
            "budget_stop": (passive_final or {}).get("budget_stop"),
            "budget_fallback_sigint_sent": bool(budget_fallback_sigint),
            "pause_marker_stopped": bool(pause_marker_stopped),
            "pause_marker_stop_sigint_sent": bool(meta.get("pause_marker_stop_sigint_sent", False)),
            "note": "only this training run wall is recorded here; A adds evaluation wall into PROJECT_STATE a831_gpu_used_s. budget_stop is distinct from completed.",
        })
        append_log(worker_log, f"[{end_time}] END A831 pid={proc.pid} exit={rc} wall_s={meta['wall_s']:.1f}")
        try:
            log_f.close()
        except Exception:
            pass
        lock_f.close()
    print(f"[A831LAUNCH] END pid={proc.pid} exit={rc} wall_s={meta['wall_s']:.1f}", flush=True)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
