#!/usr/bin/env python3
"""Reliable detached launcher + lock holder for formal H0_S1_HeightMap_Seed42 training.

Checks preconditions (state RUNNING, no duplicate training process, no historical
formal weights, GPU idle, disk >= 5 GiB, committed done_ids guard present), acquires
an exclusive flock on artifacts/phase1/train/train.lock, launches the ORIGINAL
train_on_dataset CLI from scratch in experiments/phase1/H0_S1_HeightMap_Seed42,
writes PID/command/time/paths to artifacts/phase1/train/launch_meta.json and
logs/workers/P1Train.log, then supervises the child (holding the lock) and spawns
the lightweight detached monitor.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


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


def scan_training_procs() -> list[dict]:
    out = []
    mypid = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == mypid:
            continue
        try:
            cmd = Path(f"/proc/{d}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
        except Exception:
            continue
        if "instinct_mj.scripts.acp.train_on_dataset" in cmd or "instinct_mj/scripts/acp/train_on_dataset.py" in cmd:
            out.append({"pid": int(d), "cmdline": cmd[:500]})
    return out


def gpu_compute_apps() -> list[str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=6, check=False,
        )
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as exc:  # noqa: BLE001
        return [f"query_error: {exc}"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--formal-dir", default=str(ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42"))
    ap.add_argument("--dataset", default=str(ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"))
    ap.add_argument("--task", default="Instinct-ACP-Track-G1-v1")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--max-iterations", type=int, default=30000)
    ap.add_argument("--wm-only-iters", type=int, default=500)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--evidence-dir", default=str(ROOT / "artifacts/phase1/train"))
    ap.add_argument("--worker-log", default=str(ROOT / "logs/workers/P1Train.log"))
    ap.add_argument("--project-state", default=str(ROOT / "PROJECT_STATE.json"))
    ap.add_argument("--monitor-interval", type=float, default=300.0)
    ap.add_argument("--no-monitor", action="store_true")
    args = ap.parse_args()

    evidence_dir = Path(args.evidence_dir).resolve()
    passive_dir = evidence_dir / "passive"
    formal_dir = Path(args.formal_dir).resolve()
    worker_log = Path(args.worker_log)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    passive_dir.mkdir(parents=True, exist_ok=True)
    lock_path = evidence_dir / "train.lock"
    meta_path = evidence_dir / "launch_meta.json"
    alert_path = evidence_dir / "ALERT.json"
    exitcode_path = evidence_dir / "train.exitcode"

    # ---- exclusive lock: prevents duplicate launches / supervisors ----
    lock_f = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        msg = f"[{now_iso()}] REFUSE duplicate launch: lock {lock_path} is held by another process"
        print(msg, flush=True)
        append_log(worker_log, msg)
        return 2
    lock_f.seek(0)
    lock_f.truncate()
    lock_f.write(f"{os.getpid()} {now_iso()}\n")
    lock_f.flush()

    # ---- preconditions ----
    errors = []
    state = {}
    try:
        state = json.loads(Path(args.project_state).read_text(encoding="utf-8"))
        status = str(state.get("status", ""))
        pause = state.get("pause_reason")
        if status.upper() in PAUSE_STATES or (isinstance(pause, str) and pause.upper() in PAUSE_STATES):
            errors.append(f"PROJECT_STATE pause state status={status!r} pause_reason={pause!r}")
        if status != "RUNNING":
            errors.append(f"PROJECT_STATE status is {status!r}, expected RUNNING")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cannot read PROJECT_STATE.json: {exc}")

    procs = scan_training_procs()
    if procs:
        errors.append(f"duplicate training process(es) already running: {procs}")
    apps = gpu_compute_apps()
    if any(not a.startswith("query_error") for a in apps):
        errors.append(f"GPU has existing compute process(es): {apps}")
    elif apps and apps[0].startswith("query_error"):
        errors.append(f"GPU process query failed: {apps}")

    historical = []
    if formal_dir.exists():
        for pat in ("model_*.pt", "acp_state_*.pt"):
            historical += [str(p) for p in formal_dir.rglob(pat)]
        if (formal_dir / "logs" / "instinct_rl").exists():
            existing = [str(p) for p in (formal_dir / "logs" / "instinct_rl").rglob("model_*.pt")]
            if existing:
                historical += existing
    if historical:
        errors.append(f"historical formal weights already exist under {formal_dir}: {historical[:5]}")
    if (formal_dir / "train.log").exists() and (formal_dir / "train.log").stat().st_size > 0:
        errors.append(f"formal train.log already exists non-empty: {formal_dir / 'train.log'}")

    disk = os.statvfs(ROOT)
    disk_free_bytes = disk.f_bavail * disk.f_frsize
    if disk_free_bytes < 5 * 1024 ** 3:
        errors.append(f"disk free {disk_free_bytes / 2**30:.2f} GiB < 5 GiB")

    instimj_head = ""
    instimj_clean = None
    root_head = ""
    try:
        instimj_head = subprocess.check_output(["git", "-C", str(ROOT / "InstinctMJ"), "rev-parse", "HEAD"], text=True).strip()
        instimj_clean = not bool(subprocess.check_output(["git", "-C", str(ROOT / "InstinctMJ"), "status", "--short"], text=True).strip())
        root_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        guard_src = subprocess.check_output(
            ["git", "-C", str(ROOT / "InstinctMJ"), "show", "HEAD:src/instinct_mj/rl/acp/runner.py"], text=True
        )
        guard_present = "if done_ids is not None:" in guard_src
        if not guard_present:
            errors.append("committed done_ids guard not found in InstinctMJ HEAD runner.py")
        if instimj_clean is False:
            errors.append("InstinctMJ working tree is dirty")
    except Exception as exc:  # noqa: BLE001
        guard_present = None
        errors.append(f"git/guard check failed: {exc}")

    if errors:
        rec = {
            "ts": now_iso(),
            "status": "REFUSED",
            "errors": errors,
            "state_status": state.get("status"),
            "existing_procs": procs,
            "gpu_apps": apps,
        }
        atomic_json(alert_path, rec)
        msg = f"[{now_iso()}] REFUSE launch: " + " | ".join(errors)
        print(msg, flush=True)
        append_log(worker_log, msg)
        lock_f.close()
        return 3

    # ---- child command (original CLI, exact requested arguments) ----
    python_exe = sys.executable
    cmd = [
        python_exe, "-u", "-m", "instinct_mj.scripts.acp.train_on_dataset", args.task,
        "--num-envs", str(args.num_envs),
        "--device", args.device,
        "--agent.seed", str(args.seed),
        "--agent.max-iterations", str(args.max_iterations),
        "--agent.wm-only-iters", str(args.wm_only_iters),
        "--agent.save-interval", str(args.save_interval),
        "--agent.log-interval", str(args.log_interval),
    ]
    env = os.environ.copy()
    env["HOME"] = str((ROOT / "tmp" / "home").resolve())
    env["ACP_DATASET"] = str(Path(args.dataset).resolve())
    env["P1TRAIN_TAG"] = "H0_S1_HeightMap_Seed42"
    env["P1TRAIN_PASSIVE_DIR"] = str(passive_dir)
    env["P1TRAIN_METADATA_CACHE"] = "1"
    hook_dir = str((ROOT / "scripts" / "p1train_hook").resolve())
    env["PYTHONPATH"] = hook_dir + ((":" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    formal_dir.mkdir(parents=True, exist_ok=True)
    log_path = formal_dir / "train.log"
    log_f = open(log_path, "ab")
    t_start = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(formal_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    meta = {
        "experiment": "H0_S1_HeightMap_Seed42",
        "task": args.task,
        "num_envs": args.num_envs,
        "max_iterations": args.max_iterations,
        "wm_only_iters": args.wm_only_iters,
        "save_interval": args.save_interval,
        "log_interval": args.log_interval,
        "seed": args.seed,
        "device": args.device,
        "profile_phases_default_false": True,
        "command": cmd,
        "command_string": " ".join(cmd),
        "formal_dir": str(formal_dir),
        "log_path": str(log_path),
        "passive_dir": str(passive_dir),
        "python": python_exe,
        "dataset": str(Path(args.dataset).resolve()),
        "home": env["HOME"],
        "env_overrides": {
            "HOME": env["HOME"],
            "ACP_DATASET": env["ACP_DATASET"],
            "P1TRAIN_TAG": env["P1TRAIN_TAG"],
            "P1TRAIN_PASSIVE_DIR": env["P1TRAIN_PASSIVE_DIR"],
            "P1TRAIN_METADATA_CACHE": env["P1TRAIN_METADATA_CACHE"],
            "PYTHONPATH_prefix": hook_dir,
        },
        "pid": proc.pid,
        "pgid": os.getpgid(proc.pid),
        "supervisor_pid": os.getpid(),
        "start_time": now_iso(),
        "start_epoch": t_start,
        "state_status_at_launch": state.get("status"),
        "state_updated_at_at_launch": state.get("updated_at"),
        "git_root_head": root_head,
        "git_instinctmj_head": instimj_head,
        "git_instinctmj_clean": instimj_clean,
        "done_ids_guard_committed": guard_present,
        "lock_file": str(lock_path),
        "exitcode_file": str(exitcode_path),
        "alert_file": str(alert_path),
        "monitor_interval_s": args.monitor_interval,
    }
    atomic_json(meta_path, meta)
    append_log(
        worker_log,
        f"[{now_iso()}] START formal H0_S1_HeightMap_Seed42 pid={proc.pid} pgid={meta['pgid']} "
        f"supervisor_pid={os.getpid()} cwd={formal_dir} log={log_path} cmd={' '.join(cmd)}",
    )
    print(f"[LAUNCH] START pid={proc.pid} cmd={' '.join(cmd)} log={log_path}", flush=True)

    # ---- spawn detached lightweight monitor ----
    monitor_script = ROOT / "scripts" / "p1train_monitor.py"
    monitor_pid = None
    if not args.no_monitor and monitor_script.is_file():
        mon_log = evidence_dir / "monitor_daemon.log"
        mon_out = open(mon_log, "ab")
        mon_cmd = [
            python_exe, "-u", str(monitor_script),
            "--meta", str(meta_path),
            "--interval", str(args.monitor_interval),
        ]
        mon = subprocess.Popen(
            mon_cmd, cwd=str(ROOT), env=env.copy(), stdin=subprocess.DEVNULL,
            stdout=mon_out, stderr=subprocess.STDOUT, start_new_session=True,
        )
        monitor_pid = mon.pid
        meta["monitor_pid"] = monitor_pid
        meta["monitor_command"] = mon_cmd
        meta["monitor_log"] = str(mon_log)
        atomic_json(meta_path, meta)
        append_log(worker_log, f"[{now_iso()}] MONITOR start pid={monitor_pid} interval_s={args.monitor_interval} log={mon_log}")

    # ---- supervise child; hold flock until training exits ----
    stop_sig = {"sig": None}

    def _on_sig(signum, _frame):
        stop_sig["sig"] = signum
        try:
            os.killpg(meta["pgid"], signal.SIGINT)
        except Exception:
            pass

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            time.sleep(5.0)
    finally:
        rc = proc.wait()
        end_time = now_iso()
        exitcode_path.write_text(f"{rc}\n", encoding="utf-8")
        meta.update({"end_time": end_time, "end_epoch": time.time(), "wall_s": time.time() - t_start, "exitcode": rc, "supervisor_stop_signal": stop_sig["sig"]})
        atomic_json(meta_path, meta)
        append_log(worker_log, f"[{end_time}] END formal H0_S1_HeightMap_Seed42 pid={proc.pid} exit={rc} wall_s={time.time() - t_start:.1f}")
        if rc != 0 and not Path(alert_path).exists():
            alert = {"ts": end_time, "status": "TRAINING_EXITED_NONZERO", "pid": proc.pid, "exitcode": rc, "meta": str(meta_path)}
            atomic_json(alert_path, alert)
        try:
            log_f.close()
        except Exception:
            pass
        lock_f.close()
    print(f"[LAUNCH] END pid={proc.pid} exit={rc} wall_s={time.time() - t_start:.1f}", flush=True)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
