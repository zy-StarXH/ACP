#!/usr/bin/env python3
"""Reliable serial supervisor for Phase 1 full-dataset lightweight benchmark (worker B).

Reads a queue file with one ``num_envs`` per line (512 first; 1024/2048 can be
appended while it runs), and runs the ORIGINAL
``python -m instinct_mj.scripts.acp.train_on_dataset Instinct-ACP-Track-G1-v1``
CLI sequentially in the foreground child process for each entry.

The child runs with HOME isolated to ``<project>/tmp/home`` and receives
measurement-only hooks via ``PYTHONPATH=scripts/p1bench_hook`` (sitecustomize.py).
This supervisor writes raw train logs, 1 Hz GPU/CPU/RSS monitor traces,
timestamped log events, metadata, exit codes and per-run analysis under
``artifacts/phase1/bench`` and milestones to ``logs/workers/P1B.log``.

No algorithm, network, optimizer, reward, batch, or shared-state file is changed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_STOP = {"signal": None}


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, allow_nan=False)
    os.replace(tmp, path)


def _append_line(path, line: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line if line.endswith("\n") else line + "\n")


class Monitor:
    def __init__(self, pid: int, log_path: Path, monitor_path: Path, events_path: Path, interval: float):
        self.pid = int(pid)
        self.pgid = os.getpgid(self.pid)
        self.log_path = log_path
        self.monitor_path = monitor_path
        self.events_path = events_path
        self.interval = interval
        self.t0 = time.time()
        self.log_pos = 0
        self.partial = b""
        self.prev_cpu = None
        self.prev_sys = None
        self.prev_t = None
        self.last_it = 0
        self.policy_captures = 0
        self.phase_lines = 0
        self.collect_lines = 0
        self.mon_f = open(monitor_path, "w", encoding="utf-8", buffering=1)
        self.ev_f = open(events_path, "w", encoding="utf-8", buffering=1)
        self.clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        self.page_kb = os.sysconf("SC_PAGE_SIZE") // 1024

    def _read_proc_status(self, pid: int) -> dict:
        out = {}
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "Threads:")):
                        k, v = line.split(":", 1)
                        parts = v.strip().split()
                        out[k] = int(parts[0])
        except Exception:
            pass
        return out

    def _pgrp_procs(self) -> dict:
        total_rss = 0
        total_cpu = 0
        n = 0
        try:
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open(f"/proc/{d}/stat", "r", encoding="utf-8", errors="replace") as f:
                        st = f.read()
                    rp = st.rfind(")")
                    parts = st[rp + 2 :].split()
                    pgrp = int(parts[2])
                    if pgrp != self.pgid:
                        continue
                    total_cpu += int(parts[11]) + int(parts[12])
                    with open(f"/proc/{d}/statm", "r", encoding="utf-8") as f:
                        sm = f.read().split()
                    total_rss += int(sm[1]) * self.page_kb
                    n += 1
                except Exception:
                    continue
        except Exception:
            pass
        return {"pgrp_rss_kb": total_rss, "pgrp_cpu_jiffies": total_cpu, "pgrp_procs": n}

    def _read_sys(self) -> dict:
        out = {}
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                kv = {}
                for line in f:
                    p = line.split()
                    if len(p) >= 2:
                        kv[p[0].rstrip(":")] = int(p[1])
            tot, avail = kv.get("MemTotal", 0), kv.get("MemAvailable", 0)
            out.update({"sys_mem_total_kb": tot, "sys_mem_available_kb": avail, "sys_mem_used_kb": tot - avail})
        except Exception:
            pass
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                parts = f.readline().split()
            vals = [int(x) for x in parts[1:]]
            out["sys_cpu_total_jiffies"] = sum(vals)
            out["sys_cpu_idle_jiffies"] = vals[3] + (vals[4] if len(vals) > 4 else 0)
        except Exception:
            pass
        try:
            out["loadavg"] = [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
        except Exception:
            pass
        return out

    def _read_gpu(self) -> dict:
        out = {}
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            for ln in r.stdout.splitlines():
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) < 8:
                    continue
                if int(parts[0]) != 0:
                    continue
                out.update(
                    {
                        "gpu_index": 0,
                        "gpu_name": parts[1],
                        "gpu_mem_used_mib": float(parts[2]),
                        "gpu_mem_total_mib": float(parts[3]),
                        "gpu_util_pct": float(parts[4]),
                        "gpu_mem_util_pct": float(parts[5]),
                        "gpu_power_w": None if parts[6] in ("[N/A]", "N/A", "") else float(parts[6]),
                        "gpu_temp_c": None if parts[7] in ("[N/A]", "N/A", "") else float(parts[7]),
                    }
                )
                break
            if not out:
                out["gpu_query_stderr"] = r.stderr.strip()[:200]
        except Exception as exc:  # noqa: BLE001
            out["gpu_query_error"] = str(exc)
        return out

    def _tail_log(self) -> list[dict]:
        events = []
        try:
            if not self.log_path.exists():
                return events
            with open(self.log_path, "rb") as f:
                f.seek(self.log_pos)
                chunk = f.read()
                self.log_pos = f.tell()
            if not chunk:
                return events
            data = self.partial + chunk
            lines = data.split(b"\n")
            self.partial = lines.pop() if lines else b""
            for raw in lines:
                line = raw.decode("utf-8", errors="replace")
                ev = None
                if line.startswith("it "):
                    try:
                        it = int(line.split()[1])
                        self.last_it = it
                        ev = {"type": "it", "it": it}
                    except Exception:
                        pass
                elif line.startswith("  phases it "):
                    try:
                        it = int(line.split()[2])
                        self.phase_lines += 1
                        if "policy_graph_captures 1" in line:
                            self.policy_captures = max(self.policy_captures, 1)
                        ev = {"type": "phases", "it": it, "policy_captures": self.policy_captures}
                    except Exception:
                        pass
                elif line.startswith("  collect it "):
                    self.collect_lines += 1
                    ev = {"type": "collect_prof"}
                elif "[P1BENCH]" in line or "[AMASS Motion]" in line or "[schedule]" in line or "[policy graph]" in line:
                    ev = {"type": "marker", "text": line[:400]}
                elif line.startswith("Traceback") or "OutOfMemory" in line or "CUDA out of memory" in line:
                    ev = {"type": "error_marker", "text": line[:400]}
                if ev is not None:
                    ev["ts"] = time.time()
                    events.append(ev)
        except Exception:
            pass
        return events

    def sample(self) -> dict:
        now = time.time()
        rec = {"t": round(now, 3), "ts": _now_iso(), "elapsed_s": round(now - self.t0, 3)}
        rec.update(self._read_gpu())
        st = self._read_proc_status(self.pid)
        rec.update({"main_" + k.lower() + "_kb": v for k, v in st.items()})
        try:
            with open(f"/proc/{self.pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                s = f.read()
            rp = s.rfind(")")
            parts = s[rp + 2 :].split()
            rec["main_cpu_jiffies"] = int(parts[11]) + int(parts[12])
            rec["main_state"] = parts[0]
        except Exception:
            pass
        pg = self._pgrp_procs()
        rec.update(pg)
        sysd = self._read_sys()
        rec.update(sysd)
        # CPU utilization deltas (main and pgrp) over the sampling interval
        if self.prev_t is not None and now > self.prev_t:
            dt = now - self.prev_t
            if "main_cpu_jiffies" in rec and self.prev_cpu is not None:
                rec["main_cpu_util_pct"] = round(
                    100.0 * (rec["main_cpu_jiffies"] - self.prev_cpu["main"]) / self.clk_tck / dt, 2
                )
            if "pgrp_cpu_jiffies" in rec and self.prev_cpu is not None:
                rec["pgrp_cpu_util_pct"] = round(
                    100.0 * (rec["pgrp_cpu_jiffies"] - self.prev_cpu["pgrp"]) / self.clk_tck / dt, 2
                )
            if "sys_cpu_total_jiffies" in rec and self.prev_sys is not None:
                dtotal = rec["sys_cpu_total_jiffies"] - self.prev_sys["total"]
                didle = rec["sys_cpu_idle_jiffies"] - self.prev_sys["idle"]
                if dtotal > 0:
                    rec["sys_cpu_util_pct"] = round(100.0 * (dtotal - didle) / dtotal, 2)
        self.prev_t = now
        if "main_cpu_jiffies" in rec:
            self.prev_cpu = {
                "main": rec["main_cpu_jiffies"],
                "pgrp": rec.get("pgrp_cpu_jiffies", 0),
            }
        if "sys_cpu_total_jiffies" in rec:
            self.prev_sys = {"total": rec["sys_cpu_total_jiffies"], "idle": rec["sys_cpu_idle_jiffies"]}
        try:
            rec["log_bytes"] = self.log_path.stat().st_size if self.log_path.exists() else 0
        except Exception:
            pass
        events = self._tail_log()
        for ev in events:
            try:
                self.ev_f.write(json.dumps(ev, allow_nan=False) + "\n")
            except Exception:
                pass
        rec["last_it"] = self.last_it
        rec["policy_captures"] = self.policy_captures
        rec["phases_lines"] = self.phase_lines
        rec["collect_prof_lines"] = self.collect_lines
        return rec

    def write(self, rec: dict) -> None:
        try:
            self.mon_f.write(json.dumps(rec, allow_nan=False) + "\n")
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.mon_f.close()
        except Exception:
            pass
        try:
            self.ev_f.close()
        except Exception:
            pass


def _read_pause_state(project_state: Path) -> str | None:
    try:
        d = json.loads(project_state.read_text(encoding="utf-8"))
        for k in ("status", "pause_reason"):
            v = d.get(k)
            if isinstance(v, str) and v.upper() in {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}:
                return v.upper()
    except Exception:
        pass
    return None


def _find_run_dirs(workdir: Path) -> list[dict]:
    out = []
    base = workdir / "logs" / "instinct_rl"
    if not base.is_dir():
        return out
    for run_dir in sorted(p for p in base.rglob("*") if p.is_dir()):
        if (run_dir / "params").is_dir() or any(run_dir.glob("model_*.pt")):
            files = {}
            for p in sorted(run_dir.rglob("*")):
                if p.is_file():
                    try:
                        files[str(p.relative_to(run_dir))] = int(p.stat().st_size)
                    except Exception:
                        pass
            out.append({"path": str(run_dir), "rel_to_workdir": str(run_dir.relative_to(workdir)), "files": files})
    return out


def run_one(args, num_envs: int, queue_path: Path) -> dict:
    tag = f"env{num_envs}"
    evidence_dir = Path(args.evidence_dir).resolve()
    exp_dir = Path(args.experiments_dir).resolve()
    hooks_dir = evidence_dir / f"{tag}_hooks"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    hooks_dir.mkdir(parents=True, exist_ok=True)
    workdir = exp_dir / tag
    if workdir.exists():
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        workdir = exp_dir / f"{tag}_attempt_{suffix}"
    workdir.mkdir(parents=True, exist_ok=False)

    log_path = evidence_dir / f"{tag}_train.log"
    monitor_path = evidence_dir / f"{tag}_monitor.jsonl"
    events_path = evidence_dir / f"{tag}_log_events.jsonl"
    meta_path = evidence_dir / f"{tag}_meta.json"
    exitcode_path = evidence_dir / f"{tag}_train.exitcode"
    if log_path.exists() or monitor_path.exists():
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_run = f"{tag}_{suffix}"
        log_path = evidence_dir / f"{tag_run}_train.log"
        monitor_path = evidence_dir / f"{tag_run}_monitor.jsonl"
        events_path = evidence_dir / f"{tag_run}_log_events.jsonl"
        meta_path = evidence_dir / f"{tag_run}_meta.json"
        exitcode_path = evidence_dir / f"{tag_run}_train.exitcode"
    else:
        tag_run = tag

    dataset = str(Path(args.dataset).expanduser().resolve())
    cmd = [
        args.python,
        "-u",
        "-m",
        "instinct_mj.scripts.acp.train_on_dataset",
        args.task,
        "--num-envs",
        str(num_envs),
        "--device",
        "cuda:0",
        "--agent.seed",
        str(args.seed),
        "--agent.wm-only-iters",
        str(args.wm_only_iters),
        "--agent.max-iterations",
        str(args.max_iterations),
        "--agent.profile-phases",
        "True",
        "--agent.log-interval",
        str(args.log_interval),
    ]
    env = os.environ.copy()
    env["HOME"] = str((ROOT / "tmp" / "home").resolve())
    env["ACP_DATASET"] = dataset
    env["P1BENCH_TAG"] = tag_run
    env["P1BENCH_EVIDENCE_DIR"] = str(hooks_dir)
    env["P1BENCH_NUM_ENVS"] = str(num_envs)
    hook_dir = str((ROOT / "scripts" / "p1bench_hook").resolve())
    env["PYTHONPATH"] = hook_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"

    meta = {
        "tag": tag_run,
        "num_envs": num_envs,
        "task": args.task,
        "dataset": dataset,
        "seed": args.seed,
        "wm_only_iters": args.wm_only_iters,
        "max_iterations": args.max_iterations,
        "log_interval": args.log_interval,
        "profile_phases": True,
        "command": cmd,
        "cwd": str(workdir),
        "log_path": str(log_path),
        "monitor_path": str(monitor_path),
        "log_events_path": str(events_path),
        "hooks_dir": str(hooks_dir),
        "home": env["HOME"],
        "pythonpath_prefix": hook_dir,
        "env_overrides": {
            "HOME": env["HOME"],
            "ACP_DATASET": dataset,
            "P1BENCH_TAG": tag_run,
            "P1BENCH_EVIDENCE_DIR": str(hooks_dir),
            "P1BENCH_NUM_ENVS": str(num_envs),
            "PYTHONPATH_prefix": hook_dir,
        },
        "start_time": _now_iso(),
        "start_epoch": time.time(),
        "supervisor_pid": os.getpid(),
        "supervisor_queue": str(queue_path),
    }
    with open(log_path, "wb") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        meta["pid"] = proc.pid
        _atomic_json(meta_path, meta)
        _append_line(
            args.worker_log,
            f"[{_now_iso()}] START {tag_run} num_envs={num_envs} pid={proc.pid} cwd={workdir} "
            f"cmd={' '.join(cmd)} log={log_path}",
        )
        print(f"[SUP] START {tag_run} pid={proc.pid} cmd={' '.join(cmd)}", flush=True)

        mon = Monitor(proc.pid, log_path, monitor_path, events_path, args.monitor_interval)
        status_path = evidence_dir / "status.json"
        stop_reason = None
        wall_limit_hit = False
        pause_hit = None
        t_start = time.time()
        last_status_write = 0.0
        final_rec = None
        try:
            while True:
                rc = proc.poll()
                rec = mon.sample()
                mon.write(rec)
                final_rec = rec
                now = time.time()
                if now - last_status_write >= 2.0 or rc is not None:
                    last_status_write = now
                    val_path = hooks_dir / "dataset_validation.json"
                    val_ok = None
                    if val_path.exists():
                        try:
                            val_ok = json.loads(val_path.read_text(encoding="utf-8")).get("ok")
                        except Exception:
                            val_ok = None
                    _atomic_json(
                        status_path,
                        {
                            "updated_at": _now_iso(),
                            "supervisor_pid": os.getpid(),
                            "current_tag": tag_run,
                            "num_envs": num_envs,
                            "child_pid": proc.pid,
                            "child_running": rc is None,
                            "elapsed_s": round(now - t_start, 1),
                            "last_it": mon.last_it,
                            "policy_captures": mon.policy_captures,
                            "phases_lines": mon.phase_lines,
                            "collect_prof_lines": mon.collect_lines,
                            "dataset_validation_ok": val_ok,
                            "gpu_util_pct": rec.get("gpu_util_pct"),
                            "gpu_mem_used_mib": rec.get("gpu_mem_used_mib"),
                            "main_rss_mb": round(rec.get("main_vmrss_kb", 0) / 1024.0, 1),
                            "log_bytes": rec.get("log_bytes"),
                            "queue": [ln for ln in queue_path.read_text().splitlines() if ln.strip()] if queue_path.exists() else [],
                        },
                    )
                if rc is not None:
                    break
                pause_state = _read_pause_state(Path(args.project_state))
                if pause_state is not None:
                    pause_hit = pause_state
                    stop_reason = f"pause_state:{pause_state}"
                    try:
                        os.killpg(mon.pgid, signal.SIGINT)
                    except Exception:
                        pass
                    break
                if _STOP["signal"] is not None:
                    stop_reason = f"supervisor_signal:{_STOP['signal']}"
                    try:
                        os.killpg(mon.pgid, signal.SIGINT)
                    except Exception:
                        pass
                    break
                if now - t_start > args.max_wall_s:
                    wall_limit_hit = True
                    stop_reason = f"wall_limit:{args.max_wall_s}s"
                    try:
                        os.killpg(mon.pgid, signal.SIGINT)
                    except Exception:
                        pass
                    break
                time.sleep(max(0.05, args.monitor_interval - (time.time() - now)))

            if proc.poll() is None:
                # graceful SIGINT window, then SIGKILL
                deadline = time.time() + args.kill_after_s
                while proc.poll() is None and time.time() < deadline:
                    time.sleep(0.5)
                if proc.poll() is None:
                    try:
                        os.killpg(mon.pgid, signal.SIGKILL)
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        pass
            try:
                final_rec = mon.sample()
                mon.write(final_rec)
            except Exception:
                pass
        finally:
            mon.close()
            rc = proc.wait()
            exitcode_path.write_text(str(rc) + "\n", encoding="utf-8")

    end_epoch = time.time()
    run_dirs = _find_run_dirs(workdir)
    val_path = hooks_dir / "dataset_validation.json"
    val = None
    if val_path.exists():
        try:
            val = json.loads(val_path.read_text(encoding="utf-8"))
        except Exception:
            val = None
    hook_summary_path = hooks_dir / "hook_summary.json"
    hook_summary = None
    if hook_summary_path.exists():
        try:
            hook_summary = json.loads(hook_summary_path.read_text(encoding="utf-8"))
        except Exception:
            hook_summary = None
    meta.update(
        {
            "end_time": _now_iso(),
            "end_epoch": end_epoch,
            "wall_s": round(end_epoch - meta["start_epoch"], 3),
            "exitcode": int(rc),
            "stop_reason": stop_reason,
            "wall_limit_hit": wall_limit_hit,
            "pause_hit": pause_hit,
            "run_dirs": run_dirs,
            "dataset_validation_ok": None if val is None else val.get("ok"),
            "hook_summary_present": bool(hook_summary),
            "hook_summary_status": None if hook_summary is None else hook_summary.get("status"),
            "hook_final_it": None if hook_summary is None else hook_summary.get("final_it"),
            "status_path": str(evidence_dir / "status.json"),
        }
    )
    _atomic_json(meta_path, meta)
    _append_line(
        args.worker_log,
        f"[{_now_iso()}] END {tag_run} num_envs={num_envs} pid={meta['pid']} exit={rc} wall_s={meta['wall_s']} "
        f"stop={stop_reason} dataset_validation_ok={meta['dataset_validation_ok']} "
        f"hook_status={meta['hook_summary_status']} final_it={meta['hook_final_it']} run_dirs={[d['rel_to_workdir'] for d in run_dirs]}",
    )
    print(
        f"[SUP] END {tag_run} exit={rc} wall_s={meta['wall_s']} stop={stop_reason} "
        f"validation_ok={meta['dataset_validation_ok']} hook={meta['hook_summary_status']}",
        flush=True,
    )

    # run analyzer for this tag if available
    analyzer = ROOT / "scripts" / "p1bench_analyze.py"
    if analyzer.is_file():
        try:
            r = subprocess.run(
                [sys.executable, str(analyzer), "--meta", str(meta_path), "--evidence-dir", str(evidence_dir)],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            with open(evidence_dir / f"{tag_run}_analyze.log", "w", encoding="utf-8") as f:
                f.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
            print(f"[SUP] analyze {tag_run} rc={r.returncode}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[SUP] analyze {tag_run} failed: {exc}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue", default=str(ROOT / "artifacts/phase1/bench/queue.txt"))
    ap.add_argument("--stop-file", default=str(ROOT / "artifacts/phase1/bench/queue.stop"))
    ap.add_argument("--evidence-dir", default=str(ROOT / "artifacts/phase1/bench"))
    ap.add_argument("--experiments-dir", default=str(ROOT / "experiments/phase1/bench"))
    ap.add_argument("--worker-log", default=str(ROOT / "logs/workers/P1B.log"))
    ap.add_argument("--project-state", default=str(ROOT / "PROJECT_STATE.json"))
    ap.add_argument("--task", default="Instinct-ACP-Track-G1-v1")
    ap.add_argument("--dataset", default=str(ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wm-only-iters", type=int, default=8)
    ap.add_argument("--max-iterations", type=int, default=34)
    ap.add_argument("--log-interval", type=int, default=1)
    ap.add_argument("--monitor-interval", type=float, default=1.0)
    ap.add_argument("--max-wall-s", type=float, default=2400.0)
    ap.add_argument("--kill-after-s", type=float, default=90.0)
    ap.add_argument("--parent-pid-file", default=str(ROOT / "artifacts/phase1/bench/supervisor.pid"))
    args = ap.parse_args()

    Path(args.parent_pid_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.parent_pid_file).write_text(str(os.getpid()) + "\n", encoding="utf-8")

    def _on_sig(signum, _frame):
        _STOP["signal"] = signum

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    queue_path = Path(args.queue)
    stop_file = Path(args.stop_file)
    _append_line(
        args.worker_log,
        f"[{_now_iso()}] SUPERVISOR start pid={os.getpid()} queue={queue_path} evidence={args.evidence_dir} "
        f"experiments={args.experiments_dir}",
    )
    idx = 0
    results = []
    while True:
        lines = []
        if queue_path.exists():
            for raw in queue_path.read_text(encoding="utf-8").splitlines():
                s = raw.strip()
                if s and not s.startswith("#"):
                    lines.append(s)
        pending = lines[idx:]
        if not pending:
            if stop_file.exists() or _STOP["signal"] is not None:
                break
            time.sleep(2.0)
            continue
        item = pending[0]
        idx += 1
        try:
            n = int(item)
        except ValueError:
            _append_line(args.worker_log, f"[{_now_iso()}] SUPERVISOR skip invalid queue item {item!r}")
            continue
        meta = run_one(args, n, queue_path)
        results.append({"num_envs": n, "tag": meta["tag"], "exitcode": meta["exitcode"], "wall_s": meta["wall_s"]})
        _atomic_json(
            Path(args.evidence_dir) / "supervisor_runs.json",
            {"updated_at": _now_iso(), "supervisor_pid": os.getpid(), "runs": results},
        )
        if meta.get("stop_reason") and str(meta["stop_reason"]).startswith(("pause_state", "supervisor_signal")):
            break
    _append_line(args.worker_log, f"[{_now_iso()}] SUPERVISOR exit pid={os.getpid()} runs={results}")
    print(f"[SUP] exit runs={results}", flush=True)


if __name__ == "__main__":
    main()
