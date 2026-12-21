#!/usr/bin/env python3
"""Lightweight detached monitor for formal H0_S1_HeightMap_Seed42 training.

Every --interval seconds (default 300 s) writes one local snapshot to
artifacts/phase1/train/monitor.jsonl and status.json: iterations, elapsed,
ETA, effective updates and interactions, available losses/errors/rewards/
terminations/gradients, throughput, GPU/CPU/memory/disk, checkpoints and
anomalies. Also checks PROJECT_STATE pause flags every 30 s and sends SIGINT
to the training process group if PAUSING/PAUSED_QUOTA/PAUSED_USER appears.
Milestone-only lines go to logs/workers/P1Train.log (no log spam).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
ITER_RE = re.compile(
    r"^it (\d+) \| ([\d.eE+-]+) h \| wm (\S+) e8 (\S+) bce (\S+) \| pi (\S+) v (\S+) imag_r (\S+) surv (\S+) \| "
    r"ep_len (\S+) term (\S+) eta (\S+)/(\S+) .*?\| ([\d.eE+-]+) it/s mem ([\d.eE+-]+)G(?: \| skipped (\d+))?"
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, allow_nan=False)
    os.replace(tmp, path)


def append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line.rstrip("\n") + "\n")


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def load_json(path: Path):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def fl(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Monitor:
    def __init__(self, meta_path: Path, interval: float):
        self.meta_path = meta_path.resolve()
        self.evidence_dir = self.meta_path.parent
        self.interval = interval
        self.meta = load_json(self.meta_path) or {}
        self.pid = int(self.meta.get("pid", 0))
        self.pgid = int(self.meta.get("pgid", self.pid))
        self.log_path = Path(self.meta.get("log_path", ""))
        self.passive_dir = Path(self.meta.get("passive_dir", self.evidence_dir / "passive"))
        self.formal_dir = Path(self.meta.get("formal_dir", ""))
        self.worker_log = Path(self.meta.get("worker_log", self.evidence_dir.parents[2] / "logs/workers/P1Train.log"))
        self.project_state = Path(self.meta.get("project_state", self.evidence_dir.parents[2] / "PROJECT_STATE.json"))
        self.start_epoch = float(self.meta.get("start_epoch", time.time()))
        self.log_pos = 0
        self.log_partial = b""
        self.last_it_row = None
        self.last_it = 0
        self.first_it_seen_ts = None
        self.iter_lines = 0
        self.markers = []
        self.unexpected_nonfinite = []
        self.error_lines = []
        self.expected_nan_wm_only = 0
        self.checkpoints_seen = {}
        self.params = {}
        self.prev_sample = None
        self.last_snapshot = None
        self.snap_count = 0
        self.pause_signaled = False
        self.monitor_pid = os.getpid()
        self.clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        self.page_kb = os.sysconf("SC_PAGE_SIZE") // 1024
        self.started = False

    def _proc_alive(self, pid: int) -> bool:
        try:
            if not Path(f"/proc/{pid}").exists():
                return False
            st = Path(f"/proc/{pid}/stat").read_text()
            rp = st.rfind(")")
            state = st[rp + 2 :].split()[0]
            return state != "Z"
        except Exception:
            return False

    def _read_proc(self, pid: int) -> dict:
        out = {}
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "Threads:")):
                        k, v = line.split(":", 1)
                        out[k] = int(v.strip().split()[0])
        except Exception:
            pass
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                st = f.read()
            rp = st.rfind(")")
            parts = st[rp + 2 :].split()
            out["cpu_jiffies"] = int(parts[11]) + int(parts[12])
            out["state"] = parts[0]
        except Exception:
            pass
        return out

    def _pgrp(self, pgid: int) -> dict:
        rss = 0
        cpu = 0
        n = 0
        try:
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    st = Path(f"/proc/{d}/stat").read_text()
                    rp = st.rfind(")")
                    parts = st[rp + 2 :].split()
                    if int(parts[2]) != pgid:
                        continue
                    cpu += int(parts[11]) + int(parts[12])
                    statm = Path(f"/proc/{d}/statm").read_text().split()
                    rss += int(statm[1]) * self.page_kb
                    n += 1
                except Exception:
                    continue
        except Exception:
            pass
        return {"pgrp_rss_kb": rss, "pgrp_cpu_jiffies": cpu, "pgrp_procs": n}

    def _gpu(self) -> dict:
        out = {}
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            for ln in r.stdout.splitlines():
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) < 8 or int(parts[0]) != 0:
                    continue
                out.update({
                    "gpu_name": parts[1],
                    "gpu_mem_used_mib": float(parts[2]),
                    "gpu_mem_total_mib": float(parts[3]),
                    "gpu_util_pct": float(parts[4]),
                    "gpu_mem_util_pct": float(parts[5]),
                    "gpu_power_w": None if parts[6] in ("[N/A]", "N/A", "") else float(parts[6]),
                    "gpu_temp_c": None if parts[7] in ("[N/A]", "N/A", "") else float(parts[7]),
                })
                break
            if not out:
                out["gpu_query_stderr"] = r.stderr.strip()[:200]
        except Exception as exc:  # noqa: BLE001
            out["gpu_query_error"] = str(exc)
        return out

    def _sys(self) -> dict:
        out = {}
        try:
            kv = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 2:
                        kv[p[0].rstrip(":")] = int(p[1])
            out.update({
                "sys_mem_total_kb": kv.get("MemTotal", 0),
                "sys_mem_available_kb": kv.get("MemAvailable", 0),
                "sys_mem_used_kb": kv.get("MemTotal", 0) - kv.get("MemAvailable", 0),
            })
        except Exception:
            pass
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                vals = [int(x) for x in f.readline().split()[1:]]
            out["sys_cpu_total_jiffies"] = sum(vals)
            out["sys_cpu_idle_jiffies"] = vals[3] + (vals[4] if len(vals) > 4 else 0)
        except Exception:
            pass
        try:
            out["loadavg"] = [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
        except Exception:
            pass
        return out

    def _tail_log(self) -> None:
        try:
            if not self.log_path.exists():
                return
            with open(self.log_path, "rb") as f:
                f.seek(self.log_pos)
                chunk = f.read()
                self.log_pos = f.tell()
            if not chunk:
                return
            data = self.log_partial + chunk
            lines = data.split(b"\n")
            self.log_partial = lines.pop() if lines else b""
            for raw in lines:
                ln = raw.decode("utf-8", errors="replace")
                m = ITER_RE.match(ln)
                if m:
                    it = int(m.group(1))
                    g = m.groups()
                    row = {
                        "it": it,
                        "wall_h": fl(g[1]),
                        "wm_loss": fl(g[2]),
                        "wm_err_8step": fl(g[3]),
                        "wm_contact_bce": fl(g[4]),
                        "policy_loss": fl(g[5]),
                        "critic_value_loss": fl(g[6]),
                        "imagination_reward": fl(g[7]),
                        "imagination_survival": fl(g[8]),
                        "ep_len": fl(g[9]),
                        "terminated_fraction": fl(g[10]),
                        "eta_obs": fl(g[11]),
                        "eta_rew": fl(g[12]),
                        "it_per_s": fl(g[13]),
                        "max_mem_gb": fl(g[14]),
                        "skipped": int(g[15]) if g[15] else 0,
                    }
                    self.last_it_row = row
                    if it > self.last_it:
                        if self.first_it_seen_ts is None:
                            self.first_it_seen_ts = time.time()
                        self.last_it = it
                    self.iter_lines += 1
                    wm_only = int((self.params.get("agent") or {}).get("wm_only_iters", 500))
                    for k in ("wm_loss", "wm_err_8step", "wm_contact_bce", "ep_len", "terminated_fraction", "it_per_s", "max_mem_gb"):
                        if not math.isfinite(row[k]):
                            self.unexpected_nonfinite.append({"it": it, "field": k, "value": str(row[k])})
                    if it <= wm_only:
                        for k in ("policy_loss", "critic_value_loss", "imagination_reward", "imagination_survival"):
                            if math.isnan(row[k]):
                                self.expected_nan_wm_only += 1
                            elif not math.isfinite(row[k]):
                                self.unexpected_nonfinite.append({"it": it, "field": k, "value": str(row[k])})
                    else:
                        for k in ("policy_loss", "critic_value_loss", "imagination_reward", "imagination_survival"):
                            if not math.isfinite(row[k]):
                                self.unexpected_nonfinite.append({"it": it, "field": k, "value": str(row[k])})
                    continue
                if ln.startswith(("[P1TRAIN]", "[AMASS Motion]", "[schedule]", "[exact scan]", "[xi]", "[world model]", "[INFO]")):
                    if len(self.markers) < 60:
                        self.markers.append({"ts": time.time(), "line": ln[:300]})
                if any(x in ln for x in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "torch.OutOfMemoryError")):
                    if len(self.error_lines) < 40:
                        self.error_lines.append({"ts": time.time(), "line": ln[:300]})
        except Exception as exc:  # noqa: BLE001
            self.error_lines.append({"ts": time.time(), "line": f"monitor log tail error: {exc}"})

    def _load_params(self) -> None:
        if self.params:
            return
        try:
            base = self.formal_dir / "logs" / "instinct_rl" / "g1AcpTrackV1"
            if not base.is_dir():
                return
            dirs = sorted([p for p in base.iterdir() if p.is_dir()])
            if not dirs:
                return
            run_dir = dirs[-1]
            agent_p = run_dir / "params" / "agent.yaml"
            env_p = run_dir / "params" / "env.yaml"
            if agent_p.exists():
                agent = yaml.safe_load(agent_p.read_text(encoding="utf-8")) or {}
                keys = ["seed", "max_iterations", "save_interval", "log_interval", "wm_only_iters", "profile_phases",
                        "compile", "compile_policy", "cuda_graph_wm", "cuda_graph_policy", "exact_scan",
                        "lazy_exact_heightmap", "warmup_steps", "replay_ratio", "buffer_steps", "wm_batches",
                        "wm_batch", "wm_window", "pi_batch", "horizon", "policy_updates_per_iter", "lr", "gamma",
                        "lam", "action_noise", "term_source", "contact_source", "resume", "load_run"]
                self.params["agent"] = {k: agent.get(k) for k in keys if k in agent}
                self.params["agent_params_path"] = str(agent_p)
            if env_p.exists():
                env = yaml.safe_load(env_p.read_text(encoding="utf-8")) or {}
                self.params["env"] = {
                    "scene_num_envs": (env.get("scene") or {}).get("num_envs"),
                    "seed": env.get("seed"),
                    "episode_length_s": env.get("episode_length_s"),
                    "simplified_collision": env.get("simplified_collision"),
                    "run_name": env.get("run_name"),
                }
                self.params["env_params_path"] = str(env_p)
            self.params["run_dir"] = str(run_dir)
        except Exception as exc:  # noqa: BLE001
            self.params["error"] = str(exc)

    def _checkpoints(self, run_dir: Path | None) -> dict:
        files = []
        bases = [self.formal_dir]
        if run_dir is not None and run_dir.is_dir():
            bases = [run_dir]
        seen = {}
        for base in bases:
            for pat in ("model_*.pt", "acp_state_*.pt"):
                for p in sorted(base.rglob(pat)):
                    rel = str(p.relative_to(self.formal_dir)) if str(p).startswith(str(self.formal_dir)) else str(p)
                    key = str(p)
                    rec = self.checkpoints_seen.get(key)
                    if rec is None:
                        try:
                            st = p.stat()
                            rec = {
                                "path": key,
                                "rel": rel,
                                "name": p.name,
                                "size_bytes": st.st_size,
                                "mtime_iso": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),
                                "sha256": sha256_file(p),
                            }
                        except Exception as exc:  # noqa: BLE001
                            rec = {"path": key, "rel": rel, "name": p.name, "error": str(exc)}
                        self.checkpoints_seen[key] = rec
                    seen[key] = rec
        models = [r for r in seen.values() if r["name"].startswith("model_")]
        states = [r for r in seen.values() if r["name"].startswith("acp_state_")]
        model_iters = {r["name"][6:-3]: r for r in models}
        state_iters = {r["name"][10:-3]: r for r in states}
        both = sorted(set(model_iters) & set(state_iters), key=lambda s: int(s) if s.isdigit() else s)
        total_bytes = sum(r.get("size_bytes", 0) for r in seen.values())
        return {
            "count_model": len(models),
            "count_state": len(states),
            "paired_iterations": both,
            "pairs_complete": len(both) == len(models) == len(states),
            "latest_paired_iteration": both[-1] if both else None,
            "total_bytes": total_bytes,
            "files": seen,
        }

    def _passive(self) -> dict:
        out = {}
        for name in ("setup", "reward_stats", "first_wm_update", "first_policy_update", "passive_final", "metadata_cache_verification"):
            d = load_json(self.passive_dir / f"{name}.json")
            if d is None:
                out[name] = None
            elif name in ("setup",):
                out[name] = d
            elif name == "first_wm_update":
                out[name] = {k: d.get(k) for k in ("ts", "log_it", "weights", "returned_values", "returned_all_finite")}
            elif name == "first_policy_update":
                out[name] = {k: d.get(k) for k in ("ts", "log_it", "actor_critic_delta", "critic_delta", "returned_values", "returned_all_finite")}
            elif name == "reward_stats":
                out[name] = d
            else:
                out[name] = d
        return out

    def _state_status(self) -> tuple[str | None, str | None, dict]:
        try:
            d = json.loads(self.project_state.read_text(encoding="utf-8"))
            st = str(d.get("status", ""))
            pr = d.get("pause_reason")
            return st, pr, d
        except Exception:
            return None, None, {}

    def _send_pause_signal(self) -> None:
        if self.pause_signaled:
            return
        self.pause_signaled = True
        try:
            os.killpg(self.pgid, signal.SIGINT)
        except Exception as exc:  # noqa: BLE001
            self.error_lines.append({"ts": time.time(), "line": f"pause SIGINT failed: {exc}"})

    def sample(self) -> dict:
        self._load_params()
        self._tail_log()
        now = time.time()
        alive = self._proc_alive(self.pid) if self.pid else False
        state_status, pause_reason, state = self._state_status()
        paused = (state_status or "").upper() in PAUSE_STATES or (isinstance(pause_reason, str) and pause_reason.upper() in PAUSE_STATES)
        pause_action = None
        if paused and alive:
            self._send_pause_signal()
            pause_action = "sent_SIGINT_to_training_pgid"
        elif paused and not alive:
            pause_action = "pause_state_observed_process_not_running"

        rec = {
            "ts": now,
            "ts_iso": now_iso(),
            "monitor_pid": self.monitor_pid,
            "experiment": self.meta.get("experiment"),
            "pid": self.pid,
            "process_alive": alive,
            "elapsed_since_launch_s": round(now - self.start_epoch, 1),
            "snapshot_index": self.snap_count,
            "state_status": state_status,
            "pause_reason": pause_reason,
            "paused": paused,
            "pause_action": pause_action,
            "iterations": {
                "last_it": self.last_it,
                "target_max_iterations": int((self.params.get("agent") or {}).get("max_iterations", self.meta.get("max_iterations", 30000))),
                "wm_only_iters": int((self.params.get("agent") or {}).get("wm_only_iters", self.meta.get("wm_only_iters", 500))),
                "iter_lines_seen": self.iter_lines,
                "last_row": self.last_it_row,
                "expected_nan_policy_fields_in_wm_only": self.expected_nan_wm_only,
                "unexpected_nonfinite_in_iter_rows": self.unexpected_nonfinite[-20:],
            },
        }
        rec.update(self._gpu())
        main = self._read_proc(self.pid) if alive else {}
        rec["main"] = main
        pg = self._pgrp(self.pgid) if alive else {}
        rec["process_group"] = pg
        sysd = self._sys()
        rec["system"] = sysd
        if self.prev_sample is not None:
            dt = now - self.prev_sample["ts"]
            if dt > 0:
                if "cpu_jiffies" in main and "cpu_jiffies" in self.prev_sample.get("main", {}):
                    rec["main_cpu_util_pct_since_last"] = round(
                        100.0 * (main["cpu_jiffies"] - self.prev_sample["main"]["cpu_jiffies"]) / self.clk_tck / dt, 2
                    )
                if "pgrp_cpu_jiffies" in pg and "pgrp_cpu_jiffies" in self.prev_sample.get("process_group", {}):
                    rec["pgrp_cpu_util_pct_since_last"] = round(
                        100.0 * (pg["pgrp_cpu_jiffies"] - self.prev_sample["process_group"]["pgrp_cpu_jiffies"]) / self.clk_tck / dt, 2
                    )
                if "sys_cpu_total_jiffies" in sysd and "sys_cpu_total_jiffies" in self.prev_sample.get("system", {}):
                    dtot = sysd["sys_cpu_total_jiffies"] - self.prev_sample["system"]["sys_cpu_total_jiffies"]
                    didle = sysd["sys_cpu_idle_jiffies"] - self.prev_sample["system"]["sys_cpu_idle_jiffies"]
                    if dtot > 0:
                        rec["sys_cpu_util_pct_since_last"] = round(100.0 * (dtot - didle) / dtot, 2)

        # effective updates / interactions / ETA
        agent = self.params.get("agent") or {}
        envp = self.params.get("env") or {}
        N = int(envp.get("scene_num_envs") or self.meta.get("num_envs", 2048))
        warmup = int(agent.get("warmup_steps", 64))
        replay_ratio = float(agent.get("replay_ratio", 16.0))
        wm_batches = int(agent.get("wm_batches", 10))
        wm_batch = int(agent.get("wm_batch", 2048))
        wm_window = int(agent.get("wm_window", 8))
        wm_only = int(agent.get("wm_only_iters", self.meta.get("wm_only_iters", 500)))
        max_it = int(agent.get("max_iterations", self.meta.get("max_iterations", 30000)))
        pui = int(agent.get("policy_updates_per_iter", 1))
        utd = N * replay_ratio / (wm_batches * wm_batch * wm_window) if wm_batches and wm_batch and wm_window else None
        n_vec = int(1.0 / utd) if utd else None
        it = self.last_it
        row = self.last_it_row
        eff = {
            "num_envs": N,
            "utd": utd,
            "vec_steps_per_iter": n_vec,
            "env_steps_per_iter": (n_vec * N) if n_vec else None,
            "effective_wm_updates_seen": it * wm_batches,
            "effective_policy_updates_seen": max(0, it - wm_only) * pui,
            "vec_steps_collected": (warmup + it * n_vec) if n_vec else None,
            "env_steps_collected": (warmup + it * n_vec) * N if n_vec else None,
            "skipped_iterations_reported": row.get("skipped") if row else None,
        }
        if row:
            remaining = max_it - it
            avg_s_per_it_overall = (row["wall_h"] * 3600.0 / it) if (it > 0 and math.isfinite(row["wall_h"])) else None
            eff["avg_s_per_it_overall_from_log_wall_h"] = avg_s_per_it_overall
            eff["eta_overall_h_from_log_wall_h"] = (remaining * avg_s_per_it_overall / 3600.0) if avg_s_per_it_overall else None
            if self.prev_sample and self.prev_sample.get("iterations", {}).get("last_it") is not None:
                dit = it - self.prev_sample["iterations"]["last_it"]
                dt = now - self.prev_sample["ts"]
                if dit > 0 and dt > 0:
                    eff["recent_s_per_it"] = dt / dit
                    eff["eta_recent_h"] = remaining * (dt / dit) / 3600.0
        rec["effective_updates_and_interactions"] = eff
        rec["throughput"] = {
            "logged_it_per_s": row.get("it_per_s") if row else None,
            "env_steps_per_s_from_logged_it_per_s": (row.get("it_per_s") * n_vec * N) if (row and n_vec) else None,
            "max_mem_gb_logged": row.get("max_mem_gb") if row else None,
        }
        rec["losses_metrics_latest"] = row
        rec["terminations_and_episodes_latest"] = {
            "ep_len": row.get("ep_len") if row else None,
            "terminated_fraction": row.get("terminated_fraction") if row else None,
            "real_done_fraction": None,
        }
        passive = self._passive()
        if passive.get("reward_stats"):
            rs = passive["reward_stats"]
            rec["terminations_and_episodes_latest"]["real_done_fraction"] = rs.get("done_fraction")
        rec["real_sim_reward"] = {
            "available": passive.get("reward_stats") is not None,
            "reward_stats": passive.get("reward_stats"),
        }
        rec["gradients_and_first_updates"] = {
            "first_wm_update_available": passive.get("first_wm_update") is not None,
            "first_wm_update": passive.get("first_wm_update"),
            "first_policy_update_available": passive.get("first_policy_update") is not None,
            "first_policy_update": passive.get("first_policy_update"),
        }
        rec["setup_passive"] = passive.get("setup")
        rec["passive_final"] = passive.get("passive_final")
        rec["metadata_cache_verification"] = passive.get("metadata_cache_verification")

        run_dir = None
        if self.params.get("run_dir"):
            run_dir = Path(self.params["run_dir"])
        ck = self._checkpoints(run_dir)
        new_names = [r["name"] for k, r in ck["files"].items() if k not in getattr(self, "_prev_ckpt_keys", set())]
        self._prev_ckpt_keys = set(ck["files"].keys())
        ck["new_since_last_snapshot"] = sorted(new_names)
        rec["checkpoints"] = ck

        # disk
        try:
            sv = os.statvfs(self.formal_dir if self.formal_dir.exists() else Path.cwd())
            free = sv.f_bavail * sv.f_frsize
            total = sv.f_blocks * sv.f_frsize
            used = total - free
            run_bytes = 0
            for root, _dirs, files in os.walk(self.formal_dir):
                for fn in files:
                    try:
                        run_bytes += os.path.getsize(os.path.join(root, fn))
                    except Exception:
                        pass
            rec["disk"] = {
                "mount_free_bytes": free,
                "mount_free_gib": round(free / 2**30, 2),
                "mount_used_gib": round(used / 2**30, 2),
                "formal_dir_bytes": run_bytes,
                "formal_dir_gib": round(run_bytes / 2**30, 3),
                "train_log_bytes": self.log_path.stat().st_size if self.log_path.exists() else None,
                "checkpoints_bytes": ck["total_bytes"],
            }
        except Exception as exc:  # noqa: BLE001
            rec["disk"] = {"error": str(exc)}
        try:
            budget_s = float(state.get("gpu_budget_seconds", 129600))
            prior = float(state.get("gpu_used_seconds_estimate") or 0.0)
            rec["budget"] = {
                "gpu_budget_seconds": budget_s,
                "prior_gpu_used_seconds_estimate": prior,
                "this_process_elapsed_s": round(now - self.start_epoch, 1),
                "estimated_cumulative_gpu_h": round((prior + (now - self.start_epoch)) / 3600.0, 3),
                "budget_remaining_h_after_elapsed": round(max(0.0, budget_s - prior - (now - self.start_epoch)) / 3600.0, 3),
            }
        except Exception:
            rec["budget"] = None

        # anomalies
        anomalies = []
        if self.unexpected_nonfinite:
            anomalies.append(f"unexpected non-finite values in iteration metrics: {self.unexpected_nonfinite[-3:]}")
        if self.error_lines:
            anomalies.append(f"error markers in log: {self.error_lines[-3:]}")
        if not alive:
            anomalies.append("training process not alive")
        if alive and self.iter_lines == 0 and (now - self.start_epoch) > 900:
            anomalies.append("no iteration line after 900s")
        if alive and row and (now - self.last_snapshot.get("ts", now) if self.last_snapshot else 0) > 3600 and self.snap_count > 0:
            pass
        if alive and row and self.last_snapshot and self.last_snapshot.get("iterations", {}).get("last_it") == self.last_it:
            prev_ts = self.last_snapshot.get("ts")
            if prev_ts and (now - prev_ts) > 1200 and self.snap_count > 1:
                anomalies.append(f"no new iteration since previous snapshot ({now - prev_ts:.0f}s)")
        if paused:
            anomalies.append(f"pause state detected: status={state_status} pause_reason={pause_reason} action={pause_action}")
        disk_free = rec.get("disk", {}).get("mount_free_gib")
        if isinstance(disk_free, (int, float)) and disk_free < 5.0:
            anomalies.append(f"disk free {disk_free} GiB < 5 GiB")
        if alive and self.last_it == 0 and (now - self.start_epoch) > 1200:
            anomalies.append("initialization still has no iteration after 1200s")
        rec["anomalies"] = anomalies

        if self.prev_sample is not None:
            self.prev_sample = {
                "ts": now,
                "iterations": {"last_it": self.last_it},
                "main": {"cpu_jiffies": main.get("cpu_jiffies")},
                "process_group": {"pgrp_cpu_jiffies": pg.get("pgrp_cpu_jiffies")},
                "system": {"sys_cpu_total_jiffies": sysd.get("sys_cpu_total_jiffies"), "sys_cpu_idle_jiffies": sysd.get("sys_cpu_idle_jiffies")},
            }
        else:
            self.prev_sample = {
                "ts": now,
                "iterations": {"last_it": self.last_it},
                "main": {"cpu_jiffies": main.get("cpu_jiffies")},
                "process_group": {"pgrp_cpu_jiffies": pg.get("pgrp_cpu_jiffies")},
                "system": {"sys_cpu_total_jiffies": sysd.get("sys_cpu_total_jiffies"), "sys_cpu_idle_jiffies": sysd.get("sys_cpu_idle_jiffies")},
            }
        return rec

    def write_snapshot(self, rec: dict) -> None:
        safe_rec = clean_json(rec)
        with open(self.evidence_dir / "monitor.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(safe_rec, allow_nan=False) + "\n")
        atomic_json(self.evidence_dir / "status.json", safe_rec)
        # milestone-only worker log (no per-snapshot spam)
        milestones = []
        if not self.started:
            self.started = True
            milestones.append(
                f"MONITOR started pid={self.monitor_pid} interval_s={self.interval} training_pid={self.pid} alive={rec['process_alive']} "
                f"it={rec['iterations']['last_it']} gpu_mem={rec.get('gpu_mem_used_mib')}MiB log={self.log_path}"
            )
        if rec["iterations"]["last_it"] and not getattr(self, "_logged_first_it", False):
            self._logged_first_it = True
            row = rec["losses_metrics_latest"]
            milestones.append(
                f"FIRST_ITER it={row['it']} wall_h={row['wall_h']} wm_loss={row['wm_loss']} wm_e8={row['wm_err_8step']} "
                f"wm_bce={row['wm_contact_bce']} it/s={row['it_per_s']} gpu_mem={rec.get('gpu_mem_used_mib')}MiB"
            )
        if rec["real_sim_reward"].get("available") and not getattr(self, "_logged_reward", False):
            self._logged_reward = True
            rs = rec["real_sim_reward"]["reward_stats"]
            milestones.append(
                f"REAL_REWARD available env_steps={rs['env_steps_count']} mean={rs['reward_mean_per_env_step']:.6f}/env-step "
                f"min={rs['reward_min_per_env_step']:.6f} max={rs['reward_max_per_env_step']:.6f} done_frac={rs['done_fraction']:.5f} finite={rs['rewards_all_finite']}"
            )
        if rec["gradients_and_first_updates"].get("first_wm_update_available") and not getattr(self, "_logged_fwm", False):
            self._logged_fwm = True
            d = rec["gradients_and_first_updates"]["first_wm_update"]
            w = d.get("weights") or {}
            milestones.append(
                f"FIRST_WM_UPDATE log_it={d.get('log_it')} delta_l2={w.get('delta_l2')} delta_finite={w.get('delta_all_finite')} "
                f"grad_l2={w.get('grad_l2_after_update_clip')} grad_finite={w.get('grad_all_finite')} returned_finite={d.get('returned_all_finite')}"
            )
        if rec["gradients_and_first_updates"].get("first_policy_update_available") and not getattr(self, "_logged_fpi", False):
            self._logged_fpi = True
            d = rec["gradients_and_first_updates"]["first_policy_update"]
            ac = d.get("actor_critic_delta") or {}
            cr = d.get("critic_delta") or {}
            milestones.append(
                f"FIRST_POLICY_UPDATE log_it={d.get('log_it')} ac_delta_l2={ac.get('delta_l2')} ac_grad_l2={ac.get('grad_l2_after_update_clip')} "
                f"ac_grad_finite={ac.get('grad_all_finite')} critic_delta_l2={cr.get('delta_l2')} critic_grad_l2={cr.get('grad_l2_after_update_clip')} "
                f"critic_grad_finite={cr.get('grad_all_finite')} returned_finite={d.get('returned_all_finite')}"
            )
        if rec["checkpoints"].get("new_since_last_snapshot") and self.snap_count > 0:
            milestones.append(
                f"CHECKPOINT new={rec['checkpoints']['new_since_last_snapshot']} paired_iters={rec['checkpoints']['paired_iterations']} "
                f"total_gib={rec['checkpoints']['total_bytes']/2**30:.3f}"
            )
        if rec["anomalies"]:
            milestones.append("ANOMALY " + " ; ".join(str(x) for x in rec["anomalies"])[:450])
        if self.snap_count > 0 and self.snap_count % 12 == 0 and not rec["anomalies"]:
            r = rec["iterations"]["last_row"] or {}
            eff = rec["effective_updates_and_interactions"]
            milestones.append(
                f"SNAPSHOT n={self.snap_count} it={rec['iterations']['last_it']}/{rec['iterations']['target_max_iterations']} "
                f"elapsed_h={rec['elapsed_since_launch_s']/3600:.2f} wm_loss={r.get('wm_loss')} pi_loss={r.get('policy_loss')} "
                f"eta_recent_h={eff.get('eta_recent_h')} gpu_mem={rec.get('gpu_mem_used_mib')}MiB "
                f"eff_wm_updates={eff.get('effective_wm_updates_seen')} eff_pi_updates={eff.get('effective_policy_updates_seen')} "
                f"env_steps={eff.get('env_steps_collected')}"
            )
        for msg in milestones:
            append_line(self.worker_log, f"[{now_iso()}] {msg}")
        self.snap_count += 1

    def run(self) -> None:
        lock_path = self.evidence_dir / "monitor.lock"
        lock_f = open(lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[{now_iso()}] monitor already running", flush=True)
            return
        lock_f.seek(0)
        lock_f.truncate()
        lock_f.write(f"{self.monitor_pid} {now_iso()}\n")
        lock_f.flush()
        (self.evidence_dir / "monitor.pid").write_text(f"{self.monitor_pid}\n", encoding="utf-8")
        append_line(self.worker_log, f"[{now_iso()}] MONITOR daemon start pid={self.monitor_pid} meta={self.meta_path} interval_s={self.interval}")
        print(f"[MONITOR] start pid={self.monitor_pid} interval={self.interval}", flush=True)
        while True:
            rec = self.sample()
            self.write_snapshot(rec)
            self.last_snapshot = rec
            print(f"[MONITOR] snap={self.snap_count - 1} it={rec['iterations']['last_it']} alive={rec['process_alive']} anomalies={len(rec['anomalies'])}", flush=True)
            if not rec["process_alive"]:
                # final snapshot & exit
                time.sleep(1.0)
                rec2 = self.sample()
                if rec2["iterations"]["last_it"] >= rec["iterations"]["last_it"]:
                    self.write_snapshot(rec2)
                break
            # interruptible sleep: check pause flag every 30 s and process liveness
            slept = 0.0
            while slept < self.interval:
                step = min(30.0, self.interval - slept)
                time.sleep(step)
                slept += step
                st, pr, _ = self._state_status()
                paused = (st or "").upper() in PAUSE_STATES or (isinstance(pr, str) and pr.upper() in PAUSE_STATES)
                if paused and not self.pause_signaled:
                    self._send_pause_signal()
                if not self._proc_alive(self.pid):
                    break
        append_line(self.worker_log, f"[{now_iso()}] MONITOR exit pid={self.monitor_pid} snapshots={self.snap_count}")
        try:
            lock_f.close()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta", default=str(Path(__file__).resolve().parents[1] / "artifacts/phase1/train/launch_meta.json"))
    ap.add_argument("--interval", type=float, default=300.0)
    args = ap.parse_args()
    mon = Monitor(Path(args.meta), args.interval)
    mon.run()


if __name__ == "__main__":
    main()
