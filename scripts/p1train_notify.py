#!/usr/bin/env python3
"""Detached lightweight Orca notifier for formal H0_S1_HeightMap_Seed42 training.

Read-only observer of existing training log/passive files/monitor status/processes.
Writes only its own logs/state/lock under artifacts/phase1/train/ and sends
wake-up messages to its coordinator inside the current Orca Run using
`orca orchestration send --from <worker terminal> --type handoff|escalation`
(never status, never external targets).

Milestones (one message each, deduplicated in notify_state.json):
  * test_notifier_ready (one-time internal test verifying delivery)
  * wm_warmup_end_policy_501: WM-only 500-iteration warmup ended and the first
    policy update at log_it 501 is verified effective/finite (passive record or
    finite joint log fallback)
  * checkpoint:<it>: paired model_<it>.pt + acp_state_<it>.pt at 1000 and every
    5000 iterations after (30000 handled by completion event)
  * training_completed_30000: process exit after >=30000 iterations (handoff,
    includes final paired checkpoint info)
  * abnormal exit (escalation)
  * sustained monitor anomaly / monitor death / stale monitor / training log
    errors / progress stall / low disk (escalations, deduplicated while active)
  * pause state: save scene snapshot, escalation, stop dispatching new work.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
ITER_RE = re.compile(
    r"^it (\d+) \| ([\d.eE+-]+) h \| wm (\S+) e8 (\S+) bce (\S+) \| pi (\S+) v (\S+) imag_r (\S+) surv (\S+) \| "
    r"ep_len (\S+) term (\S+) eta (\S+)/(\S+) .*?\| ([\d.eE+-]+) it/s mem ([\d.eE+-]+)G(?: \| skipped (\d+))?"
)
DEFAULT_FROM = "term_617a9f08-7a42-402c-8164-07523abcc181"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, allow_nan=False)
    os.replace(tmp, path)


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


class Notifier:
    def __init__(self, args):
        self.args = args
        self.evidence_dir = Path(args.evidence_dir).resolve()
        self.meta_path = Path(args.meta).resolve()
        self.meta = load_json(self.meta_path) or {}
        self.log_path = Path(self.meta.get("log_path", ""))
        self.formal_dir = Path(self.meta.get("formal_dir", ""))
        self.passive_dir = Path(self.meta.get("passive_dir", self.evidence_dir / "passive"))
        self.launch_meta_path = self.meta_path
        self.project_state_path = Path(args.project_state).resolve()
        self.state_path = self.evidence_dir / "notify_state.json"
        self.log_jsonl = self.evidence_dir / "notify_log.jsonl"
        self.lock_path = self.evidence_dir / "notify.lock"
        self.pid_path = self.evidence_dir / "notify.pid"
        self.pid = int(self.meta.get("pid", 0))
        self.max_iterations = int(self.meta.get("max_iterations", 30000))
        self.wm_only_iters = int(self.meta.get("wm_only_iters", 500))
        self.interval = float(args.interval)
        self.from_handle = args.from_handle or os.environ.get("ORCA_TERMINAL_HANDLE") or DEFAULT_FROM
        self.orca_bin = args.orca_bin or shutil.which("orca") or "/root/.orca/cli/bin/orca"
        self.state = self._load_state()
        self.log_pos = 0
        self.log_partial = b""
        self.last_it = int(self.state.get("last_seen_it", 0))
        self.last_row = self.state.get("last_row")
        self.last_progress_ts = float(self.state.get("last_progress_ts", time.time()))
        self.last_log_size_seen = int(self.state.get("last_log_size_seen", 0))
        self.monitor_fail_since = self.state.get("monitor_fail_since")
        self.status_stale_since = self.state.get("status_stale_since")
        self.active_anomalies = dict(self.state.get("active_anomalies", {}))
        self.anomaly_obs = dict(self.state.get("anomaly_obs", {}))
        self.error_hashes = set(self.state.get("error_hashes", []))
        self.checked_checkpoints = set(self.state.get("checked_checkpoints", []))
        self.exit_seen_ts = self.state.get("exit_seen_ts")
        self.stopped = False

    def _load_state(self) -> dict:
        st = load_json(self.state_path) or {}
        st.setdefault("created_ts", now_iso())
        st.setdefault("sent_events", {})
        st.setdefault("failed_attempts", {})
        st.setdefault("polls", 0)
        st.setdefault("last_seen_it", 0)
        st.setdefault("last_progress_ts", time.time())
        st.setdefault("active_anomalies", {})
        st.setdefault("anomaly_obs", {})
        st.setdefault("error_hashes", [])
        st.setdefault("checked_checkpoints", [])
        return st

    def save_state(self) -> None:
        self.state["updated_ts"] = now_iso()
        self.state["polls"] = int(self.state.get("polls", 0))
        self.state["last_seen_it"] = self.last_it
        self.state["last_row"] = self.last_row
        self.state["last_progress_ts"] = self.last_progress_ts
        self.state["last_log_size_seen"] = self.last_log_size_seen
        self.state["monitor_fail_since"] = self.monitor_fail_since
        self.state["status_stale_since"] = self.status_stale_since
        self.state["active_anomalies"] = self.active_anomalies
        self.state["anomaly_obs"] = self.anomaly_obs
        self.state["error_hashes"] = sorted(self.error_hashes)[-200:]
        self.state["checked_checkpoints"] = sorted(self.checked_checkpoints)
        self.state["exit_seen_ts"] = self.exit_seen_ts
        atomic_json(self.state_path, self._clean(self.state))

    def log_event(self, kind: str, **fields) -> None:
        rec = {"ts": time.time(), "ts_iso": now_iso(), "kind": kind, **fields}
        try:
            with open(self.log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(self._clean(rec), default=str, allow_nan=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[NOTIFY] log write error: {exc}", flush=True)
        if kind in ("send_ok", "send_fail", "test", "start", "stop", "pause", "error", "anomaly"):
            print(f"[NOTIFY] {kind}: {json.dumps(fields, default=str)[:300]}", flush=True)

    def _clean(self, obj):
        if isinstance(obj, dict):
            return {str(k): self._clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._clean(v) for v in obj]
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        return obj

    def send_orca(self, event_key: str, msg_type: str, subject: str, body: str) -> bool:
        if msg_type not in ("handoff", "escalation"):
            raise ValueError("notify may only send handoff or escalation")
        if event_key in self.state["sent_events"]:
            return False
        fail = self.state["failed_attempts"].get(event_key)
        if fail and time.time() - float(fail.get("last_ts", 0)) < 30:
            return False
        cmd = [
            self.orca_bin, "orchestration", "send",
            "--from", self.from_handle,
            "--type", msg_type,
            "--subject", subject,
            "--body", body,
            "--json",
        ]
        env = os.environ.copy()
        env.setdefault("ORCA_TERMINAL_HANDLE", self.from_handle)
        t0 = time.time()
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120, check=False)
            rc = r.returncode
            stdout, stderr = r.stdout.strip(), r.stderr.strip()
        except Exception as exc:  # noqa: BLE001
            rc, stdout, stderr = -1, "", f"{type(exc).__name__}: {exc}"
        ok = rc == 0 and not stdout.startswith("error:") and not stderr.startswith("error:")
        rec = {
            "ts": time.time(),
            "ts_iso": now_iso(),
            "event_key": event_key,
            "type": msg_type,
            "subject": subject,
            "body": body,
            "from": self.from_handle,
            "command": cmd,
            "returncode": rc,
            "stdout": stdout[:2000],
            "stderr": stderr[:2000],
            "duration_s": round(time.time() - t0, 3),
            "delivered": bool(ok),
        }
        if ok:
            self.state["sent_events"][event_key] = rec
            self.state["failed_attempts"].pop(event_key, None)
            self.log_event("send_ok", event_key=event_key, type=msg_type, subject=subject, receipt=stdout[:500])
            self.save_state()
            return True
        attempts = int(fail.get("count", 0)) + 1 if fail else 1
        self.state["failed_attempts"][event_key] = {"count": attempts, "last_ts": time.time(), "last_rc": rc, "last_stderr": stderr[:500]}
        self.log_event("send_fail", event_key=event_key, type=msg_type, returncode=rc, stdout=stdout[:500], stderr=stderr[:500], attempts=attempts)
        self.save_state()
        return False

    def _read_state_file(self):
        try:
            d = json.loads(self.project_state_path.read_text(encoding="utf-8"))
            return str(d.get("status", "")), d.get("pause_reason"), d
        except Exception:
            return None, None, {}

    def _proc_alive(self, pid: int) -> bool:
        try:
            if pid <= 0 or not Path(f"/proc/{pid}").exists():
                return False
            st = Path(f"/proc/{pid}/stat").read_text()
            rp = st.rfind(")")
            return st[rp + 2 :].split()[0] != "Z"
        except Exception:
            return False

    def _monitor_proc_alive(self) -> tuple[bool, int | None]:
        pid_file = self.evidence_dir / "monitor.pid"
        pids = []
        try:
            if pid_file.exists():
                pids.append(int(pid_file.read_text().strip()))
        except Exception:
            pass
        # also check running monitor cmdlines
        try:
            for p in Path("/proc").iterdir():
                if not p.name.isdigit():
                    continue
                try:
                    cmd = (p / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
                except Exception:
                    continue
                if "p1train_monitor.py" in cmd:
                    pids.append(int(p.name))
        except Exception:
            pass
        for pid in sorted(set(pids), reverse=True):
            if self._proc_alive(pid):
                return True, pid
        return False, (pids[0] if pids else None)

    def _tail_log(self) -> list[dict]:
        new_rows = []
        errors = []
        try:
            if not self.log_path.exists():
                return []
            with open(self.log_path, "rb") as f:
                f.seek(self.log_pos)
                chunk = f.read()
                self.log_pos = f.tell()
            if not chunk:
                return []
            data = self.log_partial + chunk
            lines = data.split(b"\n")
            self.log_partial = lines.pop() if lines else b""
            for raw in lines:
                ln = raw.decode("utf-8", errors="replace")
                m = ITER_RE.match(ln)
                if m:
                    g = m.groups()
                    row = {
                        "it": int(g[0]),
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
                        "it_per_s": fl(g[13]),
                        "max_mem_gb": fl(g[14]),
                        "skipped": int(g[15]) if g[15] else 0,
                    }
                    self.last_row = row
                    if row["it"] > self.last_it:
                        self.last_it = row["it"]
                        self.last_progress_ts = time.time()
                    new_rows.append(row)
                    continue
                if any(x in ln for x in ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError", "torch.OutOfMemoryError")):
                    errors.append(ln[:300])
            self.last_log_size_seen = self.log_pos
        except Exception as exc:  # noqa: BLE001
            self.log_event("error", where="tail_log", error=str(exc))
        for e in errors:
            h = hashlib.sha1(e.encode()).hexdigest()[:12]
            if h not in self.error_hashes:
                self.error_hashes.add(h)
                self.send_orca(
                    f"training_log_error:{h}", "escalation",
                    "H0_S1_H0 training log error marker",
                    f"training log at {self.log_path} contains error marker at {now_iso()}: {e}. "
                    f"last_it={self.last_it} pid={self.pid} alive={self._proc_alive(self.pid)}; "
                    f"monitor status={self.evidence_dir / 'status.json'}.",
                )
        return new_rows

    def _passive(self, name: str):
        return load_json(self.passive_dir / f"{name}.json")

    def _run_dir(self):
        base = self.formal_dir / "logs" / "instinct_rl" / "g1AcpTrackV1"
        if base.is_dir():
            dirs = sorted([p for p in base.iterdir() if p.is_dir()])
            if dirs:
                return dirs[-1]
        return None

    def _checkpoint_files(self, it: int) -> dict:
        names = [f"model_{it}.pt", f"acp_state_{it}.pt"]
        found = {}
        bases = []
        rd = self._run_dir()
        if rd is not None:
            bases.append(rd)
        bases.append(self.formal_dir)
        for name in names:
            for base in bases:
                p = base / name
                if p.exists():
                    try:
                        st = p.stat()
                        found[name] = {"path": str(p), "size_bytes": st.st_size, "mtime_iso": datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds")}
                    except Exception as exc:  # noqa: BLE001
                        found[name] = {"path": str(p), "error": str(exc)}
                    break
        complete = all(n in found and found[n].get("size_bytes", 0) > 0 for n in names)
        return {"iter": it, "files": found, "complete": complete}

    def _row_summary(self, row: dict | None) -> str:
        if not row:
            return "no iteration row yet"
        return (
            f"it={row['it']} wall_h={row['wall_h']} wm_loss={row['wm_loss']:.4f} wm_e8={row['wm_err_8step']:.4f} "
            f"wm_bce={row['wm_contact_bce']:.4f} pi={row['policy_loss']} v={row['critic_value_loss']} "
            f"imag_r={row['imagination_reward']} surv={row['imagination_survival']} ep_len={row['ep_len']} "
            f"term={row['terminated_fraction']} it/s={row['it_per_s']} mem={row['max_mem_gb']}G"
        )

    def _monitor_status(self):
        return load_json(self.evidence_dir / "status.json")

    def _handle_pause(self) -> bool:
        status, pause_reason, st = self._read_state_file()
        paused = (status or "").upper() in PAUSE_STATES or (isinstance(pause_reason, str) and pause_reason.upper() in PAUSE_STATES)
        if not paused:
            return False
        try:
            snap = {
                "ts": now_iso(),
                "status": status,
                "pause_reason": pause_reason,
                "project_state": st,
                "training_pid": self.pid,
                "training_alive": self._proc_alive(self.pid),
                "last_it": self.last_it,
                "last_row": self.last_row,
                "monitor_status": self._monitor_status(),
                "notify_state": self.state,
                "actions": "notifier saves scene and stops dispatching new work; training/monitor untouched by notifier",
            }
            atomic_json(self.evidence_dir / "notify_pause_snapshot.json", self._clean(snap))
        except Exception as exc:  # noqa: BLE001
            self.log_event("error", where="pause_snapshot", error=str(exc))
        self.log_event("pause", status=status, pause_reason=pause_reason, last_it=self.last_it)
        self.send_orca(
            "pause_state", "escalation",
            "H0_S1_HeightMap_Seed42 pause state detected",
            f"PROJECT_STATE status={status!r} pause_reason={pause_reason!r} at {now_iso()}; scene saved to "
            f"{self.evidence_dir / 'notify_pause_snapshot.json'}. last_it={self.last_it}, training_pid={self.pid} "
            f"alive={self._proc_alive(self.pid)}. Notifier is stopping dispatch of new work; training/monitor are not modified by notifier.",
        )
        self.stopped = True
        return True

    def _evaluate_milestones(self, alive: bool) -> None:
        row = self.last_row or {}
        # 1) WM-only 500 warmup end + first policy update at 501 effective
        key = "wm_warmup_end_policy_501"
        if key not in self.state["sent_events"]:
            fp = self._passive("first_policy_update")
            policy_ok = False
            policy_desc = ""
            if isinstance(fp, dict):
                ac = fp.get("actor_critic_delta") or {}
                cr = fp.get("critic_delta") or {}
                log_it = fp.get("log_it")
                eff = bool(
                    log_it is not None and int(log_it) >= self.wm_only_iters + 1
                    and fp.get("returned_all_finite") is True
                    and ac.get("delta_all_finite") is True
                    and cr.get("delta_all_finite", True) is True
                    and ac.get("grad_all_finite") is True
                    and cr.get("grad_all_finite", True) is True
                    and ((ac.get("delta_l2") or 0) > 0 or (cr.get("delta_l2") or 0) > 0)
                )
                if eff:
                    policy_ok = True
                    policy_desc = (
                        f"first_policy_update log_it={log_it} ac_delta_l2={ac.get('delta_l2')} "
                        f"ac_delta_max={ac.get('delta_max_abs')} ac_grad_l2={ac.get('grad_l2_after_update_clip')} "
                        f"ac_grad_finite={ac.get('grad_all_finite')} critic_delta_l2={cr.get('delta_l2')} "
                        f"critic_grad_l2={cr.get('grad_l2_after_update_clip')} critic_grad_finite={cr.get('grad_all_finite')} "
                        f"returned_finite={fp.get('returned_all_finite')} returned={fp.get('returned_values')}"
                    )
            warmup_done = self.last_it >= self.wm_only_iters
            if not policy_ok and warmup_done and self.last_it >= self.wm_only_iters + 10 and row:
                # fallback: joint log row after 501 with all policy/critic metrics finite
                joint_keys = ("policy_loss", "critic_value_loss", "imagination_reward", "imagination_survival")
                if all(math.isfinite(float(row.get(k, float("nan")))) for k in joint_keys) and row.get("it", 0) > self.wm_only_iters:
                    policy_ok = True
                    policy_desc = (
                        f"first policy metrics finite in log row it={row['it']} pi={row['policy_loss']} v={row['critic_value_loss']} "
                        f"imag_r={row['imagination_reward']} surv={row['imagination_survival']} (passive first_policy_update missing)"
                    )
            if warmup_done and policy_ok:
                n_vec = 5
                env_steps = (64 + self.wm_only_iters * n_vec) * 2048
                subject = "H0_S1_H0: WM-only warmup (500 iters) finished; policy update at 501 effective"
                body = (
                    f"WM-only warmup phase reached 500 iterations and policy update at log_it 501 is verified effective/finite. "
                    f"{policy_desc}. Current log: {self._row_summary(row)}. Effective updates: WM={self.last_it*10}, policy={max(0, self.last_it - self.wm_only_iters)}; "
                    f"env-steps~{(64 + self.last_it*5)*2048}. Paths: log={self.log_path}, passive={self.passive_dir}, monitor={self.evidence_dir/'status.json'}. "
                    f"Training pid={self.pid} alive={alive}."
                )
                self.send_orca(key, "handoff", subject, body)
        # 2) checkpoint milestones: 1000 and every 5000 after, strictly before completion target 30000
        targets = [1000] + [it for it in range(5000, self.max_iterations, 5000)]
        for it in targets:
            ck_key = f"checkpoint:{it}"
            if ck_key in self.state["sent_events"]:
                continue
            ck = self._checkpoint_files(it)
            if ck["complete"]:
                self.checked_checkpoints.add(str(it))
                sizes = ", ".join(f"{n}={v.get('size_bytes')}B" for n, v in ck["files"].items())
                subject = f"H0_S1_H0: paired checkpoint at iteration {it} saved"
                body = (
                    f"Paired checkpoint at iteration {it} verified: {sizes} (all kept). Current log: {self._row_summary(row)}. "
                    f"Training pid={self.pid} alive={alive}. Paths: {ck['files']}. "
                    f"Monitor status={self.evidence_dir/'status.json'}."
                )
                self.send_orca(ck_key, "handoff", subject, body)

    def _evaluate_monitor_and_progress(self, alive: bool) -> None:
        if not alive:
            # reset monitor/progress active anomalies when training ended
            for k in list(self.active_anomalies.keys()):
                if k.startswith(("monitor_", "status_stale", "progress_stalled", "disk_low")):
                    self.active_anomalies.pop(k, None)
            return
        now = time.time()
        status = self._monitor_status()
        # monitor process liveness
        mon_alive, mon_pid = self._monitor_proc_alive()
        if not mon_alive:
            if self.monitor_fail_since is None:
                self.monitor_fail_since = now
            elif now - float(self.monitor_fail_since) >= 60 and "monitor_process_dead" not in self.active_anomalies:
                self.active_anomalies["monitor_process_dead"] = now
                self.send_orca(
                    "monitor_process_dead", "escalation",
                    "H0_S1_H0 monitor process inactive",
                    f"Training pid={self.pid} alive, last_it={self.last_it}, but monitor process is not alive "
                    f"(monitor.pid={mon_pid}, failed_since={now - float(self.monitor_fail_since):.0f}s). "
                    f"status.json age={now - (self.evidence_dir/'status.json').stat().st_mtime if (self.evidence_dir/'status.json').exists() else None}s. "
                    f"Not auto-restarting; notifier remains read-only.",
                )
        else:
            self.monitor_fail_since = None
            self.active_anomalies.pop("monitor_process_dead", None)
        # monitor status staleness
        status_file = self.evidence_dir / "status.json"
        status_age = now - status_file.stat().st_mtime if status_file.exists() else None
        if status_age is None or status_age > 900:
            if self.status_stale_since is None:
                self.status_stale_since = now
            if "monitor_status_stale" not in self.active_anomalies:
                self.active_anomalies["monitor_status_stale"] = now
                self.send_orca(
                    "monitor_status_stale", "escalation",
                    "H0_S1_H0 monitor snapshot stale",
                    f"Training pid={self.pid} alive, last_it={self.last_it}, but monitor status.json is stale/missing "
                    f"(age_s={status_age}). Monitor pid check alive={mon_alive} pid={mon_pid}; last monitor ts="
                    f"{(status or {}).get('ts_iso')}. Monitor interval expected 300s.",
                )
        else:
            self.status_stale_since = None
            self.active_anomalies.pop("monitor_status_stale", None)
        # sustained anomalies reported by monitor (need seen in >=2 distinct monitor snapshots)
        if isinstance(status, dict):
            snap_id = status.get("ts_iso") or str(status.get("ts"))
            anomalies = status.get("anomalies") or []
            norm_keys = set()
            for a in anomalies:
                text = str(a)
                # exclude benign pause string (handled separately) and classify
                key = hashlib.sha1(text.encode()).hexdigest()[:12]
                norm_keys.add(key)
                obs = self.anomaly_obs.setdefault(key, {"text": text[:300], "snapshots": [], "first_ts": now, "last_ts": now})
                obs["last_ts"] = now
                if snap_id and snap_id not in obs["snapshots"]:
                    obs["snapshots"].append(snap_id)
                    obs["snapshots"] = obs["snapshots"][-5:]
                if len(obs["snapshots"]) >= 2 and key not in self.active_anomalies:
                    self.active_anomalies[key] = now
                    self.send_orca(
                        f"monitor_anomaly:{key}", "escalation",
                        "H0_S1_H0 sustained monitor anomaly",
                        f"Monitor reported the same anomaly in {len(obs['snapshots'])} snapshots: {obs['text']}. "
                        f"last_it={self.last_it}, training_pid={self.pid} alive={alive}, monitor_snapshot={snap_id}. "
                        f"status={status_file}.",
                    )
            for key in list(self.active_anomalies.keys()):
                if key in self.anomaly_obs and key not in norm_keys:
                    self.active_anomalies.pop(key, None)
        # progress stale
        progress_age = now - float(self.last_progress_ts)
        if progress_age > 1800 and "progress_stalled" not in self.active_anomalies:
            self.active_anomalies["progress_stalled"] = now
            try:
                log_size = self.log_path.stat().st_size
            except Exception:
                log_size = None
            self.send_orca(
                "progress_stalled", "escalation",
                "H0_S1_H0 training progress stalled",
                f"No new iteration logged for {progress_age:.0f}s (threshold 1800s). last_it={self.last_it}, "
                f"training_pid={self.pid} alive={alive}, log_size={log_size}, last_row={self.last_row}, "
                f"monitor last ts={(status or {}).get('ts_iso')} anomalies={(status or {}).get('anomalies')}.",
            )
        elif progress_age <= 1800:
            self.active_anomalies.pop("progress_stalled", None)
        # disk free
        try:
            sv = os.statvfs(ROOT)
            free_gib = sv.f_bavail * sv.f_frsize / 2**30
        except Exception:
            free_gib = None
        if free_gib is not None and free_gib < 5.0 and "disk_low" not in self.active_anomalies:
            self.active_anomalies["disk_low"] = now
            self.send_orca(
                "disk_low", "escalation",
                "H0_S1_H0 low disk space",
                f"Disk free for {ROOT} is {free_gib:.2f} GiB < 5 GiB threshold at {now_iso()}; last_it={self.last_it}, "
                f"training_pid={self.pid} alive={alive}. Notifier read-only; no cleanup done.",
            )
        elif free_gib is not None and free_gib >= 5.0:
            self.active_anomalies.pop("disk_low", None)

    def _handle_exit(self, alive: bool) -> bool:
        if alive:
            self.exit_seen_ts = None
            return False
        now = time.time()
        if self.exit_seen_ts is None:
            self.exit_seen_ts = now
            self.save_state()
        if now - float(self.exit_seen_ts) < 15.0:
            return False
        exitcode_file = Path(self.meta.get("exitcode_file", self.evidence_dir / "train.exitcode"))
        exitcode = None
        try:
            if exitcode_file.exists():
                exitcode = int(exitcode_file.read_text().strip())
        except Exception:
            pass
        lm = load_json(self.launch_meta_path) or {}
        if lm.get("exitcode") is not None:
            exitcode = int(lm["exitcode"])
        final_it = max(self.last_it, int(self.last_row.get("it", 0)) if self.last_row else 0)
        paired = self._checkpoint_files(self.max_iterations)
        status = self._monitor_status()
        ictx = ""
        if final_it >= self.max_iterations and exitcode == 0:
            key = "training_completed_30000"
            pair_desc = ""
            if paired["complete"]:
                pair_desc = "final paired checkpoint files: " + ", ".join(f"{n}={v.get('size_bytes')}B" for n, v in paired["files"].items())
            else:
                pair_desc = f"WARNING final paired checkpoint incomplete/missing: {paired}"
            subject = "H0_S1_H0 training completed 30000 iterations (exit 0)"
            body = (
                f"Training process pid={self.pid} exited after {final_it} iterations with exitcode=0 at {now_iso()} "
                f"(wall info from meta: start={lm.get('start_time')} end={lm.get('end_time')} wall_s={lm.get('wall_s')}). "
                f"{pair_desc}. Last log row: {self._row_summary(self.last_row)}. "
                f"Monitor last snapshot={(status or {}).get('ts_iso')} anomalies={(status or {}).get('anomalies')}. "
                f"Paths: {self.formal_dir}, {self.evidence_dir}."
            )
            self.send_orca(key, "handoff", subject, body)
            self.log_event("stop", reason="completed_30000", final_it=final_it, exitcode=exitcode)
            self.stopped = True
            return True
        key = "abnormal_exit"
        if key not in self.state["sent_events"]:
            subject = "H0_S1_H0 training process exited abnormally"
            body = (
                f"Training process pid={self.pid} is not alive at {now_iso()}; exitcode={exitcode}, final_it={final_it} "
                f"(target {self.max_iterations}), exitcode_file={exitcode_file}. Last log row: {self._row_summary(self.last_row)}. "
                f"Monitor last snapshot={(status or {}).get('ts_iso')} anomalies={(status or {}).get('anomalies')}. "
                f"Alert={self.evidence_dir / 'ALERT.json'} exists={(self.evidence_dir / 'ALERT.json').exists()}. "
                f"Notifier does not restart training."
            )
            self.send_orca(key, "escalation", subject, body)
        self.log_event("stop", reason="abnormal_exit", final_it=final_it, exitcode=exitcode)
        self.stopped = True
        return True

    def run_poll(self) -> None:
        self.state["polls"] = int(self.state.get("polls", 0)) + 1
        if self._handle_pause():
            self.save_state()
            return
        alive = self._proc_alive(self.pid)
        self._tail_log()
        self._evaluate_milestones(alive)
        self._evaluate_monitor_and_progress(alive)
        if self._handle_exit(alive):
            self.save_state()
            return
        self.state["last_poll_ts"] = now_iso()
        self.save_state()

    def test_ready_message(self) -> bool:
        key = "test_notifier_ready"
        if key in self.state["sent_events"]:
            return True
        body = (
            f"P1Train notifier is ready and running (internal test message from worker terminal {self.from_handle}; "
            f"Run run_cabe7fa23821). Notifier PID {os.getpid()} will read only existing training logs/passive records/monitor "
            f"status and wake coordinator via handoff/escalation on: WM-only warmup end + policy 501 effective; paired "
            f"checkpoints at 1000 then every 5000 (30000 included in completion); completion/exit at 30000; abnormal exit; "
            f"sustained monitor anomaly/monitor death/stale snapshot/log error/progress stall/low disk/pause. "
            f"One message per event, dedupe state={self.state_path}, log={self.log_jsonl}. Training pid={self.pid} alive={self._proc_alive(self.pid)} "
            f"last_it={self.last_it}."
        )
        return self.send_orca(key, "handoff", "P1Train notifier ready (internal test)", body)

    def run(self, test_only: bool = False) -> None:
        lock_f = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[NOTIFY] already running (lock held): {self.lock_path}", flush=True)
            return
        lock_f.seek(0)
        lock_f.truncate()
        lock_f.write(f"{os.getpid()} {now_iso()}\n")
        lock_f.flush()
        self.pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
        self.log_event("start", pid=os.getpid(), from_handle=self.from_handle, orca_bin=self.orca_bin, interval_s=self.interval, test_only=test_only)
        try:
            if test_only:
                ok = self.test_ready_message()
                print(f"[NOTIFY] test_only sent={ok}", flush=True)
                return
            if "test_notifier_ready" not in self.state["sent_events"]:
                self.test_ready_message()
            # parse existing log from start on first poll (small read-only tail)
            while not self.stopped:
                try:
                    self.run_poll()
                except Exception as exc:  # noqa: BLE001
                    self.log_event("error", where="poll", error=f"{type(exc).__name__}: {exc}")
                if self.stopped:
                    break
                slept = 0.0
                while slept < self.interval and not self.stopped:
                    step = min(5.0, self.interval - slept)
                    time.sleep(step)
                    slept += step
                    if self._proc_alive(self.pid) is False and self.exit_seen_ts is None:
                        # wake immediately on process exit to finish exit handling promptly
                        break
            self.log_event("stop", reason="notifier_loop_end", polls=self.state.get("polls"), last_it=self.last_it)
        finally:
            try:
                lock_f.close()
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta", default=str(ROOT / "artifacts/phase1/train/launch_meta.json"))
    ap.add_argument("--evidence-dir", default=str(ROOT / "artifacts/phase1/train"))
    ap.add_argument("--project-state", default=str(ROOT / "PROJECT_STATE.json"))
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--from-handle", default=None)
    ap.add_argument("--orca-bin", default=None)
    ap.add_argument("--test-only", action="store_true", help="send only the one-time internal test notification and exit")
    args = ap.parse_args()
    n = Notifier(args)
    n.run(test_only=args.test_only)


if __name__ == "__main__":
    main()
