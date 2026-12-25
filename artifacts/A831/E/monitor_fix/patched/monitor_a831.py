#!/usr/bin/env python3
"""Detached lightweight monitor for A831_S1_HeightMap_Seed42 training (worker B).

Reads the launch meta / train log / passive stats / checkpoints / PROJECT_STATE.
Writes only under artifacts/A831/B/run/ (meta parent).  Enforces pause states
and the cumulative GPU wall budget (9360 s total including init/compile/train/
evaluation; eval reserve 1200 s by default -> training wall cap), stops the
training process group safely (SIGINT, SIGKILL fallback), and sends deduplicated
milestone / alert notifications to the coordinator through
``orca orchestration send`` when a sender handle is configured.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
PAUSE_MARKER_NAME = "pause_marker.json"
QUOTA_USAGE_LIMIT_RE = re.compile(r"stopped at its usage limit", re.IGNORECASE)
NETWORK_ERROR_HINTS = ("connection", "network", "timed out", "timeout", "unreachable", "temporary failure", "name or service", "econn", "socket")
ITER_RE = re.compile(
    r"^it (\d+) \| ([\d.eE+-]+) h \| wm (\S+) e8 (\S+) bce (\S+) \| pi (\S+) v (\S+) imag_r (\S+) surv (\S+) \| "
    r"ep_len (\S+) term (\S+) eta (\S+)/(\S+) .*?\| ([\d.eE+-]+) it/s mem ([\d.eE+-]+)G(?: \| skipped (\d+))?"
)
BAD_LOG_PATTERNS = (
    ("nonfinite_sim_state", "[collect] non-finite simulator state"),
    ("device_assert", "device-side assert"),
    ("a831_fatal", "[A831] FATAL"),
    ("cuda_error", "CUDA error"),
    ("traceback", "Traceback (most recent call last)"),
    ("runtime_error", "RuntimeError:"),
    ("assertion_error", "AssertionError"),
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


def load_json(path: Path):
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return str(obj)


def fl(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def quota_warning_in_text(text: str) -> bool:
    return bool(QUOTA_USAGE_LIMIT_RE.search(text or ""))


def looks_like_network_error(text: str) -> bool:
    low = (text or "").lower()
    return any(hint in low for hint in NETWORK_ERROR_HINTS)


class Monitor:
    def __init__(self, meta_path: Path, interval: float):
        self.meta_path = meta_path.resolve()
        self.evidence_dir = self.meta_path.parent
        self.interval = float(interval)
        self.meta = load_json(self.meta_path) or {}
        self.pid = int(self.meta.get("pid", 0))
        self.pgid = int(self.meta.get("pgid", self.pid))
        self.log_path = Path(self.meta.get("log_path", ""))
        self.passive_dir = Path(self.meta.get("passive_dir", self.evidence_dir / "passive"))
        self.formal_dir = Path(self.meta.get("formal_dir", ""))
        self.project_state = Path(self.meta.get("project_state", self.evidence_dir.parents[3] / "PROJECT_STATE.json"))
        self.start_epoch = float(self.meta.get("start_epoch", time.time()))
        self.budget_limit = float(self.meta.get("budget_limit_s", 9360.0))
        self.prior_used = float(self.meta.get("prior_gpu_used_s", 0.0))
        self.eval_reserve = float(self.meta.get("eval_reserve_s", 1200.0))
        self.train_wall_cap = max(0.0, self.budget_limit - self.prior_used - self.eval_reserve)
        self.budget_stop_margin = float(self.meta.get("budget_stop_margin_s", 60.0))
        self.hard_limit_wall = max(0.0, self.budget_limit - self.prior_used)
        self.max_iterations = int(self.meta.get("max_iterations", 3000))
        self.wm_only_iters = int(self.meta.get("wm_only_iters", 500))
        self.from_handle = self.meta.get("orca_from") or os.environ.get("ORCA_TERMINAL_HANDLE") or ""
        self.task_id = self.meta.get("task_id", "")
        self.dispatch_id = self.meta.get("dispatch_id", "")
        self.orca_bin = shutil.which("orca") or "/root/.orca/cli/bin/orca"
        self.orca_enabled = bool(self.from_handle) and not bool(self.meta.get("no_orca", False))
        self.state_path = self.evidence_dir / "notify_state.json"
        self.notify_log = self.evidence_dir / "notify_log.jsonl"
        self.status_path = self.evidence_dir / "status.json"
        self.monitor_jsonl = self.evidence_dir / "monitor.jsonl"
        self.pid_path = self.evidence_dir / "monitor.pid"
        self.lock_path = self.evidence_dir / "monitor.lock"
        self.st = load_json(self.state_path) or {"sent": {}, "polls": 0}
        self.st.setdefault("sent", {})
        self.st.setdefault("quota_limited_events", {})
        self.pause_marker_path = self.evidence_dir / PAUSE_MARKER_NAME
        self.log_pos = int(self.st.get("log_pos", 0))
        self.log_partial = self.st.get("log_partial", "")
        self.last_row = self.st.get("last_row")
        self.last_it = int(self.st.get("last_it", 0))
        self.first_it_seen = bool(self.st.get("first_it_seen", False))
        self.errors = list(self.st.get("errors", []))
        self.pause_signaled = bool(self.st.get("pause_signaled", False))
        self.budget_warned = bool(self.st.get("budget_warned", False))
        self.budget_stopped = bool(self.st.get("budget_stopped", False))
        self.killed = bool(self.st.get("killed", False))
        self.exit_seen = False
        self.first_row_ts = self.st.get("first_row_ts")
        self.alert_path = self.evidence_dir / "ALERT.json"
        self.lock_f = None

    # ---------------------------------------------------------------- helpers
    def save(self):
        self.st.update(
            {
                "log_pos": self.log_pos,
                "log_partial": self.log_partial,
                "last_row": self.last_row,
                "last_it": self.last_it,
                "first_it_seen": self.first_it_seen,
                "errors": self.errors[-50:],
                "pause_signaled": self.pause_signaled,
                "budget_warned": self.budget_warned,
                "budget_stopped": self.budget_stopped,
                "killed": self.killed,
                "first_row_ts": self.first_row_ts,
                "polls": int(self.st.get("polls", 0)) + 1,
                "updated_ts": now_iso(),
            }
        )
        atomic_json(self.state_path, clean_json(self.st))

    def alive(self) -> bool:
        try:
            if not Path(f"/proc/{self.pid}").exists():
                return False
            st = Path(f"/proc/{self.pid}/stat").read_text()
            rp = st.rfind(")")
            return st[rp + 2 :].split()[0] != "Z"
        except Exception:
            return False

    def _alert(self, code: str, message: str, details=None):
        rec = {"ts": time.time(), "ts_iso": now_iso(), "pid": os.getpid(), "code": code, "message": message, "details": details or {}}
        try:
            if not self.alert_path.exists():
                atomic_json(self.alert_path, rec)
            append_line(self.evidence_dir / "alerts.jsonl", json.dumps(clean_json(rec)))
        except Exception:
            pass

    def _signal_group(self, sig: int, reason: str):
        try:
            os.killpg(self.pgid, sig)
            append_line(self.evidence_dir / "worker.log", f"[{now_iso()}] monitor {reason}: sent {signal.Signals(sig).name} to pgid {self.pgid}")
            return True
        except Exception as exc:  # noqa: BLE001
            append_line(self.evidence_dir / "worker.log", f"[{now_iso()}] monitor {reason}: signal failed {type(exc).__name__}: {exc}")
            return False

    def _write_pause_marker(self, reason: str, details: dict | None = None) -> dict:
        rec = {
            "kind": "a831_pause_marker",
            "reason": reason,
            "source": "monitor_a831",
            "ts": time.time(),
            "ts_iso": now_iso(),
            "monitor_pid": os.getpid(),
            "training_pid": self.pid,
            "evidence_dir": str(self.evidence_dir),
            "note": "explicit quota signal; launcher must check this marker first and stop training safely",
        }
        rec.update(details or {})
        try:
            if not self.pause_marker_path.exists():
                atomic_json(self.pause_marker_path, clean_json(rec))
            return {"path": str(self.pause_marker_path), "written": True, "reason": reason}
        except Exception as exc:  # noqa: BLE001
            append_line(self.evidence_dir / "worker.log", f"[{now_iso()}] monitor pause marker write failed: {type(exc).__name__}: {exc}")
            return {"path": str(self.pause_marker_path), "written": False, "reason": reason, "error": f"{type(exc).__name__}: {exc}"}

    def _notify(self, event: str, kind: str, subject: str, body: str):
        if event in self.st["sent"] or event in self.st.get("quota_limited_events", {}):
            return
        rec = {"ts": time.time(), "event": event, "kind": kind, "subject": subject, "body": body, "sent": False,
               "delivery": "not_attempted", "error_kind": None}
        if self.orca_enabled:
            cmd = [self.orca_bin, "orchestration", "send", "--from", self.from_handle, "--type", kind, "--subject", subject, "--body", body]
            if self.task_id:
                cmd += ["--task-id", self.task_id]
            if self.dispatch_id:
                cmd += ["--dispatch-id", self.dispatch_id]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
                stdout = r.stdout or ""
                stderr = r.stderr or ""
                combined = stdout + "\n" + stderr
                rec["exitcode"] = r.returncode
                rec["stdout_tail"] = stdout[-300:]
                rec["stderr_tail"] = stderr[-300:]
                if quota_warning_in_text(combined):
                    rec["sent"] = False
                    rec["delivery"] = "quota_limited"
                    rec["error_kind"] = "quota_limit"
                    rec["retryable"] = False
                    marker = self._write_pause_marker("orca_usage_limit", {
                        "source_detail": "monitor_a831._notify",
                        "notify_event": event,
                        "notify_kind": kind,
                        "subject": subject,
                        "orca_exitcode": r.returncode,
                        "stdout_tail": rec["stdout_tail"],
                        "stderr_tail": rec["stderr_tail"],
                    })
                    rec["pause_marker"] = marker["path"]
                    rec["pause_marker_written"] = bool(marker.get("written"))
                    if marker.get("error"):
                        rec["pause_marker_error"] = marker["error"]
                elif r.returncode == 0:
                    rec["sent"] = True
                    rec["delivery"] = "sent"
                else:
                    kind_err = "network_error" if looks_like_network_error(combined) else "orca_error"
                    rec["sent"] = False
                    rec["delivery"] = kind_err
                    rec["error_kind"] = kind_err
                    rec["retryable"] = True
            except subprocess.TimeoutExpired as exc:
                rec["sent"] = False
                rec["delivery"] = "network_error"
                rec["error_kind"] = "network_error"
                rec["retryable"] = True
                rec["error"] = f"TimeoutExpired: {exc}"
            except OSError as exc:
                rec["sent"] = False
                rec["delivery"] = "network_error"
                rec["error_kind"] = "network_error"
                rec["retryable"] = True
                rec["error"] = f"{type(exc).__name__}: {exc}"
            except Exception as exc:  # noqa: BLE001
                rec["sent"] = False
                rec["delivery"] = "notify_error"
                rec["error_kind"] = "notify_error"
                rec["retryable"] = True
                rec["error"] = f"{type(exc).__name__}: {exc}"
        else:
            rec["delivery"] = "orca_disabled"
        append_line(self.notify_log, json.dumps(clean_json(rec)))
        if rec["sent"] or not self.orca_enabled:
            self.st["sent"][event] = {"ts": rec["ts"], "subject": subject, "sent": rec["sent"]}
        elif rec.get("delivery") == "quota_limited":
            self.st.setdefault("quota_limited_events", {})[event] = {
                "ts": rec["ts"], "subject": subject, "delivery": "quota_limited",
                "error_kind": "quota_limit", "pause_marker": rec.get("pause_marker"), "sent": False,
            }
        print(f"[A831MON] notify {event} kind={kind} sent={rec['sent']} delivery={rec.get('delivery')} subject={subject}", flush=True)

    def _read_state(self):
        st = load_json(self.project_state)
        return st if isinstance(st, dict) else {}

    def _parse_log(self):
        if not self.log_path.is_file():
            return
        try:
            size = self.log_path.stat().st_size
            if size < self.log_pos:
                self.log_pos = 0
                self.log_partial = ""
            with open(self.log_path, "rb") as f:
                f.seek(self.log_pos)
                chunk = f.read(min(4 << 20, max(0, size - self.log_pos)))
                self.log_pos += len(chunk)
            text = self.log_partial + chunk.decode("utf-8", errors="replace")
            lines = text.split("\n")
            self.log_partial = lines[-1]
            for line in lines[:-1]:
                self._handle_line(line)
        except Exception as exc:  # noqa: BLE001
            append_line(self.evidence_dir / "worker.log", f"[{now_iso()}] monitor log read error: {exc}")

    def _handle_line(self, line: str):
        s = line.strip()
        if not s:
            return
        for code, pat in BAD_LOG_PATTERNS:
            if pat in s:
                self.errors.append({"ts": time.time(), "code": code, "line": s[:500]})
                if code in ("nonfinite_sim_state", "device_assert", "a831_fatal"):
                    self._alert(code, s[:500])
                    if self.alive() and not self.pause_signaled:
                        self._signal_group(signal.SIGINT, f"stop on {code}")
                    self._notify(f"alert:{code}", "escalation", f"A831 alert: {code}", s[:800])
                return
        m = ITER_RE.match(s)
        if m:
            it = int(m.group(1))
            vals = {
                "it": it,
                "wall_h": fl(m.group(2)),
                "wm_loss": fl(m.group(3)),
                "wm_err_8step": fl(m.group(4)),
                "contact_bce": fl(m.group(5)),
                "policy_loss": fl(m.group(6)),
                "value_loss": fl(m.group(7)),
                "imag_reward": fl(m.group(8)),
                "survival": fl(m.group(9)),
                "ep_len": fl(m.group(10)),
                "term": fl(m.group(11)),
                "it_per_s": fl(m.group(14)),
                "mem_gb": fl(m.group(15)),
                "skipped": int(m.group(16)) if m.group(16) else 0,
            }
            ts = time.time()
            if self.first_row_ts is None:
                self.first_row_ts = ts
            self.first_it_seen = True
            self.last_it = it
            self.last_row = vals
            # warmup: policy metrics are undefined until the first policy update at runner it=500 (log_it=501)
            policy_defined = (it >= self.wm_only_iters + 10) or bool(load_json(self.passive_dir / "first_policy_update.json"))
            if not math.isfinite(vals["wm_loss"]) or not math.isfinite(vals["wm_err_8step"]) or not math.isfinite(vals["contact_bce"]):
                self.errors.append({"ts": ts, "code": "nonfinite_wm_log", "it": it, "row": vals})
                self._alert("nonfinite_wm_log", f"non-finite WM metric at it {it}: {vals}")
                self._notify(f"alert:nonfinite_wm_log:{it}", "escalation", "A831 alert: non-finite WM metric", str(vals)[:800])
            if policy_defined and not (math.isfinite(vals["policy_loss"]) and math.isfinite(vals["value_loss"]) and math.isfinite(vals["imag_reward"]) and math.isfinite(vals["survival"])):
                self.errors.append({"ts": ts, "code": "nonfinite_policy_log", "it": it, "row": vals})
                self._alert("nonfinite_policy_log", f"non-finite policy metric at it {it}: {vals}")
                self._notify(f"alert:nonfinite_policy_log:{it}", "escalation", "A831 alert: non-finite policy metric", str(vals)[:800])

    def _check_passive(self):
        pre = load_json(self.passive_dir / "pre_sampling.json")
        if pre:
            self._notify("pre_sampling_ready", "handoff", "A831 pre-sampling locked and verified",
                         "pre_sampling.json ready: 2048 env resets all clip 831, bin_p 0.25 on four 831 bins, weights one-hot 831, layout 863/815/7973.")
        warm = load_json(self.passive_dir / "warmup_collect.json")
        if warm:
            self._notify("warmup_complete", "handoff", "A831 warmup collect complete",
                         f"warmup_collect.json ready: env_transitions={warm.get('warmup_env_transitions')} all clip 831; WM/policy metrics undefined until first update.")
        fwm = load_json(self.passive_dir / "first_wm_update.json")
        if fwm:
            self._notify("first_wm_update", "handoff", "A831 first WM update verified",
                         f"first_wm_update.json ready at log_it={fwm.get('log_it')} delta_l2={fwm.get('weights', {}).get('delta_l2')} returned_finite={fwm.get('returned_all_finite')}.")
        fpi = load_json(self.passive_dir / "first_policy_update.json")
        if fpi:
            self._notify("first_policy_update_501", "handoff", "A831 first policy update verified (log_it 501)",
                         f"first_policy_update.json ready at runner_it={fpi.get('runner_it_0based')}: starts={fpi.get('imagination_starts', {}).get('count')} all clip 831, actor/critic changed finite.")
        cps = load_json(self.passive_dir / "checkpoints_latest.json") or {}
        for ev in cps.get("events", []):
            it = int(ev.get("it", -1))
            if it in (1000, 2000, 3000) and Path(ev["model"]).is_file() and Path(ev["sidecar"]).is_file():
                self._notify(f"checkpoint_{it}", "handoff", f"A831 checkpoint {it} saved",
                             f"paired model_{it}.pt + acp_state_{it}.pt present ({ev.get('model_bytes')}/{ev.get('sidecar_bytes')} B), wall_since_process_start={ev.get('wall_since_process_start_s'):.1f}s.")
        bstop = load_json(self.passive_dir / "budget_stop.json")
        if bstop:
            self._notify("budget_stop_saved", "handoff", f"A831 budget_stop at complete iteration {bstop.get('it')}",
                         f"budget_stop.json ready: trigger={bstop.get('trigger')} completed_it={bstop.get('it')} elapsed={bstop.get('elapsed_s'):.1f}s "
                         f"margin={bstop.get('margin_s')}s checkpoint_saved={bstop.get('checkpoint_saved')} "
                         f"reused_existing={bstop.get('checkpoint_reused_existing_valid_pair')} model={bstop.get('checkpoint_model')} "
                         f"sidecar={bstop.get('checkpoint_sidecar')}; distinct from normal completion")
        final = load_json(self.passive_dir / "passive_final.json")
        if final:
            status = final.get("status")
            if status == "budget_stop":
                ev, kind = "training_budget_stop", "handoff"
                subj = f"A831 training budget_stop at it {final.get('final_it')}"
                body = (f"final_it={final.get('final_it')} status=budget_stop checkpoint_it={final.get('checkpoint_it')} "
                        f"model={final.get('checkpoint_model')} sidecar={final.get('checkpoint_sidecar')} "
                        f"counts={final.get('counts')} process_wall_s={final.get('process_wall_s'):.1f}s; distinct from completed.")
            elif status == "completed" and int(final.get("final_it", -1)) >= self.max_iterations:
                ev, kind = "training_completed_3000", "handoff"
                subj = f"A831 training completed at it {final.get('final_it')}"
                body = f"final_it={final.get('final_it')} status=completed error={final.get('error')} counts={final.get('counts')} process_wall_s={final.get('process_wall_s'):.1f}s."
            elif status == "completed":
                ev, kind = "training_early_exit_0", "handoff"
                subj = f"A831 training completed early at it {final.get('final_it')}"
                body = f"final_it={final.get('final_it')} status=completed error={final.get('error')} counts={final.get('counts')} process_wall_s={final.get('process_wall_s'):.1f}s."
            else:
                ev, kind = f"training_exit_{status}", "escalation"
                subj = f"A831 training {status} at it {final.get('final_it')}"
                body = f"final_it={final.get('final_it')} status={status} error={final.get('error')} counts={final.get('counts')} process_wall_s={final.get('process_wall_s'):.1f}s."
            self._notify(ev, kind, subj, body)
        return {"pre_sampling": bool(pre), "warmup": bool(warm), "first_wm": bool(fwm), "first_policy": bool(fpi),
                "budget_stop": bool(bstop), "final": bool(final), "final_status": (final or {}).get("status")}

    def _check_budget_and_pause(self, now: float):
        elapsed = now - self.start_epoch
        state = self._read_state()
        status = str(state.get("status", ""))
        pause_reason = str(state.get("pause_reason", "") or "")
        quota_agent = state.get("quota_exhausted_agent")
        quota_state = status.upper() == "PAUSED_QUOTA" or pause_reason.upper() == "PAUSED_QUOTA" or bool(quota_agent)
        paused = status.upper() in PAUSE_STATES or pause_reason.upper() in PAUSE_STATES or bool(quota_agent)
        pause_msg = None
        if paused and not self.pause_signaled:
            self.pause_signaled = True
            pause_msg = f"PROJECT_STATE pause detected status={status!r} pause_reason={pause_reason!r} quota_exhausted_agent={quota_agent!r}"
            if quota_state:
                marker = self._write_pause_marker("project_state_quota", {
                    "source_detail": "monitor_a831._check_budget_and_pause",
                    "state_status": status, "pause_reason": pause_reason,
                    "quota_exhausted_agent": quota_agent,
                })
                pause_msg += f" pause_marker={marker['path']} written={marker.get('written')}"
            self._alert("pause_state", pause_msg)
            if self.alive():
                self._signal_group(signal.SIGINT, "pause state")
            self._notify("pause_state", "escalation", "A831 paused by PROJECT_STATE", pause_msg)
        # budget: cumulative wall includes launch->exit, evaluation reserve is protected
        remaining_reserve = self.hard_limit_wall - elapsed
        train_cap_remaining = self.train_wall_cap - elapsed
        budget_msg = None
        if not self.budget_warned and elapsed >= max(0.0, self.train_wall_cap - 300.0):
            self.budget_warned = True
            budget_msg = (
                f"elapsed={elapsed:.1f}s train_wall_cap={self.train_wall_cap:.1f}s (limit {self.budget_limit:.0f} - prior {self.prior_used:.0f} - eval_reserve {self.eval_reserve:.0f}); "
                f"remaining_training={train_cap_remaining:.1f}s remaining_hard={remaining_reserve:.1f}s"
            )
            self._notify("budget_warning", "escalation", "A831 budget warning (within 300s of training cap)", budget_msg)
        # rate / ETA from train.log / passive last_it
        rate = None
        eta_final = None
        if self.first_it_seen and self.first_row_ts and self.last_it > 0:
            dt = now - float(self.first_row_ts)
            if dt > 5 and self.last_it >= 10:
                rate = self.last_it / dt
                if rate > 0:
                    eta_final = (self.max_iterations - self.last_it) / rate
        if self.alive():
            if elapsed >= self.hard_limit_wall - 30.0 and not self.killed:
                self.killed = True
                self._signal_group(signal.SIGKILL, "hard budget limit")
                self._notify("budget_hard_kill", "escalation", "A831 hard budget limit reached",
                             f"elapsed={elapsed:.1f}s >= hard_limit-30s ({self.hard_limit_wall - 30:.1f}s)")
            elif not self.budget_stopped and elapsed >= self.train_wall_cap:
                self.budget_stopped = True
                self._signal_group(signal.SIGINT, "training budget cap")
                self._notify("budget_safe_stop", "escalation", "A831 training safe-stopped at budget cap",
                             f"elapsed={elapsed:.1f}s >= train_wall_cap={self.train_wall_cap:.1f}s; reserve {self.eval_reserve:.0f}s kept of {self.budget_limit:.0f}s limit; rate={rate} eta_final={eta_final}")
        return {
            "elapsed_s": elapsed,
            "budget_limit_s": self.budget_limit,
            "prior_gpu_used_s": self.prior_used,
            "eval_reserve_s": self.eval_reserve,
            "train_wall_cap_s": self.train_wall_cap,
            "budget_stop_margin_s": self.budget_stop_margin,
            "soft_stop_threshold_s": max(0.0, self.train_wall_cap - self.budget_stop_margin),
            "remaining_training_s": train_cap_remaining,
            "remaining_hard_s": remaining_reserve,
            "rate_it_per_s": rate,
            "eta_final_s": eta_final,
            "paused": paused,
            "status": status,
        }

    def poll(self) -> bool:
        now = time.time()
        self._parse_log()
        pstate = self._check_passive()
        budget = self._check_budget_and_pause(now)
        exitcode = None
        ex_p = self.evidence_dir / "train.exitcode"
        if ex_p.is_file():
            try:
                exitcode = int(ex_p.read_text().strip())
            except Exception:
                exitcode = -999
        alive = self.alive()
        final = load_json(self.passive_dir / "passive_final.json")
        if not alive and exitcode is None:
            # process gone without launcher-written exit code yet: wait one poll if launcher alive
            sup = int(self.meta.get("supervisor_pid", 0) or 0)
            sup_alive = False
            try:
                st = Path(f"/proc/{sup}/stat").read_text() if sup else ""
                rp = st.rfind(")")
                sup_alive = bool(st) and st[rp + 2 :].split()[0] != "Z"
            except Exception:
                sup_alive = False
            if not sup_alive:
                exitcode = -1
        if not alive and not self.exit_seen:
            self.exit_seen = True
            if exitcode == 0 and final and final.get("status") == "completed" and int(final.get("final_it", -1)) >= self.max_iterations:
                self._notify("training_completed_3000", "handoff", "A831 training completed 3000 iterations",
                             f"exit=0 final_it={final.get('final_it')} counts={final.get('counts')}")
            elif exitcode == 0 and final and final.get("status") == "budget_stop":
                self._notify("training_budget_stop", "handoff", f"A831 training budget_stop exit 0 at it {final.get('final_it')}",
                             f"exit=0 final_it={final.get('final_it')} status=budget_stop checkpoint_it={final.get('checkpoint_it')} "
                             f"model={final.get('checkpoint_model')} sidecar={final.get('checkpoint_sidecar')}")
            elif exitcode == 0 and final and final.get("status") == "completed":
                self._notify("training_early_exit_0", "handoff", "A831 training exited 0 before max iterations",
                             f"exit=0 final_it={final.get('final_it')} status=completed; see passive_final.json")
            else:
                msg = f"training pid {self.pid} exited code={exitcode} final={None if not final else final.get('status')} errors={self.errors[-3:]}"
                self._alert("abnormal_exit", msg)
                self._notify("abnormal_exit", "escalation", "A831 training abnormal exit", msg)
        status = {
            "ts": now,
            "ts_iso": now_iso(),
            "monitor_pid": os.getpid(),
            "training_pid": self.pid,
            "alive": alive,
            "exitcode": exitcode,
            "last_it": self.last_it,
            "last_row": self.last_row,
            "first_log_row_seen": self.first_it_seen,
            "warmup_metrics_undefined_policy_until_log_it_501": True,
            "passive_present": pstate,
            "budget_stop": load_json(self.passive_dir / "budget_stop.json"),
            "budget": budget,
            "errors_recent": self.errors[-10:],
            "notifications_sent": sorted(self.st.get("sent", {}).keys()),
            "quota_limited_events": sorted(self.st.get("quota_limited_events", {}).keys()),
            "pause_marker": {"path": str(self.pause_marker_path), "present": self.pause_marker_path.is_file()},
            "note": "monitor reads log/passive/state only; never touches GPU kernels; budget soft stop is done by the hook (paired save at complete iteration boundary at train_wall_cap - margin); monitor SIGINT at train_wall_cap is fallback only; budget_stop is distinct from completed",
        }
        atomic_json(self.status_path, clean_json(status))
        append_line(self.monitor_jsonl, json.dumps(clean_json(status)))
        return bool((not alive) and self.exit_seen)

    def run(self) -> int:
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.lock_f = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self.lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[A831MON] another monitor holds the lock; exiting", flush=True)
            return 2
        self.pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
        print(f"[A831MON] start pid={os.getpid()} training_pid={self.pid} interval={self.interval} train_wall_cap={self.train_wall_cap:.1f}s hard_limit={self.hard_limit_wall:.1f}s", flush=True)
        try:
            while True:
                done = self.poll()
                self.save()
                if done:
                    break
                time.sleep(self.interval)
        finally:
            try:
                self.lock_f.close()
            except Exception:
                pass
            print(f"[A831MON] stop pid={os.getpid()} ts={now_iso()}", flush=True)
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    args = ap.parse_args()
    return Monitor(Path(args.meta), args.interval).run()


if __name__ == "__main__":
    sys.exit(main())
