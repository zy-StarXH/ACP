#!/usr/bin/env python3
"""Offline CPU tests for the A831 monitor/launcher patches.

No GPU, no simulator, no real `orca` call, no writes outside
artifacts/A831/E/monitor_fix/.  The original reviewed B files are loaded from
the snapshot under original/ and the patched copies from patched/.  Each
scenario runs against both; the old version fails the regression scenarios and
the new version passes them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

MONITOR_FIX = Path(__file__).resolve().parent
ROOT = Path("/root/gpufree-data/ACP")
B_DIR = ROOT / "artifacts/A831/B"
WORK = MONITOR_FIX / "test_work"
PAUSE_MARKER = "pause_marker.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install_launcher_globals(mod) -> None:
    """The snapshot lives deeper than B/, so bind its project globals to the real root."""
    mod.ROOT = ROOT
    mod.B_DIR = B_DIR
    mod.HOOK_DIR = B_DIR / "hook"
    mod.EVID_DIR = B_DIR / "run"
    mod.EXPERIMENT_DIR = ROOT / "experiments/phase1/A831_S1_HeightMap_Seed42"
    mod.DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
    mod.H0_PARAMS = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"
    mod.PROJECT_STATE = ROOT / "PROJECT_STATE.json"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def monitor_meta(case: Path, *, orca: bool = False) -> Path:
    (case / "passive").mkdir(parents=True, exist_ok=True)
    write_json(case / "PROJECT_STATE.json", {"status": "RUNNING", "pause_reason": None})
    meta = {
        "pid": 99999999,
        "pgid": 99999999,
        "log_path": str(case / "train.log"),
        "passive_dir": str(case / "passive"),
        "formal_dir": str(case / "formal"),
        "project_state": str(case / "PROJECT_STATE.json"),
        "start_epoch": time.time(),
        "budget_limit_s": 9360.0,
        "prior_gpu_used_s": 0.0,
        "eval_reserve_s": 1200.0,
        "max_iterations": 3000,
        "wm_only_iters": 500,
        "orca_from": "term_selftest" if orca else "",
        "no_orca": not orca,
        "supervisor_pid": 0,
    }
    meta_path = case / "launch_meta.json"
    write_json(meta_path, meta)
    return meta_path


def install_run_fake(fake):
    orig = subprocess.run
    subprocess.run = fake
    return orig


# ---------------------------------------------------------------------------
# 1. normal multi-round poll loop then normal exit
# ---------------------------------------------------------------------------
def run_loop_trial(module, case: Path, alive_polls: int = 3) -> dict:
    meta_path = monitor_meta(case)

    class Trial(module.Monitor):
        def __init__(self, mp: Path):
            super().__init__(mp, 0.0)
            self.calls = 0
            self.alive_flag = True
            self.returns: list[dict] = []

        def alive(self) -> bool:
            return self.alive_flag

        def poll(self) -> bool:
            self.calls += 1
            if self.calls == alive_polls + 1:
                self.alive_flag = False
                (self.evidence_dir / "train.exitcode").write_text("0\n", encoding="utf-8")
                write_json(self.passive_dir / "passive_final.json", {
                    "status": "completed", "final_it": 3000, "error": None,
                    "counts": {"collect_iters": 3000}, "process_wall_s": 7330.3,
                })
            alive_before = self.alive_flag
            ret = super().poll()
            self.returns.append({"call": self.calls, "alive_before": bool(alive_before), "poll_ret": bool(ret)})
            return ret

    mon = Trial(meta_path)
    rc = mon.run()
    status = read_json(case / "status.json") if (case / "status.json").is_file() else {}
    state = read_json(case / "notify_state.json") if (case / "notify_state.json").is_file() else {}
    notify = read_jsonl(case / "notify_log.jsonl")
    checks = {
        "run_rc_0": rc == 0,
        "poll_calls": mon.calls,
        "returns": mon.returns,
        "never_done_while_alive": all(not r["poll_ret"] for r in mon.returns if r["alive_before"]),
        "done_after_exit": bool(mon.returns and (not mon.returns[-1]["alive_before"]) and mon.returns[-1]["poll_ret"]),
        "kept_polling_past_one_alive_round": mon.calls >= alive_polls + 1,
        "final_status_alive_false": status.get("alive") is False,
        "final_exitcode_0": status.get("exitcode") == 0,
        "final_passive_completed": (status.get("passive_present") or {}).get("final_status") == "completed",
        "state_polls_equal_calls": state.get("polls") == mon.calls,
        "completed_notify_logged": any(r.get("event") == "training_completed_3000" for r in notify),
        "no_pause_marker": not (case / PAUSE_MARKER).exists(),
    }
    checks["ok"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return checks


# ---------------------------------------------------------------------------
# 2. notification classification (quota rc0 warning vs network error vs ok)
# ---------------------------------------------------------------------------
def real_quota_stdout() -> tuple[str, str]:
    log = B_DIR / "run/notify_log.jsonl"
    if log.is_file():
        for rec in read_jsonl(log):
            tail = rec.get("stdout_tail") or ""
            if "stopped at its usage limit" in tail:
                return tail, str(log)
    return (
        'messageId=msg_fallback warnings="Queued. run:run_x stopped at its usage limit; Orca continues it at Thu, Dec 24, 1:04 AM, then delivers this."\n',
        "fallback",
    )


def notify_trial(module, case: Path, scenario: str) -> dict:
    meta_path = monitor_meta(case, orca=True)
    mon = module.Monitor(meta_path, 1.0)
    mon.orca_bin = str(case / "fake_orca_binary_not_real")
    calls: list[list[str]] = []
    quota_stdout, quota_src = real_quota_stdout()
    log_path = case / "notify_log.jsonl"

    def fake_quota(cmd, **kwargs):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout=quota_stdout, stderr="")

    def fake_normal(cmd, **kwargs):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="messageId=msg_ok\n", stderr="")

    def fake_net_then_ok(cmd, **kwargs):
        calls.append(list(cmd))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=25)
        return types.SimpleNamespace(returncode=0, stdout="messageId=msg_ok\n", stderr="")

    def fake_nonzero_network(cmd, **kwargs):
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=1, stdout="", stderr="Error: connection refused (network unreachable)\n")

    orig = subprocess.run
    try:
        if scenario == "quota_rc0":
            subprocess.run = fake_quota
            mon._notify("evt_quota", "handoff", "A831 quota test", "body")
            mon._notify("evt_quota", "handoff", "A831 quota test", "body")  # must be deduped/not re-sent
            mon.save()
        elif scenario == "network_timeout_then_ok":
            subprocess.run = fake_net_then_ok
            mon._notify("evt_net", "handoff", "A831 net test", "body")
            mon._notify("evt_net", "handoff", "A831 net test", "body")
            mon.save()
        elif scenario == "network_nonzero":
            subprocess.run = fake_nonzero_network
            mon._notify("evt_neterr", "handoff", "A831 neterr test", "body")
            mon.save()
        elif scenario == "normal_ok":
            subprocess.run = fake_normal
            mon._notify("evt_ok", "handoff", "A831 ok test", "body")
            mon.save()
        else:
            raise ValueError(scenario)
    finally:
        subprocess.run = orig

    entries = read_jsonl(log_path)
    marker_path = case / PAUSE_MARKER
    marker = read_json(marker_path) if marker_path.is_file() else None
    state = read_json(case / "notify_state.json") if (case / "notify_state.json").is_file() else {}
    tmp_left = sorted(p.name for p in case.iterdir() if p.name.endswith(".tmp"))
    out = {
        "scenario": scenario,
        "scenario_source": quota_src if scenario == "quota_rc0" else "fixture",
        "fake_orca_calls": len(calls),
        "notify_entries": len(entries),
        "entries": entries,
        "marker_exists": marker_path.is_file(),
        "marker": marker,
        "tmp_left": tmp_left,
        "state_sent": sorted((state.get("sent") or {}).keys()),
        "state_quota_events": sorted((state.get("quota_limited_events") or {}).keys()),
    }
    if scenario == "quota_rc0":
        r = entries[0] if entries else {}
        out["check"] = {
            "not_sent": r.get("sent") is False,
            "delivery_quota_limited": r.get("delivery") == "quota_limited",
            "error_kind_quota_limit": r.get("error_kind") == "quota_limit",
            "not_retryable": r.get("retryable") is False,
            "rc0_preserved": r.get("exitcode") == 0,
            "stdout_has_warning": "stopped at its usage limit" in (r.get("stdout_tail") or ""),
            "deduped_single_call": len(calls) == 1,
            "single_log_entry": len(entries) == 1,
            "marker_present": marker_path.is_file(),
            "marker_reason": (marker or {}).get("reason") == "orca_usage_limit",
            "marker_event": (marker or {}).get("notify_event") == "evt_quota",
            "marker_kind": (marker or {}).get("kind") == "a831_pause_marker",
            "marker_atomic_no_tmp": not tmp_left,
            "not_in_sent_state": "evt_quota" not in out["state_sent"],
            "in_quota_state": "evt_quota" in out["state_quota_events"],
        }
    elif scenario == "network_timeout_then_ok":
        r0 = entries[0] if entries else {}
        r1 = entries[1] if len(entries) > 1 else {}
        out["check"] = {
            "two_attempts": len(calls) == 2,
            "two_log_entries": len(entries) == 2,
            "first_not_sent": r0.get("sent") is False,
            "first_network_error": r0.get("delivery") == "network_error" and r0.get("error_kind") == "network_error",
            "first_retryable": r0.get("retryable") is True,
            "first_error_timeout": "TimeoutExpired" in (r0.get("error") or ""),
            "second_sent": r1.get("sent") is True and r1.get("delivery") == "sent",
            "no_marker": not marker_path.is_file(),
            "in_sent_state": "evt_net" in out["state_sent"],
            "not_in_quota_state": "evt_net" not in out["state_quota_events"],
        }
    elif scenario == "network_nonzero":
        r = entries[0] if entries else {}
        out["check"] = {
            "not_sent": r.get("sent") is False,
            "delivery_network_error": r.get("delivery") == "network_error",
            "error_kind_network_error": r.get("error_kind") == "network_error",
            "retryable": r.get("retryable") is True,
            "no_marker": not marker_path.is_file(),
        }
    elif scenario == "normal_ok":
        r = entries[0] if entries else {}
        out["check"] = {
            "sent": r.get("sent") is True,
            "no_marker": not marker_path.is_file(),
            "in_sent_state": "evt_ok" in out["state_sent"],
        }
    out["ok"] = all(v for k, v in out["check"].items() if isinstance(v, bool))
    return out


# ---------------------------------------------------------------------------
# 3. explicit quota in PROJECT_STATE -> atomic marker + SIGINT (monitor)
# ---------------------------------------------------------------------------
def state_quota_trial(module, case: Path, payload: dict) -> dict:
    meta_path = monitor_meta(case)
    write_json(case / "PROJECT_STATE.json", payload)
    mon = module.Monitor(meta_path, 1.0)
    signals: list[tuple[int, str]] = []
    mon.alive = lambda: True
    mon._signal_group = lambda sig, reason: signals.append((int(sig), reason)) or True
    budget = mon._check_budget_and_pause(time.time())
    marker_path = case / PAUSE_MARKER
    marker = read_json(marker_path) if marker_path.is_file() else None
    tmp_left = sorted(p.name for p in case.iterdir() if p.name.endswith(".tmp"))
    checks = {
        "paused": bool(budget.get("paused")),
        "pause_signaled": bool(mon.pause_signaled),
        "sigint_sent": bool(signals and signals[-1][0] == int(signal.SIGINT)),
        "marker_present": marker_path.is_file(),
        "marker_reason": (marker or {}).get("reason") == "project_state_quota",
        "marker_atomic_no_tmp": not tmp_left,
    }
    checks["ok"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return {"checks": checks, "signals": signals, "marker": marker}


# ---------------------------------------------------------------------------
# 4. launcher marker priority preconditions + stop helper
# ---------------------------------------------------------------------------
def launcher_args(case: Path, state_payload: dict) -> types.SimpleNamespace:
    (case / "experiment").mkdir(parents=True, exist_ok=True)
    (case / "evidence").mkdir(parents=True, exist_ok=True)
    write_json(case / "PROJECT_STATE.json", state_payload)
    return types.SimpleNamespace(
        execute=False, authorized_by_a=False, check_gpu=False,
        project_state=str(case / "PROJECT_STATE.json"),
        experiment_dir=str(case / "experiment"),
        evidence_dir=str(case / "evidence"),
        task="Instinct-ACP-Track-G1-v1", num_envs=2048, seed=42, device="cuda:0",
        max_iterations=3000, wm_only_iters=500, save_interval=1000, log_interval=10,
        budget_limit_s=9360.0, eval_reserve_s=1200.0, budget_stop_margin_s=60.0,
        prior_gpu_used_s=0.0, monitor_interval=5.0, no_monitor=True, no_orca=True,
        orca_from="", task_id="", dispatch_id="", lock_file=None,
    )


def patch_attrs(mod, attrs: dict):
    old = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    return old


def restore_attrs(mod, old: dict) -> None:
    for k, v in old.items():
        setattr(mod, k, v)


def fake_launcher_deps():
    def fake_git(repo, *a):
        if a and a[0] == "rev-parse":
            return "bfe11a7e8c6200d67b936192b1fa52320a105326" if Path(repo).name == "InstinctMJ" else "ffdc192d23aea45b60a5193e6dd0dad89f28095"
        return ""

    return {
        "scan_training_procs": lambda: [],
        "gpu_compute_apps": lambda: [],
        "git_cmd": fake_git,
    }


def launcher_priority_trial(module, case: Path, state_payload: dict) -> dict:
    args = launcher_args(case, state_payload)
    evid = case / "evidence"
    write_json(evid / PAUSE_MARKER, {
        "kind": "a831_pause_marker", "reason": "orca_usage_limit", "source": "monitor_a831",
        "notify_event": "evt_quota", "ts": time.time(),
    })
    old_attrs = patch_attrs(module, fake_launcher_deps())
    try:
        errors, info = module.check_preconditions(args)
    finally:
        restore_attrs(module, old_attrs)
    marker_errors = [e for e in errors if "explicit pause marker present" in e]
    state_errors = [e for e in errors if "PROJECT_STATE" in e]
    return {
        "errors": errors,
        "marker_errors": marker_errors,
        "state_errors": state_errors,
        "marker_error_first": bool(errors and "explicit pause marker present" in errors[0]),
        "info_has_pause_marker": isinstance(info.get("pause_marker"), dict),
        "info_pause_marker_reason": (info.get("pause_marker") or {}).get("reason"),
        "ready": len(errors) == 0,
        "ok": bool(errors and errors[0].startswith("explicit pause marker present")
                   and (info.get("pause_marker") or {}).get("reason") == "orca_usage_limit"
                   and (not state_errors or errors[0] in marker_errors)),
    }


def launcher_stop_helper_trial(module, case: Path) -> dict:
    evid = case / "evidence"
    evid.mkdir(parents=True, exist_ok=True)
    marker = {
        "kind": "a831_pause_marker", "reason": "orca_usage_limit", "source": "monitor_a831",
        "notify_event": "evt_quota", "ts": time.time(), "ts_iso": "2026-12-25T00:00:00+0800",
    }
    write_json(evid / PAUSE_MARKER, marker)
    meta = {"pid": 12345, "pgid": 23456}
    meta_path = evid / "launch_meta.json"
    worker_log = evid / "worker.log"
    write_json(meta_path, meta)
    sigs: list[tuple[int, int]] = []
    orig_killpg = module.os.killpg
    module.os.killpg = lambda pgid, sig: sigs.append((int(pgid), int(sig)))
    try:
        helper = getattr(module, "stop_for_pause_marker", None)
        if helper is None:
            return {"ok": False, "error": "stop_for_pause_marker absent in old version"}
        got = helper(evid, meta["pgid"], worker_log, meta, meta_path)
    finally:
        module.os.killpg = orig_killpg
    meta_after = read_json(meta_path)
    log_lines = worker_log.read_text(encoding="utf-8").splitlines() if worker_log.is_file() else []
    tmp_left = sorted(p.name for p in evid.iterdir() if p.name.endswith(".tmp"))
    checks = {
        "returned_marker": isinstance(got, dict) and got.get("reason") == "orca_usage_limit",
        "sigint_to_pgid": sigs == [(23456, int(signal.SIGINT))],
        "log_mentions_marker": any("PAUSE MARKER" in ln and "SIGINT" in ln for ln in log_lines),
        "meta_flag_sent": meta_after.get("pause_marker_stop_sigint_sent") is True,
        "meta_reason": meta_after.get("pause_marker_stop_reason") == "orca_usage_limit",
        "atomic_no_tmp": not tmp_left,
    }
    checks["ok"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return {"ok": checks["ok"], "checks": checks, "sigs": sigs, "meta_after": meta_after, "log_lines": log_lines}


def launcher_static_order_trial(module, path: Path) -> dict:
    src = path.read_text(encoding="utf-8")
    pre_pos = src.find("pause_marker = read_pause_marker(Path(args.evidence_dir)")
    state_pos = src.find('state = json.loads(Path(args.project_state).read_text', pre_pos if pre_pos >= 0 else 0)
    loop_pos = src.find("marker = stop_for_pause_marker(")
    loop_state_pos = src.find("# pause state check", loop_pos if loop_pos >= 0 else 0)
    out = {
        "has_helper": "def stop_for_pause_marker(" in src,
        "has_read": "def read_pause_marker(" in src,
        "preconditions_marker_before_state": bool(0 <= pre_pos < state_pos),
        "loop_marker_before_state_and_budget": bool(0 <= loop_pos < loop_state_pos),
    }
    out["ok"] = all(out.values())
    return out


def verify_patch_apply(work: Path) -> dict:
    apply_root = work / "patch_apply"
    if apply_root.exists():
        shutil.rmtree(apply_root)
    (apply_root / "artifacts/A831/B").mkdir(parents=True)
    patch_tool = shutil.which("patch")
    results = {}
    for name in ("monitor_a831.py", "a831_launch.py"):
        shutil.copyfile(MONITOR_FIX / "original" / name, apply_root / "artifacts/A831/B" / name)
        patch_file = MONITOR_FIX / (name + ".patch")
        with open(patch_file, "rb") as fh:
            r = subprocess.run([patch_tool, "-p1", "-d", str(apply_root)], stdin=fh, capture_output=True, text=True)
        patched_sha = sha256_file(MONITOR_FIX / "patched" / name)
        applied_sha = sha256_file(apply_root / "artifacts/A831/B" / name)
        results[name] = {
            "patch_exit": r.returncode, "patch_stdout": r.stdout[-300:], "patch_stderr": r.stderr[-300:],
            "applied_sha256": applied_sha, "patched_sha256": patched_sha,
            "equals_patched": applied_sha == patched_sha, "patch_tool": patch_tool,
        }
    return {"files": results, "ok": all(v["patch_exit"] == 0 and v["equals_patched"] for v in results.values())}


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    old_mon = load_module("old_monitor_a831", MONITOR_FIX / "original/monitor_a831.py")
    new_mon = load_module("new_monitor_a831", MONITOR_FIX / "patched/monitor_a831.py")
    old_launch = load_module("old_a831_launch", MONITOR_FIX / "original/a831_launch.py")
    new_launch = load_module("new_a831_launch", MONITOR_FIX / "patched/a831_launch.py")
    for mod in (old_launch, new_launch):
        install_launcher_globals(mod)

    scenarios: dict = {}
    old_fail_expected = []

    # 1. normal multi-round loop
    old1 = run_loop_trial(old_mon, WORK / "loop_old")
    new1 = run_loop_trial(new_mon, WORK / "loop_new")
    scenarios["normal_multi_round_exit"] = {"old": old1, "new": new1, "old_fails": not old1["ok"], "new_passes": new1["ok"]}
    old_fail_expected.append(("normal_multi_round_exit", not old1["ok"]))

    # 2. notifications
    for scenario in ("quota_rc0", "network_timeout_then_ok", "network_nonzero", "normal_ok"):
        old = notify_trial(old_mon, WORK / f"notify_old_{scenario}", scenario)
        new = notify_trial(new_mon, WORK / f"notify_new_{scenario}", scenario)
        scenarios[f"notify_{scenario}"] = {"old": old, "new": new, "old_fails": not old["ok"], "new_passes": new["ok"]}
        if scenario != "normal_ok":
            old_fail_expected.append((f"notify_{scenario}", not old["ok"]))

    # 3. state quota marker
    for tag, payload in (
        ("paused_quota", {"status": "PAUSED_QUOTA", "pause_reason": "PAUSED_QUOTA"}),
        ("quota_agent", {"status": "RUNNING", "quota_exhausted_agent": "A"}),
    ):
        old = state_quota_trial(old_mon, WORK / f"state_old_{tag}", payload)
        new = state_quota_trial(new_mon, WORK / f"state_new_{tag}", payload)
        scenarios[f"state_{tag}"] = {"old": old, "new": new, "old_fails": not old["checks"]["ok"], "new_passes": new["checks"]["ok"]}
        old_fail_expected.append((f"state_{tag}", not old["checks"]["ok"]))

    # 4. launcher marker priority / stop helper / static order
    for tag, state in (
        ("running", {"status": "RUNNING", "pause_reason": None}),
        ("pausing", {"status": "PAUSING", "pause_reason": "PAUSED_QUOTA"}),
    ):
        old = launcher_priority_trial(old_launch, WORK / f"launch_prio_old_{tag}", state)
        new = launcher_priority_trial(new_launch, WORK / f"launch_prio_new_{tag}", state)
        scenarios[f"launcher_marker_priority_{tag}"] = {"old": old, "new": new, "old_fails": not old["ok"], "new_passes": new["ok"]}
        old_fail_expected.append((f"launcher_marker_priority_{tag}", not old["ok"]))

    old_stop = launcher_stop_helper_trial(old_launch, WORK / "launch_stop_old")
    new_stop = launcher_stop_helper_trial(new_launch, WORK / "launch_stop_new")
    scenarios["launcher_marker_stop_helper"] = {"old": old_stop, "new": new_stop, "old_fails": not old_stop["ok"], "new_passes": new_stop["ok"]}
    old_fail_expected.append(("launcher_marker_stop_helper", not old_stop["ok"]))

    old_static = launcher_static_order_trial(old_launch, MONITOR_FIX / "original/a831_launch.py")
    new_static = launcher_static_order_trial(new_launch, MONITOR_FIX / "patched/a831_launch.py")
    scenarios["launcher_priority_static"] = {"old": old_static, "new": new_static, "old_fails": not old_static["ok"], "new_passes": new_static["ok"]}
    old_fail_expected.append(("launcher_priority_static", not old_static["ok"]))

    # 5. patch application check + source snapshots unchanged
    patch_check = verify_patch_apply(WORK)
    cur_hashes = {
        "monitor_a831.py": sha256_file(B_DIR / "monitor_a831.py"),
        "a831_launch.py": sha256_file(B_DIR / "a831_launch.py"),
    }
    orig_hashes = {n: sha256_file(MONITOR_FIX / "original" / n) for n in cur_hashes}
    patched_hashes = {n: sha256_file(MONITOR_FIX / "patched" / n) for n in cur_hashes}
    source_unchanged = cur_hashes == orig_hashes

    old_fail_ok = all(flag for _, flag in old_fail_expected)
    new_all_ok = all(
        (sc["new"].get("ok") if "ok" in sc["new"] else sc["new"].get("checks", {}).get("ok", False))
        for sc in scenarios.values()
    )
    results = {
        "kind": "offline_cpu_test_monitor_fix",
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cpu_only": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "real_orca_invoked": False,
        "source_files_modified": False,
        "source_current_sha256": cur_hashes,
        "source_original_snapshot_sha256": orig_hashes,
        "patched_sha256": patched_hashes,
        "source_unchanged_vs_snapshot": source_unchanged,
        "patch_apply": patch_check,
        "quota_stdout_source": real_quota_stdout()[1],
        "scenarios": scenarios,
        "old_failed_as_expected": {k: v for k, v in old_fail_expected},
        "old_fails_new_passes": bool(old_fail_ok and new_all_ok and patch_check["ok"] and source_unchanged),
        "ok": bool(old_fail_ok and new_all_ok and patch_check["ok"] and source_unchanged),
    }
    out = MONITOR_FIX / "offline_results.json"
    write_json(out, results)
    summary = {
        "ok": results["ok"],
        "old_fails_new_passes": results["old_fails_new_passes"],
        "source_unchanged": source_unchanged,
        "patch_apply_ok": patch_check["ok"],
        "scenarios": {k: {"old_fails": v["old_fails"], "new_passes": v["new_passes"]} for k, v in scenarios.items()},
        "output": str(out),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if results["ok"]:
        shutil.rmtree(WORK, ignore_errors=True)
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
