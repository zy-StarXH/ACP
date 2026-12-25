"""CPU unit test for monitor_a831.py log/warmup/budget/pause logic (no real training)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "artifacts/A831/B"))
import monitor_a831 as M  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "pid": 99999999,
        "pgid": 99999999,
        "log_path": str(d / "train.log"),
        "passive_dir": str(d / "passive"),
        "formal_dir": str(d / "formal"),
        "project_state": str(d / "PROJECT_STATE.json"),
        "start_epoch": time.time(),
        "budget_limit_s": 9360.0,
        "prior_gpu_used_s": 0.0,
        "eval_reserve_s": 1200.0,
        "max_iterations": 3000,
        "wm_only_iters": 500,
        "orca_from": "",
        "no_orca": True,
    }
    (d / "PROJECT_STATE.json").write_text(json.dumps({"status": "RUNNING", "pause_reason": None}))
    (d / "meta.json").write_text(json.dumps(meta))
    mon = M.Monitor(d / "meta.json", 1.0)
    res = {"ok": False, "checks": {}}
    # 1. warmup row: policy nan allowed, wm finite required
    mon._handle_line("it 10 | 0.010 h | wm 1.2345 e8 0.5678 bce 0.1234 | pi nan v nan imag_r nan surv nan | ep_len 20.0 term 0.10 eta 0.00/0.00 | 4.00 it/s mem 5.0G")
    res["checks"]["warmup_policy_nan_allowed"] = len(mon.errors) == 0 and mon.last_it == 10
    # 2. non-finite WM triggers error/alert
    mon._handle_line("it 20 | 0.020 h | wm nan e8 0.5 bce 0.1 | pi nan v nan imag_r nan surv nan | ep_len 20.0 term 0.1 eta 0.00/0.00 | 4.00 it/s mem 5.0G")
    res["checks"]["nonfinite_wm_detected"] = any(e["code"] == "nonfinite_wm_log" for e in mon.errors)
    # 3. policy nan after policy start (log_it >= 510) triggers error
    mon._handle_line("it 510 | 1.000 h | wm 0.5 e8 0.4 bce 0.2 | pi nan v 0.1 imag_r 0.1 surv 0.9 | ep_len 20.0 term 0.1 eta 0.00/0.00 | 4.00 it/s mem 5.0G")
    res["checks"]["nonfinite_policy_after_501_detected"] = any(e["code"] == "nonfinite_policy_log" for e in mon.errors)
    # 4. pause state detection (alive monkeypatched False to avoid signals)
    (d / "PROJECT_STATE.json").write_text(json.dumps({"status": "PAUSED_QUOTA", "pause_reason": "PAUSED_QUOTA"}))
    mon.alive = lambda: False
    b = mon._check_budget_and_pause(time.time())
    res["checks"]["pause_state_detected"] = bool(b["paused"] and mon.pause_signaled)
    # 5. budget safe stop (alive True, signal recorded instead of sending)
    (d / "PROJECT_STATE.json").write_text(json.dumps({"status": "RUNNING", "pause_reason": None}))
    mon.pause_signaled = False
    mon.budget_stopped = False
    mon.alive = lambda: True
    signals = []
    mon._signal_group = lambda sig, reason: signals.append((sig, reason)) or True
    mon.start_epoch = time.time() - (mon.train_wall_cap + 5.0)
    b2 = mon._check_budget_and_pause(time.time())
    res["checks"]["budget_safe_stop_sigint"] = bool(mon.budget_stopped and signals and signals[-1][0] == 2)
    # 6. hard limit kill fallback
    mon.budget_stopped = True
    mon.killed = False
    signals.clear()
    mon.start_epoch = time.time() - (mon.hard_limit_wall)
    b3 = mon._check_budget_and_pause(time.time())
    res["checks"]["budget_hard_kill_fallback"] = bool(mon.killed and signals and signals[-1][0] == 9)
    # 7. budget_stop passive handoff is distinct from normal completion (and never escalation)
    passive = d / "passive"
    passive.mkdir(parents=True, exist_ok=True)
    (passive / "budget_stop.json").write_text(json.dumps({
        "event": "budget_stop", "trigger": "before_collect_full_iteration_boundary", "it": 1234,
        "completed_iterations": 1234, "elapsed_s": 8100.5, "margin_s": 60.0,
        "checkpoint_saved": True, "checkpoint_reused_existing_valid_pair": False,
        "checkpoint_it": 1234, "checkpoint_model": str(d / "model_1234.pt"), "checkpoint_sidecar": str(d / "acp_state_1234.pt"),
    }))
    (passive / "passive_final.json").write_text(json.dumps({
        "status": "budget_stop", "exit_kind": "budget_stop", "error": None, "final_it": 1234,
        "checkpoint_it": 1234, "checkpoint_model": str(d / "model_1234.pt"), "checkpoint_sidecar": str(d / "acp_state_1234.pt"),
        "counts": {"collect_steps": 1234 * 5}, "process_wall_s": 8101.2,
    }))
    mon.passive_dir = passive
    pstate = mon._check_passive()
    logs = [json.loads(ln) for ln in (d / "notify_log.jsonl").read_text().splitlines() if ln.strip()]
    b_events = [x for x in logs if x.get("event") in ("budget_stop_saved", "training_budget_stop")]
    res["checks"]["budget_stop_handoff_distinct"] = bool(
        pstate.get("budget_stop") and pstate.get("final_status") == "budget_stop"
        and {x["event"] for x in b_events} == {"budget_stop_saved", "training_budget_stop"}
        and all(x["kind"] == "handoff" for x in b_events)
    )
    res["checks"]["monitor_json_serializable"] = bool(json.dumps(M.clean_json({"a": float("nan"), "b": 1.5}), allow_nan=False))
    res["ok"] = all(res["checks"].values())
    out = d / "monitor_selftest.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({"ok": res["ok"], "checks": res["checks"], "out": str(out)}, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
