#!/usr/bin/env python3
"""B serial evaluation orchestrator for A831 (CPU supervisor over E's entry).

Hard rules:
  * one evaluation sequence only (flock, ledger, no overwrite, E's own skip guard)
  * extra total wall budget 2021 s including failures; exit reserve 60 s;
    dynamic per-node timeout reserves time for remaining mandatory nodes and exit
  * mandatory order: A831_1000, A831_2000, A831_3000; then H0_3000; H0_30000
    only when ample budget remains after observed H0_3000 duration
  * check PROJECT_STATE and latest Orca output before every node; any explicit
    quota/usage-limit warning in this round stops before the next node
  * never modifies reviewed files, PROJECT_STATE or Git; only writes under
    artifacts/A831/B/eval/
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/gpufree-data/ACP")
OUTROOT = ROOT / "artifacts/A831/B/eval"
LOGDIR = OUTROOT / "logs"
E_SCRIPT = ROOT / "artifacts/A831/E/run_a831_eval.py"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"
META = ROOT / "artifacts/A831/B/run/launch_meta.json"

HARD_LIMIT_S = 2021.0
EXIT_RESERVE_S = 60.0
MIN_TIMEOUT_S = 90.0
FIRST_NODE_CAP_S = 650.0
NODE_CAP_S = 650.0
OPTIONAL_NODE_CAP_S = 600.0
DEFAULT_EST_S = 300.0
OPTIONAL_MIN_S = 200.0
H0_30000_MIN_S = 260.0
MANDATORY = ["A831_1000", "A831_2000", "A831_3000"]
OPTIONAL = ["H0_3000", "H0_30000"]
ORDER = MANDATORY + OPTIONAL
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
QUOTA_RE = re.compile(r"(stopped at its usage limit|Orca continues it at|Queued\.\s*run:\S+\s+stopped)", re.I)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def load_json(path: Path):
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{now_iso()}] {line}\n")


def state_gate():
    st = load_json(PROJECT_STATE)
    if not isinstance(st, dict):
        return False, "PROJECT_STATE missing/unreadable", {}
    status = str(st.get("status", ""))
    pause = str(st.get("pause_reason", "") or "")
    quota_agent = st.get("quota_exhausted_agent")
    lim = st.get("a831_gpu_limit_s", 9360)
    used = st.get("a831_gpu_used_s", 0)
    ok = True
    reasons = []
    if status != "RUNNING":
        ok = False
        reasons.append(f"status={status!r}")
    if status.upper() in PAUSE_STATES or pause.upper() in PAUSE_STATES:
        ok = False
        reasons.append(f"pause status={status!r} reason={pause!r}")
    if pause:
        # non-empty pause reason is only allowed if it is explicitly empty-like
        if pause.upper() in PAUSE_STATES or pause.lower() not in ("none", "null"):
            ok = False
            reasons.append(f"pause_reason={pause!r}")
    if quota_agent not in (None, "", "None", False):
        ok = False
        reasons.append(f"quota_exhausted_agent={quota_agent!r}")
    try:
        if float(used) >= float(lim):
            ok = False
            reasons.append(f"gpu_used {used} >= limit {lim}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        reasons.append(f"budget parse: {exc}")
    return ok, "; ".join(reasons) or "ok", {
        "status": status, "pause_reason": pause, "quota_exhausted_agent": quota_agent,
        "a831_gpu_limit_s": lim, "a831_gpu_used_s": used,
    }


def clean_env():
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE", "A831_")) or k in ("P1CAPTURE", "A831_FORCE_HOOK"):
            continue
        if k == "CUDA_VISIBLE_DEVICES":
            continue
        env[k] = v
    env["HOME"] = str(ROOT / "tmp/home")
    env["PYTHONHASHSEED"] = "42"
    env["WANDB_MODE"] = "disabled"
    return env


def gpu_query() -> dict:
    try:
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip().splitlines()
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip().splitlines()
        return {"ok": True, "compute_apps": [a.strip() for a in apps if a.strip()], "gpu": [g.strip() for g in gpu if g.strip()]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def check_orca_and_files(terminal: str, start_handoff: Path, check_log: Path) -> tuple[bool, str, str]:
    """Return (ok, reason, output). Quota signature means do NOT start next node."""
    out = ""
    if terminal:
        try:
            r = subprocess.run(
                ["orca", "orchestration", "check", "--terminal", terminal],
                capture_output=True, text=True, timeout=20,
            )
            out = (r.stdout or "") + (r.stderr or "")
            with open(check_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": now_iso(), "rc": r.returncode, "output": out[:4000]}) + "\n")
        except Exception as exc:  # noqa: BLE001
            out = f"check_error: {type(exc).__name__}: {exc}"
    sh = load_json(start_handoff)
    sh_text = ""
    if isinstance(sh, dict):
        sh_text = f"{sh.get('stdout','')}\n{sh.get('stderr','')}"
    for label, text in (("orca_check", out), ("start_handoff", sh_text)):
        if text and QUOTA_RE.search(text):
            return False, f"explicit_quota_warning_in_{label}", out[-2000:] + "\n" + sh_text[-1000:]
    return True, "ok", out


def run_e_node(node: str, timeout_s: float):
    outdir = OUTROOT / node
    log = LOGDIR / f"{node}.orchestrator.log"
    cmd = [sys.executable, "-u", str(E_SCRIPT), "--node", node, "--time-limit-s", f"{timeout_s:.3f}"]
    t0 = time.time()
    append_log(LOGDIR / "orchestrator.log", f"LAUNCH node={node} timeout_s={timeout_s:.1f} cmd={' '.join(cmd)} outdir={outdir}")
    with open(log, "ab") as fh:
        fh.write(f"\n===== [{now_iso()}] orchestrator launch {cmd} =====\n".encode())
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=clean_env(), stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        outer_deadline = t0 + timeout_s + 45.0
        outer_killed = False
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if time.time() >= outer_deadline:
                outer_killed = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    pass
                time.sleep(2)
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                try:
                    rc = proc.wait(timeout=5)
                except Exception:
                    rc = -999
                break
            time.sleep(0.2)
    wall_actual = time.time() - t0
    sup = load_json(outdir / "supervisor.json") or {}
    rm = load_json(outdir / "run_meta.json") or {}
    val = load_json(outdir / "output_validation.json") or {}
    ok = bool(rc == 0 and val.get("ok") is True and sup.get("status") == "returned" and not sup.get("timed_out"))
    status = "completed" if ok else (
        "timeout" if sup.get("timed_out") or rc == 124 else "error"
    )
    rec = {
        "node": node, "outdir": str(outdir), "timeout_s": float(timeout_s),
        "e_exitcode": rc, "outer_killed": outer_killed,
        "wall_actual_s": wall_actual,
        "supervisor_wall_s": sup.get("wall_s"),
        "supervisor_status": sup.get("status"),
        "supervisor_timed_out": sup.get("timed_out"),
        "supervisor_paused": sup.get("paused_detected"),
        "validation_ok": val.get("ok"),
        "validation_errors": val.get("errors", [])[:10],
        "run_status": rm.get("status"), "run_wall_s": rm.get("wall_s"),
        "raw_eval": str(outdir / "robust_eval.json"),
        "capture_npz": str(outdir / "capture.npz"),
    }
    append_log(LOGDIR / "orchestrator.log",
               f"END node={node} status={status} rc={rc} wall_actual={wall_actual:.2f}s sup_wall={rec['supervisor_wall_s']} val_ok={rec['validation_ok']} err={rec['validation_errors']}")
    return status, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terminal", default=os.environ.get("A831_ORCA_TERMINAL", "term_babfabcf-df4b-4e8c-90e6-642cc9748c75"))
    ap.add_argument("--go-file", default=str(OUTROOT / "start_go.flag"))
    ap.add_argument("--start-handoff", default=str(OUTROOT / "start_handoff.json"))
    ap.add_argument("--hard-limit-s", type=float, default=HARD_LIMIT_S)
    ap.add_argument("--exit-reserve-s", type=float, default=EXIT_RESERVE_S)
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()
    OUTROOT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    lock_path = OUTROOT / ".b_eval_sequence.lock"
    lock_f = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[SEQ] REFUSE duplicate: sequence lock held", flush=True)
        return 2
    lock_f.seek(0); lock_f.truncate(); lock_f.write(f"{os.getpid()} {now_iso()}\n"); lock_f.flush()
    (OUTROOT / "sequence.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")

    eval_start = time.time()
    st0 = load_json(PROJECT_STATE) or {}
    prior_used = float(st0.get("a831_gpu_used_s", 0.0) or 0.0)
    limit = float(st0.get("a831_gpu_limit_s", 9360.0) or 9360.0)
    hard = min(float(args.hard_limit_s), max(0.0, limit - prior_used))
    ledger = {
        "role": "B", "experiment": "A831_S1_HeightMap_Seed42", "task": "serial native robust eval (8 envs/8 episodes, seed42, phase0, clip831 only)",
        "pid": os.getpid(), "eval_start_epoch": eval_start, "eval_start_iso": now_iso(),
        "hard_limit_s": float(args.hard_limit_s), "effective_hard_limit_s": hard,
        "exit_reserve_s": float(args.exit_reserve_s),
        "prior_gpu_used_s": prior_used, "gpu_limit_s": limit,
        "max_cumulative_wall_s": limit,
        "status": "preparing", "attempts": [], "skipped": [],
        "gpu_before": gpu_query(),
        "note": "wall from eval_start includes all node processes/failures/overhead; reviewed files/PROJECT_STATE/Git are not modified",
    }
    ledger_path = OUTROOT / "eval_sequence_ledger.json"

    def save_ledger():
        ledger["updated_iso"] = now_iso()
        ledger["elapsed_s"] = time.time() - eval_start
        ledger["cumulative_gpu_wall_s"] = prior_used + ledger["elapsed_s"]
        ledger["within_hard_limit"] = ledger["elapsed_s"] <= float(args.hard_limit_s) + 0.001 and ledger["cumulative_gpu_wall_s"] <= limit + 0.001
        atomic_json(ledger_path, ledger)

    save_ledger()
    # preflight plan (read-only)
    if not args.skip_preflight:
        try:
            r = subprocess.run([sys.executable, str(E_SCRIPT), "--plan", "--nodes", "all", "--json"],
                               cwd=str(ROOT), env=clean_env(), capture_output=True, text=True, timeout=120)
            plan = None
            try:
                plan = json.loads(r.stdout)
            except Exception:
                plan = None
            atomic_json(OUTROOT / "preflight_plan.json", {
                "rc": r.returncode, "plan": plan, "stderr_tail": (r.stderr or "")[-1000:],
                "saved_iso": now_iso(),
            })
            if r.returncode != 0 or not plan or not plan.get("ok"):
                ledger["status"] = "preflight_failed"
                ledger["error"] = f"plan rc={r.returncode} ok={None if not plan else plan.get('ok')}"
                save_ledger(); return 3
            notready = [n["node"] for n in plan.get("nodes", []) if not n.get("ready")]
            if notready:
                ledger["status"] = "preflight_failed"; ledger["error"] = f"nodes not ready: {notready}"
                save_ledger(); return 3
            ledger["preflight_ok"] = True
        except Exception as exc:  # noqa: BLE001
            ledger["status"] = "preflight_failed"; ledger["error"] = f"{type(exc).__name__}: {exc}"
            save_ledger(); return 3
    # initial state gate
    ok, why, stinfo = state_gate()
    ledger["state_gate_initial"] = {"ok": ok, "reason": why, **stinfo}
    if not ok:
        ledger["status"] = "paused_state"; ledger["error"] = why
        save_ledger()
        append_log(LOGDIR / "orchestrator.log", f"PAUSE before start: {why}")
        return 4

    # wait for go gate after start handoff result (allows quota check before node1)
    go = Path(args.go_file)
    if go.exists():
        go.unlink()
    if (OUTROOT / "orca_pause.flag").exists():
        (OUTROOT / "orca_pause.flag").unlink()
    ledger["status"] = "waiting_start_handoff"
    save_ledger()
    append_log(LOGDIR / "orchestrator.log", f"WAIT start handoff gate {go}")
    wait_deadline = time.time() + 120.0
    while not go.exists():
        if (OUTROOT / "orca_pause.flag").exists():
            ledger["status"] = "paused_quota"; ledger["error"] = "orca_pause.flag present before start"
            save_ledger(); append_log(LOGDIR / "orchestrator.log", "PAUSE quota flag before node1")
            return 5
        if time.time() >= wait_deadline:
            ledger["status"] = "start_gate_timeout"; ledger["error"] = "start go flag not created in 120s"
            save_ledger(); return 5
        time.sleep(0.3)

    ledger["status"] = "running"
    save_ledger()
    ok_durations = []
    optional_durations = []
    mandatory_failed = []
    if META.is_file():
        ledger["launch_meta_ref"] = str(META)

    for node in ORDER:
        if time.time() - eval_start >= float(args.hard_limit_s) - float(args.exit_reserve_s):
            ledger["skipped"].append({"node": node, "reason": "hard budget/exit reserve reached", "elapsed_s": time.time() - eval_start})
            save_ledger(); break
        # before-node gates: PROJECT_STATE, latest Orca message/start handoff warning, pause flag
        if (OUTROOT / "orca_pause.flag").exists():
            ledger["status"] = "paused_quota"; ledger["error"] = f"orca pause flag before {node}"
            save_ledger(); append_log(LOGDIR / "orchestrator.log", f"PAUSE quota flag before {node}")
            break
        ok_g, why_g, stinfo = state_gate()
        ledger["state_gate_before_" + node] = {"ok": ok_g, "reason": why_g, "elapsed_s": time.time() - eval_start, **stinfo}
        if not ok_g:
            ledger["status"] = "paused_state"; ledger["error"] = f"before {node}: {why_g}"
            save_ledger(); append_log(LOGDIR / "orchestrator.log", f"PAUSE state before {node}: {why_g}")
            break
        ok_o, why_o, out_o = check_orca_and_files(args.terminal, Path(args.start_handoff), OUTROOT / "orca_checks.jsonl")
        ledger["orca_check_before_" + node] = {"ok": ok_o, "reason": why_o, "tail": out_o[-600:]}
        if not ok_o:
            ledger["status"] = "paused_quota"; ledger["error"] = f"before {node}: {why_o}"
            save_ledger(); append_log(LOGDIR / "orchestrator.log", f"PAUSE quota/orca before {node}: {why_o}")
            break
        time_left = float(args.hard_limit_s) - (time.time() - eval_start)
        mandatory_after = 0
        if node in MANDATORY:
            pos = MANDATORY.index(node)
            mandatory_after = len(MANDATORY) - pos - 1
        est = DEFAULT_EST_S
        if ok_durations:
            est = max(180.0, min(450.0, max(ok_durations)))
        reserve_after = mandatory_after * est if node in MANDATORY else 0.0
        timeout = None
        skip_reason = None
        if node in MANDATORY:
            avail = time_left - float(args.exit_reserve_s) - reserve_after
            if avail < MIN_TIMEOUT_S:
                skip_reason = f"insufficient avail={avail:.1f}s < {MIN_TIMEOUT_S}s"
            else:
                timeout = min(FIRST_NODE_CAP_S, avail)
        elif node == "H0_3000":
            avail = time_left - float(args.exit_reserve_s)
            if avail < OPTIONAL_MIN_S:
                skip_reason = f"optional H0_3000 budget insufficient avail={avail:.1f}s < {OPTIONAL_MIN_S}s"
            else:
                timeout = min(OPTIONAL_NODE_CAP_S, avail)
        elif node == "H0_30000":
            avail = time_left - float(args.exit_reserve_s)
            last_opt = optional_durations[-1] if optional_durations else (ok_durations[-1] if ok_durations else 260.0)
            need = max(H0_30000_MIN_S, min(450.0, 1.15 * float(last_opt)))
            if avail < need:
                skip_reason = f"not ample for H0_30000: avail={avail:.1f}s < need={need:.1f}s (last_opt={last_opt:.1f}s)"
            else:
                timeout = min(OPTIONAL_NODE_CAP_S, avail)
        if timeout is None:
            ledger["skipped"].append({"node": node, "reason": skip_reason, "time_left_s": time_left,
                                      "est_required_s": est, "reserve_after_s": reserve_after})
            append_log(LOGDIR / "orchestrator.log", f"SKIP node={node} {skip_reason}")
            save_ledger()
            if node in OPTIONAL:
                continue
            if node in MANDATORY:
                mandatory_failed.append({"node": node, "reason": skip_reason})
            continue
        # plan entry and run
        plan_rec = {"node": node, "time_left_s": time_left, "est_required_s": est,
                    "reserve_after_s": reserve_after, "timeout_s": timeout}
        ledger["attempts"].append({"node": node, "state": "launching", **plan_rec})
        save_ledger()
        status, rec = run_e_node(node, timeout)
        rec["state"] = status
        rec.update(plan_rec)
        ledger["attempts"][-1] = rec
        if status == "completed":
            dur = float(rec["wall_actual_s"])
            ok_durations.append(dur)
            if node in OPTIONAL:
                optional_durations.append(dur)
        else:
            if node in MANDATORY:
                mandatory_failed.append(rec)
        save_ledger()
        # after node check state/Orca before next (recorded; actual gate next loop)
        if status != "completed":
            ledger.setdefault("abnormal_nodes", []).append({"node": node, "status": status, "rec": rec})
            save_ledger()

    ledger["gpu_after"] = gpu_query()
    ledger["elapsed_s"] = time.time() - eval_start
    ledger["cumulative_gpu_wall_s"] = prior_used + ledger["elapsed_s"]
    ledger["within_hard_limit"] = ledger["elapsed_s"] <= float(args.hard_limit_s) + 0.001 and ledger["cumulative_gpu_wall_s"] <= limit + 0.001
    mandatory_ok = {n: any(a.get("node") == n and a.get("state") == "completed" for a in ledger["attempts"]) for n in MANDATORY}
    ledger["mandatory_ok"] = mandatory_ok
    if ledger["status"] in ("paused_state", "paused_quota"):
        pass
    elif all(mandatory_ok.values()):
        ledger["status"] = "completed" if not mandatory_failed else "completed_with_errors"
    else:
        ledger["status"] = "completed_with_mandatory_failures" if not (ledger["status"] == "paused_state" or ledger["status"] == "paused_quota") else ledger["status"]
    save_ledger()
    atomic_json(OUTROOT / "sequence_summary.json", {
        "status": ledger["status"], "started": ledger["eval_start_iso"], "ended": now_iso(),
        "elapsed_s": ledger["elapsed_s"], "hard_limit_s": ledger["hard_limit_s"],
        "exit_reserve_s": ledger["exit_reserve_s"], "prior_gpu_used_s": prior_used,
        "cumulative_gpu_wall_s": ledger["cumulative_gpu_wall_s"], "within_hard_limit": ledger["within_hard_limit"],
        "mandatory_ok": mandatory_ok, "attempts": ledger["attempts"], "skipped": ledger["skipped"],
        "error": ledger.get("error"), "gpu_after": ledger.get("gpu_after"),
    })
    append_log(LOGDIR / "orchestrator.log",
               f"FINISH status={ledger['status']} elapsed={ledger['elapsed_s']:.2f}s within_hard={ledger['within_hard_limit']} mandatory_ok={mandatory_ok}")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    lock_f.close()
    if ledger["status"] in ("paused_state", "paused_quota"):
        return 5 if ledger["status"] == "paused_quota" else 4
    return 0 if all(mandatory_ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
