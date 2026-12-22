#!/usr/bin/env python3
"""Detached read-only notifier for the Phase 1 robust evaluation queue.

Watches the running serial queue and its per-step raw/capture outputs under
artifacts/phase1/eval_queue/. Sends Orca handoff wake-ups to the coordinator
(one per event, deduplicated in notify/state.json) for:
  * first group 01_fixed_1000 completion, including full capture audit:
    manifest complete/errors, episodes, per-clip counts/rates vs upstream raw
    JSON, bounded trajectories (traj/*.npz) for fixed 1000/15000/30000;
  * anomalies (step failure/validation failure/capture errors, queue abnormal
    exit, pause flag, low disk, progress stall, queue liveness);
  * final queue exit (all 8 completed or failed).

It only reads queue files/logs/processes and writes its own state/log/lock
under artifacts/phase1/eval_queue/notify/. It never modifies results, queue
state, scripts, upstream, PROJECT_STATE.json or Git.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
QUEUE_DIR = ROOT / "artifacts/phase1/eval_queue"
RESULTS = QUEUE_DIR / "results"
NOTIFY_DIR = QUEUE_DIR / "notify"
EVAL_DIR = ROOT / "artifacts/phase1/eval"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"
TRAJ_ITERS = {1000, 15000, 30000}
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
EXPECTED_UPSTREAM_SHA = "9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e"

STEPS = [
    ("01_fixed_1000", "fixed", 1000),
    ("02_fixed_5000", "fixed", 5000),
    ("03_fixed_10000", "fixed", 10000),
    ("04_fixed_15000", "fixed", 15000),
    ("05_fixed_20000", "fixed", 20000),
    ("06_fixed_25000", "fixed", 25000),
    ("07_fixed_30000", "fixed", 30000),
    ("08_full_30000", "full", 30000),
]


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
    if isinstance(obj, np.generic):
        return clean(obj.item())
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
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def pid_alive(pid: int) -> bool:
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        rp = st.rfind(")")
        return st[rp + 2 :].split()[0] != "Z"
    except Exception:
        return False


class Notifier:
    def __init__(self, args):
        self.interval = float(args.interval)
        self.from_handle = args.from_handle or os.environ.get("ORCA_TERMINAL_HANDLE") or "term_617a9f08-7a42-402c-8164-07523abcc181"
        self.orca_bin = args.orca_bin or (os.environ.get("ORCA_CLI_BIN_DIR", "/root/.orca/cli/bin") + "/orca")
        self.queue_pid = int(args.queue_pid) if args.queue_pid else int((QUEUE_DIR / "queue_run.pid").read_text().strip())
        self.state_path = NOTIFY_DIR / "state.json"
        self.log_jsonl = NOTIFY_DIR / "log.jsonl"
        self.lock_path = NOTIFY_DIR / "lock"
        self.pid_path = NOTIFY_DIR / "pid"
        NOTIFY_DIR.mkdir(parents=True, exist_ok=True)
        self.state = load_json(self.state_path) or {}
        self.state.setdefault("created_ts", now_iso())
        self.state.setdefault("sent_events", {})
        self.state.setdefault("failed_attempts", {})
        self.state.setdefault("polls", 0)
        self.state.setdefault("processed_steps", {})
        self.state.setdefault("active_anomalies", {})
        self.state.setdefault("first_group_done", False)
        self.state.setdefault("queue_dead_since", None)
        self.state.setdefault("last_progress_ts", time.time())
        self.state.setdefault("last_progress_signature", None)
        self.state.setdefault("startup_handoff_receipt", None)
        self.supp_dir = QUEUE_DIR / "supplemental" / "01_fixed_1000"
        self.supplement = load_json(self.supp_dir / "supplemental_validation.json")
        self.supp_ok = bool(isinstance(self.supplement, dict) and self.supplement.get("ok") is True)
        self.manifests = self._load_manifests()
        self.stopped = False
        # A-authorized supplemental verification of preserved attempt1 first group:
        # mark step 01 complete so a continuation queue (steps 02-08) can finalize.
        if self.supp_ok and "01_fixed_1000" not in self.state["processed_steps"]:
            fg = self.supplement.get("first_group") or {}
            self.state["processed_steps"]["01_fixed_1000"] = {
                "status": "completed",
                "validation_ok": None,
                "supplemental_validation_ok": True,
                "capture_ok": bool(fg.get("capture_audit_ok")),
                "duration_s": None,
                "exitcode": 0,
                "capture_episodes_count": fg.get("episodes_captured"),
                "capture_clips_checked": fg.get("clips"),
                "capture_trajectories": fg.get("trajectories"),
                "errors": [],
                "note": "Attempt1 first-group raw result preserved; original validation.json ok=false for overwritten cache file retained; supplemental independent verification ok=true (A-authorized).",
            }
            self.state["first_group_done"] = True
            self.state["first_group_ok"] = True
            self.state["first_group_supplemental"] = True
            self.save()

    def _load_manifests(self):
        fixed = json.loads((EVAL_DIR / "fixed_seed42.json").read_text())
        pair = json.loads((EVAL_DIR / "pairings_863.json").read_text())
        return {
            "fixed": fixed,
            "pairings": pair,
            "pair_by_name": {r["motion_name"]: r for r in pair["clips"]},
            "fixed_names": [r["motion_name"] for r in fixed["clips"]],
        }

    def save(self):
        self.state["updated_ts"] = now_iso()
        atomic_json(self.state_path, self.state)

    def log(self, kind: str, **fields):
        rec = {"ts": time.time(), "ts_iso": now_iso(), "kind": kind, **fields}
        try:
            with open(self.log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(clean(rec), ensure_ascii=False, allow_nan=False) + "\n")
        except Exception:
            pass
        if kind in ("send_ok", "send_fail", "start", "stop", "error", "anomaly", "first_group", "final"):
            print(f"[EVAL-NOTIFY] {kind}: {json.dumps(clean(fields), ensure_ascii=False)[:400]}", flush=True)

    def send_orca(self, key: str, msg_type: str, subject: str, body: str) -> bool:
        if key in self.state["sent_events"]:
            return False
        fail = self.state["failed_attempts"].get(key)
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
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120, check=False)
            rc, out, err = r.returncode, r.stdout.strip(), r.stderr.strip()
        except Exception as exc:  # noqa: BLE001
            rc, out, err = -1, "", f"{type(exc).__name__}: {exc}"
        ok = rc == 0 and not out.startswith("error:") and not err.startswith("error:")
        rec = {
            "ts": now_iso(), "key": key, "type": msg_type, "subject": subject, "body": body,
            "returncode": rc, "stdout": out[:2000], "stderr": err[:2000], "delivered": ok,
        }
        if ok:
            self.state["sent_events"][key] = rec
            self.state["failed_attempts"].pop(key, None)
            self.log("send_ok", key=key, type=msg_type, subject=subject, receipt=out[:300])
            self.save()
            return True
        n = int((fail or {}).get("count", 0)) + 1
        self.state["failed_attempts"][key] = {"count": n, "last_ts": time.time(), "returncode": rc, "stderr": err[:500]}
        self.log("send_fail", key=key, type=msg_type, rc=rc, out=out[:500], err=err[:500])
        self.save()
        return False

    def _step_paths(self, sid: str, cohort: str):
        out = RESULTS / sid
        raw = out / f"robust_{cohort}_seed42.json"
        return {
            "out_dir": out, "raw": raw, "seed": out / (raw.name + ".seed.json"),
            "bycat": out / (raw.name + ".by_category.json"), "eval_log": out / "eval.log",
            "step_json": out / "step.json", "validation": out / "validation.json",
            "progress": out / "progress.json", "capture": Path(str(raw) + ".capture"),
        }

    def _read_state_file(self):
        try:
            d = json.loads(PROJECT_STATE.read_text(encoding="utf-8"))
            return str(d.get("status", "")), d.get("pause_reason"), d
        except Exception:
            return None, None, {}

    def _queue_state(self):
        return load_json(QUEUE_DIR / "queue_state.json") or {}

    # ------------------------------------------------------------------ capture audit
    def _audit_capture(self, step_id: str, cohort: str, iteration: int) -> dict:
        paths = self._step_paths(step_id, cohort)
        raw_path = paths["raw"]
        cap_dir = paths["capture"]
        errors: list[str] = []
        warnings: list[str] = []
        report = {"step_id": step_id, "cohort": cohort, "iteration": iteration, "capture_dir": str(cap_dir)}
        raw = load_json(raw_path)
        if not isinstance(raw, dict):
            return {"ok": False, "errors": [f"missing/unreadable upstream raw JSON {raw_path}"], "warnings": []}
        manifest = load_json(cap_dir / "manifest.json")
        episodes_doc = load_json(cap_dir / "episodes.json")
        if not isinstance(manifest, dict) or not isinstance(episodes_doc, dict):
            return {"ok": False, "errors": [f"missing/unreadable capture manifest.json or episodes.json in {cap_dir}"], "warnings": []}
        expected_n = len(raw.get("clips", [])) * 8
        expected_traj = cohort == "fixed" and iteration in TRAJ_ITERS
        if manifest.get("complete") is not True:
            errors.append(f"manifest.complete={manifest.get('complete')!r} != True")
        m_errors = manifest.get("errors")
        if not isinstance(m_errors, list) or len(m_errors) != 0:
            errors.append(f"manifest.errors non-empty/invalid: {m_errors!r}"[:300])
        for k, exp in (("cohort", cohort), ("iteration", iteration), ("checkpoint", str(raw.get("checkpoint"))), ("out", str(raw_path))):
            if manifest.get(k) != exp:
                errors.append(f"manifest.{k}={manifest.get(k)!r} != {exp!r}")
        if manifest.get("n_episodes") != expected_n:
            errors.append(f"manifest.n_episodes={manifest.get('n_episodes')!r} != {expected_n}")
        if manifest.get("traj_requested") is not True:
            errors.append(f"manifest.traj_requested={manifest.get('traj_requested')!r} != True (P1CAPTURE_TRAJ=1 expected)")
        if manifest.get("traj_enabled") is not expected_traj:
            errors.append(f"manifest.traj_enabled={manifest.get('traj_enabled')!r} != {expected_traj} for cohort={cohort} it={iteration}")
        if manifest.get("nq") != 30:
            errors.append(f"manifest.nq={manifest.get('nq')!r} != 30")
        if len(manifest.get("joint_names") or []) != 23:
            warnings.append(f"manifest.joint_names count={len(manifest.get('joint_names') or [])}")
        if episodes_doc.get("complete") is not True or episodes_doc.get("errors"):
            errors.append("episodes.json complete!=True or errors non-empty")
        patch_check = load_json(cap_dir / "patch_check.json")
        if not isinstance(patch_check, dict) or patch_check.get("strip_equals_original") is not True:
            errors.append("capture patch_check missing/strip_equals_original!=True")
        elif patch_check.get("upstream_sha256") != EXPECTED_UPSTREAM_SHA:
            errors.append("capture patch_check upstream_sha256 mismatch")

        eps = episodes_doc.get("episodes")
        raw_rows = raw.get("clips") or []
        row_by_name = {r.get("clip"): r for r in raw_rows if isinstance(r, dict)}
        if not isinstance(eps, list):
            errors.append("episodes.json episodes not list")
            eps = []
        if len(eps) != expected_n:
            errors.append(f"episodes count {len(eps)} != expected {expected_n}")
        by_clip: dict[str, list[dict]] = defaultdict(list)
        nonfinite_fields = []
        for idx, e in enumerate(eps):
            if not isinstance(e, dict):
                errors.append(f"episode[{idx}] not dict")
                continue
            clip = e.get("clip")
            by_clip[clip].append(e)
            if clip not in row_by_name:
                errors.append(f"episode[{idx}] clip {clip!r} not in upstream raw clips")
            if not isinstance(e.get("steps"), int) or not (1 <= e.get("steps") <= 2500):
                errors.append(f"{clip} ep{e.get('episode')}: steps={e.get('steps')!r} invalid")
            if e.get("episode") != e.get("env_id", -1) % 8:
                errors.append(f"{clip}: episode/env_id mismatch")
            if e.get("outcome") not in ("survive", "early_terminated", "unfinished"):
                errors.append(f"{clip} ep{e.get('episode')}: bad outcome {e.get('outcome')!r}")
            if e.get("iteration") != iteration or e.get("cohort") != cohort:
                errors.append(f"{clip} ep{e.get('episode')}: iteration/cohort mismatch")
            if not isinstance(e.get("reasons"), list):
                errors.append(f"{clip} ep{e.get('episode')}: reasons not list")
            for b in ("survive", "failed", "success", "strict_success"):
                if not isinstance(e.get(b), bool):
                    errors.append(f"{clip} ep{e.get('episode')}: {b} not bool")
            if e.get("success") and not e.get("survive"):
                errors.append(f"{clip} ep{e.get('episode')}: success without survive")
            if e.get("strict_success") and not e.get("success"):
                errors.append(f"{clip} ep{e.get('episode')}: strict_success without success")
            if e.get("outcome") == "unfinished" and (e.get("survive") or e.get("success") or e.get("strict_success")):
                errors.append(f"{clip} ep{e.get('episode')}: unfinished flagged success/survive")
            for k in ("final_xy", "max_xy", "maxdev"):
                v = e.get(k)
                if e.get("outcome") == "unfinished" and k == "maxdev" and v is None:
                    continue
                if v is not None and not is_num(v):
                    nonfinite_fields.append({"clip": clip, "episode": e.get("episode"), "field": k, "value": str(v)})
                elif e.get("outcome") != "unfinished" and v is None:
                    errors.append(f"{clip} ep{e.get('episode')}: finished with {k}=None")
        if nonfinite_fields:
            errors.append(f"capture nonfinite numeric fields: {nonfinite_fields[:5]}")
        clip_counts = []
        for name in row_by_name:
            recs = by_clip.get(name, [])
            r = row_by_name[name]
            if len(recs) != 8:
                errors.append(f"{name}: capture episodes {len(recs)} != 8")
                continue
            if sorted(x.get("episode") for x in recs) != list(range(8)):
                errors.append(f"{name}: episode ids not 0..7")
            if len({x.get("env_id") for x in recs}) != 8:
                errors.append(f"{name}: env_id duplicate")
            unfinished = sum(1 for x in recs if x.get("outcome") == "unfinished")
            if unfinished != r.get("unfinished"):
                errors.append(f"{name}: unfinished {unfinished} != raw {r.get('unfinished')}")
            for key, count_key in (("survive", "survive"), ("success", "success"), ("strict_success", "strict_success")):
                c = sum(1 for x in recs if x.get(key))
                rate = c / 8.0
                if not is_num(r.get(count_key)) or abs(rate - float(r[count_key])) > 1e-9:
                    errors.append(f"{name}: {key} rate {rate} != raw {r.get(count_key)}")
            clip_counts.append({"clip": name, "episodes": len(recs), "unfinished": unfinished,
                                "survive": sum(bool(x.get("survive")) for x in recs) / 8.0,
                                "success": sum(bool(x.get("success")) for x in recs) / 8.0,
                                "strict_success": sum(bool(x.get("strict_success")) for x in recs) / 8.0})
        extra_clips = sorted(set(by_clip) - set(row_by_name))
        if extra_clips:
            errors.append(f"capture clips not in raw: {extra_clips[:5]}")
        report.update({
            "manifest": {k: manifest.get(k) for k in ("complete", "errors", "cohort", "iteration", "n_episodes", "traj_requested", "traj_enabled", "nq", "written_at")},
            "episodes_count": len(eps),
            "expected_episodes": expected_n,
            "clips_checked": len(clip_counts),
            "per_clip_counts_all_matched": not any("rate" in e or "unfinished" in e or "episodes" in e or "clip" in e for e in errors),
            "per_clip_counts_sample": clip_counts[:3],
            "patch_check": patch_check if isinstance(patch_check, dict) else None,
        })
        # trajectory audit (only for fixed 1000/15000/30000)
        if expected_traj:
            traj_dir = cap_dir / "traj"
            raw_pair_ids = []
            for name in row_by_name:
                raw_pair_ids.append(int(self.manifests["pair_by_name"][name]["motion_id"]))
            expected_files = {f"{mid:04d}.npz" for mid in raw_pair_ids}
            if not traj_dir.is_dir():
                errors.append(f"traj directory missing: {traj_dir}")
            else:
                got_files = {p.name for p in traj_dir.glob("*.npz")}
                missing = sorted(expected_files - got_files)
                extra = sorted(got_files - expected_files)
                if missing:
                    errors.append(f"traj missing files: {missing[:5]} (of {len(expected_files)})")
                if extra:
                    errors.append(f"traj extra files: {extra[:5]}")
                traj_files = 0
                samples = 0
                bytes_on_disk = 0
                bad_arrays = []
                for name in row_by_name:
                    mid = int(self.manifests["pair_by_name"][name]["motion_id"])
                    p = traj_dir / f"{mid:04d}.npz"
                    if not p.is_file():
                        continue
                    traj_files += 1
                    bytes_on_disk += p.stat().st_size
                    try:
                        with np.load(p, allow_pickle=False) as z:
                            keys = set(z.files)
                            if "motion_index" not in keys or "clip" not in keys:
                                errors.append(f"{p.name}: missing motion_index/clip")
                                continue
                            if int(z["motion_index"]) != mid or str(z["clip"]) != name:
                                errors.append(f"{p.name}: motion_index/clip identity mismatch")
                            recs = {int(x["episode"]): x for x in by_clip.get(name, [])}
                            for ep in range(8):
                                need = [f"ep{ep}_{s}" for s in ("qpos", "ref_frame", "ref_frame_local", "origin", "root_pos", "root_quat", "joint_pos", "steps", "outcome", "success")]
                                if any(k not in keys for k in need):
                                    bad_arrays.append(f"{p.name}: missing ep{ep} keys")
                                    continue
                                rec = recs.get(ep)
                                if rec is None:
                                    bad_arrays.append(f"{p.name}: no capture record ep{ep}")
                                    continue
                                steps = int(rec["steps"])
                                L = steps + 1
                                samples += L
                                qpos = z[f"ep{ep}_qpos"]
                                if qpos.shape != (L, 30) or not np.isfinite(qpos).all():
                                    bad_arrays.append(f"{p.name} ep{ep}: qpos shape {qpos.shape} / nonfinite")
                                for key, exp_shape in (
                                    ("root_pos", (L, 3)), ("root_quat", (L, 4)), ("joint_pos", (L, 23)),
                                    ("ref_frame", (L,)), ("ref_frame_local", (L,)), ("origin", (L, 3)),
                                ):
                                    arr = z[f"ep{ep}_{key}"]
                                    if arr.shape != exp_shape or not np.isfinite(arr).all():
                                        bad_arrays.append(f"{p.name} ep{ep}: {key} shape {arr.shape} != {exp_shape} or nonfinite")
                                if qpos.shape[0] == L:
                                    if z[f"ep{ep}_root_pos"].shape == (L, 3) and not np.allclose(z[f"ep{ep}_root_pos"], qpos[:, :3]):
                                        bad_arrays.append(f"{p.name} ep{ep}: root_pos != qpos[:, :3]")
                                    if z[f"ep{ep}_root_quat"].shape == (L, 4) and not np.allclose(z[f"ep{ep}_root_quat"], qpos[:, 3:7]):
                                        bad_arrays.append(f"{p.name} ep{ep}: root_quat != qpos[:, 3:7]")
                                if int(z[f"ep{ep}_steps"]) != steps:
                                    bad_arrays.append(f"{p.name} ep{ep}: steps mismatch")
                                out_s = str(z[f"ep{ep}_outcome"].item()) if z[f"ep{ep}_outcome"].shape == () else str(z[f"ep{ep}_outcome"])
                                if out_s != rec["outcome"]:
                                    bad_arrays.append(f"{p.name} ep{ep}: outcome mismatch {out_s} vs {rec['outcome']}")
                                if bool(z[f"ep{ep}_success"]) != bool(rec["success"]):
                                    bad_arrays.append(f"{p.name} ep{ep}: success mismatch")
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{p.name}: load/validate error {type(exc).__name__}: {exc}")
                if bad_arrays:
                    errors.append(f"trajectory arrays invalid: {bad_arrays[:5]}")
                raw_bytes = samples * (30 * 4 + 4 + 12)
                report["trajectories"] = {
                    "expected_files": len(expected_files),
                    "files_present": traj_files,
                    "samples": samples,
                    "bytes_on_disk": bytes_on_disk,
                    "raw_bytes_estimate": raw_bytes,
                    "raw_gib_estimate": round(raw_bytes / 2**30, 4),
                    "under_1gib": raw_bytes < (1 << 30),
                    "bad_arrays_count": len(bad_arrays),
                }
                if raw_bytes >= (1 << 30):
                    warnings.append("trajectory raw bytes estimate >= 1 GiB budget")
        else:
            traj_dir = cap_dir / "traj"
            if traj_dir.exists() and any(traj_dir.iterdir()):
                warnings.append("traj files present although traj_enabled is False")
        report["ok"] = len(errors) == 0
        report["errors"] = errors[:80]
        report["error_count"] = len(errors)
        report["warnings"] = warnings[:40]
        return report

    # ------------------------------------------------------------------ step/queue audit
    def _step_summary(self, sid: str, cohort: str, iteration: int) -> dict:
        p = self._step_paths(sid, cohort)
        meta = load_json(p["step_json"])
        val = load_json(p["validation"])
        rec = {
            "step_id": sid, "out_dir": str(p["out_dir"]), "step_json_present": meta is not None,
            "validation_present": val is not None, "validation_ok": bool(val and val.get("ok")),
            "status": (meta or {}).get("status"), "duration_s": (meta or {}).get("duration_s"),
            "exitcode": (meta or {}).get("exitcode"), "measured_timing": (meta or {}).get("measured_timing"),
            "raw_exists": p["raw"].is_file(), "seed_exists": p["seed"].is_file(), "bycat_exists": p["bycat"].is_file(),
        }
        if meta is None:
            return rec
        if rec["status"] != "completed" or not rec["validation_ok"]:
            rec["step_errors"] = (meta or {}).get("validation_errors") or (val or {}).get("errors") or []
            return rec
        cap = self._audit_capture(sid, cohort, iteration)
        atomic_json(p["out_dir"] / "capture_validation.json", cap)
        rec["capture_ok"] = cap.get("ok")
        rec["capture_errors"] = cap.get("errors", [])
        rec["capture_manifest"] = cap.get("manifest")
        rec["capture_episodes_count"] = cap.get("episodes_count")
        rec["capture_clips_checked"] = cap.get("clips_checked")
        rec["capture_trajectories"] = cap.get("trajectories")
        rec["capture_warnings"] = cap.get("warnings", [])
        return rec

    def _progress_signature(self):
        sig = []
        qs = QUEUE_DIR / "queue_state.json"
        if qs.exists():
            st = qs.stat()
            sig.append(("queue_state", st.st_mtime_ns, st.st_size))
        for sid, cohort, _it in STEPS:
            p = self._step_paths(sid, cohort)
            for label, f in (("progress", p["progress"]), ("eval_log", p["eval_log"]), ("step_json", p["step_json"])):
                if f.exists():
                    st = f.stat()
                    sig.append((f"{sid}:{label}", st.st_mtime_ns, st.st_size))
        return sig

    def _first_group_handoff(self, step_id: str, rec: dict) -> None:
        key = "first_group=" + step_id
        if self.state.get("first_group_done") or key in self.state["sent_events"]:
            return
        ok = bool(rec.get("status") == "completed" and rec.get("validation_ok") and rec.get("capture_ok"))
        subject = f"P1 eval FIRST GROUP {step_id}: {'OK' if ok else 'ANOMALY'}"
        traj = rec.get("capture_trajectories")
        if ok:
            body = (
                f"First group {step_id} completed and audited. Upstream validation_ok=True; capture manifest complete=True, errors=0, "
                f"n_episodes={rec.get('capture_episodes_count')}, clips_checked={rec.get('capture_clips_checked')}, "
                f"per-clip episode counts and survive/success/strict/unfinished rates all match upstream raw JSON; "
                f"trajectories={traj}. Step duration_s={rec.get('duration_s')}, exitcode={rec.get('exitcode')}, "
                f"measured_timing={rec.get('measured_timing')}. Raw={rec.get('out_dir')}/robust_fixed_seed42.json, "
                f"capture={rec.get('out_dir')}/robust_fixed_seed42.json.capture, capture_validation={rec.get('out_dir')}/capture_validation.json, "
                f"queue_pid={self.queue_pid}, notify_log={self.log_jsonl}."
            )
        else:
            body = (
                f"First group {step_id} ANOMALY. status={rec.get('status')}, validation_ok={rec.get('validation_ok')}, "
                f"capture_ok={rec.get('capture_ok')}, step_errors={rec.get('step_errors')}, "
                f"capture_errors={rec.get('capture_errors')}, capture_manifest={rec.get('capture_manifest')}, "
                f"out_dir={rec.get('out_dir')}, queue_pid={self.queue_pid}, notify_log={self.log_jsonl}. "
                f"Scene preserved; queue not modified/stopped by notifier; no auto re-evaluation."
            )
        self.log("first_group", step_id=step_id, ok=ok, duration_s=rec.get("duration_s"), capture_ok=rec.get("capture_ok"))
        self.send_orca(key, "handoff", subject, body)
        self.state["first_group_done"] = True
        self.state["first_group_ok"] = ok
        self.save()

    def _handle_step_completion(self, sid: str, cohort: str, iteration: int) -> None:
        if sid in self.state["processed_steps"]:
            return
        p = self._step_paths(sid, cohort)
        if not p["step_json"].is_file() or not p["validation"].is_file():
            return
        rec = self._step_summary(sid, cohort, iteration)
        self.state["processed_steps"][sid] = {k: rec.get(k) for k in (
            "status", "validation_ok", "capture_ok", "duration_s", "exitcode", "capture_episodes_count",
            "capture_clips_checked", "capture_trajectories",
        )}
        self.state["processed_steps"][sid]["errors"] = (rec.get("step_errors") or [])[:10] + (rec.get("capture_errors") or [])[:10]
        self.save()
        if sid == "01_fixed_1000":
            self._first_group_handoff(sid, rec)
            return
        ok = bool(rec.get("status") == "completed" and rec.get("validation_ok") and rec.get("capture_ok"))
        if ok:
            self.log("step_ok", step=sid, duration_s=rec.get("duration_s"), capture_ok=True)
            return
        key = f"step_anomaly={sid}"
        subject = f"P1 eval step ANOMALY {sid}"
        body = (
            f"Step {sid} anomaly: status={rec.get('status')}, validation_ok={rec.get('validation_ok')}, capture_ok={rec.get('capture_ok')}, "
            f"step_errors={(rec.get('step_errors') or [])[:5]}, capture_errors={(rec.get('capture_errors') or [])[:5]}, "
            f"out_dir={rec.get('out_dir')}, queue_pid={self.queue_pid}. Scene preserved; queue/notifier not modifying or auto-rerunning results."
        )
        self.log("anomaly", step=sid, ok=False, errors=body[:300])
        self.send_orca(key, "handoff", subject, body)

    def _final_handoff(self, qs: dict) -> None:
        if "queue_final" in self.state["sent_events"] or any(k.startswith("queue_final") for k in self.state["sent_events"]):
            return
        steps_processed = self.state.get("processed_steps", {})
        all_steps = {}
        all_ok = True
        for sid, cohort, it in STEPS:
            p = self._step_paths(sid, cohort)
            meta = load_json(p["step_json"]) or {}
            val = load_json(p["validation"]) or {}
            cap = load_json(p["out_dir"] / "capture_validation.json") or {}
            supp_case = bool(sid == "01_fixed_1000" and self.supp_ok)
            if supp_case:
                # Original step files preserved (original validation.json remains false);
                # A-authorized supplemental validation covers the overwritten cache file.
                fg = self.supplement.get("first_group") or {}
                ok = bool(meta.get("status") == "completed" and meta.get("exitcode") == 0 and fg.get("capture_audit_ok") and self.supp_ok)
                capture_ok = fg.get("capture_audit_ok")
                capture_episodes = fg.get("episodes_captured")
                trajectories = fg.get("trajectories")
            else:
                ok = bool(meta.get("status") == "completed" and val.get("ok") and cap.get("ok", True))
                capture_ok = cap.get("ok") if cap else None
                capture_episodes = cap.get("episodes_count")
                trajectories = cap.get("trajectories")
            # If a step was never processed by notifier (e.g. queue died), mark not ok.
            if sid not in steps_processed:
                ok = False
            all_ok = all_ok and ok
            all_steps[sid] = {
                "ok": ok, "status": meta.get("status"), "validation_ok": val.get("ok"),
                "supplemental_validation_ok": True if supp_case else None,
                "capture_ok": capture_ok, "duration_s": meta.get("duration_s"),
                "exitcode": meta.get("exitcode"), "raw": str(p["raw"]), "capture_dir": str(p["capture"]),
                "capture_episodes": capture_episodes, "trajectories": trajectories,
            }
        qstatus = qs.get("status")
        completed = bool(qstatus == "completed" and all_ok)
        key = "queue_final_completed" if completed else "queue_final_failed"
        if completed:
            subject = "P1 eval queue COMPLETED: all 8 robust steps validated"
            total_dur = sum(float((v or {}).get("duration_s") or 0) for v in all_steps.values())
            supp_note = ""
            if self.supp_ok:
                supp_note = (
                    f" First group 01_fixed_1000 preserved from attempt1 with supplemental independent verification "
                    f"(original validation.json ok=false retained for overwritten cache file; supplemental={self.supp_dir / 'supplemental_validation.json'} ok=true); "
                    f"continuation ran steps 02-08. "
                )
            body = (
                f"Serial robust evaluation queue completed all 8 steps (queue status=completed; steps_completed={qs.get('steps_completed')}).{supp_note}"
                f" queue_pid={self.queue_pid}, total_step_duration_s~{total_dur:.1f}, "
                f"validations all ok (step1 supplemental), capture audit all ok. Steps summary={json.dumps(all_steps, ensure_ascii=False)}. "
                f"Results root={RESULTS}, queue_state={QUEUE_DIR / 'queue_state.json'}, "
                f"notifier_log={self.log_jsonl}."
            )
        else:
            subject = "P1 eval queue FAILED/INCOMPLETE"
            body = (
                f"Serial evaluation queue ended without all 8 validated steps: queue status={qstatus!r}, "
                f"queue_state={json.dumps(qs, ensure_ascii=False)[:1500]}, steps={json.dumps(all_steps, ensure_ascii=False)[:2000]}. "
                f"Scene preserved under {RESULTS}; notifier did not modify/restart/rerun anything; queue_state/step logs kept."
            )
        self.log("final", completed=completed, qstatus=qstatus, all_ok=all_ok)
        self.send_orca(key, "handoff", subject, body)
        self.stopped = True

    def poll(self) -> None:
        self.state["polls"] = int(self.state.get("polls", 0)) + 1
        now = time.time()
        alive = pid_alive(self.queue_pid)
        qs = self._queue_state()
        status, pause_reason, st = self._read_state_file()
        paused = (status or "").upper() in PAUSE_STATES or (isinstance(pause_reason, str) and pause_reason.upper() in PAUSE_STATES)
        if paused and "pause_state" not in self.state["active_anomalies"]:
            self.state["active_anomalies"]["pause_state"] = now
            self.log("anomaly", kind="pause_state", status=status, pause_reason=pause_reason)
            self.send_orca(
                "pause_state", "handoff", "P1 eval pause state detected",
                f"PROJECT_STATE status={status!r} pause_reason={pause_reason!r} at {now_iso()}; queue_pid={self.queue_pid} alive={alive}. "
                f"Queue itself stops/SIGINTs current step per pause policy; notifier will not start new work or modify scene.",
            )
        if not paused and "pause_state" in self.state["active_anomalies"]:
            self.state["active_anomalies"].pop("pause_state", None)
        # inspect completed steps
        for sid, cohort, it in STEPS:
            self._handle_step_completion(sid, cohort, it)
        # progress tracking / stall
        sig = self._progress_signature()
        if sig != self.state.get("last_progress_signature"):
            self.state["last_progress_signature"] = sig
            self.state["last_progress_ts"] = now
        elif alive and now - float(self.state.get("last_progress_ts", now)) > 1800 and "progress_stalled" not in self.state["active_anomalies"]:
            self.state["active_anomalies"]["progress_stalled"] = now
            self.log("anomaly", kind="progress_stalled", age_s=round(now - float(self.state["last_progress_ts"]), 1))
            self.send_orca(
                "progress_stalled", "handoff", "P1 eval queue progress stalled",
                f"No progress-file/queue-state/step-log change for {now - float(self.state['last_progress_ts']):.0f}s "
                f"(threshold 1800s); queue_pid={self.queue_pid} alive={alive}, queue_state status={qs.get('status')!r}, "
                f"completed={qs.get('steps_completed')}, failed={qs.get('steps_failed')}, log={QUEUE_DIR / 'queue_run.log'}.",
            )
        if alive and "progress_stalled" in self.state["active_anomalies"] and sig != self.state.get("last_progress_signature"):
            self.state["active_anomalies"].pop("progress_stalled", None)
        # disk
        try:
            sv = os.statvfs(ROOT)
            free_gib = sv.f_bavail * sv.f_frsize / 2**30
        except Exception:
            free_gib = None
        if free_gib is not None and free_gib < 5.0 and "disk_low" not in self.state["active_anomalies"]:
            self.state["active_anomalies"]["disk_low"] = now
            self.log("anomaly", kind="disk_low", free_gib=round(free_gib, 2))
            self.send_orca(
                "disk_low", "handoff", "P1 eval low disk space",
                f"Disk free {free_gib:.2f} GiB < 5 GiB at {now_iso()}; queue_pid={self.queue_pid} alive={alive}, "
                f"results root={RESULTS}. Notifier read-only; no cleanup performed.",
            )
        if free_gib is not None and free_gib >= 5.0:
            self.state["active_anomalies"].pop("disk_low", None)
        # liveness/exit
        if not alive:
            if self.state.get("queue_dead_since") is None:
                self.state["queue_dead_since"] = now
            elif now - float(self.state["queue_dead_since"]) >= 10.0:
                # If first group never produced a step record, send first-group failure handoff.
                if not self.state.get("first_group_done"):
                    p1 = self._step_paths("01_fixed_1000", "fixed")
                    rec1 = self._step_summary("01_fixed_1000", "fixed", 1000) if p1["step_json"].is_file() else {
                        "status": (qs.get("status") or "not_completed"), "validation_ok": False, "capture_ok": False,
                        "out_dir": str(p1["out_dir"]), "step_errors": ["queue exited before 01_fixed_1000 step.json completed"],
                        "capture_errors": [], "capture_manifest": None,
                    }
                    self._first_group_handoff("01_fixed_1000", rec1)
                self._final_handoff(qs)
        else:
            self.state["queue_dead_since"] = None
        if not alive and self.stopped:
            return
        self.save()

    def run(self):
        lock_f = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[EVAL-NOTIFY] already running", flush=True)
            return
        lock_f.seek(0)
        lock_f.truncate()
        lock_f.write(f"{os.getpid()} {now_iso()}\n")
        lock_f.flush()
        self.pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
        startup = load_json(NOTIFY_DIR / "startup_handoff.json")
        if startup is not None and self.state.get("startup_handoff_receipt") is None:
            self.state["startup_handoff_receipt"] = startup
            self.save()
        self.log("start", pid=os.getpid(), queue_pid=self.queue_pid, interval_s=self.interval, from_handle=self.from_handle)
        while not self.stopped:
            try:
                self.poll()
            except Exception as exc:  # noqa: BLE001
                self.log("error", where="poll", error=f"{type(exc).__name__}: {exc}")
                self.save()
            if self.stopped:
                break
            time.sleep(self.interval)
        self.log("stop", pid=os.getpid(), polls=self.state.get("polls"), sent=list(self.state.get("sent_events", {}).keys()))
        try:
            lock_f.close()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue-pid", default=None)
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--from-handle", default=None)
    ap.add_argument("--orca-bin", default=None)
    ap.add_argument("--audit-step", default=None, help="manually audit one completed step id and print JSON (no messaging)")
    ap.add_argument("--send-startup-receipt", default=None, help="record existing startup handoff receipt JSON path")
    args = ap.parse_args()
    n = Notifier(args)
    if args.audit_step:
        sid, cohort, it = next(s for s in STEPS if s[0] == args.audit_step)
        rep = n._audit_capture(sid, cohort, it)
        print(json.dumps(clean(rep), indent=2, ensure_ascii=False))
        return 0 if rep.get("ok") else 1
    n.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
