#!/usr/bin/env python3
"""Offline positive/negative regression for scripts/p1robust_notify.py final summary fix.

CPU-only, read-only on real original records; writes only under
artifacts/phase1/eval_queue/supplemental/notify_fix/. Never calls Orca,
subprocess, send_orca, save, log or any evaluation/training/notification.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import time
import types
from pathlib import Path

ROOT = Path("/root/gpufree-data/ACP")
sys.path.insert(0, str(ROOT / "scripts"))
import p1robust_notify as pn  # noqa: E402

QUEUE_DIR = ROOT / "artifacts/phase1/eval_queue"
SUPP = QUEUE_DIR / "supplemental" / "01_fixed_1000"
STEP = QUEUE_DIR / "results" / "01_fixed_1000"
OUT = QUEUE_DIR / "supplemental" / "notify_fix"
TMP = OUT / "_tmp_fixtures"
REQUIRED = list(pn.SUPPLEMENT_REQUIRED_FILES)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_real() -> dict:
    paths = [
        QUEUE_DIR / "notify" / "state.json",
        QUEUE_DIR / "notify" / "log.jsonl",
        QUEUE_DIR / "notify" / "daemon.log",
        QUEUE_DIR / "queue_state.json",
        STEP / "step.json",
        STEP / "validation.json",
        STEP / "metadata_cache_verification.json",
        STEP / "robust_fixed_seed42.json",
        STEP / "robust_fixed_seed42.json.capture" / "manifest.json",
        STEP / "robust_fixed_seed42.json.capture" / "episodes.json",
        SUPP / "supplemental_validation.json",
        SUPP / "cache_independent_verification.json",
        SUPP / "capture_audit.json",
        SUPP / "original_failed_state_manifest.json",
    ]
    out = {}
    for p in paths:
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(ROOT))] = {"size_bytes": st.st_size, "sha256": sha256_file(p)}
    return out


def make_supp_copy(name: str) -> Path:
    d = TMP / "supp" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in REQUIRED:
        shutil.copy2(SUPP / f, d / f)
    return d


def edit_json(path: Path, fn):
    d = json.loads(path.read_text(encoding="utf-8"))
    fn(d)
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    before = snapshot_real()

    # Guard: any actual notification/file-write/subprocess call must fail the test.
    def forbidden(*a, **k):
        raise AssertionError("forbidden side effect called during offline regression")

    pn.subprocess.run = forbidden
    pn.Notifier.send_orca = forbidden
    pn.Notifier.save = forbidden
    pn.Notifier.log = forbidden
    pn.atomic_json = forbidden

    results = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script": str(Path(__file__).resolve()),
        "target": str(ROOT / "scripts/p1robust_notify.py"),
        "target_sha256": sha256_file(ROOT / "scripts/p1robust_notify.py"),
        "cpu_only": True,
        "notifications_sent": False,
        "subprocess_calls": False,
        "evaluation_or_training_started": False,
        "positive_cases": [],
        "negative_cases": [],
    }

    # ---------- POSITIVE: real preserved attempt1 first group + real supplement ----------
    meta0 = pn.load_json(STEP / "step.json")
    val0 = pn.load_json(STEP / "validation.json")
    bundle_ok, bundle_detail = pn.validate_supplement_bundle(SUPP, STEP)
    eligible, elig_detail = pn.first_group_supplement_eligible(SUPP, STEP, meta0, val0)
    pos = {
        "name": "real_preserved_01_with_meta_status_failed_known_cache_overwrite",
        "bundle_ok": bundle_ok,
        "eligible": eligible,
        "original_meta_status": meta0.get("status"),
        "original_meta_exitcode": meta0.get("exitcode"),
        "original_validation_ok": val0.get("ok"),
        "validation_errors": val0.get("errors"),
        "failed_gate_checks": [k for k, v in (elig_detail.get("checks") or {}).items() if not v],
        "failed_bundle_checks": [k for k, v in (bundle_detail.get("checks") or {}).items() if not v],
    }
    results["positive_cases"].append(pos)
    results["positive_cases"][-1]["ok"] = bool(bundle_ok and eligible and meta0.get("status") == "failed" and meta0.get("exitcode") == 0)

    # Final summary positive: real queue_state + real all 8 steps; step01 uses strict supplement.
    dummy = pn.Notifier.__new__(pn.Notifier)
    dummy.supp_ok = bundle_ok
    dummy.supp_dir = SUPP
    dummy.step01_dir = STEP
    dummy.supplement = pn.load_json(SUPP / "supplemental_validation.json")
    dummy.state = {"processed_steps": {sid: {} for sid, _, _ in pn.STEPS}, "sent_events": {}}
    qs = pn.load_json(QUEUE_DIR / "queue_state.json")
    all_steps, all_ok, completed, supp_used = dummy._compute_final_summary(qs)
    pos_summary = {
        "name": "real_final_summary_all8_completed_with_strict_supplement_gate",
        "queue_status": qs.get("status"),
        "steps_completed": qs.get("steps_completed"),
        "all_ok": all_ok,
        "completed": completed,
        "supplement_used": supp_used,
        "step01": all_steps.get("01_fixed_1000"),
        "steps_ok": {k: v.get("ok") for k, v in all_steps.items()},
    }
    pos_summary["ok"] = bool(all_ok and completed and supp_used and all_steps["01_fixed_1000"]["ok"])
    results["positive_cases"].append(pos_summary)

    # ---------- NEGATIVE: original meta/validation failures (in-memory mutations) ----------
    def add_neg(name: str, got_ok: bool, checks: dict, note: str = "", expected_ok: bool = False):
        failed = [k for k, v in (checks or {}).items() if not v]
        rec = {
            "name": name, "expected_ok": expected_ok, "got_ok": bool(got_ok),
            "passed": bool(got_ok) == expected_ok, "failed_checks": failed[:10], "note": note,
        }
        results["negative_cases"].append(rec)

    def gate_neg(name: str, meta_fn=None, val_fn=None, note: str = ""):
        m = copy.deepcopy(meta0)
        v = copy.deepcopy(val0)
        if meta_fn:
            meta_fn(m)
        if val_fn:
            val_fn(v)
        elig, det = pn.first_group_supplement_eligible(SUPP, STEP, m, v)
        add_neg(name, elig, det.get("checks", {}), note)

    def set_meta(k, value):
        return lambda m: m.__setitem__(k, value)

    def set_val(k, value):
        return lambda v: v.__setitem__(k, value)

    gate_neg("meta_status_completed_inconsistent_with_cache_failure", meta_fn=set_meta("status", "completed"), note="old bug required completed; strict gate requires known failed case")
    gate_neg("meta_status_timeout", meta_fn=set_meta("status", "timeout"))
    gate_neg("meta_status_paused_stopped", meta_fn=set_meta("status", "paused_stopped"))
    gate_neg("meta_status_signal_stopped", meta_fn=set_meta("status", "signal_stopped"))
    gate_neg("meta_exitcode_1", meta_fn=set_meta("exitcode", 1))
    gate_neg("meta_exitcode_false_bool_not_accepted", meta_fn=set_meta("exitcode", False))
    gate_neg("meta_timed_out_true", meta_fn=set_meta("timed_out", True))
    gate_neg("meta_pause_detected_set", meta_fn=set_meta("pause_detected", {"status": "PAUSED_QUOTA"}))
    gate_neg("meta_queue_signal_set", meta_fn=set_meta("queue_signal", 2))
    gate_neg("meta_validation_ok_true_contradiction", meta_fn=set_meta("validation_ok", True))
    gate_neg("meta_validation_error_extra_other", meta_fn=lambda m: m["validation_errors"].append("clip IDs/order mismatch"))
    gate_neg("meta_validation_error_missing_known", meta_fn=lambda m: m["validation_errors"].pop())
    gate_neg("meta_error_field_nonempty", meta_fn=set_meta("error", "some other failure"))
    gate_neg("validation_ok_true_inconsistent", val_fn=set_val("ok", True))
    gate_neg("validation_error_extra_non_cache", val_fn=lambda v: (v["errors"].append("clip IDs/order mismatch"), v.__setitem__("error_count", len(v["errors"]))))
    gate_neg("validation_error_missing_known_subset", val_fn=lambda v: (v["errors"].pop(), v.__setitem__("error_count", len(v["errors"]))))
    gate_neg("validation_raw_json_failed", val_fn=lambda v: v["raw_json"].__setitem__("ok", False))
    gate_neg("validation_log_failed", val_fn=lambda v: v["log"].__setitem__("ok", False))
    gate_neg("validation_seed_sidecar_failed", val_fn=lambda v: v["seed_sidecar"].__setitem__("ok", False))
    gate_neg("validation_aggregate_failed", val_fn=lambda v: v["aggregate"].__setitem__("ok", False))
    gate_neg("validation_cache_ok_true_inconsistent", val_fn=lambda v: v["metadata_cache"].__setitem__("ok", True))
    gate_neg("validation_cache_hits_nonzero", val_fn=lambda v: v["metadata_cache"].__setitem__("hits", 1))
    gate_neg("validation_cache_log_marker_false", val_fn=lambda v: v["metadata_cache"].__setitem__("log_marker", False))
    gate_neg("validation_coverage_mismatch", val_fn=lambda v: v["coverage"].__setitem__("observed_clips", 54))

    # ---------- NEGATIVE: supplement bundle completeness/integrity ----------
    def bundle_neg(name: str, filename: str, fn, note: str = ""):
        d = make_supp_copy(name)
        if fn is not None:
            edit_json(d / filename, fn)
        ok, det = pn.validate_supplement_bundle(d, STEP)
        elig, edet = pn.first_group_supplement_eligible(d, STEP, meta0, val0)
        checks = dict(det.get("checks", {}))
        checks["eligible"] = elig
        add_neg(name + (f":{note}" if note else ""), ok, checks)
        # also verify gate rejected
        results["negative_cases"][-1]["eligible_rejected"] = not elig

    bundle_neg("supp_ok_false", "supplemental_validation.json", lambda d: d.__setitem__("ok", False))
    bundle_neg("supp_component_cache_false", "supplemental_validation.json", lambda d: d["components"].__setitem__("cache_independent_ok", False))
    bundle_neg("supp_component_original_preserved_false", "supplemental_validation.json", lambda d: d["components"].__setitem__("original_validation_json_preserved_ok_false", False))
    bundle_neg("supp_episodes_439", "supplemental_validation.json", lambda d: d["first_group"].__setitem__("episodes_captured", 439))
    bundle_neg("supp_clips_54", "supplemental_validation.json", lambda d: d["first_group"].__setitem__("clips", 54))
    bundle_neg("supp_capture_audit_false", "supplemental_validation.json", lambda d: d["first_group"].__setitem__("capture_audit_ok", False))
    bundle_neg("supp_traj_audit_false", "supplemental_validation.json", lambda d: d["first_group"].__setitem__("trajectory_audit_ok", False))
    bundle_neg("supp_traj_files_54", "supplemental_validation.json", lambda d: d["first_group"]["trajectories"].__setitem__("files_present", 54))
    bundle_neg("supp_traj_bad_arrays_1", "supplemental_validation.json", lambda d: d["first_group"]["trajectories"].__setitem__("bad_arrays_count", 1))
    bundle_neg("supp_traj_over_1gib", "supplemental_validation.json", lambda d: d["first_group"]["trajectories"].__setitem__("under_1gib", False))
    bundle_neg("supp_outcomes_not_440", "supplemental_validation.json", lambda d: d["first_group"]["outcomes"].__setitem__("early_terminated", 439))
    bundle_neg("supp_overall_nonfinite", "supplemental_validation.json", lambda d: d["first_group"]["upstream_overall"].__setitem__("success", None))
    bundle_neg("supp_report_file_missing", None, None, note="removed_file")
    # special missing file case
    d = TMP / "supp" / "missing_file"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in REQUIRED:
        if f != "cache_independent_verification.json":
            shutil.copy2(SUPP / f, d / f)
    # fix overwritten placeholder from helper? ensure clean copy
    for f in REQUIRED:
        if f != "cache_independent_verification.json":
            shutil.copy2(SUPP / f, d / f)
    ok, det = pn.validate_supplement_bundle(d, STEP)
    elig, _ = pn.first_group_supplement_eligible(d, STEP, meta0, val0)
    results["negative_cases"] = [c for c in results["negative_cases"] if c["name"] != "supp_report_file_missing:removed_file"]
    add_neg("supp_report_file_missing", ok, {**det.get("checks", {}), "eligible": elig})
    results["negative_cases"][-1]["eligible_rejected"] = not elig

    bundle_neg("cache_cond_false", "cache_independent_verification.json", lambda d: d["error_level_cache_conditions"].__setitem__("log_lossless_verified_true", False))
    bundle_neg("cache_error_level_ok_false", "cache_independent_verification.json", lambda d: d.__setitem__("error_level_cache_conditions_ok", False))
    bundle_neg("cache_overwritten_pid_changed", "cache_independent_verification.json", lambda d: d["overwritten_cache_file_forensics"]["current_content"].__setitem__("pid", 999999))
    bundle_neg("cache_log_line_removed", "cache_independent_verification.json", lambda d: d["raw_log_first_load_lines"].clear())
    bundle_neg("capture_audit_ok_false", "capture_audit.json", lambda d: d["audit"].__setitem__("ok", False))
    bundle_neg("capture_audit_errors_nonempty", "capture_audit.json", lambda d: (d["audit"].__setitem__("errors", ["x"]), d["audit"].__setitem__("error_count", 1)))
    bundle_neg("capture_audit_episodes_439", "capture_audit.json", lambda d: d["audit"].__setitem__("episodes_count", 439))
    bundle_neg("capture_audit_traj_bad", "capture_audit.json", lambda d: d["audit"]["trajectories"].__setitem__("bad_arrays_count", 1))
    bundle_neg("capture_summary_episodes_439", "capture_summary.json", lambda d: d.__setitem__("episodes", 439))
    bundle_neg("upstream_validation_ok_false", "upstream_validation.json", lambda d: d.__setitem__("ok", False))
    bundle_neg("upstream_aggregate_ok_false", "upstream_validation.json", lambda d: d["aggregate"].__setitem__("ok", False))
    bundle_neg("manifest_required_file_removed", "original_failed_state_manifest.json", lambda d: d["files"].pop("validation.json"))
    bundle_neg("manifest_hash_mismatch", "original_failed_state_manifest.json", lambda d: d["files"]["robust_fixed_seed42.json"].__setitem__("sha256", "0" * 64))
    bundle_neg("manifest_file_count_mismatch", "original_failed_state_manifest.json", lambda d: d.__setitem__("file_count", 1))

    # ---------- NEGATIVE: final summary gate (pure compute) ----------
    def final_neg(name: str, mutate_meta=None, mutate_other_step=None, supp_ok=True):
        d2 = pn.Notifier.__new__(pn.Notifier)
        d2.supp_ok = supp_ok
        d2.supp_dir = SUPP
        d2.step01_dir = STEP
        d2.supplement = pn.load_json(SUPP / "supplemental_validation.json")
        d2.state = {"processed_steps": {sid: {} for sid, _, _ in pn.STEPS}, "sent_events": {}}
        tmp_step = TMP / "final" / name
        shutil.copytree(STEP, tmp_step)
        if mutate_meta:
            edit_json(tmp_step / "step.json", mutate_meta)
        orig_paths = pn.Notifier._step_paths
        if mutate_other_step:
            tmp_step2 = TMP / "final" / (name + "_other")
            shutil.copytree(QUEUE_DIR / "results" / mutate_other_step, tmp_step2)
            edit_json(tmp_step2 / "step.json", lambda m: m.__setitem__("status", "failed"))
        else:
            tmp_step2 = None

        def fake_paths(self, sid, cohort):
            if sid == "01_fixed_1000":
                return {"out_dir": tmp_step, "raw": tmp_step / "robust_fixed_seed42.json", "seed": tmp_step / "x", "bycat": tmp_step / "x", "eval_log": tmp_step / "eval.log", "step_json": tmp_step / "step.json", "validation": tmp_step / "validation.json", "progress": tmp_step / "progress.json", "capture": tmp_step / "cap"}
            if mutate_other_step and sid == mutate_other_step:
                return {"out_dir": tmp_step2, "raw": tmp_step2 / "robust_fixed_seed42.json", "seed": tmp_step2 / "x", "bycat": tmp_step2 / "x", "eval_log": tmp_step2 / "eval.log", "step_json": tmp_step2 / "step.json", "validation": tmp_step2 / "validation.json", "progress": tmp_step2 / "progress.json", "capture": tmp_step2 / "cap"}
            return orig_paths(self, sid, cohort)

        d2._step_paths = types.MethodType(fake_paths, d2)
        steps, ok, done, used = d2._compute_final_summary(qs)
        add_neg(name, done, {"completed": done, "all_ok": ok, "step01_ok": bool(steps.get("01_fixed_1000", {}).get("ok")), "supplement_used": used})
        results["negative_cases"][-1]["step01_gate_errors"] = steps.get("01_fixed_1000", {}).get("supplement_gate_errors")

    final_neg("final_meta_status_timeout", mutate_meta=set_meta("status", "timeout"))
    final_neg("final_meta_exitcode_1", mutate_meta=set_meta("exitcode", 1))
    final_neg("final_validation_extra_other_error", mutate_meta=None) if False else None
    # validation extra error in final summary via temp validation mutate:
    d3 = pn.Notifier.__new__(pn.Notifier)
    d3.supp_ok = True
    d3.supp_dir = SUPP
    d3.step01_dir = STEP
    d3.supplement = pn.load_json(SUPP / "supplemental_validation.json")
    d3.state = {"processed_steps": {sid: {} for sid, _, _ in pn.STEPS}, "sent_events": {}}
    tmp_v = TMP / "final" / "validation_extra"
    shutil.copytree(STEP, tmp_v)
    edit_json(tmp_v / "validation.json", lambda v: (v["errors"].append("other failure"), v.__setitem__("error_count", len(v["errors"]))))
    orig_paths = pn.Notifier._step_paths

    def fake_paths_v(self, sid, cohort):
        if sid == "01_fixed_1000":
            return {"out_dir": tmp_v, "raw": tmp_v / "robust_fixed_seed42.json", "seed": tmp_v / "x", "bycat": tmp_v / "x", "eval_log": tmp_v / "eval.log", "step_json": tmp_v / "step.json", "validation": tmp_v / "validation.json", "progress": tmp_v / "progress.json", "capture": tmp_v / "cap"}
        return orig_paths(self, sid, cohort)

    d3._step_paths = types.MethodType(fake_paths_v, d3)
    steps3, ok3, done3, used3 = d3._compute_final_summary(qs)
    add_neg("final_validation_extra_other_error", done3, {"completed": done3, "all_ok": ok3, "step01_ok": bool(steps3.get("01_fixed_1000", {}).get("ok"))})
    final_neg("final_supplement_invalid_supp_ok_false", supp_ok=False)
    final_neg("final_other_step_02_failed", mutate_other_step="02_fixed_5000")

    # ---------- summary/invariants ----------
    neg_all_ok = all(c["passed"] and c.get("eligible_rejected", True) for c in results["negative_cases"])
    pos_all_ok = all(c["ok"] for c in results["positive_cases"])
    after = snapshot_real()
    unchanged = before == after
    results["counts"] = {
        "positive_cases": len(results["positive_cases"]),
        "negative_cases": len(results["negative_cases"]),
        "negative_all_rejected": neg_all_ok,
        "positive_all_accepted": pos_all_ok,
    }
    results["original_records_unchanged"] = unchanged
    results["unchanged_files_hash_count"] = len(before)
    results["ok"] = bool(pos_all_ok and neg_all_ok and unchanged)
    shutil.rmtree(TMP, ignore_errors=True)
    # after snapshot after cleanup; save report (notify_fix only)
    (OUT / "offline_regression_results.json").write_text(json.dumps(pn.clean(results), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": results["ok"], "counts": results["counts"], "original_records_unchanged": unchanged, "positive": [(c["name"], c["ok"]) for c in results["positive_cases"]], "failed_negative": [c["name"] for c in results["negative_cases"] if not c["passed"]]}, indent=1, ensure_ascii=False))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
