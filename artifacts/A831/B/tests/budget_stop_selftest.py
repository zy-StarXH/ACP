"""CPU tests for A831 pre-collect budget stop: paired save, no overwrite, normal path.

Runs inside the hook process (A831_FORCE_HOOK=1, A831_PASSIVE_DIR=...).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DummyOpt:
    def __init__(self):
        self.w = torch.zeros(2)

    def state_dict(self):
        return {"state": {}, "param_groups": [{"lr": 2e-4}]}


class FakeRunner:
    _sidecar = staticmethod(__import__("instinct_mj.rl.acp.runner", fromlist=["ACPRunner"]).ACPRunner._sidecar)

    def __init__(self, log_dir: Path, it: int):
        self.log_dir = str(log_dir)
        self.it = int(it)
        self.ac = torch.nn.Linear(3, 2)
        self.opt_pi = DummyOpt()
        self.normalizers = {"policy": torch.nn.LayerNorm(2)}
        self.planner = None
        self.planner_trainer = None
        self.latent_dec = None
        self.term_head = None
        self.wm = torch.nn.Linear(3, 3)
        self.critic = torch.nn.Linear(3, 1)
        self.opt_wm = DummyOpt()
        self.opt_v = DummyOpt()
        self.wall_offset = 0.0
        self.sim_steps = 123
        self.cfg = {"return_resume_stats": True}
        self.mdp = types.SimpleNamespace(xi_mean=torch.zeros(2), xi_scale=torch.ones(2))
        self.motion_names = ["clip"] * 863
        self.reset_bins = types.SimpleNamespace(
            count=torch.zeros(4, dtype=torch.long),
            effort=torch.zeros(4, dtype=torch.float64),
            bin_G=torch.zeros(4),
            bin_w_avg=torch.zeros(4),
            bin_clip=torch.zeros(4, dtype=torch.long),
            bin_local=torch.zeros(4, dtype=torch.long),
            v2=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_path = Path(args.out).resolve()
    base = out_path.parent
    res = {"ok": False, "ts": time.time(), "checks": {}}
    checks = res["checks"]

    import a831_lock as H
    import instinct_mj.rl.acp.runner as runner_mod

    assert H._ORIG_SAVE is not None, "original save not registered"
    os.environ["A831_TRAIN_WALL_CAP_S"] = "1000"
    os.environ["A831_BUDGET_STOP_MARGIN_S"] = "60"
    os.environ["A831_BUDGET_HARD_LIMIT_WALL_S"] = "1200"
    threshold = 940.0

    def set_elapsed(elapsed: float):
        os.environ["A831_LAUNCH_EPOCH"] = f"{time.time() - elapsed:.6f}"

    def reset_state():
        H.STATE["budget_stop"] = None
        H.STATE["checkpoints"] = []
        H.STATE["counts"]["save_events"] = 0
        H.STATE["skipped_streak"] = 0
        H.STATE["last_skip_it"] = None

    def cleanup_budget_files():
        for name in ("budget_stop.json", "budget_stop.jsonl", "checkpoints.jsonl", "checkpoints_latest.json"):
            p = H.PASSIVE_DIR / name
            if p.exists():
                p.unlink()

    # A. normal iteration (elapsed below threshold) must not trigger or write files
    dA = base / "normal_case"
    if dA.exists():
        shutil.rmtree(dA)
    dA.mkdir(parents=True)
    reset_state()
    cleanup_budget_files()
    frA = FakeRunner(dA, 1500)
    set_elapsed(threshold - 10.0)
    threw = None
    try:
        rA = H._maybe_budget_stop(frA)
    except BaseException as exc:  # noqa: BLE001
        threw = repr(exc)
        rA = None
    checks["normal_iteration_not_triggered"] = {
        "returned_false": rA is False,
        "no_exception": threw is None,
        "no_budget_stop_state": H.STATE.get("budget_stop") is None,
        "no_files_created": sorted(p.name for p in dA.iterdir()) == [],
        "no_budget_json": not (H.PASSIVE_DIR / "budget_stop.json").exists(),
        "elapsed_s": time.time() - float(os.environ["A831_LAUNCH_EPOCH"]),
        "threshold_s": threshold,
    }

    # B. trigger at boundary -> paired save at current it via original save; budget_stop classification
    dB = base / "new_save_case"
    if dB.exists():
        shutil.rmtree(dB)
    dB.mkdir(parents=True)
    reset_state()
    cleanup_budget_files()
    frB = FakeRunner(dB, 1234)
    set_elapsed(threshold + 0.5)
    recB = None
    excB = None
    try:
        H._maybe_budget_stop(frB)
    except H._A831BudgetStop as exc:
        excB = exc
        recB = exc.record
    mB = dB / "model_1234.pt"
    sB = dB / "acp_state_1234.pt"
    ck_mB, err_mB = H._validate_checkpoint_file(mB, "model", 1234)
    ck_sB, err_sB = H._validate_checkpoint_file(sB, "sidecar", 1234)
    tempsB = sorted(p.name for p in dB.iterdir() if "budget_tmp" in p.name)
    status_cls_B = H._classify_learn_exception(excB) if excB is not None else None
    checks["trigger_new_save"] = {
        "raised_budget_stop": excB is not None,
        "record": recB,
        "classify": status_cls_B,
        "model_valid": [ck_mB, err_mB],
        "sidecar_valid": [ck_sB, err_sB],
        "temp_files_left": tempsB,
        "checkpoint_event_last": H.STATE["checkpoints"][-1] if H.STATE["checkpoints"] else None,
        "budget_stop_json_exists": (H.PASSIVE_DIR / "budget_stop.json").is_file(),
        "save_events": H.STATE["counts"]["save_events"],
    }

    # C. existing valid same-round pair -> reused untouched (hash + mtime unchanged)
    dC = base / "reuse_valid_pair_case"
    if dC.exists():
        shutil.rmtree(dC)
    dC.mkdir(parents=True)
    reset_state()
    cleanup_budget_files()
    frC = FakeRunner(dC, 1000)
    mC = dC / "model_1000.pt"
    sC = dC / "acp_state_1000.pt"
    H._ORIG_SAVE(frC, str(mC), None)
    h_mC, h_sC = sha(mC), sha(sC)
    mt_mC, mt_sC = mC.stat().st_mtime_ns, sC.stat().st_mtime_ns
    set_elapsed(threshold + 1.0)
    recC = None
    excC = None
    try:
        H._maybe_budget_stop(frC)
    except H._A831BudgetStop as exc:
        excC = exc
        recC = exc.record
    checks["existing_valid_pair_not_overwritten"] = {
        "raised_budget_stop": excC is not None,
        "record_subset": {k: (recC or {}).get(k) for k in (
            "it", "checkpoint_saved", "checkpoint_reused_existing_valid_pair", "existing_model_valid_before",
            "existing_sidecar_valid_before", "overwrote_existing_valid_files", "checkpoint_model", "checkpoint_sidecar")},
        "model_hash_unchanged": sha(mC) == h_mC,
        "sidecar_hash_unchanged": sha(sC) == h_sC,
        "model_mtime_unchanged": mC.stat().st_mtime_ns == mt_mC,
        "sidecar_mtime_unchanged": sC.stat().st_mtime_ns == mt_sC,
        "no_new_checkpoint_event": len(H.STATE["checkpoints"]) == 0,
        "no_temp_files": sorted(p.name for p in dC.iterdir()) == ["acp_state_1000.pt", "model_1000.pt"],
    }

    # D. valid model already present, sidecar missing -> preserve model, complete sidecar only
    dD = base / "partial_model_only_case"
    if dD.exists():
        shutil.rmtree(dD)
    dD.mkdir(parents=True)
    reset_state()
    cleanup_budget_files()
    frD = FakeRunner(dD, 1500)
    mD = dD / "model_1500.pt"
    sD = dD / "acp_state_1500.pt"
    H._ORIG_SAVE(frD, str(mD), None)
    h_mD, mt_mD = sha(mD), mD.stat().st_mtime_ns
    sD.unlink()  # sidecar missing
    set_elapsed(threshold + 1.0)
    recD = None
    excD = None
    try:
        H._maybe_budget_stop(frD)
    except H._A831BudgetStop as exc:
        excD = exc
        recD = exc.record
    ck_mD, err_mD = H._validate_checkpoint_file(mD, "model", 1500)
    ck_sD, err_sD = H._validate_checkpoint_file(sD, "sidecar", 1500)
    checks["partial_model_preserved_sidecar_completed"] = {
        "raised_budget_stop": excD is not None,
        "record_subset": {k: (recD or {}).get(k) for k in (
            "checkpoint_saved", "checkpoint_reused_existing_valid_pair", "checkpoint_completed_partial_pair",
            "existing_model_valid_before", "existing_sidecar_valid_before", "preserved_existing_model",
            "preserved_existing_sidecar", "overwrote_existing_valid_files")},
        "model_hash_unchanged": sha(mD) == h_mD,
        "model_mtime_unchanged": mD.stat().st_mtime_ns == mt_mD,
        "model_valid": [ck_mD, err_mD],
        "sidecar_created_valid": [ck_sD, err_sD],
        "no_temp_files": sorted(p.name for p in dD.iterdir() if "budget_tmp" in p.name) == [],
    }

    # E. valid sidecar already present, model missing -> preserve sidecar, complete model only
    dE = base / "partial_sidecar_only_case"
    if dE.exists():
        shutil.rmtree(dE)
    dE.mkdir(parents=True)
    reset_state()
    cleanup_budget_files()
    frE = FakeRunner(dE, 1600)
    mE = dE / "model_1600.pt"
    sE = dE / "acp_state_1600.pt"
    H._ORIG_SAVE(frE, str(mE), None)
    h_sE, mt_sE = sha(sE), sE.stat().st_mtime_ns
    mE.unlink()
    set_elapsed(threshold + 1.0)
    recE = None
    excE = None
    try:
        H._maybe_budget_stop(frE)
    except H._A831BudgetStop as exc:
        excE = exc
        recE = exc.record
    ck_mE, err_mE = H._validate_checkpoint_file(mE, "model", 1600)
    ck_sE, err_sE = H._validate_checkpoint_file(sE, "sidecar", 1600)
    checks["partial_sidecar_preserved_model_completed"] = {
        "raised_budget_stop": excE is not None,
        "record_subset": {k: (recE or {}).get(k) for k in (
            "checkpoint_saved", "checkpoint_completed_partial_pair", "existing_model_valid_before",
            "existing_sidecar_valid_before", "preserved_existing_model", "preserved_existing_sidecar")},
        "sidecar_hash_unchanged": sha(sE) == h_sE,
        "sidecar_mtime_unchanged": sE.stat().st_mtime_ns == mt_sE,
        "model_created_valid": [ck_mE, err_mE],
        "sidecar_valid": [ck_sE, err_sE],
    }

    # F. budget stop before any completed iteration -> no checkpoint, still classified budget_stop
    dF = base / "zero_iter_case"
    if dF.exists():
        shutil.rmtree(dF)
    dF.mkdir(parents=True)
    reset_state()
    cleanup_budget_files()
    frF = FakeRunner(dF, 0)
    set_elapsed(threshold + 1.0)
    recF = None
    excF = None
    try:
        H._maybe_budget_stop(frF)
    except H._A831BudgetStop as exc:
        excF = exc
        recF = exc.record
    checks["zero_iteration_stop"] = {
        "raised_budget_stop": excF is not None,
        "checkpoint_saved": (recF or {}).get("checkpoint_saved"),
        "checkpoint_it": (recF or {}).get("checkpoint_it"),
        "no_files": sorted(p.name for p in dF.iterdir()) == [],
        "classify": H._classify_learn_exception(excF) if excF else None,
    }

    # G. classification distinguishes budget_stop from normal/error
    checks["classification"] = {
        "budget_stop": list(H._classify_learn_exception(H._A831BudgetStop({"it": 1, "checkpoint_saved": True}))),
        "error": list(H._classify_learn_exception(RuntimeError("boom"))),
        "note": "normal completion enters no exception branch in learn wrapper and keeps status='completed'",
    }
    # restore env/state so other tests in the same process are unaffected
    for k in ("A831_TRAIN_WALL_CAP_S", "A831_BUDGET_STOP_MARGIN_S", "A831_BUDGET_HARD_LIMIT_WALL_S", "A831_LAUNCH_EPOCH"):
        os.environ.pop(k, None)
    reset_state()

    ok = (
        all(checks["normal_iteration_not_triggered"][k] for k in ("returned_false", "no_exception", "no_budget_stop_state", "no_files_created", "no_budget_json"))
        and checks["trigger_new_save"]["raised_budget_stop"]
        and checks["trigger_new_save"]["record"]["it"] == 1234
        and checks["trigger_new_save"]["record"]["checkpoint_saved"] is True
        and checks["trigger_new_save"]["record"]["checkpoint_reused_existing_valid_pair"] is False
        and checks["trigger_new_save"]["record"]["trigger"] == "before_collect_full_iteration_boundary"
        and checks["trigger_new_save"]["model_valid"][0] and checks["trigger_new_save"]["sidecar_valid"][0]
        and checks["trigger_new_save"]["temp_files_left"] == []
        and checks["trigger_new_save"]["budget_stop_json_exists"]
        and checks["trigger_new_save"]["classify"][0] == "budget_stop" and checks["trigger_new_save"]["classify"][2] is True
        and checks["existing_valid_pair_not_overwritten"]["raised_budget_stop"]
        and checks["existing_valid_pair_not_overwritten"]["record_subset"]["checkpoint_saved"] is False
        and checks["existing_valid_pair_not_overwritten"]["record_subset"]["checkpoint_reused_existing_valid_pair"] is True
        and checks["existing_valid_pair_not_overwritten"]["model_hash_unchanged"]
        and checks["existing_valid_pair_not_overwritten"]["sidecar_hash_unchanged"]
        and checks["existing_valid_pair_not_overwritten"]["model_mtime_unchanged"]
        and checks["existing_valid_pair_not_overwritten"]["sidecar_mtime_unchanged"]
        and checks["existing_valid_pair_not_overwritten"]["no_new_checkpoint_event"]
        and checks["existing_valid_pair_not_overwritten"]["no_temp_files"]
        and checks["partial_model_preserved_sidecar_completed"]["raised_budget_stop"]
        and checks["partial_model_preserved_sidecar_completed"]["record_subset"]["checkpoint_completed_partial_pair"] is True
        and checks["partial_model_preserved_sidecar_completed"]["record_subset"]["preserved_existing_model"] is True
        and checks["partial_model_preserved_sidecar_completed"]["model_hash_unchanged"]
        and checks["partial_model_preserved_sidecar_completed"]["model_mtime_unchanged"]
        and checks["partial_model_preserved_sidecar_completed"]["sidecar_created_valid"][0]
        and checks["partial_sidecar_preserved_model_completed"]["raised_budget_stop"]
        and checks["partial_sidecar_preserved_model_completed"]["record_subset"]["preserved_existing_sidecar"] is True
        and checks["partial_sidecar_preserved_model_completed"]["sidecar_hash_unchanged"]
        and checks["partial_sidecar_preserved_model_completed"]["sidecar_mtime_unchanged"]
        and checks["partial_sidecar_preserved_model_completed"]["model_created_valid"][0]
        and checks["zero_iteration_stop"]["raised_budget_stop"]
        and checks["zero_iteration_stop"]["checkpoint_saved"] is False
        and checks["zero_iteration_stop"]["no_files"]
        and checks["classification"]["budget_stop"] == ["budget_stop", None, True]
        and checks["classification"]["error"][0] == "error" and checks["classification"]["error"][2] is False
    )
    res["ok"] = bool(ok)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str, allow_nan=False)
    print(json.dumps({"ok": bool(ok), "out": str(out_path)}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
