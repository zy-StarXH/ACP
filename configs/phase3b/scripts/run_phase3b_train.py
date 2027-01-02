#!/usr/bin/env python3
"""Phase 3B (I-R) matched-1024 training launcher for the two fresh D' arms.

Supports:
  * ``arm_dp42_d`` (``seed=42``, RWIS ``alpha=0.5``, ``aux_height_weight=1.0``, tag ``P3B_DP42D``)
  * ``arm_dp43_d`` (``seed=43``, RWIS ``alpha=0.5``, ``aux_height_weight=1.0``, tag ``P3B_DP43D``)

Exact matched-1024 defaults (identical to archived ``B42-D`` / ``B43-D`` apart from
``aux_height_weight: 0.0 -> 1.0``):
  num_envs=1024, wm_batch=1024, wm_batches=10, pi_batch=1024, wm_only_iters=500,
  save_interval=1000, log_interval=10, cuda_graph_policy=True,
  max_iters=2000 (seg1, fresh) and 4000 (seg2, same-arm resume from model_2000.pt).

Strict guards:
  * Refuses any ``--resume-checkpoint`` / ``--resume-from`` outside
    ``experiments/phase3b/{arm}/`` (zero reuse of comparator or cross-arm weights).
  * Formal runs enforce seg1 (0->2000 fresh) / seg2 (2000->4000 same-arm resume from
    ``model_2000.pt``).
  * Pre-flight CPU inspection of the resume sidecar: mandatory ``latent_dec``,
    ``wm``, ``opt_wm``, ``height_head``; ``cfg.aux_height_weight == 1.0``; Adam step
    count ``10 * iteration`` (20000 at iter 2000); Muon momentum buffers present; all
    tensors finite.
  * Atomic flock updates to ``artifacts/phase3b/budget_ledger.json`` via
    ``budget_ledger_p3b.py``.
  * ``--print-config-diff`` compares against archived ``B42-D`` / ``B43-D`` params
    proving ONLY ``aux_height_weight: 0.0 -> 1.0`` (plus the runtime run-name suffix).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
HOOK_DIR = SCRIPTS_DIR / "hook"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
MOTION_SET = ROOT / "artifacts/phase1b/motion_set_phase1b.json"
DEFAULT_LEDGER = ROOT / "artifacts/phase3b/budget_ledger.json"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"
DEFAULT_DIFF_OUT = ROOT / "artifacts/phase3b/T0_protocol/config_diff_ir_vs_archived.json"
H0_PARAMS_DIR = (
    ROOT
    / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"
)

PHASE = "phase3b"
ORCA_RUN_ID = "run_36ec99387dd9"
DEPTH_TASK = "Instinct-ACP-Depth-Track-G1-v1"
AUX_HEAD_KEYS = ("0.weight", "0.bias", "2.weight", "2.bias")
AUX_HEAD_PARAM_COUNT = 16447
INSTINCTMJ_COMMIT = "bfe11a7e8c6200d67b936192b1fa52320a105326"
MJLAB_COMMIT = "ffdc192d23aea45b60a5193e6dd0dad89f280f95"
INSTINCTMJ_BASE = "bfe11a7"  # legacy prefix constant; identity checks use the exact pinned SHA below
ALLOWED_DIRTY = {
    "src/instinct_mj/rl/acp/config.py",
    "src/instinct_mj/rl/acp/runner.py",
}
ALLOWED_DIRTY_SHA256 = {
    "src/instinct_mj/rl/acp/config.py": "0f2243fe0d547b2c357facfde5e97ffde5698674e7288b40a8d47189f9e5268c",
    "src/instinct_mj/rl/acp/runner.py": "9e7d635d85774c1ade220a9fee7a36926115121dd3338c4c6ae0515ce7f1cd7a",
}
FORMAL_BOUNDARIES = (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000)
BUDGET_REVIEW_TOTAL_PLANNED_BASE_S = 13244.6 + 7166.6  # archived B42-D+B43-D 0->4000 + 10 finals + 2 midpoints
BUDGET_REVIEW_PLANNED_EVALS_S = 7166.6

ARMS = {
    "arm_dp42_d": {
        "modality": "depth",
        "task": DEPTH_TASK,
        "seed": 42,
        "rwis_alpha": 0.5,
        "aux_height_weight": 1.0,
        "tag": "P3B_DP42D",
        "comparator": "B42-D",
        "comparator_arm": "arm_b_d",
        "comparator_phase": "phase2a",
        "experiment_rel": "experiments/phase3b/arm_dp42_d",
    },
    "arm_dp43_d": {
        "modality": "depth",
        "task": DEPTH_TASK,
        "seed": 43,
        "rwis_alpha": 0.5,
        "aux_height_weight": 1.0,
        "tag": "P3B_DP43D",
        "comparator": "B43-D",
        "comparator_arm": "arm_b43_d",
        "comparator_phase": "phase2b",
        "experiment_rel": "experiments/phase3b/arm_dp43_d",
    },
}

FORMAL_DEFAULTS = {
    "num_envs": 1024,
    "wm_batch": 1024,
    "wm_batches": 10,
    "pi_batch": 1024,
    "wm_only_iters": 500,
    "save_interval": 1000,
    "log_interval": 10,
    "cuda_graph_policy": True,
    "max_iters_seg1": 2000,
    "max_iters_seg2": 4000,
    "wall_cap_s": 5400.0,
}

sys.path.insert(0, str(SCRIPTS_DIR))
import budget_ledger_p3b as BL  # noqa: E402

now_iso = BL.now_iso
atomic_json = BL.atomic_json
load_json = BL.load_json


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_free_gib(path: Path = ROOT) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def git_cmd_raw(repo: Path, *a: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *a], text=True)


def git_cmd(repo: Path, *a: str) -> str:
    return git_cmd_raw(repo, *a).strip()


def git_status_entries(repo: Path) -> list[tuple[str, str]]:
    """Parse ``git status --porcelain -z -uall`` preserving leading status bytes (never lstrip)."""
    out = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "-z", "-uall"])
    parts = out.split(b"\0")
    entries: list[tuple[str, str]] = []
    i = 0
    while i < len(parts):
        raw = parts[i]
        i += 1
        if not raw:
            continue
        line = raw.decode("utf-8", "surrogateescape")
        if len(line) < 3:
            continue
        status, path = line[:2], line[3:]
        if ("R" in status) or ("C" in status):
            if i < len(parts):
                i += 1  # -z rename/copy: next NUL field is the original path
        entries.append((status, path))
    return entries


def check_pinned_repos_clean(instinctmj_repo: Path | None = None, mjlab_repo: Path | None = None) -> list[str]:
    """Strict Phase 3B repository pin: InstinctMJ exact HEAD + exactly the two approved dirty files;
    mjlab exact HEAD + completely clean (including non-ignored untracked files)."""
    errs: list[str] = []
    i_repo = instinctmj_repo if instinctmj_repo is not None else (ROOT / "InstinctMJ")
    m_repo = mjlab_repo if mjlab_repo is not None else (ROOT / "mjlab")
    try:
        ih = git_cmd(i_repo, "rev-parse", "HEAD")
        entries = git_status_entries(i_repo)
        dirty = {path for _status, path in entries}
        if ih != INSTINCTMJ_COMMIT:
            errs.append(f"InstinctMJ HEAD {ih} != pinned {INSTINCTMJ_COMMIT}")
        if dirty != ALLOWED_DIRTY:
            extra = sorted(dirty - ALLOWED_DIRTY)
            missing = sorted(ALLOWED_DIRTY - dirty)
            if extra:
                errs.append(f"InstinctMJ dirty/untracked files outside the allowed I-R files: {extra}")
            if missing:
                errs.append(f"InstinctMJ missing the approved I-R modifications: {missing}")
        if ALLOWED_DIRTY_SHA256:
            for rel, exp_sha in ALLOWED_DIRTY_SHA256.items():
                p = i_repo / rel
                got = sha256_file(p) if p.is_file() else None
                if got != exp_sha:
                    errs.append(f"InstinctMJ {rel} SHA-256 {got} != approved {exp_sha}")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"InstinctMJ git check failed: {exc}")
    try:
        mh = git_cmd(m_repo, "rev-parse", "HEAD")
        m_entries = git_status_entries(m_repo)
        if mh != MJLAB_COMMIT:
            errs.append(f"mjlab HEAD {mh} != pinned {MJLAB_COMMIT}")
        if m_entries:
            errs.append(f"mjlab not clean at {MJLAB_COMMIT}: {[(s, p) for s, p in m_entries[:10]]}")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"mjlab git check failed: {exc}")
    return errs


def gpu_compute_apps() -> list[str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        if r.returncode != 0:
            return [f"nvidia-smi error: {r.stderr.strip()[:200]}"]
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception as exc:  # noqa: BLE001
        return [f"query_error: {exc}"]


def scan_training_procs() -> list[dict[str, Any]]:
    out = []
    mypid = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == mypid:
            continue
        try:
            raw = Path(f"/proc/{d}/cmdline").read_bytes()
            parts = [x.decode("utf-8", errors="replace") for x in raw.split(b"\x00") if x]
        except Exception:  # noqa: BLE001
            continue
        if not parts:
            continue
        joined = " ".join(parts)
        is_python = "python" in os.path.basename(parts[0])
        if "instinct_mj.scripts.acp.train_on_dataset" in joined or "instinct_mj.scripts.acp.eval_tracker" in joined:
            out.append({"pid": int(d), "cmdline": joined[:400]})
        elif is_python and any(s in joined for s in ("run_phase3b_train.py", "run_phase3b_eval.py", "run_phase3b_smoke.py")) and "--execute" in parts:
            out.append({"pid": int(d), "cmdline": joined[:400]})
    return out


# ---------------------------------------------------------------------------
# Strict resume isolation & CPU sidecar verification
# ---------------------------------------------------------------------------
def _symlink_component_under(path: Path, root_abs: Path) -> str | None:
    """Return the first symlink component from ``path`` up to ``root_abs`` (lexical walk)."""
    cur = Path(os.path.abspath(str(path)))
    root_abs = Path(os.path.abspath(str(root_abs)))
    while True:
        if os.path.islink(cur):
            return str(cur)
        if cur == root_abs or cur.parent == cur:
            break
        cur = cur.parent
    return None


def validate_resume_path_isolation(arm: str, resume_ckpt: Path) -> tuple[bool, str | None]:
    """Strictly reject any resume checkpoint outside ``experiments/phase3b/{arm}/`` and symlink escapes."""
    raw = Path(resume_ckpt)
    ac = ARMS[arm]
    allowed_root_raw = ROOT / ac["experiment_rel"]
    allowed_root = allowed_root_raw.resolve()
    sym = _symlink_component_under(raw, allowed_root_raw)
    if sym is not None:
        return False, f"Resume checkpoint {raw} rejected: symlink component under arm root: {sym}"
    rp = raw.resolve()
    try:
        rel = rp.relative_to(allowed_root)
    except ValueError:
        return False, f"Resume checkpoint {rp} rejected: must reside strictly inside {allowed_root} (zero cross-arm / comparator reuse)"
    if rel == Path(".") or len(rel.parts) == 0:
        return False, f"Resume checkpoint {rp} rejected: must be a file strictly inside {allowed_root}"
    if not re.match(r"^model_(\d+)\.pt$", rp.name):
        return False, f"Resume checkpoint name must match model_<it>.pt, got {rp.name}"
    return True, None


def verify_resume_checkpoint_cpu(arm: str, resume_ckpt: Path) -> dict[str, Any]:
    """CPU-only verification of model + sidecar for a same-arm D' resume."""
    import torch

    ok_iso, iso_err = validate_resume_path_isolation(arm, resume_ckpt)
    if not ok_iso:
        return {"ok": False, "errors": [iso_err]}
    ac = ARMS[arm]
    allowed_root_raw = ROOT / ac["experiment_rel"]
    allowed_root = allowed_root_raw.resolve()
    raw = Path(os.path.abspath(str(resume_ckpt)))
    raw_side = raw.with_name("acp_state_" + raw.name[len("model_"):]) if re.match(r"^model_(\d+)\.pt$", raw.name) else None
    rp = raw.resolve()
    side = raw_side.resolve() if raw_side is not None else rp.with_name("acp_state_" + rp.name[len("model_"):])
    errs: list[str] = []
    for label, p_raw, p_res in (("model", raw, rp), ("sidecar", raw_side, side)):
        if p_raw is None:
            errs.append("sidecar name could not be derived from a model_<it>.pt checkpoint")
            continue
        sym = _symlink_component_under(p_raw, allowed_root_raw)
        if sym is not None:
            errs.append(f"{label} has symlink component under arm root: {sym}")
        try:
            p_res.relative_to(allowed_root)
        except (ValueError, OSError):
            errs.append(f"{label} escapes arm root {allowed_root}: {p_raw} -> {p_res}")
    if not rp.is_file():
        errs.append(f"model checkpoint missing: {rp}")
    if not side.is_file():
        errs.append(f"sidecar missing: {side}")
    if errs:
        return {"ok": False, "errors": errs}

    resume_iter = int(re.match(r"^model_(\d+)\.pt$", rp.name).group(1))
    try:
        m_ck = torch.load(rp, map_location="cpu", weights_only=False)
        s_ck = torch.load(side, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": [f"cannot load checkpoint pair ({type(exc).__name__}): {exc}"]}
    if not isinstance(m_ck, dict):
        errs.append(f"model checkpoint is not a dict: {type(m_ck).__name__}")
    else:
        m_iter = m_ck.get("iter")
        if m_iter is None or int(m_iter) != resume_iter:
            errs.append(f"model checkpoint iter {m_iter!r} != resume iteration {resume_iter}")
    if not isinstance(s_ck, dict):
        errs.append(f"sidecar is not a dict: {type(s_ck).__name__}")
        s_ck = {}

    nonfinite_count = 0
    tensor_count = 0

    def _walk(obj):
        nonlocal nonfinite_count, tensor_count
        if torch.is_tensor(obj):
            tensor_count += 1
            if obj.is_floating_point() and not bool(torch.isfinite(obj).all().item()):
                nonfinite_count += 1
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)

    _walk(m_ck)
    _walk(s_ck)
    if nonfinite_count > 0:
        errs.append(f"found {nonfinite_count} non-finite tensor(s) across checkpoint + sidecar")

    required_keys = ["wm", "opt_wm", "latent_dec", "height_head"]
    missing = [k for k in required_keys if k not in s_ck or s_ck[k] is None]
    if missing:
        errs.append(f"sidecar missing required key(s): {missing}")

    sd_cfg = s_ck.get("cfg") if isinstance(s_ck.get("cfg"), dict) else {}
    if float(sd_cfg.get("aux_height_weight", 0.0)) != float(ac["aux_height_weight"]):
        errs.append(f"sidecar cfg aux_height_weight {sd_cfg.get('aux_height_weight')!r} != {ac['aux_height_weight']}")
    if int(sd_cfg.get("seed", -1)) != int(ac["seed"]):
        errs.append(f"sidecar cfg seed {sd_cfg.get('seed')!r} != {ac['seed']}")
    if int(s_ck.get("iteration", -1)) != resume_iter:
        errs.append(f"sidecar iteration {s_ck.get('iteration')!r} != checkpoint iter {resume_iter}")

    hh = s_ck.get("height_head")
    hh_params = 0
    if not isinstance(hh, dict):
        errs.append("sidecar height_head missing or not a dict")
    else:
        if tuple(hh.keys()) != AUX_HEAD_KEYS:
            errs.append(f"sidecar height_head keys {tuple(hh.keys())} != {AUX_HEAD_KEYS}")
        for k_, v_ in hh.items():
            if not torch.is_tensor(v_) or v_.dtype != torch.float32:
                errs.append(f"sidecar height_head tensor {k_} invalid dtype/type")
                continue
            hh_params += int(v_.numel())
            if not bool(torch.isfinite(v_).all().item()):
                errs.append(f"sidecar height_head tensor {k_} non-finite")
        if hh_params != AUX_HEAD_PARAM_COUNT:
            errs.append(f"sidecar height_head parameter count {hh_params} != {AUX_HEAD_PARAM_COUNT}")

    # opt_wm: MuonAdam state_dict {"muon_adam": True, "adam": {state: {idx: {"step": t}}}, "muon": {state: {idx: {"momentum_buffer": t}}}}
    opt_wm = s_ck.get("opt_wm")
    steps: list[float] = []
    muon_momentum = 0
    adam_moment_nonfinite = 0
    if not isinstance(opt_wm, dict) or not opt_wm.get("muon_adam", False):
        errs.append("sidecar opt_wm is not a MuonAdam state_dict")
    else:
        adam_sd = opt_wm.get("adam") or {}
        for st in (adam_sd.get("state") or {}).values():
            if not isinstance(st, dict):
                errs.append("sidecar opt_wm adam state entry not a dict")
                continue
            if "step" not in st:
                errs.append("sidecar opt_wm adam state entry missing step")
                continue
            sv = st["step"]
            steps.append(float(sv.item() if torch.is_tensor(sv) else sv))
            for mk in ("exp_avg", "exp_avg_sq"):
                mv = st.get(mk)
                if not torch.is_tensor(mv) or not bool(torch.isfinite(mv).all().item()):
                    adam_moment_nonfinite += 1
        muon_sd = opt_wm.get("muon") or {}
        for st in (muon_sd.get("state") or {}).values():
            mb = st.get("momentum_buffer") if isinstance(st, dict) else None
            if torch.is_tensor(mb) and bool(torch.isfinite(mb).all().item()):
                muon_momentum += 1
            else:
                errs.append("sidecar opt_wm muon momentum_buffer missing/non-finite")
    expected_steps = float(10 * resume_iter)
    if not steps:
        errs.append("sidecar opt_wm adam step counts missing")
    else:
        bad_steps = sorted({s for s in steps if s != expected_steps})
        if bad_steps:
            errs.append(f"sidecar opt_wm adam step counts {bad_steps[:6]} != expected {expected_steps}")
    if adam_moment_nonfinite:
        errs.append(f"{adam_moment_nonfinite} non-finite opt_wm Adam moment(s)")
    if muon_momentum < 1:
        errs.append("sidecar opt_wm muon momentum buffers missing")

    return {
        "ok": len(errs) == 0,
        "errors": errs,
        "checkpoint": str(rp),
        "sidecar": str(side),
        "resume_iter": resume_iter,
        "model_iter": (m_ck.get("iter") if isinstance(m_ck, dict) else None),
        "model_sha256": sha256_file(rp) if rp.is_file() else None,
        "sidecar_sha256": sha256_file(side) if side.is_file() else None,
        "sidecar_has_latent_dec": ("latent_dec" in s_ck and s_ck["latent_dec"] is not None),
        "sidecar_has_height_head": isinstance(hh, dict),
        "height_head_params": hh_params,
        "latent_dec_keys": sorted((s_ck.get("latent_dec") or {}).keys()) if isinstance(s_ck.get("latent_dec"), dict) else [],
        "opt_wm_step_entries": len(steps),
        "opt_wm_min_step": min(steps) if steps else 0.0,
        "opt_wm_max_step": max(steps) if steps else 0.0,
        "opt_wm_expected_step": expected_steps,
        "opt_wm_muon_momentum_entries": muon_momentum,
        "tensors_checked": tensor_count,
        "nonfinite_tensors": nonfinite_count,
    }


def _find_seg1_completion_record(arm: str, exp_dir: Path) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Locate the completed same-arm seg1 metadata record (seg1_complete.json, else seg1 run_meta.json)."""
    canonical_first = exp_dir / "seg1_complete.json"
    if canonical_first.is_file():
        try:
            return load_json(canonical_first), str(canonical_first), []
        except Exception as exc:  # noqa: BLE001
            return None, str(canonical_first), [f"cannot read seg1_complete.json: {type(exc).__name__}: {exc}"]
    meta_root = ROOT / "artifacts/phase3b/T2_train/run_meta"
    cands: list[tuple[float, dict[str, Any], str]] = []
    if meta_root.is_dir():
        for rm in sorted(meta_root.glob("*/run_meta.json")):
            try:
                doc = load_json(rm)
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(doc, dict):
                continue
            spec = doc.get("spec") if isinstance(doc.get("spec"), dict) else {}
            lrec = doc.get("ledger_record") if isinstance(doc.get("ledger_record"), dict) else {}
            if spec.get("arm") != arm or spec.get("mode") == "smoke":
                continue
            if spec.get("resume_checkpoint"):
                continue
            if int(spec.get("max_iters", -1)) != FORMAL_DEFAULTS["max_iters_seg1"]:
                continue
            if doc.get("status") != "completed" or lrec.get("status") != "completed":
                continue
            if int(lrec.get("exitcode", -1)) != 0 or lrec.get("validation_ok") is not True:
                continue
            cands.append((float(lrec.get("end_epoch", 0.0)), doc, str(rm)))
    if cands:
        cands.sort(key=lambda x: x[0])
        return cands[-1][1], cands[-1][2], []
    return None, None, ["no completed same-arm segment-one record (seg1_complete.json or completed seg1 run_meta.json) found"]


def verify_seg2_resume_provenance(arm: str, resume_ckpt: Path) -> dict[str, Any]:
    """D #10: formal seg2 (2000->4000) resume import requires a completed same-arm seg1 record,
    both files strictly inside ``experiments/phase3b/{arm}`` (no symlink escapes), model iter
    == 2000, and SHA-256 of BOTH model_2000.pt and acp_state_2000.pt matching the recorded seg1 hashes."""
    errs: list[str] = []
    ac = ARMS[arm]
    allowed_root_raw = ROOT / ac["experiment_rel"]
    allowed_root = allowed_root_raw.resolve()
    ok_iso, iso_err = validate_resume_path_isolation(arm, resume_ckpt)
    if not ok_iso:
        return {"ok": False, "errors": [iso_err or "resume path isolation failed"]}
    raw = Path(os.path.abspath(str(resume_ckpt)))
    rp = raw.resolve()
    m = re.match(r"^model_(\d+)\.pt$", rp.name)
    resume_iter = int(m.group(1)) if m else -1
    if resume_iter != FORMAL_DEFAULTS["max_iters_seg1"]:
        errs.append(
            f"formal seg2 resume must start from model_{FORMAL_DEFAULTS['max_iters_seg1']}.pt, got model_{resume_iter}.pt"
        )
    raw_side = raw.with_name("acp_state_" + raw.name[len("model_"):]) if m else None
    side = raw_side.resolve() if raw_side is not None else rp.with_name("acp_state_" + rp.name[len("model_"):])
    for label, p_raw, p_res in (("model", raw, rp), ("sidecar", raw_side, side)):
        if p_raw is None:
            errs.append("sidecar name could not be derived")
            continue
        sym = _symlink_component_under(p_raw, allowed_root_raw)
        if sym is not None:
            errs.append(f"{label} has symlink component under arm root: {sym}")
        try:
            p_res.relative_to(allowed_root)
        except (ValueError, OSError):
            errs.append(f"{label} escapes arm root {allowed_root}: {p_raw} -> {p_res}")
        if not p_res.is_file():
            errs.append(f"{label} missing: {p_res}")
    rec_doc, rec_src, rec_errs = _find_seg1_completion_record(arm, allowed_root)
    errs.extend(rec_errs)
    rec_flat: dict[str, Any] = {}
    if isinstance(rec_doc, dict):
        if rec_doc.get("schema_version") == "phase3b_seg1_complete_v1":
            rec_flat = rec_doc
        else:
            lrec = rec_doc.get("ledger_record") if isinstance(rec_doc.get("ledger_record"), dict) else {}
            rec_flat = dict(lrec)
            spec = rec_doc.get("spec") if isinstance(rec_doc.get("spec"), dict) else {}
            if spec.get("arm") != arm:
                errs.append(f"seg1 record arm {spec.get('arm')!r} != {arm!r}")
            if spec.get("mode") == "smoke":
                errs.append("seg1 record is a smoke run")
            if rec_doc.get("status") != "completed":
                errs.append(f"seg1 run_meta status {rec_doc.get('status')!r} != 'completed'")
        rec_arm = rec_flat.get("arm", rec_doc.get("arm"))
        if rec_arm != arm:
            errs.append(f"seg1 record arm {rec_arm!r} != {arm!r}")
        if int(rec_flat.get("exitcode", -1)) != 0:
            errs.append(f"seg1 record exitcode {rec_flat.get('exitcode')!r} != 0")
        if rec_flat.get("validation_ok") is not True:
            errs.append(f"seg1 record validation_ok {rec_flat.get('validation_ok')!r} != True")
        if rec_flat.get("status") != "completed":
            errs.append(f"seg1 record status {rec_flat.get('status')!r} != 'completed'")
        if rec_flat.get("interrupted_signal") not in (None, 0):
            errs.append(f"seg1 record interrupted_signal {rec_flat.get('interrupted_signal')!r}")
        if int(rec_flat.get("checkpoint_iter", resume_iter)) != resume_iter:
            errs.append(f"seg1 record checkpoint_iter {rec_flat.get('checkpoint_iter')!r} != {resume_iter}")
        rec_m_sha = rec_flat.get("model_sha256")
        rec_s_sha = rec_flat.get("sidecar_sha256")
        if not isinstance(rec_m_sha, str) or len(rec_m_sha) != 64:
            errs.append(f"seg1 record missing valid model_sha256: {rec_m_sha!r}")
        if not isinstance(rec_s_sha, str) or len(rec_s_sha) != 64:
            errs.append(f"seg1 record missing valid sidecar_sha256: {rec_s_sha!r}")
        for label, key, p_res in (("model", "model_path", rp), ("sidecar", "sidecar_path", side)):
            rec_p = rec_flat.get(key)
            if rec_p is not None:
                try:
                    if Path(str(rec_p)).resolve() != p_res:
                        errs.append(f"seg1 record {key}={rec_p!r} does not match resume file {p_res}")
                except OSError:
                    pass
        actual_m_sha = sha256_file(rp) if rp.is_file() else None
        actual_s_sha = sha256_file(side) if side.is_file() else None
        if isinstance(rec_m_sha, str) and actual_m_sha is not None and actual_m_sha != rec_m_sha:
            errs.append(f"model SHA-256 {actual_m_sha} != recorded seg1 {rec_m_sha}")
        if isinstance(rec_s_sha, str) and actual_s_sha is not None and actual_s_sha != rec_s_sha:
            errs.append(f"sidecar SHA-256 {actual_s_sha} != recorded seg1 {rec_s_sha}")
    # model checkpoint iteration == 2000
    if rp.is_file():
        try:
            import torch

            m_ck = torch.load(rp, map_location="cpu", weights_only=False)
            m_iter = m_ck.get("iter") if isinstance(m_ck, dict) else None
            if m_iter is None or int(m_iter) != resume_iter:
                errs.append(f"model checkpoint iter {m_iter!r} != resume iteration {resume_iter}")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"cannot load model checkpoint for iteration check: {type(exc).__name__}: {exc}")
    return {
        "ok": len(errs) == 0,
        "errors": errs,
        "seg1_record_path": rec_src,
        "resume_iter": resume_iter,
        "checkpoint": str(rp),
        "sidecar": str(side),
        "model_sha256": sha256_file(rp) if rp.is_file() else None,
        "sidecar_sha256": sha256_file(side) if side.is_file() else None,
    }


def resolve_resume_from(arm: str, path: Path) -> str:
    p = Path(path).expanduser().resolve()
    if p.is_file():
        return str(p)
    if not p.is_dir():
        raise ValueError(f"--resume-from does not exist: {p}")
    preferred = p / "model_2000.pt"
    if preferred.is_file():
        return str(preferred)
    cands = [m for m in p.rglob("model_*.pt") if re.match(r"^model_(\d+)\.pt$", m.name)]
    if not cands:
        raise ValueError(f"--resume-from found no model_*.pt under {p}")
    cands.sort(key=lambda m: (int(re.match(r"^model_(\d+)\.pt$", m.name).group(1)), m.stat().st_mtime))
    return str(cands[-1])


# ---------------------------------------------------------------------------
# Spec construction
# ---------------------------------------------------------------------------
def build_spec(args, arm: str | None = None, *, overrides: dict | None = None) -> dict[str, Any]:
    ov = dict(overrides or {})
    arm = arm or args.arm
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected {tuple(ARMS)}")
    ac = ARMS[arm]
    modality = ac["modality"]
    task = ac["task"]
    seed = int(ov.get("seed", ac["seed"]))
    if seed != int(ac["seed"]):
        raise ValueError(f"Phase 3B arm {arm} locks training seed={ac['seed']}, got {seed}")
    cli_seed = getattr(args, "seed", None)
    if cli_seed is not None and int(cli_seed) != seed:
        raise ValueError(f"--seed {cli_seed} != locked arm seed {seed}")

    num_envs = int(ov.get("num_envs", getattr(args, "num_envs", FORMAL_DEFAULTS["num_envs"])))
    wm_batch = int(ov.get("wm_batch", getattr(args, "wm_batch", FORMAL_DEFAULTS["wm_batch"])))
    wm_batches = int(ov.get("wm_batches", getattr(args, "wm_batches", FORMAL_DEFAULTS["wm_batches"])))
    pi_batch = int(ov.get("pi_batch", getattr(args, "pi_batch", FORMAL_DEFAULTS["pi_batch"])))
    mode = ov.get("mode", getattr(args, "mode", "formal"))
    is_smoke = mode == "smoke"
    wm_only = int(ov.get(
        "wm_only_iters",
        getattr(args, "wm_only_iters", None) if getattr(args, "wm_only_iters", None) is not None else (5 if is_smoke else FORMAL_DEFAULTS["wm_only_iters"]),
    ))
    save_interval = int(ov.get("save_interval", getattr(args, "save_interval", FORMAL_DEFAULTS["save_interval"])))
    log_interval = int(ov.get("log_interval", getattr(args, "log_interval", FORMAL_DEFAULTS["log_interval"])))
    device = str(ov.get("device", getattr(args, "device", "cuda:0")))
    cuda_graph_policy = bool(ov.get("cuda_graph_policy", FORMAL_DEFAULTS["cuda_graph_policy"]))
    rwis_alpha = float(ac["rwis_alpha"])
    aux_weight = float(ac["aux_height_weight"])
    tag = str(ac["tag"])

    resume_ckpt = ov.get("resume_checkpoint", getattr(args, "resume_checkpoint", None))
    if resume_ckpt is None:
        rf = ov.get("resume_from", getattr(args, "resume_from", None))
        if rf:
            resume_ckpt = resolve_resume_from(arm, Path(rf))

    resume_iter = None
    resume_run_dir = None
    resume_ckpt_name = None
    resume_info = None
    if resume_ckpt:
        rp = Path(resume_ckpt).resolve()
        ok_iso, iso_err = validate_resume_path_isolation(arm, rp)
        if not ok_iso:
            raise ValueError(iso_err)
        m = re.match(r"^model_(\d+)\.pt$", rp.name)
        assert m is not None
        resume_iter = int(m.group(1))
        resume_run_dir = rp.parent
        resume_ckpt_name = rp.name
        side = rp.with_name("acp_state_" + rp.name[len("model_"):])
        resume_info = {"path": str(rp), "sidecar": str(side), "iter": resume_iter, "exists": rp.is_file(), "sidecar_exists": side.is_file()}

    max_iters_ov = ov.get("max_iters", getattr(args, "max_iters", None))
    if max_iters_ov is None:
        max_iters = FORMAL_DEFAULTS["max_iters_seg2"] if resume_iter is not None else FORMAL_DEFAULTS["max_iters_seg1"]
    else:
        max_iters = int(max_iters_ov)
    if not is_smoke:
        if resume_iter is None:
            if max_iters != FORMAL_DEFAULTS["max_iters_seg1"]:
                raise ValueError(f"formal seg1 must be 0->{FORMAL_DEFAULTS['max_iters_seg1']}, got max_iters={max_iters}")
        else:
            if resume_iter != FORMAL_DEFAULTS["max_iters_seg1"]:
                raise ValueError(f"formal seg2 resume must start from model_{FORMAL_DEFAULTS['max_iters_seg1']}.pt, got model_{resume_iter}.pt")
            if max_iters != FORMAL_DEFAULTS["max_iters_seg2"]:
                raise ValueError(f"formal seg2 must resume to {FORMAL_DEFAULTS['max_iters_seg2']}, got max_iters={max_iters}")
    if max_iters <= (resume_iter or 0):
        raise ValueError(f"--max-iters {max_iters} must exceed resume iter {resume_iter}")

    prev_iter = resume_iter if resume_iter is not None else 0
    phase_label = ("smoke" if is_smoke else "train") + (f"_resume_{prev_iter}_to_{max_iters}" if resume_iter is not None else f"_0_to_{max_iters}")
    run_name = f"{arm}_{phase_label}"
    exp_dir = Path(ov.get("experiment_dir", getattr(args, "experiment_dir", None) or (ROOT / ac["experiment_rel"]))).resolve()
    if not is_smoke:
        # D #10: formal Phase 3B arms lock EVERY matched-1024 default and the canonical arm output path.
        canonical_exp_dir = (ROOT / ac["experiment_rel"]).resolve()
        locked = {
            "num_envs": (num_envs, FORMAL_DEFAULTS["num_envs"]),
            "wm_batch": (wm_batch, FORMAL_DEFAULTS["wm_batch"]),
            "wm_batches": (wm_batches, FORMAL_DEFAULTS["wm_batches"]),
            "pi_batch": (pi_batch, FORMAL_DEFAULTS["pi_batch"]),
            "wm_only_iters": (wm_only, FORMAL_DEFAULTS["wm_only_iters"]),
            "save_interval": (save_interval, FORMAL_DEFAULTS["save_interval"]),
            "log_interval": (log_interval, FORMAL_DEFAULTS["log_interval"]),
            "cuda_graph_policy": (bool(cuda_graph_policy), bool(FORMAL_DEFAULTS["cuda_graph_policy"])),
            "aux_height_weight": (float(aux_weight), 1.0),
            "rwis_alpha": (float(rwis_alpha), 0.5),
        }
        bad_locked = {k: {"got": got, "locked": exp} for k, (got, exp) in locked.items() if got != exp}
        if bad_locked:
            raise ValueError(f"formal Phase 3B {arm} refuses overrides of locked matched-1024 defaults: {bad_locked}")
        if exp_dir != canonical_exp_dir:
            raise ValueError(f"formal Phase 3B {arm} locks experiment_dir={canonical_exp_dir}, got {exp_dir}")
    stamp = ov.get("meta_stamp") or datetime.now().strftime("%Y%m%d_%H%M%S")
    meta_dir = (ROOT / "artifacts/phase3b/T2_train/run_meta" / f"{run_name}_{stamp}").resolve()
    passive_dir = meta_dir / "passive"
    train_log = exp_dir / "train.log"

    cli = [
        sys.executable, "-u", "-m", "instinct_mj.scripts.acp.train_on_dataset", task,
        "--num-envs", str(num_envs),
        "--device", device,
        "--agent.seed", str(seed),
        "--agent.max-iterations", str(max_iters),
        "--agent.wm-only-iters", str(wm_only),
        "--agent.save-interval", str(save_interval),
        "--agent.log-interval", str(log_interval),
    ]
    if wm_batch != 2048:
        cli += ["--agent.wm-batch", str(wm_batch)]
    if wm_batches != 10:
        cli += ["--agent.wm-batches", str(wm_batches)]
    if pi_batch != 2048:
        cli += ["--agent.pi-batch", str(pi_batch)]
    if not cuda_graph_policy:
        cli += ["--agent.cuda-graph-policy", "False"]
    if aux_weight != 0.0:
        cli += ["--agent.aux-height-weight", f"{aux_weight}"]
    if resume_iter is not None:
        cli += ["--agent.resume", "True", "--agent.load-run", str(resume_run_dir), "--agent.load-checkpoint", resume_ckpt_name]

    env_overrides = {
        "HOME": str((ROOT / "tmp/home").resolve()),
        "ACP_DATASET": str(DATASET.resolve()),
        "PYTHONPATH_prefix": str(HOOK_DIR.resolve()),
        "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": str(seed),
        "PYTHONDONTWRITEBYTECODE": "1",
        "P3B_MODALITY": modality,
        "P3B_HOOK_PROFILE": "smoke" if is_smoke else "formal",
        "P1B_PASSIVE_DIR": str(passive_dir),
        "P1B_TAG": tag,
        "P1B_RWIS_ALPHA": f"{rwis_alpha:.1f}",
        "P1B_MOTION_SET": str(MOTION_SET.resolve()),
        "P1B_H0_PARAMS_DIR": str(H0_PARAMS_DIR.resolve()),
        "P1B_EXPECTED_ENVS": str(num_envs),
        "P1B_EXPECTED_MAX_ITERS": str(max_iters),
        "P1B_EXPECTED_WM_ONLY_ITERS": str(wm_only),
        "P1B_EXPECTED_SAVE_INTERVAL": str(save_interval),
        "P1B_EXPECTED_LOG_INTERVAL": str(log_interval),
        "P2A_EXPECTED_SEED": str(seed),
        "P2A_EXPECTED_WM_BATCH": str(wm_batch),
        "P2A_EXPECTED_WM_BATCHES": str(wm_batches),
        "P2A_EXPECTED_PI_BATCH": str(pi_batch),
        "P2A_EXPECTED_CUDA_GRAPH_POLICY": "1" if cuda_graph_policy else "0",
        "P3B_EXPECTED_AUX_HEIGHT_WEIGHT": f"{aux_weight:.1f}",
    }
    utd = float(num_envs) * 16.0 / (float(wm_batches) * float(wm_batch) * 8.0)
    return {
        "phase": PHASE,
        "orca_run_id": ORCA_RUN_ID,
        "arm": arm,
        "comparator": ac["comparator"],
        "modality": modality,
        "mode": mode,
        "task": task,
        "run_phase_label": phase_label,
        "run_name": run_name,
        "rwis_alpha": rwis_alpha,
        "aux_height_weight": aux_weight,
        "tag": tag,
        "seed": seed,
        "num_envs": num_envs,
        "wm_batch": wm_batch,
        "wm_batches": wm_batches,
        "pi_batch": pi_batch,
        "utd": utd,
        "wm_only_iters": wm_only,
        "max_iters": max_iters,
        "save_interval": save_interval,
        "log_interval": log_interval,
        "cuda_graph_policy": cuda_graph_policy,
        "device": device,
        "experiment_dir": str(exp_dir),
        "passive_dir": str(passive_dir),
        "meta_dir": str(meta_dir),
        "train_log": str(train_log),
        "ledger": str(DEFAULT_LEDGER.resolve()),
        "resume_checkpoint": resume_info,
        "cli": cli,
        "env_overrides": env_overrides,
        "hook_hashes": {
            "sitecustomize": sha256_file(HOOK_DIR / "sitecustomize.py"),
            "phase3b_depth_hook": sha256_file(HOOK_DIR / "phase3b_depth_hook.py"),
        },
        "config": {
            "task": task,
            "modality": modality,
            "num_envs": num_envs,
            "wm_batch": wm_batch,
            "wm_batches": wm_batches,
            "pi_batch": pi_batch,
            "utd": utd,
            "seed": seed,
            "max_iterations": max_iters,
            "wm_only_iters": wm_only,
            "save_interval": save_interval,
            "log_interval": log_interval,
            "cuda_graph_policy": cuda_graph_policy,
            "rwis_alpha": rwis_alpha,
            "aux_height_weight": aux_weight,
            "tag": tag,
            "motion_set_sha256": sha256_file(MOTION_SET),
        },
    }


# ---------------------------------------------------------------------------
# Config diff vs archived B42-D / B43-D params (only aux_height_weight differs)
# ---------------------------------------------------------------------------
def _find_archived_params(arm: str) -> Path:
    ac = ARMS[arm]
    base = ROOT / "experiments" / ac["comparator_phase"] / ac["comparator_arm"]
    cands = sorted(base.glob("logs/instinct_rl/g1AcpDepthTrackV1/*/params/agent.yaml"))
    import yaml

    for f in cands:
        try:
            with open(f, encoding="utf-8") as fr:
                a = yaml.safe_load(fr)
        except Exception:  # noqa: BLE001
            continue
        if int(a.get("max_iterations", -1)) == 2000 and int(a.get("seed", -1)) == int(ac["seed"]) and a.get("resume") is False:
            return f.parent
    # Fallback: any seg1 params directory for that arm/seed.
    for f in cands:
        try:
            with open(f, encoding="utf-8") as fr:
                a = yaml.safe_load(fr)
        except Exception:  # noqa: BLE001
            continue
        if int(a.get("max_iterations", -1)) == 2000 and int(a.get("seed", -1)) == int(ac["seed"]):
            return f.parent
    raise FileNotFoundError(f"no archived params for {ac['comparator']} under {base}")


def _canon_yaml(obj: Any) -> Any:
    import yaml

    return yaml.safe_load(yaml.safe_dump(obj, sort_keys=True))


def _rdiff(a: Any, b: Any, path: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append({"path": f"{path}/{k}", "runtime": "<MISSING>", "archived": b[k]})
            elif k not in b:
                out.append({"path": f"{path}/{k}", "runtime": a[k], "archived": "<MISSING>"})
            else:
                out.extend(_rdiff(a[k], b[k], f"{path}/{k}"))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": f"{path}.len", "runtime": len(a), "archived": len(b)})
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out.extend(_rdiff(x, y, f"{path}[{i}]"))
    elif type(a) is not type(b):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool) and float(a) == float(b)):
            out.append({"path": path, "runtime": a, "archived": b})
    elif a != b:
        out.append({"path": path, "runtime": a, "archived": b})
    return out


def build_config_diff_report(out_path: Path = DEFAULT_DIFF_OUT) -> dict[str, Any]:
    """Prove the D' config differs from archived B4x-D params ONLY in aux_height_weight (and runtime run-name suffix)."""
    os.environ["ACP_DATASET"] = str(DATASET)
    os.environ["HOME"] = str((ROOT / "tmp/home").resolve())
    import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1
    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks.registry import load_env_cfg, load_instinct_rl_cfg
    from instinct_mj.utils.dict import class_to_dict

    buf = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buf.path = str(DATASET)
    buf.metadata_yaml = str(DATASET / "metadata.yaml")

    report: dict[str, Any] = {
        "schema_version": "phase3b_config_diff_vs_archived_v1",
        "generated_at": now_iso(),
        "arms": {},
        "ok": True,
    }
    for arm in ARMS:
        ac = ARMS[arm]
        seed = int(ac["seed"])
        arch_dir = _find_archived_params(arm)
        import yaml

        with open(arch_dir / "agent.yaml", encoding="utf-8") as fr:
            arch_agent = yaml.safe_load(fr)
        with open(arch_dir / "env.yaml", encoding="utf-8") as fr:
            arch_env = yaml.safe_load(fr)

        c = load_instinct_rl_cfg(ac["task"])
        c.seed = seed
        c.wm_batch = FORMAL_DEFAULTS["wm_batch"]
        c.wm_batches = FORMAL_DEFAULTS["wm_batches"]
        c.pi_batch = FORMAL_DEFAULTS["pi_batch"]
        c.max_iterations = FORMAL_DEFAULTS["max_iters_seg1"]
        c.wm_only_iters = FORMAL_DEFAULTS["wm_only_iters"]
        c.save_interval = FORMAL_DEFAULTS["save_interval"]
        c.log_interval = FORMAL_DEFAULTS["log_interval"]
        c.aux_height_weight = float(ac["aux_height_weight"])
        rt_agent = _canon_yaml(class_to_dict(c))
        adiffs = _rdiff(rt_agent, arch_agent)
        allowed_agent, unexpected_agent = [], []
        for d in adiffs:
            p = d["path"]
            if p == "/aux_height_weight" and float(d["runtime"]) == float(ac["aux_height_weight"]) and d["archived"] == "<MISSING>":
                allowed_agent.append({**d, "reason": "I-R intervention: aux_height_weight 0.0 -> 1.0"})
            elif p == "/run_name" and isinstance(d["runtime"], str) and d["runtime"].startswith("supermimic") and d["archived"] == "supermimic":
                allowed_agent.append({**d, "reason": "runtime run_name suffix (CUDA_VISIBLE_DEVICES)"})
            else:
                unexpected_agent.append(d)

        e = load_env_cfg(ac["task"])
        e.seed = seed
        e.scene.num_envs = FORMAL_DEFAULTS["num_envs"]
        e.scene.terrain.env_spacing = e.scene.env_spacing
        e.scene.terrain.num_envs = FORMAL_DEFAULTS["num_envs"]
        rt_env = _canon_yaml(class_to_dict(e))
        ediffs = _rdiff(rt_env, arch_env)
        allowed_env, unexpected_env = [], []
        for d in ediffs:
            p = d["path"]
            if p.startswith("/scene/sensors") and p.endswith("/device") and d["runtime"] == "cpu" and str(d["archived"]).startswith("cuda"):
                allowed_env.append({**d, "reason": "archived env.yaml captured post env-construction device binding; env config identical"})
            else:
                unexpected_env.append(d)

        ok_arm = len(unexpected_agent) == 0 and len(unexpected_env) == 0 and len(allowed_agent) >= 1
        report["arms"][arm] = {
            "ok": ok_arm,
            "comparator": ac["comparator"],
            "archived_params_dir": str(arch_dir),
            "archived_agent_sha256": sha256_file(arch_dir / "agent.yaml"),
            "archived_env_sha256": sha256_file(arch_dir / "env.yaml"),
            "seed": seed,
            "aux_height_weight": float(ac["aux_height_weight"]),
            "agent_diff": {"allowed": allowed_agent, "unexpected": unexpected_agent},
            "env_diff": {"allowed": allowed_env, "unexpected": unexpected_env, "non_device_diff_count": len(unexpected_env)},
            "only_aux_height_weight_changed": bool(
                len(unexpected_agent) == 0 and len(unexpected_env) == 0
                and [d["path"] for d in allowed_agent if d["path"] == "/aux_height_weight"] == ["/aux_height_weight"]
            ),
        }
        report["ok"] = report["ok"] and ok_arm
    atomic_json(out_path, report)
    return report


# ---------------------------------------------------------------------------
# Preconditions & execution
# ---------------------------------------------------------------------------
def check_preconditions(
    spec: dict,
    *,
    execute: bool,
    _ledger_path_override: Path | None = None,
    _project_state_override: Path | None = None,
    _allow_test_ledger_path: bool = False,
    _repo_checker=check_pinned_repos_clean,
    _procs_fn=scan_training_procs,
    _apps_fn=gpu_compute_apps,
    _skip_disk_check: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    info: dict[str, Any] = {"ts": now_iso()}
    ps_path = _project_state_override if _project_state_override is not None else PROJECT_STATE
    led_path = _ledger_path_override if _ledger_path_override is not None else DEFAULT_LEDGER
    ok_ps, ps_errs, ps_info = BL.check_project_state_launchable(ps_path)
    info["project_state"] = ps_info
    if execute and not ok_ps:
        errors.extend(ps_errs)
    if spec["resume_checkpoint"] is not None:
        rchk = verify_resume_checkpoint_cpu(spec["arm"], Path(spec["resume_checkpoint"]["path"]))
        info["resume_check"] = rchk
        if not rchk["ok"]:
            errors.extend(rchk["errors"])
        if spec.get("mode") != "smoke" and int(spec["resume_checkpoint"].get("iter", -1)) == FORMAL_DEFAULTS["max_iters_seg1"]:
            prov = verify_seg2_resume_provenance(spec["arm"], Path(spec["resume_checkpoint"]["path"]))
            info["seg2_resume_provenance"] = prov
            if not prov["ok"]:
                errors.extend(prov["errors"])
    if execute:
        procs = _procs_fn()
        if procs:
            errors.append(f"active training/eval process detected: {procs[:2]}")
        apps = _apps_fn()
        if apps:
            errors.append(f"GPU busy or query error: {apps}")
        if not _skip_disk_check and disk_free_gib(ROOT) < 5.0:
            errors.append("disk free < 5 GiB")
        repo_errs = _repo_checker()
        info["repo_errors"] = repo_errs
        info["repo_clean"] = len(repo_errs) == 0
        if repo_errs:
            errors.extend(repo_errs)
        try:
            ih = git_cmd(ROOT / "InstinctMJ", "rev-parse", "HEAD")
            info["instinctmj_head"] = ih
            info["instinctmj_dirty_files"] = sorted({path for _status, path in git_status_entries(ROOT / "InstinctMJ")})
        except Exception:  # noqa: BLE001
            pass
        try:
            led = BL.load_ledger(led_path, project_state_path=ps_path, _allow_test_ledger_path=_allow_test_ledger_path)
            active_errs = BL.check_active_run_absent(led)
            if active_errs:
                errors.extend(active_errs)
            info["budget"] = BL.budget_snapshot(led)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ledger invalid: {exc}")
    return errors, info


def _hash_checkpoints(exp_dir: Path) -> dict[str, Any]:
    """Collect SHA-256 of saved model/sidecar pairs found in the newest run log dir."""
    out: dict[str, Any] = {"pairs": [], "log_dir": None}
    base = exp_dir / "logs/instinct_rl/g1AcpDepthTrackV1"
    if not base.is_dir():
        return out
    run_dirs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
    if not run_dirs:
        return out
    log_dir = run_dirs[-1]
    out["log_dir"] = str(log_dir)
    for model in sorted(log_dir.glob("model_*.pt"), key=lambda p: int(re.match(r"^model_(\d+)\.pt$", p.name).group(1))):
        side = model.with_name("acp_state_" + model.name[len("model_"):])
        rec = {
            "model": str(model), "sidecar": str(side),
            "model_bytes": model.stat().st_size,
            "model_sha256": sha256_file(model),
            "sidecar_exists": side.is_file(),
            "sidecar_bytes": side.stat().st_size if side.is_file() else None,
            "sidecar_sha256": sha256_file(side) if side.is_file() else None,
        }
        out["pairs"].append(rec)
    return out


def _read_json_if_file(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            doc = load_json(path)
            if isinstance(doc, dict):
                return doc
    except Exception:  # noqa: BLE001
        pass
    return None


def train_budget_review(
    led_path: Path,
    ps_path: Path,
    spec: dict[str, Any],
    *,
    t_start: float,
    passive_dir: Path,
    meta_dir: Path,
    current_iter: int | None = None,
    milestone: str = "boundary",
    run_id: str | None = None,
    allow_test_ledger_path: bool = False,
) -> dict[str, Any]:
    """Cumulative Stage 3-1 budget review at formal boundaries / first policy graph (advisory only, no auto-shutdown).

    R3 P1 #8: when ``run_id`` is ALREADY present in the ledger runs (i.e. the final review runs after
    ``append_run``), its elapsed time is not added a second time (``incremental_elapsed_h = 0``).
    """
    now = time.time()
    elapsed_s = max(0.0, now - float(t_start))
    used_s = 0.0
    prior_h = 0.0
    ledger_snapshot = None
    led: dict[str, Any] | None = None
    try:
        led = BL.load_ledger(led_path, project_state_path=ps_path, _allow_test_ledger_path=allow_test_ledger_path)
        ledger_snapshot = BL.budget_snapshot(led)
        used_s = float(ledger_snapshot.get("phase3b_gpu_used_s", 0.0))
        prior_h = float(ledger_snapshot.get("prior_used_h", 0.0))
    except Exception as exc:  # noqa: BLE001
        ledger_snapshot = {"error": f"{type(exc).__name__}: {exc}"}
    total_iters = max(1, int(spec.get("max_iters", 1)))
    est_current_h = elapsed_s / 3600.0
    if current_iter is not None and current_iter > 0:
        est_current_h = max(est_current_h, (elapsed_s / float(current_iter)) * float(total_iters) / 3600.0)
    already_charged = False
    if run_id and isinstance(led, dict):
        try:
            already_charged = any(
                str(r.get("run_id", "")) == str(run_id) for r in (led.get("runs", []) or [])
            )
        except Exception:  # noqa: BLE001
            already_charged = False
    incremental_elapsed_h = 0.0 if already_charged else est_current_h
    evals_h = BUDGET_REVIEW_PLANNED_EVALS_S / 3600.0 if spec.get("mode") == "formal" else 0.0
    if spec.get("mode") == "formal":
        # projected Phase 3B GPU usage: recorded ledger usage + incremental (not-yet-charged) current run estimate
        # + remaining planned evals, floored at the planned base. Once appended, current elapsed is already in used_s.
        projected_phase3b_h = max(
            BUDGET_REVIEW_TOTAL_PLANNED_BASE_S / 3600.0,
            used_s / 3600.0 + incremental_elapsed_h + evals_h,
        )
    else:
        projected_phase3b_h = used_s / 3600.0 + incremental_elapsed_h
    planning = {}
    try:
        led2 = BL.load_ledger(led_path, project_state_path=ps_path, _allow_test_ledger_path=allow_test_ledger_path)
        planning = BL.check_planning_line(led2, projected_gpu_used_h=float(projected_phase3b_h), log=False)
    except Exception as exc:  # noqa: BLE001
        planning = {"error": f"{type(exc).__name__}: {exc}"}
    entry = {
        "schema_version": "phase3b_train_budget_review_v1",
        "ts": now_iso(),
        "ts_epoch": now,
        "phase": spec.get("run_phase_label"),
        "run_name": spec.get("run_name"),
        "run_id": run_id,
        "milestone": milestone,
        "observed_iter": current_iter,
        "elapsed_s": elapsed_s,
        "recorded_phase3b_gpu_used_s": used_s,
        "estimated_current_run_h": est_current_h,
        "current_run_already_charged": bool(already_charged),
        "incremental_elapsed_h": float(incremental_elapsed_h),
        "incremental_elapsed_s": float(incremental_elapsed_h * 3600.0),
        "planned_evals_s": float(evals_h * 3600.0),
        "projected_phase3b_gpu_h": float(projected_phase3b_h),
        "project_total_gpu_h_projected": prior_h + float(projected_phase3b_h),
        "planning_line_gpu_h": BL.STAGE3_1_PLANNING_LINE_GPU_H,
        "planning_line_exceeded_advisory": bool(planning.get("stage3_1_planning_line_exceeded", projected_phase3b_h > BL.STAGE3_1_PLANNING_LINE_GPU_H)),
        "action": "advisory_review_only_no_auto_shutdown",
        "planning_line_check": planning,
        "ledger_snapshot": ledger_snapshot,
    }
    try:
        meta_dir.mkdir(parents=True, exist_ok=True)
        with open(meta_dir / "budget_review.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str, allow_nan=False) + "\n")
        atomic_json(meta_dir / "budget_review_latest.json", entry)
    except Exception as exc:  # noqa: BLE001
        entry["persist_error"] = f"{type(exc).__name__}: {exc}"
    if entry["planning_line_exceeded_advisory"]:
        print(
            f"[P3B_TRAIN] BUDGET REVIEW WARNING milestone={milestone} it={current_iter} "
            f"projected_phase3b={projected_phase3b_h:.4f}h > {BL.STAGE3_1_PLANNING_LINE_GPU_H:.1f}h (advisory only; rental not auto-shutdown)",
            flush=True,
        )
    else:
        print(
            f"[P3B_TRAIN] budget review milestone={milestone} it={current_iter} projected_phase3b={projected_phase3b_h:.4f}h",
            flush=True,
        )
    return entry


def verify_completion_evidence(
    spec: dict,
    *,
    rc: int,
    sigkill_sent: bool,
    t_start: float,
    exp_dir: Path,
    passive_dir: Path,
) -> dict[str, Any]:
    """D #10 current-run completion evidence: exit 0, freshly written model/sidecar at max_iters,
    valid checkpoint pair, and hook summary completed without fatal alert or interrupt."""
    from datetime import datetime as _dt

    errs: list[str] = []
    max_iters = int(spec["max_iters"])
    if rc != 0:
        errs.append(f"exitcode={rc} != 0")
    if sigkill_sent:
        errs.append("supervisor sent SIGKILL")
    run_dir = None
    base = exp_dir / "logs/instinct_rl/g1AcpDepthTrackV1"
    if base.is_dir():
        dirs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if dirs:
            run_dir = dirs[-1]
    model_p = side_p = None
    if run_dir is None:
        errs.append(f"no run log dir under {base}")
    else:
        model_p = run_dir / f"model_{max_iters}.pt"
        side_p = run_dir / f"acp_state_{max_iters}.pt"
        for label, p in (("model", model_p), ("sidecar", side_p)):
            if not p.is_file():
                errs.append(f"expected {label} missing: {p}")
                continue
            st = p.stat()
            if st.st_size <= 0:
                errs.append(f"expected {label} empty: {p}")
            if st.st_mtime < t_start - 2.0:
                errs.append(f"expected {label} not freshly written (mtime {st.st_mtime:.3f} < run start {t_start:.3f}): {p}")
        if model_p.is_file() and side_p.is_file():
            try:
                import torch

                mck = torch.load(model_p, map_location="cpu", weights_only=False)
                if not isinstance(mck, dict) or int(mck.get("iter", -1)) != max_iters:
                    errs.append(f"model_{max_iters}.pt iter={mck.get('iter') if isinstance(mck, dict) else type(mck).__name__} != {max_iters}")
                sck = torch.load(side_p, map_location="cpu", weights_only=False)
                if not isinstance(sck, dict):
                    errs.append("sidecar is not a dict")
                else:
                    if int(sck.get("iteration", -1)) != max_iters:
                        errs.append(f"sidecar iteration={sck.get('iteration')!r} != {max_iters}")
                    for req_k in ("wm", "opt_wm", "latent_dec", "height_head"):
                        if req_k not in sck or sck[req_k] is None:
                            errs.append(f"sidecar missing required key {req_k!r}")
                    cfg = sck.get("cfg") if isinstance(sck.get("cfg"), dict) else {}
                    if abs(float(cfg.get("aux_height_weight", -1.0)) - float(spec["aux_height_weight"])) > 1e-12:
                        errs.append(f"sidecar cfg aux_height_weight {cfg.get('aux_height_weight')!r} != {spec['aux_height_weight']}")
                    if int(cfg.get("seed", -1)) != int(spec["seed"]):
                        errs.append(f"sidecar cfg seed {cfg.get('seed')!r} != {spec['seed']}")
            except Exception as exc:  # noqa: BLE001
                errs.append(f"cannot load checkpoint pair ({type(exc).__name__}): {exc}")
    summary_p = passive_dir / "summary.json"
    summary: dict[str, Any] = {}
    if not summary_p.is_file():
        errs.append(f"hook summary missing: {summary_p}")
    else:
        try:
            summary = load_json(summary_p)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"cannot read hook summary: {type(exc).__name__}: {exc}")
            summary = {}
        if isinstance(summary, dict) and summary:
            if summary.get("status") != "completed":
                errs.append(f"hook summary status={summary.get('status')!r} != 'completed'")
            if summary.get("interrupt") is not None:
                errs.append(f"hook summary interrupted: {summary.get('interrupt')!r}")
            if summary.get("error") not in (None, ""):
                errs.append(f"hook summary error={summary.get('error')!r}")
            counts = summary.get("counts") if isinstance(summary.get("counts"), dict) else {}
            wm_ok = int(counts.get("wm_ok", 0))
            if wm_ok <= 0:
                errs.append(f"hook summary wm_ok={wm_ok} <= 0")
            if int(counts.get("wm_full_finite_checks", 0)) != wm_ok:
                errs.append(
                    f"hook summary wm_full_finite_checks={counts.get('wm_full_finite_checks')} != wm_ok={wm_ok}"
                )
            acc = summary.get("ac_actor_end_unchanged")
            if not isinstance(acc, dict) or acc.get("ok") is not True:
                errs.append(f"hook summary ac_actor_end_unchanged missing/not ok: {acc!r}")
    alert_json = passive_dir / "ALERT.json"
    if alert_json.exists():
        errs.append(f"hook fatal alert present: {alert_json}")
    alerts_jsonl = passive_dir / "alerts.jsonl"
    if alerts_jsonl.is_file() and alerts_jsonl.stat().st_size > 0:
        errs.append("hook alerts.jsonl non-empty")
    return {
        "ok": len(errs) == 0,
        "errors": errs,
        "run_dir": str(run_dir) if run_dir else None,
        "model": str(model_p) if model_p else None,
        "sidecar": str(side_p) if side_p else None,
        "summary_status": summary.get("status") if isinstance(summary, dict) else None,
        "summary_counts": summary.get("counts") if isinstance(summary, dict) else None,
    }


class _LauncherSignal(Exception):
    pass


def _send_group_signal(proc, pgid: int | None, sig: int) -> None:
    try:
        if pgid is not None:
            os.killpg(pgid, sig)
        else:
            proc.send_signal(sig)
    except OSError:
        pass


def _finalize_train_ledger_and_registration(
    rec: dict[str, Any],
    *,
    validation_ok: bool,
    spec: dict[str, Any],
    led_path: Path,
    ps_path: Path,
    meta_dir: Path,
    run_id: str,
    allow_test_ledger_path: bool,
    register_checkpoint_fn=None,
) -> tuple[bool, dict[str, Any]]:
    """Fail-closed accounting: register frozen checkpoint (formal) and append attempt under expected owner.

    On any registration/append failure: persist a recoverable pending-charge JSON, mark rec accounting_error,
    withhold completion markers (handled by caller), and retain active_run ownership (status ACCOUNTING_ERROR).
    """
    rec["attempt_id"] = run_id
    accounting_errors: list[str] = []
    reg_ok = True
    registration_requested = bool(
        validation_ok and spec.get("mode") == "formal"
        and (not allow_test_ledger_path or register_checkpoint_fn is not None)
        and rec.get("model_sha256") and rec.get("sidecar_sha256")
    )
    if registration_requested:
        try:
            register_fn = register_checkpoint_fn or BL.register_frozen_checkpoint
            reg = register_fn(
                ROOT / "artifacts/phase3b/T2_train/frozen_checkpoints_p3b.json",
                arm=spec["arm"],
                train_seed=int(spec["seed"]),
                aux_height_weight=float(spec["aux_height_weight"]),
                model_path=Path(rec["model_path"]),
                sidecar_path=Path(rec["sidecar_path"]),
            )
            rec["frozen_lock_registration"] = {k: v for k, v in reg.items() if k != "entry"}
        except Exception as reg_exc:  # noqa: BLE001
            reg_ok = False
            rec["frozen_lock_registration"] = {"ok": False, "error": f"{type(reg_exc).__name__}: {reg_exc}"}
            accounting_errors.append(f"frozen_lock_registration_failed: {type(reg_exc).__name__}: {reg_exc}")
    ledger_appended = False
    if reg_ok:
        rec["accounting_ok"] = True
        rec["ledger_appended"] = True
        try:
            BL.append_run(
                led_path, rec, project_state_path=ps_path, clear_active_if_run_id=run_id,
                expected_owner_run_id=run_id, _allow_test_ledger_path=allow_test_ledger_path,
            )
            ledger_appended = True
        except Exception as fin_exc:  # noqa: BLE001
            rec["accounting_ok"] = False
            rec["ledger_appended"] = False
            accounting_errors.append(f"ledger_append_failed: {type(fin_exc).__name__}: {fin_exc}")
    accounting_ok = bool(reg_ok and ledger_appended)
    rec["accounting_ok"] = accounting_ok
    rec["ledger_appended"] = ledger_appended
    if not accounting_ok:
        rec["validation_ok"] = False
        if rec.get("status") == "completed":
            rec["status"] = "accounting_error"
        rec["accounting_errors"] = accounting_errors
        rec["completion_markers_withheld"] = True
        try:
            pending_path = BL.write_pending_charge(
                meta_dir, run_id, rec, error=" | ".join(accounting_errors), owner_run_id=run_id,
                extra={"attempt_id": run_id, "active_run_retained": True, "ledger_appended": ledger_appended},
            )
            rec["pending_charge_path"] = str(pending_path)
        except Exception as p_exc:  # noqa: BLE001
            rec["pending_charge_error"] = f"{type(p_exc).__name__}: {p_exc}"
        try:
            BL.update_run_slot(
                led_path, run_id=run_id,
                updates={
                    "status": "ACCOUNTING_ERROR",
                    "accounting_error": " | ".join(accounting_errors),
                    "pending_charge_path": rec.get("pending_charge_path"),
                    "validation_ok": False,
                },
                project_state_path=ps_path, enforce_owner=True,
                _allow_test_ledger_path=allow_test_ledger_path,
            )
        except Exception:  # noqa: BLE001
            pass
        print(
            f"[P3B_TRAIN] CRITICAL accounting failure (active_run retained, pending charge persisted): "
            f"{' | '.join(accounting_errors)}",
            flush=True,
        )
    return accounting_ok, rec


def execute_run(
    args,
    spec: dict,
    *,
    _ledger_path_override: Path | None = None,
    _project_state_override: Path | None = None,
    _allow_test_ledger_path: bool = False,
    _popen_fn=subprocess.Popen,
    _gpu_apps_fn=gpu_compute_apps,
    _process_checker=scan_training_procs,
    _wall_cap_override: float | None = None,
    _sigint_at_override: float | None = None,
    _sigkill_at_override: float | None = None,
    _poll_s_override: float | None = None,
    _skip_completion_evidence: bool = False,
    _register_checkpoint_fn=None,
) -> int:
    exp_dir = Path(spec["experiment_dir"])
    meta_dir = Path(spec["meta_dir"])
    passive_dir = Path(spec["passive_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    passive_dir.mkdir(parents=True, exist_ok=True)

    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES" and not k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE", "A831_", "P3B_", "P2B_", "P3A_"))}
    for k, v in spec["env_overrides"].items():
        if k == "PYTHONPATH_prefix":
            continue
        env[k] = str(v)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{HOOK_DIR}:{prev_pp}" if prev_pp else str(HOOK_DIR)

    led_path = _ledger_path_override if _ledger_path_override is not None else Path(spec["ledger"])
    ps_path = _project_state_override if _project_state_override is not None else PROJECT_STATE
    t_start = time.time()
    t_start_iso = now_iso()
    wall_cap = float(_wall_cap_override if _wall_cap_override is not None else (args.wall_cap_s or FORMAL_DEFAULTS["wall_cap_s"]))
    run_meta_path = meta_dir / "run_meta.json"
    run_id = f"{spec['run_name']}_{int(t_start)}_{secrets.token_hex(3)}"

    # P0 #1: reserve the exclusive GPU slot under flock BEFORE spawning any child GPU process.
    try:
        BL.reserve_gpu_slot(
            led_path,
            run_id=run_id,
            record={
                "kind": "train",
                "run_name": spec["run_name"],
                "attempt_id": run_id,
                "arm": spec["arm"],
                "modality": spec["modality"],
                "phase": spec["run_phase_label"],
                "mode": spec["mode"],
                "start_iso": t_start_iso,
                "start_epoch": t_start,
                "experiment_dir": str(exp_dir),
                "meta_dir": str(meta_dir),
                "passive_dir": str(passive_dir),
                "train_log": spec["train_log"],
            },
            project_state_path=ps_path,
            require_running=True,
            check_gpu_apps=True,
            gpu_apps_fn=_gpu_apps_fn,
            process_checker=_process_checker,
            pid=os.getpid(),
            _allow_test_ledger_path=_allow_test_ledger_path,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[P3B_TRAIN] REFUSE: {type(exc).__name__}: {exc}", flush=True)
        return 3

    proc = None
    pgid = None
    rc: int | None = None
    sigint_sent = False
    sigkill_sent = False
    timed_out = False
    interrupted_signal: int | None = None
    error_msg: str | None = None
    reap_error: str | None = None
    retain_active = False
    ckpt_hashes: dict[str, Any] = {"pairs": [], "log_dir": None}
    evidence: dict[str, Any] = {"ok": False, "errors": ["run did not complete"]}
    rec: dict[str, Any] = {}
    old_handlers: dict[int, Any] = {}
    cancel = {"signum": None}

    def _on_signal(signum, frame):
        # Deferred cancellation: never raise asynchronously mid-spawn; flag only.
        if cancel["signum"] is None:
            cancel["signum"] = int(signum)
            print(f"[P3B_TRAIN] signal {signum} received: deferred cancellation (handler stays active through cleanup)", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
        except Exception:  # noqa: BLE001
            pass

    reviewed_boundaries: set[Any] = set()
    last_seen_it: int | None = None

    def _budget_review(milestone: str, cur_iter: int | None) -> None:
        try:
            train_budget_review(
                led_path, ps_path, spec, t_start=t_start, passive_dir=passive_dir, meta_dir=meta_dir,
                current_iter=cur_iter, milestone=milestone, run_id=run_id,
                allow_test_ledger_path=_allow_test_ledger_path,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[P3B_TRAIN] budget review failed ({milestone}): {type(exc).__name__}: {exc}", flush=True)

    try:
        try:
            with open(spec["train_log"], "ab") as log_f:
                proc = _popen_fn(
                    spec["cli"], cwd=str(exp_dir), env=env, stdin=subprocess.DEVNULL,
                    stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
                )
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = proc.pid
            # Publish attempt_id and child pid under the same run owner immediately after spawn.
            BL.update_run_slot(
                led_path, run_id=run_id,
                updates={
                    "attempt_id": run_id, "pid": proc.pid, "child_pid": proc.pid,
                    "status": "RUNNING", "spawned_at": now_iso(),
                },
                project_state_path=ps_path, require_running=False, enforce_owner=True,
                _allow_test_ledger_path=_allow_test_ledger_path,
            )
            atomic_json(run_meta_path, {
                "schema_version": "phase3b_train_run_meta_v1",
                "phase": PHASE,
                "orca_run_id": ORCA_RUN_ID,
                "run_id": run_id,
                "attempt_id": run_id,
                "arm": spec["arm"],
                "seed": spec["seed"],
                "mode": spec["mode"],
                "spec": spec,
                "pid": proc.pid,
                "supervisor_pid": os.getpid(),
                "train_log": spec["train_log"],
                "passive_dir": str(passive_dir),
                "start_iso": t_start_iso,
                "start_epoch": t_start,
                "status": "running",
            })
            if cancel["signum"] is not None:
                interrupted_signal = int(cancel["signum"])
                error_msg = f"launcher signal {interrupted_signal} (deferred at spawn)"
            else:
                if _sigint_at_override is not None:
                    sigint_at = float(_sigint_at_override)
                else:
                    sigint_at = max(0.0, wall_cap - min(90.0, 0.2 * wall_cap))
                if _sigkill_at_override is not None:
                    sigkill_at = float(_sigkill_at_override)
                else:
                    sigkill_at = wall_cap + min(60.0, max(0.5, 0.2 * wall_cap))
                if _poll_s_override is not None:
                    poll_s = float(_poll_s_override)
                else:
                    poll_s = 2.0 if wall_cap >= 120 else min(0.2, max(0.02, wall_cap / 10.0))
                max_iters = int(spec["max_iters"])
                while proc.poll() is None:
                    if cancel["signum"] is not None:
                        interrupted_signal = int(cancel["signum"])
                        error_msg = f"launcher signal {interrupted_signal}"
                        break
                    el = time.time() - t_start
                    if el >= sigint_at and not sigint_sent:
                        sigint_sent = True
                        _send_group_signal(proc, pgid, signal.SIGINT)
                    if el >= sigkill_at and not sigkill_sent:
                        sigkill_sent = True
                        _send_group_signal(proc, pgid, signal.SIGKILL)
                    if spec.get("mode") == "formal":
                        try:
                            latest = _read_json_if_file(passive_dir / "metrics_latest.json") or _read_json_if_file(passive_dir / "summary.json") or {}
                            cur_it = latest.get("iter")
                            if isinstance(cur_it, int) and not isinstance(cur_it, bool):
                                prev_it = last_seen_it if last_seen_it is not None else cur_it
                                for b in FORMAL_BOUNDARIES:
                                    if prev_it < b <= cur_it and b <= max_iters and b not in reviewed_boundaries:
                                        reviewed_boundaries.add(b)
                                        _budget_review(f"iter_{b}", cur_it)
                                last_seen_it = cur_it
                                if (
                                    "first_policy_graph" not in reviewed_boundaries
                                    and (passive_dir / "first_policy_update.json").is_file()
                                ):
                                    reviewed_boundaries.add("first_policy_graph")
                                    _budget_review("first_policy_graph", cur_it)
                        except Exception:  # noqa: BLE001
                            pass
                    time.sleep(poll_s)
                if interrupted_signal is None and error_msg is None:
                    rc = proc.wait()
        except BaseException as exc:  # noqa: BLE001
            if error_msg is None:
                error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        # Keep signal handlers active through reap/charge/finalization; restore only at the very end.
        try:
            if proc is not None:
                try:
                    grace = min(10.0, max(0.5, 0.25 * wall_cap))
                    rc = BL.reap_process_group(proc, pgid, grace_s=grace)
                except BL.ProcessGroupReapError as reap_exc:
                    # R4 P0 #1a: retain IMMEDIATELY before any other call; never poll fallibly here.
                    retain_active = True
                    reap_error = str(reap_exc)
                    error_msg = (error_msg + "; " if error_msg else "") + f"reap_unverified: {reap_error}"
                    if rc is None:
                        rc = reap_exc.leader_returncode
                except Exception as re_exc:  # noqa: BLE001
                    retain_active = True
                    reap_error = f"{type(re_exc).__name__}: {re_exc}"
                    error_msg = (error_msg + "; " if error_msg else "") + f"reap_failed: {reap_error}"
                    if rc is None:
                        rc = getattr(re_exc, "leader_returncode", None)
            if interrupted_signal is None and cancel["signum"] is not None:
                interrupted_signal = int(cancel["signum"])
                if error_msg is None:
                    error_msg = f"launcher signal {interrupted_signal}"
            t_end = time.time()
            if interrupted_signal is not None:
                timed_out = False
            elif sigint_sent or sigkill_sent:
                timed_out = True
            try:
                ckpt_hashes = _hash_checkpoints(exp_dir) if exp_dir.is_dir() else {"pairs": [], "log_dir": None}
            except Exception:  # noqa: BLE001
                ckpt_hashes = {"pairs": [], "log_dir": None}
            if _skip_completion_evidence:
                evidence = {
                    "ok": (rc == 0 and error_msg is None and not sigkill_sent and not timed_out and interrupted_signal is None),
                    "errors": [] if rc == 0 else [f"exitcode={rc}"],
                }
            elif rc == 0 and error_msg is None and not sigkill_sent and not timed_out and interrupted_signal is None:
                try:
                    evidence = verify_completion_evidence(
                        spec, rc=int(rc), sigkill_sent=sigkill_sent, t_start=t_start, exp_dir=exp_dir, passive_dir=passive_dir,
                    )
                except Exception as ev_exc:  # noqa: BLE001
                    evidence = {"ok": False, "errors": [f"completion evidence check failed: {type(ev_exc).__name__}: {ev_exc}"]}
            else:
                errs_ev = []
                if rc != 0:
                    errs_ev.append(f"exitcode={rc}")
                if error_msg:
                    errs_ev.append(error_msg)
                if timed_out:
                    errs_ev.append("timeout")
                if interrupted_signal is not None:
                    errs_ev.append(f"interrupted_signal={interrupted_signal}")
                evidence = {"ok": False, "errors": errs_ev}
            validation_ok = bool(
                evidence.get("ok") is True and rc == 0 and not sigkill_sent and not timed_out
                and interrupted_signal is None and error_msg is None and reap_error is None
            )
            wall = max(0.0, t_end - t_start)
            if reap_error is not None:
                status = "reap_unverified"
            else:
                status = "completed" if validation_ok else ("timeout" if timed_out else ("interrupted" if interrupted_signal is not None else "error"))
            max_iters = int(spec["max_iters"])
            model_info = next(
                (p for p in ckpt_hashes.get("pairs", []) if Path(p["model"]).name == f"model_{max_iters}.pt"),
                None,
            )
            rec = {
                "run_id": run_id,
                "attempt_id": run_id,
                "kind": "train",
                "run_name": spec["run_name"],
                "arm": spec["arm"],
                "comparator": spec["comparator"],
                "modality": spec["modality"],
                "task": spec["task"],
                "mode": "smoke" if spec["mode"] == "smoke" else "formal",
                "phase": spec["run_phase_label"],
                "seed": spec["seed"],
                "rwis_alpha": spec["rwis_alpha"],
                "aux_height_weight": spec["aux_height_weight"],
                "start_iso": t_start_iso,
                "end_iso": now_iso(),
                "start_epoch": t_start,
                "end_epoch": t_end,
                "wall_s": wall,
                "exitcode": int(rc) if rc is not None else -1,
                "status": status,
                "sigint_sent": sigint_sent,
                "sigkill_sent": sigkill_sent,
                "timed_out": timed_out,
                "interrupted_signal": interrupted_signal,
                "error": error_msg,
                "reap_error": reap_error,
                "elapsed_s": wall,
                "pgid": pgid,
                "pid": proc.pid if proc is not None else None,
                "launcher_pid": os.getpid(),
                "experiment_dir": str(exp_dir),
                "passive_dir": str(passive_dir),
                "meta_dir": str(meta_dir),
                "train_log": spec["train_log"],
                "resumed_from": spec["resume_checkpoint"],
                "checkpoint_iter": max_iters,
                "model_path": model_info["model"] if model_info else (evidence.get("model") if isinstance(evidence, dict) else None),
                "sidecar_path": model_info["sidecar"] if model_info else (evidence.get("sidecar") if isinstance(evidence, dict) else None),
                "model_sha256": model_info["model_sha256"] if model_info else None,
                "sidecar_sha256": model_info["sidecar_sha256"] if model_info else None,
                "checkpoint_hashes": ckpt_hashes,
                "completion_evidence": {
                    "ok": bool(evidence.get("ok")),
                    "errors": evidence.get("errors", []),
                    "run_dir": evidence.get("run_dir"),
                    "model": evidence.get("model"),
                    "sidecar": evidence.get("sidecar"),
                    "summary_status": evidence.get("summary_status"),
                    "summary_counts": evidence.get("summary_counts"),
                },
                "validation_ok": validation_ok,
            }
            if reap_error is not None:
                # R3 P0 #1: group not confirmed gone -> withhold ALL completion markers, keep active_run
                # retained as REAP_UNVERIFIED, persist a recoverable pending charge, never register/append/clear.
                rec["validation_ok"] = False
                rec["status"] = "reap_unverified"
                rec["accounting_ok"] = False
                rec["ledger_appended"] = False
                rec["completion_markers_withheld"] = True
                rec["reap_error"] = reap_error
                rec["retain_active"] = True
                retain_active = True
                accounting_ok = False
                try:
                    pending_path = BL.write_pending_charge(
                        meta_dir, run_id, rec, error=f"reap_unverified: {reap_error}", owner_run_id=run_id,
                        extra={
                            "pid": rec.get("pid"), "pgid": pgid, "elapsed_s": wall,
                            "reap_error": reap_error, "active_run_retained": True, "status": "REAP_UNVERIFIED",
                        },
                    )
                    rec["pending_charge_path"] = str(pending_path)
                except Exception as p_exc:  # noqa: BLE001
                    rec["pending_charge_error"] = f"{type(p_exc).__name__}: {p_exc}"
                try:
                    BL.update_run_slot(
                        led_path, run_id=run_id,
                        updates={
                            "status": "REAP_UNVERIFIED", "attempt_id": run_id, "pid": rec.get("pid"),
                            "child_pid": rec.get("pid"), "pgid": pgid, "reap_error": reap_error,
                            "pending_charge_path": rec.get("pending_charge_path"), "validation_ok": False,
                        },
                        project_state_path=ps_path, enforce_owner=True,
                        _allow_test_ledger_path=_allow_test_ledger_path,
                    )
                except Exception:  # noqa: BLE001
                    pass
                print(
                    f"[P3B_TRAIN] CRITICAL reap unverified (active_run retained, completion markers withheld): {reap_error}",
                    flush=True,
                )
            else:
                accounting_ok, rec = _finalize_train_ledger_and_registration(
                    rec,
                    validation_ok=validation_ok,
                    spec=spec,
                    led_path=led_path,
                    ps_path=ps_path,
                    meta_dir=meta_dir,
                    run_id=run_id,
                    allow_test_ledger_path=_allow_test_ledger_path,
                    register_checkpoint_fn=_register_checkpoint_fn,
                )
            try:
                atomic_json(meta_dir / "run_record.json", rec)
            except Exception:  # noqa: BLE001
                pass
            try:
                atomic_json(run_meta_path, {
                    "schema_version": "phase3b_train_run_meta_v1",
                    "phase": PHASE,
                    "orca_run_id": ORCA_RUN_ID,
                    "run_id": run_id,
                    "attempt_id": run_id,
                    "arm": spec["arm"],
                    "seed": spec["seed"],
                    "mode": spec["mode"],
                    "spec": spec,
                    "pid": rec["pid"],
                    "supervisor_pid": os.getpid(),
                    "train_log": spec["train_log"],
                    "passive_dir": str(passive_dir),
                    "start_iso": t_start_iso,
                    "end_iso": rec["end_iso"],
                    "wall_s": wall,
                    "exitcode": rec["exitcode"],
                    "status": rec["status"],
                    "validation_ok": bool(rec.get("validation_ok") and accounting_ok),
                    "accounting_ok": accounting_ok,
                    "reap_error": reap_error,
                    "pending_charge_path": rec.get("pending_charge_path"),
                    "active_run_retained": bool(not accounting_ok or retain_active),
                    "retain_active": bool(retain_active),
                    "checkpoint_hashes": ckpt_hashes,
                    "ledger_record": rec,
                })
            except Exception:  # noqa: BLE001
                pass
            if (
                accounting_ok and validation_ok and spec["mode"] != "smoke"
                and spec["resume_checkpoint"] is None and max_iters == FORMAL_DEFAULTS["max_iters_seg1"]
            ):
                try:
                    seg1 = {
                        "schema_version": "phase3b_seg1_complete_v1",
                        "phase": PHASE,
                        "orca_run_id": ORCA_RUN_ID,
                        "arm": spec["arm"],
                        "comparator": spec["comparator"],
                        "seed": spec["seed"],
                        "aux_height_weight": spec["aux_height_weight"],
                        "rwis_alpha": spec["rwis_alpha"],
                        "run_id": run_id,
                        "run_name": spec["run_name"],
                        "mode": spec["mode"],
                        "phase_label": spec["run_phase_label"],
                        "status": "completed",
                        "exitcode": 0,
                        "validation_ok": True,
                        "completed_at": now_iso(),
                        "checkpoint_iter": max_iters,
                        "max_iters": max_iters,
                        "model_path": rec["model_path"],
                        "sidecar_path": rec["sidecar_path"],
                        "model_sha256": rec["model_sha256"],
                        "sidecar_sha256": rec["sidecar_sha256"],
                        "model_bytes": model_info["model_bytes"] if model_info else None,
                        "sidecar_bytes": model_info["sidecar_bytes"] if model_info else None,
                        "experiment_dir": str(exp_dir),
                        "passive_dir": str(passive_dir),
                        "meta_dir": str(meta_dir),
                        "hook_summary_status": evidence.get("summary_status"),
                        "hook_summary_counts": evidence.get("summary_counts"),
                    }
                    atomic_json(exp_dir / "seg1_complete.json", seg1)
                except Exception as seg_exc:  # noqa: BLE001
                    print(f"[P3B_TRAIN] seg1_complete.json write failed: {seg_exc}", flush=True)
            if spec.get("mode") == "formal":
                _budget_review("final", max_iters)
            print(json.dumps(rec, indent=2, default=str))
        finally:
            for sig, h in old_handlers.items():
                try:
                    signal.signal(sig, h)
                except Exception:  # noqa: BLE001
                    pass

    if rec and not rec.get("accounting_ok", False):
        if rec.get("interrupted_signal") is not None:
            return 128 + int(rec["interrupted_signal"])
        return 1
    if rec.get("interrupted_signal") is not None:
        return 128 + int(rec["interrupted_signal"])
    return 0 if rec.get("validation_ok") else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=tuple(ARMS.keys()), default="arm_dp42_d")
    ap.add_argument("--mode", choices=("formal", "smoke"), default="formal")
    ap.add_argument("--max-iters", type=int, default=None, help="default: 2000 (fresh seg1) / 4000 (seg2 resume)")
    ap.add_argument("--wm-only-iters", type=int, default=None)
    ap.add_argument("--save-interval", type=int, default=FORMAL_DEFAULTS["save_interval"])
    ap.add_argument("--log-interval", type=int, default=FORMAL_DEFAULTS["log_interval"])
    ap.add_argument("--num-envs", type=int, default=FORMAL_DEFAULTS["num_envs"])
    ap.add_argument("--wm-batch", type=int, default=FORMAL_DEFAULTS["wm_batch"])
    ap.add_argument("--wm-batches", type=int, default=FORMAL_DEFAULTS["wm_batches"])
    ap.add_argument("--pi-batch", type=int, default=FORMAL_DEFAULTS["pi_batch"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resume-checkpoint", default=None)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--experiment-dir", default=None)
    ap.add_argument("--wall-cap-s", type=float, default=FORMAL_DEFAULTS["wall_cap_s"])
    ap.add_argument("--print-config-diff", action="store_true")
    ap.add_argument("--config-diff-out", default=str(DEFAULT_DIFF_OUT))
    ap.add_argument("--execute", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_config_diff:
        rep = build_config_diff_report(Path(args.config_diff_out).resolve())
        print(json.dumps({
            "ok": rep["ok"],
            "out": str(Path(args.config_diff_out).resolve()),
            "arms": {a: {"ok": v["ok"], "only_aux_height_weight_changed": v["only_aux_height_weight_changed"],
                         "agent_allowed": [d["path"] for d in v["agent_diff"]["allowed"]],
                         "agent_unexpected": v["agent_diff"]["unexpected"],
                         "env_unexpected_count": v["env_diff"]["non_device_diff_count"]}
                     for a, v in rep["arms"].items()},
        }, indent=2))
        return 0 if rep["ok"] else 1
    try:
        spec = build_spec(args)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 3
    errors, info = check_preconditions(spec, execute=bool(args.execute))
    if not args.execute:
        print(json.dumps({"mode": "dry_run", "ready": len(errors) == 0, "errors": errors, "spec": spec, "check": info}, indent=2, default=str))
        return 0 if len(errors) == 0 else 3
    if errors:
        print("[P3B_TRAIN] REFUSE: " + " | ".join(errors), flush=True)
        return 3
    return execute_run(args, spec)


if __name__ == "__main__":
    sys.exit(main())
