#!/usr/bin/env python3
"""A831 single-clip serial robust-eval entry (prepared for GPU owner B).

Protocol (fixed, no algorithm/scoring changes):
  * native upstream InstinctMJ eval_tracker.py, --mode robust, original
    thresholds/randomization/delay/observation noise and action noise 0.1;
    passive capture only (B phase1_diagnosis in-memory reversible patch);
  * phrase-0 start on clip 831 box_jump_on_180_001__A361 (terrain 1045),
    full dataset scene (863 clips / 815 terrains), 8 envs x 8 episodes in one
    batch, seed 42, max-steps 2500;
  * each node is a fresh child process with the validated lossless
    metadata.yaml cache hook and the training hook removed/isolated;
  * outputs default to artifacts/A831/B/eval/<node>/ (B's own directory).

Modes:
  --plan / --dry-run   read-only preflight/plan (never touches GPU)
  --node NODE          run one node (fresh child process, hard time limit)
  --nodes A,B,C        run nodes serially, one fresh child per node
  --all                default A831 nodes 1000,2000,3000 (H0 is opt-in)

Hard rules enforced: PROJECT_STATE pause/quota gate, no overwrite of an
existing output directory, single-process file lock, process-group kill on
timeout/pause, checkpoint/eval_tracker hash checks after the run.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path("/root/gpufree-data/ACP")
THIS = Path(__file__).resolve()
E_DIR = THIS.parent
B_ROLE_DIR = ROOT / "artifacts/A831/B"
DEFAULT_OUTROOT = B_ROLE_DIR / "eval"
HOOK_DIR = ROOT / "artifacts/phase1/eval_queue/hook"
HOOK_FILE = HOOK_DIR / "sitecustomize.py"
HOOK_SHA256 = "b1642e61c8f2e552e0125f456fbadd578112870461fdef535d0bf594a9a557ae"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
PAIRINGS = ROOT / "artifacts/phase1/eval/pairings_863.json"
PREFLIGHT = ROOT / "artifacts/A831/A/preflight.json"
EVAL_PATH = ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"
EVAL_SHA256 = "9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e"
DIAG_CAPTURE = ROOT / "artifacts/phase1_diagnosis/B/scripts/diag_capture.py"
META_YAML = DATASET / "metadata.yaml"
META_SHA256 = "8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d"

TASK = "Instinct-ACP-Track-G1-v1"
SEED = 42
MOTION_ID = 831
CLIP_NAME = "box_jump_on_180_001__A361"
TERRAIN_ID = 1045
NOISE = 0.1
NUM_ENVS = 8
EPISODES = 8
MAX_STEPS = 2500
ROBUST_ARGS = (
    "--mode", "robust",
    "--episodes", "8",
    "--num-envs", "8",
    "--max-steps", "2500",
    "--xy-end", "0.5",
    "--xy-max", "1.0",
    "--z-end", "0.1",
    "--strict-eps", "0.35",
)
EXPECTED_FULL_CLIPS = 863
EXPECTED_FULL_TERRAINS = 815

NODES = {
    "A831_1000": {"experiment": "experiments/phase1/A831_S1_HeightMap_Seed42", "iteration": 1000, "optional": False},
    "A831_2000": {"experiment": "experiments/phase1/A831_S1_HeightMap_Seed42", "iteration": 2000, "optional": False},
    "A831_3000": {"experiment": "experiments/phase1/A831_S1_HeightMap_Seed42", "iteration": 3000, "optional": False},
    "H0_3000": {"experiment": "experiments/phase1/H0_S1_HeightMap_Seed42", "iteration": 3000, "optional": True},
    "H0_30000": {"experiment": "experiments/phase1/H0_S1_HeightMap_Seed42", "iteration": 30000, "optional": True},
}
DEFAULT_NODES = ("A831_1000", "A831_2000", "A831_3000")
ALL_NODES = ("A831_1000", "A831_2000", "A831_3000", "H0_3000", "H0_30000")
PAUSE_STATES = {"PAUSING", "PAUSED_QUOTA", "PAUSED_USER"}
TRAIN_HOOK_NAMES = ("p1train_hook", "p1bench_hook")

# Capture keys required for C to reuse the Phase1 diagnosis scripts and for
# the items requested in the E brief. The recorder writes the full B schema
# (126 arrays); this is the validation subset.
REQUIRED_CAPTURE_KEYS = [
    # init state / reset perturbation / DR / odometry / sensors / references
    "init_qpos", "init_qvel", "init_obs_policy", "init_motion_id", "init_frame", "init_frame_local",
    "init_phase", "init_sidecar_frame", "init_origin", "init_goal",
    "init_odo_drift", "init_odo_delay", "init_xi_dyn", "init_actuator_lags_all", "init_encoder_bias",
    "init_ref_p", "init_ref_R", "init_ref_v", "init_ref_w", "init_ref_q", "init_ref_qd",
    "init_ref_link_pos", "init_meas_link_pos", "init_ref_flag", "init_meas_flag",
    "init_target_b_pos", "init_target_b_valid", "init_target_w_pos", "init_target_exists",
    "init_next_onset_frame", "init_ref_contact_age", "init_reset_penetration_stats",
    "xi_static", "normalizer_mean", "normalizer_std", "init_rng_torch_cpu_state", "init_rng_torch_cuda_state",
    "env_clip_global", "env_origins", "assigned_origins", "unfinished_active",
    # action / perturbation / command / ctrl / response
    "active", "a_pre", "a_eps", "a_applied", "processed_action",
    "joint_pos_target", "joint_vel_target", "joint_effort_target", "ctrl", "actuator_force",
    "qfrc_actuator", "qfrc_constraint", "qfrc_constraint_norm", "actuator_lags_all", "encoder_bias",
    # per-step pre-reset state / references / observed policy input
    "qpos", "qvel", "obs_policy", "f0", "phase0", "origin0", "f1", "phase1", "origin1",
    "frame_local1", "motion_id", "sidecar_frame", "goal", "odo_drift", "odo_delay", "xi_dyn",
    "ref_link_pos", "meas_link_pos", "pelvis_err", "xy", "maxxy_run", "maxdev_run", "link_err9",
    "ref_flag", "meas_flag", "target_b_pos", "target_b_valid", "target_w_pos", "target_exists",
    "next_onset_frame", "ref_contact_age",
    "raw_base_ang_vel", "raw_projected_gravity", "raw_joint_pos", "raw_joint_vel", "raw_last_action",
    "raw_tracker_height_scan", "raw_contact_targets", "raw_goal_command",
    "noise_base_ang_vel", "noise_projected_gravity", "noise_joint_pos", "noise_joint_vel",
    "noise_tracker_height_scan", "noise_contact_targets", "noise_goal_command",
    # contact substep force history / markers / points
    "acp_force_history", "all_force_history", "cp_found", "cp_pos", "cp_force",
    # termination / reset events / solver
    "term_flags", "dones", "reset_terminated", "reset_time_outs", "bad", "first_done_active",
    "reset_event_envs", "reset_stats_delta", "nacon", "nefc", "overflow", "solver_niter",
]
STEP_KEYS = set(REQUIRED_CAPTURE_KEYS) - {
    "init_qpos", "init_qvel", "init_obs_policy", "init_motion_id", "init_frame", "init_frame_local",
    "init_phase", "init_sidecar_frame", "init_origin", "init_goal", "init_odo_drift", "init_odo_delay",
    "init_xi_dyn", "init_actuator_lags_all", "init_encoder_bias", "init_ref_p", "init_ref_R", "init_ref_v",
    "init_ref_w", "init_ref_q", "init_ref_qd", "init_ref_link_pos", "init_meas_link_pos", "init_ref_flag",
    "init_meas_flag", "init_target_b_pos", "init_target_b_valid", "init_target_w_pos", "init_target_exists",
    "init_next_onset_frame", "init_ref_contact_age", "init_reset_penetration_stats", "xi_static",
    "normalizer_mean", "normalizer_std", "init_rng_torch_cpu_state", "init_rng_torch_cuda_state",
    "env_clip_global", "env_origins", "assigned_origins", "unfinished_active",
}


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    return str(obj)


def atomic_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(clean_json(obj), fh, ensure_ascii=False, indent=1, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def clip_regex() -> str:
    return "^(?:" + re.escape(CLIP_NAME) + ")$"


def load_mapping() -> dict:
    data = json.loads(PAIRINGS.read_text(encoding="utf-8"))
    rows = data["clips"]
    ids = [int(r["motion_id"]) for r in rows]
    if len(rows) != EXPECTED_FULL_CLIPS or ids != list(range(EXPECTED_FULL_CLIPS)):
        raise RuntimeError(f"pairings_863 malformed: {len(rows)} rows")
    terrain_ids = {int(r["terrain_id"]) for r in rows}
    if len(terrain_ids) != EXPECTED_FULL_TERRAINS:
        raise RuntimeError(f"pairings_863 terrain count {len(terrain_ids)} != {EXPECTED_FULL_TERRAINS}")
    row = rows[MOTION_ID]
    if (int(row["motion_id"]), row["motion_name"], int(row["terrain_id"])) != (MOTION_ID, CLIP_NAME, TERRAIN_ID):
        raise RuntimeError(f"831 mapping mismatch: {row}")
    pattern = re.compile(clip_regex())
    matched = [int(r["motion_id"]) for r in rows if pattern.search(r["motion_name"])]
    if matched != [MOTION_ID]:
        raise RuntimeError(f"clip regex matched {matched} != [{MOTION_ID}]")
    return row


def static_checks() -> dict:
    """Read-only hash/source checks (no torch, no GPU)."""
    errors = []
    hook_ok = False
    hook = {"path": str(HOOK_FILE), "expected_sha256": HOOK_SHA256}
    try:
        if not EVAL_PATH.is_file():
            raise RuntimeError("eval_tracker missing")
        eval_sha = sha256_file(EVAL_PATH)
        if eval_sha != EVAL_SHA256:
            errors.append(f"eval_tracker sha changed: {eval_sha}")
    except Exception as exc:
        eval_sha = None
        errors.append(f"eval_tracker check: {exc}")
    try:
        if not HOOK_FILE.is_file():
            raise RuntimeError("metadata hook missing")
        hook["sha256"] = sha256_file(HOOK_FILE)
        src = HOOK_FILE.read_text(encoding="utf-8")
        compile(src, str(HOOK_FILE), "exec")
        bad = [x for x in (*TRAIN_HOOK_NAMES, "ACPRunner", "p1train", "p1bench", "train_on_dataset") if x in src]
        targets = "instinct_mj.terrains.trimesh.mesh_terrains" in src and "lossless_verified" in src
        hook.update(size_bytes=len(src.encode()), no_training_probe_refs=not bad, targets_mesh_terrains_only=targets)
        if hook["sha256"] != HOOK_SHA256:
            errors.append(f"metadata hook sha changed: {hook['sha256']}")
        if bad:
            errors.append(f"hook has forbidden refs: {bad}")
        if not targets:
            errors.append("hook does not target only mesh_terrains/lossless check")
        hook_ok = not bad and targets and hook["sha256"] == HOOK_SHA256
    except Exception as exc:
        hook["error"] = f"{type(exc).__name__}: {exc}"
        errors.append(f"hook check: {exc}")
    mapping = None
    meta = None
    try:
        mapping = load_mapping()
        if not META_YAML.is_file():
            raise RuntimeError("metadata.yaml missing")
        meta_sha = sha256_file(META_YAML)
        meta = {
            "path": str(META_YAML), "sha256": meta_sha, "expected_sha256": META_SHA256,
            "match": meta_sha == META_SHA256,
        }
        if meta_sha != META_SHA256:
            errors.append(f"metadata.yaml sha changed: {meta_sha}")
        for rel in ("motion_file", "contacts_file", "terrain_file", "terrain_geoms"):
            if not (DATASET / mapping[rel]).is_file():
                errors.append(f"dataset file missing: {mapping[rel]}")
    except Exception as exc:
        errors.append(f"mapping/dataset check: {exc}")
    return {
        "ok": not errors,
        "errors": errors,
        "eval_tracker": {"path": str(EVAL_PATH), "sha256": eval_sha, "expected_sha256": EVAL_SHA256},
        "metadata_hook": hook,
        "hook_ok": hook_ok,
        "mapping_831": mapping,
        "metadata_yaml": meta,
        "clip_regex": clip_regex(),
    }


def state_gate(path: Path | None = None) -> dict:
    p = Path(path) if path is not None else ROOT / "PROJECT_STATE.json"
    if not p.is_file():
        raise RuntimeError(f"state file missing: {p}")
    st = json.loads(p.read_text(encoding="utf-8"))
    status = st.get("status")
    pause_reason = st.get("pause_reason")
    quota = st.get("quota_exhausted_agent")
    if status in PAUSE_STATES or pause_reason in ("PAUSED_QUOTA", "PAUSED_USER") or quota:
        raise RuntimeError(f"state gate blocked: status={status!r} pause_reason={pause_reason!r} quota={quota!r}")
    out = {
        "status": status,
        "phase": st.get("phase"),
        "pause_reason": pause_reason,
        "quota_exhausted_agent": quota,
        "a831_gpu_limit_s": st.get("a831_gpu_limit_s"),
        "a831_gpu_used_s": st.get("a831_gpu_used_s"),
        "updated_at": st.get("updated_at"),
    }
    lim, used = out["a831_gpu_limit_s"], out["a831_gpu_used_s"]
    if isinstance(lim, (int, float)) and isinstance(used, (int, float)):
        out["a831_gpu_remaining_s"] = float(lim) - float(used)
        if float(used) >= float(lim):
            raise RuntimeError(f"a831 GPU budget exhausted: used={used} limit={lim}")
    return out


def resolve_checkpoint_dir(node: str, run_dir_override: str | None = None) -> dict:
    spec = NODES[node]
    it = int(spec["iteration"])
    override = Path(run_dir_override).resolve() if run_dir_override else None
    if override is not None:
        cands = [override] if override.is_dir() else []
    else:
        base = ROOT / spec["experiment"] / "logs/instinct_rl/g1AcpTrackV1"
        cands = sorted([d for d in base.iterdir() if d.is_dir()]) if base.is_dir() else []
    required = [f"model_{it}.pt", f"acp_state_{it}.pt", "params/agent.yaml", "params/env.yaml"]
    matched = [d for d in cands if all((d / f).is_file() for f in required)]
    info = {
        "node": node,
        "experiment": spec["experiment"],
        "iteration": it,
        "optional": bool(spec["optional"]),
        "checkpoint_dir": None,
        "ready": False,
        "reason": "",
        "candidate_dirs": [str(d) for d in cands],
        "missing_files": [],
    }
    if len(matched) == 1:
        d = matched[0]
        info["checkpoint_dir"] = str(d)
        info["model"] = str(d / f"model_{it}.pt")
        info["acp_state"] = str(d / f"acp_state_{it}.pt")
        info["agent_yaml"] = str(d / "params/agent.yaml")
        info["env_yaml"] = str(d / "params/env.yaml")
        info["ready"] = True
    elif len(matched) > 1:
        info["reason"] = f"ambiguous checkpoint dirs ({len(matched)}); pass --run-dir"
    elif not cands:
        info["reason"] = "run directory not found (checkpoint not written yet?)"
    else:
        info["reason"] = "no directory with complete paired files"
        info["missing_files"] = sorted({f for d in cands for f in required if not (d / f).is_file()})
    return info


def expected_h0_sha(node: str) -> dict:
    if node not in ("H0_3000", "H0_30000") or not PREFLIGHT.is_file():
        return {}
    it = int(NODES[node]["iteration"])
    pref = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    out = {}
    for rel, digest in (pref.get("sha256") or {}).items():
        if f"model_{it}.pt" in rel or f"acp_state_{it}.pt" in rel or rel.endswith("params/agent.yaml") or rel.endswith("params/env.yaml"):
            out[rel] = digest
    return out


def checkpoint_hashes(info: dict, node: str) -> dict:
    files = {
        "model_sha256": Path(info["model"]),
        "acp_state_sha256": Path(info["acp_state"]),
        "agent_yaml_sha256": Path(info["agent_yaml"]),
        "env_yaml_sha256": Path(info["env_yaml"]),
    }
    hashes = {k: sha256_file(p) for k, p in files.items()}
    pref = expected_h0_sha(node)
    expected = {}
    for rel, digest in pref.items():
        p = ROOT / rel
        key = "model_sha256" if p.name.startswith("model_") else (
            "acp_state_sha256" if p.name.startswith("acp_state_") else (
                "agent_yaml_sha256" if p.name == "agent.yaml" else "env_yaml_sha256"))
        expected[key] = digest
    mismatches = {k: {"actual": hashes[k], "expected": v} for k, v in expected.items() if k in hashes and hashes[k] != v}
    return {"hashes": hashes, "preflight_expected": expected, "preflight_match": not mismatches, "expected_mismatches": mismatches}


def build_argv(ckpt: str, outdir: Path) -> list[str]:
    argv = [
        "eval_tracker.py", str(ckpt), "--task", TASK, *ROBUST_ARGS,
        "--noise", repr(float(NOISE)), "--clip-regex", clip_regex(),
        "--out", str(outdir / "robust_eval.json"),
    ]
    return argv


def node_outdir(outroot: Path, node: str, attempt_label: str = "") -> Path:
    name = node if not attempt_label else f"{node}__{attempt_label}"
    if attempt_label and not re.fullmatch(r"[A-Za-z0-9._-]+", attempt_label):
        raise ValueError("attempt label must match [A-Za-z0-9._-]+")
    return outroot / name


def _core_complete(outdir: Path) -> tuple[bool, list[str]]:
    reasons = []
    needed = ["run_meta.json", "robust_eval.json", "robust_eval.json.seed.json",
              "capture.npz", "capture_meta.json", "metadata_cache_verification.json",
              "patch/patch_proof.json"]
    for rel in needed:
        if not (outdir / rel).is_file():
            reasons.append(f"missing {rel}")
    if reasons:
        return False, reasons
    try:
        rm = json.loads((outdir / "run_meta.json").read_text(encoding="utf-8"))
        if rm.get("status") != "returned" or rm.get("error"):
            reasons.append(f"run_meta status={rm.get('status')!r} error={rm.get('error')!r}")
        raw = json.loads((outdir / "robust_eval.json").read_text(encoding="utf-8"))
        clips = raw.get("clips") or []
        if len(clips) != 1 or clips[0].get("clip") != CLIP_NAME or int(clips[0].get("episodes", -1)) != EPISODES:
            reasons.append("robust_eval clip/episodes mismatch")
        cm = json.loads((outdir / "capture_meta.json").read_text(encoding="utf-8"))
        if cm.get("errors"):
            reasons.append(f"capture errors={len(cm['errors'])}")
        if int(cm.get("steps_used") or 0) <= 0:
            reasons.append("capture steps_used<=0")
        if cm.get("npz_bytes") != (outdir / "capture.npz").stat().st_size:
            reasons.append("capture npz size mismatch")
        if cm.get("npz_sha256") != sha256_file(outdir / "capture.npz"):
            reasons.append("capture npz sha mismatch")
        cache = json.loads((outdir / "metadata_cache_verification.json").read_text(encoding="utf-8"))
        ver = cache.get("verification") or {}
        if not ver.get("lossless_verified") or int(cache.get("total_metadata_loads") or 0) != EXPECTED_FULL_TERRAINS:
            reasons.append("metadata cache verification incomplete")
        proof = json.loads((outdir / "patch/patch_proof.json").read_text(encoding="utf-8"))
        if not proof.get("strip_equals_original") or proof.get("upstream_sha256") != EVAL_SHA256:
            reasons.append("patch proof failed")
    except Exception as exc:
        reasons.append(f"check error: {type(exc).__name__}: {exc}")
    return not reasons, reasons


def output_status(outdir: Path) -> dict:
    if not outdir.exists():
        return {"state": "absent", "reasons": []}
    core_ok, reasons = _core_complete(outdir)
    if not core_ok:
        return {"state": "incomplete", "reasons": reasons}
    val_path = outdir / "output_validation.json"
    if not val_path.is_file():
        return {"state": "complete_unvalidated", "reasons": ["output_validation.json missing"]}
    try:
        val = json.loads(val_path.read_text(encoding="utf-8"))
        if val.get("ok") is True:
            return {"state": "complete", "reasons": []}
        return {"state": "incomplete", "reasons": ["output_validation.ok is false"] + list(val.get("errors") or [])[:5]}
    except Exception as exc:
        return {"state": "incomplete", "reasons": [f"output_validation parse: {exc}"]}


# ---------------------------------------------------------------------------
# child environment / isolation
# ---------------------------------------------------------------------------
def clean_child_env(outdir: Path, base: dict | None = None) -> tuple[dict, dict]:
    env = dict(os.environ if base is None else base)
    removed = {}
    for key in list(env):
        if key.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE")) or key == "P1CAPTURE":
            removed[key] = env.pop(key)
    env.pop("P1EVAL_HASH_REEXEC", None)
    env["PYTHONPATH"] = str(HOOK_DIR)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["P1EVAL_META_CACHE"] = "1"
    env["P1EVAL_META_CACHE_LOG"] = str(Path(outdir) / "metadata_cache_verification.json")
    env["PYTHONHASHSEED"] = str(SEED)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["WANDB_MODE"] = "disabled"
    env["ACP_DATASET"] = str(DATASET)
    env["HOME"] = str(ROOT / "tmp/home")
    env.setdefault("MUJOCO_GL", "egl")
    return env, removed


def isolation_report() -> dict:
    sc = sys.modules.get("sitecustomize")
    sc_file = str(Path(sc.__file__).resolve()) if getattr(sc, "__file__", None) else None
    bad_paths = [p for p in sys.path if any(tok in str(p) for tok in TRAIN_HOOK_NAMES)]
    train_env = {k: v for k, v in os.environ.items()
                 if k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE")) or k == "P1CAPTURE"}
    loaded = []
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None) or ""
        if any(tok in f for tok in TRAIN_HOOK_NAMES) or name in TRAIN_HOOK_NAMES:
            loaded.append({"module": name, "file": f})
    checks = {
        "pythonpath_is_only_metadata_hook": os.environ.get("PYTHONPATH") == str(HOOK_DIR),
        "sitecustomize_is_metadata_hook": sc_file == str(HOOK_FILE.resolve()),
        "no_training_hook_sys_path": not bad_paths,
        "no_training_hook_env": not train_env,
        "no_training_hook_modules": not loaded,
        "metadata_hook_untouched_sha": HOOK_FILE.is_file() and sha256_file(HOOK_FILE) == HOOK_SHA256,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "pythonpath": os.environ.get("PYTHONPATH"),
        "sitecustomize_file": sc_file,
        "bad_sys_path": bad_paths,
        "training_hook_env": train_env,
        "loaded_training_modules": loaded,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "acp_dataset": os.environ.get("ACP_DATASET"),
        "wandb_mode": os.environ.get("WANDB_MODE"),
    }


def gpu_processes() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT, timeout=15,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception as exc:
        return [f"error: {type(exc).__name__}: {exc}"]


# ---------------------------------------------------------------------------
# output validation (CPU, also usable after the GPU child exits)
# ---------------------------------------------------------------------------
def validate_outputs(outdir: Path, node: str | None = None, check_files_static: bool = True) -> dict:
    import numpy as np

    outdir = Path(outdir)
    errors: list[str] = []
    checks: dict = {}
    meta = {}
    run_meta = {}
    try:
        if not (outdir / "metadata_cache_verification.json").is_file():
            errors.append("metadata_cache_verification.json missing")
        else:
            cache = json.loads((outdir / "metadata_cache_verification.json").read_text(encoding="utf-8"))
            ver = cache.get("verification") or {}
            meta = cache
            checks["metadata_cache"] = {
                "total_metadata_loads": cache.get("total_metadata_loads"),
                "hits": cache.get("hits"), "misses": cache.get("misses"),
                "lossless_verified": ver.get("lossless_verified"),
                "raw_sha256": ver.get("raw_sha256"),
                "canonical_sha256_parse1": ver.get("canonical_sha256_parse1"),
                "canonical_sha256_parse2": ver.get("canonical_sha256_parse2"),
                "path": ver.get("path"),
            }
            if ver.get("lossless_verified") is not True:
                errors.append("metadata cache lossless_verified != True")
            if ver.get("raw_sha256") != META_SHA256 or ver.get("path") != str(META_YAML):
                errors.append("metadata cache path/raw sha mismatch")
            if ver.get("canonical_sha256_parse1") != ver.get("canonical_sha256_parse2"):
                errors.append("metadata cache canonical hashes differ")
            if int(cache.get("total_metadata_loads") or 0) != EXPECTED_FULL_TERRAINS or int(cache.get("misses") or 0) != 1:
                errors.append("metadata cache load count != 815 (full scene not confirmed)")

        rm_path = outdir / "run_meta.json"
        if not rm_path.is_file():
            errors.append("run_meta.json missing")
        else:
            run_meta = json.loads(rm_path.read_text(encoding="utf-8"))
            checks["run_meta"] = {
                "status": run_meta.get("status"), "error": run_meta.get("error"),
                "wall_s": run_meta.get("wall_s"), "seed": run_meta.get("seed"),
                "pythonhashseed": run_meta.get("pythonhashseed"),
                "eval_tracker_unchanged": run_meta.get("eval_tracker_unchanged"),
                "observed_seed": run_meta.get("observed_seed"),
                "isolation_ok": (run_meta.get("isolation") or {}).get("ok"),
            }
            if run_meta.get("status") != "returned" or run_meta.get("error"):
                errors.append(f"run_meta status={run_meta.get('status')!r} error={run_meta.get('error')!r}")
            if run_meta.get("seed") != SEED or str(run_meta.get("pythonhashseed")) != str(SEED):
                errors.append("seed/pythonhashseed mismatch")
            if run_meta.get("eval_tracker_unchanged") is not True:
                errors.append("eval_tracker_unchanged != True")
            iso = run_meta.get("isolation") or {}
            if iso.get("ok") is not True:
                errors.append("training-hook isolation failed")
            obs = run_meta.get("observed_seed") or {}
            if obs.get("cfg_seed_assigned") != SEED or obs.get("cfg_seed_after_init") != SEED:
                errors.append("cfg.seed injection not observed as 42")
            # checkpoint files must be unchanged
            if check_files_static:
                for key, field in (("model_sha256", "model"), ("acp_state_sha256", "acp_state")):
                    p = run_meta.get(field)
                    if p and Path(p).is_file() and run_meta.get(key) != sha256_file(p):
                        errors.append(f"{field} changed during/after run")
                if PATH_EVAL_CHANGED( run_meta ):
                    errors.append("eval_tracker.py changed during/after run")
                if run_meta.get("eval_tracker_sha256_before") != EVAL_SHA256:
                    errors.append("eval_tracker before sha mismatch")

        raw_path = outdir / "robust_eval.json"
        if not raw_path.is_file():
            errors.append("robust_eval.json missing")
        else:
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            clips = raw.get("clips") or []
            row = clips[0] if len(clips) == 1 else {}
            checks["raw_eval"] = {
                "checkpoint": raw.get("checkpoint"), "task": raw.get("task"), "mode": raw.get("mode"),
                "clips": len(clips), "clip": row.get("clip"), "family": row.get("family"),
                "episodes": row.get("episodes"), "unfinished": row.get("unfinished"),
                "survive": row.get("survive"), "success": row.get("success"),
                "strict_success": row.get("strict_success"), "overall": raw.get("overall"),
                "max_xy_median": row.get("max_xy_median"),
            }
            if raw.get("task") != TASK or raw.get("mode") != "robust":
                errors.append("raw eval task/mode mismatch")
            if len(clips) != 1 or row.get("clip") != CLIP_NAME:
                errors.append(f"raw eval clips mismatch: {[c.get('clip') for c in clips]}")
            if int(row.get("episodes", -1)) != EPISODES:
                errors.append(f"raw eval episodes {row.get('episodes')} != {EPISODES}")
            if int(row.get("unfinished", 0)) != 0:
                errors.append(f"raw eval unfinished={row.get('unfinished')}")
            fam = row.get("family")
            if fam != "stepping":
                errors.append(f"raw eval family={fam!r} != stepping")
            if node and node.startswith("A831_"):
                it = int(NODES[node]["iteration"])
                if not str(raw.get("checkpoint", "")).endswith(f"/model_{it}.pt"):
                    errors.append("raw eval checkpoint path does not match node iteration")
            seed_json = outdir / "robust_eval.json.seed.json"
            if not seed_json.is_file():
                errors.append("robust_eval.json.seed.json missing")
            else:
                sd = json.loads(seed_json.read_text(encoding="utf-8"))
                if sd.get("seed") != SEED or str(sd.get("pythonhashseed")) != str(SEED):
                    errors.append("seed sidecar mismatch")

        proof_path = outdir / "patch/patch_proof.json"
        if not proof_path.is_file():
            errors.append("patch/patch_proof.json missing")
        else:
            proof = json.loads(proof_path.read_text(encoding="utf-8"))
            checks["patch_proof"] = proof
            if proof.get("upstream_sha256") != EVAL_SHA256 or proof.get("strip_equals_original") is not True:
                errors.append("patch proof mismatch")
            orig, patched = outdir / "patch/eval_tracker.main.original.py", outdir / "patch/eval_tracker.main.patched.py"
            if not orig.is_file() or not patched.is_file():
                errors.append("patch main files missing")
            else:
                if sha256_file(orig) != proof.get("main_sha256") or sha256_file(patched) != proof.get("patched_main_sha256"):
                    errors.append("patch main file hash mismatch")

        cm_path = outdir / "capture_meta.json"
        npz_path = outdir / "capture.npz"
        if not cm_path.is_file() or not npz_path.is_file():
            errors.append("capture files missing")
        else:
            cm = json.loads(cm_path.read_text(encoding="utf-8"))
            shapes = cm.get("array_shapes") or {}
            missing = [k for k in REQUIRED_CAPTURE_KEYS if k not in shapes]
            runner = cm.get("runner") or {}
            capture_checks = {
                "steps_used": cm.get("steps_used"), "errors": cm.get("errors"),
                "npz_bytes": npz_path.stat().st_size, "npz_bytes_meta": cm.get("npz_bytes"),
                "npz_sha256_match": cm.get("npz_sha256") == sha256_file(npz_path),
                "missing_required_keys": missing,
                "runner": {k: runner.get(k) for k in (
                    "mode", "noise_arg", "episodes_arg", "num_envs_arg", "max_steps_arg", "seed_cfg",
                    "xy_end", "xy_max", "z_end", "strict_eps", "get_up_xy", "selected_clip_indices",
                    "selected_clip_names", "selected_clip_families", "auto_reset")},
                "batch": cm.get("batch"),
                "batch_end": cm.get("batch_end"),
            }
            checks["capture_meta"] = capture_checks
            if cm.get("errors"):
                errors.append(f"capture errors={len(cm['errors'])}")
            if int(cm.get("steps_used") or 0) <= 0:
                errors.append("capture steps_used <= 0")
            if cm.get("npz_bytes") != capture_checks["npz_bytes"] or not capture_checks["npz_sha256_match"]:
                errors.append("capture npz size/sha mismatch")
            if missing:
                errors.append(f"capture missing keys: {missing[:8]}")
            expect_runner = {
                "mode": "robust", "noise_arg": NOISE, "episodes_arg": EPISODES, "num_envs_arg": NUM_ENVS,
                "max_steps_arg": MAX_STEPS, "seed_cfg": SEED, "xy_end": 0.5, "xy_max": 1.0,
                "z_end": 0.1, "strict_eps": 0.35, "get_up_xy": False, "auto_reset": False,
                "selected_clip_indices": [MOTION_ID], "selected_clip_names": [CLIP_NAME],
                "selected_clip_families": ["stepping"],
            }
            for k, v in expect_runner.items():
                if runner.get(k) != v:
                    errors.append(f"capture runner {k}={runner.get(k)!r} != {v!r}")
            if (cm.get("batch") or {}).get("clips") != [MOTION_ID]:
                errors.append("capture batch clips != [831]")
            # arrays
            with np.load(npz_path, allow_pickle=False) as z:
                keys = set(z.files)
                arr_missing = [k for k in REQUIRED_CAPTURE_KEYS if k not in keys]
                if arr_missing:
                    errors.append(f"capture npz missing arrays: {arr_missing[:8]}")
                T = int(z["active"].shape[0])
                N = int(z["active"].shape[1])
                arr_checks = {
                    "T": T, "N": N, "steps_used_matches": T == int(cm.get("steps_used") or -1),
                    "init_motion_ids": np.unique(z["init_motion_id"]).tolist(),
                    "env_clip_global": np.unique(z["env_clip_global"]).tolist(),
                    "init_frame_local": np.unique(z["init_frame_local"]).tolist(),
                    "init_phase": np.unique(z["init_phase"]).tolist(),
                    "init_sidecar_frame": np.unique(z["init_sidecar_frame"]).tolist(),
                    "active_steps_per_env": z["active"].astype(bool).sum(0).tolist(),
                    "shapes": {k: list(z[k].shape) for k in (
                        "qpos", "qvel", "ctrl", "a_pre", "a_eps", "a_applied", "processed_action",
                        "joint_pos_target", "joint_vel_target", "joint_effort_target",
                        "acp_force_history", "all_force_history", "meas_flag", "ref_flag",
                        "cp_found", "term_flags", "init_qpos", "init_qvel", "init_obs_policy",
                        "init_ref_flag", "init_meas_flag", "init_origin", "init_xi_dyn")},
                    "finite": {},
                    "contact_force_max_abs_fz": {},
                }
                if N != NUM_ENVS:
                    errors.append(f"capture envs {N} != {NUM_ENVS}")
                if not arr_checks["steps_used_matches"]:
                    errors.append("capture T != steps_used")
                if arr_checks["init_motion_ids"] != [MOTION_ID] or arr_checks["env_clip_global"] != [MOTION_ID]:
                    errors.append("capture initial motion/clip not all 831")
                if arr_checks["init_frame_local"] != [0] or arr_checks["init_phase"] != [0.0] or arr_checks["init_sidecar_frame"] != [0]:
                    errors.append("capture does not start at clip frame 0")
                expected_shapes = {
                    "init_qpos": (NUM_ENVS, 30), "init_qvel": (NUM_ENVS, 29), "init_obs_policy": (NUM_ENVS, 468),
                    "qpos": (T, NUM_ENVS, 30), "qvel": (T, NUM_ENVS, 29), "ctrl": (T, NUM_ENVS, 46),
                    "a_pre": (T, NUM_ENVS, 23), "a_eps": (T, NUM_ENVS, 23), "a_applied": (T, NUM_ENVS, 23),
                    "processed_action": (T, NUM_ENVS, 23), "joint_pos_target": (T, NUM_ENVS, 23),
                    "joint_vel_target": (T, NUM_ENVS, 23), "joint_effort_target": (T, NUM_ENVS, 23),
                    "acp_force_history": (T, NUM_ENVS, 9, 4, 3), "meas_flag": (T, NUM_ENVS, 9),
                    "ref_flag": (T, NUM_ENVS, 9), "cp_found": (T, NUM_ENVS, 9),
                }
                for k, shp in expected_shapes.items():
                    if k in keys and tuple(z[k].shape) != shp:
                        errors.append(f"shape {k}={tuple(z[k].shape)} != {shp}")
                for k in ("init_qpos", "init_qvel", "init_obs_policy", "qpos", "qvel",
                          "a_pre", "a_eps", "a_applied", "ctrl", "processed_action", "joint_pos_target"):
                    if k in keys:
                        fin = bool(np.isfinite(z[k]).all())
                        arr_checks["finite"][k] = fin
                        if not fin:
                            errors.append(f"non-finite in {k}")
                if "acp_force_history" in keys:
                    fh = z["acp_force_history"]
                    arr_checks["contact_force_max_abs_fz"] = {
                        "max_abs_fz": float(np.max(np.abs(fh[..., 2]))) if fh.size else 0.0,
                        "substeps": int(fh.shape[-2]), "force_xyz": int(fh.shape[-1]),
                    }
                    if fh.shape[-2] != 4 or fh.shape[-1] != 3:
                        errors.append("acp_force_history substep/xyz shape mismatch")
                if "all_force_history" in keys and z["all_force_history"].ndim != 5:
                    errors.append("all_force_history rank != 5")
                # basic consistency: active[0] all true; per-env at least one step
                if T > 0 and not bool(z["active"][0].astype(bool).all()):
                    errors.append("active[0] not all true")
                if any(v <= 0 for v in arr_checks["active_steps_per_env"]):
                    errors.append("some env has zero active steps")
                checks["capture_arrays"] = arr_checks

        log_path = outdir / "eval.log"
        if not log_path.is_file():
            errors.append("eval.log missing")
        else:
            log = log_path.read_text(encoding="utf-8", errors="replace")
            marker = "[P1EVAL_META_CACHE] first_load" in log and "lossless_verified=True" in log
            batch_m = re.findall(r"^batch 1 of 1: (\d+) steps, unfinished (\d+)$", log, re.M)
            tb = "Traceback (most recent call last)" in log
            checks["eval_log"] = {
                "bytes": log_path.stat().st_size, "cache_marker": marker,
                "batch_lines": batch_m, "traceback": tb,
                "overall_line": next((ln for ln in log.splitlines() if ln.startswith("overall ")), None),
            }
            if not marker:
                errors.append("eval.log missing metadata cache lossless marker")
            if not batch_m:
                errors.append("eval.log missing 'batch 1 of 1' line")
            elif run_meta.get("capture") and int(batch_m[-1][0]) != int(run_meta["capture"]["steps_used"]):
                errors.append("log batch steps != capture steps_used")
            if tb:
                errors.append("traceback in eval.log")

        sup_path = outdir / "supervisor.json"
        if sup_path.is_file():
            sup = json.loads(sup_path.read_text(encoding="utf-8"))
            checks["supervisor"] = {
                "status": sup.get("status"), "exitcode": sup.get("exitcode"),
                "timed_out": sup.get("timed_out"), "paused_detected": sup.get("paused_detected"),
                "wall_s": sup.get("wall_s"), "time_limit_s": sup.get("time_limit_s"),
            }
            if sup.get("timed_out") or sup.get("exitcode") != 0 or sup.get("paused_detected"):
                errors.append(f"supervisor failure: {checks['supervisor']}")
    except Exception as exc:
        errors.append(f"validation exception: {type(exc).__name__}: {exc}")
        checks["traceback"] = traceback.format_exc(limit=8)
    return {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "node": node,
        "outdir": str(outdir),
        "validated_at": now_iso(),
    }


def PATH_EVAL_CHANGED(run_meta: dict) -> bool:
    if run_meta.get("eval_tracker_sha256_after") != EVAL_SHA256:
        return True
    return (not EVAL_PATH.is_file()) or sha256_file(EVAL_PATH) != EVAL_SHA256


# ---------------------------------------------------------------------------
# worker child (fresh process, real GPU evaluation by B)
# ---------------------------------------------------------------------------
def worker_main(args) -> int:
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    node = args.node
    spec = NODES[node]
    outdir = Path(args.outdir).resolve()
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    it = int(spec["iteration"])
    ckpt = ckpt_dir / f"model_{it}.pt"
    sidecar = ckpt_dir / f"acp_state_{it}.pt"
    agent_yaml = ckpt_dir / "params/agent.yaml"
    env_yaml = ckpt_dir / "params/env.yaml"
    outjson = outdir / "robust_eval.json"
    outdir.mkdir(parents=True, exist_ok=True)
    start_epoch = time.time()
    start_iso = now_iso()
    meta_path = outdir / "run_meta.json"

    # isolation must be true before any heavy import
    iso0 = isolation_report()
    if iso0.get("ok") is not True:
        atomic_json(meta_path, {
            "node": node, "pid": os.getpid(), "start_iso": start_iso, "start_epoch": start_epoch,
            "status": "error", "error": "training-hook isolation failed before import", "isolation": iso0,
        })
        return 2
    # second line of defence if the parent dies/is killed: child self-terminates at the deadline
    timer = None
    deadline = float(getattr(args, "deadline_epoch", 0.0) or 0.0)
    if deadline > 0:
        remaining = deadline - time.time()
        if remaining <= 0:
            atomic_json(meta_path, {"node": node, "pid": os.getpid(), "status": "error",
                                    "error": "child deadline already passed", "isolation": iso0})
            return 124
        timer = threading.Timer(remaining, lambda: (print("[A831_EVAL] child watchdog deadline; exiting", flush=True), os._exit(124)))
        timer.daemon = True
        timer.start()

    import numpy as np
    import torch

    init_meta = {
        "node": node, "experiment": spec["experiment"], "iteration": it,
        "pid": os.getpid(), "start_iso": start_iso, "start_epoch": start_epoch,
        "cwd": str(ROOT), "dataset": str(DATASET), "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt), "acp_state": str(sidecar),
        "acp_state_sha256": sha256_file(sidecar), "agent_yaml": str(agent_yaml),
        "agent_yaml_sha256": sha256_file(agent_yaml), "env_yaml": str(env_yaml),
        "env_yaml_sha256": sha256_file(env_yaml),
        "eval_tracker": str(EVAL_PATH), "eval_tracker_sha256_before": sha256_file(EVAL_PATH),
        "diag_capture": str(DIAG_CAPTURE), "diag_capture_sha256": sha256_file(DIAG_CAPTURE),
        "motion_id": MOTION_ID, "clip_name": CLIP_NAME, "terrain_id": TERRAIN_ID,
        "clip_regex": clip_regex(), "seed": SEED, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "noise_std_network_units": NOISE, "num_envs": NUM_ENVS, "episodes": EPISODES,
        "max_steps": MAX_STEPS, "protocol": "full_863_clips_815_terrains_start_phase0_single_batch_robust",
        "metadata_hook": {"dir": str(HOOK_DIR), "file": str(HOOK_FILE), "sha256": sha256_file(HOOK_FILE)},
        "isolation_before_import": iso0,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_processes_before": gpu_processes(),
        "child_deadline_epoch": deadline or None,
        "status": "starting",
    }
    try:
        init_meta["state_gate_before"] = state_gate()
    except Exception as exc:
        init_meta["state_gate_before"] = {"error": f"{type(exc).__name__}: {exc}"}
    atomic_json(meta_path, init_meta)

    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(DIAG_CAPTURE.parent))
    run_meta = dict(init_meta)
    run_meta["argv"] = build_argv(str(ckpt), outdir)
    run_meta["patch_proof"] = None
    run_meta["observed_seed"] = {}
    run_meta["capture"] = None
    recorder = None
    err = None
    observed: dict = {}
    try:
        import diag_capture as dc
        from p1eval_common import ROBUST_ARGV, TASK as COMMON_TASK, anchored_regex
        from p1eval_seed import EVAL_SEED, ensure_hash_seed, host_seed, install_env_seed, seed_sidecar
        guard = (
            dc.UPSTREAM_SHA256 != EVAL_SHA256
            or COMMON_TASK != TASK
            or anchored_regex([CLIP_NAME]) != clip_regex()
            or list(ROBUST_ARGV) != ["--mode", "robust", "--episodes", "8", "--num-envs", "128",
                                     "--max-steps", "2500", "--xy-end", "0.5", "--xy-max", "1.0",
                                     "--z-end", "0.1", "--strict-eps", "0.35"]
            or EVAL_SEED != SEED
        )
        if guard:
            raise RuntimeError("static helper mismatch")
        ensure_hash_seed(SEED)  # no-op when PYTHONHASHSEED=42 (parent sets it)
        os.environ["ACP_DATASET"] = str(DATASET)
        os.environ["HOME"] = str(ROOT / "tmp/home")
        seeded = host_seed(SEED, allow_cuda=True)
        run_meta["host_seed"] = seeded
        run_meta["clip_regex"] = clip_regex()
        seed_sidecar(outjson).write_text(json.dumps({
            "seed": SEED, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "host_seed": seeded, "node": node, "checkpoint": str(ckpt),
            "noise": NOISE, "clip_regex": clip_regex(),
            "wrapper": str(THIS), "argv_tail": run_meta["argv"][1:],
        }, ensure_ascii=False, indent=1) + "\n")
        full_source = EVAL_PATH.read_text(encoding="utf-8")
        patched_main, proof = dc.build_main_source(full_source, path=EVAL_PATH, base=outdir / "patch")
        run_meta["patch_proof"] = proof
        recorder = dc.CaptureRecorder(outdir=outdir, arm=node, noise_mult=NOISE, extra={
            "node": node, "experiment": spec["experiment"], "iteration": it,
            "checkpoint_sha256": run_meta["checkpoint_sha256"],
            "acp_state_sha256": run_meta["acp_state_sha256"],
            "eval_tracker_sha256": EVAL_SHA256,
            "protocol": run_meta["protocol"],
            "capture_profile": "reuse artifacts/phase1_diagnosis/B/scripts/diag_capture.py full schema",
        })
        import instinct_mj.scripts.acp.eval_tracker as eval_tracker
        install_env_seed(eval_tracker, SEED, observed)
        eval_tracker._p1d = recorder
        ns = eval_tracker.__dict__
        exec(compile(patched_main, "<A831 eval_tracker.main.patched>", "exec"), ns)
        sys.argv = run_meta["argv"]
        atomic_json(meta_path, {**run_meta, "status": "running"})
        eval_tracker.main()
        run_meta["observed_seed"] = observed
        run_meta["status"] = "returned"
    except BaseException as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        run_meta["status"] = "error"
        run_meta["error"] = err
        run_meta["traceback"] = traceback.format_exc()
        run_meta["observed_seed"] = observed
    finally:
        if timer is not None:
            timer.cancel()
        try:
            if recorder is not None:
                run_meta["capture"] = recorder.save(extra_meta={"run_status": run_meta["status"]})
        except Exception as exc:  # noqa: BLE001
            run_meta["capture_save_error"] = f"{type(exc).__name__}: {exc}"
            run_meta["capture_save_traceback"] = traceback.format_exc()
        end_epoch = time.time()
        run_meta["end_iso"] = now_iso()
        run_meta["end_epoch"] = end_epoch
        run_meta["wall_s"] = end_epoch - start_epoch
        run_meta["eval_tracker_sha256_after"] = sha256_file(EVAL_PATH) if EVAL_PATH.is_file() else None
        run_meta["eval_tracker_unchanged"] = run_meta["eval_tracker_sha256_after"] == EVAL_SHA256
        run_meta["checkpoint_sha256_after"] = sha256_file(ckpt) if ckpt.is_file() else None
        run_meta["acp_state_sha256_after"] = sha256_file(sidecar) if sidecar.is_file() else None
        run_meta["agent_yaml_sha256_after"] = sha256_file(agent_yaml) if agent_yaml.is_file() else None
        run_meta["env_yaml_sha256_after"] = sha256_file(env_yaml) if env_yaml.is_file() else None
        if outjson.is_file():
            run_meta["raw_eval_json"] = str(outjson)
            run_meta["raw_eval_sha256"] = sha256_file(outjson)
        run_meta["gpu_processes_after"] = gpu_processes()
        try:
            run_meta["state_gate_after"] = state_gate()
        except Exception as exc:
            run_meta["state_gate_after"] = {"error": f"{type(exc).__name__}: {exc}"}
        run_meta["isolation"] = isolation_report()
        try:
            run_meta["metadata_cache_log_initial"] = json.loads((outdir / "metadata_cache_verification.json").read_text(encoding="utf-8"))
        except Exception as exc:
            run_meta["metadata_cache_log_initial"] = {"error": f"{type(exc).__name__}: {exc}"}
        atomic_json(meta_path, run_meta)
        print(f"[A831_EVAL] node={node} pid={os.getpid()} status={run_meta['status']} "
              f"wall_s={run_meta['wall_s']:.3f} capture={run_meta.get('capture')}", flush=True)
    if err is not None:
        return 1
    return 0


# ---------------------------------------------------------------------------
# parent supervisor (CPU-side orchestration; launches fresh child per node)
# ---------------------------------------------------------------------------
def terminate_group(proc: subprocess.Popen, grace: float = 10.0) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except Exception:
        pgid = None
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def launch_node(node: str, args, outroot: Path) -> dict:
    outdir = node_outdir(outroot, node, args.attempt_label)
    info = resolve_checkpoint_dir(node, args.run_dir if args.run_dir and args.nodes_selected == [node] else None)
    record = {"node": node, "outdir": str(outdir), "start_iso": now_iso()}
    if not info["ready"]:
        record.update(status="error", error=f"checkpoint not ready: {info['reason']}")
        return record
    print(f"[A831_EVAL] node={node} checkpoint_dir={info['checkpoint_dir']} outdir={outdir}", flush=True)

    st = output_status(outdir)
    if st["state"] in ("complete", "complete_unvalidated"):
        if st["state"] == "complete_unvalidated":
            val = validate_outputs(outdir, node=node)
            atomic_json(outdir / "output_validation.json", val)
            if val["ok"]:
                st = {"state": "complete", "reasons": []}
            else:
                st = {"state": "incomplete", "reasons": val["errors"]}
        if st["state"] == "complete":
            print(f"[A831_EVAL] node={node} SKIP existing complete outputs: {outdir}", flush=True)
            record.update(status="skipped_complete", outdir=str(outdir))
            return record
    if outdir.exists():
        record.update(status="error", error=f"output dir exists but incomplete ({st['reasons']}); pass --attempt-label")
        return record

    static = static_checks()
    if not static["ok"]:
        record.update(status="error", error=f"static checks failed: {static['errors']}")
        return record
    hashes = checkpoint_hashes(info, node)
    if not hashes["preflight_match"]:
        record.update(status="error", error=f"checkpoint preflight hash mismatch: {hashes['expected_mismatches']}")
        return record
    try:
        gate_before = state_gate()
    except Exception as exc:
        record.update(status="error", error=f"state gate: {exc}")
        return record
    if args.time_limit_s <= 0:
        record.update(status="error", error="time limit must be positive")
        return record

    outroot.mkdir(parents=True, exist_ok=True)
    lock_path = outroot / ".a831_eval.lock"
    lock_fh = lock_path.open("w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fh.close()
        record.update(status="error", error=f"another eval holds lock {lock_path}")
        return record
    try:
        outdir.mkdir(parents=True, exist_ok=False)
        env, removed = clean_child_env(outdir)
        start_epoch = time.time()
        deadline = start_epoch + float(args.time_limit_s)
        cmd = [sys.executable, "-u", str(THIS), "--worker", "--node", node,
               "--outdir", str(outdir), "--checkpoint-dir", info["checkpoint_dir"],
               "--deadline-epoch", f"{deadline:.6f}"]
        shell_cmd = (f"cd {shlex.quote(str(ROOT))} && source scripts/setup_project_env.sh && "
                     f"PYTHONPATH={shlex.quote(str(HOOK_DIR))} PYTHONHASHSEED=42 "
                     f"P1EVAL_META_CACHE_LOG={shlex.quote(str(outdir / 'metadata_cache_verification.json'))} "
                     f"ACP_DATASET={shlex.quote(str(DATASET))} HOME={shlex.quote(str(ROOT / 'tmp/home'))} "
                     + " ".join(shlex.quote(x) for x in cmd))
        launch = {
            "node": node, "checkpoint_dir": info["checkpoint_dir"],
            "checkpoint_hashes": hashes["hashes"],
            "preflight_expected": hashes["preflight_expected"],
            "env_overrides": {k: env[k] for k in (
                "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "P1EVAL_META_CACHE", "P1EVAL_META_CACHE_LOG",
                "PYTHONHASHSEED", "PYTHONUNBUFFERED", "PYTHONNOUSERSITE", "WANDB_MODE", "ACP_DATASET", "HOME", "MUJOCO_GL")},
            "removed_env_keys": sorted(removed),
            "command": cmd,
            "shell_command": shell_cmd,
            "time_limit_s": float(args.time_limit_s),
            "state_gate_before": gate_before,
            "start_iso": now_iso(),
            "start_epoch": start_epoch,
            "pid": os.getpid(),
        }
        atomic_json(outdir / "launch.json", launch)
        log_path = outdir / "eval.log"
        log_fh = log_path.open("wb")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
        launch["child_pid"] = proc.pid
        atomic_json(outdir / "launch.json", launch)
        timed_out = False
        paused_detected = None
        last_gate = start_epoch
        status = "unknown"
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    status = "returned" if rc == 0 else "error"
                    break
                now = time.time()
                if now >= deadline:
                    timed_out = True
                    status = "timeout_killed"
                    terminate_group(proc)
                    break
                if now - last_gate >= 5.0:
                    last_gate = now
                    try:
                        state_gate()
                    except Exception as exc:
                        paused_detected = f"{type(exc).__name__}: {exc}"
                        status = "paused_killed"
                        terminate_group(proc)
                        break
                time.sleep(min(0.5, max(0.05, deadline - now)))
        except BaseException:
            if proc.poll() is None:
                terminate_group(proc)
            log_fh.close()
            raise
        log_fh.close()
        end_epoch = time.time()
        wall_s = end_epoch - start_epoch
        exitcode = proc.poll()
        # read final metadata cache log after child atexit
        cache_path = outdir / "metadata_cache_verification.json"
        if not cache_path.is_file():
            atomic_json(outdir / "cache_validation.json", {"ok": False, "errors": ["metadata cache log missing"]})
        # update run_meta if child did not finish writing (timeout/pause/crash)
        rm_path = outdir / "run_meta.json"
        try:
            if rm_path.is_file():
                rm = json.loads(rm_path.read_text(encoding="utf-8"))
                if rm.get("status") in ("starting", "running") and status != "returned":
                    rm["status"] = status
                    rm["error"] = rm.get("error") or (
                        f"parent killed child: timed_out={timed_out} paused={paused_detected} exitcode={exitcode}")
                    rm["end_iso"] = now_iso()
                    rm["end_epoch"] = end_epoch
                    rm["wall_s"] = wall_s
                    atomic_json(rm_path, rm)
        except Exception as exc:
            launch["run_meta_update_error"] = str(exc)
        sup = {
            "node": node, "status": status, "exitcode": exitcode, "timed_out": timed_out,
            "paused_detected": paused_detected, "wall_s": wall_s, "time_limit_s": float(args.time_limit_s),
            "child_pid": proc.pid, "start_iso": launch["start_iso"], "end_iso": now_iso(),
            "start_epoch": start_epoch, "end_epoch": end_epoch,
            "eval_log": str(log_path), "cache_log": str(cache_path),
        }
        atomic_json(outdir / "supervisor.json", sup)
        val = validate_outputs(outdir, node=node)
        atomic_json(outdir / "output_validation.json", val)
        cache_summary = {"ok": val["checks"].get("metadata_cache", {}).get("lossless_verified") is True,
                         "errors": [], "checks": val["checks"].get("metadata_cache", {})}
        if not cache_summary["ok"]:
            cache_summary["errors"].append("metadata cache not validated")
        atomic_json(outdir / "cache_validation.json", cache_summary)
        if status != "returned":
            val["ok"] = False
            val["errors"].append(f"child status={status} exitcode={exitcode} timed_out={timed_out} paused={paused_detected}")
            atomic_json(outdir / "output_validation.json", val)
        record.update(status=("ok" if val["ok"] else "error"), outdir=str(outdir),
                      exitcode=exitcode, timed_out=timed_out, paused_detected=paused_detected,
                      wall_s=wall_s, validation_ok=val["ok"], validation_errors=val["errors"])
        if not val["ok"]:
            record["error"] = "; ".join(val["errors"][:5])
        return record
    finally:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fh.close()


def make_plan(selected: list[str], outroot: Path, attempt_label: str, run_dir: str | None, state_path: Path | None = None) -> dict:
    static = static_checks()
    try:
        gate = {"ok": True, **state_gate(state_path)}
    except Exception as exc:
        gate = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    rows = []
    for node in selected:
        info = resolve_checkpoint_dir(node, run_dir if (run_dir and len(selected) == 1) else None)
        outdir = node_outdir(outroot, node, attempt_label)
        row = dict(info)
        row["outdir"] = str(outdir)
        row["output_status"] = output_status(outdir)
        row["argv"] = build_argv(info["model"], outdir) if info["ready"] else build_argv(f"<{node}:model_{info['iteration']}.pt>", outdir)
        if info["ready"]:
            try:
                row["checkpoint_hashes"] = checkpoint_hashes(info, node)
            except Exception as exc:
                row["checkpoint_hashes"] = {"error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
    return {
        "ok": bool(static["ok"]),
        "mode": "plan",
        "root": str(ROOT), "outroot": str(outroot), "attempt_label": attempt_label,
        "time_limit_s_default": 900.0,
        "dataset": str(DATASET), "metadata_yaml": str(META_YAML),
        "protocol": {
            "task": TASK, "mode": "robust", "noise": NOISE, "seed": SEED,
            "episodes": EPISODES, "num_envs": NUM_ENVS, "max_steps": MAX_STEPS,
            "batch_count": 1, "batch_clips": [MOTION_ID], "clip_name": CLIP_NAME,
            "terrain_id": TERRAIN_ID, "start": "phase0 (eval_tracker start.mode='start')",
            "robust_args": list(ROBUST_ARGS), "clip_regex": clip_regex(),
            "full_scene": {"clips": EXPECTED_FULL_CLIPS, "terrains": EXPECTED_FULL_TERRAINS,
                           "metadata_loads_expected": EXPECTED_FULL_TERRAINS},
            "upstream_eval_tracker": str(EVAL_PATH),
            "capture": "artifacts/phase1_diagnosis/B/scripts/diag_capture.py (reversible passive patch, unchanged scoring)",
        },
        "static": static,
        "state_gate": gate,
        "default_nodes": list(DEFAULT_NODES),
        "optional_nodes": [n for n in ALL_NODES if NODES[n]["optional"]],
        "nodes": rows,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_selection(args) -> list[str]:
    if args.nodes:
        raw = [x.strip() for x in args.nodes.split(",") if x.strip()]
        if raw == ["all"]:
            return list(ALL_NODES)
        unknown = [x for x in raw if x not in NODES]
        if unknown:
            raise SystemExit(f"unknown nodes: {unknown}; valid: {list(NODES)}")
        if len(set(raw)) != len(raw):
            raise SystemExit("duplicate node in --nodes")
        return raw
    if args.node:
        return [args.node]
    return list(DEFAULT_NODES)


def main() -> int:
    ap = argparse.ArgumentParser(description="A831 single-clip robust eval entry (serial fresh process per node).")
    ap.add_argument("--node", choices=list(NODES), help="run one node")
    ap.add_argument("--nodes", help="comma-separated nodes, or 'all' (includes optional H0)")
    ap.add_argument("--all", action="store_true", help="default A831 nodes 1000,2000,3000")
    ap.add_argument("--plan", "--dry-run", dest="plan", action="store_true", help="read-only plan/preflight")
    ap.add_argument("--time-limit-s", type=float, default=900.0, help="hard per-node child wall limit [s]")
    ap.add_argument("--outroot", default=str(DEFAULT_OUTROOT), help="output root (default artifacts/A831/B/eval)")
    ap.add_argument("--attempt-label", default="", help="suffix for a new attempt dir when an incomplete dir exists")
    ap.add_argument("--run-dir", default="", help="explicit checkpoint run dir (single node only)")
    ap.add_argument("--json", action="store_true", help="print JSON plan/summary")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--outdir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--checkpoint-dir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        if not (args.node and args.outdir and args.checkpoint_dir):
            raise SystemExit("--worker needs --node --outdir --checkpoint-dir (internal use)")
        return worker_main(args)

    if args.all:
        if args.node or args.nodes:
            raise SystemExit("use only one of --node/--nodes/--all")
        args.nodes_selected = list(DEFAULT_NODES)
    else:
        args.nodes_selected = parse_selection(args)
    if args.run_dir and len(args.nodes_selected) != 1:
        raise SystemExit("--run-dir requires exactly one node")
    outroot = Path(args.outroot).resolve()
    if args.plan:
        payload = make_plan(args.nodes_selected, outroot, args.attempt_label, args.run_dir or None)
        if args.json:
            print(json.dumps(clean_json(payload), ensure_ascii=False, indent=1))
        else:
            print(f"static_ok={payload['static']['ok']} gate_ok={payload['state_gate'].get('ok')} "
                  f"outroot={payload['outroot']}")
            for r in payload["nodes"]:
                print(f"  {r['node']}: ready={r['ready']} out={r['output_status']['state']} "
                      f"ckpt={r['checkpoint_dir'] or r['reason']}")
        return 0 if payload["static"]["ok"] else 1

    results = []
    rc = 0
    for node in args.nodes_selected:
        rec = launch_node(node, args, outroot)
        results.append(rec)
        print(f"[A831_EVAL] DONE node={node} status={rec.get('status')} "
              f"wall_s={rec.get('wall_s')} validation_ok={rec.get('validation_ok')} "
              f"error={rec.get('error', '')}", flush=True)
        if rec.get("status") not in ("ok", "skipped_complete"):
            rc = 1
        if rec.get("status") == "error" and rec.get("timed_out"):
            rc = 124
    if args.json:
        print(json.dumps(clean_json({"mode": "run", "results": results}), ensure_ascii=False, indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
