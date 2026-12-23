#!/usr/bin/env python3
"""Run one arm (baseline robust action noise 0.1, or contrast `--noise 0`) of the
six-clip paired H0-30000 evaluation with passive capture.

Seeding mirrors scripts/p1eval_select.py --execute exactly:
  * PYTHONHASHSEED=42 (re-exec once if absent), then random / numpy / torch seed 42
  * cfg.seed = 42 installed through wrapper load_env_cfg/load_env_cls hooks
  * original InstinctMJ ..., eval_tracker.py is untouched on disk; main() is
    compiled in memory from a reversible patch (only passive capture) and bound.
The only argument difference between the two arms is `--noise 0.1` vs `--noise 0`
(the sampled randn tensor is still drawn in both arms).  Everything else uses
the Phase-1 robust argv (mode robust, episodes 8, max-steps 2500, thresholds)
with num-envs 48 so the six clips x 8 episodes form one batch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
SCRIPTS = B_DIR / "scripts"
PROJECT_ROOT = Path("/root/gpufree-data/ACP")
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import diag_capture as dc
from p1eval_common import DATASET_REL, ROBUST_ARGV, TASK, anchored_regex
from p1eval_seed import EVAL_SEED, ensure_hash_seed, host_seed, install_env_seed, seed_sidecar

MOTION_IDS = (831, 208, 67, 829, 636, 418)
PAIRINGS_JSON = PROJECT_ROOT / "artifacts/phase1/eval/pairings_863.json"
DEFAULT_CKPT = (
    PROJECT_ROOT
    / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/model_30000.pt"
)
DEFAULT_SIDECAR = DEFAULT_CKPT.with_name("acp_state_30000.pt")
EXPECTED_EVAL_SHA = dc.UPSTREAM_SHA256


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clip_names_for_motion_ids() -> list[tuple[int, str]]:
    data = json.loads(PAIRINGS_JSON.read_text())
    rows = data["clips"]
    wanted = set(int(x) for x in MOTION_IDS)
    out = [(int(r["motion_id"]), r["motion_name"]) for r in rows if int(r["motion_id"]) in wanted]
    if sorted(x[0] for x in out) != sorted(wanted):
        raise SystemExit(f"motion id map incomplete: {out}")
    return out


def state_gate() -> dict:
    st = json.loads((PROJECT_ROOT / "PROJECT_STATE.json").read_text())
    status = st.get("status")
    if status in ("PAUSING", "PAUSED_QUOTA", "PAUSED_USER") or st.get("pause_reason") in ("PAUSED_QUOTA", "PAUSED_USER"):
        raise SystemExit(f"PROJECT_STATE gates launch: status={status!r} pause_reason={st.get('pause_reason')!r}")
    return {
        "status": status,
        "phase": st.get("phase"),
        "diagnosis_gpu_limit_s": st.get("diagnosis_gpu_limit_s"),
        "diagnosis_gpu_s": st.get("diagnosis_gpu_s"),
        "updated_at": st.get("updated_at"),
        "pause_reason": st.get("pause_reason"),
        "quota_exhausted_agent": st.get("quota_exhausted_agent"),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("base", "noise0"))
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--noise", type=float, default=None, help="override action noise std (default 0.1 base / 0.0 noise0)")
    args = ap.parse_args()
    noise = args.noise if args.noise is not None else (0.1 if args.arm == "base" else 0.0)
    outdir = Path(args.outdir).resolve()
    if B_DIR.resolve() not in outdir.parents and outdir != B_DIR.resolve():
        raise SystemExit(f"outdir must stay under {B_DIR}: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    start_epoch = time.time()
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    pid = os.getpid()

    # Same restart as p1eval_select for PYTHONHASHSEED=42
    ensure_hash_seed(EVAL_SEED)

    gate = state_gate()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint missing: {ckpt}")
    sidecar = ckpt.with_name("acp_state_30000.pt")
    if not sidecar.is_file():
        raise SystemExit(f"acp_state sidecar missing: {sidecar}")
    eval_path = PROJECT_ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"
    pre_sha = _sha_file(eval_path)
    if pre_sha != EXPECTED_EVAL_SHA:
        raise SystemExit(f"eval_tracker.py hash changed before run: {pre_sha}")
    clips = clip_names_for_motion_ids()
    names = [n for _, n in clips]
    pattern = anchored_regex(names)

    # Phase-1 robust argv, only num_envs changed to 6 clips x 8 episodes in one batch
    robust = list(ROBUST_ARGV)
    if "--num-envs" not in robust or "--episodes" not in robust:
        raise SystemExit("unexpected ROBUST_ARGV shape")
    idx = robust.index("--num-envs")
    robust[idx + 1] = "48"
    if robust.count("--episodes") != 1 or robust[robust.index("--episodes") + 1] != "8":
        raise SystemExit("unexpected ROBUST_ARGV shape")
    dataset = str(PROJECT_ROOT / DATASET_REL)
    out_json = outdir / "robust_eval.json"
    argv = [
        "eval_tracker.py", str(ckpt), "--task", TASK, *robust,
        "--noise", repr(float(noise)), "--clip-regex", pattern, "--out", str(out_json),
    ]

    os.environ["ACP_DATASET"] = dataset
    os.environ["HOME"] = str(PROJECT_ROOT / "tmp" / "home")
    os.chdir(PROJECT_ROOT)
    seeded = host_seed(EVAL_SEED, allow_cuda=True)

    run_meta = {
        "arm": args.arm,
        "noise_std_network_units": float(noise),
        "pid": pid,
        "start_iso": start_iso,
        "start_epoch": start_epoch,
        "cwd": str(PROJECT_ROOT),
        "dataset": dataset,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": _sha_file(ckpt),
        "acp_state": str(sidecar),
        "acp_state_sha256": _sha_file(sidecar),
        "eval_tracker": str(eval_path),
        "eval_tracker_sha256_before": pre_sha,
        "motion_ids": list(MOTION_IDS),
        "clip_names": names,
        "clip_regex": pattern,
        "argv": argv,
        "seed": EVAL_SEED,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "host_seed": seeded,
        "state_gate_before": gate,
        "gpu_processes_before": gpu_processes(),
        "status": "starting",
    }
    meta_path = outdir / "run_meta.json"
    meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=1) + "\n")

    sidecar_seed = seed_sidecar(out_json)
    sidecar_seed.write_text(json.dumps({
        "seed": EVAL_SEED, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "host_seed": seeded, "arm": args.arm, "noise": float(noise),
        "wrapper": "artifacts/phase1_diagnosis/B/scripts/run_arm.py (mirrors p1eval_select.execute)",
        "clip_regex": pattern, "argv_tail": argv[1:],
    }, ensure_ascii=False, indent=1) + "\n")

    # Build the patched main in memory (upstream file untouched)
    full_source = eval_path.read_text()
    base_dir = outdir / "patch"
    patched_main, proof = dc.build_main_source(full_source, path=eval_path, base=base_dir)
    run_meta["patch_proof"] = proof

    recorder = dc.CaptureRecorder(outdir=outdir, arm=args.arm, noise_mult=float(noise), extra={
        "run_meta": {k: run_meta[k] for k in ("pid", "dataset", "checkpoint_sha256", "acp_state_sha256", "clip_names", "clip_regex")},
    })
    import instinct_mj.scripts.acp.eval_tracker as eval_tracker

    observed: dict = {}
    install_env_seed(eval_tracker, EVAL_SEED, observed)
    eval_tracker._p1d = recorder
    ns = eval_tracker.__dict__
    exec(compile(patched_main, "<eval_tracker.main.patched>", "exec"), ns)
    run_meta["observed_seed"] = observed
    sys.argv = argv
    err = None
    cap = None
    try:
        eval_tracker.main()
        run_meta["status"] = "returned"
    except BaseException as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        run_meta["status"] = "error"
        run_meta["error"] = err
        run_meta["traceback"] = traceback.format_exc()
    finally:
        try:
            cap = recorder.save(extra_meta={"run_status": run_meta["status"]})
            run_meta["capture"] = cap
        except Exception as exc:  # noqa: BLE001
            run_meta["capture_save_error"] = f"{type(exc).__name__}: {exc}"
            run_meta["capture_save_traceback"] = traceback.format_exc()
        end_epoch = time.time()
        run_meta["end_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        run_meta["end_epoch"] = end_epoch
        run_meta["wall_s"] = end_epoch - start_epoch
        run_meta["gpu_s_accounted"] = end_epoch - start_epoch
        run_meta["eval_tracker_sha256_after"] = _sha_file(eval_path)
        run_meta["eval_tracker_unchanged"] = run_meta["eval_tracker_sha256_after"] == pre_sha
        if out_json.is_file():
            run_meta["raw_eval_json"] = str(out_json)
            run_meta["raw_eval_sha256"] = _sha_file(out_json)
        run_meta["gpu_processes_after"] = gpu_processes()
        try:
            run_meta["state_gate_after"] = state_gate()
        except SystemExit as exc:
            run_meta["state_gate_after"] = {"gate": str(exc)}
        meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=1) + "\n")
        print(f"[P1D_RUN] arm={args.arm} pid={pid} status={run_meta['status']} wall_s={run_meta['wall_s']:.3f} capture={cap}", flush=True)
    if err is not None:
        raise SystemExit(f"evaluation failed: {err}")


if __name__ == "__main__":
    main()
