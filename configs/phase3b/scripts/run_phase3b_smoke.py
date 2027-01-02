#!/usr/bin/env python3
"""Phase 3B T1 GPU smoke driver (all 5 preregistered checks). CPU-safe to import/dry-run.

This script is the ONLY-ON-GPU T1 deliverable of T0-B; it is NOT executed during T0-B.
It implements the five T1 smoke checks of ``t0_protocol_and_design_audit_d.md`` §4:

  1. Isolated matched controls (seeds 42 and 43): bitwise pre-update parity between the
     ``aux_height_weight=0.0`` control and ``aux_height_weight=1.0`` D' under the locked
     1024-env matched profile (hashes of ac/encoder, wm, latent_dec, critic, normalizers,
     CPU + CUDA RNG states, post-hook reset qpos/qvel, clip/frame IDs, warmup actions,
     first sampled windows env/age0/s1 and depth stacks).
  2. Fresh 1024-env 15-iteration WM-only run (``aux_height_weight=1.0``, wm_only_iters=500):
     150 WM steps executed, finite losses/targets/grads/params/moments, nonzero
     depth_enc/height_head updates, exact zero ac.actor change, zero policy updates;
     separate ``ac.act_inference(pol_norm(obs))`` check (finite, 469-d actor, 0 height_head
     calls, bitwise invariance under head perturbation on a replica); real CUDA
     ``ExactHeightScanner`` vs independent full-grid crop [2:9,4:13] <= 1e-5 m.
  3. CUDA Graph capture & replay: 3 eager warmups + capture on call 4 + >=2 changed-input
     replays + target-only change test, num_captures == 1, stable input/state addresses,
     no fallback, versus a separate eager ``_wm_step_body`` replica from identical
     pre-step state (atol=1e-5, rtol=1e-4 fp32; exact int counters; max abs/rel diffs).
  4. Fixed eager batch interpretation-only diagnostics: weighted recon vs aux depth_enc
     gradient L2 norms and cosine via autograd.grad, total WM pre-clip norm, recon L1,
     latent rollout error horizons k=1..8, z dispersion, scan MAE flat vs edge cells
     (4-neighbour height diff >= 0.05 m) vs constant 0.0 m predictor, cell counts.
  5. Save/reload smoke checkpoint + sidecar in a fresh subprocess (resume 15 -> 16) and a
     finite next update; PyTorch peak allocated/reserved GiB and sampled nvidia-smi MiB
     recorded separately; timings (startup, capture, check, refill); full Stage 3-1
     budget projection against the 9.0 GPU-h advisory planning line.

Usage:
  python run_phase3b_smoke.py                 # dry-run plan (no GPU touched)
  python run_phase3b_smoke.py --execute       # T1 GPU execution (authorized separately)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
HOOK_DIR = SCRIPTS_DIR / "hook"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
MOTION_SET = ROOT / "artifacts/phase1b/motion_set_phase1b.json"
H0_PARAMS_DIR = (
    ROOT
    / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"
)
TASK = "Instinct-ACP-Depth-Track-G1-v1"
SMOKE_ROOT = (ROOT / "artifacts/phase3b/T1_smoke").resolve()
SMOKE_EXP_ROOT = (ROOT / "experiments/phase3b/T1_smoke").resolve()
DEFAULT_LEDGER = ROOT / "artifacts/phase3b/budget_ledger.json"
PROJECT_STATE = ROOT / "PROJECT_STATE.json"
AUX_HEAD_KEYS = ("0.weight", "0.bias", "2.weight", "2.bias")
AUX_HEAD_PARAM_COUNT = 16447
SCAN_NY, SCAN_NX = 11, 17
TRACKER_Y, TRACKER_X = slice(2, 9), slice(4, 13)
SCAN_OFFSET = 0.5
HIST_TRAIN_SEGS_S = {  # archived B42-D + B43-D formal training segment wall times (ledger)
    "B42-D_0_2000": 3367.872708, "B42-D_2000_4000": 3288.392591,
    "B43-D_0_2000": 3324.163000, "B43-D_2000_4000": 3264.180141,
}
HIST_EVAL_FINAL_S = 600.4
HIST_EVAL_MID_S = 581.3

sys.path.insert(0, str(SCRIPTS_DIR))
import budget_ledger_p3b as BL  # noqa: E402

now_iso = BL.now_iso
atomic_json = BL.atomic_json
load_json = BL.load_json


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_torch_tensor(x: Any):
    """Unwrap TorchArray / wp.array proxies into a genuine torch.Tensor; raise TypeError on anything else."""
    import torch

    if isinstance(x, torch.Tensor):
        return x
    # mjlab TorchArray keeps the zero-copy torch view in ``_tensor`` (mjlab/sim/sim_data.py:15-79).
    cand = getattr(x, "_tensor", None)
    if isinstance(cand, torch.Tensor):
        return cand
    if type(x).__name__ == "TorchArray" and callable(getattr(x, "detach", None)):
        cand = x.detach()
        if isinstance(cand, torch.Tensor):
            return cand
    try:
        import warp as wp  # type: ignore
    except Exception:  # noqa: BLE001
        wp = None
    if wp is not None and isinstance(x, wp.array):
        try:
            t = wp.to_torch(x)
        except Exception as exc:  # noqa: BLE001
            if int(getattr(x, "size", 1)) == 0:
                t = torch.zeros(tuple(int(d) for d in x.shape), dtype=wp.dtype_to_torch(x.dtype))
            else:
                raise TypeError(f"wp.array could not be converted to torch.Tensor: {exc}") from exc
        if isinstance(t, torch.Tensor):
            return t
    raise TypeError(
        f"unsupported tensor-like object {type(x).__module__}.{type(x).__name__}; "
        "expected torch.Tensor, TorchArray, or wp.array"
    )


def _tensor_hash(t) -> str:
    import numpy as np

    tt = _as_torch_tensor(t)
    try:
        arr = tt.detach().cpu().contiguous().numpy()
    except Exception:  # noqa: BLE001
        arr = tt.detach().cpu().contiguous().to_dense().numpy() if hasattr(tt, "to_dense") else tt.detach().cpu().contiguous().numpy()
    return sha256_bytes(b"%s|%s|" % (str(arr.dtype).encode(), str(arr.shape).encode()) + arr.tobytes())


def hash_state_dict(sd: dict) -> dict[str, str]:
    return {str(k): _tensor_hash(v) for k, v in sorted(sd.items()) if hasattr(v, "detach")}


def hash_module(module) -> dict[str, Any]:
    """Structured module hash: state-dict hashes separated from the parameter digest (D #3)."""
    state = hash_state_dict(module.state_dict())
    params_sha = sha256_bytes("".join(_tensor_hash(p) for p in module.parameters()).encode())
    return {
        "state": state,
        "params_sha256": params_sha,
        "param_count": int(sum(int(p.numel()) for p in module.parameters())),
    }


def hash_rng_state() -> dict[str, Any]:
    import numpy as np
    import random
    import torch

    np_state = np.random.get_state()
    np_full = sha256_bytes(
        repr(
            (
                str(np_state[0]),
                np.asarray(np_state[1], dtype=np.uint32).tobytes(),
                int(np_state[2]),
                int(np_state[3]),
                float(np_state[4]),
            )
        ).encode()
    )
    out: dict[str, Any] = {
        "torch_cpu": sha256_bytes(torch.random.get_rng_state().numpy().tobytes()),
        "python_random": sha256_bytes(repr(random.getstate()).encode()),
        "numpy_full": np_full,
        "numpy_pos": int(np_state[2]),
        "numpy_has_gauss": int(np_state[3]),
        "numpy_cached_gaussian": float(np_state[4]),
    }
    if torch.cuda.is_available():
        out["torch_cuda_all"] = [sha256_bytes(s.numpy().tobytes()) for s in torch.cuda.get_rng_state_all()]
    else:
        out["torch_cuda_all"] = []
    return out


def _new_collect_stats() -> dict[str, list]:
    """Exact 6-list stats dict required by ``ACPRunner.collect`` (runner.py:1507-1509)."""
    return {"ep_len": [], "term": [], "done": [], "jl_soft": [], "rec_episodes": [], "rec_samples": []}


def _all_input_copy_exact(rec: dict[str, Any]) -> bool:
    """D #5: explicitly inspect every per-key input-copy booleans (never truthiness of dict_values)."""
    ic = rec.get("input_copy_exact")
    if not isinstance(ic, dict) or not ic:
        return False
    return all(bool(v) for v in ic.values())


DIAG_GRAD_KEYS = (
    "encoder_grad_norm_recon",
    "encoder_grad_norm_aux",
    "encoder_grad_cosine",
    "total_wm_pre_clip_grad_norm",
)
DIAG_LOSS_KEYS = ("recon_l1", "aux_height_loss", "wm_dynamics_loss", "latent_loss")
SCAN_MAE_KEYS = (
    "pred_flat_mae",
    "pred_edge_mae",
    "const0_flat_mae",
    "const0_edge_mae",
    "flat_cell_count",
    "edge_cell_count",
    "flat_empty",
    "edge_empty",
)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _validate_diag_payload(data: Any) -> list[str]:
    """Validate the clean D #7/#12 diagnostics schema produced by ``child_diag``."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["diagnostics payload is not a dict"]
    grads = data.get("grads")
    if not isinstance(grads, dict):
        errs.append("missing grads dict")
    else:
        for k in DIAG_GRAD_KEYS:
            if k not in grads or not _is_finite_number(grads[k]):
                errs.append(f"grads.{k} missing/non-finite: {grads.get(k)!r}")
    losses = data.get("losses")
    if not isinstance(losses, dict):
        errs.append("missing losses dict")
    else:
        for k in DIAG_LOSS_KEYS:
            if k not in losses or not _is_finite_number(losses[k]):
                errs.append(f"losses.{k} missing/non-finite: {losses.get(k)!r}")
    lr = data.get("latent_rollout_horizon_err")
    if not isinstance(lr, list) or len(lr) != 8 or not all(_is_finite_number(v) for v in lr):
        errs.append(f"latent_rollout_horizon_err must be an ordered 8-float finite list, got {lr!r}")
    lr_d = data.get("latent_rollout_horizon_err_by_k")
    if not isinstance(lr_d, dict) or set(lr_d.keys()) != {f"k={i}" for i in range(1, 9)}:
        errs.append(f"latent_rollout_horizon_err_by_k keys invalid: {sorted(lr_d.keys()) if isinstance(lr_d, dict) else lr_d!r}")
    elif isinstance(lr, list) and len(lr) == 8:
        for i in range(1, 9):
            if not _is_finite_number(lr_d.get(f"k={i}")) or abs(float(lr_d[f"k={i}"]) - float(lr[i - 1])) > 1e-12:
                errs.append(f"latent_rollout_horizon_err_by_k k={i} mismatch")
                break
    if not _is_finite_number(data.get("z_dispersion")):
        errs.append(f"z_dispersion must be a finite float, got {data.get('z_dispersion')!r}")
    sm = data.get("scan_mae")
    if not isinstance(sm, dict):
        errs.append("missing scan_mae dict")
    else:
        for k in SCAN_MAE_KEYS:
            if k not in sm:
                errs.append(f"scan_mae.{k} missing")
        fc, ec = sm.get("flat_cell_count"), sm.get("edge_cell_count")
        fe, ee = sm.get("flat_empty"), sm.get("edge_empty")
        if not isinstance(fc, int) or isinstance(fc, bool) or fc < 0:
            errs.append(f"scan_mae.flat_cell_count invalid: {fc!r}")
        if not isinstance(ec, int) or isinstance(ec, bool) or ec < 0:
            errs.append(f"scan_mae.edge_cell_count invalid: {ec!r}")
        if not isinstance(fe, bool) or not isinstance(ee, bool):
            errs.append("scan_mae flat_empty/edge_empty must be bool")
        else:
            if isinstance(fc, int) and not isinstance(fc, bool) and fe != (fc == 0):
                errs.append("scan_mae flat_empty inconsistent with flat_cell_count")
            if isinstance(ec, int) and not isinstance(ec, bool) and ee != (ec == 0):
                errs.append("scan_mae edge_empty inconsistent with edge_cell_count")
            if fe and ee:
                errs.append("scan_mae both strata empty")
        for stratum, empty, cnt in (("flat", fe, fc), ("edge", ee, ec)):
            p_val, c_val = sm.get(f"pred_{stratum}_mae"), sm.get(f"const0_{stratum}_mae")
            if empty is True:
                if p_val is not None or c_val is not None:
                    errs.append(f"scan_mae {stratum}_empty=True requires null MAEs, got {p_val!r}/{c_val!r}")
            elif empty is False:
                if not _is_finite_number(p_val) or not _is_finite_number(c_val):
                    errs.append(f"scan_mae non-empty {stratum} stratum requires finite MAEs, got {p_val!r}/{c_val!r}")
            if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt < 0:
                errs.append(f"scan_mae {stratum}_cell_count negative")
    return errs


def _graph_sequence_ok(calls: list[dict[str, Any]] | None) -> bool:
    """R2 P1 #5: exact warmup/capture/replay sequence for 7 calls (capture on call 4; calls 5..7 replay)."""
    if not isinstance(calls, list) or len(calls) != 7:
        return False
    try:
        return bool(
            [c["warmup_left_before"] for c in calls[:4]] == [3, 2, 1, 0]
            and [c["warmup_left_after"] for c in calls[:4]] == [2, 1, 0, 0]
            and all(
                c["num_captures_before"] == 0 and c["num_captures_after"] == 0 and not c["graph_exists_after"]
                for c in calls[:3]
            )
            and calls[3]["num_captures_before"] == 0 and calls[3]["num_captures_after"] == 1
            and (not calls[3]["graph_exists_before"]) and calls[3]["graph_exists_after"]
            and calls[3]["capture_kind"] == "capture"
            and all(
                c["num_captures_before"] == 1 and c["num_captures_after"] == 1
                and c["graph_exists_before"] and c["graph_exists_after"]
                for c in calls[4:]
            )
        )
    except (KeyError, TypeError, IndexError):
        return False


def _edge_flags_y_major(grid) -> Any:
    """4-neighbour height-diff >= 0.05 m edge flags on a y-major ``[B, 7, 9]`` tracker grid.

    ``TRACKER_Y = slice(2, 9)`` is 7 rows (y) and ``TRACKER_X = slice(4, 13)`` is 9 cols (x),
    so the flattened 63-cell scan is reshaped ``[B, 7, 9]`` (y-major) -- NOT ``[B, 9, 7]``.
    """
    import torch

    d = torch.zeros_like(grid)
    if grid.shape[-2] > 1:
        dy = (grid[:, 1:, :] - grid[:, :-1, :]).abs()
        d[:, 1:, :] = torch.maximum(d[:, 1:, :], dy)
        d[:, :-1, :] = torch.maximum(d[:, :-1, :], dy)
    if grid.shape[-1] > 1:
        dx = (grid[:, :, 1:] - grid[:, :, :-1]).abs()
        d[:, :, 1:] = torch.maximum(d[:, :, 1:], dx)
        d[:, :, :-1] = torch.maximum(d[:, :, :-1], dx)
    return d >= 0.05


def _gather_done_samples(data_s1, rows, done_mask):
    """Gather terminal pre-reset ``s1`` rows from a [n_rows, N, state_dim] buffer and [n_rows, N] mask.

    Returns ``(terminal_states [nnz, state_dim], t_idx, e_idx)`` using ``done_mask.nonzero(as_tuple=True)``.
    """
    import torch

    t_idx, e_idx = done_mask.nonzero(as_tuple=True)
    if int(t_idx.numel()) == 0:
        state_dim = int(data_s1.shape[-1])
        return data_s1.new_empty((0, state_dim)), t_idx, e_idx
    states = data_s1[rows[t_idx], e_idx]
    return states.reshape(-1, int(data_s1.shape[-1])), t_idx, e_idx


# ---------------------------------------------------------------------------
# Real environment / runner builders (mirroring train_on_dataset + eval_tracker)
# ---------------------------------------------------------------------------
def _prepare_dataset_env() -> None:
    os.environ["ACP_DATASET"] = str(DATASET)
    os.environ["HOME"] = str((ROOT / "tmp/home").resolve())
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def load_env_cfg_and_classes():
    _prepare_dataset_env()
    import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1
    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls
    from instinct_mj.rl import InstinctRlVecEnvWrapper

    buf = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buf.path = str(DATASET)
    buf.metadata_yaml = str(DATASET / "metadata.yaml")
    return load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls, InstinctRlVecEnvWrapper


def build_env_and_runner(
    *,
    seed: int,
    aux_weight: float,
    num_envs: int,
    cuda_graph_wm: bool = True,
    cuda_graph_policy: bool = True,
    compile: bool = True,
    compile_policy: bool = True,
    wm_only_iters: int = 500,
    max_iterations: int = 15,
    wm_batches: int = 10,
    buffer_steps: int = 1000,
    latent_windows: int = 512,
    latent_recon_images: int = 512,
    log_dir: str | None = None,
    device: str = "cuda:0",
):
    cuda_graph_wm = bool(cuda_graph_wm)
    cuda_graph_policy = bool(cuda_graph_policy)
    if cuda_graph_policy and not cuda_graph_wm:
        raise ValueError("cuda_graph_policy=True requires cuda_graph_wm=True")
    load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls, VecEnv = load_env_cfg_and_classes()
    cfg = load_env_cfg(TASK)
    cfg.seed = int(seed)
    cfg.scene.num_envs = int(num_envs)
    env = load_env_cls(TASK)(cfg=cfg, device=device)
    vec = VecEnv(env, policy_group="policy", critic_group="critic")
    agent = load_instinct_rl_cfg(TASK)
    agent.seed = int(seed)
    agent.device = device
    agent.wm_batch = int(num_envs)
    agent.wm_batches = int(wm_batches)
    agent.pi_batch = int(num_envs)
    agent.wm_only_iters = int(wm_only_iters)
    agent.max_iterations = int(max_iterations)
    agent.save_interval = 1000
    agent.log_interval = 10
    agent.cuda_graph_wm = cuda_graph_wm
    agent.cuda_graph_policy = cuda_graph_policy
    agent.compile = bool(compile)
    agent.compile_policy = bool(compile_policy)
    agent.aux_height_weight = float(aux_weight)
    agent.buffer_steps = int(buffer_steps)
    agent.latent_windows = int(latent_windows)
    agent.latent_recon_images = int(latent_recon_images)
    agent.warmup_steps = 64
    agent.max_iterations = int(max_iterations)
    runner_cls = load_runner_cls(TASK)
    runner = runner_cls(vec, agent.to_dict(), log_dir, device)
    return env, vec, runner, agent


def _flatten_pose_state(flat):
    """flat (..., 59) -> pelvis pos (..., 3), rotation (..., 3, 3)."""
    from instinct_mj.rl.supermimic.mdp import unflatten_state

    bp, bR, *_ = unflatten_state(flat)
    return bp, bR


def build_wm_batch(runner, w=None, *, rng_seed: int | None = None):
    """Mirror ACPRunner.wm_update batch construction (including aux_height_tgt) on a sampled window dict."""
    import torch
    from instinct_mj.rl.supermimic.mdp import unflatten_state

    c = runner.cfg
    if w is None:
        w = runner.buffer.sample_complete_windows(c["wm_batch"], c["wm_window"])
        if w is None:
            raise RuntimeError("no complete WM window available")
    if rng_seed is not None:
        torch.manual_seed(int(rng_seed))
    xi_n = runner.mdp.normalize_xi(runner.xi_of(w["env"], w["xi_dyn"][:, 0]))
    x = {
        "s": w["s"].clone(), "a": w["a"].clone(), "a_prev": w["a_prev"].clone(),
        "xi_n": xi_n.clone(), "s1": w["s1"].clone(), "contact": w["contact"].clone(), "mask": w["mask"].clone(),
    }
    B, k = w["mask"].shape
    Bz = min(int(c["latent_windows"]), B)
    Br = min(int(c["latent_recon_images"]), Bz * k)
    depth0, depth1, recon_in, recon_tgt = runner.buffer.window_depths(w["age0"], w["env"], k, Bz, Br)
    x.update({"depth0": depth0, "depth1": depth1, "recon_in": recon_in, "recon_tgt": recon_tgt})
    with torch.no_grad():
        flat = x["s1"][:Bz].flatten(0, 1)[:Br].float()
        bp1, bR1, *_ = unflatten_state(flat)
        h_tgt = runner.mdp.tracker_scan(runner.mdp.scan(bp1, bR1)).detach()
    if h_tgt.shape != (Br, 63) or h_tgt.dtype != torch.float32:
        raise RuntimeError(f"invalid auxiliary scan layout in smoke batch: {tuple(h_tgt.shape)} {h_tgt.dtype}")
    x["aux_height_tgt"] = h_tgt
    return x, w


# ---------------------------------------------------------------------------
# Check 1 redesign (T1-B-Fix-Check1): integrity, native trace, snapshot/sampling
# isolation, identical-input shared-runner replay and conditional adjudication.
# ---------------------------------------------------------------------------
ORCA_RUN_ID = "run_36ec99387dd9"
PARITY_TRACE_STEPS = 64
PARITY_PHASE_ORDER = ("pre_step", "raw_physics", "post_env_step")
PARITY_REQUIRED_PRE_FIELDS = (
    "runner_obs", "obs_in", "depth_noised_raw", "depth_noised_q",
    "depth_clean_raw", "depth_clean_q", "depth_delay",
    "pol_norm_input", "norm_obs", "ac_inference_out", "pre_noise_rng",
    "action_a_in", "post_action_rng", "qpos_pre", "qvel_pre", "ctrl_pre",
)
PARITY_REQUIRED_RAW_PHYSICS_FIELDS = ("decimation_expected", "substep_count", "substeps")
PARITY_REQUIRED_POST_FIELDS = (
    "obs1", "rew", "dones", "am_action", "raw_s1",
    "depth1_noised_raw", "depth1_noised_q", "depth1_clean_raw", "depth1_clean_q",
    "done_mask", "done_ids", "reset_ids", "post_reset_qpos", "post_reset_qvel", "runner_obs_post",
    "stored_row", "pol_norm_state_end", "wm_in_norm_state_end", "rng_end_of_step", "wm_in_norm_input",
)
PARITY_T0_PRE_FIELDS = (
    "runner_obs", "obs_in", "depth_noised_raw", "depth_noised_q",
    "depth_clean_raw", "depth_clean_q", "depth_delay",
    "norm_obs", "ac_inference_out", "pre_noise_rng", "action_a_in", "post_action_rng",
)
PARITY_RAW_PHYSICS_SPLIT_FIELDS = ("qpos_post", "qvel_post")
PARITY_REQUIRED_SUBSTEP_PRE_FIELDS = (
    "qpos_pre", "qvel_pre", "ctrl_pre", "qacc_warmstart_pre",
    "qfrc_applied_pre", "xfrc_applied_pre", "rng_pre", "rng_pre_full_sha256",
)
PARITY_REQUIRED_SUBSTEP_POST_FIELDS = ("qpos_post", "qvel_post", "solver")
PARITY_REQUIRED_SOLVER_FIELDS = ("fields", "available", "errors", "ok")
PARITY_SUBSTEP_PRE_DIGEST_FIELDS = (
    "qpos_pre", "qvel_pre", "ctrl_pre", "qacc_warmstart_pre", "rng_pre_full_sha256",
)
PARITY_SUBSTEP_PRE_OPTIONAL_DIGEST_FIELDS = ("qfrc_applied_pre", "xfrc_applied_pre")
PARITY_SUBSTEP_POST_DIGEST_FIELDS = ("qpos_post", "qvel_post")
PARITY_SNAPSHOT_SCHEMA = "phase3b_parity_pre_sample_snapshot_v1"
PARITY_SNAPSHOT_MANIFEST_SCHEMA = "phase3b_parity_pre_sample_manifest_v1"
PARITY_REPLAY_PACK_SCHEMA = "phase3b_parity_replay_pack_v1"
PARITY_REPLAY_MANIFEST_SCHEMA = "phase3b_parity_replay_pack_manifest_v1"


def _digest_structured(v: Any) -> str:
    """Bitwise content digest; unwraps TorchArray/wp.array strictly and raises TypeError on unsupported objects."""
    import torch

    if isinstance(v, dict):
        h = hashlib.sha256()
        h.update(b"dict|")
        for k in sorted(v, key=str):
            kb = str(k).encode("utf-8")
            vb = _digest_structured(v[k]).encode("utf-8")
            h.update(len(kb).to_bytes(8, "big"))
            h.update(kb)
            h.update(len(vb).to_bytes(8, "big"))
            h.update(vb)
        return h.hexdigest()
    if isinstance(v, (tuple, list)):
        h = hashlib.sha256()
        h.update(b"seq|")
        for x in v:
            vb = _digest_structured(x).encode("utf-8")
            h.update(len(vb).to_bytes(8, "big"))
            h.update(vb)
        return h.hexdigest()
    try:
        t = _as_torch_tensor(v)
    except TypeError:
        if isinstance(v, (str, int, float, bool)) or v is None:
            return sha256_bytes(("json|" + json.dumps(v, sort_keys=True, separators=(",", ":"), default=str)).encode("utf-8"))
        raise
    return _tensor_hash(t)


def _finite_structured(v: Any) -> bool | None:
    """Return False if any tensor/float in ``v`` is non-finite; True if verified finite; None for non-float scalars.

    Uses ``_as_torch_tensor`` strictly: unsupported objects raise TypeError and can never silently return None.
    """
    import math
    import torch

    if isinstance(v, dict):
        vals = [_finite_structured(x) for x in v.values()]
    elif isinstance(v, (tuple, list)):
        vals = [_finite_structured(x) for x in v]
    else:
        try:
            t = _as_torch_tensor(v)
        except TypeError:
            if isinstance(v, float):
                return bool(math.isfinite(v))
            if isinstance(v, (bool, int, str)) or v is None:
                return None
            raise
        if t.is_floating_point() or t.is_complex():
            return bool(torch.isfinite(t).all().item())
        return True
    vals = [x for x in vals if x is not None]
    return all(vals) if vals else None


def _record_finite(value: Any, path: str, nonfinite: list[str]) -> str:
    """Digest ``value`` (strict unwrap) and append ``path`` to ``nonfinite`` if any constituent value is non-finite."""
    if _finite_structured(value) is False:
        nonfinite.append(path)
    return _digest_structured(value)


def _digest_rng_full(state: dict[str, Any]) -> str:
    """Exact digest of a full restorable RNG state returned by ``_capture_rng_full``."""
    import numpy as np

    h = hashlib.sha256()
    h.update(_tensor_hash(state["torch_cpu"]).encode())
    np_state = state["numpy"]
    h.update(str(np_state[0]).encode())
    h.update(bytes(np.asarray(np_state[1], dtype=np.uint32).tobytes()))
    h.update(json.dumps([int(np_state[2]), int(np_state[3]), float(np_state[4])], separators=(",", ":")).encode())
    h.update(repr(state["python"]).encode())
    cuda = state.get("cuda")
    if cuda is None:
        h.update(b"cuda:None")
    else:
        h.update(b"cuda:list")
        for s in cuda:
            h.update(_tensor_hash(s).encode())
    return h.hexdigest()


def _module_state_all_finite(module) -> bool:
    for v in module.state_dict().values():
        if _finite_structured(v) is False:
            return False
    for p in module.parameters():
        if _finite_structured(p) is False:
            return False
    return True


def _hash_module_with_finite(module) -> tuple[dict[str, Any], bool]:
    finite_ok = _module_state_all_finite(module)
    return hash_module(module), bool(finite_ok)


def _module_spec(module) -> dict[str, Any] | None:
    if module is None:
        return None
    return {
        str(k): {"shape": list(v.shape), "dtype": str(v.dtype), "numel": int(v.numel())}
        for k, v in module.state_dict().items()
        if hasattr(v, "shape")
    }


def _snapshot_depth_spec_dict(spec) -> dict[str, Any] | None:
    if spec is None:
        return None
    obs = getattr(spec, "obs_slice", slice(0, 0))
    return {
        "channels": int(spec.channels), "height": int(spec.height), "width": int(spec.width),
        "skip": int(spec.skip), "max_delay": int(spec.max_delay),
        "obs_slice": {"start": int(obs.start), "stop": int(obs.stop), "step": int(obs.step or 1)},
        "recon_clean": bool(spec.recon_clean),
        "shape": list(spec.shape), "frame_shape": list(spec.frame_shape),
        "flat_dim": int(spec.flat_dim), "history_back": int(spec.history_back),
    }


def _format_reset_ids(ids) -> dict[str, Any] | None:
    if ids is None:
        return None
    try:
        return {"count": int(ids.numel()), "sha256": _tensor_hash(ids)}
    except Exception:  # noqa: BLE001
        return {"count": len(ids), "sha256": _digest_structured(ids)}


# ---------------------------------------------------------------------------
# Post-setup / post-reset nested schemas and explicit finite checks
# ---------------------------------------------------------------------------
POST_SETUP_MODULES = ("ac", "depth_enc", "wm", "latent_dec", "critic", "pol_norm", "wm_in_norm")
POST_SETUP_KEYS = tuple(POST_SETUP_MODULES) + ("height_head", "actor_first_in_features")
POST_RESET_KEYS = (
    "qpos_sha256", "qvel_sha256", "qpos_shape", "qvel_shape", "episode_length_buf",
    "f", "phase", "origin", "clip_id", "assigned_motion_selection",
)
POST_RESET_FINITE_KEYS = (
    "qpos", "qvel", "episode_length_buf", "f", "phase", "origin", "clip_id", "assigned_motion_selection",
)


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


EMPTY_PARAMS_SHA256 = hashlib.sha256(b"").hexdigest()
BUFFER_ONLY_NORMALIZER_KEYS = {
    "pol_norm": ("_mean", "_std", "_var", "count"),
    "wm_in_norm": ("count", "floor", "mean", "var"),
}
TRAINABLE_SETUP_MODULES = ("ac", "depth_enc", "wm", "latent_dec", "critic")


def _validate_module_hash_entry(label: str, entry: Any, *, expected_state_keys: tuple[str, ...] | None = None,
                                expected_count: int | None = None, require_positive_params: bool = True,
                                expected_params_sha256: str | None = None) -> list[str]:
    errs: list[str] = []
    if not isinstance(entry, dict) or set(entry.keys()) != {"state", "params_sha256", "param_count"}:
        return [f"{label}:keys_must_be_exact_state_params_sha256_param_count"]
    state = entry.get("state")
    if not isinstance(state, dict) or not state:
        errs.append(f"{label}:state_missing_or_empty")
    else:
        if expected_state_keys is not None and tuple(sorted(state.keys())) != tuple(sorted(expected_state_keys)):
            errs.append(f"{label}:state_keys={sorted(state.keys())}")
        if any(not isinstance(k, str) or not _is_hex64(v) for k, v in state.items()):
            errs.append(f"{label}:state_hashes_invalid")
    if not _is_hex64(entry.get("params_sha256")):
        errs.append(f"{label}:params_sha256_invalid")
    elif expected_params_sha256 is not None and entry.get("params_sha256") != expected_params_sha256:
        errs.append(f"{label}:params_sha256={entry.get('params_sha256')}!={expected_params_sha256}")
    pc = entry.get("param_count")
    if not isinstance(pc, int) or isinstance(pc, bool) or pc < 0:
        errs.append(f"{label}:param_count_invalid:{pc!r}")
    else:
        if require_positive_params and pc <= 0:
            errs.append(f"{label}:param_count_invalid:{pc!r}")
        if expected_count is not None and pc != expected_count:
            errs.append(f"{label}:param_count={pc}!={expected_count}")
    return errs


def validate_post_setup_schema(data: dict[str, Any], aux: float) -> list[str]:
    """Explicit nested schema and finite checks for post_setup (missing/extra keys or nonfinite never pass)."""
    errs: list[str] = []
    ps = data.get("post_setup")
    if not isinstance(ps, dict):
        return ["post_setup:not_dict"]
    if set(ps.keys()) != set(POST_SETUP_KEYS):
        errs.append(f"post_setup:keys={sorted(ps.keys())}")
    for mk in POST_SETUP_MODULES:
        if mk in BUFFER_ONLY_NORMALIZER_KEYS:
            errs.extend(_validate_module_hash_entry(
                f"post_setup.{mk}", ps.get(mk),
                expected_state_keys=BUFFER_ONLY_NORMALIZER_KEYS[mk],
                expected_count=0,
                require_positive_params=False,
                expected_params_sha256=EMPTY_PARAMS_SHA256,
            ))
        else:
            errs.extend(_validate_module_hash_entry(
                f"post_setup.{mk}", ps.get(mk), require_positive_params=True,
            ))
    head = ps.get("height_head")
    if aux == 0.0:
        if head is not None:
            errs.append("post_setup.height_head:must_be_none_for_control")
    else:
        errs.extend(_validate_module_hash_entry(
            "post_setup.height_head", head,
            expected_state_keys=tuple(AUX_HEAD_KEYS), expected_count=AUX_HEAD_PARAM_COUNT,
            require_positive_params=True,
        ))
    aif = ps.get("actor_first_in_features")
    if not isinstance(aif, int) or isinstance(aif, bool) or aif != 469:
        errs.append(f"post_setup.actor_first_in_features={aif!r}")
    finite = data.get("post_setup_finite")
    expected_finite = set(POST_SETUP_MODULES) | ({"height_head"} if aux > 0.0 else set())
    if not isinstance(finite, dict) or set(finite.keys()) != expected_finite:
        errs.append(f"post_setup_finite:keys={sorted(finite.keys()) if isinstance(finite, dict) else None}")
    elif any(v is not True for v in finite.values()):
        errs.append(f"post_setup_finite:nonfinite_modules={[k for k,v in finite.items() if v is not True]}")
    if data.get("post_setup_all_finite") is not True:
        errs.append("post_setup_all_finite:not_true")
    return errs


def validate_post_reset_schema(data: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    pr = data.get("post_reset")
    if not isinstance(pr, dict):
        return ["post_reset:not_dict"]
    if set(pr.keys()) != set(POST_RESET_KEYS):
        errs.append(f"post_reset:keys={sorted(pr.keys())}")
    for k in ("qpos_sha256", "qvel_sha256", "episode_length_buf", "f", "phase", "origin", "clip_id",
              "assigned_motion_selection"):
        if not _is_hex64(pr.get(k)):
            errs.append(f"post_reset.{k}:invalid_hash")
    for k in ("qpos_shape", "qvel_shape"):
        sh = pr.get(k)
        if not isinstance(sh, list) or len(sh) != 2 or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in sh):
            errs.append(f"post_reset.{k}:invalid_shape:{sh!r}")
    finite = data.get("post_reset_finite")
    if not isinstance(finite, dict) or set(finite.keys()) != set(POST_RESET_FINITE_KEYS):
        errs.append(f"post_reset_finite:keys={sorted(finite.keys()) if isinstance(finite, dict) else None}")
    elif any(v is not True for v in finite.values()):
        errs.append(f"post_reset_finite:nonfinite={[k for k,v in finite.items() if v is not True]}")
    if data.get("post_reset_all_finite") is not True:
        errs.append("post_reset_all_finite:not_true")
    return errs


# ---------------------------------------------------------------------------
# Native trace comparison
# ---------------------------------------------------------------------------
def _canonical_value_equal(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, separators=(",", ":"), default=str) == json.dumps(
        b, sort_keys=True, separators=(",", ":"), default=str
    )


def _validate_trace_structure(trace: Any, *, expected_steps: int = PARITY_TRACE_STEPS) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(trace, dict):
        return {"ok": False, "errors": ["trace not a dict"], "missing_fields": ["trace"], "raw_physics_ok": False}
    steps = trace.get("steps")
    order = trace.get("step_order")
    missing_fields: list[str] = []
    raw_physics_ok = True
    if not isinstance(steps, list) or len(steps) != expected_steps:
        errors.append(f"step_count={len(steps) if isinstance(steps, list) else None} != {expected_steps}")
        raw_physics_ok = False
    if order != list(range(expected_steps)):
        errors.append("step_order not exactly 0..63")
        raw_physics_ok = False
    if isinstance(steps, list):
        for idx, st in enumerate(steps):
            if not isinstance(st, dict):
                errors.append(f"step[{idx}] not dict")
                raw_physics_ok = False
                continue
            if st.get("step") != idx:
                errors.append(f"step[{idx}].step={st.get('step')!r}")
                raw_physics_ok = False
            for phase, req in (("pre_step", PARITY_REQUIRED_PRE_FIELDS), ("post_env_step", PARITY_REQUIRED_POST_FIELDS)):
                p = st.get(phase)
                if not isinstance(p, dict):
                    missing_fields.append(f"{idx}:{phase}:<phase_missing>")
                    continue
                for f in req:
                    if f not in p or p[f] is None:
                        missing_fields.append(f"{idx}:{phase}:{f}")
            rp = st.get("raw_physics")
            if not isinstance(rp, dict):
                missing_fields.extend([f"{idx}:raw_physics:<phase_missing>", f"{idx}:raw_physics:decimation_expected",
                                       f"{idx}:raw_physics:substep_count", f"{idx}:raw_physics:substeps"])
                raw_physics_ok = False
                continue
            dec = rp.get("decimation_expected")
            cnt = rp.get("substep_count")
            subs = rp.get("substeps")
            if not isinstance(dec, int) or isinstance(dec, bool) or dec <= 0:
                missing_fields.append(f"{idx}:raw_physics:decimation_expected")
                raw_physics_ok = False
            if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt <= 0:
                missing_fields.append(f"{idx}:raw_physics:substep_count")
                raw_physics_ok = False
            if isinstance(dec, int) and not isinstance(dec, bool) and isinstance(cnt, int) and not isinstance(cnt, bool) and dec != cnt:
                errors.append(f"step{idx}:substep_count={cnt}!=decimation={dec}")
                raw_physics_ok = False
            if not isinstance(subs, list):
                missing_fields.append(f"{idx}:raw_physics:substeps")
                raw_physics_ok = False
                continue
            if isinstance(cnt, int) and not isinstance(cnt, bool) and len(subs) != cnt:
                errors.append(f"step{idx}:len(substeps)={len(subs)}!=substep_count={cnt}")
                raw_physics_ok = False
            for sidx, sub in enumerate(subs):
                if not isinstance(sub, dict):
                    missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}]")
                    raw_physics_ok = False
                    continue
                if sub.get("substep") != sidx:
                    errors.append(f"step{idx}:substep[{sidx}].substep={sub.get('substep')!r}")
                    raw_physics_ok = False
                pre = sub.get("pre")
                if not isinstance(pre, dict):
                    missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].pre")
                    raw_physics_ok = False
                else:
                    for f in PARITY_REQUIRED_SUBSTEP_PRE_FIELDS:
                        if f not in pre or (pre[f] is None and f not in ("qfrc_applied_pre", "xfrc_applied_pre")):
                            missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].pre.{f}")
                            raw_physics_ok = False
                    for f in PARITY_SUBSTEP_PRE_DIGEST_FIELDS:
                        if f in pre and pre[f] is not None and not _is_hex64(pre.get(f)):
                            errors.append(f"step{idx}:raw_physics:substeps[{sidx}].pre.{f}:malformed_digest")
                            raw_physics_ok = False
                    for f in PARITY_SUBSTEP_PRE_OPTIONAL_DIGEST_FIELDS:
                        if pre.get(f) is not None and not _is_hex64(pre.get(f)):
                            errors.append(f"step{idx}:raw_physics:substeps[{sidx}].pre.{f}:malformed_digest")
                            raw_physics_ok = False
                post = sub.get("post")
                if not isinstance(post, dict):
                    missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post")
                    raw_physics_ok = False
                else:
                    for f in PARITY_REQUIRED_SUBSTEP_POST_FIELDS:
                        if f not in post or post[f] is None:
                            missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.{f}")
                            raw_physics_ok = False
                    for f in PARITY_SUBSTEP_POST_DIGEST_FIELDS:
                        if f in post and post[f] is not None and not _is_hex64(post.get(f)):
                            errors.append(f"step{idx}:raw_physics:substeps[{sidx}].post.{f}:malformed_digest")
                            raw_physics_ok = False
                    sol = post.get("solver")
                    if not isinstance(sol, dict):
                        missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.solver")
                        raw_physics_ok = False
                    else:
                        for f in PARITY_REQUIRED_SOLVER_FIELDS:
                            if f not in sol:
                                missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.solver.{f}")
                                raw_physics_ok = False
                        if "fields" in sol and not isinstance(sol.get("fields"), dict):
                            missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.solver.fields:not_dict")
                            raw_physics_ok = False
                        if "available" in sol and not isinstance(sol.get("available"), list):
                            missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.solver.available:not_list")
                            raw_physics_ok = False
                        if "errors" in sol and not isinstance(sol.get("errors"), list):
                            missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.solver.errors:not_list")
                            raw_physics_ok = False
                        if "ok" in sol and not isinstance(sol.get("ok"), bool):
                            missing_fields.append(f"{idx}:raw_physics:substeps[{sidx}].post.solver.ok:not_bool")
                            raw_physics_ok = False
    if missing_fields:
        errors.append(f"missing_fields={len(missing_fields)}")
    return {
        "ok": bool(not errors and not missing_fields),
        "errors": errors,
        "missing_fields": missing_fields,
        "raw_physics_ok": bool(raw_physics_ok),
    }


def _trace_solver_evidence_valid(trace: Any, *, expected_steps: int = PARITY_TRACE_STEPS) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(trace, dict):
        return False, ["trace_not_dict"]
    steps = trace.get("steps")
    if not isinstance(steps, list) or len(steps) != expected_steps:
        return False, [f"steps_len={len(steps) if isinstance(steps, list) else None}"]
    for idx, st in enumerate(steps):
        rp = st.get("raw_physics") if isinstance(st, dict) else None
        subs = rp.get("substeps") if isinstance(rp, dict) else None
        if not isinstance(subs, list) or not subs:
            errs.append(f"step{idx}:no_substeps")
            continue
        for sidx, sub in enumerate(subs):
            sol = (sub.get("post") or {}).get("solver") if isinstance(sub, dict) and isinstance(sub.get("post"), dict) else None
            if not isinstance(sol, dict):
                errs.append(f"step{idx}.{sidx}:solver_missing")
                continue
            if sol.get("ok") is not True:
                errs.append(f"step{idx}.{sidx}:solver_ok_not_true")
                continue
            avail = sol.get("available")
            errors = sol.get("errors")
            fields = sol.get("fields")
            if not isinstance(avail, list) or not avail:
                errs.append(f"step{idx}.{sidx}:solver_available_empty")
            if not isinstance(errors, list) or errors:
                errs.append(f"step{idx}.{sidx}:solver_errors={errors}")
            if not isinstance(fields, dict) or not fields:
                errs.append(f"step{idx}.{sidx}:solver_fields_empty")
            elif isinstance(avail, list):
                for name in avail:
                    entry = fields.get(name)
                    if not isinstance(entry, dict) or not _is_hex64(entry.get("sha256")) or entry.get("finite") is not True:
                        errs.append(f"step{idx}.{sidx}:solver_field_invalid:{name}")
            if len(errs) >= 12:
                return False, errs
    return bool(not errs), errs


def _compare_flat_phase(pa: Any, pb: Any, required: tuple[str, ...]) -> list[str]:
    if not isinstance(pa, dict) or not isinstance(pb, dict):
        return ["<phase_missing>"]
    fields = sorted(set(pa.keys()) | set(pb.keys()) | set(required))
    bad: list[str] = []
    for f in fields:
        if f not in pa or f not in pb or not _canonical_value_equal(pa.get(f), pb.get(f)):
            bad.append(f)
    return bad


def _compare_solver_dicts(sa: Any, sb: Any) -> list[str]:
    if not isinstance(sa, dict) or not isinstance(sb, dict):
        return ["solver"]
    bad: list[str] = []
    for k in ("ok", "available", "errors"):
        if not _canonical_value_equal(sa.get(k), sb.get(k)):
            bad.append(f"solver.{k}")
    fa = sa.get("fields") if isinstance(sa.get("fields"), dict) else {}
    fb = sb.get("fields") if isinstance(sb.get("fields"), dict) else {}
    for name in sorted(set(fa.keys()) | set(fb.keys())):
        if name not in fa or name not in fb or not _canonical_value_equal(fa.get(name), fb.get(name)):
            bad.append(f"solver.{name}")
    return bad


def _compare_raw_physics_phase(pa: Any, pb: Any) -> dict[str, Any]:
    no = {"mismatch": False, "subphase": None, "substep": None, "fields": []}
    if not isinstance(pa, dict) or not isinstance(pb, dict):
        return {"mismatch": True, "subphase": "structure", "substep": None, "fields": ["raw_physics"]}
    for f in ("decimation_expected", "substep_count"):
        if not _canonical_value_equal(pa.get(f), pb.get(f)):
            return {"mismatch": True, "subphase": "structure", "substep": None, "fields": [f]}
    sa = pa.get("substeps")
    sb = pb.get("substeps")
    if not isinstance(sa, list) or not isinstance(sb, list) or len(sa) != len(sb):
        return {"mismatch": True, "subphase": "structure", "substep": None, "fields": ["substeps"]}
    for sidx in range(len(sa)):
        a, b = sa[sidx], sb[sidx]
        if not isinstance(a, dict) or not isinstance(b, dict):
            return {"mismatch": True, "subphase": "structure", "substep": sidx, "fields": ["substep"]}
        prea, preb = a.get("pre"), b.get("pre")
        bad_pre: list[str] = []
        for f in PARITY_REQUIRED_SUBSTEP_PRE_FIELDS:
            if (not isinstance(prea, dict) or not isinstance(preb, dict)
                    or f not in prea or f not in preb
                    or not _canonical_value_equal(prea.get(f), preb.get(f))):
                bad_pre.append(f)
        if bad_pre:
            return {"mismatch": True, "subphase": "pre", "substep": sidx, "fields": bad_pre}
        posta, postb = a.get("post"), b.get("post")
        if not isinstance(posta, dict) or not isinstance(postb, dict):
            return {"mismatch": True, "subphase": "structure", "substep": sidx, "fields": ["post"]}
        bad_post: list[str] = []
        for f in PARITY_RAW_PHYSICS_SPLIT_FIELDS:
            if f not in posta or f not in postb or not _canonical_value_equal(posta.get(f), postb.get(f)):
                bad_post.append(f)
        bad_post.extend(_compare_solver_dicts(posta.get("solver"), postb.get("solver")))
        if bad_post:
            return {"mismatch": True, "subphase": "post", "substep": sidx, "fields": bad_post}
    return no


def compare_parity_traces(trace_a: Any, trace_b: Any, *, expected_steps: int = PARITY_TRACE_STEPS) -> dict[str, Any]:
    """Exact ordered comparison of two 64-step native traces at step/substep/pre/post granularity."""
    va = _validate_trace_structure(trace_a, expected_steps=expected_steps)
    vb = _validate_trace_structure(trace_b, expected_steps=expected_steps)
    errors = [f"A:{e}" for e in va["errors"]] + [f"B:{e}" for e in vb["errors"]]
    complete = bool(va["ok"] and vb["ok"])
    raw_physics_isolated = bool(va["raw_physics_ok"] and vb["raw_physics_ok"])
    sol_a_ok, sol_a_errs = _trace_solver_evidence_valid(trace_a, expected_steps=expected_steps)
    sol_b_ok, sol_b_errs = _trace_solver_evidence_valid(trace_b, expected_steps=expected_steps)
    solver_evidence_valid = bool(sol_a_ok and sol_b_ok)
    first_step = None
    first_phase = None
    first_fields: list[str] = []
    first_substep = None
    first_subphase = None
    first_decimation = None
    pre_inputs_equal_at_first_split: bool | None = None
    steps_a = trace_a.get("steps") if isinstance(trace_a, dict) else None
    steps_b = trace_b.get("steps") if isinstance(trace_b, dict) else None
    if isinstance(steps_a, list) and isinstance(steps_b, list):
        n = min(len(steps_a), len(steps_b))
        for idx in range(n):
            sa, sb = steps_a[idx], steps_b[idx]
            if not isinstance(sa, dict) or not isinstance(sb, dict):
                first_step, first_phase, first_fields = idx, "pre_step", ["<malformed_step>"]
                break
            bad_pre = _compare_flat_phase(sa.get("pre_step"), sb.get("pre_step"), PARITY_REQUIRED_PRE_FIELDS)
            if bad_pre:
                first_step, first_phase, first_fields = idx, "pre_step", bad_pre
                break
            raw_cmp = _compare_raw_physics_phase(sa.get("raw_physics"), sb.get("raw_physics"))
            if raw_cmp["mismatch"]:
                first_step = idx
                first_phase = "raw_physics"
                first_fields = raw_cmp["fields"]
                first_substep = raw_cmp["substep"]
                first_subphase = raw_cmp["subphase"]
                rpa = sa.get("raw_physics") if isinstance(sa.get("raw_physics"), dict) else {}
                rpb = sb.get("raw_physics") if isinstance(sb.get("raw_physics"), dict) else {}
                dec_raw = rpa.get("decimation_expected", rpb.get("decimation_expected"))
                first_decimation = int(dec_raw) if isinstance(dec_raw, int) and not isinstance(dec_raw, bool) else None
                pre_inputs_equal_at_first_split = bool(raw_cmp["subphase"] == "post")
                break
            bad_post = _compare_flat_phase(sa.get("post_env_step"), sb.get("post_env_step"), PARITY_REQUIRED_POST_FIELDS)
            if bad_post:
                first_step, first_phase, first_fields = idx, "post_env_step", bad_post
                break
    all_equal = bool(complete and first_step is None and len(steps_a or []) == expected_steps)
    prefix_equal = bool(complete and first_step is not None)
    return {
        "complete": complete,
        "expected_steps": int(expected_steps),
        "errors": errors,
        "missing_fields_A": va["missing_fields"],
        "missing_fields_B": vb["missing_fields"],
        "all_equal": all_equal,
        "first_unequal_step": first_step,
        "first_unequal_phase": first_phase,
        "first_unequal_substep": first_substep,
        "first_unequal_subphase": first_subphase,
        "first_unequal_decimation": first_decimation,
        "first_unequal_fields": first_fields,
        "prefix_equal": prefix_equal,
        "pre_inputs_equal_at_first_split": pre_inputs_equal_at_first_split,
        "raw_physics_isolated": bool(raw_physics_isolated),
        "solver_evidence_valid": bool(solver_evidence_valid),
        "solver_evidence_errors": (sol_a_errs + sol_b_errs)[:20],
        "first_unequal": None if first_step is None else {
            "step": first_step, "phase": first_phase, "substep": first_substep,
            "subphase": first_subphase, "fields": first_fields,
        },
    }


def _comparison_ok(c: Any) -> bool:
    return isinstance(c, dict) and c.get("complete") is True


def evaluate_parity_pair_verdict(
    *,
    seed: int | None = None,
    integrity: Any = True,
    t0: Any = True,
    head: Any = True,
    shared_replay: Any = True,
    sampling_isolation: Any = True,
    pair_treatment: dict[str, Any] | None,
    pair_control: dict[str, Any] | None = None,
    require_control_repeat: bool = True,
    native_extra_gates_ok: bool = True,
    native_extra_mismatches: list[str] | None = None,
) -> dict[str, Any]:
    """D conditional adjudication (R2): requires genuine qpos_post/qvel_post split + valid solver evidence."""
    reasons: list[str] = []
    unconditional: list[str] = []

    def _flag(name: str, val: Any) -> None:
        if isinstance(val, bool):
            ok = val
        elif isinstance(val, dict):
            ok = val.get("ok") is True
            if name == "height_head_zero_calls_unchanged":
                for key in ("height_head_calls", "calls", "head_calls"):
                    hc = val.get(key)
                    if isinstance(hc, dict) and any(int(v) != 0 for v in hc.values()):
                        ok = False
                    if isinstance(hc, (int, float)) and int(hc) != 0:
                        ok = False
                for key in ("height_head_calls_zero", "calls_zero"):
                    if val.get(key) is False:
                        ok = False
            elif name == "controlled_sampling_isolation":
                for key in ("probe_matches_producer_native", "restored_buffer_digest_match", "restored_rng_digest_match"):
                    if val.get(key) is False:
                        ok = False
                if val.get("mismatch_fields"):
                    ok = False
        else:
            ok = False
        if not ok:
            unconditional.append(name)
            reasons.append(f"{name}_failure")

    _flag("integrity", integrity)
    _flag("t0_pre_step_parity", t0)
    _flag("height_head_zero_calls_unchanged", head)
    _flag("shared_runner_replay", shared_replay)
    _flag("controlled_sampling_isolation", sampling_isolation)

    tr = pair_treatment
    if not isinstance(tr, dict) or not _comparison_ok(tr):
        unconditional.append("trace_treatment")
        reasons.append("trace_treatment_incomplete_or_missing")
    else:
        if tr.get("raw_physics_isolated") is not True:
            unconditional.append("unresolved_env_step")
            reasons.append("unresolved_env_step_no_raw_physics_isolation")
        if tr.get("solver_evidence_valid") is False:
            unconditional.append("unresolved_solver_evidence")
            reasons.append("unresolved_solver_evidence_in_treatment_trace")

    if require_control_repeat:
        if not isinstance(pair_control, dict) or not _comparison_ok(pair_control):
            unconditional.append("trace_control_repeat")
            reasons.append("missing_or_incomplete_aux0_rep2_trace")
        else:
            if pair_control.get("raw_physics_isolated") is not True:
                unconditional.append("unresolved_env_step_control")
                reasons.append("unresolved_env_step_control_no_raw_physics_isolation")
            if pair_control.get("solver_evidence_valid") is False:
                unconditional.append("unresolved_solver_evidence_control")
                reasons.append("unresolved_solver_evidence_in_control_trace")
    elif isinstance(pair_control, dict):
        if pair_control.get("raw_physics_isolated") is False:
            unconditional.append("unresolved_env_step_control")
            reasons.append("unresolved_env_step_control_no_raw_physics_isolation")

    base = {
        "seed": seed,
        "literal_native_parity": False,
        "conditional_pass": False,
        "preserves_downstream_native_differences": False,
        "first_unequal_aux0_vs_aux1": None if not isinstance(tr, dict) else tr.get("first_unequal"),
        "first_unequal_aux0_vs_aux0_rep2": None if not isinstance(pair_control, dict) else pair_control.get("first_unequal"),
        "native_extra_mismatches": list(native_extra_mismatches or []),
    }
    if unconditional:
        return {
            **base, "ok": False, "verdict": "FAIL", "branch": "unconditional_failure",
            "reasons": sorted(set(reasons)), "failures": sorted(set(unconditional)),
        }

    # 2. literal native 64-step parity
    if tr.get("all_equal") is True:
        if not native_extra_gates_ok:
            return {
                **base, "ok": False, "verdict": "FAIL", "branch": "native_equality_gates_failed",
                "reasons": ["native_equality_gates_failed"], "failures": ["native_extra_gates"],
            }
        return {
            **base, "ok": True, "verdict": "PASS", "branch": "literal_native_bitwise_parity",
            "reasons": ["native_aux0_vs_aux1_bitwise_equal_all_64_steps"],
            "literal_native_parity": True,
            "preserves_downstream_native_differences": False,
        }

    # 3. control deterministic while treatment diverges -> unconditional FAIL
    if isinstance(pair_control, dict) and pair_control.get("complete") is True and pair_control.get("all_equal") is True:
        return {
            **base, "ok": False, "verdict": "FAIL", "branch": "treatment_diverged_while_control_deterministic",
            "reasons": ["treatment_diverged_while_aux0_rep1_vs_aux0_rep2_bitwise_equal"],
            "failures": ["treatment_diverged_while_control_deterministic"],
        }

    # 4. both pairs diverge: require genuine post-physics qpos/qvel split, equal pre inputs through the exact
    # substep, valid solver diagnostics, equal prefixes, and passing replay/sampling (already checked above).
    if not isinstance(pair_control, dict) or not _comparison_ok(pair_control):
        return {
            **base, "ok": False, "verdict": "FAIL", "branch": "missing_control_repeat",
            "reasons": ["treatment_diverged_and_control_repeat_trace_missing"], "failures": ["control_trace"],
        }
    if pair_control.get("all_equal") is True:
        return {
            **base, "ok": False, "verdict": "FAIL", "branch": "treatment_diverged_while_control_deterministic",
            "reasons": ["control_deterministic"], "failures": ["treatment_diverged_while_control_deterministic"],
        }
    split_errors: list[str] = []
    saw_solver_unresolved = False
    for label, cmp_res in (("aux0_vs_aux1", tr), ("aux0_vs_aux0_rep2", pair_control)):
        if cmp_res.get("raw_physics_isolated") is not True:
            split_errors.append(f"{label}:unresolved_env_step_no_raw_physics_isolation")
            continue
        if cmp_res.get("solver_evidence_valid") is not True:
            saw_solver_unresolved = True
            split_errors.append(f"{label}:unresolved_solver_evidence")
        if cmp_res.get("prefix_equal") is not True:
            split_errors.append(f"{label}:unequal_prefix_before_first_split")
        step = cmp_res.get("first_unequal_step")
        if not isinstance(step, int) or not (0 <= step < PARITY_TRACE_STEPS):
            split_errors.append(f"{label}:missing_first_unequal_step")
        subphase = cmp_res.get("first_unequal_subphase")
        if subphase != "post":
            split_errors.append(f"{label}:first_unequal_subphase={subphase!r}_not_explicit_post_physics")
        if "pre_inputs_equal_at_first_split" not in cmp_res or cmp_res.get("pre_inputs_equal_at_first_split") is not True:
            split_errors.append(f"{label}:explicit_pre_physics_inputs_equal_not_true")
        substep = cmp_res.get("first_unequal_substep")
        decimation = cmp_res.get("first_unequal_decimation")
        if (not isinstance(decimation, int) or isinstance(decimation, bool) or decimation <= 0
                or not isinstance(substep, int) or isinstance(substep, bool)
                or not (0 <= substep < decimation)):
            split_errors.append(f"{label}:first_unequal_substep_out_of_range:{substep!r}/{decimation!r}")
        if cmp_res.get("first_unequal_phase") != "raw_physics":
            split_errors.append(f"{label}:first_unequal_phase={cmp_res.get('first_unequal_phase')!r}_not_raw_physics")
        fields = cmp_res.get("first_unequal_fields") or []
        if not any(f in PARITY_RAW_PHYSICS_SPLIT_FIELDS for f in fields):
            split_errors.append(f"{label}:no_genuine_qpos_post_or_qvel_post_byte_split:{fields}")
        # Require valid 64-hex digest evidence on both sides when the comparison supplies the split values.
        for vk in ("first_unequal_values_aux0_rep1", "first_unequal_values_other"):
            if vk in cmp_res and cmp_res.get(vk) is not None:
                vals = cmp_res.get(vk)
                if not isinstance(vals, dict):
                    split_errors.append(f"{label}:malformed_or_missing_split_digest:{vk}")
                    continue
                if any(not _is_hex64(v) for v in vals.values()):
                    split_errors.append(f"{label}:malformed_split_digest_value:{vk}")
                if not any(_is_hex64(vals.get(f)) for f in PARITY_RAW_PHYSICS_SPLIT_FIELDS):
                    split_errors.append(f"{label}:missing_split_digest:{vk}")
    if split_errors:
        if saw_solver_unresolved:
            branch = "unresolved_solver_evidence"
        elif any("unresolved_env_step" in e for e in split_errors):
            branch = "unresolved_env_step"
        else:
            branch = "divergence_not_confirmed_raw_physics"
        return {
            **base, "ok": False, "verdict": "FAIL", "branch": branch,
            "reasons": split_errors, "failures": split_errors,
        }
    return {
        **base, "ok": True, "verdict": "PASS",
        "branch": "controlled_parity_pass_with_repeated_raw_physics_split",
        "reasons": [
            "both_native_pairs_diverged_after_equal_prefixes_and_equal_substep_pre_inputs",
            "genuine_qpos_post_or_qvel_post_split_in_both_pairs",
            "valid_finite_solver_diagnostics_in_both_pairs",
            "shared_runner_replay_and_controlled_sampling_isolation_bitwise_equal",
        ],
        "literal_native_parity": False,
        "conditional_pass": True,
        "preserves_downstream_native_differences": True,
    }

# ---------------------------------------------------------------------------
# Controlled pre-sample snapshot + manifest
# ---------------------------------------------------------------------------
def _buffer_valid_data_digest(ptr: int, size: int, capacity: int, N: int, data: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"ptr": int(ptr), "size": int(size), "capacity": int(capacity), "N": int(N)},
                        sort_keys=True, separators=(",", ":")).encode())
    for k in sorted(data):
        h.update(str(k).encode() + b"\0" + _tensor_hash(data[k]).encode())
    return h.hexdigest()


def _live_buffer_digest(buffer) -> str:
    import torch

    size = int(buffer.size)
    rows = buffer._row(torch.arange(size, device=buffer.device))
    live = {str(k): buffer.data[k][rows] for k in sorted(buffer.data)}
    return _buffer_valid_data_digest(int(buffer.ptr), size, int(buffer.T), int(buffer.N), live)


def capture_pre_sample_snapshot(
    buffer,
    *,
    seed: int,
    run_id: str,
    profile: str,
    producer_pid: int,
    role: str = "control_rep1",
) -> dict[str, Any]:
    """Capture valid rows 0..size-1 only (never unused ring capacity) + metadata + full RNG state."""
    import torch

    size = int(buffer.size)
    capacity = int(buffer.T)
    N = int(buffer.N)
    if size <= 0 or size > capacity:
        raise ValueError(f"invalid buffer size for snapshot: size={size} capacity={capacity}")
    rows = buffer._row(torch.arange(size, device=buffer.device))
    valid_tensors = {
        str(k): buffer.data[k][rows].detach().cpu().clone().contiguous() for k in sorted(buffer.data)
    }
    row_mapping = [int(x) for x in rows.detach().cpu().tolist()]
    depth_spec_meta = _snapshot_depth_spec_dict(getattr(buffer, "depth_spec", None))
    if depth_spec_meta is None:
        raise ValueError("pre-sample snapshot requires non-absent depth_spec metadata")
    depth_offsets_raw = getattr(buffer, "depth_offsets", None)
    if depth_offsets_raw is None:
        raise ValueError("pre-sample snapshot requires non-absent depth_offsets metadata")
    depth_offsets = _as_torch_tensor(depth_offsets_raw).detach().cpu().clone()
    depth_offsets_sha256 = _digest_structured(depth_offsets)
    window_keys = [str(k) for k in getattr(buffer, "window_keys", ())]
    if not window_keys:
        raise ValueError("pre-sample snapshot requires non-empty buffer window_keys")
    rng_full = _capture_rng_full()
    rng_digest = hash_rng_state()
    buffer_digest = _buffer_valid_data_digest(int(buffer.ptr), size, capacity, N, valid_tensors)
    return {
        "schema_version": PARITY_SNAPSHOT_SCHEMA,
        "meta": {
            "seed": int(seed), "run_id": str(run_id), "profile": str(profile),
            "producer_pid": int(producer_pid), "role": str(role),
            "orca_run_id": ORCA_RUN_ID, "aux_height_weight": 0.0,
            "created_at": now_iso(), "created_epoch": float(time.time()),
        },
        "buffer": {
            "ptr": int(buffer.ptr), "size": size, "capacity": capacity, "N": N,
            "row_mapping": row_mapping, "row_mapping_sha256": _digest_structured(row_mapping),
            "data_keys": sorted(valid_tensors), "data": valid_tensors,
            "depth_spec": depth_spec_meta,
            "depth_offsets": depth_offsets,
            "depth_offsets_sha256": depth_offsets_sha256,
            "depth_history_back": int(getattr(buffer, "depth_history_back", 0)),
            "history_back": int(getattr(buffer, "history_back", 0)),
            "window_keys": window_keys,
            "start_keys": [str(k) for k in getattr(buffer, "start_keys", ())],
            "hist_keys": [str(k) for k in getattr(buffer, "hist_keys", ())],
            "version": int(getattr(buffer, "_version", 0)),
            "buffer_digest": buffer_digest,
        },
        "rng": rng_full,
        "rng_digest": rng_digest,
    }


def _canonical_manifest_digest(manifest: dict[str, Any]) -> str:
    core = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return sha256_bytes(json.dumps(core, sort_keys=True, separators=(",", ":"), default=str).encode())


def save_pre_sample_snapshot(
    buffer,
    out_dir: Path,
    *,
    seed: int,
    run_id: str,
    profile: str,
    producer_pid: int,
    suffix: str = "",
    role: str = "control_rep1",
) -> dict[str, Any]:
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"parity_s{int(seed)}_ctrl{suffix}_pre_sample.pt"
    manifest_path = out_dir / f"parity_s{int(seed)}_ctrl{suffix}_pre_sample.manifest.json"
    payload = capture_pre_sample_snapshot(
        buffer, seed=seed, run_id=run_id, profile=profile, producer_pid=producer_pid, role=role,
    )
    torch.save(payload, pt_path)
    sha = sha256_file(pt_path)
    meta = payload["meta"]
    buf = payload["buffer"]
    manifest = {
        "schema_version": PARITY_SNAPSHOT_MANIFEST_SCHEMA,
        "manifest_schema": 1,
        "seed": int(seed), "run_id": str(run_id), "orca_run_id": ORCA_RUN_ID,
        "profile": str(profile), "producer_pid": int(producer_pid), "role": str(role),
        "snapshot_file": pt_path.name, "snapshot_sha256": sha, "snapshot_bytes": int(pt_path.stat().st_size),
        "buffer_digest": buf["buffer_digest"], "rng_digest": payload["rng_digest"],
        "ptr": int(buf["ptr"]), "size": int(buf["size"]), "capacity": int(buf["capacity"]), "N": int(buf["N"]),
        "data_keys": list(buf["data_keys"]), "depth_spec": buf["depth_spec"],
        "depth_offsets_sha256": buf["depth_offsets_sha256"],
        "depth_history_back": int(buf["depth_history_back"]), "history_back": int(buf["history_back"]),
        "window_keys": list(buf["window_keys"]), "start_keys": list(buf["start_keys"]),
        "hist_keys": list(buf["hist_keys"]),
        "created_at": meta["created_at"], "created_epoch": float(meta["created_epoch"]),
    }
    manifest["manifest_sha256"] = _canonical_manifest_digest(manifest)
    atomic_json(manifest_path, manifest)
    return {"pt_path": str(pt_path), "manifest_path": str(manifest_path), "manifest": manifest}


def _cleanup_parity_replay_scratch(out_root: Path, seed: int | None = None) -> list[str]:
    """Delete full-64 replay pack/expected scratch files after replay verification (bounded disk peak)."""
    out_root = Path(out_root)
    removed: list[str] = []
    if seed is None:
        patterns = ["parity_s*_ctrl_replay_pack.pt", "parity_s*_ctrl_replay_pack.manifest.json",
                    "parity_s*_ctrl_replay_expected.json"]
    else:
        patterns = [f"parity_s{int(seed)}_ctrl_replay_pack.pt",
                    f"parity_s{int(seed)}_ctrl_replay_pack.manifest.json",
                    f"parity_s{int(seed)}_ctrl_replay_expected.json"]
    for pat in patterns:
        for fp in out_root.glob(pat):
            try:
                fp.unlink()
                removed.append(str(fp))
            except Exception:  # noqa: BLE001
                pass
    return removed


def verify_snapshot_manifest(
    manifest: dict[str, Any],
    pt_path: Path,
    *,
    expected_run_id: str | None = None,
    expected_seed: int | None = None,
    expected_profile: str | None = None,
    expected_producer_pid: int | None = None,
    expected_snapshot_sha256: str | None = None,
) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("snapshot manifest is not a dict")
    if manifest.get("schema_version") != PARITY_SNAPSHOT_MANIFEST_SCHEMA:
        raise ValueError(f"bad snapshot manifest schema: {manifest.get('schema_version')!r}")
    want_digest = _canonical_manifest_digest(manifest)
    if manifest.get("manifest_sha256") != want_digest:
        raise ValueError("snapshot manifest checksum mismatch")
    if manifest.get("orca_run_id") != ORCA_RUN_ID:
        raise ValueError(f"snapshot orca_run_id mismatch: {manifest.get('orca_run_id')!r}")
    if not isinstance(manifest.get("depth_spec"), dict) or manifest.get("depth_spec") is None:
        raise ValueError("snapshot manifest missing depth_spec metadata")
    if not _is_hex64(manifest.get("depth_offsets_sha256")):
        raise ValueError("snapshot manifest missing depth_offsets metadata")
    wks = manifest.get("window_keys")
    if not isinstance(wks, list) or not wks or any(not isinstance(k, str) for k in wks):
        raise ValueError("snapshot manifest missing/invalid window_keys")
    for k in ("s", "s1", "a"):
        if k not in wks:
            raise ValueError(f"snapshot manifest window_keys missing {k!r}")
    checks = {
        "run_id": expected_run_id, "seed": expected_seed, "profile": expected_profile,
        "producer_pid": expected_producer_pid, "snapshot_sha256": expected_snapshot_sha256,
    }
    for key, exp in checks.items():
        if exp is not None and manifest.get(key) != exp:
            raise ValueError(f"snapshot manifest {key} mismatch: expected {exp!r}, got {manifest.get(key)!r}")
    pt_path = Path(pt_path)
    if not pt_path.is_file():
        raise ValueError(f"snapshot payload missing: {pt_path}")
    if pt_path.stat().st_size != int(manifest.get("snapshot_bytes", -1)):
        raise ValueError("snapshot payload size mismatch vs manifest")
    actual_sha = sha256_file(pt_path)
    if actual_sha != manifest.get("snapshot_sha256"):
        raise ValueError("snapshot payload SHA-256 mismatch vs manifest")
    return manifest


def _torch_load_snapshot(path: Path) -> dict[str, Any]:
    import torch

    try:
        return torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(Path(path), map_location="cpu")


def load_pre_sample_snapshot(
    pt_path: Path,
    manifest_path: Path,
    *,
    expected_run_id: str | None = None,
    expected_seed: int | None = None,
    expected_profile: str | None = None,
    expected_producer_pid: int | None = None,
    expected_snapshot_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = load_json(manifest_path)
    verify_snapshot_manifest(
        manifest, Path(pt_path), expected_run_id=expected_run_id, expected_seed=expected_seed,
        expected_profile=expected_profile, expected_producer_pid=expected_producer_pid,
        expected_snapshot_sha256=expected_snapshot_sha256,
    )
    payload = _torch_load_snapshot(Path(pt_path))
    if not isinstance(payload, dict) or payload.get("schema_version") != PARITY_SNAPSHOT_SCHEMA:
        raise ValueError("snapshot payload schema mismatch")
    meta, buf = payload.get("meta") or {}, payload.get("buffer") or {}
    for key in ("seed", "run_id", "profile", "producer_pid"):
        if manifest.get(key) != meta.get(key):
            raise ValueError(f"snapshot payload/manifest meta mismatch on {key}")
    if buf.get("buffer_digest") != manifest.get("buffer_digest"):
        raise ValueError("snapshot payload/manifest buffer_digest mismatch")
    if payload.get("rng_digest") != manifest.get("rng_digest"):
        raise ValueError("snapshot payload/manifest rng_digest mismatch")
    if sorted(buf.get("data_keys") or []) != list(manifest.get("data_keys") or []) or sorted((buf.get("data") or {}).keys()) != sorted(buf.get("data_keys") or []):
        raise ValueError("snapshot payload data keys mismatch")
    if list(buf.get("window_keys") or []) != list(manifest.get("window_keys") or []):
        raise ValueError("snapshot payload window_keys mismatch vs manifest")
    if list(buf.get("start_keys") or []) != list(manifest.get("start_keys") or []) or list(buf.get("hist_keys") or []) != list(manifest.get("hist_keys") or []):
        raise ValueError("snapshot payload start/hist keys mismatch vs manifest")
    if (buf.get("depth_spec") != manifest.get("depth_spec")
            or buf.get("depth_offsets") is None
            or _digest_structured(buf.get("depth_offsets")) != manifest.get("depth_offsets_sha256")):
        raise ValueError("snapshot payload depth metadata mismatch vs manifest")
    if int(buf.get("depth_history_back", -1)) != int(manifest.get("depth_history_back", -2)) or int(buf.get("history_back", -1)) != int(manifest.get("history_back", -2)):
        raise ValueError("snapshot payload depth/history metadata mismatch vs manifest")
    recomputed = _buffer_valid_data_digest(
        int(buf.get("ptr", -1)), int(buf.get("size", -1)), int(buf.get("capacity", -1)),
        int(buf.get("N", -1)), buf.get("data") or {},
    )
    if recomputed != manifest.get("buffer_digest"):
        raise ValueError("snapshot payload valid-row data digest mismatch")
    if len(buf.get("row_mapping") or []) != int(buf.get("size", -1)):
        raise ValueError("snapshot row_mapping length mismatch")
    if _digest_structured(buf.get("row_mapping") or []) != buf.get("row_mapping_sha256"):
        raise ValueError("snapshot row_mapping digest mismatch")
    return payload, manifest


def _restore_buffer_from_snapshot(buffer, payload: dict[str, Any]) -> dict[str, Any]:
    import torch

    buf_meta = payload["buffer"]
    size = int(buf_meta["size"])
    capacity = int(buf_meta["capacity"])
    N = int(buf_meta["N"])
    if int(buffer.T) != capacity or int(buffer.N) != N:
        raise ValueError(f"buffer geometry mismatch: template T={buffer.T},N={buffer.N} vs snapshot {capacity},{N}")
    data = buf_meta["data"]
    if set(data) != set(buffer.data):
        raise ValueError(f"buffer data keys mismatch: {sorted(set(data) ^ set(buffer.data))}")
    if _buffer_valid_data_digest(int(buf_meta["ptr"]), size, capacity, N, data) != buf_meta.get("buffer_digest"):
        raise ValueError("snapshot payload buffer digest mismatch before restore")
    buffer.ptr = int(buf_meta["ptr"])
    buffer.size = size
    rows_target = buffer._row(torch.arange(size, device=buffer.device))
    expected_rows = [int(x) for x in buf_meta.get("row_mapping", [])]
    if expected_rows and [int(x) for x in rows_target.detach().cpu().tolist()] != expected_rows:
        raise ValueError("snapshot row_mapping does not match restored ring ptr/size mapping")
    for k in sorted(buffer.data):
        t = data[k]
        exp_tail = tuple(buffer.data[k].shape[2:])
        if tuple(t.shape) != (size, N) + exp_tail:
            raise ValueError(f"snapshot row shape mismatch for {k}: {tuple(t.shape)}")
        if t.dtype != buffer.data[k].dtype:
            raise ValueError(f"snapshot dtype mismatch for {k}: {t.dtype} vs {buffer.data[k].dtype}")
        buffer.data[k][rows_target] = t.to(device=buffer.data[k].device)
    if hasattr(buffer, "_version"):
        buffer._version = int(buf_meta.get("version", 0))
    if hasattr(buffer, "_cw_cache"):
        buffer._cw_cache = None
    if getattr(buffer, "depth_spec", None) is not None and buf_meta.get("depth_spec") is not None:
        if _snapshot_depth_spec_dict(buffer.depth_spec) != buf_meta["depth_spec"]:
            raise ValueError("snapshot depth_spec mismatch vs template buffer")
    if hasattr(buffer, "depth_offsets") and buf_meta.get("depth_offsets") is not None:
        do = buf_meta["depth_offsets"]
        cur = getattr(buffer, "depth_offsets", None)
        if cur is None:
            raise ValueError("template buffer has depth_offsets=None but snapshot has depth_offsets")
        if tuple(cur.shape) != tuple(do.shape) or cur.dtype != do.dtype:
            raise ValueError("snapshot depth_offsets shape/dtype mismatch")
        with torch.no_grad():
            cur.copy_(do.to(device=cur.device))
    for attr in ("depth_history_back", "history_back"):
        if hasattr(buffer, attr) and attr in buf_meta and int(getattr(buffer, attr)) != int(buf_meta[attr]):
            raise ValueError(f"snapshot {attr} mismatch: {getattr(buffer, attr)} vs {buf_meta[attr]}")
    live_rows = buffer._row(torch.arange(size, device=buffer.device))
    live_data = {str(k): buffer.data[k][live_rows] for k in sorted(buffer.data)}
    live_digest = _buffer_valid_data_digest(int(buffer.ptr), size, capacity, N, live_data)
    if live_digest != buf_meta["buffer_digest"]:
        raise ValueError("restored buffer digest mismatch after restore")
    return {
        "buffer_digest": live_digest,
        "buffer_digest_match": True,
        "row_mapping": [int(x) for x in rows_target.detach().cpu().tolist()],
        "size": size, "capacity": capacity, "N": N, "ptr": int(buffer.ptr),
    }


def _new_buffer_copy_from_snapshot(template_buffer, payload: dict[str, Any]):
    """Build an independent, compact (valid-rows-only) buffer copy from a pre-sample snapshot.

    Avoiding unused ring capacity keeps the isolated sampling probe's GPU footprint to the valid rows only
    (a full-capacity ACPReplayBuffer with depth history would allocate gigabytes). The copy preserves the
    producer's ptr/size/capacity/N metadata and exposes the valid rows age-ordered via ``_row(age) -> age``.
    """
    import torch

    buf_meta = payload["buffer"]
    size = int(buf_meta["size"])
    capacity = int(buf_meta["capacity"])
    N = int(buf_meta["N"])
    if size <= 0 or size > capacity:
        raise ValueError(f"invalid snapshot size/capacity: {size}/{capacity}")
    if int(template_buffer.N) != N:
        raise ValueError(f"template N={template_buffer.N} != snapshot N={N}")
    tpl_wkeys = [str(k) for k in getattr(template_buffer, "window_keys", ())]
    if tpl_wkeys != list(buf_meta.get("window_keys") or []):
        raise ValueError("snapshot window_keys mismatch vs template buffer")
    if getattr(template_buffer, "depth_spec", None) is None or buf_meta.get("depth_spec") is None:
        raise ValueError("absent depth_spec metadata refused before sampling")
    if getattr(template_buffer, "depth_offsets", None) is None or buf_meta.get("depth_offsets") is None:
        raise ValueError("absent depth_offsets metadata refused before sampling")
    data = buf_meta.get("data") or {}
    if set(data) != set(template_buffer.data):
        raise ValueError(f"snapshot data keys mismatch vs template: {sorted(set(data) ^ set(template_buffer.data))}")
    if _buffer_valid_data_digest(int(buf_meta["ptr"]), size, capacity, N, data) != buf_meta.get("buffer_digest"):
        raise ValueError("snapshot payload buffer digest mismatch before compact copy")
    clone = copy.copy(template_buffer)
    clone_device = getattr(template_buffer, "device", "cpu")
    new_data = {}
    for k in sorted(template_buffer.data):
        t = data[k]
        exp_tail = tuple(template_buffer.data[k].shape[2:])
        if tuple(t.shape) != (size, N) + exp_tail:
            raise ValueError(f"snapshot row shape mismatch for {k}: {tuple(t.shape)}")
        if t.dtype != template_buffer.data[k].dtype:
            raise ValueError(f"snapshot dtype mismatch for {k}: {t.dtype} vs {template_buffer.data[k].dtype}")
        new_data[k] = t.to(device=template_buffer.data[k].device).contiguous().clone()
    clone.data = new_data
    clone.device = clone_device
    clone.T = capacity
    clone.N = N
    clone.ptr = int(buf_meta["ptr"])
    clone.size = size
    clone._version = int(buf_meta.get("version", 0))
    if hasattr(clone, "_cw_cache"):
        clone._cw_cache = None
    # Valid rows are stored age-ordered 0..size-1; expose identity row mapping so all read paths match producer ages.
    clone._row = lambda age: age
    # Depth spec/offsets/history/dims verified and copied independently.
    if getattr(template_buffer, "depth_spec", None) is not None and buf_meta.get("depth_spec") is not None:
        if _snapshot_depth_spec_dict(template_buffer.depth_spec) != buf_meta["depth_spec"]:
            raise ValueError("snapshot depth_spec mismatch vs template buffer")
    if getattr(template_buffer, "depth_offsets", None) is not None:
        do = buf_meta.get("depth_offsets")
        if do is None:
            raise ValueError("snapshot missing depth_offsets while template has depth_offsets")
        if tuple(do.shape) != tuple(template_buffer.depth_offsets.shape) or do.dtype != template_buffer.depth_offsets.dtype:
            raise ValueError("snapshot depth_offsets shape/dtype mismatch")
        clone.depth_offsets = do.to(device=template_buffer.depth_offsets.device).clone()
        if _digest_structured(clone.depth_offsets) != buf_meta.get("depth_offsets_sha256"):
            raise ValueError("restored depth_offsets digest mismatch vs snapshot")
    for attr in ("depth_history_back", "history_back"):
        if hasattr(template_buffer, attr) and attr in buf_meta:
            if int(getattr(template_buffer, attr)) != int(buf_meta[attr]):
                raise ValueError(f"snapshot {attr} mismatch")
            setattr(clone, attr, int(buf_meta[attr]))
    live_data = {str(k): clone.data[k] for k in sorted(clone.data)}
    restored_digest = _buffer_valid_data_digest(int(buf_meta["ptr"]), size, capacity, N, live_data)
    if restored_digest != buf_meta["buffer_digest"]:
        raise ValueError("restored compact buffer digest mismatch after copy")
    return clone, {
        "buffer_digest": restored_digest,
        "buffer_digest_match": True,
        "compact_valid_rows_only": True,
        "size": size, "capacity": capacity, "N": N, "ptr": int(clone.ptr),
        "row_mapping": [int(x) for x in (buf_meta.get("row_mapping") or list(range(size)))],
    }


def _restore_snapshot_rng_and_verify(payload: dict[str, Any], manifest: dict[str, Any]) -> bool:
    _restore_rng_full(payload["rng"])
    restored = hash_rng_state()
    if restored != payload["rng_digest"] or restored != manifest["rng_digest"]:
        raise ValueError("restored RNG digest mismatch vs producer snapshot")
    return True


# ---------------------------------------------------------------------------
# Controlled sampling suite (native + isolated probe)
# ---------------------------------------------------------------------------
def _hash_eligibility_table(buffer, k: int) -> dict[str, Any]:
    import torch

    flat_prefix, base, counts, weights, any_window = buffer.complete_window_tables(int(k))
    if torch.is_tensor(counts):
        valid_count = int(counts.sum().item())
        envs_with = int((counts > 0).sum().item())
    else:
        valid_count = int(sum(counts))
        envs_with = int(sum(1 for c in counts if c > 0))
    return {
        "k": int(k),
        "flat_prefix_sha256": _digest_structured(flat_prefix),
        "base_sha256": _digest_structured(base),
        "counts_sha256": _digest_structured(counts),
        "weights_sha256": _digest_structured(weights),
        "any_window": bool(any_window),
        "valid_window_count": valid_count,
        "envs_with_windows": envs_with,
    }


def _perform_sampling_suite(buffer, cfg: dict[str, Any], *, return_raw: bool = False):
    """Run the actual sampler + window_depths + flatten on ``buffer`` without copying indices/outputs."""
    import torch

    errors: list[str] = []
    k_req = int(cfg["wm_window"])
    # Item 3 gap: reject absent depth metadata / missing window_keys BEFORE sampling.
    depth_spec = getattr(buffer, "depth_spec", None)
    depth_offsets = getattr(buffer, "depth_offsets", None)
    if depth_spec is None:
        return {"ok": False, "errors": ["missing_depth_spec_metadata"]}
    if depth_offsets is None:
        return {"ok": False, "errors": ["missing_depth_offsets_metadata"]}
    buf_data = getattr(buffer, "data", None)
    required_depth_keys = ["depth_frame", "depth1_frame", "depth_delay"]
    if bool(getattr(depth_spec, "recon_clean", False)):
        required_depth_keys += ["depth_clean", "depth1_clean"]
    if not isinstance(buf_data, dict) or any(k not in buf_data for k in required_depth_keys):
        return {"ok": False, "errors": [f"missing_depth_buffer_keys:{[k for k in required_depth_keys if not isinstance(buf_data, dict) or k not in buf_data]}"]}
    window_keys = [str(k) for k in getattr(buffer, "window_keys", ())]
    if not window_keys:
        return {"ok": False, "errors": ["missing_window_keys_metadata"]}
    expected_sample_keys = sorted(set(window_keys) | {"env", "age0", "s", "s1", "a", "mask", "weight"})
    before_rng = hash_rng_state()
    try:
        eligibility = _hash_eligibility_table(buffer, k_req)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": [f"eligibility_failed:{type(exc).__name__}: {exc}"]}
    if int(eligibility["valid_window_count"]) <= 0 or eligibility["any_window"] is not True:
        return {"ok": False, "errors": ["empty_eligible_windows"], "eligibility": eligibility}
    w = buffer.sample_complete_windows(int(cfg["wm_batch"]), k_req)
    after_rng = hash_rng_state()
    if not isinstance(w, dict) or not w:
        return {"ok": False, "errors": ["empty_samples"], "eligibility": eligibility,
                "before_sampling_rng": before_rng, "after_sampling_rng": after_rng}
    actual_keys = {str(k) for k in w.keys()}
    missing_keys = sorted(set(expected_sample_keys) - actual_keys)
    extra_keys = sorted(actual_keys - set(expected_sample_keys))
    if missing_keys:
        errors.append(f"missing_returned_fields:{missing_keys}")
    if extra_keys:
        errors.append(f"unexpected_returned_fields:{extra_keys}")
    for f in expected_sample_keys:
        if f in w:
            v = w[f]
            try:
                t = _as_torch_tensor(v)
            except TypeError as exc:
                errors.append(f"empty_or_non_tensor_field:{f}:{exc}")
                continue
            if int(t.numel()) <= 0:
                errors.append(f"empty_field:{f}")
            if _finite_structured(t) is False:
                errors.append(f"nonfinite_field:{f}")
    if "mask" in w:
        try:
            if int(_as_torch_tensor(w["mask"]).ndim) != 2:
                errors.append("mask_not_2d")
        except TypeError:
            errors.append("mask_not_tensor")
    if errors:
        return {"ok": False, "errors": errors, "eligibility": eligibility,
                "before_sampling_rng": before_rng, "after_sampling_rng": after_rng,
                "window_keys": sorted(window_keys), "expected_sample_keys": expected_sample_keys,
                "sample_field_names": sorted(str(k) for k in w.keys())}
    sample_field_names = sorted(str(k) for k in w.keys())
    sample_hashes = {str(k): _digest_structured(w[k]) for k in w}
    try:
        B, k = int(w["mask"].shape[0]), int(w["mask"].shape[1])
        Bz = min(int(cfg["latent_windows"]), B)
        Br = min(int(cfg["latent_recon_images"]), Bz * k)
        d0, d1, ri, rt = buffer.window_depths(w["age0"], w["env"], k, Bz, Br)
        with torch.no_grad():
            flat = w["s1"][:Bz].flatten(0, 1)[:Br].float()
            bp1, bR1 = _flatten_pose_state(flat)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "errors": [f"sampling_outputs_failed:{type(exc).__name__}: {exc}"],
                "eligibility": eligibility, "before_sampling_rng": before_rng, "after_sampling_rng": after_rng,
                "sample": sample_hashes, "sample_field_names": sample_field_names,
                "window_keys": sorted(window_keys), "expected_sample_keys": expected_sample_keys}
    depth_stacks = {
        "Bz": int(Bz), "Br": int(Br), "k": int(k),
        "depth0": _digest_structured(d0), "depth1": _digest_structured(d1),
        "recon_in": _digest_structured(ri), "recon_tgt": _digest_structured(rt),
    }
    sample_positions = {
        "s1_poses": _digest_structured(flat), "bp1": _digest_structured(bp1), "bR1": _digest_structured(bR1),
    }
    for name, t in (("depth0", d0), ("depth1", d1), ("recon_in", ri), ("recon_tgt", rt),
                    ("flat_s1", flat), ("bp1", bp1), ("bR1", bR1)):
        try:
            tt = _as_torch_tensor(t)
        except TypeError:
            errors.append(f"non_tensor_or_missing:{name}")
            continue
        if int(tt.numel()) <= 0:
            errors.append(f"empty_or_missing:{name}")
        if _finite_structured(tt) is False:
            errors.append(f"nonfinite:{name}")
    result = {
        "ok": bool(not errors),
        "errors": errors,
        "before_sampling_rng": before_rng,
        "after_sampling_rng": after_rng,
        "eligibility": eligibility,
        "B": int(B), "k": int(k), "Bz": int(Bz), "Br": int(Br),
        "window_keys": sorted(window_keys),
        "expected_sample_keys": expected_sample_keys,
        "sample_field_names": sample_field_names,
        "sample": sample_hashes,
        "depth_stacks": depth_stacks,
        "sample_positions": sample_positions,
    }
    if return_raw:
        return result, {"w": w, "d0": d0, "d1": d1, "ri": ri, "rt": rt, "flat": flat, "bp1": bp1, "bR1": bR1}
    return result


def compare_sampling_results(a: Any, b: Any) -> dict[str, Any]:
    mismatch: list[str] = []
    if not isinstance(a, dict) or not isinstance(b, dict):
        return {"equal": False, "mismatch_fields": ["<not_dict>"]}
    required = (
        "before_sampling_rng", "after_sampling_rng", "eligibility",
        "B", "k", "Bz", "Br", "window_keys", "expected_sample_keys",
        "sample_field_names", "sample", "depth_stacks", "sample_positions",
    )
    for key in required:
        if key not in a or key not in b:
            mismatch.append(f"missing:{key}")
        elif not _canonical_value_equal(a.get(key), b.get(key)):
            if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                sub = sorted(set(a[key]) | set(b[key]))
                for sk in sub:
                    if not _canonical_value_equal(a[key].get(sk), b[key].get(sk)):
                        mismatch.append(f"{key}.{sk}")
            else:
                mismatch.append(key)
    return {"equal": bool(not mismatch), "mismatch_fields": mismatch}


# ---------------------------------------------------------------------------
# Shared-runner identical-input replay pack / clone replay
# ---------------------------------------------------------------------------
def _snapshot_state_dict(module) -> dict[str, Any]:
    return {str(k): v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _load_state_dict_cpu(module, state: dict[str, Any]) -> None:
    target = module.state_dict()
    moved = {}
    for k, v in state.items():
        if k in target:
            tv = target[k]
            moved[k] = v.to(device=tv.device, dtype=tv.dtype) if hasattr(v, "to") else v
        else:
            moved[k] = v
    module.load_state_dict(moved)


def save_replay_pack(
    out_dir: Path,
    *,
    seed: int,
    run_id: str,
    profile: str,
    producer_pid: int,
    role: str,
    suffix: str,
    records: list[dict[str, Any]],
    initial_pol_norm_state: dict[str, Any],
    initial_wm_in_norm_state: dict[str, Any],
    initial_rng: dict[str, Any],
) -> dict[str, Any]:
    import torch

    if len(records) != PARITY_TRACE_STEPS or [int(r.get("step", -1)) for r in records] != list(range(PARITY_TRACE_STEPS)):
        raise ValueError(f"replay pack requires ordered steps 0..{PARITY_TRACE_STEPS - 1}, got {len(records)}")
    out_dir = Path(out_dir)
    pack_path = out_dir / f"parity_s{int(seed)}_ctrl{suffix}_replay_pack.pt"
    manifest_path = out_dir / f"parity_s{int(seed)}_ctrl{suffix}_replay_pack.manifest.json"
    initial_rng_digest = _digest_rng_full(initial_rng)
    payload = {
        "schema_version": PARITY_REPLAY_PACK_SCHEMA,
        "meta": {
            "seed": int(seed), "run_id": str(run_id), "profile": str(profile),
            "orca_run_id": ORCA_RUN_ID, "producer_pid": int(producer_pid), "role": str(role),
            "created_at": now_iso(), "created_epoch": float(time.time()),
        },
        "records": records,
        "initial_pol_norm_state": initial_pol_norm_state,
        "initial_wm_in_norm_state": initial_wm_in_norm_state,
        "initial_rng": initial_rng,
        "initial_rng_digest": initial_rng_digest,
    }
    torch.save(payload, pack_path)
    sha = sha256_file(pack_path)
    manifest = {
        "schema_version": PARITY_REPLAY_MANIFEST_SCHEMA,
        "seed": int(seed), "run_id": str(run_id), "orca_run_id": ORCA_RUN_ID,
        "profile": str(profile), "producer_pid": int(producer_pid), "role": str(role),
        "pack_file": pack_path.name, "pack_sha256": sha, "pack_bytes": int(pack_path.stat().st_size),
        "n_records": len(records), "record_steps": [int(r.get("step", -1)) for r in records],
        "initial_rng_digest": initial_rng_digest,
        "created_at": payload["meta"]["created_at"], "created_epoch": payload["meta"]["created_epoch"],
    }
    manifest["manifest_sha256"] = _canonical_manifest_digest(manifest)
    atomic_json(manifest_path, manifest)
    return {"pt_path": str(pack_path), "manifest_path": str(manifest_path), "manifest": manifest, "payload": payload}


def load_replay_pack(pack_path: Path, manifest_path: Path, *, expected_run_id=None, expected_seed=None,
                     expected_profile=None) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = load_json(manifest_path)
    if manifest.get("schema_version") != PARITY_REPLAY_MANIFEST_SCHEMA:
        raise ValueError("bad replay pack manifest schema")
    if manifest.get("manifest_sha256") != _canonical_manifest_digest(manifest):
        raise ValueError("replay pack manifest checksum mismatch")
    if manifest.get("orca_run_id") != ORCA_RUN_ID:
        raise ValueError("replay pack orca_run_id mismatch")
    for key, exp in (("run_id", expected_run_id), ("seed", expected_seed), ("profile", expected_profile)):
        if exp is not None and manifest.get(key) != exp:
            raise ValueError(f"replay pack manifest {key} mismatch")
    if manifest.get("record_steps") != list(range(PARITY_TRACE_STEPS)) or int(manifest.get("n_records", -1)) != PARITY_TRACE_STEPS:
        raise ValueError("replay pack manifest does not cover ordered steps 0..63")
    pack_path = Path(pack_path)
    if not pack_path.is_file() or sha256_file(pack_path) != manifest.get("pack_sha256"):
        raise ValueError("replay pack payload missing or SHA-256 mismatch")
    payload = _torch_load_snapshot(pack_path)
    if not isinstance(payload, dict) or payload.get("schema_version") != PARITY_REPLAY_PACK_SCHEMA:
        raise ValueError("replay pack payload schema mismatch")
    if (payload.get("meta") or {}).get("run_id") != manifest.get("run_id"):
        raise ValueError("replay pack payload/manifest run_id mismatch")
    recs = payload.get("records")
    if not isinstance(recs, list) or len(recs) != PARITY_TRACE_STEPS or [int(r.get("step", -1)) for r in recs] != list(range(PARITY_TRACE_STEPS)):
        raise ValueError("replay pack payload records do not cover ordered steps 0..63")
    if payload.get("initial_rng_digest") != manifest.get("initial_rng_digest") or _digest_rng_full(payload.get("initial_rng")) != manifest.get("initial_rng_digest"):
        raise ValueError("replay pack initial RNG digest mismatch")
    return payload, manifest


def build_replay_expected_from_trace(
    trace: dict[str, Any],
    *,
    seed: int, run_id: str, profile: str, producer_pid: int,
    initial_pol_norm_state: dict[str, Any],
    initial_wm_in_norm_state: dict[str, Any],
    initial_rng: dict[str, Any],
    replay_pack_sha256: str | None = None,
) -> dict[str, Any]:
    steps_out: list[dict[str, Any]] = []
    errors: list[str] = []
    tr_steps = trace.get("steps") if isinstance(trace, dict) else None
    if not isinstance(tr_steps, list) or len(tr_steps) != PARITY_TRACE_STEPS:
        errors.append("trace_steps_not_64")
        tr_steps = tr_steps if isinstance(tr_steps, list) else []
    for i, st in enumerate(tr_steps):
        pre = st.get("pre_step") if isinstance(st, dict) else {}
        post = st.get("post_env_step") if isinstance(st, dict) else {}
        entry = {
            "step": i,
            "norm_obs": pre.get("norm_obs") if isinstance(pre, dict) else None,
            "ac_inference_out": pre.get("ac_inference_out") if isinstance(pre, dict) else None,
            "action_a_in": pre.get("action_a_in") if isinstance(pre, dict) else None,
            "post_action_rng": pre.get("post_action_rng") if isinstance(pre, dict) else None,
            "pol_norm_state_end": post.get("pol_norm_state_end") if isinstance(post, dict) else None,
            "wm_in_norm_state_end": post.get("wm_in_norm_state_end") if isinstance(post, dict) else None,
        }
        for k in ("norm_obs", "ac_inference_out", "action_a_in", "post_action_rng",
                  "pol_norm_state_end", "wm_in_norm_state_end"):
            if entry[k] is None:
                errors.append(f"step{i}:missing_expected_{k}")
        steps_out.append(entry)
    expected = {
        "schema_version": "phase3b_parity_replay_expected_v1",
        "seed": int(seed), "run_id": str(run_id), "profile": str(profile),
        "orca_run_id": ORCA_RUN_ID, "producer_pid": int(producer_pid),
        "replay_pack_sha256": replay_pack_sha256,
        "steps": steps_out,
        "initial_pol_norm_state_sha256": _digest_structured(initial_pol_norm_state),
        "initial_wm_in_norm_state_sha256": _digest_structured(initial_wm_in_norm_state),
        "initial_rng_digest": _digest_rng_full(initial_rng),
    }
    expected["errors"] = errors
    expected["manifest_sha256"] = _canonical_manifest_digest(expected)
    return expected


def write_replay_expected(out_dir: Path, seed: int, expected: dict[str, Any]) -> Path:
    out_dir = Path(out_dir)
    path = out_dir / f"parity_s{int(seed)}_ctrl_replay_expected.json"
    atomic_json(path, expected)
    return path


def load_replay_expected(
    path: Path, *, expected_run_id: str, expected_seed: int, expected_profile: str,
    expected_pack_sha256: str, expected_producer_pid: int | None = None,
) -> dict[str, Any]:
    exp = load_json(path)
    if not isinstance(exp, dict) or exp.get("schema_version") != "phase3b_parity_replay_expected_v1":
        raise ValueError("replay expected schema mismatch")
    if exp.get("manifest_sha256") != _canonical_manifest_digest(exp):
        raise ValueError("replay expected checksum mismatch")
    if exp.get("orca_run_id") != ORCA_RUN_ID:
        raise ValueError("replay expected orca_run_id mismatch")
    if exp.get("run_id") != expected_run_id or exp.get("seed") != expected_seed or exp.get("profile") != expected_profile:
        raise ValueError("replay expected run/seed/profile mismatch")
    if expected_producer_pid is not None and exp.get("producer_pid") != expected_producer_pid:
        raise ValueError("replay expected producer_pid mismatch")
    if exp.get("replay_pack_sha256") != expected_pack_sha256:
        raise ValueError("replay expected replay_pack_sha256 mismatch")
    steps = exp.get("steps")
    if not isinstance(steps, list) or len(steps) != PARITY_TRACE_STEPS or [int(s.get("step", -1)) for s in steps] != list(range(PARITY_TRACE_STEPS)):
        raise ValueError("replay expected steps are not ordered 0..63")
    if exp.get("errors"):
        raise ValueError(f"replay expected has build errors: {exp.get('errors')[:5]}")
    for k in ("initial_pol_norm_state_sha256", "initial_wm_in_norm_state_sha256", "initial_rng_digest"):
        if not _is_hex64(exp.get(k)):
            raise ValueError(f"replay expected missing {k}")
    return exp


def _run_shared_replay(runner, pack_payload: dict[str, Any], *, expected: dict[str, Any]) -> dict[str, Any]:
    """Replay ALL ordered steps 0..63 on fresh clones, restoring starting states/RNG and per-step pre-noise RNG.

    Verifies inference output before noise, noisy clamped action after noise, and final/step-end normalizer buffers
    against the producer's native recorded trace as well as recording per-step outputs for cross-clone comparison.
    """
    import torch

    errors: list[str] = []
    records = pack_payload.get("records")
    if not isinstance(records, list) or len(records) != PARITY_TRACE_STEPS or [int(r.get("step", -1)) for r in records] != list(range(PARITY_TRACE_STEPS)):
        return {"ok": False, "errors": ["replay_pack_records_not_ordered_0_63"], "records": [],
                "n_records": 0, "n_expected": PARITY_TRACE_STEPS, "full_64_coverage": False}
    exp_steps = expected.get("steps") if isinstance(expected, dict) else None
    if not isinstance(exp_steps, list) or len(exp_steps) != PARITY_TRACE_STEPS:
        return {"ok": False, "errors": ["replay_expected_steps_not_64"], "records": [],
                "n_records": 0, "n_expected": PARITY_TRACE_STEPS, "full_64_coverage": False}
    native_rng_full = _capture_rng_full()
    native_rng_digest = _digest_rng_full(native_rng_full)
    native_pol_state = hash_module(runner.pol_norm)["state"]
    native_wm_in_state = hash_module(runner.wm.in_norm)["state"]
    native_ac_state = hash_module(runner.ac)["state"]
    try:
        device = next(runner.pol_norm.parameters()).device
    except Exception:  # noqa: BLE001
        device = getattr(runner, "device", "cpu")
    pol_clone = copy.deepcopy(runner.pol_norm)
    wm_in_clone = copy.deepcopy(runner.wm.in_norm)
    ac_clone = copy.deepcopy(runner.ac)
    for _m in (pol_clone, wm_in_clone):
        if isinstance(getattr(_m, "__dict__", None), dict) and "update" in _m.__dict__:
            del _m.__dict__["update"]
    for m in (pol_clone, wm_in_clone, ac_clone):
        try:
            m.eval()
        except Exception:  # noqa: BLE001
            pass
    initial_state_match = False
    initial_rng_restored_ok = False
    try:
        _load_state_dict_cpu(pol_clone, pack_payload.get("initial_pol_norm_state") or {})
        _load_state_dict_cpu(wm_in_clone, pack_payload.get("initial_wm_in_norm_state") or {})
        loaded_pol_sha = _digest_structured(_snapshot_state_dict(pol_clone))
        loaded_wm_sha = _digest_structured(_snapshot_state_dict(wm_in_clone))
        initial_state_match = bool(
            loaded_pol_sha == expected.get("initial_pol_norm_state_sha256")
            and loaded_wm_sha == expected.get("initial_wm_in_norm_state_sha256")
        )
        if not initial_state_match:
            errors.append("initial_norm_state_digest_mismatch_vs_expected")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"initial_state_load_failed:{type(exc).__name__}: {exc}")
    rec_out: list[dict[str, Any]] = []
    mismatch_steps: list[int] = []
    mismatches: list[dict[str, Any]] = []
    all_finite = True
    try:
        # Restore exact starting RNG BEFORE step-0 inference.
        _restore_rng_full(pack_payload.get("initial_rng"))
        initial_rng_restored_ok = bool(_digest_rng_full(_capture_rng_full()) == expected.get("initial_rng_digest"))
        if not initial_rng_restored_ok:
            errors.append("initial_rng_digest_mismatch_vs_expected")
        with torch.no_grad():
            for idx, rec in enumerate(records):
                if not isinstance(rec, dict) or rec.get("step") != idx:
                    errors.append(f"record_{idx}_bad_step")
                    continue
                if not all(k in rec for k in ("obs_in", "wm_in", "pre_noise_rng_full")):
                    errors.append(f"record_{idx}_missing_obs_wm_or_rng")
                    continue
                obs_cpu = _as_torch_tensor(rec["obs_in"])
                wm_cpu = _as_torch_tensor(rec["wm_in"])
                if obs_cpu.numel() <= 0 or wm_cpu.numel() <= 0:
                    errors.append(f"record_{idx}_empty_inputs")
                    continue
                obs = obs_cpu.to(device=device)
                wm_in = wm_cpu.to(device=device)
                pol_clone.update(obs)
                norm_out = pol_clone(obs)
                a_mean = ac_clone.act_inference(norm_out)  # inference BEFORE noise
                # Restore this step's recorded pre-noise RNG immediately before action-noise draw.
                _restore_rng_full(rec["pre_noise_rng_full"])
                noisy = torch.clamp(a_mean + runner.action_noise_std * torch.randn_like(a_mean), -20.0, 20.0)
                rng_after_draw = hash_rng_state()  # noisy action AFTER noise; RNG immediately before env.step
                wm_in_clone.update(wm_in)
                pol_state = hash_module(pol_clone)["state"]
                wm_state = hash_module(wm_in_clone)["state"]
                finite_values = [
                    _finite_structured(obs), _finite_structured(norm_out), _finite_structured(a_mean),
                    _finite_structured(noisy), _finite_structured(wm_in),
                ]
                if any(v is False for v in finite_values):
                    all_finite = False
                out_rec = {
                    "step": idx,
                    "obs_in_sha256": _digest_structured(obs),
                    "norm_out_sha256": _digest_structured(norm_out),
                    "a_mean_sha256": _digest_structured(a_mean),
                    "noisy_action_sha256": _digest_structured(noisy),
                    "wm_in_sha256": _digest_structured(wm_in),
                    "rng_after_draw": rng_after_draw,
                    "pol_norm_state": pol_state,
                    "wm_in_norm_state": wm_state,
                }
                exp = exp_steps[idx]
                step_bad: list[str] = []
                if out_rec["norm_out_sha256"] != exp.get("norm_obs"):
                    step_bad.append("norm_obs")
                if out_rec["a_mean_sha256"] != exp.get("ac_inference_out"):
                    step_bad.append("ac_inference_out")
                if out_rec["noisy_action_sha256"] != exp.get("action_a_in"):
                    step_bad.append("action_a_in")
                if not _canonical_value_equal(rng_after_draw, exp.get("post_action_rng")):
                    step_bad.append("post_action_rng")
                if not _canonical_value_equal(pol_state, exp.get("pol_norm_state_end")):
                    step_bad.append("pol_norm_state_end")
                if not _canonical_value_equal(wm_state, exp.get("wm_in_norm_state_end")):
                    step_bad.append("wm_in_norm_state_end")
                out_rec["expected_match"] = bool(not step_bad)
                out_rec["expected_mismatch_fields"] = step_bad
                if step_bad:
                    mismatch_steps.append(idx)
                    mismatches.append({"step": idx, "fields": step_bad})
                rec_out.append(out_rec)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"replay_execution_failed:{type(exc).__name__}: {exc}")
    finally:
        _restore_rng_full(native_rng_full)
    native_rng_restored = bool(_digest_rng_full(_capture_rng_full()) == native_rng_digest)
    native_pol_unchanged = bool(hash_module(runner.pol_norm)["state"] == native_pol_state)
    native_wm_unchanged = bool(hash_module(runner.wm.in_norm)["state"] == native_wm_in_state)
    native_ac_unchanged = bool(hash_module(runner.ac)["state"] == native_ac_state)
    if not native_rng_restored:
        errors.append("native_rng_not_restored")
    if not (native_pol_unchanged and native_wm_unchanged):
        errors.append("native_norm_state_mutated")
    if not native_ac_unchanged:
        errors.append("native_ac_state_mutated")
    if not all_finite:
        errors.append("nonfinite_replay_outputs")
    if len(rec_out) != PARITY_TRACE_STEPS:
        errors.append(f"replay_coverage={len(rec_out)}!={PARITY_TRACE_STEPS}")
    if mismatch_steps:
        errors.append(f"expected_trace_mismatch_steps={mismatch_steps[:12]}")
    final_pol = hash_module(pol_clone)["state"] if "pol_clone" in locals() else None
    final_wm = hash_module(wm_in_clone)["state"] if "wm_in_clone" in locals() else None
    final_buffers_match_expected = bool(
        rec_out and not mismatch_steps
        and _canonical_value_equal(final_pol, exp_steps[-1].get("pol_norm_state_end"))
        and _canonical_value_equal(final_wm, exp_steps[-1].get("wm_in_norm_state_end"))
    )
    if not final_buffers_match_expected and rec_out:
        errors.append("final_norm_buffers_differ_from_expected")
    full_64 = bool(len(rec_out) == PARITY_TRACE_STEPS and [r["step"] for r in rec_out] == list(range(PARITY_TRACE_STEPS)))
    ok = bool(
        not errors and full_64 and all_finite and initial_state_match and initial_rng_restored_ok
        and not mismatch_steps and final_buffers_match_expected
        and native_rng_restored and native_pol_unchanged and native_wm_unchanged and native_ac_unchanged
    )
    return {
        "ok": ok,
        "errors": errors,
        "n_records": len(rec_out),
        "n_expected": PARITY_TRACE_STEPS,
        "full_64_coverage": full_64,
        "records": rec_out,
        "expected_match": bool(not mismatch_steps and full_64),
        "mismatch_steps": mismatch_steps,
        "mismatches": mismatches,
        "final_pol_norm_state": final_pol,
        "final_wm_in_norm_state": final_wm,
        "final_buffers_match_expected": final_buffers_match_expected,
        "initial_norm_state_match": initial_state_match,
        "initial_rng_restored_ok": initial_rng_restored_ok,
        "all_finite": bool(all_finite),
        "native_rng_restored": native_rng_restored,
        "native_norm_state_unchanged": bool(native_pol_unchanged and native_wm_unchanged),
        "native_ac_state_unchanged": native_ac_unchanged,
    }


def compare_shared_replay_results(a: Any, b: Any) -> dict[str, Any]:
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return {"equal": False, "mismatch_fields": ["<not_dict>"], "ok": False}
    mismatch: list[str] = []
    if a.get("ok") is not True or b.get("ok") is not True:
        mismatch.append("not_ok")
    if a.get("full_64_coverage") is not True or b.get("full_64_coverage") is not True:
        mismatch.append("not_full_64_coverage")
    if int(a.get("n_records", -1)) != PARITY_TRACE_STEPS or int(b.get("n_records", -1)) != PARITY_TRACE_STEPS:
        mismatch.append("n_records_not_64")
    if a.get("expected_match") is not True or b.get("expected_match") is not True:
        mismatch.append("expected_trace_mismatch")
    for key in ("n_records", "records", "final_pol_norm_state", "final_wm_in_norm_state"):
        if not _canonical_value_equal(a.get(key), b.get(key)):
            mismatch.append(key)
    return {"equal": bool(not mismatch), "mismatch_fields": mismatch, "ok": bool(not mismatch)}

def _capture_solver_counters(data, nonfinite: list[str] | None = None, path: str = "solver") -> dict[str, Any]:
    """Capture unwrapped, finite-validated solver diagnostics from sim.data."""
    import torch

    fields: dict[str, Any] = {}
    available: list[str] = []
    errors: list[str] = []
    candidate_names = (
        "ncon", "nefc", "solver_niter", "ne", "nf", "nl", "nisland", "nidof",
        "ntree_awake", "nbody_awake", "nv_awake", "overflow", "warn_overflow",
    )
    for name in candidate_names:
        try:
            if not hasattr(data, name):
                continue
            val = getattr(data, name)
            if val is None:
                continue
            t = torch.tensor(val) if isinstance(val, (int, float, bool)) else _as_torch_tensor(val)
            fin = _finite_structured(t)
            h = _tensor_hash(t)
            is_finite = bool(fin is not False)
            if not is_finite:
                errors.append(f"{name}:nonfinite")
                if nonfinite is not None:
                    nonfinite.append(f"{path}.{name}")
            fields[name] = {
                "sha256": h, "finite": is_finite,
                "shape": list(t.shape), "dtype": str(t.dtype),
            }
            if is_finite:
                available.append(name)
        except AttributeError:
            continue
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}:read_error:{type(exc).__name__}:{exc}")
    ok = bool(available) and not errors and bool(fields) and all(
        isinstance(v, dict) and v.get("finite") is True for v in fields.values()
    )
    return {
        "fields": fields,
        "available": sorted(available),
        "errors": errors,
        "ok": bool(ok),
    }


def _sim_data_digest(sim, attr: str, nonfinite: list[str], path: str) -> str:
    val = getattr(sim.data, attr)
    return _record_finite(val, path, nonfinite)


def _cpu_clone(t):
    return _as_torch_tensor(t).detach().to("cpu", copy=True).clone()


class _CollectTraceRecorder:
    """Temporary in-process observation of the single native runner.collect(64).

    All wrappers only read/hash values at consumption (no extra inference/normalization/RNG draws, no collect split).
    Every sim.step substep captures ordered pre/post physics data, controls and RNG at the integration boundary.
    """

    def __init__(self, runner, env, *, n_steps: int = PARITY_TRACE_STEPS, seed: int = 42, role: str = "",
                 capture_replay_inputs: bool = True):
        self.capture_replay_inputs = bool(capture_replay_inputs)
        self.runner = runner
        self.env = env
        self.n_steps = int(n_steps)
        self.seed = int(seed)
        self.role = str(role)
        self.scratch: dict[int, dict[str, Any]] = {i: {} for i in range(self.n_steps + 2)}
        self.current_step = 0
        self.env_step_count = 0
        self.in_env_step = False
        self.post_env_active = False
        self.active = False
        self.nonfinite: list[str] = []
        self.order_errors: list[str] = []
        self.depth_errors: list[str] = []
        self.extra_errors: list[str] = []
        self.substep_count_errors: list[str] = []
        self.raw_substeps: list[dict[str, Any]] = []
        self.replay_records_partial: dict[int, dict[str, Any]] = {}
        self._restores: list[tuple[str, Any]] = []
        self._binding_checks: list[tuple[str, Any, str, Any, bool, bool]] = []
        self._pol_handle = None
        self._module = None
        self.restore_errors: list[str] = []
        self.verify_result: dict[str, Any] | None = None
        self.decimation: int | None = None
        self._unwrapped = None

    def _patch_attr(self, obj, name: str, new_fn, label: str):
        had_dict = hasattr(obj, "__dict__") and name in obj.__dict__
        old = getattr(obj, name)

        def _restore():
            if had_dict:
                setattr(obj, name, old)
            else:
                d = getattr(obj, "__dict__", None)
                if isinstance(d, dict) and name in d:
                    delattr(obj, name)

        setattr(obj, name, new_fn)
        self._binding_checks.append((label, obj, name, old, had_dict, False))
        return _restore

    def _patch_module_func(self, mod, name: str, new_fn, label: str):
        old = getattr(mod, name)

        def _restore():
            setattr(mod, name, old)

        setattr(mod, name, new_fn)
        self._binding_checks.append((label, mod, name, old, True, True))
        return _restore

    def _scr(self) -> dict[str, Any]:
        i = int(self.current_step)
        if i not in self.scratch:
            self.scratch[i] = {}
        return self.scratch[i]

    def _phase_prefix(self) -> str:
        return "post_" if self.post_env_active else "pre_"

    def install(self) -> None:
        import torch

        self.active = True
        runner, env = self.runner, self.env
        mod_name = type(runner).__module__
        self._module = sys.modules.get(mod_name) or importlib.import_module(mod_name)
        # Depth observation functions resolved from the runner module globals during collect().
        for fname in ("read_camera_noised_frame", "read_camera_clean_frame", "read_depth_delay", "quantize_depth"):
            if not hasattr(self._module, fname):
                raise RuntimeError(f"runner module missing depth function {fname} for trace instrumentation")
            orig = getattr(self._module, fname)

            def _make_wrapper(name: str, orig_fn):
                def _wrapped(*a, **kw):
                    res = orig_fn(*a, **kw)
                    if not self.active:
                        return res
                    i = int(self.current_step)
                    sc = self._scr()
                    prefix = self._phase_prefix()
                    if name in ("read_camera_noised_frame", "read_camera_clean_frame"):
                        kind = "noised" if "noised" in name else "clean"
                        sc[f"{prefix}read_{kind}_raw"] = _record_finite(
                            res, f"step{i}.{prefix}read_{kind}_raw", self.nonfinite
                        )
                    elif name == "read_depth_delay":
                        sc[f"{prefix}delay"] = _record_finite(
                            res, f"step{i}.{prefix}delay", self.nonfinite
                        )
                    elif name == "quantize_depth":
                        x = a[0] if a else kw.get("x")
                        key_noised_done = f"{prefix}quant_noised_done"
                        if not sc.get(key_noised_done):
                            kind = "noised"
                            sc[key_noised_done] = True
                        else:
                            kind = "clean"
                        sc[f"{prefix}{kind}_raw"] = _record_finite(
                            x, f"step{i}.{prefix}{kind}_raw", self.nonfinite
                        )
                        sc[f"{prefix}{kind}_q"] = _record_finite(
                            res, f"step{i}.{prefix}{kind}_q", self.nonfinite
                        )
                    return res

                return _wrapped

            self._restores.append((
                f"module.{fname}",
                self._patch_module_func(self._module, fname, _make_wrapper(fname, orig), f"module.{fname}"),
            ))

        # pol_norm forward hook (no extra call; observes the real normalized output)
        def _on_pol_forward(_mod, args, output):
            if not self.active:
                return
            i = int(self.current_step)
            sc = self._scr()
            sc.setdefault("call_order", []).append("pol_forward")
            if args:
                sc["pol_norm_forward_input"] = _record_finite(
                    args[0], f"step{i}.pre_step.pol_norm_forward_input", self.nonfinite
                )
            sc["norm_obs"] = _record_finite(output, f"step{i}.pre_step.norm_obs", self.nonfinite)
            sc["pol_forward_calls"] = int(sc.get("pol_forward_calls", 0)) + 1

        self._pol_handle = runner.pol_norm.register_forward_hook(_on_pol_forward)

        # pol_norm.update wrapper (captures actual obs_in input, all steps for full replay; no RNG)
        orig_pol_update = runner.pol_norm.update

        def _pol_update(*a, **kw):
            obs = a[0] if a else kw.get("obs")
            sc = self._scr()
            i = int(self.current_step)
            sc.setdefault("call_order", []).append("pol_update")
            sc["pol_update_calls"] = int(sc.get("pol_update_calls", 0)) + 1
            if obs is not None:
                sc["pol_norm_input"] = _record_finite(obs, f"step{i}.pre_step.pol_norm_input", self.nonfinite)
                sc["obs_in"] = sc["pol_norm_input"]
                if self.capture_replay_inputs and 0 <= i < self.n_steps and torch.is_tensor(_as_torch_tensor(obs)):
                    self.replay_records_partial.setdefault(i, {})["obs_in"] = _cpu_clone(obs)
            return orig_pol_update(*a, **kw)

        self._restores.append((
            "pol_norm.update",
            self._patch_attr(runner.pol_norm, "update", _pol_update, "pol_norm.update"),
        ))

        # ac.act_inference wrapper (captures actual normalized input/output and full pre-noise RNG state)
        orig_act = runner.ac.act_inference

        def _act(*a, **kw):
            obs = a[0] if a else kw.get("observations")
            sc = self._scr()
            i = int(self.current_step)
            sc.setdefault("call_order", []).append("ac_inference")
            sc["ac_inference_calls"] = int(sc.get("ac_inference_calls", 0)) + 1
            if obs is not None:
                sc["ac_input"] = _record_finite(obs, f"step{i}.pre_step.ac_input", self.nonfinite)
            out = orig_act(*a, **kw)
            # Inference is deterministic (no RNG); state captured here is immediately before the noise draw.
            sc["ac_inference_out"] = _record_finite(out, f"step{i}.pre_step.ac_inference_out", self.nonfinite)
            sc["pre_noise_rng"] = hash_rng_state()
            if self.capture_replay_inputs and 0 <= i < self.n_steps:
                self.replay_records_partial.setdefault(i, {})["pre_noise_rng_full"] = _capture_rng_full()
            return out

        self._restores.append((
            "ac.act_inference",
            self._patch_attr(runner.ac, "act_inference", _act, "ac.act_inference"),
        ))

        # reader.state wrapper (captures raw pre-reset S1 before sanitization)
        orig_reader_state = runner.reader.state

        def _reader_state(*a, **kw):
            res = orig_reader_state(*a, **kw)
            if not self.active:
                return res
            sc = self._scr()
            i = int(self.current_step)
            if self.post_env_active and "raw_s1" not in sc:
                sc["raw_s1"] = _record_finite(res, f"step{i}.post_env_step.raw_s1", self.nonfinite)
            elif not self.in_env_step and not self.post_env_active and "reader_state_pre" not in sc:
                sc["reader_state_pre"] = _record_finite(res, f"step{i}.pre_step.reader_state_pre", self.nonfinite)
            return res

        self._restores.append((
            "reader.state",
            self._patch_attr(runner.reader, "state", _reader_state, "reader.state"),
        ))

        # env.step wrapper: pre-action fields, action input, RNG immediately before step, returned/am.action fields
        orig_env_step = env.step

        def _env_step(actions, *a, **kw):
            i = int(self.env_step_count)
            if i >= self.n_steps + 1:
                self.extra_errors.append(f"unexpected env.step index {i}")
            self.current_step = i
            self.in_env_step = True
            self.post_env_active = False
            self.raw_substeps = []
            sc = self._scr()
            sc["env_step_called"] = True
            sc["action_a_in"] = _record_finite(actions, f"step{i}.pre_step.action_a_in", self.nonfinite)
            sc["post_action_rng"] = hash_rng_state()
            sc["runner_obs"] = _record_finite(runner.obs, f"step{i}.pre_step.runner_obs", self.nonfinite)
            if getattr(runner, "unwrapped", None) is not None:
                unwrapped = runner.unwrapped
            else:
                unwrapped = env.unwrapped
            self._unwrapped = unwrapped
            sim = unwrapped.sim
            sc["qpos_pre"] = _sim_data_digest(sim, "qpos", self.nonfinite, f"step{i}.pre_step.qpos_pre")
            sc["qvel_pre"] = _sim_data_digest(sim, "qvel", self.nonfinite, f"step{i}.pre_step.qvel_pre")
            try:
                sc["ctrl_pre"] = _sim_data_digest(sim, "ctrl", self.nonfinite, f"step{i}.pre_step.ctrl_pre")
            except Exception as exc:  # noqa: BLE001
                self.extra_errors.append(f"step{i}.pre_step.ctrl_pre_unavailable:{type(exc).__name__}:{exc}")
            if self.capture_replay_inputs and 0 <= i < self.n_steps:
                self.replay_records_partial.setdefault(i, {})["action_a_in"] = _cpu_clone(actions)
            self.env_step_count = i + 1
            try:
                res = orig_env_step(actions, *a, **kw)
            except BaseException:
                self.in_env_step = False
                raise
            self.in_env_step = False
            self.post_env_active = True
            # returned observations/reward/done and action_manager.action (distinct from a_in)
            try:
                obs1, rew, dones = res[0], res[1], res[2]
                sc["obs1"] = _record_finite(obs1, f"step{i}.post_env_step.obs1", self.nonfinite)
                sc["rew"] = _record_finite(rew, f"step{i}.post_env_step.rew", self.nonfinite)
                sc["dones"] = _record_finite(dones, f"step{i}.post_env_step.dones", self.nonfinite)
            except Exception as exc:  # noqa: BLE001
                self.extra_errors.append(f"step{i}.post_env_step.return_tuple_invalid:{type(exc).__name__}:{exc}")
            try:
                am = unwrapped.action_manager
                sc["am_action"] = _record_finite(
                    am.action, f"step{i}.post_env_step.am_action", self.nonfinite
                )
            except Exception as exc:  # noqa: BLE001
                self.extra_errors.append(f"step{i}.post_env_step.am_action_unavailable:{type(exc).__name__}:{exc}")
            return res

        self._restores.append((
            "env.step",
            self._patch_attr(env, "step", _env_step, "env.step"),
        ))

        # raw physics hook: inside env.sim.step, ordered pre/post capture on EVERY substep before sensors/reset.
        unwrapped = runner.unwrapped if getattr(runner, "unwrapped", None) is not None else env.unwrapped
        self._unwrapped = unwrapped
        self.decimation = int(unwrapped.cfg.decimation)
        if self.decimation <= 0:
            raise RuntimeError(f"invalid env decimation={self.decimation}")
        sim = unwrapped.sim
        orig_sim_step = sim.step

        def _sim_step(*a, **kw):
            if not (self.active and self.in_env_step):
                return orig_sim_step(*a, **kw)
            i = int(self.current_step)
            data = sim.data
            pre: dict[str, Any] = {}
            pre["qpos_pre"] = _record_finite(
                data.qpos, f"step{i}.raw_physics.substep.pre.qpos_pre", self.nonfinite
            )
            pre["qvel_pre"] = _record_finite(
                data.qvel, f"step{i}.raw_physics.substep.pre.qvel_pre", self.nonfinite
            )
            pre["ctrl_pre"] = _record_finite(
                data.ctrl, f"step{i}.raw_physics.substep.pre.ctrl_pre", self.nonfinite
            )
            pre["qacc_warmstart_pre"] = _record_finite(
                data.qacc_warmstart, f"step{i}.raw_physics.substep.pre.qacc_warmstart_pre", self.nonfinite
            )
            for opt in ("qfrc_applied", "xfrc_applied"):
                key = f"{opt}_pre"
                try:
                    if not hasattr(data, opt):
                        pre[key] = None
                    else:
                        val = getattr(data, opt)
                        pre[key] = None if val is None else _record_finite(
                            val, f"step{i}.raw_physics.substep.pre.{key}", self.nonfinite
                        )
                except Exception as exc:  # noqa: BLE001
                    self.extra_errors.append(f"step{i}.raw_physics.substep.pre.{key}_error:{type(exc).__name__}:{exc}")
                    pre[key] = f"<error:{type(exc).__name__}>"
            rng_full = _capture_rng_full()
            pre["rng_pre"] = hash_rng_state()
            pre["rng_pre_full_sha256"] = _digest_rng_full(rng_full)
            res = orig_sim_step(*a, **kw)
            post: dict[str, Any] = {
                "qpos_post": _record_finite(
                    sim.data.qpos, f"step{i}.raw_physics.substep.post.qpos_post", self.nonfinite
                ),
                "qvel_post": _record_finite(
                    sim.data.qvel, f"step{i}.raw_physics.substep.post.qvel_post", self.nonfinite
                ),
            }
            sol = _capture_solver_counters(
                sim.data, self.nonfinite, f"step{i}.raw_physics.substep.post.solver"
            )
            if sol.get("ok") is not True:
                self.extra_errors.append(f"step{i}.raw_physics.substep.post.solver_invalid:{sol.get('errors')}")
            post["solver"] = sol
            sidx = len(self.raw_substeps)
            self.raw_substeps.append({"substep": sidx, "pre": pre, "post": post})
            sc = self._scr()
            sc["raw_substeps"] = list(self.raw_substeps)
            sc["decimation_expected"] = int(self.decimation)
            return res

        self._restores.append((
            "sim.step",
            self._patch_attr(sim, "step", _sim_step, "sim.step"),
        ))

        # env.reset_envs wrapper (exact reset IDs)
        orig_reset_envs = env.reset_envs

        def _reset_envs(env_ids, *a, **kw):
            sc = self._scr()
            sc["reset_ids"] = {"called": True, **(_format_reset_ids(env_ids) or {})}
            sc["reset_envs_called"] = True
            return orig_reset_envs(env_ids, *a, **kw)

        self._restores.append((
            "env.reset_envs",
            self._patch_attr(env, "reset_envs", _reset_envs, "env.reset_envs"),
        ))

        # buffer.add wrapper (post-reset state, stored row, done mask)
        buffer = runner.buffer
        orig_buffer_add = buffer.add

        def _buffer_add(tr, *a, **kw):
            res = orig_buffer_add(tr, *a, **kw)
            if not self.active:
                return res
            i = int(self.current_step)
            sc = self._scr()
            unwrapped_local = self._unwrapped
            sc["post_reset_qpos"] = _record_finite(
                unwrapped_local.sim.data.qpos, f"step{i}.post_env_step.post_reset_qpos", self.nonfinite
            )
            sc["post_reset_qvel"] = _record_finite(
                unwrapped_local.sim.data.qvel, f"step{i}.post_env_step.post_reset_qvel", self.nonfinite
            )
            sc["runner_obs_post"] = _record_finite(
                runner.obs, f"step{i}.post_env_step.runner_obs_post", self.nonfinite
            )
            done = tr.get("done") if isinstance(tr, dict) else None
            if done is not None:
                sc["done_mask"] = _record_finite(done, f"step{i}.post_env_step.done_mask", self.nonfinite)
                try:
                    sc["done_ids"] = _format_reset_ids(_as_torch_tensor(done).nonzero(as_tuple=False).squeeze(-1))
                except Exception:  # noqa: BLE001
                    sc["done_ids"] = {"count": None, "sha256": _digest_structured(done)}
            row = (int(buffer.ptr) - 1) % int(buffer.T)
            row_hashes = []
            for k in sorted(buffer.data):
                row_hashes.append((str(k), _digest_structured(buffer.data[k][row])))
            sc["stored_row"] = sha256_bytes(
                json.dumps({"ptr": int(buffer.ptr), "size": int(buffer.size), "row": int(row),
                            "keys": row_hashes}, sort_keys=True, separators=(",", ":")).encode()
            )
            sc["stored_ptr"] = int(buffer.ptr)
            sc["stored_size"] = int(buffer.size)
            sc["stored_row_index"] = int(row)
            return res

        self._restores.append((
            "buffer.add",
            self._patch_attr(buffer, "add", _buffer_add, "buffer.add"),
        ))

        # wm.in_norm.update wrapper (wm_in input for full replay + step-end normalizer/RNG boundary)
        orig_wm_update = runner.wm.in_norm.update

        def _wm_update(wm_in, *a, **kw):
            sc = self._scr()
            i = int(self.current_step)
            sc["wm_in_norm_input"] = _record_finite(
                wm_in, f"step{i}.post_env_step.wm_in_norm_input", self.nonfinite
            )
            sc["wm_in_update_calls"] = int(sc.get("wm_in_update_calls", 0)) + 1
            if self.capture_replay_inputs and 0 <= i < self.n_steps and torch.is_tensor(_as_torch_tensor(wm_in)):
                self.replay_records_partial.setdefault(i, {})["wm_in"] = _cpu_clone(wm_in)
            res = orig_wm_update(wm_in, *a, **kw)
            sc["pol_norm_state_end"] = hash_module(runner.pol_norm)["state"]
            sc["wm_in_norm_state_end"] = hash_module(runner.wm.in_norm)["state"]
            sc["rng_end_of_step"] = hash_rng_state()
            # End of this collect step: next pre-step observation belongs to step i+1.
            self.current_step = i + 1
            self.post_env_active = False
            self.in_env_step = False
            return res

        self._restores.append((
            "wm.in_norm.update",
            self._patch_attr(runner.wm.in_norm, "update", _wm_update, "wm.in_norm.update"),
        ))

    def verify_bindings(self) -> dict[str, Any]:
        results: dict[str, bool] = {}
        errors: list[str] = []
        for label, obj, name, old, had_dict, is_module in self._binding_checks:
            try:
                cur = getattr(obj, name)
                if is_module:
                    ok = cur is old
                elif had_dict:
                    ok = bool(cur is old or cur == old)
                else:
                    d = getattr(obj, "__dict__", {})
                    ok = bool(name not in d and (cur == old or cur is old))
            except Exception as exc:  # noqa: BLE001
                ok = False
                errors.append(f"binding_check_error:{label}:{type(exc).__name__}:{exc}")
            results[label] = bool(ok)
            if not ok:
                errors.append(f"binding_not_restored:{label}")
        return {"ok": bool(not errors and all(results.values())), "checks": results, "errors": errors}

    def remove(self) -> None:
        self.active = False
        errors: list[str] = []
        if self._pol_handle is not None:
            try:
                self._pol_handle.remove()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"pol_norm_hook_remove_failed:{type(exc).__name__}:{exc}")
            try:
                hooks = getattr(self.runner.pol_norm, "_forward_hooks", {})
                hid = getattr(self._pol_handle, "id", None)
                if isinstance(hooks, dict) and hid in hooks:
                    errors.append(f"pol_norm_hook_still_present:{hid}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"pol_norm_hook_verify_failed:{type(exc).__name__}:{exc}")
            self._pol_handle = None
        for label, restore in reversed(self._restores):
            try:
                restore()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"restore_failed:{label}:{type(exc).__name__}:{exc}")
        self._restores = []
        vb = self.verify_bindings()
        self.verify_result = vb
        errors.extend(vb.get("errors", []))
        self.restore_errors = errors
        if errors:
            raise RuntimeError("wrapper restoration failed: " + "; ".join(errors))

    def finalize(self, n_steps_observed: int) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        for i in range(self.n_steps):
            sc = self.scratch.get(i, {})
            pre: dict[str, Any] = {}
            pre_src = {
                "runner_obs": sc.get("runner_obs"),
                "obs_in": sc.get("obs_in"),
                "depth_noised_raw": sc.get("pre_noised_raw"),
                "depth_noised_q": sc.get("pre_noised_q"),
                "depth_clean_raw": sc.get("pre_clean_raw"),
                "depth_clean_q": sc.get("pre_clean_q"),
                "depth_delay": sc.get("pre_delay"),
                "pol_norm_input": sc.get("pol_norm_input"),
                "norm_obs": sc.get("norm_obs"),
                "ac_inference_out": sc.get("ac_inference_out"),
                "pre_noise_rng": sc.get("pre_noise_rng"),
                "action_a_in": sc.get("action_a_in"),
                "post_action_rng": sc.get("post_action_rng"),
                "qpos_pre": sc.get("qpos_pre"),
                "qvel_pre": sc.get("qvel_pre"),
                "ctrl_pre": sc.get("ctrl_pre"),
            }
            for k, v in pre_src.items():
                if v is not None:
                    pre[k] = v
            if "reader_state_pre" in sc:
                pre["reader_state_pre"] = sc["reader_state_pre"]
            if sc.get("ac_input") is not None:
                pre["ac_input"] = sc["ac_input"]
            if sc.get("pol_norm_forward_input") is not None:
                pre["pol_norm_forward_input"] = sc["pol_norm_forward_input"]
            order = sc.get("call_order") or []
            try:
                iu, inf, iac = order.index("pol_update"), order.index("pol_forward"), order.index("ac_inference")
                if not (iu < inf < iac):
                    self.order_errors.append(f"step{i}:call_order={order}")
            except ValueError:
                if sc:
                    self.order_errors.append(f"step{i}:incomplete_call_order={order}")
            if sc.get("pol_update_calls", 0) != 1:
                self.order_errors.append(f"step{i}:pol_update_calls={sc.get('pol_update_calls')}")
            if sc.get("pol_forward_calls", 0) != 1:
                self.order_errors.append(f"step{i}:pol_forward_calls={sc.get('pol_forward_calls')}")
            if sc.get("ac_inference_calls", 0) != 1:
                self.order_errors.append(f"step{i}:ac_inference_calls={sc.get('ac_inference_calls')}")

            subs = sc.get("raw_substeps") or []
            dec = sc.get("decimation_expected", self.decimation)
            raw: dict[str, Any] = {
                "decimation_expected": int(dec) if isinstance(dec, int) else None,
                "substep_count": int(len(subs)),
                "substeps": subs,
            }
            if not isinstance(dec, int) or len(subs) != int(dec):
                self.substep_count_errors.append(f"step{i}:substeps={len(subs)}!=decimation={dec}")
            post: dict[str, Any] = {}
            post_src = {
                "obs1": sc.get("obs1"),
                "rew": sc.get("rew"),
                "dones": sc.get("dones"),
                "am_action": sc.get("am_action"),
                "raw_s1": sc.get("raw_s1"),
                "depth1_noised_raw": sc.get("post_noised_raw"),
                "depth1_noised_q": sc.get("post_noised_q"),
                "depth1_clean_raw": sc.get("post_clean_raw"),
                "depth1_clean_q": sc.get("post_clean_q"),
                "done_mask": sc.get("done_mask"),
                "done_ids": sc.get("done_ids"),
                "reset_ids": sc.get("reset_ids", {"called": False, "count": 0, "sha256": None}),
                "post_reset_qpos": sc.get("post_reset_qpos"),
                "post_reset_qvel": sc.get("post_reset_qvel"),
                "runner_obs_post": sc.get("runner_obs_post"),
                "stored_row": sc.get("stored_row"),
                "pol_norm_state_end": sc.get("pol_norm_state_end"),
                "wm_in_norm_state_end": sc.get("wm_in_norm_state_end"),
                "rng_end_of_step": sc.get("rng_end_of_step"),
                "wm_in_norm_input": sc.get("wm_in_norm_input"),
            }
            for k, v in post_src.items():
                if v is not None:
                    post[k] = v
            for k in ("stored_ptr", "stored_size", "stored_row_index"):
                if k in sc:
                    post[k] = sc[k]
            if sc.get("wm_in_update_calls", 0) != 1:
                self.order_errors.append(f"step{i}:wm_in_update_calls={sc.get('wm_in_update_calls')}")
            steps.append({"step": i, "pre_step": pre, "raw_physics": raw, "post_env_step": post})
        trace = {
            "n_steps": int(self.n_steps),
            "expected_steps": int(PARITY_TRACE_STEPS),
            "observed_collect_steps": int(n_steps_observed),
            "step_order": list(range(len(steps))),
            "phase_order": list(PARITY_PHASE_ORDER),
            "required_fields": {
                "pre_step": list(PARITY_REQUIRED_PRE_FIELDS),
                "raw_physics": list(PARITY_REQUIRED_RAW_PHYSICS_FIELDS),
                "raw_physics_substep_pre": list(PARITY_REQUIRED_SUBSTEP_PRE_FIELDS),
                "raw_physics_substep_post": list(PARITY_REQUIRED_SUBSTEP_POST_FIELDS),
                "post_env_step": list(PARITY_REQUIRED_POST_FIELDS),
            },
            "steps": steps,
        }
        v = _validate_trace_structure(trace, expected_steps=self.n_steps)
        trace["validation"] = v
        return trace

    def replay_records(self) -> list[dict[str, Any]]:
        out = []
        for i in range(self.n_steps):
            rec = dict(self.replay_records_partial.get(i) or {})
            rec["step"] = i
            out.append(rec)
        return out

def _build_canonical_timing_inputs(runner, raw_sampling: dict[str, Any]) -> dict[str, Any]:
    """Build matched steady-state WM timing inputs from the verified restored control snapshot ``w`` + ``xi_n``."""
    w = raw_sampling["w"]
    xi_n = runner.mdp.normalize_xi(runner.xi_of(w["env"], w["xi_dyn"][:, 0]))
    return {
        "s": w["s"].detach(), "a": w["a"].detach(), "a_prev": w["a_prev"].detach(), "xi_n": xi_n.detach(),
        "s1": w["s1"].detach(), "contact": w["contact"].detach(), "mask": w["mask"].detach(),
        "depth0": raw_sampling["d0"].detach(), "depth1": raw_sampling["d1"].detach(),
        "recon_in": raw_sampling["ri"].detach(), "recon_tgt": raw_sampling["rt"].detach(),
    }


def _steady_timing_batch_digest(x: dict[str, Any]) -> str:
    return _digest_structured({str(k): v for k, v in sorted(x.items())})


# ---------------------------------------------------------------------------
# Child 1: pre-update parity probe (runs under the real Phase 3B hook / 1024-env profile)
# ---------------------------------------------------------------------------
def _measure_steady_wm_step(
    runner, x: dict, *, build_aux_target: bool = False, n_warmup: int = 3, n_steps: int = 10
) -> dict[str, Any]:
    """Synchronized steady-state eager WM step time (CUDA events OUTSIDE any capture).

    R2 P1 #8: production-matched path. For ``build_aux_target=True`` (aux=1.0) each timed step includes
    the production ``aux_height_tgt`` construction (``unflatten_state`` + ``mdp.tracker_scan(mdp.scan(...))``
    + the ``torch.isfinite(h_tgt).all().item()`` sync, mirroring runner.py:1044-1053) and the incremental
    production hook check ``_check_wm_update_full_finite``; aux=0.0 does NOT build ``h_tgt``.
    """
    import torch
    from instinct_mj.rl.supermimic.mdp import unflatten_state

    xs = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in x.items() if k != "aux_height_tgt"}
    s1 = xs["s1"]
    B, k_dim = int(s1.shape[0]), int(s1.shape[1])
    Bz = min(int(runner.cfg["latent_windows"]), B)
    Br = min(int(runner.cfg["latent_recon_images"]), Bz * k_dim)
    hook_mod = sys.modules.get("phase3b_depth_hook")

    def _step():
        x_step = dict(xs)
        if build_aux_target:
            with torch.no_grad():
                flat = s1[:Bz].flatten(0, 1)[:Br].float()
                bp1, bR1, *_ = unflatten_state(flat)
                h_tgt = runner.mdp.tracker_scan(runner.mdp.scan(bp1, bR1)).detach()
                if h_tgt.shape != (Br, 63) or h_tgt.dtype != torch.float32 or h_tgt.device != flat.device:
                    raise RuntimeError(f"invalid auxiliary scan layout in timing step: {tuple(h_tgt.shape)} {h_tgt.dtype} {h_tgt.device}")
                if not torch.isfinite(h_tgt).all().item():
                    raise FloatingPointError("nonfinite auxiliary scan target in timing step")
                x_step["aux_height_tgt"] = h_tgt
        out = runner._wm_step_body(x_step, rollout_fn=runner._wm_rollout_eager, err_fn=runner._wm_err_eager, graph=False)
        if hook_mod is not None and hasattr(hook_mod, "_check_wm_update_full_finite"):
            mapped = {"wm": out["loss"], "wm8": out["e_last"].mean(), "bce": out["bce"]}
            if "latent" in out:
                mapped.update({"latent": out["latent"], "latent_k": out["latent_k"], "recon": out["recon"]})
            if "aux_height" in out:
                mapped["aux_height"] = out["aux_height"]
            if "term_bce" in out:
                mapped.update({k: out[k] for k in ("term_bce", "term_pos", "term_pred") if k in out})
            hook_mod._check_wm_update_full_finite(runner, mapped)
        return out

    for _ in range(int(n_warmup)):
        _step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(int(n_steps)):
            _step()
        ev1.record()
        torch.cuda.synchronize()
        total_ms = float(ev0.elapsed_time(ev1))
        method = "cuda_events_outside_capture"
    else:
        t0 = time.perf_counter()
        for _ in range(int(n_steps)):
            _step()
        total_ms = (time.perf_counter() - t0) * 1000.0
        method = "perf_counter_cpu"
    return {
        "n_warmup": int(n_warmup),
        "n_timed": int(n_steps),
        "total_ms": total_ms,
        "mean_step_ms": total_ms / max(1, int(n_steps)),
        "mean_step_s": total_ms / (1000.0 * max(1, int(n_steps))),
        "synchronized": True,
        "method": method,
        "build_aux_target": bool(build_aux_target),
        "aux_target_in_timed_step": bool(build_aux_target),
        "hook_checks_in_timed_step": bool(hook_mod is not None and hasattr(hook_mod, "_check_wm_update_full_finite")),
    }


def child_parity(args) -> int:
    import copy as _copy
    import torch

    seed = int(args.seed)
    aux = float(args.aux_weight)
    role = str(getattr(args, "parity_role", "") or ("control_rep1" if aux == 0.0 else "treatment"))
    suffix = str(getattr(args, "snapshot_suffix", "") or (
        "" if role == "control_rep1" else ("_rep2" if role == "control_rep2" else "")
    ))
    out_dir = Path(args.out).parent
    profile = os.environ.get("P3B_HOOK_PROFILE", "smoke")
    run_id = os.environ.get("P3B_SMOKE_PARENT_RUN_ID", "")
    pid = os.getpid()
    out: dict[str, Any] = {
        "mode": "parity", "seed": seed, "aux_height_weight": aux, "pid": pid,
        "parity_role": role, "hook_profile": profile, "parent_run_id": run_id,
        "orca_run_id": ORCA_RUN_ID, "snapshot_manifest": None, "canonical_snapshot_manifest": None,
    }
    env, vec, runner, agent = build_env_and_runner(
        seed=seed, aux_weight=aux, num_envs=int(args.num_envs), cuda_graph_wm=True,
        compile=True, compile_policy=True, wm_only_iters=500, max_iterations=15, log_dir=None,
    )
    out["pre_setup_rng"] = hash_rng_state()
    runner.setup_training()
    out["post_setup_rng"] = hash_rng_state()
    setup_mods = {
        "ac": runner.ac, "depth_enc": runner.depth_enc, "wm": runner.wm,
        "latent_dec": runner.latent_dec, "critic": runner.critic,
        "pol_norm": runner.pol_norm, "wm_in_norm": runner.wm.in_norm,
    }
    post_setup: dict[str, Any] = {}
    post_setup_finite: dict[str, bool] = {}
    for mk, mod_obj in setup_mods.items():
        h_m, fin_m = _hash_module_with_finite(mod_obj)
        post_setup[mk] = h_m
        post_setup_finite[mk] = bool(fin_m)
    if getattr(runner, "height_head", None) is not None:
        h_h, fin_h = _hash_module_with_finite(runner.height_head)
        post_setup["height_head"] = h_h
        post_setup_finite["height_head"] = bool(fin_h)
    else:
        post_setup["height_head"] = None
    post_setup["actor_first_in_features"] = int(
        [m for m in runner.ac.actor.modules() if isinstance(m, torch.nn.Linear)][0].in_features
    )
    out["post_setup"] = post_setup
    out["post_setup_finite"] = post_setup_finite
    out["post_setup_all_finite"] = bool(all(post_setup_finite.values()))
    head_spec = _module_spec(runner.height_head) if getattr(runner, "height_head", None) is not None else None
    out["height_head_spec"] = head_spec
    cfg = runner.cfg
    act_noise = getattr(runner, "action_noise_std", None)
    try:
        act_noise_val: Any = float(act_noise.item()) if torch.is_tensor(act_noise) and act_noise.numel() == 1 else (
            float(act_noise) if isinstance(act_noise, (int, float)) else _digest_structured(act_noise)
        )
    except Exception:  # noqa: BLE001
        act_noise_val = _digest_structured(act_noise)
    out["effective_settings"] = {
        "seed": int(seed), "aux_height_weight": float(aux),
        "height_head_present": bool(getattr(runner, "height_head", None) is not None),
        "num_envs": int(runner.N), "warmup_steps": int(cfg.get("warmup_steps", 0)),
        "wm_batch": int(cfg.get("wm_batch", 0)), "wm_batches": int(cfg.get("wm_batches", 0)),
        "pi_batch": int(cfg.get("pi_batch", 0)), "wm_window": int(cfg.get("wm_window", 0)),
        "latent_windows": int(cfg.get("latent_windows", 0)),
        "latent_recon_images": int(cfg.get("latent_recon_images", 0)),
        "buffer_steps": int(cfg.get("buffer_steps", 0)),
        "cuda_graph_wm": bool(cfg.get("cuda_graph_wm", False)),
        "cuda_graph_policy": bool(cfg.get("cuda_graph_policy", False)),
        "compile": bool(cfg.get("compile", False)), "compile_policy": bool(cfg.get("compile_policy", False)),
        "norm_after_collect": bool(cfg.get("norm_after_collect", False)),
        "has_depth": bool(getattr(runner, "has_depth", False)),
        "depth_spec": _snapshot_depth_spec_dict(getattr(runner, "depth_spec", None)),
        "buffer_depth_spec": _snapshot_depth_spec_dict(getattr(runner.buffer, "depth_spec", None)),
        "action_noise_std": act_noise_val,
    }
    initial_pol_norm_state = _snapshot_state_dict(runner.pol_norm)
    initial_wm_in_norm_state = _snapshot_state_dict(runner.wm.in_norm)
    initial_rng_full = _capture_rng_full()
    data = env.sim.data
    f, phase, origin = runner.motion.current_frame()
    clip = runner.motion.clip_id[f]
    mb = env.scene["motion_reference"].motion_buffers
    buf_m = next(iter(mb.values()))
    assigned = buf_m.env_ids_to_assigned_ids(torch.arange(int(runner.N), device=env.device))
    post_reset_tensors = {
        "qpos": data.qpos, "qvel": data.qvel,
        "episode_length_buf": env.episode_length_buf, "f": f, "phase": phase,
        "origin": origin, "clip_id": clip,
        "assigned_motion_selection": buf_m.assigned_env_motion_selection[assigned],
    }
    post_reset_finite: dict[str, bool] = {}
    for pk, pv in post_reset_tensors.items():
        t_p = _as_torch_tensor(pv)
        post_reset_finite[pk] = bool(_finite_structured(t_p) is not False)
    out["post_reset"] = {
        "qpos_sha256": _tensor_hash(data.qpos),
        "qvel_sha256": _tensor_hash(data.qvel),
        "qpos_shape": list(data.qpos.shape),
        "qvel_shape": list(data.qvel.shape),
        "episode_length_buf": _tensor_hash(env.episode_length_buf),
        "f": _tensor_hash(f),
        "phase": _tensor_hash(phase),
        "origin": _tensor_hash(origin),
        "clip_id": _tensor_hash(clip),
        "assigned_motion_selection": _tensor_hash(buf_m.assigned_env_motion_selection[assigned]),
    }
    out["post_reset_finite"] = post_reset_finite
    out["post_reset_all_finite"] = bool(all(post_reset_finite.values()))
    # Instrument height_head.forward across collect/sampling/replay (0 calls required), removed before steady timing.
    head_calls = {"collect": 0, "sampling": 0, "replay": 0, "isolated_probe": 0}
    head_phase = {"name": "collect"}
    head_handle = None
    if getattr(runner, "height_head", None) is not None:
        head_handle = runner.height_head.register_forward_pre_hook(
            lambda _m, _i: head_calls.__setitem__(head_phase["name"], int(head_calls.get(head_phase["name"], 0)) + 1)
        )
    # Single native collect(warmup_steps) traced in-process; wrappers removed before any sampling/timing.
    n_steps = int(cfg["warmup_steps"])
    tracer = _CollectTraceRecorder(
        runner, runner.env, n_steps=n_steps, seed=seed, role=role,
        capture_replay_inputs=(role == "control_rep1"),
    )
    stats = _new_collect_stats()
    head_phase["name"] = "collect"
    try:
        tracer.install()
        runner.collect(n_steps, stats)
    finally:
        tracer.remove()
    post_remove_bindings = tracer.verify_bindings()
    if not post_remove_bindings.get("ok"):
        raise RuntimeError(f"wrapper binding restoration failed before sampling: {post_remove_bindings.get('errors')}")
    trace = tracer.finalize(n_steps)
    out["native_trace"] = trace
    trace_validation = trace.get("validation") or {}
    out["trace_validation"] = trace_validation
    out["wrapper_restoration"] = post_remove_bindings
    out["wrapper_restoration_verified"] = bool(post_remove_bindings.get("ok") is True)
    out["nonfinite_states"] = list(tracer.nonfinite)
    out["trace_order_errors"] = list(tracer.order_errors)
    out["trace_extra_errors"] = list(tracer.depth_errors) + list(tracer.extra_errors)
    out["trace_substep_count_errors"] = list(tracer.substep_count_errors)
    step0_pre = (trace.get("steps") or [{}])[0].get("pre_step", {}) if trace.get("steps") else {}
    t0_pre = {k: step0_pre.get(k) for k in PARITY_T0_PRE_FIELDS}
    t0_pre["post_step0_action_rng"] = step0_pre.get("post_action_rng")
    t0_pre["missing_fields"] = [k for k in PARITY_T0_PRE_FIELDS if t0_pre.get(k) is None]
    t0_pre["ok"] = bool(not t0_pre["missing_fields"])
    out["t0_pre_step"] = t0_pre
    # Preserve native warmup/norm/RNG reports BEFORE snapshot/sampling restore.
    out["post_warmup_rng"] = hash_rng_state()
    out["post_warmup_norm_state"] = {
        "wm_in_norm_state": hash_module(runner.wm.in_norm)["state"],
        "pol_norm_state": hash_module(runner.pol_norm)["state"],
    }
    b = runner.buffer
    n = min(int(b.size), int(runner.cfg["warmup_steps"]))
    rows = b._row(torch.arange(n, device=b.device))
    env_major = lambda key: _tensor_hash(b.data[key][rows].permute(1, 0, *range(2, b.data[key].dim())).contiguous())
    warm_keys = ["s", "s1", "a", "a_prev", "ep_step", "done", "f", "f1", "origin", "origin1"]
    if runner.has_depth:
        warm_keys += ["depth_frame", "depth1_frame", "depth_delay", "depth_clean", "depth1_clean"]
    out["warmup"] = {
        "steps": n,
        "size": int(b.size),
        "collect_stats_keys": sorted(stats.keys()),
        "tensor_sha256_env_major": {k: env_major(k) for k in warm_keys if k in b.data},
        "last_action": _tensor_hash(b.data["a"][rows[-1]]),
    }
    # Passive pre-bins resets exact bytes SHA-256 (must exist).
    passive_dir = Path(os.environ.get("P1B_PASSIVE_DIR", str(out_dir / f"parity_s{seed}_aux{aux:.1f}_passive")))
    pre_bins_path = passive_dir / "pre_bins_resets.json"
    if pre_bins_path.is_file():
        out["passive_pre_bins_resets_sha256"] = sha256_file(pre_bins_path)
        out["passive_pre_bins_resets_bytes"] = int(pre_bins_path.stat().st_size)
    else:
        out["passive_pre_bins_resets_sha256"] = None
        out["passive_pre_bins_resets_bytes"] = None
    # Save full 0..63 identical-input replay pack for the canonical primary control only
    # (aux1/aux0_rep2 replay the same producer inputs; only one pack per seed is kept and it is
    # deleted by run_all after the seed's replay verification completes).
    replay_pack_info = None
    replay_records = tracer.replay_records() if role == "control_rep1" else []
    if role == "control_rep1":
        try:
            if len(replay_records) != PARITY_TRACE_STEPS:
                raise ValueError(f"replay records incomplete: {len(replay_records)}")
            for rr in replay_records:
                for req in ("obs_in", "wm_in", "pre_noise_rng_full", "action_a_in"):
                    if req not in rr:
                        raise ValueError(f"replay record step {rr.get('step')} missing {req}")
            replay_pack_info = save_replay_pack(
                out_dir, seed=seed, run_id=run_id, profile=profile, producer_pid=pid, role=role,
                suffix=suffix, records=replay_records,
                initial_pol_norm_state=initial_pol_norm_state,
                initial_wm_in_norm_state=initial_wm_in_norm_state,
                initial_rng=initial_rng_full,
            )
            out["replay_pack_manifest"] = replay_pack_info["manifest"]
        except Exception as exc:  # noqa: BLE001
            out["replay_pack_error"] = f"{type(exc).__name__}: {exc}"
    else:
        out["replay_records_captured"] = 0
    # Save clean pre-sample snapshot immediately before native sampling in aux=0.0.
    snapshot_info = None
    if aux == 0.0:
        try:
            snapshot_info = save_pre_sample_snapshot(
                runner.buffer, out_dir, seed=seed, run_id=run_id, profile=profile,
                producer_pid=pid, suffix=suffix, role=role,
            )
            out["snapshot_manifest"] = snapshot_info["manifest"]
        except Exception as exc:  # noqa: BLE001
            out["snapshot_error"] = f"{type(exc).__name__}: {exc}"
    # Producer expected replay trace (all 64 steps) for shared-runner replay verification against native trace.
    if role == "control_rep1":
        try:
            if replay_pack_info is None:
                raise RuntimeError("replay pack unavailable; cannot build replay expected")
            expected = build_replay_expected_from_trace(
                trace, seed=seed, run_id=run_id, profile=profile, producer_pid=pid,
                initial_pol_norm_state=initial_pol_norm_state,
                initial_wm_in_norm_state=initial_wm_in_norm_state,
                initial_rng=initial_rng_full,
                replay_pack_sha256=replay_pack_info["manifest"]["pack_sha256"],
            )
            exp_path = write_replay_expected(out_dir, seed, expected)
            out["replay_expected_manifest"] = {
                "path": str(exp_path), "manifest_sha256": expected.get("manifest_sha256"),
                "replay_pack_sha256": expected.get("replay_pack_sha256"),
                "errors": expected.get("errors", []),
            }
        except Exception as exc:  # noqa: BLE001
            out["replay_expected_error"] = f"{type(exc).__name__}: {exc}"
    # Native sampling (preserved untouched before any isolated restore/probe).
    head_phase["name"] = "sampling"
    raw_sampling = None
    native_sampling: dict[str, Any]
    try:
        native_sampling, raw_sampling = _perform_sampling_suite(runner.buffer, cfg, return_raw=True)
    except Exception as exc:  # noqa: BLE001
        native_sampling = {"ok": False, "errors": [f"native_sampling_exception:{type(exc).__name__}: {exc}"]}
    out["native_sampling"] = native_sampling
    out["before_sampling_rng"] = native_sampling.get("before_sampling_rng")
    out["after_sampling_rng"] = native_sampling.get("after_sampling_rng")
    out["eligibility"] = native_sampling.get("eligibility")
    out["sample"] = native_sampling.get("sample")
    out["sample_fields"] = native_sampling.get("sample_field_names")
    out["depth_stacks"] = native_sampling.get("depth_stacks")
    out["sample_positions"] = native_sampling.get("sample_positions")
    if not native_sampling.get("ok") or raw_sampling is None:
        out["ok"] = False
        atomic_json(Path(args.out), out)
        return 1
    w = raw_sampling["w"]
    d0, d1, ri, rt = raw_sampling["d0"], raw_sampling["d1"], raw_sampling["ri"], raw_sampling["rt"]
    canon_pt = out_dir / f"parity_s{seed}_ctrl_pre_sample.pt"
    canon_manifest_path = out_dir / f"parity_s{seed}_ctrl_pre_sample.manifest.json"
    canon_native_path = out_dir / f"parity_s{seed}_ctrl_native_sample.json"
    # Producer native-sampling record for the canonical aux0_rep1 control.
    if role == "control_rep1" or (aux == 0.0 and suffix == ""):
        snap_manifest = snapshot_info["manifest"] if snapshot_info else None
        producer_record = {
            "schema_version": "phase3b_parity_native_sample_v1",
            "seed": int(seed), "run_id": run_id, "profile": profile, "orca_run_id": ORCA_RUN_ID,
            "producer_pid": int(pid), "role": role,
            "snapshot_sha256": (snap_manifest or {}).get("snapshot_sha256"),
            "snapshot_manifest_sha256": (snap_manifest or {}).get("manifest_sha256"),
            "native_sampling": native_sampling,
        }
        try:
            atomic_json(canon_native_path, producer_record)
            out["producer_native_record"] = {"path": str(canon_native_path), "snapshot_sha256": producer_record["snapshot_sha256"]}
        except Exception as exc:  # noqa: BLE001
            out["producer_native_record_error"] = f"{type(exc).__name__}: {exc}"
    elif aux == 0.0 and suffix:
        snap_manifest = snapshot_info["manifest"] if snapshot_info else None
        own_native_path = out_dir / f"parity_s{seed}_ctrl{suffix}_native_sample.json"
        try:
            atomic_json(own_native_path, {
                "schema_version": "phase3b_parity_native_sample_v1",
                "seed": int(seed), "run_id": run_id, "profile": profile, "orca_run_id": ORCA_RUN_ID,
                "producer_pid": int(pid), "role": role,
                "snapshot_sha256": (snap_manifest or {}).get("snapshot_sha256"),
                "snapshot_manifest_sha256": (snap_manifest or {}).get("manifest_sha256"),
                "native_sampling": native_sampling,
            })
        except Exception:  # noqa: BLE001
            pass
    # Controlled sampling isolation: load the exact aux0 snapshot into an independent copy, restore RNG,
    # verify digests BEFORE drawing, run the actual sampler/window_depths/flatten, compare 100% bitwise.
    isolation: dict[str, Any] = {"ok": False, "errors": []}
    canonical_probe_raw = None
    head_phase["name"] = "isolated_probe"
    native_rng_full_before_probe = _capture_rng_full()
    native_rng_hash_before_probe = hash_rng_state()
    try:
        live_buf_digest_before = _live_buffer_digest(runner.buffer)
    except Exception as exc:  # noqa: BLE001
        live_buf_digest_before = f"error:{type(exc).__name__}: {exc}"
    try:
        exp_pid_env = os.environ.get("P3B_PARITY_EXPECT_CANONICAL_PID")
        exp_canon_pid = int(exp_pid_env) if exp_pid_env else None
        if role == "control_rep1" and snapshot_info is None:
            raise RuntimeError("primary control snapshot was not saved")
        payload, manifest = load_pre_sample_snapshot(
            canon_pt, canon_manifest_path, expected_run_id=run_id, expected_seed=seed,
            expected_profile=profile, expected_producer_pid=exp_canon_pid,
            expected_snapshot_sha256=(snapshot_info["manifest"]["snapshot_sha256"] if role == "control_rep1" and snapshot_info else None),
        )
        out["canonical_snapshot_manifest"] = manifest
        if aux != 0.0:
            out["snapshot_manifest"] = manifest
        if role == "control_rep1" and int(manifest.get("producer_pid", -1)) != int(pid):
            raise ValueError("canonical snapshot producer_pid mismatch for control_rep1")
        # Producer's original native draw: in-memory for control_rep1 (and verified against record), else record file.
        producer_sampling = None
        producer_source = None
        if canon_native_path.is_file():
            prec = load_json(canon_native_path)
            if (int(prec.get("seed", -1)) != seed or prec.get("run_id") != run_id
                    or prec.get("profile") != profile or prec.get("orca_run_id") != ORCA_RUN_ID):
                raise ValueError("producer native record binding mismatch")
            if int(prec.get("producer_pid", -1)) != int(manifest.get("producer_pid", -1)):
                raise ValueError("producer native record pid != snapshot producer_pid")
            if prec.get("snapshot_sha256") != manifest.get("snapshot_sha256"):
                raise ValueError("producer native record snapshot_sha256 mismatch")
            producer_sampling = prec.get("native_sampling")
            producer_source = str(canon_native_path)
            if role == "control_rep1":
                cmp_own = compare_sampling_results(producer_sampling, native_sampling)
                if not cmp_own["equal"]:
                    raise ValueError(f"producer native record != in-memory native draw: {cmp_own['mismatch_fields']}")
        elif role == "control_rep1":
            producer_sampling = native_sampling
            producer_source = "in_memory_native"
        else:
            raise ValueError("canonical producer native sample record missing")
        manifest_window_keys = list(manifest.get("window_keys") or [])
        window_keys_match_manifest = bool(
            manifest_window_keys
            and list(payload["buffer"].get("window_keys") or []) == manifest_window_keys
            and [str(k) for k in getattr(runner.buffer, "window_keys", ())] == manifest_window_keys
        )
        if not window_keys_match_manifest:
            raise ValueError(
                f"window_keys mismatch vs saved manifest: manifest={manifest_window_keys} "
                f"template={list(getattr(runner.buffer, 'window_keys', ()))}"
            )
        depth_metadata_ok = bool(
            isinstance(manifest.get("depth_spec"), dict)
            and _is_hex64(manifest.get("depth_offsets_sha256"))
            and payload["buffer"].get("depth_offsets") is not None
        )
        if not depth_metadata_ok:
            raise ValueError("absent depth metadata refused before sampling")
        clone, restore_info = _new_buffer_copy_from_snapshot(runner.buffer, payload)
        buffer_digest_ok = bool(
            restore_info["buffer_digest"] == manifest["buffer_digest"] == payload["buffer"]["buffer_digest"]
        )
        if not buffer_digest_ok:
            raise ValueError("restored independent buffer digest mismatch")
        rng_digest_ok = bool(_restore_snapshot_rng_and_verify(payload, manifest))
        probe, probe_raw = _perform_sampling_suite(clone, cfg, return_raw=True)
        canonical_probe_raw = probe_raw
        expected_sample_keys = list(probe.get("expected_sample_keys") or [])
        exact_sample_keys_ok = bool(
            "weight" in expected_sample_keys
            and set(manifest_window_keys) <= set(expected_sample_keys)
            and list(probe.get("window_keys") or []) == sorted(manifest_window_keys)
        )
        cmp_probe = compare_sampling_results(probe, producer_sampling)
        native_vs_producer = compare_sampling_results(native_sampling, producer_sampling)
        own_self = None
        if aux == 0.0 and snapshot_info is not None and Path(snapshot_info["pt_path"]) != canon_pt:
            own_payload, own_manifest = load_pre_sample_snapshot(
                Path(snapshot_info["pt_path"]), Path(snapshot_info["manifest_path"]),
                expected_run_id=run_id, expected_seed=seed, expected_profile=profile,
                expected_producer_pid=pid,
                expected_snapshot_sha256=snapshot_info["manifest"]["snapshot_sha256"],
            )
            own_clone, own_restore = _new_buffer_copy_from_snapshot(runner.buffer, own_payload)
            own_rng_ok = bool(_restore_snapshot_rng_and_verify(own_payload, own_manifest))
            own_probe = _perform_sampling_suite(own_clone, cfg)
            own_cmp = compare_sampling_results(own_probe, native_sampling)
            own_self = {
                "ok": bool(own_restore["buffer_digest_match"] and own_rng_ok
                           and own_probe.get("ok") and own_cmp["equal"]),
                "restored_buffer_digest_match": bool(own_restore["buffer_digest_match"]),
                "restored_rng_digest_match": bool(own_rng_ok),
                "probe_matches_own_native": bool(own_cmp["equal"]),
                "mismatch_fields": own_cmp["mismatch_fields"],
            }
        isolation = {
            "ok": bool(
                buffer_digest_ok and rng_digest_ok and window_keys_match_manifest and depth_metadata_ok
                and exact_sample_keys_ok and probe.get("ok") is True and cmp_probe["equal"]
                and (own_self is None or own_self["ok"])
            ),
            "errors": [],
            "canonical_snapshot_path": str(canon_pt),
            "manifest": manifest,
            "window_keys": manifest_window_keys,
            "expected_sample_keys": expected_sample_keys,
            "window_keys_match_manifest": bool(window_keys_match_manifest),
            "depth_metadata_ok": bool(depth_metadata_ok),
            "exact_sample_keys_ok": bool(exact_sample_keys_ok),
            "restored_buffer_digest_match": bool(buffer_digest_ok),
            "restored_rng_digest_match": bool(rng_digest_ok),
            "probe_ok": bool(probe.get("ok")),
            "probe_errors": probe.get("errors", []),
            "probe_matches_producer_native": bool(cmp_probe["equal"]),
            "probe_mismatch_fields": cmp_probe["mismatch_fields"],
            "producer_native_source": producer_source,
            "producer_native_pid": manifest.get("producer_pid"),
            "native_matches_producer_native": bool(native_vs_producer["equal"]),
            "native_vs_producer_mismatch_fields": native_vs_producer["mismatch_fields"],
            "own_snapshot_self_probe": own_self,
            "probe_result": probe,
            "clone_row_mapping": restore_info.get("row_mapping"),
            "canonical_probe_raw_available": bool(probe_raw is not None),
        }
        if not isolation["ok"]:
            isolation["errors"].append(
                f"probe_matches_producer_native={cmp_probe['equal']} mismatches={cmp_probe['mismatch_fields']} "
                f"buffer_digest_ok={buffer_digest_ok} rng_digest_ok={rng_digest_ok} probe_ok={probe.get('ok')} "
                f"keys_ok={exact_sample_keys_ok} window_keys_ok={window_keys_match_manifest}"
            )
    except Exception as exc:  # noqa: BLE001
        isolation = {
            "ok": False, "errors": [f"{type(exc).__name__}: {exc}"],
            "probe_matches_producer_native": False,
            "restored_buffer_digest_match": False, "restored_rng_digest_match": False,
        }
    finally:
        _restore_rng_full(native_rng_full_before_probe)
        native_rng_restored = bool(hash_rng_state() == native_rng_hash_before_probe)
        try:
            live_buf_unchanged = bool(_live_buffer_digest(runner.buffer) == live_buf_digest_before)
        except Exception:  # noqa: BLE001
            live_buf_unchanged = False
        isolation["native_rng_restored_after_probe"] = native_rng_restored
        isolation["live_buffer_unchanged"] = live_buf_unchanged
        if not native_rng_restored:
            isolation["ok"] = False
            isolation.setdefault("errors", []).append("native RNG not restored after isolated probe")
        if not live_buf_unchanged:
            isolation["ok"] = False
            isolation.setdefault("errors", []).append("live native buffer mutated by isolated probe")
    out["sampling_isolation"] = isolation
    # Identical-input shared-runner replay on fresh clones (all 0..63 producer inputs; canonical pack+expected).
    canon_pack_pt = out_dir / f"parity_s{seed}_ctrl_replay_pack.pt"
    canon_pack_manifest = out_dir / f"parity_s{seed}_ctrl_replay_pack.manifest.json"
    canon_expected_path = out_dir / f"parity_s{seed}_ctrl_replay_expected.json"
    head_phase["name"] = "replay"
    replay_res: dict[str, Any] = {"ok": False, "errors": ["replay_not_run"], "records": []}
    try:
        if role == "control_rep1" and replay_pack_info is not None:
            pack_payload, pack_manifest = replay_pack_info["payload"], replay_pack_info["manifest"]
        elif canon_pack_pt.is_file() and canon_pack_manifest.is_file():
            pack_payload, pack_manifest = load_replay_pack(
                canon_pack_pt, canon_pack_manifest, expected_run_id=run_id, expected_seed=seed, expected_profile=profile,
            )
        else:
            raise FileNotFoundError(f"canonical replay pack missing: {canon_pack_pt}")
        exp_pid_env_replay = os.environ.get("P3B_PARITY_EXPECT_CANONICAL_PID")
        if exp_pid_env_replay:
            exp_pid_replay = int(exp_pid_env_replay)
        elif role == "control_rep1":
            exp_pid_replay = int(pid)
        else:
            exp_pid_replay = (out.get("canonical_snapshot_manifest") or {}).get("producer_pid")
        if exp_pid_replay is None:
            raise ValueError("cannot resolve canonical producer pid for replay expected")
        if not canon_expected_path.is_file():
            raise FileNotFoundError(f"canonical replay expected missing: {canon_expected_path}")
        expected = load_replay_expected(
            canon_expected_path, expected_run_id=run_id, expected_seed=seed, expected_profile=profile,
            expected_pack_sha256=pack_manifest["pack_sha256"], expected_producer_pid=exp_pid_replay,
        )
        replay_res = _run_shared_replay(runner, pack_payload, expected=expected)
        out["replay_pack_used_manifest"] = pack_manifest
        out["replay_expected_used"] = {
            "path": str(canon_expected_path), "manifest_sha256": expected.get("manifest_sha256"),
            "producer_pid": expected.get("producer_pid"),
        }
    except Exception as exc:  # noqa: BLE001
        replay_res = {
            "ok": False, "errors": [f"{type(exc).__name__}: {exc}"], "records": [],
            "n_records": 0, "n_expected": PARITY_TRACE_STEPS, "full_64_coverage": False,
        }
    out["shared_replay"] = replay_res
    # Remove height_head hook strictly and verify removal before steady-state timing.
    head_hook_removed = True
    if head_handle is not None:
        try:
            hid = getattr(head_handle, "id", None)
            head_handle.remove()
            hooks = getattr(runner.height_head, "_forward_pre_hooks", {})
            if isinstance(hooks, dict) and hid in hooks:
                raise RuntimeError(f"height_head forward hook {hid} still installed after remove")
        except Exception as exc:  # noqa: BLE001
            head_hook_removed = False
            raise RuntimeError(f"height_head hook removal failed: {type(exc).__name__}: {exc}") from exc
        finally:
            head_handle = None
    out["height_head_hook_removed"] = bool(head_hook_removed)
    # Grader/params/nonfinite summary for collect/sampling/replay instrumentation.
    def _grad_nonzero_count(module) -> int:
        if module is None:
            return 0
        n_ = 0
        for p_ in module.parameters():
            if p_.grad is not None:
                n_ += int((p_.grad.detach() != 0).sum().item())
        return n_

    module_grads = {
        "ac": _grad_nonzero_count(runner.ac), "wm": _grad_nonzero_count(runner.wm),
        "depth_enc": _grad_nonzero_count(runner.depth_enc),
        "latent_dec": _grad_nonzero_count(runner.latent_dec),
        "critic": _grad_nonzero_count(runner.critic),
        "height_head": _grad_nonzero_count(getattr(runner, "height_head", None)),
    }
    pdig = lambda m: hash_module(m)["params_sha256"]
    unchanged = {
        "ac": pdig(runner.ac) == out["post_setup"]["ac"]["params_sha256"],
        "wm": pdig(runner.wm) == out["post_setup"]["wm"]["params_sha256"],
        "depth_enc": pdig(runner.depth_enc) == out["post_setup"]["depth_enc"]["params_sha256"],
        "latent_dec": pdig(runner.latent_dec) == out["post_setup"]["latent_dec"]["params_sha256"],
        "critic": pdig(runner.critic) == out["post_setup"]["critic"]["params_sha256"],
        "pol_norm": pdig(runner.pol_norm) == out["post_setup"]["pol_norm"]["params_sha256"],
    }
    if getattr(runner, "height_head", None) is not None:
        unchanged["height_head"] = pdig(runner.height_head) == out["post_setup"]["height_head"]["params_sha256"]
    out["post_update_unchanged"] = unchanged
    head_calls_zero = bool(all(int(v) == 0 for v in head_calls.values()))
    grads_zero = bool(all(int(v) == 0 for v in module_grads.values()))
    trace_ok = bool(trace_validation.get("ok") is True)
    nonfinite_ok = bool(not out["nonfinite_states"])
    order_ok = bool(not out["trace_order_errors"] and not out["trace_extra_errors"])
    solver_self_ok, solver_self_errs = _trace_solver_evidence_valid(trace, expected_steps=n_steps)
    raw_physics_steps = 0
    raw_substeps_ok_steps = 0
    for st in trace.get("steps", []):
        rp = st.get("raw_physics") if isinstance(st, dict) else None
        if not isinstance(rp, dict):
            continue
        dec = rp.get("decimation_expected")
        subs = rp.get("substeps")
        if (isinstance(dec, int) and isinstance(subs, list) and len(subs) == dec and dec > 0
                and all(isinstance(sub, dict) and isinstance(sub.get("post"), dict)
                        and "qpos_post" in sub["post"] and "qvel_post" in sub["post"] for sub in subs)):
            raw_substeps_ok_steps += 1
    # Re-verify restored bindings again immediately before timing; head hook already verified removed.
    pre_timing_bindings = tracer.verify_bindings()
    if not pre_timing_bindings.get("ok"):
        raise RuntimeError(f"wrapper bindings not restored before timing: {pre_timing_bindings.get('errors')}")
    out["wrapper_restoration_pre_timing"] = pre_timing_bindings
    restoration_ok = bool(
        out.get("wrapper_restoration_verified") is True
        and pre_timing_bindings.get("ok") is True
        and out.get("height_head_hook_removed") is True
        and not out.get("trace_substep_count_errors")
    )
    inst_ok = bool(
        trace_ok and nonfinite_ok and order_ok and head_calls_zero and grads_zero
        and all(bool(v) for v in unchanged.values()) and raw_substeps_ok_steps == n_steps
        and solver_self_ok and restoration_ok
        and t0_pre["ok"] and out.get("passive_pre_bins_resets_sha256") is not None
        and out.get("post_setup_all_finite") is True and out.get("post_reset_all_finite") is True
    )
    out["trace_instrumentation"] = {
        "ok": inst_ok,
        "steps_expected": int(PARITY_TRACE_STEPS),
        "steps_recorded": len(trace.get("steps", [])),
        "collect_steps_requested": n_steps,
        "trace_validation_ok": trace_ok,
        "trace_missing_fields": trace_validation.get("missing_fields", []),
        "nonfinite_states": out["nonfinite_states"],
        "order_errors": out["trace_order_errors"],
        "extra_errors": out["trace_extra_errors"],
        "substep_count_errors": out.get("trace_substep_count_errors", []),
        "raw_physics_steps_present": int(raw_substeps_ok_steps),
        "solver_evidence_valid": bool(solver_self_ok),
        "solver_evidence_errors": solver_self_errs,
        "wrapper_restoration_verified": bool(restoration_ok),
        "height_head_hook_removed": bool(out.get("height_head_hook_removed") is True),
        "height_head_calls": dict(head_calls),
        "height_head_calls_zero": head_calls_zero,
        "height_head_present": bool(getattr(runner, "height_head", None) is not None),
        "module_grads_nonzero_counts": module_grads,
        "grads_zero": grads_zero,
        "params_unchanged": unchanged,
        "passive_pre_bins_resets_sha256": out.get("passive_pre_bins_resets_sha256"),
    }
    # Matched canonical timing inputs built from the verified restored control snapshot's probe raw batch
    # (identical for aux=0.0 and aux=1.0 even when native trajectories diverge); aux_height_tgt generation
    # and finite checks remain inside _measure_steady_wm_step ONLY for aux=1.0.
    build_aux_target = bool(getattr(runner, "height_head", None) is not None or aux > 0.0)
    native_restore_ok_for_timing = bool(
        replay_res.get("native_rng_restored") is True
        and replay_res.get("native_norm_state_unchanged") is True
        and replay_res.get("native_ac_state_unchanged") is True
        and isolation.get("native_rng_restored_after_probe") is True
        and isolation.get("live_buffer_unchanged") is True
    )
    if canonical_probe_raw is not None and native_restore_ok_for_timing:
        x = _build_canonical_timing_inputs(runner, canonical_probe_raw)
        out["canonical_timing_batch_sha256"] = _steady_timing_batch_digest(x)
        out["canonical_timing_source"] = "verified_restored_control_snapshot_probe"
        out["canonical_timing_native_restore_ok"] = True
        out["steady_wm_step"] = _measure_steady_wm_step(runner, x, build_aux_target=build_aux_target)
    else:
        out["canonical_timing_batch_sha256"] = None
        out["canonical_timing_source"] = "unavailable"
        out["canonical_timing_native_restore_ok"] = bool(native_restore_ok_for_timing)
        out["canonical_timing_error"] = (
            f"canonical_probe_raw={'present' if canonical_probe_raw is not None else 'missing'} "
            f"native_restore_ok={native_restore_ok_for_timing}"
        )
        out["steady_wm_step"] = {"error": out["canonical_timing_error"]}
    out["ok"] = True
    atomic_json(Path(args.out), out)
    return 0

# ---------------------------------------------------------------------------
# Child 2: inference contract + real ExactHeightScanner vs full-grid crop
# ---------------------------------------------------------------------------
def child_inference(args) -> int:
    import torch

    seed = int(args.seed)
    out = {"mode": "inference", "seed": seed, "aux_height_weight": 1.0, "pid": os.getpid()}
    env, vec, runner, agent = build_env_and_runner(
        seed=seed, aux_weight=1.0, num_envs=int(args.envs), cuda_graph_wm=False,
        cuda_graph_policy=False,
        compile=False, compile_policy=False, wm_only_iters=500, max_iterations=15, log_dir=None,
    )
    runner.setup_training()
    runner.pol_norm.eval()
    for n_, p_ in runner.pol_norm.named_parameters():
        p_.requires_grad_(False)
    obs, _ = vec.get_observations()
    # vecenv_wrapper.py:118-121 already returns the packed policy tensor first (D #4).
    obs_pol = obs.detach().clone()
    head = runner.height_head
    assert head is not None
    calls = {"n": 0}
    handle = head.register_forward_hook(lambda _m, _i, _o: calls.__setitem__("n", calls["n"] + 1))
    actor_in = int([m for m in runner.ac.actor.modules() if isinstance(m, torch.nn.Linear)][0].in_features)
    with torch.no_grad():
        a1 = runner.ac.act_inference(runner.pol_norm(obs_pol))
        a1b = runner.ac.act_inference(runner.pol_norm(obs_pol))
        calls_before = calls["n"]
        with torch.random.fork_rng(devices=[]):
            for p_ in head.parameters():
                p_.add_(0.37)
            a2 = runner.ac.act_inference(runner.pol_norm(obs_pol))
    handle.remove()
    out["actor_in_features"] = actor_in
    out["actor_out_features"] = int(a1.shape[-1])
    out["n_obs"] = int(obs_pol.shape[0])
    out["obs_dim"] = int(obs_pol.reshape(obs_pol.shape[0], -1).shape[-1])
    out["envs"] = int(args.envs)
    out["head_calls"] = int(calls["n"])
    out["calls_before_perturb"] = int(calls_before)
    out["actions_finite"] = bool(torch.isfinite(a1).all().item() and torch.isfinite(a2).all().item())
    out["bitwise_equal_unperturbed"] = bool(torch.equal(a1, a1b))
    out["bitwise_equal_after_head_perturbation"] = bool(torch.equal(a1, a2))
    out["action_sha256"] = _tensor_hash(a1)
    out["ok"] = bool(actor_in == 469 and out["actor_out_features"] == 23 and out["actions_finite"]
                     and int(obs_pol.shape[0]) == int(args.envs)
                     and out["head_calls"] == 0 and out["bitwise_equal_unperturbed"]
                     and out["bitwise_equal_after_head_perturbation"])
    atomic_json(Path(args.out), out)
    return 0


def child_scanner(args) -> int:
    import torch

    seed = int(args.seed)
    out = {"mode": "scanner", "seed": seed, "aux_height_weight": 1.0, "envs": int(args.envs), "pid": os.getpid()}
    env, vec, runner, agent = build_env_and_runner(
        seed=seed, aux_weight=1.0, num_envs=int(args.envs), cuda_graph_wm=False,
        cuda_graph_policy=False,
        compile=False, compile_policy=False, wm_only_iters=500, max_iterations=15, log_dir=None,
    )
    runner.setup_training()
    stats = _new_collect_stats()
    # warmup 64 + keep collecting up to args.max_collect_steps until at least one done transition exists
    runner.collect(64, stats)
    steps = 64
    while steps < int(args.max_collect_steps):
        b = runner.buffer
        n = int(b.size)
        rows = b._row(torch.arange(n, device=b.device))
        done_mask = b.data["done"][rows].bool()
        if bool(done_mask.any().item()):
            break
        n_add = min(32, int(args.max_collect_steps) - steps)
        if n_add <= 0:
            break
        runner.collect(n_add, stats)
        steps += n_add
    b = runner.buffer
    n = int(b.size)
    rows = b._row(torch.arange(n, device=b.device))
    done_mask = b.data["done"][rows].bool()  # [n_rows, N]
    state_dim = int(b.data["s"].shape[-1])
    # D #4: 2-D mask gather of terminal pre-reset s1 states
    terminal_states, t_idx, e_idx = _gather_done_samples(b.data["s1"], rows, done_mask)
    terminal_count = int(terminal_states.shape[0])
    # ordinary samples: strided logical rows (bounded to ~sample_rows states per stream), all envs,
    # reshaped to [-1, state_dim] before concatenation (D #4)
    n_env = int(getattr(b, "N", int(b.data["s"].shape[1])))
    n_rows_target = max(1, min(n, max(1, int(args.sample_rows)) // max(1, n_env)))
    if n > n_rows_target:
        sel_rows = torch.linspace(0, n - 1, n_rows_target, device=b.device).round().long().unique()
    else:
        sel_rows = torch.arange(n, device=b.device, dtype=torch.long)
    rows_sel = rows[sel_rows]
    s_samples = b.data["s"][rows_sel].reshape(-1, state_dim)
    s1_samples = b.data["s1"][rows_sel].reshape(-1, state_dim)
    flat = torch.cat([terminal_states.reshape(-1, state_dim), s_samples, s1_samples], dim=0).float()
    bp, bR = _flatten_pose_state(flat)
    scan_mdp = runner.mdp.scan(bp, bR)
    tracker_mdp = runner.mdp.tracker_scan(scan_mdp)
    full_raw = runner.scanner.height_scan(bp, bR)
    full = full_raw.view(bp.shape[0], SCAN_NY, SCAN_NX).reshape(bp.shape[0], 187)
    crop_direct = full.view(-1, SCAN_NY, SCAN_NX)[:, TRACKER_Y, TRACKER_X].reshape(bp.shape[0], 63) - SCAN_OFFSET
    idx = torch.tensor([r * SCAN_NX + c for r in range(2, 9) for c in range(4, 13)], device=full.device, dtype=torch.long)
    crop_index = full[:, idx] - SCAN_OFFSET
    err_mdp = (tracker_mdp - crop_direct).abs()
    err_idx = (tracker_mdp - crop_index).abs()
    err_scan_self = (tracker_mdp - (scan_mdp.view(-1, SCAN_NY, SCAN_NX)[:, TRACKER_Y, TRACKER_X].reshape(bp.shape[0], 63))).abs()
    err_offset = (tracker_mdp - (full[:, idx] - 0.5)).abs()
    max_err = float(torch.maximum(torch.maximum(err_mdp.max(), err_idx.max()), torch.maximum(err_scan_self.max(), err_offset.max())).item())
    tracker_grid = tracker_mdp.detach().float().view(-1, 7, 9)
    edge_flags = _edge_flags_y_major(tracker_grid)
    edge_cell_count = int(edge_flags.sum().item())
    edge_pose_count = int(edge_flags.any(dim=(1, 2)).sum().item())
    finite_all = bool(
        torch.isfinite(tracker_mdp).all().item()
        and torch.isfinite(scan_mdp).all().item()
        and torch.isfinite(full).all().item()
    )
    scanner_type = type(runner.scanner).__name__
    out.update({
        "n_poses": int(bp.shape[0]),
        "terminal_samples": int(terminal_count),
        "terminal_rows": [int(x) for x in t_idx.detach().cpu().tolist()[:8]],
        "terminal_envs": [int(x) for x in e_idx.detach().cpu().tolist()[:8]],
        "ordinary_rows": int(sel_rows.numel()),
        "ordinary_samples": int(s_samples.shape[0] + s1_samples.shape[0]),
        "collect_steps": int(steps),
        "collect_stats_counts": {k: len(v) for k, v in stats.items()},
        "scanner_type": scanner_type,
        "device": str(tracker_mdp.device),
        "shape_tracker": list(tracker_mdp.shape),
        "shape_scan": list(scan_mdp.shape),
        "edge_cell_count": int(edge_cell_count),
        "edge_pose_count": int(edge_pose_count),
        "edge_threshold_m": 0.05,
        "dtype": str(tracker_mdp.dtype),
        "crop_rows": [2, 8], "crop_cols": [4, 12],
        "crop_flat_index_min": int(idx.min().item()),
        "crop_flat_index_max": int(idx.max().item()),
        "crop_flat_index_count": int(idx.numel()),
        "crop_indices": [int(x) for x in idx.detach().cpu().tolist()],
        "max_abs_err_mdp_vs_direct_crop": float(err_mdp.max().item()),
        "max_abs_err_mdp_vs_index_crop": float(err_idx.max().item()),
        "max_abs_err_tracker_self": float(err_scan_self.max().item()),
        "max_abs_err_offset_0p5": float(err_offset.max().item()),
        "max_abs_err_m": max_err,
        "finite": finite_all,
    })
    out["ok"] = bool(
        terminal_count >= 1 and edge_cell_count >= 1 and edge_pose_count >= 1
        and tracker_mdp.shape == (bp.shape[0], 63) and tracker_mdp.dtype == torch.float32
        and str(tracker_mdp.device).startswith("cuda")
        and scanner_type == "ExactHeightScanner"
        and finite_all and max_err <= 1e-5
        and int(idx.min().item()) == 38 and int(idx.max().item()) == 148 and int(idx.numel()) == 63
        and [int(x) for x in idx.detach().cpu().tolist()] == [r * SCAN_NX + c for r in range(2, 9) for c in range(4, 13)]
    )
    atomic_json(Path(args.out), out)
    return 0


# ---------------------------------------------------------------------------
# State snapshot / comparison helpers for graph parity
# ---------------------------------------------------------------------------
def _iter_state_refs(runner) -> dict[str, Any]:
    """Live tensor references for params/buffers/grads, pol_norm, and opt_wm state (same key set as snapshots)."""
    import torch

    refs: dict[str, Any] = {}
    for mi, m in enumerate(runner.wm_modules):
        mname = type(m).__name__
        for k, v in m.named_parameters():
            refs[f"module{mi}:{mname}:{k}"] = v
        for k, v in m.named_buffers():
            refs[f"module{mi}:{mname}:buf:{k}"] = v
        for k, p in m.named_parameters():
            if p.grad is not None:
                refs[f"module{mi}:{mname}:grad:{k}"] = p.grad
    for k, v in runner.pol_norm.named_parameters():
        refs[f"pol_norm:param:{k}"] = v
    for k, v in runner.pol_norm.named_buffers():
        refs[f"pol_norm:buf:{k}"] = v
    opt = runner.opt_wm
    for subname in ("adam", "muon"):
        so = getattr(opt, subname, None)
        if so is None:
            continue
        params = [p for g in so.param_groups for p in g["params"]]
        state = so.state
        for pi, p in enumerate(params):
            st = state.get(p, {})
            for sk, sv in st.items():
                if torch.is_tensor(sv):
                    refs[f"opt:{subname}:param{pi}:{sk}"] = sv
    return refs


def _snapshot_runner_state(runner) -> dict[str, Any]:
    return {k: v.detach().clone() for k, v in _iter_state_refs(runner).items()}


def _apply_snapshot_inplace(runner, snapshot: dict[str, Any]) -> dict[str, Any]:
    """Restore tensor values in place (preserving captured data_ptr addresses); verify bitwise equality."""
    import torch

    refs_now = _iter_state_refs(runner)
    ptrs_before = {k: int(v.data_ptr()) for k, v in refs_now.items()}
    missing = [k for k in snapshot if k not in refs_now]
    applied = 0
    for k, snap_t in snapshot.items():
        ref = refs_now.get(k)
        if ref is None:
            continue
        if tuple(ref.shape) != tuple(snap_t.shape) or ref.dtype != snap_t.dtype:
            raise RuntimeError(
                f"snapshot shape/dtype mismatch for {k}: {tuple(ref.shape)}/{ref.dtype} vs {tuple(snap_t.shape)}/{snap_t.dtype}"
            )
        with torch.no_grad():
            ref.copy_(snap_t)
        applied += 1
    refs_after = _iter_state_refs(runner)
    ptrs_after = {k: int(v.data_ptr()) for k, v in refs_after.items()}
    restored_ok = {}
    for k, snap_t in snapshot.items():
        cur = refs_after.get(k)
        if cur is None:
            continue
        restored_ok[k] = bool(torch.equal(cur.detach(), snap_t.detach()))
    return {
        "applied": applied,
        "missing_keys": missing,
        "n_keys": len(snapshot),
        "ptrs_preserved": bool(all(ptrs_after.get(k) == ptrs_before.get(k) for k in ptrs_before)),
        "all_restored_exact": bool(restored_ok) and bool(all(restored_ok.values())),
    }


def _capture_rng_full() -> dict[str, Any]:
    import random
    import numpy as np
    import torch

    state: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state().clone(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "cuda": None,
    }
    if torch.cuda.is_available():
        state["cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng_full(state: dict[str, Any]) -> None:
    import random
    import numpy as np
    import torch

    torch.set_rng_state(state["torch_cpu"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _rng_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    import numpy as np
    import torch

    if not torch.equal(a["torch_cpu"], b["torch_cpu"]):
        return False
    sa, sb = a["numpy"], b["numpy"]
    if str(sa[0]) != str(sb[0]) or not np.array_equal(np.asarray(sa[1]), np.asarray(sb[1])):
        return False
    if int(sa[2]) != int(sb[2]) or int(sa[3]) != int(sb[3]) or float(sa[4]) != float(sb[4]):
        return False
    if repr(a["python"]) != repr(b["python"]):
        return False
    ca, cb = a.get("cuda"), b.get("cuda")
    if ca is not None or cb is not None:
        if ca is None or cb is None or len(ca) != len(cb):
            return False
        if any(not torch.equal(x, y) for x, y in zip(ca, cb)):
            return False
    return True


def _clone_opt_value(v, device):
    """Deep-copy an optimizer state value onto ``device`` without aliasing the source storage."""
    import copy
    import torch

    if torch.is_tensor(v):
        return v.detach().clone().to(device=device)
    if isinstance(v, dict):
        return {k: _clone_opt_value(x, device) for k, x in v.items()}
    if isinstance(v, list):
        return [_clone_opt_value(x, device) for x in v]
    if isinstance(v, tuple):
        return tuple(_clone_opt_value(x, device) for x in v)
    return copy.deepcopy(v)


def _copy_module_tensors(dst_module, src_module) -> None:
    """Copy ALL parameters/buffers (including non-persistent buffers) and grads in place/deep-cloned.

    Copies values into existing destination tensors (preserving destination parameter/buffer object identity and
    data_ptr addresses) and assigns fresh cloned grad tensors so mutating ``src`` later never aliases ``dst``.
    """
    import torch

    sp = dict(src_module.named_parameters())
    dp = dict(dst_module.named_parameters())
    if list(sp.keys()) != list(dp.keys()):
        raise ValueError(f"module parameter key mismatch: {list(sp)} vs {list(dp)}")
    for k, ps in sp.items():
        pd = dp[k]
        if tuple(pd.shape) != tuple(ps.shape) or pd.dtype != ps.dtype or pd.device != ps.device:
            raise ValueError(
                f"module parameter {k} shape/dtype/device mismatch: "
                f"{tuple(pd.shape)}/{pd.dtype}/{pd.device} vs {tuple(ps.shape)}/{ps.dtype}/{ps.device}"
            )
        with torch.no_grad():
            pd.copy_(ps.detach())
        if ps.grad is not None:
            g = ps.grad.detach().clone().to(device=pd.device)
            if pd.grad is None:
                pd.grad = g
            else:
                with torch.no_grad():
                    pd.grad.copy_(g)
        else:
            pd.grad = None
    sb = dict(src_module.named_buffers())
    db = dict(dst_module.named_buffers())
    if list(sb.keys()) != list(db.keys()):
        raise ValueError(f"module buffer key mismatch: {list(sb)} vs {list(db)}")
    for k, bs in sb.items():
        bd = db[k]
        if tuple(bd.shape) != tuple(bs.shape) or bd.dtype != bs.dtype or bd.device != bs.device:
            raise ValueError(
                f"module buffer {k} shape/dtype/device mismatch: "
                f"{tuple(bd.shape)}/{bd.dtype}/{bd.device} vs {tuple(bs.shape)}/{bs.dtype}/{bs.device}"
            )
        with torch.no_grad():
            bd.copy_(bs.detach())


def _copy_optimizer_full_state(dst_opt, src_opt) -> None:
    """Deep-copy all optimizer moments/steps/buffers keyed by dst parameter objects (never aliasing src)."""
    import copy
    import torch

    if hasattr(src_opt, "adam") or hasattr(src_opt, "muon"):
        for subname in ("adam", "muon"):
            so = getattr(src_opt, subname, None)
            do = getattr(dst_opt, subname, None)
            if so is None and do is None:
                continue
            if so is None or do is None:
                raise ValueError(f"optimizer sub-optimizer {subname!r} presence mismatch")
            src_groups, dst_groups = so.param_groups, do.param_groups
            if len(src_groups) != len(dst_groups):
                raise ValueError(f"{subname} param_groups length mismatch: {len(src_groups)} vs {len(dst_groups)}")
            src_params = [p for g in src_groups for p in g["params"]]
            dst_params = [p for g in dst_groups for p in g["params"]]
            if len(src_params) != len(dst_params):
                raise ValueError(f"{subname} parameter count mismatch: {len(src_params)} vs {len(dst_params)}")
            new_state: dict[Any, Any] = {}
            for sp, dp in zip(src_params, dst_params):
                if tuple(sp.shape) != tuple(dp.shape):
                    raise ValueError(f"{subname} parameter shape mismatch: {tuple(sp.shape)} vs {tuple(dp.shape)}")
                st = so.state.get(sp)
                if st:
                    new_state[dp] = _clone_opt_value(st, dp.device)
            do.state.clear()
            do.state.update(new_state)
            for sg, dg in zip(src_groups, dst_groups):
                for k, v in sg.items():
                    if k == "params":
                        continue
                    if k in dg and torch.is_tensor(dg[k]) and torch.is_tensor(v):
                        with torch.no_grad():
                            dg[k].copy_(v.detach().to(device=dg[k].device, dtype=dg[k].dtype))
                    elif torch.is_tensor(v):
                        dg[k] = v.detach().clone().to(device=dg[k].device if k in dg and torch.is_tensor(dg[k]) else v.device)
                    else:
                        dg[k] = copy.deepcopy(v)
        if hasattr(src_opt, "lr"):
            dst_opt.lr = copy.deepcopy(src_opt.lr)
        return
    # Fallback for a plain torch optimizer (kept for unit tests/fakes).
    sd = src_opt.state_dict()
    copied_state = {k: _clone_opt_value(v, src_opt.param_groups[0]["params"][0].device) for k, v in sd.get("state", {}).items()}
    sd_copy = {
        "state": copied_state,
        "param_groups": [dict(g, params=list(g["params"])) for g in sd.get("param_groups", [])],
    }
    dst_opt.load_state_dict(sd_copy)


def _copy_runner_full_state(dst, src) -> None:
    """Copy complete module parameters/buffers/grads, pol_norm and opt_wm state from ``src`` to ``dst``.

    Deep-copies ALL tensors (including post-step opt_wm Adam exp_avg/exp_avg_sq/step, Muon momentum_buffer, and
    parameter grads) keyed by ``dst`` parameter objects, without aliasing ``src`` storage and while preserving
    destination parameter/buffer addresses.
    """
    if len(src.wm_modules) != len(dst.wm_modules):
        raise ValueError(f"wm_modules length mismatch: {len(dst.wm_modules)} vs {len(src.wm_modules)}")
    for ms, md in zip(src.wm_modules, dst.wm_modules):
        if type(ms) is not type(md):
            raise ValueError(f"wm_module type mismatch: {type(md).__name__} vs {type(ms).__name__}")
        _copy_module_tensors(md, ms)
    _copy_module_tensors(dst.pol_norm, src.pol_norm)
    _copy_optimizer_full_state(dst.opt_wm, src.opt_wm)


def _compare_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], *, atol: float, rtol: float) -> dict[str, Any]:
    import torch

    keys = sorted(set(a) | set(b))
    missing = [k for k in keys if k not in a or k not in b]
    max_abs = 0.0
    max_rel = 0.0
    worst = None
    failing = []
    exact_int_fail = []
    for k in keys:
        if k in missing:
            failing.append(k)
            continue
        ta, tb = a[k], b[k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            failing.append(k)
            continue
        if not (torch.isfinite(ta).all().item() and torch.isfinite(tb).all().item()):
            failing.append(k)
            continue
        if not ta.is_floating_point():
            if not torch.equal(ta, tb):
                exact_int_fail.append(k)
            continue
        if k.endswith(":step"):
            if not torch.equal(ta, tb):
                exact_int_fail.append(k)
            continue
        d = (ta - tb).abs()
        md = float(d.max().item()) if d.numel() else 0.0
        denom = tb.abs().clamp(min=1e-12)
        mr = float((d / denom).max().item()) if d.numel() else 0.0
        if md > max_abs:
            max_abs = md
            worst = k
        if mr > max_rel:
            max_rel = mr
        if not torch.allclose(ta, tb, atol=atol, rtol=rtol):
            failing.append(k)
    return {
        "n_tensors": len(keys),
        "missing": missing[:20],
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "worst_tensor": worst,
        "failing_tensors": failing[:20],
        "failing_count": len(failing),
        "exact_int_failures": exact_int_fail[:20],
        "ok": len(failing) == 0 and len(exact_int_fail) == 0,
    }


def _compare_outputs(out_g: dict[str, torch.Tensor], out_e: dict[str, torch.Tensor], *, atol: float, rtol: float) -> dict[str, Any]:
    import torch

    keys = sorted(set(out_g) & set(out_e))
    rows = {}
    failing = []
    for k in keys:
        a = out_g[k].detach().float()
        b = out_e[k].detach().float()
        if a.shape != b.shape or not (torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
            failing.append(k)
            continue
        d = (a - b).abs()
        md = float(d.max().item())
        denom = b.abs().clamp(min=1e-12)
        mr = float((d / denom).max().item())
        ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
        rows[k] = {"max_abs_diff": md, "max_rel_diff": mr, "ok": ok}
        if not ok:
            failing.append(k)
    return {"keys": rows, "missing_in_either": sorted(set(out_g) ^ set(out_e)), "failing": failing, "ok": not failing and set(out_g) == set(out_e)}


def child_graph(args) -> int:
    import torch

    seed = int(args.seed)
    atol, rtol = 1e-5, 1e-4
    out: dict[str, Any] = {
        "mode": "graph", "seed": seed, "atol": atol, "rtol": rtol, "pid": os.getpid(), "envs": int(args.envs),
        "scope": {
            "num_envs": int(args.envs),
            "replica_kind": "uncompiled cuda_graph_wm=True graph replica vs cuda_graph_wm=False eager replica (hook-enabled probe profile)",
            "per_call_eager_resync_to_graph_pre_step": True,
            "note": "128-env probe replicas; eager reference e is resynced to g's exact pre-step state before every call 1..6 (g untouched); call 7 restores both in place from call 6 snapshot; the compiled 1024-env 15-iter run separately asserts num_captures==1 and replay counts via hook graph_stats",
        },
    }
    t0 = time.time()
    env_g, vec_g, g, _ = build_env_and_runner(
        seed=seed, aux_weight=1.0, num_envs=int(args.envs), cuda_graph_wm=True,
        cuda_graph_policy=False,
        compile=False, compile_policy=False, wm_only_iters=500, max_iterations=15, log_dir=None,
    )
    g.setup_training()
    g.collect(int(g.cfg["warmup_steps"]), _new_collect_stats())
    rng_after_collect = _capture_rng_full()
    pre_warmup_g = _snapshot_runner_state(g)
    env_e, vec_e, e, _ = build_env_and_runner(
        seed=seed, aux_weight=1.0, num_envs=int(args.envs), cuda_graph_wm=False,
        cuda_graph_policy=False,
        compile=False, compile_policy=False, wm_only_iters=500, max_iterations=15, log_dir=None,
    )
    e.setup_training()
    _copy_runner_full_state(e, g)
    _restore_rng_full(rng_after_collect)
    out["startup_s"] = time.time() - t0
    init_cmp = _compare_state(_snapshot_runner_state(g), _snapshot_runner_state(e), atol=0.0, rtol=0.0)
    out["initial_replica_parity_exact"] = init_cmp
    out["g_collect_changed_state_vs_pre"] = _compare_state(_snapshot_runner_state(g), pre_warmup_g, atol=0.0, rtol=0.0)
    if not init_cmp["ok"]:
        out["ok"] = False
        out["error"] = "initial replica state sync failed"
        atomic_json(Path(args.out), out)
        return 1
    calls: list[dict[str, Any]] = []
    prev_x = None
    prev_aux = None
    pre6_snap = None
    input_ptrs0 = None
    state_ptrs0 = None
    cap = g._captured_wm
    t_call = time.time()
    for call_idx in range(1, 8):
        restore_info = None
        if call_idx <= 6:
            # Per-call exact resync of ONLY the eager reference replica e to g's current pre-step state.
            # g is never modified here, preserving its continuous 3-warmup -> capture (call 4) -> replay lifecycle.
            _copy_runner_full_state(e, g)
        if call_idx <= 4:
            x, w = build_wm_batch(g)
            if call_idx == 2:
                # perturb inputs to exercise changed-input warmups as well
                x["aux_height_tgt"] = x["aux_height_tgt"] + 0.01
        elif call_idx in (5, 6):
            x, w = build_wm_batch(g)  # changed-input replays
            if call_idx == 6:
                pre6_snap = {
                    "g": _snapshot_runner_state(g),
                    "e": _snapshot_runner_state(e),
                    "rng": _capture_rng_full(),
                    "x": {k: v.detach().clone() for k, v in x.items()},
                }
        else:
            # D #5: branch target-only change from the EXACT same pre-step snapshot as call 6,
            # restoring in place (preserving captured data_ptr addresses) with fixed non-target inputs.
            assert pre6_snap is not None
            restore_info = {
                "g": _apply_snapshot_inplace(g, pre6_snap["g"]),
                "e": _apply_snapshot_inplace(e, pre6_snap["e"]),
            }
            _restore_rng_full(pre6_snap["rng"])
            x = {k: v.detach().clone() for k, v in pre6_snap["x"].items()}
            x["aux_height_tgt"] = x["aux_height_tgt"] + 0.05
        x_in_g = {k: v.detach().clone() for k, v in x.items()}
        x_in_e = {k: v.detach().clone() for k, v in x.items()}
        pre_g = _snapshot_runner_state(g)
        pre_e = _snapshot_runner_state(e)
        pre_state_cmp = _compare_state(pre_g, pre_e, atol=0.0, rtol=0.0)
        pre_state_exact_zero = bool(pre_state_cmp["ok"] and pre_state_cmp["max_abs_diff"] == 0.0)
        rng_before = _capture_rng_full()
        num_caps_before = int(cap.num_captures)
        wl_before = int(cap.warmup_left)
        graph_before = cap.graph is not None
        t_i = time.time()
        out_g_raw = cap(x_in_g)
        out_g = {k: v.detach().clone() for k, v in out_g_raw.items()}
        t_g = time.time() - t_i
        rng_after_g = _capture_rng_full()
        out_e = e._wm_step_body(x_in_e, rollout_fn=e._wm_rollout_eager, err_fn=e._wm_err_eager, graph=False)
        out_e_cl = {k: v.detach().float() for k, v in out_e.items()}
        rng_after_e = _capture_rng_full()
        num_caps_after = int(cap.num_captures)
        wl_after = int(cap.warmup_left)
        graph_after = cap.graph is not None
        kind = "warmup" if call_idx <= 3 else ("capture" if call_idx == 4 else ("changed_input_replay" if call_idx <= 6 else "target_only_change"))
        input_copy_exact = {k: bool(torch.equal(cap.inputs[k], x_in_g[k])) for k in sorted(x_in_g) if k in cap.inputs}
        keys_match = sorted(cap.inputs.keys()) == sorted(x_in_g.keys())
        changed_keys = []
        if prev_x is not None:
            for k in sorted(set(x) | set(prev_x)):
                if k not in x or k not in prev_x or not torch.equal(x[k], prev_x[k]):
                    changed_keys.append(k)
        rec: dict[str, Any] = {
            "call": call_idx,
            "capture_kind": kind,
            "graph_call_s": t_g,
            "num_captures_before": num_caps_before,
            "num_captures_after": num_caps_after,
            "warmup_left_before": wl_before,
            "warmup_left_after": wl_after,
            "graph_exists_before": graph_before,
            "graph_exists_after": graph_after,
            "pre_step_state": pre_state_cmp,
            "pre_step_state_exact_zero": pre_state_exact_zero,
            "pre_step_rng_snapshot_equal": bool(_rng_equal(rng_before, rng_after_g) and _rng_equal(rng_before, rng_after_e)),
            "outputs": _compare_outputs(out_g, out_e_cl, atol=atol, rtol=rtol),
            "state": _compare_state(_snapshot_runner_state(g), _snapshot_runner_state(e), atol=atol, rtol=rtol),
            "input_copy_exact": input_copy_exact,
            "input_copy_exact_all": bool(_all_input_copy_exact({"input_copy_exact": input_copy_exact})),
            "inputs_keys_match": bool(keys_match),
            "aux_tgt_finite": bool(torch.isfinite(x["aux_height_tgt"]).all().item()),
            "input_changed_vs_prev": None if prev_x is None else bool(len(changed_keys) > 0),
            "changed_input_keys": changed_keys,
        }
        if call_idx == 7 and pre6_snap is not None:
            non_target_equal = all(
                k in x and k in pre6_snap["x"] and torch.equal(x[k], pre6_snap["x"][k])
                for k in set(x) | set(pre6_snap["x"]) if k != "aux_height_tgt"
            )
            rec["non_target_inputs_equal_call6"] = bool(non_target_equal)
            rec["aux_target_changed_vs_call6"] = bool(not torch.equal(x["aux_height_tgt"], pre6_snap["x"]["aux_height_tgt"]))
            rec["target_buffer_updated"] = bool(torch.equal(cap.inputs["aux_height_tgt"], x["aux_height_tgt"]))
            rec["restore"] = restore_info
            rec["aux_loss_changed_vs_call6"] = bool(
                prev_aux is not None and not torch.allclose(out_g["aux_height"], prev_aux, atol=1e-7, rtol=0.0)
            )
        if call_idx == 1:
            input_ptrs0 = {k: int(v.data_ptr()) for k, v in cap.inputs.items()}
            rec["input_ptrs_stable"] = True
        else:
            rec["input_ptrs_stable"] = bool(input_ptrs0 == {k: int(v.data_ptr()) for k, v in cap.inputs.items()})
        if call_idx == 4:
            state_ptrs0 = dict(cap.state_ptrs)
            rec["state_ptrs_stable"] = True
            rec["state_ptrs_n"] = len(state_ptrs0)
        elif call_idx > 4 and state_ptrs0 is not None:
            rec["state_ptrs_stable"] = bool(state_ptrs0 == dict(cap.state_ptrs))
        else:
            rec["state_ptrs_stable"] = None
        prev_x = {k: v.detach().clone() for k, v in x.items()}
        prev_aux = out_g["aux_height"].detach().clone()
        calls.append(rec)
    out["calls"] = calls
    out["total_replay_s"] = time.time() - t_call
    out["peak_allocated_gib"] = float(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None
    out["peak_reserved_gib"] = float(torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else None
    c1, c2, c3, c4, c5, c6, c7 = calls
    seq_ok = _graph_sequence_ok(calls)
    changed_replays = [c for c in calls[4:6] if c["input_changed_vs_prev"]]
    out["graph_sequence_ok"] = bool(seq_ok)
    out["changed_replay_count"] = len(changed_replays)
    out["num_changed_replays_ge_2"] = bool(len(changed_replays) >= 2)
    out["replay_count_after_capture"] = int(sum(1 for c in calls[4:] if c["capture_kind"] != "capture"))
    all_ok = (
        seq_ok
        and len(changed_replays) >= 2
        and all(
            c["outputs"]["ok"] and c["state"]["ok"] and c["pre_step_state"]["ok"]
            and c.get("pre_step_state_exact_zero") is True
            and c["pre_step_state"]["max_abs_diff"] == 0.0
            and c["pre_step_rng_snapshot_equal"] and c["input_copy_exact_all"]
            and c["inputs_keys_match"] and c["aux_tgt_finite"] and c["input_ptrs_stable"]
            for c in calls
        )
        and all(c["state_ptrs_stable"] for c in calls[3:])
        and all(c["input_changed_vs_prev"] is True for c in calls[4:6])
        and c7["non_target_inputs_equal_call6"] and c7["aux_target_changed_vs_call6"]
        and c7["target_buffer_updated"] and c7["aux_loss_changed_vs_call6"]
        and bool(c7["restore"]["g"]["ptrs_preserved"] and c7["restore"]["g"]["all_restored_exact"])
        and bool(c7["restore"]["e"]["ptrs_preserved"] and c7["restore"]["e"]["all_restored_exact"])
    )
    out["ok"] = bool(all_ok)
    atomic_json(Path(args.out), out)
    return 0


# ---------------------------------------------------------------------------
# Child 4: interpretation-only gradient / rollout / scan diagnostics
# ---------------------------------------------------------------------------
def child_diag(args) -> int:
    import torch
    import torch.nn.functional as F

    seed = int(args.seed)
    out: dict[str, Any] = {"mode": "diag", "seed": seed, "aux_height_weight": 1.0, "envs": int(args.envs), "pid": os.getpid()}
    env, vec, r, _ = build_env_and_runner(
        seed=seed, aux_weight=1.0, num_envs=int(args.envs), cuda_graph_wm=False,
        cuda_graph_policy=False,
        compile=False, compile_policy=False, wm_only_iters=500, max_iterations=15, log_dir=None,
    )
    r.setup_training()
    stats = _new_collect_stats()
    r.collect(int(r.cfg["warmup_steps"]), stats)
    torch.manual_seed(int(args.batch_seed))
    x, w = build_wm_batch(r)
    c = r.cfg
    depth0, depth1, recon_in, recon_tgt = x["depth0"], x["depth1"], x["recon_in"], x["recon_tgt"]
    Bz, k = depth1.shape[:2]
    with torch.no_grad():
        z0 = r.encode_depth(depth0, amp=True)
        z_tgt = r.encode_depth(depth1.flatten(0, 1), amp=True).view(Bz, k, -1)
        # Mirror runner._wm_step_body z-statistics update before the rollout (D #7).
        r.wm.update_z_stats(z_tgt, z_tgt - torch.cat((z0[:Bz].unsqueeze(1), z_tgt[:, :-1]), 1), x["mask"][:Bz])
    S_hat, logits, Z_hat = r._wm_rollout_eager(x["s"], x["a"], x["a_prev"], x["xi_n"], None, None, z0)
    loss, (e_last, bce) = r._wm_err_eager(S_hat, logits, x["s1"], x["contact"], x["mask"])
    m_z = x["mask"][:Bz]
    z_scale = z_tgt.var((0, 1)).mean().clamp(min=1e-6)
    lz = ((Z_hat[:Bz] - z_tgt) ** 2).mean(-1) / z_scale
    latent_loss = (lz * m_z).sum() / m_z.sum().clamp(min=1.0)
    z_recon = r.encode_depth(recon_in, amp=True)
    recon = (r.latent_dec(z_recon) - recon_tgt).abs().mean()
    h = x["aux_height_tgt"]
    pred_h = r.height_head(z_recon.float())
    aux_loss = F.smooth_l1_loss((pred_h - h) / 0.25, torch.zeros_like(h), beta=0.1, reduction="mean")
    total = loss + float(c["latent_weight"]) * latent_loss + float(c["latent_recon_weight"]) * recon + float(c["aux_height_weight"]) * aux_loss

    enc_params = [p for p in r.depth_enc.parameters() if p.requires_grad]
    g_recon = torch.autograd.grad(float(c["latent_recon_weight"]) * recon, enc_params, retain_graph=True, allow_unused=False)
    g_aux = torch.autograd.grad(float(c["aux_height_weight"]) * aux_loss, enc_params, retain_graph=True, allow_unused=False)
    vr = torch.cat([t.reshape(-1) for t in g_recon]).float()
    va = torch.cat([t.reshape(-1) for t in g_aux]).float()
    nr, na = float(vr.norm().item()), float(va.norm().item())
    cos = float(torch.dot(vr, va).item() / max(nr * na, 1e-30)) if nr > 0 and na > 0 else None
    wm_params = [p for p in r.wm_params if p.requires_grad]
    g_total = torch.autograd.grad(total, wm_params, retain_graph=False, allow_unused=True)
    norms = [float(t.norm().item()) for t in g_total if t is not None]
    pre_clip_norm = math.sqrt(sum(x_ * x_ for x_ in norms))
    out["losses"] = {
        "recon_l1": float(recon.item()),
        "aux_height_loss": float(aux_loss.item()),
        "wm_dynamics_loss": float(loss.item()),
        "latent_loss": float(latent_loss.item()),
    }
    out["grads"] = {
        "encoder_grad_norm_recon": float(nr),
        "encoder_grad_norm_aux": float(na),
        "encoder_grad_cosine": (None if cos is None else float(cos)),
        "total_wm_pre_clip_grad_norm": float(pre_clip_norm),
    }
    horizon_err: list[float] = []
    for t_ in range(int(k)):
        v = float((lz[:, t_] * m_z[:, t_]).sum().item() / max(float(m_z[:, t_].sum().item()), 1.0))
        horizon_err.append(v)
    out["latent_rollout_horizon_err"] = [float(v) for v in horizon_err]
    out["latent_rollout_horizon_err_by_k"] = {f"k={i + 1}": float(horizon_err[i]) for i in range(len(horizon_err))}
    z_std = z_tgt.std(0)
    zr_std = z_recon.detach().std(0)
    out["z_dispersion"] = float(z_std.mean().item())
    out["z_dispersion_detail"] = {
        "z_tgt_std_mean": float(z_std.mean().item()),
        "z_tgt_std_min": float(z_std.min().item()),
        "z_tgt_std_max": float(z_std.max().item()),
        "z_recon_std_mean": float(zr_std.mean().item()),
        "z_scale": float(z_scale.item()),
    }
    # Scan MAE: y-major [B, 7, 9] tracker grid (TRACKER_Y=slice(2,9) -> 7 rows; TRACKER_X=slice(4,13) -> 9 cols)
    pr = pred_h.detach().float().view(-1, 7, 9)
    tg = h.detach().float().view(-1, 7, 9)
    edge = _edge_flags_y_major(tg)
    flat = ~edge
    pred_err = (pr - tg).abs()
    zero_err = tg.abs()
    flat_cnt = int(flat.sum().item())
    edge_cnt = int(edge.sum().item())

    def _stratum_mean(err_t, mask):
        if int(mask.sum().item()) == 0:
            return None
        return float(err_t[mask].mean().item())

    out["scan_mae"] = {
        "pred_flat_mae": _stratum_mean(pred_err, flat),
        "pred_edge_mae": _stratum_mean(pred_err, edge),
        "const0_flat_mae": _stratum_mean(zero_err, flat),
        "const0_edge_mae": _stratum_mean(zero_err, edge),
        "flat_cell_count": flat_cnt,
        "edge_cell_count": edge_cnt,
        "flat_empty": bool(flat_cnt == 0),
        "edge_empty": bool(edge_cnt == 0),
    }
    out["scan_edge_threshold_m"] = 0.05
    out["cells_total"] = int(tg.numel())
    out["wm_grad_norms"] = norms
    # timing of the auxiliary target scan on this fixed batch (descriptive)
    t_scan = []
    with torch.no_grad():
        for _ in range(5):
            ts = time.time()
            flat_s1 = x["s1"][:Bz].flatten(0, 1)[: h.shape[0]].float()
            bp1, bR1 = _flatten_pose_state(flat_s1)
            hh = r.mdp.tracker_scan(r.mdp.scan(bp1, bR1))
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t_scan.append(time.time() - ts)
    out["scan_target_time_s"] = {"mean": statistics.mean(t_scan), "min": min(t_scan), "max": max(t_scan), "n": len(t_scan)}
    out["peak_allocated_gib"] = float(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else None
    out["peak_reserved_gib"] = float(torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else None
    schema_errs = _validate_diag_payload(out)
    finite_losses = all(math.isfinite(float(v)) for v in out["losses"].values())
    finite_grads = all(_is_finite_number(out["grads"][k]) for k in DIAG_GRAD_KEYS)
    out["schema_errors"] = schema_errs
    out["ok"] = bool(
        not schema_errs and finite_losses and finite_grads
        and nr > 0 and na > 0 and cos is not None and pre_clip_norm > 0
        and len(horizon_err) == 8 and all(_is_finite_number(v) for v in horizon_err)
        and _is_finite_number(out["z_dispersion"])
    )
    atomic_json(Path(args.out), out)
    return 0


# ---------------------------------------------------------------------------
# Parent orchestration helpers (GPU only via --execute)
# ---------------------------------------------------------------------------
class NvidiaSmiSampler:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.samples_mib: list[float] = []
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def _run(self):
        while not self.stop.is_set():
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                for ln in r.stdout.splitlines():
                    ln = ln.strip()
                    if ln.isdigit():
                        self.samples_mib.append(float(ln))
            except Exception:  # noqa: BLE001
                pass
            self.stop.wait(self.interval_s)

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def finish(self) -> dict[str, Any]:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        return {
            "samples": len(self.samples_mib),
            "max_mib": max(self.samples_mib) if self.samples_mib else None,
            "median_mib": statistics.median(self.samples_mib) if self.samples_mib else None,
        }


def _child_env(
    aux_weight: float,
    passive_dir: Path,
    *,
    hook: bool,
    seed: int = 42,
    profile: str = "smoke",
    envs: int = 1024,
    max_iters: int = 15,
    ledger_path: Path | None = None,
    project_state_path: Path | None = None,
    allow_test_ledger: bool = False,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("P1B_", "P2A_", "P2B_", "P3B_", "P3A_", "P1TRAIN_"))}
    env["HOME"] = str((ROOT / "tmp/home").resolve())
    env["ACP_DATASET"] = str(DATASET)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONHASHSEED"] = str(int(seed))
    env["P3B_SMOKE_LEDGER"] = str(ledger_path if ledger_path is not None else DEFAULT_LEDGER)
    env["P3B_SMOKE_PROJECT_STATE"] = str(project_state_path if project_state_path is not None else PROJECT_STATE)
    if allow_test_ledger:
        env["P3B_SMOKE_ALLOW_TEST_LEDGER"] = "1"
    if hook:
        env["PYTHONPATH"] = str(HOOK_DIR) + ((":" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
        env.update({
            "P1B_FORCE_HOOK": "1",
            "P1B_PASSIVE_DIR": str(passive_dir),
            "P1B_TAG": f"P3B_SMOKE_{str(profile).upper()}",
            "P1B_RWIS_ALPHA": "0.5",
            "P1B_MOTION_SET": str(MOTION_SET),
            "P1B_H0_PARAMS_DIR": str(H0_PARAMS_DIR),
            "P1B_EXPECTED_ENVS": str(int(envs)),
            "P1B_EXPECTED_MAX_ITERS": str(int(max_iters)),
            "P1B_EXPECTED_WM_ONLY_ITERS": "500",
            "P1B_EXPECTED_SAVE_INTERVAL": "1000",
            "P1B_EXPECTED_LOG_INTERVAL": "10",
            "P2A_EXPECTED_SEED": str(int(seed)),
            "P2A_EXPECTED_WM_BATCH": str(int(envs)),
            "P2A_EXPECTED_WM_BATCHES": "10",
            "P2A_EXPECTED_PI_BATCH": str(int(envs)),
            "P2A_EXPECTED_CUDA_GRAPH_POLICY": "0" if str(profile) == "probe" else "1",
            "P3B_MODALITY": "depth",
            "P3B_EXPECTED_AUX_HEIGHT_WEIGHT": f"{float(aux_weight):.1f}",
            "P3B_HOOK_PROFILE": str(profile),
        })
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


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


class SmokeHalt(RuntimeError):
    pass


def check_pinned_repos_clean(instinctmj_repo=None, mjlab_repo=None) -> list[str]:
    """R2 P1 #9: same exact-HEAD + exact two-path + SHA-256 allowlist guard as train/eval, before ledger reservation."""
    import run_phase3b_eval as _EV
    return _EV.check_pinned_repos_clean(instinctmj_repo, mjlab_repo)


def reserve_suite_slot(
    led_path: Path,
    ps_path: Path,
    stamp: str,
    *,
    gpu_apps_fn=None,
    process_checker=None,
    allow_test: bool = False,
    popen_fn=None,
    poll_s: float = 0.05,
) -> dict[str, Any]:
    """Reserve the exclusive GPU slot for the whole smoke suite BEFORE spawning any GPU child."""
    t0 = time.time()
    suite_run_id = f"p3b_smoke_{stamp}_{secrets.token_hex(4)}"
    token = secrets.token_hex(24)
    record = {
        "kind": "smoke_suite",
        "stamp": stamp,
        "phase": "phase3b_t1_smoke",
        "handshake_token": token,
        "start_iso": now_iso(),
        "start_epoch": t0,
    }
    BL.reserve_gpu_slot(
        led_path,
        run_id=suite_run_id,
        record=record,
        project_state_path=ps_path,
        require_running=True,
        check_gpu_apps=True,
        gpu_apps_fn=gpu_apps_fn if gpu_apps_fn is not None else BL.gpu_compute_apps,
        process_checker=process_checker,
        pid=os.getpid(),
        _allow_test_ledger_path=allow_test,
    )
    return {
        "led_path": Path(led_path),
        "ps_path": Path(ps_path),
        "allow_test": bool(allow_test),
        "suite_run_id": suite_run_id,
        "suite_token": token,
        "stamp": stamp,
        "t0": t0,
        "attempts": [],
        "popen_fn": popen_fn if popen_fn is not None else subprocess.Popen,
        "poll_s": float(poll_s),
        "cancel": {"signum": None},
        "retain_active": False,
        "accounting_failed": False,
        "pending_dir": None,
        "post_charge_hook": None,
        "exp_root": None,
    }


def close_suite_slot(ctx: dict[str, Any]) -> None:
    if ctx.get("retain_active"):
        print(
            "[P3B_SMOKE] retaining active_run ownership (accounting failure; pending charge persisted for reconciliation)",
            flush=True,
        )
        return
    try:
        BL.clear_active_run_by_id(
            ctx["led_path"], ctx["suite_run_id"], project_state_path=ctx["ps_path"],
            _allow_test_ledger_path=ctx["allow_test"],
        )
    except Exception as exc:  # noqa: BLE001
        ctx["retain_active"] = True
        print(f"[P3B_SMOKE] ledger clear_active_run failed (active_run retained): {type(exc).__name__}: {exc}", flush=True)


def _attach_parent_env(ctx: dict[str, Any], env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    out["P3B_SMOKE_PARENT_RUN_ID"] = str(ctx["suite_run_id"])
    out["P3B_SMOKE_PARENT_TOKEN"] = str(ctx["suite_token"])
    return out


def run_child_attempt(
    ctx: dict[str, Any],
    tag: str,
    cmd: list[str],
    env: dict[str, str],
    *,
    cwd: Path,
    log: Path,
    timeout_s: float = 3600.0,
    smi_sampler: bool = False,
    record_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Spawn one GPU child attempt under the suite reservation, reap on error/timeout, and charge in finally.

    R3 P0 #1: if process-group reaping raises ``ProcessGroupReapError`` (group still alive past deadline or
    group probe failed with non-ESRCH OSError), the attempt is NOT charged/closed: active_run ownership is
    retained as REAP_UNVERIFIED, a recoverable pending-charge JSON is written, further launches are blocked
    and the result carries ``reap_error`` so the caller halts with non-zero exit.
    """
    if ctx.get("halted_reason"):
        raise SmokeHalt(f"smoke suite is halted ({ctx['halted_reason']}); refusing launch of {tag}")
    ok_own, errs, _ = BL.verify_active_run_ownership(
        ctx["led_path"],
        run_id=ctx["suite_run_id"],
        handshake_token=ctx["suite_token"],
        project_state_path=ctx["ps_path"],
        consume_handshake=False,
        _allow_test_ledger_path=ctx["allow_test"],
    )
    if not ok_own:
        raise SmokeHalt("smoke suite lost ledger ownership before " + tag + ": " + " | ".join(errs))
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    attempt_id = f"{ctx['suite_run_id']}::{tag}"
    cancel = ctx.setdefault("cancel", {"signum": None})
    if cancel.get("signum") is not None:
        raise SmokeHalt(f"cancellation signal {cancel['signum']} received before spawning {tag}")
    t0 = time.time()
    proc = None
    pgid = None
    rc = None
    timed_out = False
    interrupted_signal: int | None = None
    error = None
    reap_error: str | None = None
    reap_error_exc: BL.ProcessGroupReapError | None = None
    sampler = NvidiaSmiSampler() if smi_sampler else None
    sampler_error = None
    if sampler is not None:
        sampler.start()
    smi = None
    wall = 0.0
    rec: dict[str, Any] = {}
    projection_halt: str | None = None
    try:
        with open(log, "ab") as lf:
            proc = ctx["popen_fn"](
                cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
            )
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = proc.pid
        # Publish attempt_id + child pid under the suite owner IMMEDIATELY after spawn.
        try:
            BL.update_run_slot(
                ctx["led_path"], run_id=ctx["suite_run_id"],
                updates={
                    "attempt_id": attempt_id, "pid": proc.pid, "child_pid": proc.pid,
                    "child_pid_current": proc.pid, "supervisor_pid": os.getpid(),
                    "current_attempt_tag": tag, "current_attempt_started_epoch": t0, "status": "RUNNING",
                },
                project_state_path=ctx["ps_path"], enforce_owner=True,
                _allow_test_ledger_path=ctx["allow_test"],
            )
        except Exception as pub_exc:  # noqa: BLE001
            error = f"active_run publish failed: {type(pub_exc).__name__}: {pub_exc}"
        if cancel.get("signum") is not None:
            interrupted_signal = int(cancel["signum"])
            error = f"interrupted by signal {interrupted_signal} (deferred at spawn)"
        elif error is None:
            deadline = time.monotonic() + max(0.0, float(timeout_s))
            while proc.poll() is None:
                if cancel.get("signum") is not None:
                    interrupted_signal = int(cancel["signum"])
                    error = f"interrupted by signal {interrupted_signal}"
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(ctx["poll_s"])
            if interrupted_signal is not None or timed_out:
                try:
                    rc = BL.reap_process_group(proc, pgid, grace_s=3.0)
                except BL.ProcessGroupReapError as r_exc:
                    # R4 P0 #1a: retain IMMEDIATELY before any other call; never poll fallibly in failure handler.
                    ctx["retain_active"] = True
                    ctx["accounting_failed"] = True
                    reap_error_exc = r_exc
                    reap_error = str(r_exc)
                    if rc is None:
                        rc = r_exc.leader_returncode
                    if error is None:
                        error = f"reap_unverified: {reap_error}"
            else:
                rc = proc.wait()
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, BL.ProcessGroupReapError):
            ctx["retain_active"] = True
            ctx["accounting_failed"] = True
            reap_error_exc = exc
            reap_error = str(exc)
            if rc is None:
                rc = exc.leader_returncode
            if error is None:
                error = f"reap_unverified: {reap_error}"
        elif error is None:
            error = f"{type(exc).__name__}: {exc}"
    finally:
        # Isolate sampler.finish() so a sampler error NEVER skips reaping/charging.
        if sampler is not None:
            try:
                smi = sampler.finish()
            except Exception as smi_exc:  # noqa: BLE001
                smi = None
                sampler_error = f"{type(smi_exc).__name__}: {smi_exc}"
        if proc is not None and reap_error_exc is None:
            try:
                rc2 = BL.reap_process_group(proc, pgid, grace_s=3.0)
                if rc is None:
                    rc = rc2 if rc2 is not None else rc
            except BL.ProcessGroupReapError as r_exc:
                ctx["retain_active"] = True
                ctx["accounting_failed"] = True
                reap_error_exc = r_exc
                reap_error = str(r_exc)
                if error is None:
                    error = f"reap_unverified: {reap_error}"
                if rc is None:
                    rc = r_exc.leader_returncode
            except Exception as re_exc:  # noqa: BLE001
                ctx["retain_active"] = True
                ctx["accounting_failed"] = True
                reap_error = f"{type(re_exc).__name__}: {re_exc}"
                if error is None:
                    error = f"reap failed: {reap_error}"
                if rc is None:
                    rc = getattr(re_exc, "leader_returncode", None)
        t_end = time.time()
        wall = max(0.0, t_end - t0)
        child_pid = proc.pid if proc is not None else None
        if reap_error is not None:
            status = "reap_unverified"
        elif interrupted_signal is not None:
            status = "interrupted"
        elif error is None and not timed_out and rc == 0:
            status = "completed"
        elif timed_out:
            status = "timeout"
        else:
            status = "error"
        rec = {
            "run_id": attempt_id,
            "attempt_id": attempt_id,
            "suite_run_id": ctx["suite_run_id"],
            "kind": "smoke_attempt",
            "tag": tag,
            "start_iso": now_iso(),
            "end_iso": now_iso(),
            "start_epoch": t0,
            "end_epoch": t_end,
            "wall_s": wall,
            "elapsed_s": wall,
            "exitcode": int(rc) if rc is not None else -1,
            "status": status,
            "timed_out": bool(timed_out),
            "interrupted_signal": interrupted_signal,
            "error": error,
            "reap_error": reap_error,
            "pid": child_pid,
            "pgid": pgid,
            "launcher_pid": os.getpid(),
            "log": str(log),
            "smi_memory": smi,
            "sampler_error": sampler_error,
        }
        if record_extra:
            rec.update(record_extra)
        if reap_error is not None:
            # R3 P0 #1: NEVER release ownership when the group is not confirmed gone (ESRCH).
            rec["charged"] = False
            ctx["retain_active"] = True
            ctx["accounting_failed"] = True
            ctx["halted_reason"] = f"reap_unverified:{reap_error}"
            pending_dir = ctx.get("pending_dir") or log.parent
            try:
                pending_path = BL.write_pending_charge(
                    Path(pending_dir), attempt_id, rec,
                    error=f"reap_unverified: {reap_error}",
                    owner_run_id=ctx["suite_run_id"],
                    extra={
                        "suite_run_id": ctx["suite_run_id"], "pid": child_pid, "pgid": pgid,
                        "elapsed_s": wall, "reap_error": reap_error, "active_run_retained": True,
                        "status": "REAP_UNVERIFIED",
                    },
                )
                rec["pending_charge_path"] = str(pending_path)
            except Exception as p_exc:  # noqa: BLE001
                rec["pending_charge_error"] = f"{type(p_exc).__name__}: {p_exc}"
            try:
                BL.update_run_slot(
                    ctx["led_path"], run_id=ctx["suite_run_id"],
                    updates={
                        "status": "REAP_UNVERIFIED", "attempt_id": attempt_id,
                        "pid": child_pid, "child_pid": child_pid, "pgid": pgid,
                        "reap_error": reap_error, "pending_charge_path": rec.get("pending_charge_path"),
                        "validation_ok": False,
                    },
                    project_state_path=ctx["ps_path"], enforce_owner=True,
                    _allow_test_ledger_path=ctx["allow_test"],
                )
            except Exception:  # noqa: BLE001
                pass
            print(
                f"[P3B_SMOKE] CRITICAL reap unverified for {attempt_id} (active_run retained, further launches blocked): {reap_error}",
                flush=True,
            )
            ctx["attempts"].append(rec)
        else:
            rec["charged"] = True
            try:
                BL.append_run(
                    ctx["led_path"], rec, project_state_path=ctx["ps_path"],
                    clear_active=False, expected_owner_run_id=ctx["suite_run_id"],
                    _allow_test_ledger_path=ctx["allow_test"],
                )
            except Exception as fin_exc:  # noqa: BLE001
                rec["charged"] = False
                rec["ledger_error"] = f"{type(fin_exc).__name__}: {fin_exc}"
                ctx["retain_active"] = True
                ctx["accounting_failed"] = True
                ctx["halted_reason"] = f"accounting_error:{rec['ledger_error']}"
                pending_dir = ctx.get("pending_dir") or log.parent
                try:
                    pending_path = BL.write_pending_charge(
                        Path(pending_dir), attempt_id, rec, error=f"ledger_append_failed: {type(fin_exc).__name__}: {fin_exc}",
                        owner_run_id=ctx["suite_run_id"],
                        extra={"suite_run_id": ctx["suite_run_id"], "pid": child_pid, "pgid": pgid, "active_run_retained": True},
                    )
                    rec["pending_charge_path"] = str(pending_path)
                except Exception as p_exc:  # noqa: BLE001
                    rec["pending_charge_error"] = f"{type(p_exc).__name__}: {p_exc}"
                try:
                    BL.update_run_slot(
                        ctx["led_path"], run_id=ctx["suite_run_id"],
                        updates={
                            "status": "ACCOUNTING_ERROR", "attempt_id": attempt_id, "child_pid": child_pid,
                            "pending_charge_path": rec.get("pending_charge_path"),
                            "accounting_error": rec["ledger_error"], "validation_ok": False,
                        },
                        project_state_path=ctx["ps_path"], enforce_owner=True,
                        _allow_test_ledger_path=ctx["allow_test"],
                    )
                except Exception:  # noqa: BLE001
                    pass
                print(f"[P3B_SMOKE] CRITICAL charge failure for {attempt_id}: {rec['ledger_error']}", flush=True)
            ctx["attempts"].append(rec)
            hook = ctx.get("post_charge_hook")
            if callable(hook) and rec.get("charged"):
                try:
                    hook(tag, rec)
                except Exception as he:  # noqa: BLE001
                    projection_halt = f"{type(he).__name__}: {he}"
    return {
        "tag": tag,
        "attempt_id": attempt_id,
        "returncode": rc,
        "wall_s": wall,
        "timed_out": timed_out,
        "interrupted_signal": interrupted_signal,
        "error": error,
        "reap_error": reap_error,
        "pid": proc.pid if proc is not None else None,
        "pgid": pgid,
        "log": str(log),
        "smi_memory": smi,
        "sampler_error": sampler_error,
        "charged": bool(rec.get("charged")),
        "pending_charge_path": rec.get("pending_charge_path"),
        "projection_halt": projection_halt,
        "record": rec,
    }


def run_training_cli(
    *,
    ctx: dict[str, Any],
    tag: str,
    seed: int,
    aux_weight: float,
    num_envs: int,
    max_iters: int,
    exp_dir: Path,
    passive_dir: Path,
    log_path: Path,
    resume_dir: Path | None = None,
    resume_ckpt: str | None = None,
    save_interval: int = 1000,
    timeout_s: float = 7200.0,
    allow_existing_exp_dir: Path | None = None,
) -> dict[str, Any]:
    """Launch the original train_on_dataset CLI under the hook-enabled smoke profile, charged via ``ctx``.

    The first 15-iter experiment directory is created exclusively (``exist_ok=False``); reuse is allowed
    ONLY for the verified reload step via ``allow_existing_exp_dir=<same verified exp dir>``.
    """
    exp_dir = Path(exp_dir)
    passive_dir = Path(passive_dir)
    log_path = Path(log_path)
    exp_root = Path(ctx["exp_root"]) if ctx.get("exp_root") is not None else exp_dir.parent
    ok_cont, cont_err = BL.validate_smoke_expdir_containment(exp_dir, smoke_exp_root=exp_root)
    if not ok_cont:
        raise SmokeHalt(f"experiment dir containment refused for {tag}: {cont_err}")
    if os.path.lexists(exp_dir):
        if (
            allow_existing_exp_dir is None
            or exp_dir.resolve() != Path(allow_existing_exp_dir).resolve()
            or not exp_dir.is_dir()
        ):
            raise SmokeHalt(f"fresh experiment dir required (exclusive mkdir) for {tag}: {exp_dir}")
    else:
        exp_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            exp_dir.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise SmokeHalt(f"experiment dir creation not exclusive for {tag}: {exp_dir}") from exc
    if os.path.lexists(passive_dir):
        raise SmokeHalt(f"fresh passive dir required for {tag}: {passive_dir}")
    passive_dir.mkdir(parents=True, exist_ok=False)
    cli = [
        sys.executable, "-u", "-m", "instinct_mj.scripts.acp.train_on_dataset", TASK,
        "--num-envs", str(num_envs), "--device", "cuda:0",
        "--agent.seed", str(seed), "--agent.max-iterations", str(max_iters),
        "--agent.wm-only-iters", "500", "--agent.save-interval", str(save_interval),
        "--agent.log-interval", "10", "--agent.wm-batch", str(num_envs),
        "--agent.wm-batches", "10", "--agent.pi-batch", str(num_envs),
    ]
    if aux_weight != 0.0:
        cli += ["--agent.aux-height-weight", f"{aux_weight}"]
    if resume_ckpt:
        assert resume_dir is not None
        cli += ["--agent.resume", "True", "--agent.load-run", str(resume_dir), "--agent.load-checkpoint", resume_ckpt]
    env = _child_env(
        aux_weight, passive_dir, hook=True, seed=seed, profile="smoke", envs=num_envs, max_iters=max_iters,
        ledger_path=ctx["led_path"], project_state_path=ctx["ps_path"], allow_test_ledger=ctx["allow_test"],
        extra={"P3B_SMOKE_SEED": str(seed), "P1B_TAG": f"P3B_SMOKE_{tag.upper()}"},
    )
    env = _attach_parent_env(ctx, env)
    res = run_child_attempt(
        ctx, tag, cli, env, cwd=exp_dir, log=log_path, timeout_s=timeout_s, smi_sampler=True,
        record_extra={
            "mode": "train_cli", "seed": int(seed), "aux_height_weight": float(aux_weight),
            "max_iters": int(max_iters), "exp_dir": str(exp_dir), "resume_ckpt": resume_ckpt,
        },
    )
    res["passive_dir"] = str(passive_dir)
    res["exp_dir"] = str(exp_dir)
    res["train_log"] = str(log_path)
    return res


def _find_run_dir(exp_dir: Path) -> Path | None:
    base = exp_dir / "logs/instinct_rl/g1AcpDepthTrackV1"
    if not base.is_dir():
        return None
    dirs = sorted([d for d in base.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime)
    return dirs[-1] if dirs else None


def _load_summary(passive_dir: Path) -> dict[str, Any]:
    p = passive_dir / "summary.json"
    return load_json(p) if p.is_file() else {}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _budget_projection(
    measured_smoke_s: float,
    incremental_iter_s: float = 0.0,
    aux_scan_ms: float | None = None,
    *,
    incremental_wm_step_s: float | None = None,
    fixed_startup_refill_s: float = 0.0,
    measured_smoke_and_controls_s: float | None = None,
    prior_phase3b_charges_s: float = 0.0,
    scan_included_in_step: bool = False,
    n_iters: float = 8000.0,
    wm_steps_per_iter: float = 10.0,
    contingency_frac: float = 0.25,
) -> dict[str, Any]:
    """Steady-state Stage 3-1 GPU budget projection (D #8 / R2).

    Only the measured steady-state incremental 10-step WM cost per iteration is applied across
    2 seeds x 4000 iterations on top of the historical full-stage B42-D/B43-D baselines; startup/
    compile/save costs are NEVER multiplied by 8000/15.  Fixed startup/refill, prior Phase 3B
    ledger charges (unique run_id once) and already-charged smoke/control attempts are added ONCE.
    If ``scan_included_in_step`` is False and ``aux_scan_ms`` is given, the measured per-WM-step
    target-scan cost is added once per WM step (production-matched timing sets this True because
    the timed aux=1.0 step includes aux_height_tgt generation).
    """
    hist_train = sum(HIST_TRAIN_SEGS_S.values())
    if incremental_wm_step_s is not None:
        inc_step = max(0.0, float(incremental_wm_step_s))
        incremental_iter_effective = inc_step * float(wm_steps_per_iter)
    else:
        inc_step = None
        incremental_iter_effective = 0.0  # legacy average inflation (startup/15) is NOT propagated
    scan_step_s = 0.0
    if aux_scan_ms is not None and not scan_included_in_step:
        scan_step_s = max(0.0, float(aux_scan_ms)) / 1000.0
    scan_train_s = float(n_iters) * float(wm_steps_per_iter) * scan_step_s
    incremental_train_s = float(n_iters) * incremental_iter_effective + scan_train_s
    projected_train = hist_train + incremental_train_s
    projected_evals = 10.0 * HIST_EVAL_FINAL_S + 2.0 * HIST_EVAL_MID_S
    measured_once = float(measured_smoke_and_controls_s if measured_smoke_and_controls_s is not None else measured_smoke_s)
    fixed_s = max(0.0, float(fixed_startup_refill_s))
    prior_s = max(0.0, float(prior_phase3b_charges_s))
    base_total = projected_train + projected_evals + fixed_s + measured_once + prior_s
    contingency = float(contingency_frac) * (projected_train + projected_evals + fixed_s)
    total_incl = base_total + contingency
    base_h = base_total / 3600.0
    incl_h = total_incl / 3600.0
    proj = {
        "historical_train_two_seeds_s": hist_train,
        "historical_train_two_seeds_h": hist_train / 3600.0,
        "incremental_wm_step_s": inc_step,
        "incremental_10step_per_iter_s": incremental_iter_effective,
        "incremental_train_s": incremental_train_s,
        "aux_scan_ms_fixed_batch": aux_scan_ms,
        "aux_scan_per_wm_step_s": scan_step_s,
        "aux_scan_train_s": scan_train_s,
        "scan_included_in_step": bool(scan_included_in_step),
        "legacy_incremental_iter_s_ignored": float(incremental_iter_s),
        "projected_training_s": projected_train,
        "projected_evals_s": projected_evals,
        "fixed_startup_refill_s": fixed_s,
        "prior_phase3b_charges_s": prior_s,
        "measured_smoke_and_controls_s_once": measured_once,
        "measured_smoke_s": float(measured_smoke_s),
        "contingency_25pct_s": contingency,
        "stage3_1_projected_total_before_contingency_s": base_total,
        "stage3_1_projected_total_before_contingency_gpu_h": base_h,
        "stage3_1_projected_total_gpu_h": base_h,
        "stage3_1_projected_total_incl_contingency_gpu_h": incl_h,
        "stage3_1_planning_line_gpu_h": 9.0,
        "advisory_only": True,
        "no_auto_shutdown": True,
        "obsolete_20h_rental_cap_enforced": False,
    }
    proj["planning_line_check"] = {
        "stage3_1_planning_line_exceeded": bool(incl_h > 9.0 or base_h > 9.0),
        "reference_projected_gpu_h": incl_h,
        "before_contingency_gpu_h": base_h,
        "stage3_1_planning_line_gpu_h": 9.0,
        "advisory_only": True,
        "note": "halt and flag for coordinator review if steady-state projection > 9.0 GPU-h; no auto-shutdown",
    }
    return proj


def _load_fresh_json(path, *, not_before: float, identity: dict[str, Any], required_keys: tuple[str, ...] = ()) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise SmokeHalt(f"expected child JSON missing: {p}")
    st = p.stat()
    if st.st_size <= 0:
        raise SmokeHalt(f"child JSON empty: {p}")
    if st.st_mtime < not_before - 2.0:
        raise SmokeHalt(f"stale child JSON (mtime {st.st_mtime:.3f} < {not_before - 2.0:.3f}): {p}")
    try:
        data = load_json(p)
    except Exception as exc:  # noqa: BLE001
        raise SmokeHalt(f"unreadable child JSON {p}: {type(exc).__name__}: {exc}")
    if not isinstance(data, dict):
        raise SmokeHalt(f"child JSON not a dict: {p}")
    bad = {}
    for k, v in identity.items():
        if k not in data or data.get(k) != v:
            bad[k] = {"expected": v, "got": data.get(k, "<MISSING>")}
    if bad:
        raise SmokeHalt(f"child JSON identity mismatch in {p}: {bad}")
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise SmokeHalt(f"child JSON {p} missing required keys {missing}")
    return data


def _require_child_ok(res: dict[str, Any], tag: str) -> None:
    if res.get("reap_error"):
        raise SmokeHalt(
            f"child {tag} process-group reap unverified (active_run retained, pending charge persisted): {res['reap_error']}"
        )
    if res.get("projection_halt"):
        raise SmokeHalt(f"child {tag} halted on budget projection: {res['projection_halt']}")
    if res.get("error") or res.get("timed_out") or res.get("interrupted_signal") is not None or res.get("returncode") != 0:
        raise SmokeHalt(
            f"child {tag} failed: rc={res.get('returncode')} timed_out={res.get('timed_out')} "
            f"interrupted={res.get('interrupted_signal')} error={res.get('error')}"
        )
    if not res.get("charged"):
        raise SmokeHalt(
            f"child {tag} attempt was not charged to ledger (pending charge: {res.get('pending_charge_path')}): "
            f"{res.get('record', {}).get('ledger_error')}"
        )


def _json_nonfinite_paths(obj: Any, prefix: str = "") -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_json_nonfinite_paths(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(_json_nonfinite_paths(v, f"{prefix}[{i}]"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            out.append(prefix or "<root>")
    return out


def _write_smoke_report_md(out_root: Path, report: dict[str, Any], *, failed: bool) -> Path:
    name = "t1_smoke_report_FAILED.md" if failed else "t1_smoke_report.md"
    path = out_root / name
    lines = [
        f"# Phase 3B T1 Smoke Report ({'FAILED' if failed else 'COMPLETE'})",
        "",
        f"- generated_at: {report.get('generated_at')}",
        f"- out_root: {report.get('out_root')}",
        f"- ok: {report.get('ok')}",
        f"- status: {report.get('status')}",
        f"- failure_reason: {report.get('failure_reason')}",
        "",
        "## Checks",
    ]
    for k, v in (report.get("checks") or {}).items():
        lines.append(f"- {k}: ok={v.get('ok') if isinstance(v, dict) else v}")
    proj = report.get("budget_projection") or {}
    lines += [
        "",
        "## Budget projection",
        f"- stage3_1_projected_total_gpu_h: {proj.get('stage3_1_projected_total_gpu_h')}",
        f"- stage3_1_projected_total_incl_contingency_gpu_h: {proj.get('stage3_1_projected_total_incl_contingency_gpu_h')}",
        f"- planning_line_exceeded: {(proj.get('planning_line_check') or {}).get('stage3_1_planning_line_exceeded')}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _persist_smoke_report(out_root: Path, report: dict[str, Any]) -> None:
    ok = bool(report.get("ok"))
    json_name = "t1_smoke_report.json" if ok else "t1_smoke_report_FAILED.json"
    try:
        atomic_json(out_root / json_name, report)
    except Exception as exc:  # noqa: BLE001
        print(f"[P3B_SMOKE] failed to persist {json_name}: {exc}", flush=True)
    try:
        _write_smoke_report_md(out_root, report, failed=not ok)
    except Exception as exc:  # noqa: BLE001
        print(f"[P3B_SMOKE] failed to persist markdown report: {exc}", flush=True)


def _validate_training_summary(summary: dict[str, Any], *, max_iters: int, expected_wm_ok: int, expected_calls: int = 150) -> list[str]:
    errs: list[str] = []
    if not isinstance(summary, dict) or not summary:
        return ["summary missing/empty"]
    if summary.get("status") != "completed":
        errs.append(f"status={summary.get('status')!r} != 'completed'")
    if summary.get("error") not in (None, ""):
        errs.append(f"error={summary.get('error')!r}")
    if summary.get("interrupt") is not None:
        errs.append(f"interrupt={summary.get('interrupt')!r}")
    if summary.get("hook_profile") != "smoke":
        errs.append(f"hook_profile={summary.get('hook_profile')!r} != 'smoke'")
    counts = summary.get("counts") or {}
    for k, exp in (
        ("wm_ok", expected_wm_ok), ("wm_calls", expected_wm_ok), ("wm_skipped", 0),
        ("policy_calls", 0), ("wm_full_finite_checks", expected_wm_ok),
    ):
        if int(counts.get(k, -999)) != exp:
            errs.append(f"counts.{k}={counts.get(k)!r} != {exp}")
    acc = summary.get("ac_actor_end_unchanged")
    if not isinstance(acc, dict) or acc.get("ok") is not True or acc.get("applicable") is not True:
        errs.append(f"ac_actor_end_unchanged={acc!r}")
    else:
        if (
            int(acc.get("changed_numel", -1)) != 0
            or float(acc.get("delta_max_abs", -1.0)) != 0.0
            or acc.get("delta_all_finite") is not True
        ):
            errs.append(f"ac_actor_end_unchanged fields invalid: {acc}")
    gs = summary.get("graph_stats")
    if not isinstance(gs, dict):
        errs.append(f"graph_stats missing: {gs!r}")
    else:
        if int(gs.get("calls", -1)) != expected_calls:
            errs.append(f"graph_stats.calls={gs.get('calls')!r} != {expected_calls}")
        if int(gs.get("warmup_calls", -1)) != 3:
            errs.append(f"graph_stats.warmup_calls={gs.get('warmup_calls')!r} != 3")
        if int(gs.get("capture_calls", -1)) != 1:
            errs.append(f"graph_stats.capture_calls={gs.get('capture_calls')!r} != 1")
        if gs.get("capture_call_indices") != [4]:
            errs.append(f"graph_stats.capture_call_indices={gs.get('capture_call_indices')!r} != [4]")
        exp_replays = expected_calls - 4
        if int(gs.get("replay_calls", -1)) != exp_replays:
            errs.append(f"graph_stats.replay_calls={gs.get('replay_calls')!r} != {exp_replays}")
        if gs.get("replay_call_indices") != list(range(5, expected_calls + 1)):
            errs.append(f"graph_stats.replay_call_indices mismatch (len={len(gs.get('replay_call_indices') or [])})")
        if int(gs.get("num_captures", -1)) != 1 or int(gs.get("max_num_captures", -1)) != 1:
            errs.append(f"graph_stats.num_captures={gs.get('num_captures')!r}/{gs.get('max_num_captures')!r} != 1")
        if gs.get("graph_exists_after") is not True:
            errs.append("graph_stats.graph_exists_after not True")
        if int(gs.get("fallback_calls", -1)) != 0:
            errs.append(f"graph_stats.fallback_calls={gs.get('fallback_calls')!r} != 0")
        if (gs.get("warmup_left_trace") or [])[:4] != [3, 2, 1, 0]:
            errs.append(f"graph_stats.warmup_left_trace[:4]={gs.get('warmup_left_trace')!r} != [3,2,1,0]")
    return errs


def _validate_checkpoint_pair(
    model_p, side_p, *, expected_iter: int, expected_seed: int, expected_aux: float, fresh_after: float | None = None
) -> dict[str, Any]:
    import torch

    errs: list[str] = []
    info: dict[str, Any] = {}
    for label, p in (("model", Path(model_p)), ("sidecar", Path(side_p))):
        if not p.is_file():
            errs.append(f"{label} missing: {p}")
            continue
        st = p.stat()
        if st.st_size <= 0:
            errs.append(f"{label} empty: {p}")
        if fresh_after is not None and st.st_mtime < fresh_after - 2.0:
            errs.append(f"{label} not freshly written: mtime {st.st_mtime:.3f} < {fresh_after - 2.0:.3f}")
        info[f"{label}_bytes"] = int(st.st_size)
        info[f"{label}_sha256"] = sha256_file(p)
        info[f"{label}_path"] = str(p)
    if not errs:
        try:
            mck = torch.load(model_p, map_location="cpu", weights_only=False)
            sck = torch.load(side_p, map_location="cpu", weights_only=False)
            if not isinstance(mck, dict) or int(mck.get("iter", -1)) != int(expected_iter):
                errs.append(f"model iter={mck.get('iter') if isinstance(mck, dict) else type(mck).__name__} != {expected_iter}")
            if not isinstance(sck, dict):
                errs.append("sidecar not a dict")
            else:
                if int(sck.get("iteration", -1)) != int(expected_iter):
                    errs.append(f"sidecar iteration={sck.get('iteration')!r} != {expected_iter}")
                for k in ("wm", "opt_wm", "latent_dec", "height_head"):
                    if k not in sck or sck[k] is None:
                        errs.append(f"sidecar missing {k}")
                cfg = sck.get("cfg") if isinstance(sck.get("cfg"), dict) else {}
                if abs(float(cfg.get("aux_height_weight", -1.0)) - float(expected_aux)) > 1e-12:
                    errs.append(f"sidecar cfg aux_height_weight={cfg.get('aux_height_weight')!r} != {expected_aux}")
                if int(cfg.get("seed", -1)) != int(expected_seed):
                    errs.append(f"sidecar cfg seed={cfg.get('seed')!r} != {expected_seed}")
                hh = sck.get("height_head")
                if (
                    not isinstance(hh, dict)
                    or set(hh.keys()) != set(AUX_HEAD_KEYS)
                    or sum(int(v.numel()) for v in hh.values() if torch.is_tensor(v)) != AUX_HEAD_PARAM_COUNT
                ):
                    errs.append("sidecar height_head keys/param count invalid")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"cannot load checkpoint pair: {type(exc).__name__}: {exc}")
    return {"ok": len(errs) == 0, "errors": errs, **info}


def run_all(args, *, _ledger_path_override=None, _project_state_override=None, _allow_test_ledger_path: bool = False,
            _smoke_root_override=None, _smoke_exp_root_override=None, _popen_fn=subprocess.Popen,
            _gpu_apps_fn=None, _process_checker=None, _poll_s: float = 0.05,
            _test_parity_child_cmd: list[str] | None = None) -> int:
    stamp = args.stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    ok_stamp, stamp_err = BL.validate_smoke_stamp(stamp)
    if not ok_stamp:
        print(f"[P3B_SMOKE] REFUSE: {stamp_err}", flush=True)
        return 3
    smoke_root = Path(_smoke_root_override) if _smoke_root_override is not None else Path(BL.SMOKE_ROOT)
    smoke_exp_root = Path(_smoke_exp_root_override) if _smoke_exp_root_override is not None else Path(BL.SMOKE_EXP_ROOT)
    for rlabel, rpath in (("SMOKE_ROOT", smoke_root), ("SMOKE_EXP_ROOT", smoke_exp_root)):
        ok_sym, sym_err = BL.check_no_symlink_components(rpath, stop_at=BL.ROOT)
        if not ok_sym:
            print(f"[P3B_SMOKE] REFUSE: {rlabel} {sym_err}", flush=True)
            return 3
    out_root_lexical = smoke_root / f"run_{stamp}"
    if os.path.lexists(out_root_lexical):
        print(f"[P3B_SMOKE] REFUSE: output root already exists (fresh run dir required): {out_root_lexical}", flush=True)
        return 3
    ok_out, out_err = BL.validate_smoke_outdir_containment(out_root_lexical, smoke_root=smoke_root)
    if not ok_out:
        print(f"[P3B_SMOKE] REFUSE: {out_err}", flush=True)
        return 3
    for name_ in ("probe_envs", "graph_envs", "diag_envs"):
        if int(getattr(args, name_)) != 128:
            print(f"[P3B_SMOKE] REFUSE: hook probe profile locks {name_}=128, got {getattr(args, name_)}", flush=True)
            return 3
    smoke_root.mkdir(parents=True, exist_ok=True)
    smoke_exp_root.mkdir(parents=True, exist_ok=True)
    out_root = out_root_lexical.resolve()
    ok_res, res_err = BL.check_contained_path(out_root, smoke_root.resolve(), allow_equal=False)
    if not ok_res:
        print(f"[P3B_SMOKE] REFUSE: {res_err}", flush=True)
        return 3
    try:
        out_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"[P3B_SMOKE] REFUSE: output root already exists: {out_root}", flush=True)
        return 3
    report: dict[str, Any] = {
        "schema_version": "phase3b_t1_smoke_report_v2",
        "generated_at": now_iso(),
        "out_root": str(out_root),
        "phase": "phase3b_t1_smoke",
        "checks": {},
        "ok": False,
        "status": "running",
        "failure_reason": None,
        "pid": os.getpid(),
    }
    t_all = time.time()
    script = str(Path(__file__).resolve())
    led_path = Path(_ledger_path_override) if _ledger_path_override is not None else DEFAULT_LEDGER
    ps_path = Path(_project_state_override) if _project_state_override is not None else PROJECT_STATE

    # P0 #1 / R2: supervisor SIGTERM/SIGINT deferred cancellation; handlers stay active through cleanup.
    cancel = {"signum": None}
    old_supervisor_handlers: dict[int, Any] = {}

    def _on_supervisor_signal(signum, frame):
        if cancel["signum"] is None:
            cancel["signum"] = int(signum)
            print(
                f"[P3B_SMOKE] signal {signum} received: deferred cancellation (handler active through reaping/charging/report)",
                flush=True,
            )

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_supervisor_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_supervisor_signal)
        except Exception:  # noqa: BLE001
            pass

    def _restore_supervisor_handlers() -> None:
        for sig, h in old_supervisor_handlers.items():
            try:
                signal.signal(sig, h)
            except Exception:  # noqa: BLE001
                pass

    # R2 P1 #9: same pinned repo + exact SHA-256 allowlist guard BEFORE ledger reservation.
    repo_errs = check_pinned_repos_clean()
    if repo_errs:
        report["failure_reason"] = "pinned repository guard refused: " + " | ".join(repo_errs)
        report["status"] = "refused"
        report["finished_at"] = now_iso()
        report["timings"] = {"total_smoke_wall_s": time.time() - t_all}
        _persist_smoke_report(out_root, report)
        _restore_supervisor_handlers()
        print(f"[P3B_SMOKE] REFUSE: {report['failure_reason']}", flush=True)
        return 3
    try:
        ctx = reserve_suite_slot(
            led_path, ps_path, stamp,
            gpu_apps_fn=(_gpu_apps_fn if _gpu_apps_fn is not None else BL.gpu_compute_apps),
            process_checker=(_process_checker if _process_checker is not None else scan_training_procs),
            allow_test=_allow_test_ledger_path,
            popen_fn=_popen_fn,
            poll_s=_poll_s,
        )
    except Exception as exc:  # noqa: BLE001
        report["failure_reason"] = f"ledger reservation refused: {type(exc).__name__}: {exc}"
        report["status"] = "refused"
        report["finished_at"] = now_iso()
        report["timings"] = {"total_smoke_wall_s": time.time() - t_all}
        _persist_smoke_report(out_root, report)
        _restore_supervisor_handlers()
        print(f"[P3B_SMOKE] REFUSE: {report['failure_reason']}", flush=True)
        return 3
    ctx["cancel"] = cancel
    ctx["pending_dir"] = out_root
    ctx["exp_root"] = smoke_exp_root.resolve()

    steady_step: dict[str, Any] = {}
    fixed_startup_refill_s = 0.0
    fixed_startup_per_run_s: float | None = None
    scan_ms: float | None = None
    failure_reason: str | None = None
    total_wall = 0.0

    def _prior_charges_s() -> float:
        # R3 P1 #8: NEVER swallow prior-ledger read/sum errors into 0.0 (unknown prior usage must halt).
        led = BL.load_ledger(
            ctx["led_path"], project_state_path=ctx["ps_path"], _allow_test_ledger_path=ctx["allow_test"]
        )
        exclude = {str(a.get("run_id")) for a in ctx.get("attempts", []) if a.get("run_id")}
        if ctx.get("suite_run_id"):
            exclude.add(str(ctx["suite_run_id"]))
        return float(
            BL.sum_unique_ledger_charges(led, exclude_run_ids=exclude, exclude_suite_run_id=ctx.get("suite_run_id"))["total_s"]
        )

    def _charged_seconds() -> float:
        return float(sum(float(a.get("wall_s", 0.0)) for a in ctx["attempts"]))

    def _projection_now(*, final: bool = False) -> dict[str, Any]:
        inc_step = steady_step.get("incremental_step_s") if steady_step else None
        charged = _charged_seconds()
        wall_now = time.time() - t_all
        return _budget_projection(
            wall_now if final else charged,
            0.0,
            scan_ms,
            incremental_wm_step_s=inc_step,
            fixed_startup_refill_s=fixed_startup_refill_s,
            measured_smoke_and_controls_s=charged,
            prior_phase3b_charges_s=_prior_charges_s(),
            scan_included_in_step=True,
        )

    def _check_projection_boundary(label: str) -> None:
        proj = _projection_now(final=False)
        proj["boundary"] = label
        report["budget_projection"] = proj
        if proj["planning_line_check"]["stage3_1_planning_line_exceeded"]:
            raise SmokeHalt(
                f"steady-state Stage 3-1 projection {proj['stage3_1_projected_total_incl_contingency_gpu_h']:.3f} GPU-h "
                f"(before contingency {proj['stage3_1_projected_total_gpu_h']:.3f}) exceeded 9.0 GPU-h at boundary {label}"
            )

    def _post_charge_review(tag: str, rec: dict[str, Any]) -> None:
        proj = _projection_now(final=False)
        proj["boundary"] = f"post_charge:{tag}"
        report["budget_projection"] = proj
        if proj["planning_line_check"]["stage3_1_planning_line_exceeded"]:
            raise SmokeHalt(
                f"budget projection exceeded after charge {tag}: "
                f"{proj['stage3_1_projected_total_incl_contingency_gpu_h']:.3f} GPU-h incl contingency "
                f"(base {proj['stage3_1_projected_total_gpu_h']:.3f}) > 9.0"
            )

    ctx["post_charge_hook"] = _post_charge_review

    try:
        _check_projection_boundary("pre_launch")
        # ---------------- 1. Matched controls parity (seeds 42 and 43; redesigned Check 1) ----------------
        parity: dict[str, Any] = {}
        parity_ok = True
        steady_by_seed: dict[str, float | None] = {}
        parity_required_keys = (
            "pre_setup_rng", "post_setup_rng", "post_setup", "post_setup_finite", "post_setup_all_finite",
            "post_reset", "post_reset_finite", "post_reset_all_finite",
            "passive_pre_bins_resets_sha256", "height_head_spec", "effective_settings",
            "t0_pre_step", "native_trace", "trace_validation", "trace_instrumentation",
            "wrapper_restoration_verified", "trace_substep_count_errors",
            "post_warmup_rng", "post_warmup_norm_state", "warmup",
            "before_sampling_rng", "after_sampling_rng", "eligibility", "sample", "sample_fields",
            "depth_stacks", "sample_positions", "sampling_isolation", "shared_replay",
            "canonical_snapshot_manifest", "canonical_timing_batch_sha256",
            "post_update_unchanged", "steady_wm_step", "ok",
        )
        expected_head_shapes = {
            "0.weight": [128, 64], "0.bias": [128], "2.weight": [63, 128], "2.bias": [63],
        }

        def _validate_child_common(tag: str, data: dict[str, Any], aux: float) -> list[str]:
            errs: list[str] = []
            hs = data.get("height_head_spec")
            if aux == 0.0:
                if hs is not None:
                    errs.append(f"{tag}:height_head_spec_present_on_control")
            else:
                if not isinstance(hs, dict) or set(hs.keys()) != set(AUX_HEAD_KEYS):
                    errs.append(f"{tag}:height_head_spec_keys")
                else:
                    total = 0
                    for k in AUX_HEAD_KEYS:
                        spec = hs.get(k) or {}
                        if spec.get("shape") != expected_head_shapes[k] or spec.get("dtype") != "torch.float32":
                            errs.append(f"{tag}:height_head_spec_shape:{k}:{spec}")
                        total += int(spec.get("numel", 0))
                    if total != AUX_HEAD_PARAM_COUNT:
                        errs.append(f"{tag}:height_head_spec_numel={total}")
            es = data.get("effective_settings") or {}
            needed_settings = (
                "seed", "num_envs", "warmup_steps", "wm_batch", "wm_batches", "pi_batch", "wm_window",
                "latent_windows", "latent_recon_images", "buffer_steps", "cuda_graph_wm", "cuda_graph_policy",
                "compile", "compile_policy", "norm_after_collect", "has_depth", "depth_spec",
                "buffer_depth_spec", "action_noise_std",
            )
            for sk in needed_settings:
                if sk not in es:
                    errs.append(f"{tag}:effective_settings_missing:{sk}")
            if es.get("seed") != int(data.get("seed", -1)) or es.get("aux_height_weight") != float(aux):
                errs.append(f"{tag}:effective_settings_seed_or_aux")
            if es.get("warmup_steps") != PARITY_TRACE_STEPS:
                errs.append(f"{tag}:warmup_steps!=64:{es.get('warmup_steps')}")
            if data.get("passive_pre_bins_resets_sha256") in (None, ""):
                errs.append(f"{tag}:passive_pre_bins_resets_sha256_missing")
            inst = data.get("trace_instrumentation") or {}
            if inst.get("trace_validation_ok") is not True:
                errs.append(f"{tag}:trace_validation_failed:{inst.get('trace_missing_fields')}")
            if inst.get("nonfinite_states"):
                errs.append(f"{tag}:nonfinite_states:{inst.get('nonfinite_states')[:5]}")
            if inst.get("order_errors") or inst.get("extra_errors"):
                errs.append(f"{tag}:trace_order_or_extra_errors")
            if int(inst.get("raw_physics_steps_present", 0)) != PARITY_TRACE_STEPS:
                errs.append(f"{tag}:raw_physics_steps={inst.get('raw_physics_steps_present')}")
            if int(inst.get("steps_recorded", 0)) != PARITY_TRACE_STEPS:
                errs.append(f"{tag}:steps_recorded={inst.get('steps_recorded')}")
            errs.extend(f"{tag}:{e}" for e in validate_post_setup_schema(data, aux))
            errs.extend(f"{tag}:{e}" for e in validate_post_reset_schema(data))
            if data.get("wrapper_restoration_verified") is not True:
                errs.append(f"{tag}:wrapper_restoration_verified_not_true")
            if data.get("trace_substep_count_errors"):
                errs.append(f"{tag}:trace_substep_count_errors:{data.get('trace_substep_count_errors')[:3]}")
            if inst.get("height_head_hook_removed") is not True:
                errs.append(f"{tag}:height_head_hook_removed_not_true")
            if inst.get("wrapper_restoration_verified") is not True:
                errs.append(f"{tag}:trace_inst_wrapper_restoration_false")
            if inst.get("solver_evidence_valid") is not True:
                errs.append(f"{tag}:trace_inst_solver_evidence_invalid:{inst.get('solver_evidence_errors')}")
            cts = data.get("canonical_timing_batch_sha256")
            if not _is_hex64(cts):
                errs.append(f"{tag}:canonical_timing_batch_sha256_invalid")
            return errs

        def _spawn_parity(role_key: str, aux: float, tag: str, role: str, suffix: str = "", extra_env: dict[str, str] | None = None):
            outp = out_root / f"{tag}.json"
            passive = out_root / f"{tag}_passive"
            extra = {"P3B_SMOKE_SEED": str(seed), "P1B_TAG": f"P3B_SMOKE_PARITY_S{seed}_A{int(aux)}"}
            if extra_env:
                extra.update(extra_env)
            env = _child_env(
                aux, passive, hook=True, seed=seed, profile="smoke", envs=1024, max_iters=15,
                ledger_path=ctx["led_path"], project_state_path=ctx["ps_path"], allow_test_ledger=ctx["allow_test"],
                extra=extra,
            )
            env = _attach_parent_env(ctx, env)
            if _test_parity_child_cmd is not None:
                parity_cmd = list(_test_parity_child_cmd)
            else:
                parity_cmd = [
                    sys.executable, "-u", script, "--child-parity", "--seed", str(seed),
                    "--aux-weight", str(aux), "--num-envs", "1024", "--out", str(outp),
                    "--parity-role", role, "--snapshot-suffix", suffix,
                ]
            res = run_child_attempt(
                ctx, tag, parity_cmd, env, cwd=ROOT, log=out_root / f"{tag}.log", timeout_s=5400.0,
                record_extra={"mode": "parity", "seed": seed, "aux_height_weight": aux,
                              "parity_role": role, "snapshot_suffix": suffix},
            )
            _require_child_ok(res, tag)
            data = _load_fresh_json(
                outp, not_before=float(res["record"]["start_epoch"]),
                identity={"mode": "parity", "seed": seed, "aux_height_weight": aux},
                required_keys=parity_required_keys,
            )
            if data.get("pid") != res.get("pid"):
                raise SmokeHalt(f"{tag} child pid mismatch: data={data.get('pid')} run={res.get('pid')}")
            if data.get("ok") is not True:
                raise SmokeHalt(f"{tag} child reported ok != True")
            if data.get("parity_role") != role:
                raise SmokeHalt(f"{tag} parity_role mismatch: {data.get('parity_role')!r} != {role!r}")
            pre_bins = passive / "pre_bins_resets.json"
            actual_sha = sha256_file(pre_bins) if pre_bins.is_file() else None
            if actual_sha is None or data.get("passive_pre_bins_resets_sha256") != actual_sha:
                raise SmokeHalt(
                    f"{tag} passive pre_bins_resets.json SHA mismatch: actual={actual_sha} "
                    f"recorded={data.get('passive_pre_bins_resets_sha256')}"
                )
            common_errs = _validate_child_common(tag, data, aux)
            if common_errs:
                raise SmokeHalt(f"{tag} local parity payload invalid: {common_errs[:8]}")
            return {"out": str(outp), "run": res, "data": data, "passive": str(passive), "tag": tag}

        def _parity_integrity_and_t0(ctrl_d: dict[str, Any], trt_d: dict[str, Any], rep_d: dict[str, Any] | None):
            errs: list[str] = []
            # setup/reset fields (exact bitwise) for control vs treatment and rep2
            setup_reset_keys = ["pre_setup_rng", "post_setup_rng", "post_reset"]
            for k in setup_reset_keys:
                if ctrl_d.get(k) != trt_d.get(k):
                    errs.append(f"ctrl_vs_aux1:{k}")
                if rep_d is not None and ctrl_d.get(k) != rep_d.get(k):
                    errs.append(f"ctrl_vs_rep2:{k}")
            c_set, d_set = ctrl_d.get("post_setup") or {}, trt_d.get("post_setup") or {}
            if set(c_set.keys()) != set(d_set.keys()):
                errs.append(f"post_setup.keys:{sorted(set(c_set) ^ set(d_set))}")
            for mk in sorted(set(c_set) & set(d_set)):
                if mk == "height_head":
                    continue
                if c_set.get(mk) != d_set.get(mk):
                    errs.append(f"post_setup.{mk}")
                if rep_d is not None:
                    r_set = rep_d.get("post_setup") or {}
                    if r_set.get(mk) != c_set.get(mk):
                        errs.append(f"post_setup_rep2.{mk}")
            hh_c, hh_d = c_set.get("height_head"), d_set.get("height_head")
            if hh_c is not None:
                errs.append("control_has_height_head")
            hh_d_ok = (
                isinstance(hh_d, dict) and isinstance(hh_d.get("state"), dict)
                and set(hh_d["state"].keys()) == set(AUX_HEAD_KEYS)
                and isinstance(hh_d.get("params_sha256"), str)
                and isinstance(hh_d.get("param_count"), int)
                and int(hh_d["param_count"]) == AUX_HEAD_PARAM_COUNT
            )
            if not hh_d_ok:
                errs.append("dprime_height_head_invalid")
            if rep_d is not None and (rep_d.get("post_setup") or {}).get("height_head") is not None:
                errs.append("rep2_has_height_head")
            # passive pre_bins bytes exact
            sha_c = ctrl_d.get("passive_pre_bins_resets_sha256")
            if sha_c is None or trt_d.get("passive_pre_bins_resets_sha256") != sha_c:
                errs.append("passive_pre_bins_sha_ctrl_vs_aux1")
            if rep_d is not None and rep_d.get("passive_pre_bins_resets_sha256") != sha_c:
                errs.append("passive_pre_bins_sha_ctrl_vs_rep2")
            # effective settings excluding documented treatment fields
            allowed_diff = {"aux_height_weight", "height_head_present"}
            es_c = ctrl_d.get("effective_settings") or {}
            es_d = trt_d.get("effective_settings") or {}
            if set(es_c.keys()) != set(es_d.keys()):
                errs.append(f"effective_settings.keys:{sorted(set(es_c) ^ set(es_d))}")
            for sk in sorted(set(es_c) & set(es_d)):
                if sk in allowed_diff:
                    continue
                if not _canonical_value_equal(es_c.get(sk), es_d.get(sk)):
                    errs.append(f"effective_settings.{sk}")
                if rep_d is not None:
                    es_r = rep_d.get("effective_settings") or {}
                    if not _canonical_value_equal(es_c.get(sk), es_r.get(sk)):
                        errs.append(f"effective_settings_rep2.{sk}")
            # head spec/ownership (control/rep2 none, D' exact approved shapes/count)
            if ctrl_d.get("height_head_spec") is not None:
                errs.append("ctrl_height_head_spec_not_none")
            if rep_d is not None and rep_d.get("height_head_spec") is not None:
                errs.append("rep2_height_head_spec_not_none")
            # t=0 pre-step exact parity (explicit fields; missing fails unconditionally)
            t0_errs: list[str] = []
            t0_c = ctrl_d.get("t0_pre_step") or {}
            t0_d = trt_d.get("t0_pre_step") or {}
            if t0_c.get("ok") is not True:
                t0_errs.append(f"ctrl_t0_invalid_missing={t0_c.get('missing_fields')}")
            if t0_d.get("ok") is not True:
                t0_errs.append(f"aux1_t0_invalid_missing={t0_d.get('missing_fields')}")
            t0_fields = list(PARITY_T0_PRE_FIELDS) + ["post_step0_action_rng"]
            t0_unequal = []
            for f in t0_fields:
                if f not in t0_c or f not in t0_d or not _canonical_value_equal(t0_c.get(f), t0_d.get(f)):
                    t0_unequal.append(f)
            if t0_unequal:
                t0_errs.append(f"ctrl_vs_aux1_t0_unequal:{t0_unequal}")
            if rep_d is not None:
                t0_r = rep_d.get("t0_pre_step") or {}
                if t0_r.get("ok") is not True:
                    t0_errs.append(f"rep2_t0_invalid_missing={t0_r.get('missing_fields')}")
                rep_unequal = [
                    f for f in t0_fields
                    if f not in t0_c or f not in t0_r or not _canonical_value_equal(t0_c.get(f), t0_r.get(f))
                ]
                if rep_unequal:
                    t0_errs.append(f"ctrl_vs_rep2_t0_unequal:{rep_unequal}")
            t0 = {
                "ok": bool(not t0_errs),
                "errors": t0_errs,
                "fields": t0_fields,
                "ctrl_vs_aux1_unequal": t0_unequal,
                "ctrl_t0": {k: t0_c.get(k) for k in t0_fields},
                "aux1_t0": {k: t0_d.get(k) for k in t0_fields},
                "rep2_t0": ({k: (rep_d.get("t0_pre_step") or {}).get(k) for k in t0_fields} if rep_d is not None else None),
            }
            return {"ok": bool(not errs), "errors": errs}, t0

        def _parity_head_checks(ctrl_d, trt_d, rep_d):
            errs: list[str] = []
            for label, d, expect_present in (("control", ctrl_d, False), ("aux1", trt_d, True), ("rep2", rep_d, False)):
                if d is None:
                    continue
                inst = d.get("trace_instrumentation") or {}
                if inst.get("height_head_present") is not expect_present:
                    errs.append(f"{label}:height_head_present={inst.get('height_head_present')}!= {expect_present}")
                hc = inst.get("height_head_calls") or {}
                if not isinstance(hc, dict) or any(int(v) != 0 for v in hc.values()):
                    errs.append(f"{label}:height_head_calls={hc}")
                if inst.get("height_head_calls_zero") is not True:
                    errs.append(f"{label}:height_head_calls_zero_false")
                if inst.get("grads_zero") is not True or any(int(v) != 0 for v in (inst.get("module_grads_nonzero_counts") or {}).values()):
                    errs.append(f"{label}:nonzero_grads:{inst.get('module_grads_nonzero_counts')}")
                if any(v is not True for v in (inst.get("params_unchanged") or {}).values()) or not (inst.get("params_unchanged") or {}):
                    errs.append(f"{label}:params_changed:{inst.get('params_unchanged')}")
                up = d.get("post_update_unchanged") or {}
                if not up or any(v is not True for v in up.values()):
                    errs.append(f"{label}:post_update_unchanged:{up}")
                if not expect_present and "height_head" in up:
                    errs.append(f"{label}:unexpected_head_in_post_update_unchanged")
                if expect_present and ("height_head" not in up or up.get("height_head") is not True):
                    errs.append(f"{label}:height_head_digest_not_unchanged")
            return {"ok": bool(not errs), "errors": errs}

        def _parity_shared_replay(ctrl_d, trt_d, rep_d):
            cr, dr = ctrl_d.get("shared_replay") or {}, trt_d.get("shared_replay") or {}
            errs: list[str] = []
            for label, rr in (("control", cr), ("aux1", dr), ("rep2", rep_d.get("shared_replay") if rep_d is not None else None)):
                if label == "rep2" and rep_d is None:
                    continue
                if not isinstance(rr, dict):
                    errs.append(f"{label}_replay_missing")
                    continue
                if rr.get("ok") is not True:
                    errs.append(f"{label}_replay_not_ok:{rr.get('errors')}")
                if rr.get("full_64_coverage") is not True or int(rr.get("n_records", -1)) != PARITY_TRACE_STEPS:
                    errs.append(f"{label}_replay_coverage={rr.get('n_records')}")
                if rr.get("expected_match") is not True:
                    errs.append(f"{label}_replay_expected_mismatch_steps={rr.get('mismatch_steps')}")
                if rr.get("final_buffers_match_expected") is not True:
                    errs.append(f"{label}_replay_final_buffers_not_expected")
                if rr.get("initial_norm_state_match") is not True or rr.get("initial_rng_restored_ok") is not True:
                    errs.append(f"{label}_replay_initial_state_or_rng_mismatch")
                if rr.get("native_rng_restored") is not True or rr.get("native_norm_state_unchanged") is not True or rr.get("native_ac_state_unchanged") is not True:
                    errs.append(f"{label}_replay_native_state_not_restored")
            cmp_cd = compare_shared_replay_results(cr, dr)
            if not cmp_cd["equal"]:
                errs.append(f"ctrl_vs_aux1_replay_mismatch:{cmp_cd['mismatch_fields']}")
            cmp_cr = None
            if rep_d is not None:
                rr = rep_d.get("shared_replay") or {}
                cmp_cr = compare_shared_replay_results(cr, rr)
                if not cmp_cr["equal"]:
                    errs.append(f"ctrl_vs_rep2_replay_mismatch:{cmp_cr['mismatch_fields']}")
            return {
                "ok": bool(not errs), "errors": errs,
                "aux0_vs_aux1": cmp_cd, "aux0_vs_aux0_rep2": cmp_cr,
            }

        def _parity_sampling_isolation(ctrl_d, trt_d, rep_d):
            errs: list[str] = []
            timing_digests: dict[str, Any] = {}
            for label, d in (("control", ctrl_d), ("aux1", trt_d), ("rep2", rep_d)):
                if d is None:
                    continue
                si = d.get("sampling_isolation") or {}
                if si.get("ok") is not True:
                    errs.append(f"{label}:sampling_isolation_not_ok:{si.get('errors')}")
                for f in ("restored_buffer_digest_match", "restored_rng_digest_match",
                          "probe_matches_producer_native", "window_keys_match_manifest",
                          "depth_metadata_ok", "exact_sample_keys_ok"):
                    if si.get(f) is not True:
                        errs.append(f"{label}:{f}!={si.get(f)}")
                if si.get("native_rng_restored_after_probe") is not True:
                    errs.append(f"{label}:native_rng_not_restored")
                if si.get("live_buffer_unchanged") is not True:
                    errs.append(f"{label}:live_buffer_mutated")
                man = si.get("manifest") or {}
                wks = list(man.get("window_keys") or [])
                if not isinstance(man.get("depth_spec"), dict) or not _is_hex64(man.get("depth_offsets_sha256")):
                    errs.append(f"{label}:manifest_depth_metadata_missing")
                if not wks or list(si.get("window_keys") or []) != wks:
                    errs.append(f"{label}:sampling_window_keys_mismatch_manifest")
                exp_keys = list(si.get("expected_sample_keys") or [])
                if "weight" not in exp_keys or not set(wks) <= set(exp_keys):
                    errs.append(f"{label}:expected_sample_keys_missing_weight_or_window_keys")
                probe_res = si.get("probe_result") or {}
                sfn = list(probe_res.get("sample_field_names") or [])
                if "weight" not in sfn or not set(wks) <= set(sfn):
                    errs.append(f"{label}:probe_missing_weight_or_window_keys")
                if label == "control" and si.get("own_snapshot_self_probe") is not None:
                    if (si.get("own_snapshot_self_probe") or {}).get("ok") is not True:
                        errs.append("control:own_snapshot_self_probe_failed")
                if d.get("canonical_timing_native_restore_ok") is not True:
                    errs.append(f"{label}:canonical_timing_native_restore_not_ok")
                timing_digests[label] = d.get("canonical_timing_batch_sha256")
            if not timing_digests or any(not _is_hex64(v) for v in timing_digests.values()):
                errs.append(f"canonical_timing_batch_digest_invalid:{timing_digests}")
            elif len(set(timing_digests.values())) != 1:
                errs.append(f"canonical_timing_batch_mismatch:{timing_digests}")
            c_man = ctrl_d.get("canonical_snapshot_manifest") or {}
            t_man = trt_d.get("canonical_snapshot_manifest") or {}
            if not c_man or c_man.get("manifest_sha256") != t_man.get("manifest_sha256") or c_man.get("snapshot_sha256") != t_man.get("snapshot_sha256"):
                errs.append("canonical_snapshot_ctrl_vs_aux1")
            if c_man and int(c_man.get("producer_pid", -1)) != int(ctrl_d.get("pid", -2)):
                errs.append("canonical_snapshot_producer_pid_mismatch")
            if rep_d is not None:
                r_man = rep_d.get("canonical_snapshot_manifest") or {}
                if r_man.get("manifest_sha256") != c_man.get("manifest_sha256") or r_man.get("snapshot_sha256") != c_man.get("snapshot_sha256"):
                    errs.append("canonical_snapshot_ctrl_vs_rep2")
                own = (rep_d.get("sampling_isolation") or {}).get("own_snapshot_self_probe") or {}
                if own.get("ok") is not True:
                    errs.append(f"rep2:own_snapshot_self_probe_failed:{own}")
                own_man = rep_d.get("snapshot_manifest") or {}
                if not own_man or int(own_man.get("producer_pid", -1)) != int(rep_d.get("pid", -2)):
                    errs.append("rep2_own_snapshot_manifest_invalid")
                if own_man and own_man.get("snapshot_file") != f"parity_s{rep_d.get('seed')}_ctrl_rep2_pre_sample.pt":
                    errs.append(f"rep2_own_snapshot_file_name:{own_man.get('snapshot_file')}")
            return {"ok": bool(not errs), "errors": errs,
                    "canonical_snapshot_manifest": c_man,
                    "canonical_timing_batch_digests": timing_digests,
                    "children": {k: {
                        "ok": (v.get("sampling_isolation") or {}).get("ok"),
                        "probe_matches_producer_native": (v.get("sampling_isolation") or {}).get("probe_matches_producer_native"),
                        "native_matches_producer_native": (v.get("sampling_isolation") or {}).get("native_matches_producer_native"),
                        "restored_buffer_digest_match": (v.get("sampling_isolation") or {}).get("restored_buffer_digest_match"),
                        "restored_rng_digest_match": (v.get("sampling_isolation") or {}).get("restored_rng_digest_match"),
                    } for k, v in (("control", ctrl_d), ("aux1", trt_d), ("rep2", rep_d)) if v is not None}}

        for seed in (42, 43):
            ctrl = _spawn_parity("aux0_rep1", 0.0, f"parity_s{seed}_aux0.0", "control_rep1", "")
            trt = _spawn_parity(
                "aux1", 1.0, f"parity_s{seed}_aux1.0", "treatment", "",
                extra_env={"P3B_PARITY_EXPECT_CANONICAL_PID": str(ctrl["data"]["pid"])},
            )
            cmp_treat = compare_parity_traces(ctrl["data"].get("native_trace"), trt["data"].get("native_trace"))
            need_rep2 = bool(seed == 42 or cmp_treat.get("all_equal") is not True)
            rep2 = None
            cmp_control = None
            if need_rep2:
                rep2 = _spawn_parity(
                    "aux0_rep2", 0.0, f"parity_s{seed}_aux0.0_rep2", "control_rep2", "_rep2",
                    extra_env={"P3B_PARITY_EXPECT_CANONICAL_PID": str(ctrl["data"]["pid"])},
                )
                cmp_control = compare_parity_traces(ctrl["data"].get("native_trace"), rep2["data"].get("native_trace"))
            c, d = ctrl["data"], trt["data"]
            r = rep2["data"] if rep2 is not None else None
            integrity, t0 = _parity_integrity_and_t0(c, d, r)
            head = _parity_head_checks(c, d, r)
            shared_replay = _parity_shared_replay(c, d, r)
            sampling_isolation = _parity_sampling_isolation(c, d, r)
            # Legacy downstream native equality gates (retained for literal native PASS; explicit differences preserved otherwise).
            downstream_keys = [
                "post_warmup_rng", "post_warmup_norm_state", "warmup",
                "before_sampling_rng", "after_sampling_rng", "sample", "depth_stacks", "sample_positions",
            ]
            native_extra_mismatches = [k for k in downstream_keys if not _canonical_value_equal(c.get(k), d.get(k))]
            verdict = evaluate_parity_pair_verdict(
                seed=seed, integrity=integrity, t0=t0, head=head,
                shared_replay=shared_replay, sampling_isolation=sampling_isolation,
                pair_treatment=cmp_treat, pair_control=cmp_control,
                require_control_repeat=bool(seed == 42 or rep2 is not None),
                native_extra_gates_ok=not native_extra_mismatches,
                native_extra_mismatches=native_extra_mismatches,
            )
            # Steady-state timing: average aux0 (rep1 + rep2 when run) vs aux1 cleanly; aux0_rep2 charged honestly in ledger.
            s0, s1 = c.get("steady_wm_step"), d.get("steady_wm_step")
            s2 = r.get("steady_wm_step") if r is not None else None
            def _steady_ok_one(s, expect_aux_target: bool):
                return bool(
                    isinstance(s, dict) and _is_finite_number(s.get("mean_step_s"))
                    and float(s["mean_step_s"]) > 0 and s.get("synchronized") is True
                    and s.get("build_aux_target") is expect_aux_target
                    and (expect_aux_target is False or s.get("aux_target_in_timed_step") is True)
                )
            steady_ok = bool(_steady_ok_one(s0, False) and _steady_ok_one(s1, True)
                             and (s2 is None or _steady_ok_one(s2, False)))
            if steady_ok:
                aux0_means = [float(s0["mean_step_s"])] + ([float(s2["mean_step_s"])] if s2 is not None else [])
                aux0_mean_s = sum(aux0_means) / len(aux0_means)
                inc_step = float(s1["mean_step_s"]) - aux0_mean_s
            else:
                aux0_mean_s, inc_step = None, None
            cleanup_removed = _cleanup_parity_replay_scratch(out_root, seed)
            comp: dict[str, Any] = {
                "replay_scratch_removed_after_verification": cleanup_removed,
                "control": ctrl["run"], "dprime": trt["run"],
                "aux0_rep2": rep2["run"] if rep2 is not None else None,
                "aux0_rep2_data_pid": r.get("pid") if r is not None else None,
                "aux0_rep2_run_tag": rep2["tag"] if rep2 is not None else None,
                "seed": seed,
                "integrity": integrity,
                "t0_pre_step": {k: v for k, v in t0.items() if k not in ("ctrl_t0", "aux1_t0", "rep2_t0")},
                "height_head_checks": head,
                "shared_replay": shared_replay,
                "sampling_isolation": sampling_isolation,
                "native_trace_comparison_aux0_vs_aux1": cmp_treat,
                "native_trace_comparison_aux0_vs_aux0_rep2": cmp_control,
                "first_unequal_aux0_vs_aux1": cmp_treat.get("first_unequal"),
                "first_unequal_aux0_vs_aux0_rep2": (cmp_control or {}).get("first_unequal"),
                "native_extra_mismatches": native_extra_mismatches,
                "downstream_native_differences_preserved": {
                    "aux0_vs_aux1": native_extra_mismatches,
                    "aux0_vs_aux0_rep2": (
                        [k for k in downstream_keys if not _canonical_value_equal(c.get(k), r.get(k))]
                        if r is not None else None
                    ),
                },
                "verdict": verdict,
                "mismatches": sorted(set(integrity.get("errors", []) + head.get("errors", []) + shared_replay.get("errors", []) + sampling_isolation.get("errors", []) + ([] if t0.get("ok") else t0.get("errors", [])))),
                "height_head_present_dprime": bool((d.get("post_setup") or {}).get("height_head") is not None),
                "height_head_absent_control": (c.get("post_setup") or {}).get("height_head") is None,
                "height_head_digest_unchanged_dprime": bool(((d.get("post_update_unchanged") or {}).get("height_head") is True)),
                "post_warmup_weights_unchanged": bool(
                    all(v is True for v in (c.get("post_update_unchanged") or {}).values())
                    and all(v is True for v in (d.get("post_update_unchanged") or {}).values())
                    and (r is None or all(v is True for v in (r.get("post_update_unchanged") or {}).values()))
                ),
                "steady_wm_step_aux0": s0,
                "steady_wm_step_aux1": s1,
                "steady_wm_step_aux0_rep2": s2,
                "steady_wm_step_aux0_mean_s": aux0_mean_s,
                "steady_wm_step_incremental_s": inc_step,
                "steady_wm_step_ok": steady_ok,
                "ok": bool(verdict.get("ok") is True and steady_ok),
            }
            parity[str(seed)] = comp
            steady_by_seed[str(seed)] = inc_step
            if not comp["ok"]:
                parity_ok = False
                report["checks"]["1_matched_controls_parity"] = {"ok": False, "seeds": parity, "failure_seed": seed}
                raise SmokeHalt(
                    f"check 1 parity seed={seed} failed: verdict={verdict.get('verdict')}/{verdict.get('branch')} "
                    f"reasons={verdict.get('reasons')}; first_unequal_aux1={comp.get('first_unequal_aux0_vs_aux1')}; "
                    f"first_unequal_rep2={comp.get('first_unequal_aux0_vs_aux0_rep2')}; steady_ok={steady_ok}"
                )
            # R2 P1 #8: as soon as EACH seed's parity pair yields a measured steady delta, reforecast.
            avail = [float(v) for v in steady_by_seed.values() if v is not None]
            steady_step = {
                "per_seed_incremental_step_s": dict(steady_by_seed),
                "incremental_step_s": (sum(avail) / len(avail)) if avail else None,
                "method": "matched 1024-env hook-enabled production-path steady-state eager WM step (aux1 with aux_height_tgt generation + hook checks minus aux0 mean across rep1/rep2 when run; CUDA events outside capture)",
            }
            _check_projection_boundary(f"check1_parity_seed{seed}")
        incs = [float(v) for v in steady_by_seed.values() if v is not None]
        steady_step = {
            "per_seed_incremental_step_s": steady_by_seed,
            "incremental_step_s": (sum(incs) / len(incs)) if incs else None,
            "method": "matched 1024-env hook-enabled steady-state eager WM step (aux1 minus aux0 mean; CUDA events outside capture)",
        }
        report["checks"]["1_matched_controls_parity"] = {
            "ok": parity_ok, "seeds": parity, "steady_wm_step": steady_step,
            "conditional_physics_adjudication": {
                s: parity[s].get("verdict", {}).get("branch") for s in parity
            },
        }
        _check_projection_boundary("check1_parity")

        # ---------------- 2a. Fresh 1024-env 15-iter WM-only run ----------------
        smoke15_exp_lex = smoke_exp_root / f"dp42_15iter_{stamp}"
        ok_exp_cont, exp_cont_err = BL.validate_smoke_expdir_containment(smoke15_exp_lex, smoke_exp_root=smoke_exp_root)
        if not ok_exp_cont:
            raise SmokeHalt(f"15-iter experiment dir containment refused: {exp_cont_err}")
        smoke15_exp = smoke15_exp_lex.resolve()
        if os.path.lexists(smoke15_exp):
            raise SmokeHalt(f"fresh 15-iter experiment dir required (exclusive mkdir): {smoke15_exp}")
        smoke15_passive = out_root / "smoke15_passive"
        res15 = run_training_cli(
            ctx=ctx, tag="smoke15", seed=42, aux_weight=1.0, num_envs=1024, max_iters=15,
            exp_dir=smoke15_exp, passive_dir=smoke15_passive,
            log_path=out_root / "smoke15_train.log", save_interval=1000,
        )
        _require_child_ok(res15, "smoke15")
        sum15 = _load_summary(smoke15_passive)
        summary15_errs = _validate_training_summary(sum15, max_iters=15, expected_wm_ok=150, expected_calls=150)
        alerts15 = []
        if (smoke15_passive / "ALERT.json").exists():
            alerts15.append("ALERT.json present")
        aj = smoke15_passive / "alerts.jsonl"
        if aj.is_file() and aj.stat().st_size > 0:
            alerts15.append("alerts.jsonl non-empty")
        first_wm = load_json(smoke15_passive / "first_wm_update.json") if (smoke15_passive / "first_wm_update.json").is_file() else None
        metrics15 = _read_jsonl(smoke15_passive / "metrics_history.jsonl")
        nonfinite_metric_paths: list[str] = []
        for idx_m, rec_m in enumerate(metrics15):
            for pth in _json_nonfinite_paths(rec_m, f"metrics[{idx_m}]"):
                nonfinite_metric_paths.append(pth)
        final_metrics_recs = [r for r in metrics15 if r.get("reason") == "completed"]
        final_m = final_metrics_recs[-1] if final_metrics_recs else {}
        dm_final = final_m.get("depth_metrics") if isinstance(final_m.get("depth_metrics"), dict) else {}
        aux_metric_ok = bool(
            len(metrics15) > 0 and not nonfinite_metric_paths
            and final_m
            and _is_finite_number(final_m.get("wm_aux_height"))
            and _is_finite_number(final_m.get("wm_loss"))
            and _is_finite_number(final_m.get("wm_recon_l1"))
            and _is_finite_number(final_m.get("wm_latent_err_window"))
            and _is_finite_number(dm_final.get("wm/aux_height"))
            and _is_finite_number(final_m.get("peak_vram_gb"))
            and float(final_m.get("peak_vram_gb", 0.0)) > 0.0
        )
        run_dir15 = _find_run_dir(smoke15_exp)
        ckpt15 = run_dir15 / "model_15.pt" if run_dir15 else None
        side15 = run_dir15 / "acp_state_15.pt" if run_dir15 else None
        pair15 = (
            _validate_checkpoint_pair(ckpt15, side15, expected_iter=15, expected_seed=42, expected_aux=1.0,
                                      fresh_after=float(res15["record"]["start_epoch"]))
            if ckpt15 is not None and side15 is not None else {"ok": False, "errors": ["missing run dir/checkpoint"]}
        )
        depth_delta = ((first_wm or {}).get("depth_modules") or {}).get("depth_enc") or {}
        latent_delta = ((first_wm or {}).get("depth_modules") or {}).get("latent_dec") or {}
        head_delta = ((first_wm or {}).get("depth_modules") or {}).get("height_head") or {}
        first_wm_ok = bool(
            isinstance(first_wm, dict)
            and int(depth_delta.get("changed_numel", 0)) > 0 and depth_delta.get("grad_all_finite") is True
            and int(latent_delta.get("changed_numel", 0)) > 0 and latent_delta.get("grad_all_finite") is True
            and int(head_delta.get("changed_numel", 0)) > 0 and head_delta.get("grad_all_finite") is True
            and first_wm.get("returned_all_finite") is True
            and (first_wm.get("ac_actor_unchanged_during_wm") or {}).get("changed_numel") == 0
        )
        smi15 = res15.get("smi_memory") or {}
        smi15_ok = bool(
            int(smi15.get("samples", 0)) > 0
            and _is_finite_number(smi15.get("max_mib")) and float(smi15["max_mib"]) > 0
            and _is_finite_number(smi15.get("median_mib")) and float(smi15["median_mib"]) > 0
        )
        tm15 = sum15.get("torch_memory_gib") if isinstance(sum15.get("torch_memory_gib"), dict) else {}
        tm15_ok = bool(
            _is_finite_number(tm15.get("max_memory_allocated_gib")) and float(tm15["max_memory_allocated_gib"]) > 0
            and _is_finite_number(tm15.get("max_memory_reserved_gib")) and float(tm15["max_memory_reserved_gib"]) > 0
        )
        tim15 = sum15.get("timings") if isinstance(sum15.get("timings"), dict) else {}
        try:
            setup_s = float(tim15["setup_end_epoch"]) - float(tim15["setup_start_epoch"])
            warmup_s = float(tim15["warmup_end_epoch"]) - float(tim15["warmup_start_epoch"])
        except Exception:  # noqa: BLE001
            setup_s, warmup_s = None, None
        if setup_s is not None and warmup_s is not None and setup_s > 0 and warmup_s > 0:
            fixed_startup_per_run_s = float(setup_s + warmup_s)
            fixed_startup_refill_s = 4.0 * fixed_startup_per_run_s  # 2 seeds x 2 formal training segments
        chk2a_ok = bool(
            not summary15_errs and not alerts15 and aux_metric_ok and first_wm_ok and pair15["ok"]
            and smi15_ok and tm15_ok and fixed_startup_per_run_s is not None
        )
        chk2a = {
            "ok": chk2a_ok,
            "run": res15,
            "summary_errors": summary15_errs,
            "alerts": alerts15,
            "counts": sum15.get("counts"),
            "wm_steps_expected": 150,
            "wm_steps_executed": int((sum15.get("counts") or {}).get("wm_ok", 0)),
            "wm_calls": int((sum15.get("counts") or {}).get("wm_calls", 0)),
            "wm_skipped": int((sum15.get("counts") or {}).get("wm_skipped", 0)),
            "policy_calls": int((sum15.get("counts") or {}).get("policy_calls", 0)),
            "wm_full_finite_checks": int((sum15.get("counts") or {}).get("wm_full_finite_checks", 0)),
            "ac_actor_end_unchanged": sum15.get("ac_actor_end_unchanged"),
            "graph_stats": sum15.get("graph_stats"),
            "compiled_1024_graph_assertions": {
                "source": "hook summary.json graph_stats (compiled 1024-env 15-iter run)",
                "num_captures": (sum15.get("graph_stats") or {}).get("num_captures"),
                "replay_calls": (sum15.get("graph_stats") or {}).get("replay_calls"),
                "warmup_calls": (sum15.get("graph_stats") or {}).get("warmup_calls"),
                "capture_call_indices": (sum15.get("graph_stats") or {}).get("capture_call_indices"),
            },
            "first_wm_update_ok": first_wm_ok,
            "depth_enc_changed_numel": int(depth_delta.get("changed_numel", 0)),
            "latent_dec_changed_numel": int(latent_delta.get("changed_numel", 0)),
            "height_head_changed_numel": int(head_delta.get("changed_numel", 0)),
            "ac_actor_changed_numel": ((first_wm or {}).get("ac_actor_unchanged_during_wm") or {}).get("changed_numel"),
            "metrics_records": len(metrics15),
            "metrics_nonfinite_paths": nonfinite_metric_paths[:20],
            "aux_height_metric_finite": aux_metric_ok,
            "aux_height_metric_last": final_m.get("wm_aux_height"),
            "checkpoint_pair": pair15,
            "checkpoint": str(ckpt15) if ckpt15 else None,
            "sidecar": str(side15) if side15 else None,
            "vram_smi": smi15,
            "vram_smi_positive": smi15_ok,
            "torch_memory_gib": sum15.get("torch_memory_gib"),
            "torch_memory_positive_finite": tm15_ok,
            "setup_s": setup_s,
            "warmup_s": warmup_s,
            "fixed_startup_refill_per_run_s": fixed_startup_per_run_s,
            "fixed_startup_refill_total_4_runs_s": fixed_startup_refill_s,
        }
        report["checks"]["2a_15iter_wm_only"] = chk2a
        if not chk2a_ok:
            raise SmokeHalt(
                f"check 2a failed: summary_errors={summary15_errs} alerts={alerts15} aux_metric_ok={aux_metric_ok} "
                f"first_wm_ok={first_wm_ok} pair_ok={pair15['ok']} smi_ok={smi15_ok} tm_ok={tm15_ok}"
            )
        _check_projection_boundary("check2a_smoke15")

        # ---------------- 2b. inference contract (hook probe profile) ----------------
        inf_out = out_root / "inference_check.json"
        inf_env = _attach_parent_env(ctx, _child_env(
            1.0, out_root / "inference_passive", hook=True, seed=42, profile="probe", envs=128, max_iters=15,
            ledger_path=ctx["led_path"], project_state_path=ctx["ps_path"], allow_test_ledger=ctx["allow_test"],
            extra={"P3B_SMOKE_SEED": "42", "P1B_TAG": "P3B_SMOKE_INFERENCE"},
        ))
        inf_res = run_child_attempt(
            ctx, "inference_check",
            [sys.executable, "-u", script, "--child-inference", "--seed", "42", "--envs", "128", "--out", str(inf_out)],
            inf_env, cwd=ROOT, log=out_root / "inference.log", timeout_s=1800.0,
            record_extra={"mode": "inference_check", "seed": 42, "envs": 128},
        )
        _require_child_ok(inf_res, "inference_check")
        inf_data = _load_fresh_json(
            inf_out, not_before=float(inf_res["record"]["start_epoch"]),
            identity={"mode": "inference", "seed": 42, "aux_height_weight": 1.0, "envs": 128},
            required_keys=("actor_in_features", "actor_out_features", "n_obs", "obs_dim", "head_calls", "calls_before_perturb",
                           "actions_finite", "bitwise_equal_unperturbed", "bitwise_equal_after_head_perturbation", "action_sha256", "ok"),
        )
        if inf_data.get("pid") != inf_res.get("pid"):
            raise SmokeHalt(f"inference_check pid mismatch: {inf_data.get('pid')} != {inf_res.get('pid')}")
        inf_ok = bool(
            inf_data.get("ok") is True and int(inf_data.get("actor_in_features", -1)) == 469
            and int(inf_data.get("actor_out_features", -1)) == 23 and int(inf_data.get("n_obs", -1)) == 128
            and int(inf_data.get("obs_dim", -1)) == 5205 and int(inf_data.get("head_calls", -1)) == 0
            and int(inf_data.get("calls_before_perturb", -1)) == 0 and inf_data.get("actions_finite") is True
            and inf_data.get("bitwise_equal_unperturbed") is True
            and inf_data.get("bitwise_equal_after_head_perturbation") is True
            and isinstance(inf_data.get("action_sha256"), str) and len(inf_data["action_sha256"]) == 64
        )
        report["checks"]["2b_inference_contract"] = {"ok": inf_ok, "run": inf_res, "data": inf_data}
        if not inf_ok:
            raise SmokeHalt(f"check 2b inference contract failed: ok={inf_data.get('ok')} data_keys={sorted(inf_data)[:8]}")
        _check_projection_boundary("check2b_inference")

        # ---------------- 2c. real scanner vs full-grid crop (hook probe profile) ----------------
        sc_out = out_root / "scanner_check.json"
        sc_env = _attach_parent_env(ctx, _child_env(
            1.0, out_root / "scanner_passive", hook=True, seed=42, profile="probe", envs=128, max_iters=15,
            ledger_path=ctx["led_path"], project_state_path=ctx["ps_path"], allow_test_ledger=ctx["allow_test"],
            extra={"P3B_SMOKE_SEED": "42", "P1B_TAG": "P3B_SMOKE_SCANNER"},
        ))
        sc_res = run_child_attempt(
            ctx, "scanner_check",
            [sys.executable, "-u", script, "--child-scanner", "--seed", "42", "--envs", "128",
             "--max-collect-steps", str(args.scanner_collect_steps), "--sample-rows", str(args.scanner_sample_rows),
             "--out", str(sc_out)],
            sc_env, cwd=ROOT, log=out_root / "scanner.log", timeout_s=2400.0,
            record_extra={"mode": "scanner_check", "seed": 42, "envs": 128},
        )
        _require_child_ok(sc_res, "scanner_check")
        sc_data = _load_fresh_json(
            sc_out, not_before=float(sc_res["record"]["start_epoch"]),
            identity={"mode": "scanner", "seed": 42, "aux_height_weight": 1.0, "envs": 128},
            required_keys=("n_poses", "terminal_samples", "edge_cell_count", "edge_pose_count", "scanner_type", "device",
                           "shape_tracker", "crop_flat_index_min", "crop_flat_index_max", "crop_flat_index_count",
                           "max_abs_err_m", "max_abs_err_offset_0p5", "finite", "ok"),
        )
        if sc_data.get("pid") != sc_res.get("pid"):
            raise SmokeHalt(f"scanner_check pid mismatch: {sc_data.get('pid')} != {sc_res.get('pid')}")
        sc_ok = bool(
            sc_data.get("ok") is True and int(sc_data.get("terminal_samples", 0)) >= 1
            and int(sc_data.get("edge_cell_count", 0)) >= 1 and int(sc_data.get("edge_pose_count", 0)) >= 1
            and sc_data.get("scanner_type") == "ExactHeightScanner"
            and str(sc_data.get("device", "")).startswith("cuda")
            and sc_data.get("shape_tracker") == [int(sc_data.get("n_poses", -1)), 63]
            and int(sc_data.get("crop_flat_index_min", -1)) == 38
            and int(sc_data.get("crop_flat_index_max", -1)) == 148
            and int(sc_data.get("crop_flat_index_count", -1)) == 63
            and _is_finite_number(sc_data.get("max_abs_err_m")) and float(sc_data["max_abs_err_m"]) <= 1e-5
            and _is_finite_number(sc_data.get("max_abs_err_offset_0p5")) and float(sc_data["max_abs_err_offset_0p5"]) <= 1e-5
            and sc_data.get("finite") is True
        )
        report["checks"]["2c_scanner_crop_parity"] = {"ok": sc_ok, "run": sc_res, "data": sc_data}
        if not sc_ok:
            raise SmokeHalt(f"check 2c scanner crop parity failed: { {k: sc_data.get(k) for k in ('terminal_samples','edge_cell_count','scanner_type','device','max_abs_err_m','max_abs_err_offset_0p5')} }")
        _check_projection_boundary("check2c_scanner")

        # ---------------- 3. CUDA graph capture & replay (hook probe profile, 128-env replicas) ----------------
        gr_out = out_root / "graph_check.json"
        gr_env = _attach_parent_env(ctx, _child_env(
            1.0, out_root / "graph_passive", hook=True, seed=42, profile="probe", envs=128, max_iters=15,
            ledger_path=ctx["led_path"], project_state_path=ctx["ps_path"], allow_test_ledger=ctx["allow_test"],
            extra={"P3B_SMOKE_SEED": "42", "P1B_TAG": "P3B_SMOKE_GRAPH"},
        ))
        gr_res = run_child_attempt(
            ctx, "graph_check",
            [sys.executable, "-u", script, "--child-graph", "--seed", "42", "--envs", "128", "--out", str(gr_out)],
            gr_env, cwd=ROOT, log=out_root / "graph.log", timeout_s=2400.0,
            record_extra={"mode": "graph_check", "seed": 42, "envs": 128},
        )
        _require_child_ok(gr_res, "graph_check")
        gr_data = _load_fresh_json(
            gr_out, not_before=float(gr_res["record"]["start_epoch"]),
            identity={"mode": "graph", "seed": 42, "envs": 128},
            required_keys=("scope", "initial_replica_parity_exact", "calls", "graph_sequence_ok", "changed_replay_count",
                           "replay_count_after_capture", "ok"),
        )
        if gr_data.get("pid") != gr_res.get("pid"):
            raise SmokeHalt(f"graph_check pid mismatch: {gr_data.get('pid')} != {gr_res.get('pid')}")
        g_calls = gr_data.get("calls") if isinstance(gr_data.get("calls"), list) else []
        gr_ok = bool(
            gr_data.get("ok") is True and gr_data.get("graph_sequence_ok") is True
            and (gr_data.get("scope") or {}).get("per_call_eager_resync_to_graph_pre_step") is True
            and int(gr_data.get("changed_replay_count", 0)) >= 2
            and len(g_calls) == 7
            and all(
                (c.get("outputs") or {}).get("ok") is True and (c.get("state") or {}).get("ok") is True
                and (c.get("pre_step_state") or {}).get("ok") is True
                and c.get("pre_step_state_exact_zero") is True
                and (c.get("pre_step_state") or {}).get("max_abs_diff") == 0.0
                and c.get("pre_step_rng_snapshot_equal") is True
                and c.get("input_copy_exact_all") is True and c.get("inputs_keys_match") is True
                and c.get("aux_tgt_finite") is True and c.get("input_ptrs_stable") is True
                and all(bool(v) for v in (c.get("input_copy_exact") or {}).values())
                for c in g_calls
            )
            and all(c.get("state_ptrs_stable") is True for c in g_calls[3:])
            and all(c.get("input_changed_vs_prev") is True for c in g_calls[4:6])
            and g_calls[6].get("non_target_inputs_equal_call6") is True
            and g_calls[6].get("aux_target_changed_vs_call6") is True
            and g_calls[6].get("target_buffer_updated") is True
            and g_calls[6].get("aux_loss_changed_vs_call6") is True
            and all(c.get("num_captures_after") == (0 if i < 3 else 1) for i, c in enumerate(g_calls))
            and all(c.get("graph_exists_after") is ((i >= 3)) for i, c in enumerate(g_calls))
        )
        report["checks"]["3_cuda_graph_replay"] = {"ok": gr_ok, "run": gr_res, "data": gr_data}
        if not gr_ok:
            raise SmokeHalt(f"check 3 CUDA graph replay failed: sequence_ok={gr_data.get('graph_sequence_ok')} changed_replays={gr_data.get('changed_replay_count')}")
        _check_projection_boundary("check3_graph")

        # ---------------- 4. interpretation-only diagnostics (hook probe profile) ----------------
        dg_out = out_root / "diag_check.json"
        dg_env = _attach_parent_env(ctx, _child_env(
            1.0, out_root / "diag_passive", hook=True, seed=42, profile="probe", envs=128, max_iters=15,
            ledger_path=ctx["led_path"], project_state_path=ctx["ps_path"], allow_test_ledger=ctx["allow_test"],
            extra={"P3B_SMOKE_SEED": "42", "P1B_TAG": "P3B_SMOKE_DIAG"},
        ))
        dg_res = run_child_attempt(
            ctx, "diag_check",
            [sys.executable, "-u", script, "--child-diag", "--seed", "42", "--envs", "128",
             "--batch-seed", "1234", "--out", str(dg_out)],
            dg_env, cwd=ROOT, log=out_root / "diag.log", timeout_s=2400.0,
            record_extra={"mode": "diag_check", "seed": 42, "envs": 128},
        )
        _require_child_ok(dg_res, "diag_check")
        dg_data = _load_fresh_json(
            dg_out, not_before=float(dg_res["record"]["start_epoch"]),
            identity={"mode": "diag", "seed": 42, "aux_height_weight": 1.0, "envs": 128},
            required_keys=("grads", "losses", "latent_rollout_horizon_err", "latent_rollout_horizon_err_by_k",
                           "z_dispersion", "scan_mae", "scan_target_time_s", "ok"),
        )
        if dg_data.get("pid") != dg_res.get("pid"):
            raise SmokeHalt(f"diag_check pid mismatch: {dg_data.get('pid')} != {dg_res.get('pid')}")
        diag_schema_errs = _validate_diag_payload(dg_data)
        if dg_data.get("scan_target_time_s") and _is_finite_number((dg_data.get("scan_target_time_s") or {}).get("mean")):
            scan_ms = float(dg_data["scan_target_time_s"]["mean"]) * 1000.0
        dg_ok = bool(dg_data.get("ok") is True and not diag_schema_errs)
        report["checks"]["4_diagnostics"] = {"ok": dg_ok, "run": dg_res, "data": dg_data, "schema_errors": diag_schema_errs}
        if not dg_ok:
            raise SmokeHalt(f"check 4 diagnostics failed: ok={dg_data.get('ok')} schema_errors={diag_schema_errs}")
        _check_projection_boundary("check4_diag")

        # ---------------- 5. save/reload in fresh subprocess (15 -> 16) ----------------
        if ckpt15 is None or side15 is None or not ckpt15.is_file() or run_dir15 is None:
            raise SmokeHalt("check 5 reload refused: missing smoke15 checkpoint / resume dir")
        reload_passive = out_root / "smoke16_reload_passive"
        res16 = run_training_cli(
            ctx=ctx, tag="reload16", seed=42, aux_weight=1.0, num_envs=1024, max_iters=16,
            exp_dir=smoke15_exp, passive_dir=reload_passive,
            log_path=out_root / "smoke16_reload.log", resume_dir=run_dir15, resume_ckpt="model_15.pt", save_interval=1000,
            allow_existing_exp_dir=smoke15_exp,
        )
        _require_child_ok(res16, "reload16")
        sum16 = _load_summary(reload_passive)
        summary16_errs = _validate_training_summary(sum16, max_iters=16, expected_wm_ok=10, expected_calls=10)
        alerts16 = []
        if (reload_passive / "ALERT.json").exists():
            alerts16.append("ALERT.json present")
        aj16 = reload_passive / "alerts.jsonl"
        if aj16.is_file() and aj16.stat().st_size > 0:
            alerts16.append("alerts.jsonl non-empty")
        rel_start = float(res16["record"]["start_epoch"])
        dr_path = reload_passive / "depth_resume_check.json"
        dr_events = load_json(dr_path).get("events", []) if dr_path.is_file() else []
        ev0 = dr_events[-1] if dr_events else {}
        norm_eq = ev0.get("normalizers_equal_model_ckpt") if isinstance(ev0.get("normalizers_equal_model_ckpt"), dict) else {}
        resume_ok = bool(
            isinstance(ev0, dict) and ev0
            and ev0.get("height_head_loaded") is True and ev0.get("height_head_restored_equal") is True
            and int(ev0.get("height_head_params", 0)) == AUX_HEAD_PARAM_COUNT
            and ev0.get("aux_enabled") is True
            and int(ev0.get("opt_wm_adam_step_expected", -1)) == 150
            and float(ev0.get("opt_wm_adam_step_min", -1.0)) == 150.0
            and float(ev0.get("opt_wm_adam_step_max", -1.0)) == 150.0
            and int(ev0.get("opt_wm_adam_state_entries", -1)) == 32
            and ev0.get("opt_wm_moments_finite") is True and ev0.get("opt_wm_muon_momentum_finite") is True
            and ev0.get("opt_wm_state_dict_equal_to_sidecar") is True
            and ev0.get("wm_restored_equal") is True and ev0.get("latent_dec_restored_equal") is True
            and ev0.get("all_normalizers_restored") is True and bool(norm_eq) and all(norm_eq.values())
            and ev0.get("counters_equal_sidecar") is True
            and ev0.get("bins_exact_match") is True
        )
        pr_path = reload_passive / "pre_refill_restore.json"
        pre_refill = load_json(pr_path) if pr_path.is_file() else {}
        pre_refill_ok = bool(
            isinstance(pre_refill, dict) and pre_refill.get("pre_refill") is True
            and int(pre_refill.get("restored_iteration", -1)) == 15
            and pre_refill.get("counters_equal_sidecar") is True and pre_refill.get("all_normalizers_restored") is True
            and pre_refill.get("height_head_restored_equal") is True
            and pre_refill.get("opt_wm_state_dict_equal_to_sidecar") is True
            and pre_refill.get("bins_restored") is True
            and pre_refill.get("bins_exact_match") is True
            and int(pre_refill.get("resume_events_count", 0)) >= 1
            and int(pre_refill.get("opt_wm_adam_step_expected", -1)) == 150
            and pre_refill.get("wm_restored_equal") is True and pre_refill.get("latent_dec_restored_equal") is True
        )
        resume_events = _read_jsonl(reload_passive / "resume_events.jsonl")
        re0 = resume_events[-1] if resume_events else {}
        bins_ok = bool(
            isinstance(re0, dict) and re0 and int(re0.get("restored_bins", 0)) > 0
            and int(re0.get("active_bins", -1)) == 31
            and float(re0.get("bin_p_outside_sum", 1.0)) == 0.0
            and float(re0.get("weights_outside_sum", 1.0)) == 0.0
            and len(re0.get("weights_train") or []) == 8
            and abs(sum(float(x) for x in (re0.get("weights_train") or [])) - 1.0) < 1e-5
            and re0.get("bins_exact_match") is True
        )
        base16 = (smoke15_exp / "logs/instinct_rl/g1AcpDepthTrackV1").resolve()
        cand16 = sorted(base16.rglob("model_16.pt"), key=lambda p: p.stat().st_mtime) if base16.is_dir() else []
        ckpt16 = cand16[-1] if cand16 else None
        side16 = ckpt16.with_name("acp_state_16.pt") if ckpt16 is not None else None
        pair16 = (
            _validate_checkpoint_pair(ckpt16, side16, expected_iter=16, expected_seed=42, expected_aux=1.0, fresh_after=rel_start)
            if ckpt16 is not None and side16 is not None else {"ok": False, "errors": ["model_16.pt/acp_state_16.pt missing"]}
        )
        smi16 = res16.get("smi_memory") or {}
        smi16_ok = bool(
            int(smi16.get("samples", 0)) > 0 and _is_finite_number(smi16.get("max_mib")) and float(smi16["max_mib"]) > 0
            and _is_finite_number(smi16.get("median_mib")) and float(smi16["median_mib"]) > 0
        )
        chk5_ok = bool(
            not summary16_errs and not alerts16 and resume_ok and pre_refill_ok and bins_ok and pair16["ok"] and smi16_ok
        )
        chk5 = {
            "ok": chk5_ok,
            "run": res16,
            "summary_errors": summary16_errs,
            "alerts": alerts16,
            "summary_counts": sum16.get("counts"),
            "summary_graph_stats": sum16.get("graph_stats"),
            "ac_actor_end_unchanged": sum16.get("ac_actor_end_unchanged"),
            "resume_event": ev0,
            "resume_ok": resume_ok,
            "pre_refill_restore": pre_refill,
            "pre_refill_restore_ok": pre_refill_ok,
            "bins_resume_event": re0,
            "bins_resume_ok": bins_ok,
            "bins_exact_match": bool(
                ev0.get("bins_exact_match") is True and pre_refill.get("bins_exact_match") is True
                and re0.get("bins_exact_match") is True
            ),
            "checkpoint_pair_16": pair16,
            "checkpoint_16": str(ckpt16) if ckpt16 else None,
            "vram_smi": smi16,
            "summary_torch_memory_gib": sum16.get("torch_memory_gib"),
            "note": "restored state (bins, counters, normalizers, height_head, opt_wm moments) verified BEFORE replay refill; then exactly 10 finite WM updates (1 full iter) and fresh model_16/acp_state_16 pair",
        }
        report["checks"]["5_save_reload_next_update"] = chk5
        if not chk5_ok:
            raise SmokeHalt(
                f"check 5 reload failed: summary_errors={summary16_errs} alerts={alerts16} resume_ok={resume_ok} "
                f"pre_refill_ok={pre_refill_ok} bins_ok={bins_ok} pair16_ok={pair16['ok']} smi16_ok={smi16_ok}"
            )
        _check_projection_boundary("check5_reload")

        # ---------------- final timings/memory ----------------
        total_wall = time.time() - t_all
        report["timings"] = {
            "total_smoke_wall_s": total_wall,
            "parity_children": {s: {"control_s": parity[str(s)]["control"]["wall_s"], "dprime_s": parity[str(s)]["dprime"]["wall_s"]} for s in (42, 43)},
            "smoke15_s": res15["wall_s"],
            "inference_s": inf_res["wall_s"],
            "scanner_s": sc_res["wall_s"],
            "graph_s": gr_res["wall_s"],
            "diag_s": dg_res["wall_s"],
            "reload_s": res16["wall_s"],
            "charged_attempts_total_s": _charged_seconds(),
            "setup_s": setup_s,
            "warmup_s": warmup_s,
            "fixed_startup_refill_per_run_s": fixed_startup_per_run_s,
            "fixed_startup_refill_total_4_runs_s": fixed_startup_refill_s,
        }
        report["memory"] = {
            "pytorch_smoke15_gib": sum15.get("torch_memory_gib"),
            "pytorch_reload_gib": sum16.get("torch_memory_gib"),
            "nvidia_smi_smoke15_mib": res15.get("smi_memory"),
            "nvidia_smi_reload_mib": res16.get("smi_memory"),
            "graph_peak_allocated_gib": gr_data.get("peak_allocated_gib"),
            "graph_peak_reserved_gib": gr_data.get("peak_reserved_gib"),
            "diag_peak_allocated_gib": dg_data.get("peak_allocated_gib"),
            "diag_peak_reserved_gib": dg_data.get("peak_reserved_gib"),
            "scope": "PyTorch peak allocated/reserved GiB and sampled nvidia-smi MiB recorded strictly separately.",
        }
        report["steady_wm_step"] = steady_step
        report["graph_scope"] = gr_data.get("scope")
        report["check_gates_ok"] = True
    except SmokeHalt as exc:
        failure_reason = str(exc)
    except BaseException as exc:  # noqa: BLE001
        failure_reason = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            if cancel.get("signum") is not None and failure_reason is None:
                failure_reason = f"interrupted by signal {int(cancel['signum'])} at supervisor boundary"
            close_suite_slot(ctx)
            total_wall = time.time() - t_all
            report["finished_at"] = now_iso()
            timings = dict(report.get("timings") or {})
            timings["total_smoke_wall_s"] = total_wall
            timings.setdefault("charged_attempts_total_s", _charged_seconds())
            report["timings"] = timings
            report["failure_reason"] = failure_reason
            report["active_run_retained"] = bool(ctx.get("retain_active"))
            report["accounting_failed"] = bool(ctx.get("accounting_failed"))
            if failure_reason is not None:
                report["ok"] = False
                report["status"] = "failed"
            else:
                report["ok"] = bool(report.get("check_gates_ok", False))
                report["status"] = "completed" if report["ok"] else "failed"
            try:
                report["budget_projection"] = _projection_now(final=True)
                if failure_reason is None and report["budget_projection"]["planning_line_check"]["stage3_1_planning_line_exceeded"]:
                    report["ok"] = False
                    report["status"] = "failed"
                    report["failure_reason"] = "planning_line_exceeded_at_final_forecast"
            except Exception as exc:  # noqa: BLE001
                report["budget_projection"] = {"error": f"{type(exc).__name__}: {exc}"}
                report["ok"] = False
                report["status"] = "failed"
                if report.get("failure_reason") is None:
                    report["failure_reason"] = f"budget projection error: {type(exc).__name__}: {exc}"
            _persist_smoke_report(out_root, report)
            print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2, default=str))
            for k, v in report["checks"].items():
                print(f"[P3B_SMOKE] {k}: ok={v.get('ok') if isinstance(v, dict) else v}", flush=True)
            if report.get("failure_reason"):
                print(f"[P3B_SMOKE] FAILURE: {report['failure_reason']}", flush=True)
        finally:
            _restore_supervisor_handlers()
    return 0 if report["ok"] else 1

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="Run the full T1 GPU smoke (only after independent audit authorization)")
    ap.add_argument("--stamp", default=None)
    ap.add_argument("--probe-envs", type=int, default=128)
    ap.add_argument("--graph-envs", type=int, default=128)
    ap.add_argument("--diag-envs", type=int, default=128)
    ap.add_argument("--scanner-collect-steps", type=int, default=320)
    ap.add_argument("--scanner-sample-rows", type=int, default=256)
    # internal child modes
    ap.add_argument("--child-parity", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child-inference", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child-scanner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child-graph", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child-diag", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=42, help=argparse.SUPPRESS)
    ap.add_argument("--aux-weight", type=float, default=1.0, help=argparse.SUPPRESS)
    ap.add_argument("--num-envs", type=int, default=1024, help=argparse.SUPPRESS)
    ap.add_argument("--envs", type=int, default=128, help=argparse.SUPPRESS)
    ap.add_argument("--batch-seed", type=int, default=1234, help=argparse.SUPPRESS)
    ap.add_argument("--max-collect-steps", type=int, default=160, help=argparse.SUPPRESS)
    ap.add_argument("--sample-rows", type=int, default=256, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--parity-role", default="", help=argparse.SUPPRESS)
    ap.add_argument("--snapshot-suffix", default="", help=argparse.SUPPRESS)
    return ap


def _child_ledger_guard(
    tag: str,
    fn,
    args,
    *,
    led_path=None,
    ps_path=None,
    allow_test: bool | None = None,
    gpu_apps_fn=None,
    process_checker=None,
) -> int:
    """P0 #1: direct child invocation never touches the GPU without a verified parent token or its own reservation."""
    led = Path(led_path) if led_path is not None else Path(os.environ.get("P3B_SMOKE_LEDGER", str(DEFAULT_LEDGER)))
    ps = Path(ps_path) if ps_path is not None else Path(os.environ.get("P3B_SMOKE_PROJECT_STATE", str(PROJECT_STATE)))
    allow = bool(allow_test) if allow_test is not None else (os.environ.get("P3B_SMOKE_ALLOW_TEST_LEDGER", "0") == "1")
    parent_run = os.environ.get("P3B_SMOKE_PARENT_RUN_ID", "")
    parent_tok = os.environ.get("P3B_SMOKE_PARENT_TOKEN", "")
    if parent_run and parent_tok:
        ok, errs, _ = BL.verify_active_run_ownership(
            led, run_id=parent_run, handshake_token=parent_tok, project_state_path=ps,
            consume_handshake=False, _allow_test_ledger_path=allow,
        )
        if not ok:
            print(f"[P3B_SMOKE] {tag} child refused: parent reservation verification failed: {' | '.join(errs)}", flush=True)
            return 2
        return int(fn(args))
    if parent_run or parent_tok:
        print(f"[P3B_SMOKE] {tag} child refused: incomplete parent reservation token", flush=True)
        return 2
    t0 = time.time()
    run_id = f"p3b_smoke_child_{tag}_{int(t0)}_{secrets.token_hex(4)}"
    try:
        BL.reserve_gpu_slot(
            led, run_id=run_id,
            record={"kind": "smoke_child_standalone", "tag": tag, "start_iso": now_iso(), "start_epoch": t0},
            project_state_path=ps, require_running=True, check_gpu_apps=True,
            gpu_apps_fn=(gpu_apps_fn if gpu_apps_fn is not None else BL.gpu_compute_apps),
            process_checker=(process_checker if process_checker is not None else scan_training_procs),
            pid=os.getpid(), _allow_test_ledger_path=allow,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[P3B_SMOKE] {tag} standalone child refused (GPU slot): {type(exc).__name__}: {exc}", flush=True)
        return 3
    rc = 1
    err = None
    try:
        rc = int(fn(args))
    except BaseException as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        rc = 1
    finally:
        t_end = time.time()
        rec = {
            "run_id": run_id, "attempt_id": run_id, "kind": "smoke_child_standalone", "tag": tag,
            "start_iso": now_iso(), "end_iso": now_iso(), "start_epoch": t0, "end_epoch": t_end,
            "wall_s": max(0.0, t_end - t0), "exitcode": int(rc),
            "status": "completed" if (rc == 0 and err is None) else "error", "error": err,
            "pid": os.getpid(),
        }
        try:
            BL.append_run(
                led, rec, project_state_path=ps, clear_active_if_run_id=run_id,
                expected_owner_run_id=run_id, _allow_test_ledger_path=allow,
            )
            rec["charged"] = True
        except Exception as fin_exc:  # noqa: BLE001
            rec["charged"] = False
            rec["ledger_error"] = f"{type(fin_exc).__name__}: {fin_exc}"
            pending_dir = Path(os.environ.get("P3B_SMOKE_PENDING_DIR", str(ROOT / "tmp" / "pending_charges")))
            try:
                pending_path = BL.write_pending_charge(
                    pending_dir, run_id, rec, error=f"ledger_append_failed: {rec['ledger_error']}",
                    owner_run_id=run_id, extra={"active_run_retained": True},
                )
                rec["pending_charge_path"] = str(pending_path)
            except Exception as p_exc:  # noqa: BLE001
                rec["pending_charge_error"] = f"{type(p_exc).__name__}: {p_exc}"
            try:
                BL.update_run_slot(
                    led, run_id=run_id,
                    updates={
                        "status": "ACCOUNTING_ERROR", "pending_charge_path": rec.get("pending_charge_path"),
                        "accounting_error": rec["ledger_error"], "validation_ok": False,
                    },
                    project_state_path=ps, enforce_owner=True, _allow_test_ledger_path=allow,
                )
            except Exception:  # noqa: BLE001
                pass
            print(
                f"[P3B_SMOKE] standalone child accounting failure (active_run retained, pending charge persisted): {rec['ledger_error']}",
                flush=True,
            )
            rc = rc if rc not in (0,) else 1
    return rc


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.child_parity:
        return _child_ledger_guard("parity", child_parity, args)
    if args.child_inference:
        return _child_ledger_guard("inference", child_inference, args)
    if args.child_scanner:
        return _child_ledger_guard("scanner", child_scanner, args)
    if args.child_graph:
        return _child_ledger_guard("graph", child_graph, args)
    if args.child_diag:
        return _child_ledger_guard("diag", child_diag, args)
    plan = {
        "mode": "dry_run" if not args.execute else "execute",
        "script": str(Path(__file__).resolve()),
        "requires_gpu": True,
        "note": "T1 GPU smoke is NOT run during T0-B; run only after independent audit authorization.",
        "checks": [
            "1 matched controls parity seeds 42/43 (aux 0.0 vs 1.0, 1024 envs, hook)",
            "2a fresh 1024-env 15-iter WM-only run (150 WM steps, finite, nonzero depth_enc/height_head, zero ac.actor change)",
            "2b ac.act_inference no-grad contract (finite, 469-d, 0 height_head calls, bitwise invariant to head perturbation)",
            "2c ExactHeightScanner vs independent full-grid crop [2:9,4:13] <= 1e-5 m",
            "3 CUDA graph 3 warmups + capture on call 4 + 2 changed-input replays + target-only change vs eager replica",
            "4 fixed eager diagnostics (recon vs aux encoder grads, preclip norm, recon L1, horizon k=1..8, z dispersion, scan MAE flat/edge vs 0.0)",
            "5 save/reload 15->16 fresh subprocess, memory/timings, Stage 3-1 budget projection vs 9.0 GPU-h advisory line",
        ],
        "probe_envs": args.probe_envs,
        "graph_envs": args.graph_envs,
        "diag_envs": args.diag_envs,
    }
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    return run_all(args)


if __name__ == "__main__":
    sys.exit(main())
