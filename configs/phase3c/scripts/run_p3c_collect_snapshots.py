#!/usr/bin/env python3
"""Phase 3C T0-B frozen snapshot collection (GPU execution ONLY with ``--execute``).

Dry-run (default) prints the exact plan and exits 0 without touching the GPU.
With ``--execute``, runs the 5 preregistered serialized GPU collection runs, each in its own
subprocess logged to ``artifacts/phase3c/budget_ledger.json``:
  1. pool_s42_from_B       <- B42-D @ 4000, seed 4201
  2. pool_s42_from_Dp      <- D'42 @ 4000, seed 4202
  3. pool_s43_from_B       <- B43-D @ 4000, seed 4301
  4. pool_s43_from_Dp      <- D'43 @ 4000, seed 4302
  5. pool_s42_from_B_rep2  <- repeat control of B42-D @ 4000, seed 4201

Hard invariants: matched 1024-env depth config, Train-8 clips ONLY (zero Unseen-4 or other
clip frames in the buffer or sampled windows), zero parameter/buffer/optimizer mutation,
frozen checkpoint disk SHA-256 unchanged, and a repeat-control nondeterminism report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import budget_ledger_p3c as BL  # noqa: E402
import p3c_common as C  # noqa: E402

FLOAT_KEYS = ("s", "s1", "a", "a_prev", "xi_dyn", "xi_raw", "contact", "mask", "aux_height_tgt")
UINT8_KEYS = ("depth0", "depth1", "recon_in", "recon_tgt")
META_KEYS = (
    "window_env", "window_age0", "window_f_start", "window_clip_id", "window_terrain_id",
    "window_episode_uid", "window_ep_step", "window_done_last_step",
    "clip_id", "terrain_id", "env_id", "ep_step", "episode_uid", "depth_delay", "done_at_s1",
    "sample_window_idx", "sample_step",
)
SNAPSHOT_SCHEMA = "phase3c_snapshot_pool_v1"
META_SCHEMA = "phase3c_snapshot_meta_v1"


def _cpu(t: Any, dtype: Any | None = None) -> Any:
    out = t.detach()
    if dtype is not None:
        out = out.to(dtype)
    return out.cpu().contiguous().clone()


def _state_tensors(r: Any) -> dict[str, Any]:
    mods = [("ac", r.ac), ("depth_enc", r.depth_enc), ("pol_norm", r.pol_norm), ("wm", r.wm), ("latent_dec", r.latent_dec), ("height_head", r.height_head), ("critic", r.critic)]
    d = C.collect_module_tensors(mods)
    d.update(C.collect_muon_adam_optimizer_tensors(r.opt_wm, "opt_wm"))
    d.update(C.collect_muon_adam_optimizer_tensors(r.opt_pi, "opt_pi"))
    d.update(C.collect_muon_adam_optimizer_tensors(r.opt_v, "opt_v"))
    d.update(C.collect_xi_tensors(r))
    return d


def _noop_factory(counter: dict[str, int], key: str):
    def _noop(*_a: Any, **_k: Any) -> None:
        counter[key] = int(counter.get(key, 0)) + 1
        return None

    return _noop


def _forbid(name: str):
    def _raise(*_a: Any, **_k: Any) -> None:
        raise RuntimeError(f"Phase 3C zero-mutation tripwire fired: {name} called during frozen collection")

    return _raise


def _sample_one_batch(r: Any, pool: dict[str, Any], collector: dict[str, Any], ep_uid_ring: Any, terrain_lookup: Any, seed: int, unflatten_state: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    b = r.buffer
    dev = b.device
    k = C.WM_WINDOW
    B, Bz, Br = C.WM_BATCH, C.LATENT_WINDOWS, C.LATENT_RECON_IMAGES
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    w = b.sample_complete_windows(B, k)
    if w is None:
        raise RuntimeError("sample_complete_windows returned None (no complete 8-step window)")
    mask = w["mask"].detach().float()
    if tuple(mask.shape) != (B, k):
        raise RuntimeError(f"window mask shape {tuple(mask.shape)} != {(B, k)}")
    if not bool((mask == 1).all().item()):
        raise RuntimeError("complete window mask is not all ones")
    depth0, depth1, recon_in, recon_tgt = b.window_depths(w["age0"], w["env"], k, Bz, Br)
    exp_shapes = {"depth0": (B, 8, 20, 30), "depth1": (Bz, k, 8, 20, 30), "recon_in": (Br, 8, 20, 30), "recon_tgt": (Br, 8, 20, 30)}
    got_shapes = {"depth0": tuple(depth0.shape), "depth1": tuple(depth1.shape), "recon_in": tuple(recon_in.shape), "recon_tgt": tuple(recon_tgt.shape)}
    if got_shapes != exp_shapes:
        raise RuntimeError(f"depth shapes {got_shapes} != {exp_shapes}")
    q = {}
    for name, x in (("depth0", depth0), ("depth1", depth1), ("recon_in", recon_in), ("recon_tgt", recon_tgt)):
        qi = C.depth_quantize(x)
        if not torch.equal(C.depth_dequantize(qi), x):
            raise RuntimeError(f"uint8 quantize/dequantize roundtrip failed for {name}")
        q[name] = _cpu(qi)
    del depth0, depth1, recon_in, recon_tgt
    xi_dyn = w["xi_dyn"].detach().float()
    xi_raw = r.xi_of(w["env"], xi_dyn[:, 0]).float()
    if tuple(xi_raw.shape) != (B, int(r.mdp.xi_dim)):
        raise RuntimeError(f"xi_raw shape {tuple(xi_raw.shape)} != {(B, int(r.mdp.xi_dim))}")
    _ = r.mdp.normalize_xi(xi_raw)  # sanity: own frozen normalization applies cleanly
    flat_s1 = w["s1"][:Bz].flatten(0, 1)[:Br].float()
    bp1, bR1, *_ = unflatten_state(flat_s1)
    with torch.no_grad():
        aux_tgt = r.mdp.tracker_scan(r.mdp.scan(bp1, bR1)).detach().float()
    if tuple(aux_tgt.shape) != (Br, 63) or aux_tgt.dtype != torch.float32 or not bool(torch.isfinite(aux_tgt).all().item()):
        raise RuntimeError(f"invalid auxiliary height target: shape={tuple(aux_tgt.shape)} dtype={aux_tgt.dtype}")

    # ---- metadata from the replay buffer (rows aligned with buffer._row) ----
    steps = torch.arange(k, device=dev, dtype=torch.long)
    rows_win = b._row(w["age0"][:, None] + steps[None, :])  # (B,k)
    env_col = w["env"][:, None].expand_as(rows_win)
    f_rows = b.data["f"][rows_win, env_col].long()
    clip_rows = r.motion.clip_id[f_rows].long()
    C.assert_train8_only(clip_rows, context=f"{pool['name']}/b{seed}: window clip rows")
    if not bool((clip_rows == clip_rows[:, :1]).all().item()):
        raise RuntimeError("sampled window crosses clip ids")
    ter_rows = terrain_lookup[clip_rows]
    uid_rows = ep_uid_ring[rows_win, env_col]
    if not bool((uid_rows == uid_rows[:, :1]).all().item()):
        raise RuntimeError("sampled window crosses episode_uid")
    done_rows = b.data["done"][rows_win, env_col].bool()
    if bool(done_rows[:, :-1].any().item()):
        raise RuntimeError("complete window contains an interior done flag")
    rows_start = b._row(w["age0"])
    window_ep_step = b.data["ep_step"][rows_start, w["env"]].long()
    window_delay = b.data["depth_delay"][rows_start, w["env"]].long()
    if window_delay.numel() and (int(window_delay.min().item()) < 0 or int(window_delay.max().item()) > 1):
        raise RuntimeError("depth_delay outside {0,1}")

    ar = torch.arange(Br, device=dev, dtype=torch.long)
    b_idx = ar // k
    j_idx = ar % k
    age_r = w["age0"][b_idx] + j_idx
    env_r = w["env"][b_idx]
    rows_r = b._row(age_r)
    f_r = b.data["f"][rows_r, env_r].long()
    clip_r = r.motion.clip_id[f_r].long()
    C.assert_train8_only(clip_r, context=f"{pool['name']}/b{seed}: recon clip rows")
    ter_r = terrain_lookup[clip_r]
    uid_r = ep_uid_ring[rows_r, env_r]
    if not bool(torch.equal(clip_r, clip_rows[b_idx, j_idx].long())):
        raise RuntimeError("recon clip mismatch vs window")
    if not bool(torch.equal(uid_r, uid_rows[b_idx, j_idx])):
        raise RuntimeError("recon episode_uid mismatch vs window")
    ep_step_r = b.data["ep_step"][rows_r, env_r].long()
    delay_r = b.data["depth_delay"][rows_r, env_r].long()
    done_r = b.data["done"][rows_r, env_r].bool()

    batch: dict[str, Any] = {
        "schema_version": "phase3c_snapshot_batch_v1",
        "batch_name": f"{pool['name']}_b{seed}",
        "pool_name": pool["name"],
        "seed_group": int(pool["seed_group"]),
        "kind": pool["kind"],
        "collector_checkpoint": collector["key"],
        "batch_seed": int(seed),
        "s": _cpu(w["s"], torch.float32),
        "s1": _cpu(w["s1"], torch.float32),
        "a": _cpu(w["a"], torch.float32),
        "a_prev": _cpu(w["a_prev"], torch.float32),
        "xi_dyn": _cpu(xi_dyn, torch.float32),
        "xi_raw": _cpu(xi_raw, torch.float32),
        "contact": _cpu(w["contact"], torch.float32),
        "mask": _cpu(mask, torch.float32),
        "aux_height_tgt": _cpu(aux_tgt, torch.float32),
        "depth0": q["depth0"],
        "depth1": q["depth1"],
        "recon_in": q["recon_in"],
        "recon_tgt": q["recon_tgt"],
        "window_env": _cpu(w["env"], torch.int64),
        "window_age0": _cpu(w["age0"], torch.int64),
        "window_f_start": _cpu(f_rows[:, 0], torch.int64),
        "window_clip_id": _cpu(clip_rows[:, 0], torch.int64),
        "window_terrain_id": _cpu(ter_rows[:, 0], torch.int64),
        "window_episode_uid": _cpu(uid_rows[:, 0], torch.int64),
        "window_ep_step": _cpu(window_ep_step, torch.int64),
        "window_done_last_step": _cpu(done_rows[:, -1], torch.bool),
        "clip_id": _cpu(clip_r, torch.int64),
        "terrain_id": _cpu(ter_r, torch.int64),
        "env_id": _cpu(env_r, torch.int64),
        "ep_step": _cpu(ep_step_r, torch.int64),
        "episode_uid": _cpu(uid_r, torch.int64),
        "depth_delay": _cpu(delay_r, torch.uint8),
        "done_at_s1": _cpu(done_r, torch.bool),
        "sample_window_idx": _cpu(b_idx, torch.int64),
        "sample_step": _cpu(j_idx, torch.int64),
    }
    finite_map = {key: bool(torch.isfinite(batch[key]).all().item()) for key in FLOAT_KEYS}
    if not all(finite_map.values()):
        raise RuntimeError(f"non-finite sampled float tensors: {[k for k, v in finite_map.items() if not v]}")
    schema_report = C.validate_snapshot_batch_schema(batch)
    digest = C.tensor_bundle_digest(C.snapshot_tensors_of(batch))
    wclip = batch["window_clip_id"]
    rclip = batch["clip_id"]
    wuid = batch["window_episode_uid"]
    clip_counts = {str(c): int((wclip == c).sum().item()) for c in C.TRAIN8}
    recon_clip_counts = {str(c): int((rclip == c).sum().item()) for c in C.TRAIN8}
    unique_eps = {str(c): int(torch.unique(wuid[wclip == c]).numel()) for c in C.TRAIN8}
    unique_eps_recon = {str(c): int(torch.unique(batch["episode_uid"][rclip == c]).numel()) for c in C.TRAIN8}
    stats = {
        "batch_name": batch["batch_name"],
        "batch_seed": int(seed),
        "digest": digest,
        "shapes": {k_: list(v_.shape) for k_, v_ in batch.items() if hasattr(v_, "shape")},
        "finite_all": True,
        "finite_by_key": finite_map,
        "mask_all_ones": True,
        "clip_counts": clip_counts,
        "recon_clip_counts": recon_clip_counts,
        "unique_window_episodes_per_clip": unique_eps,
        "unique_recon_episodes_per_clip": unique_eps_recon,
        "window_episode_uid_unique": int(torch.unique(wuid).numel()),
        "recon_episode_uid_unique": int(torch.unique(batch["episode_uid"]).numel()),
        "depth_delay_counts": {str(int(v)): int((batch["depth_delay"] == v).sum().item()) for v in (0, 1)},
        "window_ep_step_min": int(window_ep_step.min().item()) if window_ep_step.numel() else None,
        "window_ep_step_max": int(window_ep_step.max().item()) if window_ep_step.numel() else None,
        "window_done_last_step_count": int(done_rows[:, -1].sum().item()),
        "schema_ok": True,
        "schema_keys": schema_report["keys"],
        "sample_index_alignment": schema_report["sample_index_alignment"],
        "recon_to_window_metadata_alignment": schema_report["recon_to_window_metadata_alignment"],
    }
    return batch, stats


def _child_collect(pool_name: str, args: argparse.Namespace) -> int:
    if args.ledger:
        ok, errs = BL.verify_child_ownership(
            Path(args.ledger), run_id=str(args.run_id), handshake_token=str(args.handshake_token),
            pid=os.getpid(), project_state_path=Path(args.project_state),
        )
        if not ok:
            print(json.dumps({"child": "collect", "pool": pool_name, "ownership_ok": False, "errors": errs}, indent=2))
            return 40
    C.prepare_runtime_env()
    import torch
    from instinct_mj.rl.supermimic.mdp import unflatten_state

    pool = C.POOL_BY_NAME[pool_name]
    collector = C.CHECKPOINT_BY_KEY[pool["collector"]]
    cp = C.resolve_checkpoint_paths(collector, with_sha=True)
    lock_check = C.verify_against_frozen_lock(collector, cp, with_sha=True, require_present=True)
    ck_info = C.inspect_checkpoint_files(cp["model_path"], cp["state_path"], expected_iter=collector["iteration"], expected_seed=collector["train_seed"], expected_aux=collector["aux_height_weight"])
    t_child = time.time()
    cuda_mem_start = C.cuda_mem_info_mib("cuda:0")
    env, vec, r, agent, cfg_info = C.build_matched_env_and_runner(
        seed=int(pool["collection_seed"]), aux_weight=float(collector["aux_height_weight"]),
        num_envs=C.NUM_ENVS, device="cuda:0", metadata_cache=(args.metadata_cache != "off"), require_train8=True,
    )
    r.load(cp["model_path"])
    resume_state = C.setup_training_with_resume_lock(r, context=f"{pool_name}: collector")
    load_check = C.verify_loaded_state_against_disk(r, cp["model_path"], cp["state_path"], collector)
    cfg_report = C.assert_matched_runner_cfg(r, float(collector["aux_height_weight"]))
    depth_spec_info = C.depth_spec_report(r.depth_spec)
    if not depth_spec_info["offsets_match_expected"]:
        raise RuntimeError(f"depth frame offsets mismatch: {depth_spec_info}")
    if float(collector["aux_height_weight"]) == 0.0 and r.height_head is not None:
        raise RuntimeError("B-D collector unexpectedly has height_head")
    for mod in (r.ac, r.pol_norm, r.wm, r.depth_enc, r.latent_dec, r.height_head):
        if mod is not None:
            mod.eval()
            if mod.training:
                raise RuntimeError("module failed to enter eval mode")
    before_state = C.snapshot_tensors(_state_tensors(r))
    before_digest = C.tensor_bundle_digest(before_state)

    # ---- freeze running statistics + zero-mutation tripwires during collect ----
    counter: dict[str, int] = {}
    orig_pol_update = r.pol_norm.update
    orig_wm_in_update = r.wm.in_norm.update
    orig_z_update = r.wm.update_z_stats
    orig_opt_step = r.opt_wm.step
    orig_opt_zero = r.opt_wm.zero_grad
    r.pol_norm.update = _noop_factory(counter, "pol_norm_update")
    r.wm.in_norm.update = _noop_factory(counter, "wm_in_norm_update")
    r.wm.update_z_stats = _forbid("wm.update_z_stats")
    r.opt_wm.step = _forbid("opt_wm.step")
    r.opt_wm.zero_grad = _forbid("opt_wm.zero_grad")

    b = r.buffer
    dev = b.device
    T, N = int(b.T), int(b.N)
    ep_counter = torch.zeros(N, dtype=torch.int64, device=dev)
    env_ids = torch.arange(N, dtype=torch.int64, device=dev)
    ep_uid_ring = torch.full((T, N), -1, dtype=torch.int64, device=dev)
    orig_add = b.add
    added = {"n": 0}

    def hooked_add(tr: dict[str, Any]):
        row = int(b.ptr)
        ep_uid_ring[row] = ep_counter * N + env_ids
        ep_counter.add_(tr["done"].bool().long())
        added["n"] += 1
        return orig_add(tr)

    b.add = hooked_add
    stats_collect = {"ep_len": [], "term": [], "done": [], "jl_soft": [], "rec_episodes": [], "rec_samples": []}
    t_collect = time.time()
    try:
        r.collect(int(r.cfg["warmup_steps"]), stats_collect)
    finally:
        b.add = orig_add
        r.pol_norm.update = orig_pol_update
        r.wm.in_norm.update = orig_wm_in_update
        r.wm.update_z_stats = orig_z_update
        r.opt_wm.step = orig_opt_step
        r.opt_wm.zero_grad = orig_opt_zero
    collect_s = time.time() - t_collect
    if added["n"] != int(r.cfg["warmup_steps"]):
        raise RuntimeError(f"buffer.add called {added['n']} times != warmup_steps {int(r.cfg['warmup_steps'])}")
    if int(b.size) != int(r.cfg["warmup_steps"]):
        raise RuntimeError(f"buffer size {b.size} != warmup_steps {int(r.cfg['warmup_steps'])}")

    # ---- verify Train-8-only buffer content and episode_uid continuity ----
    rows_all = b._row(torch.arange(b.size, device=dev))
    clip_f = r.motion.clip_id[b.data["f"][rows_all].long()].long()
    clip_f1 = r.motion.clip_id[b.data["f1"][rows_all].long()].long()
    buf_clip_f = C.assert_train8_only(clip_f, context=f"{pool_name}: buffer f")
    buf_clip_f1 = C.assert_train8_only(clip_f1, context=f"{pool_name}: buffer f1")
    uid_all = ep_uid_ring[rows_all]
    if bool((uid_all < 0).any().item()):
        raise RuntimeError("episode_uid ring contains unwritten entries")
    done_all = b.data["done"][rows_all].bool()
    if int(b.size) > 1:
        expect_next = uid_all[:-1] + done_all[:-1].long() * N
        if not bool(torch.equal(uid_all[1:], expect_next)):
            raise RuntimeError("episode_uid continuity check failed")
    buf_finite = {}
    for key in ("s", "s1", "a", "a_prev", "contact", "xi_dyn"):
        buf_finite[key] = bool(torch.isfinite(b.data[key][rows_all]).all().item())

    mb = next(iter(r.unwrapped.scene["motion_reference"].motion_buffers.values()))
    terrain_lookup = mb._all_motion_terrain_ids.to(dev).long()
    batches: list[dict[str, Any]] = []
    batch_stats: list[dict[str, Any]] = []
    t_sample = time.time()
    for seed in C.BATCH_SEEDS:
        batch, bstats = _sample_one_batch(r, pool, collector, ep_uid_ring, terrain_lookup, int(seed), unflatten_state)
        batches.append(batch)
        batch_stats.append(bstats)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sample_s = time.time() - t_sample

    after_state = _state_tensors(r)
    inv_rep = C.assert_tensors_unchanged(before_state, after_state, context=f"{pool_name}: frozen collector")
    cp_after = C.resolve_checkpoint_paths(collector, with_sha=True)
    disk_unchanged = (
        cp_after["model_sha256"] == cp["model_sha256"]
        and cp_after["state_sha256"] == cp["state_sha256"]
        and cp_after["model_path"] == cp["model_path"]
        and cp_after["state_path"] == cp["state_path"]
    )
    if not disk_unchanged:
        raise RuntimeError("frozen checkpoint disk SHA-256 changed during collection")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_alloc_mib = float(torch.cuda.max_memory_allocated() / (1024.0**2))
        peak_reserved_mib = float(torch.cuda.max_memory_reserved() / (1024.0**2))
    else:
        peak_alloc_mib = peak_reserved_mib = None
    cuda_mem_end = C.cuda_mem_info_mib("cuda:0")
    probe_coverage = C.audit_probe_coverage(pool_name, batches, raise_on_fail=True)
    schema_all_ok = all(bool(bs.get("schema_ok")) for bs in batch_stats)
    if not schema_all_ok:
        raise RuntimeError("snapshot batch schema validation failed for at least one batch")
    meta_stats = dict(cfg_info.get("metadata_cache", {}))
    agg_clip = {str(c): int(sum(bs["clip_counts"][str(c)] for bs in batch_stats)) for c in C.TRAIN8}
    agg_recon_clip = {str(c): int(sum(bs["recon_clip_counts"][str(c)] for bs in batch_stats)) for c in C.TRAIN8}
    # unique episodes across batches need pool-level union; recompute from CPU tensors
    all_w_uid = torch.cat([b_["window_episode_uid"] for b_ in batches])
    all_w_clip = torch.cat([b_["window_clip_id"] for b_ in batches])
    union_eps_per_clip = {str(c): int(torch.unique(all_w_uid[all_w_clip == c]).numel()) for c in C.TRAIN8}
    all_r_uid = torch.cat([b_["episode_uid"] for b_ in batches])
    all_r_clip = torch.cat([b_["clip_id"] for b_ in batches])
    union_recon_eps_per_clip = {str(c): int(torch.unique(all_r_uid[all_r_clip == c]).numel()) for c in C.TRAIN8}
    out_dir = C.snapshot_pool_dir(pool_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    batches_path = out_dir / "batches.pt"
    payload = {
        "schema_version": SNAPSHOT_SCHEMA,
        "pool_name": pool_name,
        "seed_group": int(pool["seed_group"]),
        "kind": pool["kind"],
        "collector_checkpoint": collector["key"],
        "collector_train_seed": int(collector["train_seed"]),
        "collector_aux_height_weight": float(collector["aux_height_weight"]),
        "collection_seed": int(pool["collection_seed"]),
        "batch_seeds": list(C.BATCH_SEEDS),
        "created_at": BL.epoch_to_iso(time.time()),
        "batches": batches,
    }
    C.atomic_torch_save(batches_path, payload)
    sha = C.sha256_file(batches_path)
    meta = {
        "schema_version": META_SCHEMA,
        "pool_name": pool_name,
        "seed_group": int(pool["seed_group"]),
        "kind": pool["kind"],
        "collector_checkpoint": collector["key"],
        "collector_train_seed": int(collector["train_seed"]),
        "collector_aux_height_weight": float(collector["aux_height_weight"]),
        "collection_seed": int(pool["collection_seed"]),
        "batch_seeds": list(C.BATCH_SEEDS),
        "batches_pt": str(batches_path),
        "batches_pt_sha256": sha,
        "batch_digests": {bs["batch_name"]: bs["digest"] for bs in batch_stats},
        "batch_summaries": batch_stats,
        "clip_distribution": {
            "train8_ids": list(C.TRAIN8),
            "unseen4_ids": list(C.UNSEEN4),
            "window_clip_counts": agg_clip,
            "recon_clip_counts": agg_recon_clip,
            "window_unique_episodes_per_clip": union_eps_per_clip,
            "recon_unique_episodes_per_clip": union_recon_eps_per_clip,
            "window_unique_episode_total": int(torch.unique(all_w_uid).numel()),
            "recon_unique_episode_total": int(torch.unique(all_r_uid).numel()),
        },
        "unseen_clip_count": 0,
        "outside_train8_count": 0,
        "finite_all": True,
        "depth_spec": depth_spec_info,
        "resume_lock": resume_state,
        "load_verification": load_check,
        "probe_coverage": probe_coverage,
        "schema_validation": {"all_ok": True, "per_batch": {bs["batch_name"]: {"schema_ok": bs["schema_ok"], "schema_keys": bs["schema_keys"], "sample_index_alignment": bs["sample_index_alignment"], "recon_to_window_metadata_alignment": bs["recon_to_window_metadata_alignment"]} for bs in batch_stats}},
        "scan_dependency": {
            "r_mdp_scan": "ExactHeightScanner world-coordinate ray casts over the static full 815-tile terrain layout",
            "env_id_or_origin_required": False,
            "verified": "all 815 terrains are deterministic primitive-geom tiles on the CompactFiledTerrainGenerator row-major grid; s/s1 stored in world coordinates",
        },
        "buffer_checks": {
            "size": int(b.size),
            "warmup_steps": int(r.cfg["warmup_steps"]),
            "buffer_clip_f": buf_clip_f,
            "buffer_clip_f1": buf_clip_f1,
            "buffer_finite_by_key": buf_finite,
            "buffer_all_finite": bool(all(buf_finite.values())),
            "motion_weights_after_collect": C.verify_motion_weights_train8(mb),
            "episode_uid_ring_contiguous": True,
            "early_done_in_windows": 0,
            "collect_disabled_updates": {
                "pol_norm_update_calls_attempted": int(counter.get("pol_norm_update", 0)),
                "wm_in_norm_update_calls_attempted": int(counter.get("wm_in_norm_update", 0)),
                "note": "collect() calls pol_norm.update and wm.in_norm.update every step; both were frozen as no-ops",
            },
        },
        "invariants": {
            "tensor_state": inv_rep,
            "xi_tensors_included_in_state_digest": bool(any(k.startswith("mdp.xi_") for k in before_state)),
            "state_digest_before": before_digest,
            "disk_sha_before": {"model_sha256": cp["model_sha256"], "state_sha256": cp["state_sha256"], "model_bytes": cp["model_bytes"], "state_bytes": cp["state_bytes"]},
            "disk_sha_after": {"model_sha256": cp_after["model_sha256"], "state_sha256": cp_after["state_sha256"]},
            "disk_unchanged": bool(disk_unchanged),
        },
        "checkpoint_contract": ck_info,
        "frozen_lock_cross_check": lock_check,
        "config_check": cfg_report,
        "config": {
            "env": cfg_info["env_cfg"],
            "agent": cfg_info["agent_cfg"],
            "weights_info": cfg_info["weights_info"],
            "device": "cuda:0",
            "legacy_use_metadata_cache_flag": False,
            "metadata_cache_mode": str(args.metadata_cache),
            "metadata_cache_enabled": bool(args.metadata_cache != "off"),
            "metadata_cache_lossless_verified": bool(meta_stats.get("lossless_verified", False)),
            "metadata_cache_verified_by_build": bool(cfg_info.get("metadata_cache_verified", False)),
            "metadata_cache": meta_stats,
            "metadata_cache_note": (
                "Matched Phase 3B training used a verified lossless metadata.yaml cache (raw SHA-256 + double-parse equality); "
                "literal uncached parsing costs ~400 s per 1024-env build. --metadata-cache off reproduces literal uncached behavior."
            ),
        },
        "timings": {"collect_s": collect_s, "sampling_s": sample_s, "child_total_s": time.time() - t_child},
        "peak_vram": {
            "cuda_mem_info_start": cuda_mem_start,
            "cuda_mem_info_end": cuda_mem_end,
            "torch_peak_allocated_mib": peak_alloc_mib,
            "torch_peak_reserved_mib": peak_reserved_mib,
        },
        "cuda_mem_info_start": cuda_mem_start,
        "cuda_mem_info_end": cuda_mem_end,
        "torch_peak_allocated_mib": peak_alloc_mib,
        "torch_peak_reserved_mib": peak_reserved_mib,
        "generated_at": BL.epoch_to_iso(time.time()),
        "pid": os.getpid(),
    }
    C.atomic_write_json(out_dir / "meta.json", meta)
    print(json.dumps({"child": "collect", "pool": pool_name, "ok": True, "batches_pt_sha256": sha, "collect_s": collect_s, "sampling_s": sample_s, "meta": str(out_dir / "meta.json")}, indent=2))
    return 0


def _compare_batch(batch_a: dict[str, Any], batch_b: dict[str, Any]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {"batch_name": batch_a["batch_name"], "batch_seed": int(batch_a["batch_seed"]), "float": {}, "uint8": {}, "meta": {}}
    for key in FLOAT_KEYS:
        a, b = batch_a[key], batch_b[key]
        ad, bd = a.double(), b.double()
        diff = (ad - bd).abs()
        n_diff = int((diff > 0).sum().item())
        out["float"][key] = {
            "bitwise_equal": bool(torch.equal(a, b)),
            "max_abs_diff": float(diff.max().item()) if diff.numel() else 0.0,
            "n_diff_elements": n_diff,
            "n_elements": int(diff.numel()),
            "mean_a": float(ad.mean().item()) if ad.numel() else None,
            "mean_b": float(bd.mean().item()) if bd.numel() else None,
            "std_a": float(ad.std(unbiased=False).item()) if ad.numel() > 1 else 0.0,
            "std_b": float(bd.std(unbiased=False).item()) if bd.numel() > 1 else 0.0,
            "mean_diff": float((ad - bd).mean().item()) if ad.numel() else 0.0,
        }
    for key in UINT8_KEYS:
        a, b = batch_a[key], batch_b[key]
        diff = (a.to(torch.int16) - b.to(torch.int16)).abs()
        n_diff = int((diff > 0).sum().item())
        out["uint8"][key] = {
            "bitwise_equal": bool(torch.equal(a, b)),
            "max_uint8_diff": int(diff.max().item()) if diff.numel() else 0,
            "n_diff_elements": n_diff,
            "n_elements": int(diff.numel()),
            "frac_diff": (float(n_diff) / float(diff.numel())) if diff.numel() else 0.0,
        }
    for key in META_KEYS:
        if key not in batch_a or key not in batch_b:
            continue
        a, b = batch_a[key], batch_b[key]
        eq = bool(torch.equal(a, b))
        rec: dict[str, Any] = {"bitwise_equal": eq}
        if not eq and a.numel():
            rec["n_diff_elements"] = int((a != b).sum().item())
        if key in ("window_env", "window_age0", "window_clip_id", "env_id", "clip_id", "episode_uid", "window_episode_uid"):
            rec["equal_fraction"] = float((a == b).float().mean().item()) if a.numel() else 1.0
        out["meta"][key] = rec
    # earliest divergence indices
    sa, sb = batch_a["s"], batch_b["s"]
    win_diff = (sa != sb).reshape(sa.shape[0], -1).any(-1)
    out["first_diverging_window_s"] = int(torch.nonzero(win_diff, as_tuple=False)[0].item()) if bool(win_diff.any().item()) else None
    da, db = batch_a["depth0"], batch_b["depth0"]
    d_diff = (da != db).reshape(da.shape[0], -1).any(-1)
    out["first_diverging_window_depth0"] = int(torch.nonzero(d_diff, as_tuple=False)[0].item()) if bool(d_diff.any().item()) else None
    clip_a = batch_a["window_clip_id"]
    clip_b = batch_b["window_clip_id"]
    out["clip_counts_a"] = {str(c): int((clip_a == c).sum().item()) for c in C.TRAIN8}
    out["clip_counts_b"] = {str(c): int((clip_b == c).sum().item()) for c in C.TRAIN8}
    out["clip_counts_equal"] = out["clip_counts_a"] == out["clip_counts_b"]
    out["unique_episodes_a"] = int(torch.unique(batch_a["window_episode_uid"]).numel())
    out["unique_episodes_b"] = int(torch.unique(batch_b["window_episode_uid"]).numel())
    out["unique_episodes_equal"] = out["unique_episodes_a"] == out["unique_episodes_b"]
    return out


def compare_repeat_pools(pool_a_name: str, pool_b_name: str) -> dict[str, Any]:
    import torch

    pa = C.snapshot_pool_dir(pool_a_name)
    pb = C.snapshot_pool_dir(pool_b_name)
    fa, fb = pa / "batches.pt", pb / "batches.pt"
    if not fa.is_file() or not fb.is_file():
        raise FileNotFoundError(f"repeat control pools missing: {fa.is_file()} {fb.is_file()}")
    da = torch.load(fa, map_location="cpu", weights_only=False)
    db = torch.load(fb, map_location="cpu", weights_only=False)
    ma = json.loads((pa / "meta.json").read_text(encoding="utf-8"))
    mb = json.loads((pb / "meta.json").read_text(encoding="utf-8"))
    ba, bb = da["batches"], db["batches"]
    if len(ba) != 4 or len(bb) != 4:
        raise RuntimeError("repeat pools must contain 4 batches each")
    per_batch = [_compare_batch(x, y) for x, y in zip(ba, bb)]
    all_float_bitwise = all(v["bitwise_equal"] for pb_ in per_batch for v in pb_["float"].values())
    all_uint8_bitwise = all(v["bitwise_equal"] for pb_ in per_batch for v in pb_["uint8"].values())
    all_meta_bitwise = all(v["bitwise_equal"] for pb_ in per_batch for v in pb_["meta"].values())
    global_max_diff = max(max(v["max_abs_diff"] for v in pb_["float"].values()) for pb_ in per_batch)
    total_diff_depth0 = sum(pb_["uint8"]["depth0"]["n_diff_elements"] for pb_ in per_batch)
    report = {
        "schema_version": "phase3c_repeat_control_v1",
        "generated_at": BL.epoch_to_iso(time.time()),
        "pool_a": pool_a_name,
        "pool_b": pool_b_name,
        "collection_seed_a": int(da.get("collection_seed", -1)),
        "collection_seed_b": int(db.get("collection_seed", -1)),
        "collector_checkpoint_a": da.get("collector_checkpoint"),
        "collector_checkpoint_b": db.get("collector_checkpoint"),
        "batch_seeds": da.get("batch_seeds"),
        "batches_pt_sha256_a": C.sha256_file(fa),
        "batches_pt_sha256_b": C.sha256_file(fb),
        "meta_sha256_a": C.sha256_file(pa / "meta.json"),
        "meta_sha256_b": C.sha256_file(pb / "meta.json"),
        "summary": {
            "all_float_bitwise_identical": bool(all_float_bitwise),
            "all_uint8_depth_bitwise_identical": bool(all_uint8_bitwise),
            "all_metadata_bitwise_identical": bool(all_meta_bitwise),
            "fully_bitwise_identical": bool(all_float_bitwise and all_uint8_bitwise and all_meta_bitwise),
            "max_abs_diff_all_float_keys": float(global_max_diff),
            "total_depth0_diff_elements": int(total_diff_depth0),
            "clip_counts_equal_all_batches": all(pb_["clip_counts_equal"] for pb_ in per_batch),
            "unique_episodes_equal_all_batches": all(pb_["unique_episodes_equal"] for pb_ in per_batch),
        },
        "per_batch": per_batch,
        "note": (
            "Honest repeat-control comparison of two independent GPU collections with the same collector "
            "checkpoint and collection_seed=4201. MuJoCo/Warp native physics is not guaranteed bitwise "
            "deterministic; any divergence is quantified here. All T1/T2 cross-model comparisons use one "
            "single saved snapshot per pool (zero collection divergence)."
        ),
    }
    return report


def _run_child(cmd: list[str], log_path: Path, wall_cap_s: float) -> dict[str, Any]:
    return C.run_child_subprocess(cmd, log_path, wall_cap_s)

def _dry_run_plan(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    pools_out = []
    ok = True
    selected = _selected_pools(args)
    for pool in selected:
        collector = C.CHECKPOINT_BY_KEY[pool["collector"]]
        entry: dict[str, Any] = {"pool_name": pool["name"], "seed_group": pool["seed_group"], "kind": pool["kind"], "collector_checkpoint": collector["key"], "collector_train_seed": collector["train_seed"], "collector_aux_height_weight": collector["aux_height_weight"], "collection_seed": pool["collection_seed"], "batch_seeds": list(C.BATCH_SEEDS), "outputs": {"batches_pt": str(C.snapshot_pool_dir(pool["name"]) / "batches.pt"), "meta_json": str(C.snapshot_pool_dir(pool["name"]) / "meta.json")}}
        try:
            cp = C.resolve_checkpoint_paths(collector, with_sha=False)
            entry["checkpoint_files"] = cp
            entry["frozen_lock_cross_check"] = C.verify_against_frozen_lock(collector, cp, with_sha=False)
        except Exception as exc:  # noqa: BLE001
            entry["checkpoint_error"] = str(exc)
            ok = False
        pools_out.append(entry)
    plan = {
        "schema_version": "phase3c_collect_plan_v1",
        "execute": False,
        "dry_run": True,
        "metadata_cache_mode": str(args.metadata_cache),
        "matched_config": {
            "task": C.TASK, "num_envs": C.NUM_ENVS, "wm_batch": C.WM_BATCH, "wm_window": C.WM_WINDOW,
            "latent_windows": C.LATENT_WINDOWS, "latent_recon_images": C.LATENT_RECON_IMAGES,
            "warmup_steps": 64, "buffer_steps": 1000, "depth_recon_clean": True, "exact_scan": True,
            "depth_history_frames": 8, "depth_history_skip": C.EXPECTED_DEPTH_SKIP,
            "depth_frame_offsets": list(C.EXPECTED_DEPTH_FRAME_OFFSETS), "depth_delay_range": [0, 1],
            "cuda_graph_wm": False, "cuda_graph_policy": False, "compile": False, "compile_policy": False,
            "legacy_use_metadata_cache_flag": False, "metadata_cache_mode": str(args.metadata_cache),
            "allowed_motion_ids": list(C.TRAIN8), "forbidden_heldout_motion_ids": list(C.UNSEEN4),
        },
        "pools": pools_out,
        "repeat_control_comparison_json": str(C.ARTIFACTS_P3C / "T0_protocol/repeat_control_nondeterminism.json"),
        "ledger": str(Path(args.ledger)),
        "project_state": str(Path(args.project_state)),
        "requires": "--execute",
        "note": "Dry-run only: no GPU touch, no output directories created, no ledger written.",
    }
    return (0 if ok else 3), plan


def _selected_pools(args: argparse.Namespace) -> list[dict[str, Any]]:
    names = [x.strip() for x in str(args.pools).split(",") if x.strip()] if args.pools else []
    if not names:
        return list(C.POOLS)
    unknown = [n for n in names if n not in C.POOL_BY_NAME]
    if unknown:
        raise SystemExit(f"unknown pool name(s): {unknown}; expected {list(C.POOL_BY_NAME)}")
    return [p for p in C.POOLS if p["name"] in names]


def _execute_impl(args: argparse.Namespace) -> int:
    lock_info = C.require_frozen_lock_ok()
    led_path = Path(args.ledger)
    ps_path = Path(args.project_state)
    BL.init_ledger(led_path, project_state_path=ps_path)
    selected = _selected_pools(args)
    results = []
    for pool in selected:
        name = pool["name"]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        run_id = f"p3c_collect_{name}_{stamp}"
        token = secrets.token_hex(16)
        out_dir = C.snapshot_pool_dir(name)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / f"child_{stamp}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--pool-name", name, "--ledger", str(led_path), "--project-state", str(ps_path), "--run-id", run_id, "--handshake-token", token, "--metadata-cache", str(args.metadata_cache)]
        BL.reserve_run(led_path, run_id=run_id, kind="snapshot_collect", tag=name, cmd=" ".join(shlex.quote(c) for c in cmd), handshake_token=token, project_state_path=ps_path, require_running=True, supervisor_pid=os.getpid())
        try:
            res = _run_child(cmd, log_path, args.wall_cap_s)
        except Exception as exc:  # noqa: BLE001
            now_t = float(time.time())
            res = {"pid": int(os.getpid()), "exit_code": -1, "timed_out": False, "start_epoch": now_t, "end_epoch": now_t, "elapsed_s": 0.0, "nvidia_smi_status": "unavailable", "peak_smi_mib": None, "sampler_error": f"launch_error: {type(exc).__name__}: {exc}", "sampler_summary": None, "log": str(log_path)}
        val_errs: list[str] = []
        meta = None
        meta_path = out_dir / "meta.json"
        if res["exit_code"] == 0 and not res["timed_out"]:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                sha_now = C.sha256_file(out_dir / "batches.pt")
                if meta.get("schema_version") != META_SCHEMA:
                    val_errs.append("bad meta schema")
                if meta.get("batches_pt_sha256") != sha_now:
                    val_errs.append("batches.pt sha mismatch")
                try:
                    C.validate_pool_identity(name, meta)
                except Exception as exc:  # noqa: BLE001
                    val_errs.append(f"pool identity: {type(exc).__name__}: {exc}")
                if int(meta.get("unseen_clip_count", -1)) != 0 or int(meta.get("outside_train8_count", -1)) != 0:
                    val_errs.append("non-zero forbidden clip count")
                if meta.get("finite_all") is not True:
                    val_errs.append("finite_all is not true")
                if not bool(meta.get("invariants", {}).get("disk_unchanged")):
                    val_errs.append("checkpoint disk SHA changed")
                if not bool(meta.get("invariants", {}).get("tensor_state", {}).get("ok")):
                    val_errs.append("tensor state invariance failed")
                if meta.get("invariants", {}).get("xi_tensors_included_in_state_digest") is not True:
                    val_errs.append("xi tensors missing from state digest")
                if meta.get("depth_spec", {}).get("offsets_match_expected") is not True or int(meta.get("depth_spec", {}).get("skip", -1)) != C.EXPECTED_DEPTH_SKIP:
                    val_errs.append("depth_spec skip/offsets mismatch")
                if meta.get("resume_lock", {}).get("resume_publish_intercepted") != 1 or meta.get("resume_lock", {}).get("hook_ran_before_runner_line_491") is not True:
                    val_errs.append("sidecar resume lock hook missing")
                lv = meta.get("load_verification", {})
                if lv.get("ok") is not True or lv.get("summary", {}).get("all_exact_equal") is not True or float(lv.get("summary", {}).get("max_abs_diff", 1.0)) != 0.0:
                    val_errs.append("exact load verification failed")
                if meta.get("schema_validation", {}).get("all_ok") is not True:
                    val_errs.append("snapshot schema validation failed")
                mc = meta.get("config", {})
                if mc.get("metadata_cache_enabled") and (mc.get("metadata_cache_lossless_verified") is not True or mc.get("metadata_cache_verified_by_build") is not True):
                    val_errs.append("metadata cache enabled but lossless verification not established")
                pc = meta.get("probe_coverage")
                if not isinstance(pc, dict) or pc.get("ok") is not True:
                    val_errs.append("probe coverage not ok")
                else:
                    per = pc.get("unique_episodes_per_clip", {})
                    if set(per.keys()) != {str(c) for c in C.TRAIN8}:
                        val_errs.append("probe coverage missing Train-8 clips")
                    elif any(int(per.get(str(c), 0)) < 2 for c in C.TRAIN8):
                        val_errs.append("probe coverage per-clip unique episodes < 2")
                    split = pc.get("split_per_clip", {})
                    if set(split.keys()) != {str(c) for c in C.TRAIN8} or any(int(split.get(str(c), {}).get("n_fit_episodes", 0)) < 1 or int(split.get(str(c), {}).get("n_heldout_episodes", 0)) < 1 for c in C.TRAIN8):
                        val_errs.append("probe coverage per-clip fit/heldout empty")
                    if int(pc.get("fit_unique_episodes_total", -1)) < 5:
                        val_errs.append("probe coverage fit unique episodes < 5")
                    if int(pc.get("dedup_unique_transitions", 0)) < 1:
                        val_errs.append("probe coverage no deduplicated transitions")
                    if any(int(split.get(str(c), {}).get("n_unique_episodes", -1)) != int(per.get(str(c), -2)) for c in C.TRAIN8):
                        val_errs.append("probe coverage split/unique episodes inconsistency")
                    if int(pc.get("n_input_rows", 0)) - int(pc.get("n_duplicate_rows", 0)) != int(pc.get("dedup_unique_transitions", -1)):
                        val_errs.append("probe coverage dedup row count inconsistency")
            except Exception as exc:  # noqa: BLE001
                val_errs.append(f"meta validation error: {type(exc).__name__}: {exc}")
        status = "completed" if (res["exit_code"] == 0 and not res["timed_out"] and not val_errs) else ("timeout" if res["timed_out"] else "failed")
        sampler_summary = res.get("sampler_summary") or {
            "nvidia_smi_status": res.get("nvidia_smi_status", "unavailable"),
            "sampler_error": res.get("sampler_error"),
            "peak_smi_mib": res.get("peak_smi_mib"),
        }
        peak_fields = C.build_peak_vram_record(sampler_summary, (meta or {}).get("peak_vram"))
        run_rec = {
            "run_id": run_id, "kind": "snapshot_collect", "tag": name, "pid": int(res["pid"]), "cmd": " ".join(shlex.quote(c) for c in cmd),
            "status": status, "exit_code": int(res["exit_code"]), "timed_out": bool(res["timed_out"]),
            "start_epoch": res["start_epoch"], "end_epoch": res["end_epoch"],
            "log": str(log_path), "validation_errors": val_errs, "batches_pt": str(out_dir / "batches.pt"), "meta_json": str(meta_path),
            **peak_fields,
        }
        BL.finalize_run(led_path, run_rec, project_state_path=ps_path)
        results.append(run_rec)
        print(f"[p3c_collect] pool={name} status={status} exit={res['exit_code']} wall_s={res['elapsed_s']:.1f} peak_vram_mib={peak_fields['peak_vram_mib']} source={peak_fields['peak_vram_source']} smi={peak_fields['nvidia_smi_status']}", flush=True)
        if status != "completed":
            print(json.dumps({"error": "collection run failed", "run": run_rec}, indent=2), flush=True)
            return 1
    repeat_report = None
    pa = C.snapshot_pool_dir(C.REPEAT_BASE_POOL) / "batches.pt"
    pb = C.snapshot_pool_dir(C.REPEAT_POOL) / "batches.pt"
    if pa.is_file() and pb.is_file():
        repeat_report = compare_repeat_pools(C.REPEAT_BASE_POOL, C.REPEAT_POOL)
        C.atomic_write_json(C.ARTIFACTS_P3C / "T0_protocol/repeat_control_nondeterminism.json", repeat_report)
    manifest = {
        "schema_version": "phase3c_collection_manifest_v1",
        "generated_at": BL.epoch_to_iso(time.time()),
        "pools": {},
        "repeat_control": None if repeat_report is None else {"path": str(C.ARTIFACTS_P3C / "T0_protocol/repeat_control_nondeterminism.json"), "summary": repeat_report["summary"]},
        "ledger_snapshot": BL.budget_snapshot(BL.load_ledger(led_path, project_state_path=ps_path)),
        "runs": results,
    }
    for pool in C.POOLS:
        mp = C.snapshot_pool_dir(pool["name"]) / "meta.json"
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            manifest["pools"][pool["name"]] = {"meta_path": str(mp), "batches_pt_sha256": m.get("batches_pt_sha256"), "collector_checkpoint": m.get("collector_checkpoint"), "collection_seed": m.get("collection_seed"), "clip_distribution": m.get("clip_distribution")}
    C.atomic_write_json(C.EXPERIMENTS_P3C / "snapshots/collection_manifest.json", manifest)
    print(json.dumps({"summary": "collection complete", "pools_done": [r["tag"] for r in results], "repeat_control": None if repeat_report is None else repeat_report["summary"], "manifest": str(C.EXPERIMENTS_P3C / "snapshots/collection_manifest.json")}, indent=2), flush=True)
    return 0


def _execute(args: argparse.Namespace) -> int:
    with BL.gpu_single_lock():
        return _execute_impl(args)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="Run the 5 serialized GPU snapshot collections (authorized only after T0-D audit)")
    ap.add_argument("--pools", default="", help="Optional comma-separated subset of pool names (canonical order preserved)")
    ap.add_argument("--metadata-cache", choices=("verified-lossless", "off"), default="verified-lossless", help="Lossless verified metadata.yaml cache mode (default: verified-lossless; see report)")
    ap.add_argument("--ledger", default=str(BL.DEFAULT_LEDGER))
    ap.add_argument("--project-state", default=str(BL.DEFAULT_PROJECT_STATE))
    ap.add_argument("--wall-cap-s", type=float, default=3600.0)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--pool-name", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--handshake-token", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.child:
        if not args.pool_name or args.pool_name not in C.POOL_BY_NAME:
            raise SystemExit(f"--child requires a valid --pool-name, got {args.pool_name!r}")
        return _child_collect(args.pool_name, args)
    if not args.execute:
        code, plan = _dry_run_plan(args)
        print(json.dumps(plan, indent=2))
        return code
    return _execute(args)


if __name__ == "__main__":
    sys.exit(main())
