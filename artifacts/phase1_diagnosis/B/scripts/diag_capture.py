#!/usr/bin/env python3
"""Passive capture for the Phase-1 diagnosis paired robust evaluation (role B).

The upstream ``eval_tracker.py`` is NOT modified on disk.  ``main`` is
compiled in memory from a reversible text patch of the upstream function
(``strip_patch(apply_patch(main_src)) == main_src``) and bound on the module
for this process only.  The patch:

  * splits the action-noise expression into the identical operations
    ``eps = torch.randn_like(a); a = clamp(a_pre + noise * eps, -20, 20)`` so
    the sampled standard normal tensor can be saved (same RNG consumption as
    the original line);
  * inserts passive hook calls.  Hooks only read tensors that the evaluator or
    the live env already holds, plus RNG-free/deterministic observation
    accessors.  No hook calls reset/step/sense/forward or any function that
    draws random numbers.  ``contact_targets`` is reconstructed from
    ``AcpReferenceContacts.targets(estimated=True)`` (no noise) instead of
    calling the noisy observation function.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path("/root/gpufree-data/ACP")
UPSTREAM_EVAL = PROJECT_ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"
UPSTREAM_SHA256 = "9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e"

CONTACTS_COMMAND = "acp_reference_contacts"
GOAL_COMMAND = "acp_goal"
EXPECTED_POLICY_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "last_action",
    "tracker_height_scan",
    "contact_targets",
    "goal_command",
)
NOISY_POLICY_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "tracker_height_scan",
    "contact_targets",
    "goal_command",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def extract_main(source: str) -> str:
    start = source.index("\ndef main() -> None:\n")
    end = source.index("\n\nif __name__")
    return source[start + 1 : end]


# ---------------------------------------------------------------------------
# Reversible patch of eval_tracker.main (order matters; reverse for strip)
# ---------------------------------------------------------------------------
_O_SELECTED = "    selected = [k for k, n in enumerate(names) if re.search(args.clip_regex, n)]\n"
_N_SELECTED = _O_SELECTED + (
    "    _p1d.on_ready(env=env, vec=vec, runner=runner, mb=mb, mdp=mdp, reader=reader, motion=motion, names=names, families=families, selected=selected, args=args, noise=noise, agent_cfg=agent)\n"
)

_O_BATCH = (
    "        if len(batch) * E < N:\n"
    "            reset_cohort(torch.arange(len(batch) * E, N, device=device), batch[0])  # the idle envs run along and are ignored\n"
    "        obs, _ = vec.get_observations()\n"
)
_N_BATCH = _O_BATCH + (
    "        _p1d.on_batch_begin(env=env, runner=runner, mb=mb, mdp=mdp, reader=reader, motion=motion, names=names, selected=selected, batch=batch, first=first, E=E, N=N, obs=obs, env_clip=env_clip, active=active)\n"
)

_O_PRE = "            S0 = reader.state()\n"
_N_PRE = _O_PRE + (
    "            _p1d.on_pre_state(S0=S0, obs=obs, steps=steps, active=active, env=env, runner=runner, mdp=mdp, reader=reader, motion=motion, mb=mb)\n"
)

_O_NOISE = "            a = torch.clamp(a + noise * torch.randn_like(a), -20, 20)\n"
_N_NOISE = (
    "            _p1d_a_pre = a\n"
    "            _p1d_eps = torch.randn_like(a)\n"
    "            a = torch.clamp(_p1d_a_pre + noise * _p1d_eps, -20, 20)\n"
    "            _p1d.on_action(a_pre=_p1d_a_pre, eps=_p1d_eps, a=a, steps=steps, env=env)\n"
)

_O_POST = "            prev_c = c.clone()\n"
_N_POST = _O_POST + (
    "            _p1d.on_post_step(S0=S0, S1=S1, f1=f1, phase1=phase1, origin1=origin1, c=c, obs=obs, bad=bad, xy=xy, maxxy=maxxy, maxdev=maxdev, err=err, steps=steps, active=active, env_clip=env_clip, env=env, runner=runner, mdp=mdp, reader=reader, motion=motion, mb=mb)\n"
)

_O_RESET = (
    "                reset_cohort(ids, batch[0])  # (the finished envs run along, ignored)\n"
    "                obs, _ = vec.get_observations()\n"
    "                maxdev[ids], maxxy[ids], prev_c[ids] = 0.0, 0.0, 0.0\n"
)
_N_RESET = _O_RESET + (
    "                _p1d.on_reset(steps=steps, ids=ids, first_ids=first_ids, batch=batch, obs=obs, env=env, runner=runner, mb=mb, motion=motion, reader=reader, active=active, env_clip=env_clip)\n"
)

_O_END = '        print(f"batch {first // per_batch + 1} of {-(-len(selected) // per_batch)}: {steps} steps, unfinished {int(active.sum())}", flush=True)\n'
_N_END = _O_END + (
    "        _p1d.on_batch_end(steps=steps, active=active, env=env, runner=runner, first=first, batch=batch)\n"
)

REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (_O_SELECTED, _N_SELECTED),
    (_O_BATCH, _N_BATCH),
    (_O_PRE, _N_PRE),
    (_O_NOISE, _N_NOISE),
    (_O_POST, _N_POST),
    (_O_RESET, _N_RESET),
    (_O_END, _N_END),
)


def apply_patch(main_src: str) -> str:
    patched = main_src
    for old, new in REPLACEMENTS:
        count = patched.count(old)
        if count != 1:
            raise RuntimeError(f"anchor count {count} != 1 in eval_tracker.main: {old[:80]!r}")
        patched = patched.replace(old, new, 1)
    return patched


def strip_patch(patched: str) -> str:
    out = patched
    for old, new in reversed(REPLACEMENTS):
        count = out.count(new)
        if count != 1:
            raise RuntimeError(f"reverse anchor count {count} != 1: {new[:80]!r}")
        out = out.replace(new, old, 1)
    return out


def build_main_source(full_source: str, *, path: Path, base: Path) -> tuple[str, dict]:
    """Verify upstream hash, patch main in memory, save diff/proof under base."""
    file_sha = sha256_file(path)
    if file_sha != UPSTREAM_SHA256:
        raise RuntimeError(f"upstream eval_tracker.py hash changed: {file_sha} != {UPSTREAM_SHA256}")
    main_src = extract_main(full_source)
    patched = apply_patch(main_src)
    if strip_patch(patched) != main_src:
        raise RuntimeError("strip_patch(apply_patch(main)) != original main source")
    compile(patched, "eval_tracker.main.patched.py", "exec")
    proof = {
        "upstream_path": str(path),
        "upstream_sha256": file_sha,
        "main_sha256": sha256_bytes(main_src.encode()),
        "patched_main_sha256": sha256_bytes(patched.encode()),
        "strip_equals_original": strip_patch(patched) == main_src,
        "patch_replacements": len(REPLACEMENTS),
    }
    base.mkdir(parents=True, exist_ok=True)
    (base / "eval_tracker.main.original.py").write_text(main_src)
    (base / "eval_tracker.main.patched.py").write_text(patched)
    (base / "patch_proof.json").write_text(json.dumps(proof, indent=1) + "\n")
    return patched, proof


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_t(x) -> torch.Tensor:
    """Return the underlying torch tensor of a torch tensor / TorchArray."""
    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, "_tensor"):
        return x._tensor
    try:
        y = x[:]
        if isinstance(y, torch.Tensor):
            return y
    except Exception:
        pass
    return torch.as_tensor(np.asarray(x))


def _digest_tensor(t: torch.Tensor) -> str:
    a = t.detach().to("cpu").contiguous().numpy()
    return sha256_bytes(a.tobytes()) + f":{list(t.shape)}"


def _rng_fingerprint() -> dict:
    out = {}
    cpu = torch.get_rng_state().numpy().tobytes()
    out["torch_cpu_sha256"] = sha256_bytes(cpu)
    try:
        if torch.cuda.is_available():
            cuda = torch.cuda.get_rng_state().cpu().numpy().tobytes()
            out["torch_cuda_sha256"] = sha256_bytes(cuda)
    except Exception as exc:  # pragma: no cover
        out["torch_cuda_error"] = f"{type(exc).__name__}: {exc}"
    out["python_random_sha256"] = sha256_bytes(repr(random.getstate()).encode())
    try:
        out["numpy_random_sha256"] = sha256_bytes(repr(np.random.get_state()).encode())
    except Exception as exc:  # pragma: no cover
        out["numpy_random_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _noise_info(cfg):
    if cfg is None:
        return None
    d = {"class": type(cfg).__name__}
    for k in ("n_min", "n_max", "mean", "std", "bias", "operation"):
        if hasattr(cfg, k):
            d[k] = _jsonable(getattr(cfg, k))
    return d


def _jsonable(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist() if x.numel() <= 64 else f"<tensor {list(x.shape)}>"
    return f"<{type(x).__name__}>"


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------
class CaptureRecorder:
    def __init__(self, outdir: Path, arm: str, noise_mult: float, extra: dict | None = None):
        self.outdir = Path(outdir)
        self.arm = arm
        self.noise_mult = float(noise_mult)
        self.extra = dict(extra or {})
        self.errors: list[str] = []
        self.step_buf: dict[str, torch.Tensor] = {}
        self.static_buf: dict[str, torch.Tensor] = {}
        self.schema: dict[str, dict] = {}
        self.meta: dict = {
            "arm": arm,
            "noise_mult": float(noise_mult),
            "capture_version": 1,
            "time_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "errors": [],
        }
        self.device = None
        self.N = None
        self.T = None
        self.t_used = 0
        self.steps_total = 0
        self.ready = False
        self.batch_started = False
        self.reset_calls_after_init = 0
        self.prev_reset_stats: torch.Tensor | None = None
        self.batch_times: list[dict] = []
        self._hook_t = 0.0
        self._init_t = 0.0

    # -- safe wrapper -------------------------------------------------------
    def _safe(self, label: str, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = f"{label}: {type(exc).__name__}: {exc}\n" + "".join(traceback.format_exc(limit=12))
            self.errors.append(msg)
            self.meta["errors"] = self.errors
            print(f"[P1D_CAPTURE_ERROR] {label}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            return None

    # -- allocation ---------------------------------------------------------
    def _alloc_step(self, name: str, shape_after_t: tuple, dtype: torch.dtype):
        shape = (self.T,) + tuple(shape_after_t)
        self.step_buf[name] = torch.zeros(shape, dtype=dtype, device=self.device)
        self.schema[name] = {"kind": "step", "shape": list(shape), "dtype": str(dtype).replace("torch.", ""), "cropped_to": "steps_total"}

    def _alloc_static(self, name: str, shape: tuple, dtype: torch.dtype, device=None):
        dev = self.device if device is None else torch.device(device)
        self.static_buf[name] = torch.zeros(shape, dtype=dtype, device=dev)
        self.schema[name] = {"kind": "static", "shape": list(shape), "dtype": str(dtype).replace("torch.", "")}

    @torch.no_grad()
    def _store(self, name: str, t: int, src) -> None:
        dst = self.step_buf[name]
        src_t = _as_t(src)
        if src_t.shape != dst[t].shape:
            if src_t.numel() == dst[t].numel():
                src_t = src_t.reshape(dst[t].shape)
            else:
                raise ValueError(f"shape mismatch for {name}: src {tuple(src_t.shape)} dst {tuple(dst[t].shape)}")
        dst[t].copy_(src_t.to(device=dst.device, dtype=dst.dtype))

    @torch.no_grad()
    def _store_static(self, name: str, src, dst: torch.Tensor | None = None) -> None:
        dst_t = self.static_buf[name] if dst is None else dst
        src_t = _as_t(src)
        if src_t.shape != dst_t.shape:
            if src_t.numel() != dst_t.numel():
                raise ValueError(f"static shape mismatch for {name}: src {tuple(src_t.shape)} dst {tuple(dst_t.shape)}")
            src_t = src_t.reshape(dst_t.shape)
        dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))

    # -- on_ready -----------------------------------------------------------
    @torch.no_grad()
    def on_ready(self, *, env, vec, runner, mb, mdp, reader, motion, names, families, selected, args, noise, agent_cfg):
        self._init_t = time.time()
        inst = torch.device(env.device)
        self.device = inst
        self.env, self.vec, self.runner, self.mb, self.mdp, self.reader, self.motion = env, vec, runner, mb, mdp, reader, motion
        self.names, self.families = list(names), list(families)
        self.selected = [int(x) for x in selected]
        self.args = args
        self.N = int(env.num_envs)
        self.T = int(args.max_steps)
        self.E = int(args.episodes)
        per_batch = max(1, self.N // self.E)
        if len(self.selected) > per_batch:
            raise RuntimeError(f"selected {len(self.selected)} clips exceed one batch of {per_batch} (N={self.N}, E={self.E})")
        self.batch_begin_note = None

        robot = env.scene["robot"]
        data = env.sim.data
        self.robot = robot
        self.nq = int(_as_t(data.qpos).shape[1])
        self.nv = int(_as_t(data.qvel).shape[1])
        self.nu = int(_as_t(data.ctrl).shape[1])
        self.n_robot_joints = int(robot.data.joint_pos.shape[1])
        am = env.action_manager
        act_term = am.get_term("joint_pos")
        self.act_term = act_term
        self.n_act = int(am.total_action_dim)
        self.action_target_ids = act_term.target_ids.detach().cpu().tolist()
        self.action_target_names = list(act_term.target_names)
        scale = act_term._scale
        self.action_scale = float(scale) if isinstance(scale, (int, float)) else scale[0].detach().cpu().tolist()
        offset = act_term._offset
        self.action_offset = offset.detach().cpu().tolist() if isinstance(offset, torch.Tensor) else float(offset)
        self.robot_joint_names = list(robot.joint_names)
        self.robot_body_names = list(robot.body_names)

        # contacts / goal command terms
        self.contacts = env.command_manager.get_term(CONTACTS_COMMAND)
        self.goal_term = env.command_manager.get_term(GOAL_COMMAND)
        from instinct_mj.rl.acp.planner import CONTACT_LINKS, TRACKED_LINKS

        self.contact_links = list(CONTACT_LINKS)
        self.tracked_links = list(TRACKED_LINKS)
        self.contact_sensor = env.scene["acp_contact_forces"]
        self.contact_sensor_ids = list(self.contacts.contact_sensor_ids)
        self.all_contact_sensor = env.scene["contact_forces"]
        self.points_sensor = env.scene["acp_contact_points"]
        self.contact_points_ids = None
        try:
            self.contact_points_ids = [self.points_sensor.primary_names.index(n) for n in self.contact_links]
        except Exception:
            self.contact_points_ids = None

        # termination terms
        self.term_names = list(env.termination_manager.active_terms)

        # observation layout (policy group)
        om = env.observation_manager
        pterms = list(om._group_obs_term_names["policy"])
        pcfgs = list(om._group_obs_term_cfgs["policy"])
        pdims = list(om.group_obs_term_dim["policy"])
        if tuple(pterms) != EXPECTED_POLICY_TERMS:
            raise RuntimeError(f"unexpected policy terms: {pterms}")
        layout = []
        off = 0
        for name, cfg, dim in zip(pterms, pcfgs, pdims):
            width = int(np.prod(dim))
            hist = int(getattr(cfg, "history_length", 0) or 0)
            feat = width // hist if hist > 0 else width
            noise_info = None
            ncfg = cfg.noise
            if ncfg is not None:
                noise_info = {
                    "class": type(ncfg).__name__,
                    "n_min": _jsonable(getattr(ncfg, "n_min", None)),
                    "n_max": _jsonable(getattr(ncfg, "n_max", None)),
                }
            elif name == "contact_targets":
                noise_info = {"class": "internal_uniform_in_func", "noise": float(cfg.params.get("noise", 0.0))}
            layout.append({
                "term": name,
                "start": off,
                "stop": off + width,
                "width": width,
                "history_length": hist,
                "feature_dim": feat,
                "noise": noise_info,
                "raw_source": "term.targets(estimated=True) (noise-free)" if name == "contact_targets" else "resolved term func called with resolved params (RNG-free)",
            })
            off += width
        self.obs_dim = int(vec.num_obs)
        if off != self.obs_dim:
            raise RuntimeError(f"policy layout width {off} != vec.num_obs {self.obs_dim}")
        self.obs_layout = layout
        self.term_by_name = {row["term"]: row for row in layout}
        self.term_cfg_by_name = {name: cfg for name, cfg in zip(pterms, pcfgs)}

        # next-onset-frame tables for the selected clips (same rule as AcpReferenceContacts._build_tables)
        sel_ids = self.selected
        flag_gpu = _as_t(self.contacts.table_flag)
        fps_np = _as_t(self.contacts.table_fps)[sel_ids].detach().cpu().numpy().astype(np.float64)
        nfr_np = _as_t(self.contacts.table_num_frames)[sel_ids].detach().cpu().numpy().astype(np.int64)
        flag_np = flag_gpu[sel_ids].detach().cpu().numpy().astype(bool)
        Tmax = flag_gpu.shape[1]
        hr_np = np.floor(fps_np * float(self.contacts.cfg.lookahead_s) + 1e-6).astype(np.int64)
        big = Tmax + int(hr_np.max()) + 2
        prev = np.ones((len(sel_ids), 1, 9), dtype=bool)
        onset = flag_np & ~np.concatenate([prev, flag_np[:, :-1, :]], axis=1)
        frames = np.arange(Tmax, dtype=np.int64)[None, :, None]
        onset_idx = np.where(onset, frames, big)
        after = np.concatenate([onset_idx[:, 1:, :], np.full((len(sel_ids), 1, 9), big, dtype=np.int64)], axis=1)
        next_onset = np.minimum.accumulate(after[:, ::-1, :], axis=1)[:, ::-1, :]
        valid = (next_onset < nfr_np[:, None, None]) & ((next_onset - frames) <= hr_np[:, None, None])
        # compare with the envoronment's own table_valid on the selected rows (all t < n_frames)
        tbl_valid = _as_t(self.contacts.table_valid)[sel_ids].detach().cpu().numpy().astype(bool)
        mism = 0
        for i in range(len(sel_ids)):
            Ti = int(nfr_np[i])
            if Ti:  # compare defined frames (past n_frames both are False)
                mism += int(np.sum(valid[i, :Ti] != tbl_valid[i, :Ti]))
                mism += int(np.sum(tbl_valid[i, Ti:]))
                valid[i, Ti:] = False
        if mism:
            raise RuntimeError(f"next-onset table validation mismatch: {mism}")
        next_onset = np.where(valid, next_onset, -1).astype(np.int32)
        table_gpu = torch.tensor(next_onset, dtype=torch.int32, device=self.device)
        self.sel_lookup = torch.full((len(self.names),), -1, dtype=torch.long, device=self.device)
        for row, gid in enumerate(sel_ids):
            self.sel_lookup[gid] = row
        self.next_onset_table = table_gpu
        self.meta["next_onset_table_validation"] = {"selected": sel_ids, "mismatch": int(mism), "lookahead_steps": hr_np.tolist(), "num_frames": nfr_np.tolist()}

        # static evidence
        xi_static = reader.static_context(mdp)
        self._alloc_static("xi_static", (self.N, int(xi_static.shape[1])), torch.float32)
        self._store_static("xi_static", xi_static)
        norm = runner.pol_norm
        self._alloc_static("normalizer_mean", tuple(norm._mean.shape), torch.float32)
        self._alloc_static("normalizer_std", tuple(norm._std.shape), torch.float32)
        self._store_static("normalizer_mean", norm._mean)
        self._store_static("normalizer_std", norm._std)
        train_noise = getattr(runner, "action_noise_std", None)
        if train_noise is not None:
            self._alloc_static("trainer_action_noise_std_action_units", tuple(train_noise.shape), torch.float32)
            self._store_static("trainer_action_noise_std_action_units", train_noise)
        self.meta["normalizer"] = {
            "class": type(norm).__name__,
            "eps": float(getattr(norm, "eps", float("nan"))),
            "count": int(_as_t(norm.count).item()) if hasattr(norm, "count") else None,
            "training": bool(norm.training),
            "mean_sha256": _digest_tensor(norm._mean),
            "std_sha256": _digest_tensor(norm._std),
        }

        # allocate step buffers
        self._alloc_step("active", (self.N,), torch.bool)
        self._alloc_step("a_pre", (self.N, self.n_act), torch.float32)
        self._alloc_step("a_eps", (self.N, self.n_act), torch.float32)
        self._alloc_step("a_applied", (self.N, self.n_act), torch.float32)
        self._alloc_step("qpos", (self.N, self.nq), torch.float32)
        self._alloc_step("qvel", (self.N, self.nv), torch.float32)
        self._alloc_step("obs_policy", (self.N, self.obs_dim), torch.float32)
        self._alloc_step("f0", (self.N,), torch.int64)
        self._alloc_step("phase0", (self.N,), torch.float32)
        self._alloc_step("origin0", (self.N, 3), torch.float32)
        self._alloc_step("f1", (self.N,), torch.int64)
        self._alloc_step("phase1", (self.N,), torch.float32)
        self._alloc_step("origin1", (self.N, 3), torch.float32)
        self._alloc_step("frame_local1", (self.N,), torch.int64)
        self._alloc_step("motion_id", (self.N,), torch.int64)
        self._alloc_step("sidecar_frame", (self.N,), torch.int64)
        self._alloc_step("goal", (self.N, 5), torch.float32)
        self._alloc_step("odo_drift", (self.N, 3), torch.float32)
        self._alloc_step("odo_delay", (self.N,), torch.float32)
        self._alloc_step("xi_dyn", (self.N, 24), torch.float32)
        n_act_groups = len(robot.actuators)
        self.n_act_groups = n_act_groups
        self._alloc_step("actuator_lags_all", (self.N, n_act_groups), torch.float32)
        self._alloc_step("encoder_bias", (self.N, self.n_robot_joints), torch.float32)
        self._alloc_step("ref_link_pos", (self.N, 9, 3), torch.float32)
        self._alloc_step("meas_link_pos", (self.N, 9, 3), torch.float32)
        self._alloc_step("ref_flag", (self.N, 9), torch.bool)
        self._alloc_step("meas_flag", (self.N, 9), torch.float32)
        self._alloc_step("pelvis_err", (self.N, 3), torch.float32)
        self._alloc_step("xy", (self.N,), torch.float32)
        self._alloc_step("maxxy_run", (self.N,), torch.float32)
        self._alloc_step("maxdev_run", (self.N,), torch.float32)
        self._alloc_step("link_err9", (self.N, 9), torch.float32)
        # contact sensors
        self.n_acp_contacts = len(self.contact_sensor.primary_names)
        self.n_all_contacts = len(self.all_contact_sensor.primary_names)
        self.h_acp = int(self.contact_sensor.cfg.history_length)
        self.h_all = int(self.all_contact_sensor.cfg.history_length)
        self._alloc_step("acp_force_history", (self.N, len(self.contact_links), self.h_acp, 3), torch.float32)
        self._alloc_step("all_force_history", (self.N, self.n_all_contacts, self.h_all, 3), torch.float32)
        self._alloc_step("cp_found", (self.N, len(self.contact_links)), torch.float32)
        self._alloc_step("cp_pos", (self.N, len(self.contact_links), 3), torch.float32)
        self._alloc_step("cp_force", (self.N, len(self.contact_links), 3), torch.float32)
        # targets
        self._alloc_step("target_b_pos", (self.N, 9, 3), torch.float32)
        self._alloc_step("target_b_valid", (self.N, 9), torch.bool)
        self._alloc_step("target_w_pos", (self.N, 9, 3), torch.float32)
        self._alloc_step("target_exists", (self.N, 9), torch.bool)
        self._alloc_step("next_onset_frame", (self.N, 9), torch.int32)
        self._alloc_step("ref_contact_age", (self.N, 9), torch.int32)
        # action response
        self.target_dim = int(robot.data.joint_pos_target.shape[1])
        self._alloc_step("joint_pos_target", (self.N, self.target_dim), torch.float32)
        self._alloc_step("joint_vel_target", (self.N, self.target_dim), torch.float32)
        self._alloc_step("joint_effort_target", (self.N, self.target_dim), torch.float32)
        self._alloc_step("processed_action", (self.N, self.n_act), torch.float32)
        self._alloc_step("ctrl", (self.N, self.nu), torch.float32)
        self._alloc_step("actuator_force", (self.N, self.nu), torch.float32)
        self._alloc_step("qfrc_actuator", (self.N, self.nv), torch.float32)
        self._alloc_step("qfrc_constraint", (self.N, self.nv), torch.float32)
        # termination
        self._alloc_step("term_flags", (self.N, len(self.term_names)), torch.bool)
        self._alloc_step("dones", (self.N,), torch.bool)
        self._alloc_step("reset_terminated", (self.N,), torch.bool)
        self._alloc_step("reset_time_outs", (self.N,), torch.bool)
        self._alloc_step("bad", (self.N,), torch.bool)
        self._alloc_step("first_done_active", (self.N,), torch.bool)
        self._alloc_step("reset_event_envs", (self.N,), torch.bool)
        self._alloc_step("reset_stats_delta", (4,), torch.float64)
        # observation raw / noise
        for row in layout:
            name = row["term"]
            feat = row["feature_dim"]
            self._alloc_step(f"raw_{name}", (self.N, feat), torch.float32)
            if name in NOISY_POLICY_TERMS:
                self._alloc_step(f"noise_{name}", (self.N, feat), torch.float32)
        # solver diagnostics: inspect shapes
        self.sim_fields: dict[str, str] = {}
        for fname in ("nacon", "ncollision", "nefc", "ne", "nf", "nl", "overflow", "solver_niter"):
            if not hasattr(data, fname):
                continue
            shp = tuple(_as_t(getattr(data, fname)).shape)
            if len(shp) >= 1 and shp[0] == self.N:
                kind = "per_env"
                self._alloc_step(fname, (self.N,), torch.int32)
            else:
                kind = "global"
                self._alloc_step(fname, (1,), torch.int32)
            self.sim_fields[fname] = kind
        self._alloc_step("qfrc_constraint_norm", (self.N,), torch.float32)

        # metadata
        self.meta.update({
            "runner": {
                "class": type(runner).__name__,
                "device": str(self.device),
                "num_envs": self.N,
                "episodes": self.E,
                "max_steps": self.T,
                "seed_cfg": getattr(env.cfg, "seed", None),
                "auto_reset": bool(env.cfg.auto_reset),
                "episode_length_s": float(env.cfg.episode_length_s),
                "decimation": int(env.cfg.decimation),
                "step_dt": float(env.step_dt),
                "physics_dt": float(env.physics_dt),
                "max_episode_length": int(env.max_episode_length),
                "clip_regex": str(args.clip_regex),
                "mode": str(args.mode),
                "noise_arg": None if args.noise is None else float(args.noise),
                "episodes_arg": int(args.episodes),
                "num_envs_arg": int(args.num_envs),
                "max_steps_arg": int(args.max_steps),
                "strict_eps": float(args.strict_eps),
                "xy_end": float(args.xy_end),
                "xy_max": float(args.xy_max),
                "z_end": float(args.z_end),
                "get_up_xy": bool(args.get_up_xy),
                "selected_clip_indices": self.selected,
                "selected_clip_names": [self.names[k] for k in self.selected],
                "selected_clip_families": [self.families[k] for k in self.selected],
                "contact_source": getattr(agent_cfg, "get", lambda *_: None)("contact_source") if isinstance(agent_cfg, dict) else None,
                "trainer_action_noise_cfg": _jsonable(agent_cfg.get("action_noise")) if isinstance(agent_cfg, dict) else None,
            },
            "model": {
                "nq": self.nq,
                "nv": self.nv,
                "nu": self.nu,
                "n_robot_joints": self.n_robot_joints,
                "n_act": self.n_act,
                "target_dim_joint_target": self.target_dim,
                "n_act_groups": self.n_act_groups,
                "robot_joint_names": self.robot_joint_names,
                "robot_body_names": self.robot_body_names,
                "action_target_ids": self.action_target_ids,
                "action_target_names": self.action_target_names,
                "action_scale": self.action_scale,
                "action_offset": self.action_offset,
                "actuator_names": [getattr(a, "target_names", None) for a in robot.actuators],
                "actuator_ctrl_ids": [[int(v) for v in _as_t(a.global_ctrl_ids).detach().cpu().tolist()] for a in robot.actuators],
                "sim_solver": {
                    "iterations": int(env.cfg.sim.mujoco.iterations),
                    "ls_iterations": int(env.cfg.sim.mujoco.ls_iterations),
                    "tolerance": float(env.cfg.sim.mujoco.tolerance),
                    "ls_tolerance": float(env.cfg.sim.mujoco.ls_tolerance),
                    "cone": str(env.cfg.sim.mujoco.cone),
                    "integrator": str(env.cfg.sim.mujoco.integrator),
                    "timestep": float(env.cfg.sim.mujoco.timestep),
                    "ccd_iterations": int(getattr(env.cfg.sim.mujoco, "ccd_iterations", -1)),
                    "nconmax": int(env.cfg.sim.nconmax),
                    "njmax": int(env.cfg.sim.njmax),
                    "contact_sensor_maxmatch": int(env.cfg.sim.contact_sensor_maxmatch),
                },
            },
            "contact": {
                "contact_links": self.contact_links,
                "tracked_links": self.tracked_links,
                "acp_sensor_primary_names": list(self.contact_sensor.primary_names),
                "acp_sensor_ids_in_contact_links_order": self.contact_sensor_ids,
                "all_sensor_primary_names": list(self.all_contact_sensor.primary_names),
                "all_sensor_history_length": self.h_all,
                "acp_sensor_history_length": self.h_acp,
                "points_sensor_primary_names": list(self.points_sensor.primary_names),
                "termination_terms": self.term_names,
                "footprint": [float(self.contacts.cfg.footprint_x), float(self.contacts.cfg.footprint_y)],
                "lookahead_s": float(self.contacts.cfg.lookahead_s),
            },
            "observations": {
                "obs_dim": self.obs_dim,
                "layout": layout,
                "notes": {
                    "history_order": "oldest -> newest; flatten_history_dim=True, term-major concatenation",
                    "raw_terms": "deterministic resolved observation funcs at the pre-action state; contact_targets from targets(estimated=True) pre-noise",
                    "noise_terms": "noise = newest actual slot of obs_policy - raw term (the noise actually present in the policy input)",
                },
            },
            "obs_noise_config": {k: _noise_info(getattr(v, "noise", None)) for k, v in env.cfg.observations["policy"].terms.items()},
            "planner_obs_noise_config": {k: _noise_info(getattr(v, "noise", None)) for k, v in env.cfg.observations["planner"].terms.items()},
            "contact_points_ids_in_points_sensor_order": self.contact_points_ids,
            "sim_fields_kinds": self.sim_fields,
            "rng_at_ready": _rng_fingerprint(),
            "policy_obs_equal_env_obs": None,
            "extra": _jsonable(self.extra),
        })
        self.ready = True
        print(f"[P1D_CAPTURE] ready arm={self.arm} noise_mult={self.noise_mult} N={self.N} T={self.T} obs_dim={self.obs_dim} nq={self.nq} nv={self.nv} nu={self.nu} selected={self.selected}", flush=True)

    # -- batch begin --------------------------------------------------------
    @torch.no_grad()
    def on_batch_begin(self, *, env, runner, mb, mdp, reader, motion, names, selected, batch, first, E, N, obs, env_clip, active):
        if not self.ready:
            return
        if self.batch_started:
            raise RuntimeError("recorder supports a single batch only (expected for 6 clips x 8 episodes with N=48)")
        self.batch_started = True
        t0 = time.time()
        self.batch = [int(x) for x in batch]
        self.env_clip = _as_t(env_clip).detach().clone().to(torch.long)
        self.meta["batch"] = {"first": int(first), "clips": self.batch, "env_clip": self.env_clip.cpu().tolist(), "batch_begin_time": t0 - self._init_t}
        # static N-sized captures
        self._alloc_static("env_clip_global", (N,), torch.int64)
        self._store_static("env_clip_global", self.env_clip)
        self._alloc_static("env_origins", (N, 3), torch.float32)
        self._store_static("env_origins", env.scene.env_origins)
        self._alloc_static("assigned_origins", (N, 3), torch.float32)
        self._store_static("assigned_origins", mb._assigned_env_origins)
        self._alloc_static("init_qpos", (N, self.nq), torch.float32)
        self._alloc_static("init_qvel", (N, self.nv), torch.float32)
        self._alloc_static("init_obs_policy", (N, self.obs_dim), torch.float32)
        self._alloc_static("init_motion_id", (N,), torch.int64)
        self._alloc_static("init_frame", (N,), torch.int64)
        self._alloc_static("init_phase", (N,), torch.float32)
        self._alloc_static("init_origin", (N, 3), torch.float32)
        self._alloc_static("init_frame_local", (N,), torch.int64)
        self._alloc_static("init_sidecar_frame", (N,), torch.int64)
        self._alloc_static("init_goal", (N, 5), torch.float32)
        self._alloc_static("init_odo_drift", (N, 3), torch.float32)
        self._alloc_static("init_odo_delay", (N,), torch.float32)
        self._alloc_static("init_xi_dyn", (N, 24), torch.float32)
        self._alloc_static("init_actuator_lags_all", (N, self.n_act_groups), torch.float32)
        self._alloc_static("init_encoder_bias", (N, self.n_robot_joints), torch.float32)
        self._alloc_static("init_ref_p", (N, 3), torch.float32)
        self._alloc_static("init_ref_R", (N, 9), torch.float32)
        self._alloc_static("init_ref_v", (N, 3), torch.float32)
        self._alloc_static("init_ref_w", (N, 3), torch.float32)
        self._alloc_static("init_ref_q", (N, self.n_robot_joints), torch.float32)
        self._alloc_static("init_ref_qd", (N, self.n_robot_joints), torch.float32)
        self._alloc_static("init_ref_link_pos", (N, 9, 3), torch.float32)
        self._alloc_static("init_meas_link_pos", (N, 9, 3), torch.float32)
        self._alloc_static("init_ref_flag", (N, 9), torch.bool)
        self._alloc_static("init_meas_flag", (N, 9), torch.float32)
        self._alloc_static("init_target_b_pos", (N, 9, 3), torch.float32)
        self._alloc_static("init_target_b_valid", (N, 9), torch.bool)
        self._alloc_static("init_target_w_pos", (N, 9, 3), torch.float32)
        self._alloc_static("init_target_exists", (N, 9), torch.bool)
        self._alloc_static("init_next_onset_frame", (N, 9), torch.int32)
        self._alloc_static("init_ref_contact_age", (N, 9), torch.int32)

        data = env.sim.data
        raw_qpos = _as_t(data.qpos)
        raw_qvel = _as_t(data.qvel)
        self._store_static("init_qpos", raw_qpos)
        self._store_static("init_qvel", raw_qvel)
        self._store_static("init_obs_policy", obs)
        mid = _as_t(mb._assigned_env_motion_selection).detach().to(torch.int64).clone()
        self._store_static("init_motion_id", mid)
        f0, ph0, orig0 = motion.current_frame()
        self._store_static("init_frame", f0)
        self._store_static("init_phase", ph0)
        self._store_static("init_origin", orig0)
        cid = motion.clip_id[f0]
        self._store_static("init_frame_local", f0 - motion.clip_start[cid])
        sidx = self.contacts.frame_index
        self._store_static("init_sidecar_frame", sidx)
        self._store_static("init_goal", reader.goal(float(motion.framerate)))
        odo_d, odo_t = reader.odometry()
        self._store_static("init_odo_drift", odo_d)
        self._store_static("init_odo_delay", odo_t)
        self._store_static("init_xi_dyn", reader.dynamic_context())
        self._store_static("init_actuator_lags_all", self._collect_lags())
        self._store_static("init_encoder_bias", self.robot.data.encoder_bias)
        rp, rR, rv, rw, rq, rqd = mdp.reference_state(f0, orig0)
        self._store_static("init_ref_p", rp)
        self._store_static("init_ref_R", rR.reshape(self.N, 9))
        self._store_static("init_ref_v", rv)
        self._store_static("init_ref_w", rw)
        self._store_static("init_ref_q", rq)
        self._store_static("init_ref_qd", rqd)
        self._store_static("init_ref_link_pos", motion.link_p[f0] + orig0.unsqueeze(1))
        S_ini = reader.state()
        fk_ini = mdp.kin.forward(*S_ini)
        self._store_static("init_meas_link_pos", fk_ini[0])
        self._store_static("init_ref_flag", motion.flag(f0, ph0))
        self._store_static("init_meas_flag", reader.contact())
        tb, tv = self.contacts.targets(estimated=True)
        self._store_static("init_target_b_pos", tb)
        self._store_static("init_target_b_valid", tv)
        self._store_static("init_target_w_pos", self.contacts.ref_target_pos_w)
        self._store_static("init_target_exists", self.contacts.ref_target_exists)
        self._store_static("init_next_onset_frame", self._next_onset_for_envs(mid, sidx))
        self._store_static("init_ref_contact_age", self.contacts.ref_contact_age)
        stats = getattr(env, "reset_penetration_stats", None)
        if stats is not None:
            self.prev_reset_stats = _as_t(stats).detach().clone().to(torch.float64)
            self._alloc_static("init_reset_penetration_stats", (4,), torch.float64, device="cpu")
            self.static_buf["init_reset_penetration_stats"][:] = self.prev_reset_stats.cpu()
        self._alloc_static("init_rng_torch_cpu_state", (torch.get_rng_state().numel(),), torch.uint8, device="cpu")
        self.static_buf["init_rng_torch_cpu_state"][:] = torch.get_rng_state()
        if torch.cuda.is_available():
            cs = torch.cuda.get_rng_state().cpu()
            self._alloc_static("init_rng_torch_cuda_state", (cs.numel(),), torch.uint8, device="cpu")
            self.static_buf["init_rng_torch_cuda_state"][:] = cs
        self.meta["rng_at_batch_begin"] = _rng_fingerprint()
        self.meta["init_shapes"] = {k: list(v.shape) for k, v in self.static_buf.items() if k.startswith("init_")}
        print("[P1D_CAPTURE] batch_begin captured init state/fingerprint", flush=True)

    # -- pre action ---------------------------------------------------------
    @torch.no_grad()
    def on_pre_state(self, *, S0, obs, steps, active, env, runner, mdp, reader, motion, mb):
        if not self.ready or not self.batch_started:
            return
        t = int(steps)
        if t >= self.T:
            raise RuntimeError(f"step index {t} exceeds preallocated T={self.T}")
        self.t_used = max(self.t_used, t + 1)
        self._store("active", t, active)
        self._store("obs_policy", t, obs)
        f0, ph0, orig0 = motion.current_frame()
        self._store("f0", t, f0)
        self._store("phase0", t, ph0)
        self._store("origin0", t, orig0)
        # deterministic raw terms and applied observation noise
        for name in EXPECTED_POLICY_TERMS:
            row = self.term_by_name[name]
            cfg = self.term_cfg_by_name[name]
            start, stop, feat, hist = row["start"], row["stop"], row["feature_dim"], row["history_length"]
            if name == "contact_targets":
                raw = self.contacts.targets(estimated=True)[0].flatten(1)
            else:
                raw = cfg.func(env, **cfg.params)
            self._store(f"raw_{name}", t, raw)
            if name in NOISY_POLICY_TERMS:
                actual = obs[:, stop - feat : stop] if hist > 0 else obs[:, start:stop]
                self._store(f"noise_{name}", t, actual - raw)

    # -- action -------------------------------------------------------------
    @torch.no_grad()
    def on_action(self, *, a_pre, eps, a, steps, env):
        if not self.ready or not self.batch_started:
            return
        t = int(steps)
        self._store("a_pre", t, a_pre)
        self._store("a_eps", t, eps)
        self._store("a_applied", t, a)

    # -- post step (pre-reset) ---------------------------------------------
    @torch.no_grad()
    def _collect_lags(self) -> torch.Tensor:
        lags = []
        for act in self.robot.actuators:
            db = getattr(act, "delay_buffer", None)
            if db is None:
                lags.append(torch.full((self.N,), -1.0, device=self.device))
            else:
                lags.append(_as_t(db.current_lags).to(torch.float32).clone())
        return torch.stack(lags, dim=-1)

    @torch.no_grad()
    def _next_onset_for_envs(self, mid: torch.Tensor, sidx: torch.Tensor) -> torch.Tensor:
        row = self.sel_lookup[mid.to(torch.long)]
        if bool((row < 0).any()):
            raise RuntimeError("env motion id not in selected clips")
        # table_gpu: [n_selected, Tmax, 9]; gather per env
        out = self.next_onset_table[row, sidx.to(torch.long)]  # [N,9]
        return out.to(torch.int32)

    @torch.no_grad()
    def on_post_step(self, *, S0, S1, f1, phase1, origin1, c, obs, bad, xy, maxxy, maxdev, err, steps, active, env_clip, env, runner, mdp, reader, motion, mb):
        if not self.ready or not self.batch_started:
            return
        t = int(steps) - 1
        self._store("bad", t, bad)
        # raw simulator state before any reset (env.cfg.auto_reset is False; eval resets only later)
        data = env.sim.data
        self._store("qpos", t, data.qpos)
        self._store("qvel", t, data.qvel)
        self._store("f1", t, f1)
        self._store("phase1", t, phase1)
        self._store("origin1", t, origin1)
        cid = motion.clip_id[f1]
        self._store("frame_local1", t, f1 - motion.clip_start[cid])
        mid = _as_t(mb._assigned_env_motion_selection).detach().to(torch.int64)
        self._store("motion_id", t, mid)
        sidx = self.contacts.frame_index
        self._store("sidecar_frame", t, sidx)
        self._store("goal", t, reader.goal(float(motion.framerate)))
        odo_d, odo_t = reader.odometry()
        self._store("odo_drift", t, odo_d)
        self._store("odo_delay", t, odo_t)
        self._store("xi_dyn", t, reader.dynamic_context())
        self._store("actuator_lags_all", t, self._collect_lags())
        self._store("encoder_bias", t, self.robot.data.encoder_bias)
        # kinematics / contact flags
        meas_links = mdp.kin.forward(*S1)[0]  # (N,9,3) contact links, same FK as evaluator
        ref_links = motion.link_p[f1] + origin1.unsqueeze(1)
        self._store("meas_link_pos", t, meas_links)
        self._store("ref_link_pos", t, ref_links)
        self._store("ref_flag", t, motion.flag(f1, phase1))
        self._store("meas_flag", t, c)
        self._store("pelvis_err", t, S1[0] - mdp.reference_state(f1, origin1)[0])
        self._store("xy", t, xy)
        self._store("maxxy_run", t, maxxy)
        self._store("maxdev_run", t, maxdev)
        self._store("link_err9", t, err)
        # contact sensors (force histories are already computed by the env sensors)
        cs_data = self.contact_sensor.data
        fh = _as_t(cs_data.force_history)
        self._store("acp_force_history", t, fh[:, self.contact_sensor_ids, :, :])
        afh = _as_t(self.all_contact_sensor.data.force_history)
        self._store("all_force_history", t, afh)
        pt_data = self.points_sensor.data
        self._store("cp_found", t, _as_t(pt_data.found))
        self._store("cp_pos", t, _as_t(pt_data.pos))
        self._store("cp_force", t, _as_t(pt_data.force))
        # targets (estimated pose, noise-free) and next onset frame
        tb, tv = self.contacts.targets(estimated=True)
        self._store("target_b_pos", t, tb)
        self._store("target_b_valid", t, tv)
        self._store("target_w_pos", t, self.contacts.ref_target_pos_w)
        self._store("target_exists", t, self.contacts.ref_target_exists)
        self._store("next_onset_frame", t, self._next_onset_for_envs(mid, sidx))
        self._store("ref_contact_age", t, self.contacts.ref_contact_age)
        # action response
        self._store("joint_pos_target", t, self.robot.data.joint_pos_target)
        self._store("joint_vel_target", t, self.robot.data.joint_vel_target)
        self._store("joint_effort_target", t, self.robot.data.joint_effort_target)
        self._store("processed_action", t, self.act_term._processed_actions)
        self._store("ctrl", t, data.ctrl)
        self._store("actuator_force", t, data.actuator_force)
        self._store("qfrc_actuator", t, data.qfrc_actuator)
        self._store("qfrc_constraint", t, data.qfrc_constraint)
        # termination flags
        tm = env.termination_manager
        self._store("term_flags", t, torch.stack([_as_t(tm.get_term(n)).bool() for n in self.term_names], dim=-1))
        dones = _as_t(tm.dones).bool()
        self._store("dones", t, dones)
        self._store("reset_terminated", t, _as_t(env.reset_terminated).bool())
        self._store("reset_time_outs", t, _as_t(env.reset_time_outs).bool())
        self._store("first_done_active", t, (dones | _as_t(bad).bool()) & _as_t(active).bool())
        # solver diagnostics
        for fname, kind in self.sim_fields.items():
            if not hasattr(data, fname):
                continue
            val = _as_t(getattr(data, fname))
            if kind == "per_env":
                if val.shape[0] == self.N:
                    self._store(fname, t, val.to(torch.int32))
                else:
                    val2 = val.reshape(-1)
                    if val2.numel() == 1:
                        # broadcast a global field over envs is not stored for per_env
                        pass
            else:
                self._store(fname, t, val.reshape(-1)[0].to(torch.int32))
        self._store("qfrc_constraint_norm", t, _as_t(data.qfrc_constraint).norm(dim=-1))
        self._hook_t = time.time()

    # -- reset event --------------------------------------------------------
    @torch.no_grad()
    def on_reset(self, *, steps, ids, first_ids, batch, obs, env, runner, mb, motion, reader, active, env_clip):
        if not self.ready or not self.batch_started:
            return
        t = int(steps) - 1
        mask = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
        mask[ids.to(torch.long)] = True
        self._store("reset_event_envs", t, mask)
        cur = getattr(env, "reset_penetration_stats", None)
        if cur is not None:
            cur = _as_t(cur).detach().to(torch.float64)
            if self.prev_reset_stats is not None:
                self._store("reset_stats_delta", t, cur - self.prev_reset_stats)
            self.prev_reset_stats = cur.clone()
        self.reset_calls_after_init += 1

    # -- batch end ----------------------------------------------------------
    @torch.no_grad()
    def on_batch_end(self, *, steps, active, env, runner, first, batch):
        if not self.ready:
            return
        self.steps_total = int(steps)
        self._alloc_static("unfinished_active", (self.N,), torch.bool)
        self._store_static("unfinished_active", _as_t(active).bool())
        self._alloc_static("env_clip_final", (self.N,), torch.int64)
        self._store_static("env_clip_final", self.env_clip)
        stats = getattr(env, "reset_penetration_stats", None)
        if stats is not None:
            self._alloc_static("final_reset_penetration_stats", (4,), torch.float64, device="cpu")
            self.static_buf["final_reset_penetration_stats"][:] = _as_t(stats).detach().to(torch.float64).cpu()
        self.meta["rng_at_batch_end"] = _rng_fingerprint()
        self.meta["batch_end"] = {
            "steps_total": self.steps_total,
            "reset_calls_after_init": self.reset_calls_after_init,
            "wall_s_since_ready": time.time() - self._init_t,
        }
        print(f"[P1D_CAPTURE] batch_end steps={self.steps_total} reset_calls_after_init={self.reset_calls_after_init} errors={len(self.errors)}", flush=True)

    # -- save ---------------------------------------------------------------
    def save(self, extra_meta: dict | None = None) -> dict:
        self.outdir.mkdir(parents=True, exist_ok=True)
        T_used = self.steps_total if self.steps_total > 0 else self.t_used
        arrays: dict[str, np.ndarray] = {}
        for name, t in self.step_buf.items():
            used = min(T_used, t.shape[0])
            arrays[name] = t[:used].detach().cpu().numpy()
        for name, t in self.static_buf.items():
            arrays[name] = t.detach().cpu().numpy()
        npz_path = self.outdir / "capture.npz"
        np.savez(npz_path, **arrays)
        meta = dict(self.meta)
        meta["errors"] = self.errors
        meta["schema"] = self.schema
        meta["steps_used"] = T_used
        meta["array_shapes"] = {k: list(v.shape) for k, v in arrays.items()}
        meta["array_dtypes"] = {k: str(v.dtype) for k, v in arrays.items()}
        meta["npz_sha256"] = sha256_file(npz_path)
        meta["npz_bytes"] = npz_path.stat().st_size
        if extra_meta:
            meta.update(extra_meta)
        meta_path = self.outdir / "capture_meta.json"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
        return {"npz": str(npz_path), "meta": str(meta_path), "steps_used": T_used, "bytes": npz_path.stat().st_size, "errors": list(self.errors)}
