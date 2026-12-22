#!/usr/bin/env python3
"""In-process passive capture for eval_tracker.main.

Installed only when ``P1CAPTURE=1``. The upstream file is not edited. The
patched ``main`` is compiled in memory after a strip-equals-original check.
Capture reads tensors the evaluator already computed. It does not call
reset, step, or any RNG, and it does not change scoring.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path

from p1capture import (
    TRAJ_ITERS,
    apply_patch,
    extract_main,
    sha256_bytes,
    strip_patch,
    unified_diff,
    verify_patch,
)

PROJECT_ROOT = Path("/root/gpufree-data/ACP")
UPSTREAM_EVAL = PROJECT_ROOT / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py"


class CaptureRuntime:
    def __init__(self, *, cohort: str, checkpoint: Path, out: Path, traj: bool):
        self.cohort = cohort
        self.checkpoint = Path(checkpoint)
        self.out = Path(out)
        match = re.search(r"model_(\d+)\.pt$", self.checkpoint.name)
        self.iteration = int(match.group(1)) if match else None
        self.traj_requested = bool(traj)
        self.traj_enabled = bool(traj) and cohort == "fixed" and self.iteration in TRAJ_ITERS
        capture_dir = os.environ.get("P1CAPTURE_DIR")
        self.capture_dir = Path(capture_dir) if capture_dir else Path(str(self.out) + ".capture")
        self.episodes: list[dict] = []
        self.errors: list[str] = []
        self.term_names: list[str] = []
        self.names: list[str] = []
        self.env = None
        self.reader = None
        self.motion = None
        self.nq = None
        self.joint_names: list[str] = []
        self.free_q = None
        self.joint_q = None
        self.dumped = False
        self.batch_first = 0
        self.n_cohort = 0
        self.E = 8
        self.active = None
        self.env_clip = None
        self.steps_env = None
        self.last_xy = None
        self.last_maxxy = None
        self.qpos_buf = None
        self.frame_buf = None
        self.origin_buf = None
        self.local_buf = None
        self.filled = None
        self.traj_cpu: dict[tuple[int, int], dict] = {}
        self.clip_start = None
        self.clip_id = None

    def _safe(self, label: str, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # keep the official eval running; record the capture fault
            self.errors.append(f"{label}: {type(exc).__name__}: {exc}")
            self.errors.append(traceback.format_exc(limit=8))
            return None

    def on_eval_ready(self, env, reader, motion, names, args, term_names=None):
        self._safe("on_eval_ready", self._on_eval_ready, env, reader, motion, names, args)

    def _on_eval_ready(self, env, reader, motion, names, args):
        self.env = env
        self.reader = reader
        self.motion = motion
        self.names = list(names)
        self.E = int(args.episodes)
        qpos = env.sim.data.qpos
        self.nq = int(qpos.shape[-1])
        self.free_q = reader.free_q.detach().to("cpu")
        self.joint_q = reader.joint_q.detach().to("cpu")
        self.joint_names = list(env.scene["robot"].joint_names)
        self.clip_start = motion.clip_start
        self.clip_id = motion.clip_id
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        if self.traj_enabled:
            import torch

            n = int(env.num_envs)
            t = int(args.max_steps) + 1
            device = qpos.device
            self.qpos_buf = torch.zeros(n, t, self.nq, device=device, dtype=qpos.dtype)
            self.frame_buf = torch.zeros(n, t, device=device, dtype=torch.int32)
            self.local_buf = torch.zeros(n, t, device=device, dtype=torch.int32)
            self.origin_buf = torch.zeros(n, t, 3, device=device, dtype=qpos.dtype)
            self.filled = torch.zeros(n, device=device, dtype=torch.int32)
            self.steps_env = torch.zeros(n, device=device, dtype=torch.int32)
        else:
            import torch

            self.steps_env = torch.zeros(int(env.num_envs), device=qpos.device, dtype=torch.int32)

    def on_term_names(self, term_names):
        self.term_names = list(term_names)

    def on_batch_begin(self, env, reader, motion, env_clip, active, batch, first, E, names):
        self._safe("on_batch_begin", self._on_batch_begin, env, reader, motion, env_clip, active, batch, first, E, names)

    def _on_batch_begin(self, env, reader, motion, env_clip, active, batch, first, E, names):
        self.env_clip = env_clip
        self.active = active
        self.batch_first = int(first)
        self.E = int(E)
        self.n_cohort = int(len(batch) * E)
        self.names = list(names)
        self.steps_env.zero_()
        if self.traj_enabled:
            self.filled.zero_()
            self._write_slot(env, motion, slot=0)
            self.filled.fill_(1)

    def _write_slot(self, env, motion, slot: int, f1=None, origin1=None):
        """Write every env at a fixed time index. No mask, no host sync."""
        qpos = env.sim.data.qpos
        if f1 is None or origin1 is None:
            f1, _phase, origin1 = motion.current_frame()
        if slot < 0 or slot >= self.qpos_buf.shape[1]:
            return
        self.qpos_buf[:, slot] = qpos
        self.frame_buf[:, slot] = f1.to(dtype=self.frame_buf.dtype)
        local = f1 - self.clip_start[self.clip_id[f1]]
        self.local_buf[:, slot] = local.to(dtype=self.local_buf.dtype)
        self.origin_buf[:, slot] = origin1

    def on_step(self, env, reader, motion, active, env_clip, f1, origin1, xy, maxxy, steps):
        self._safe("on_step", self._on_step, env, active, f1, origin1, xy, maxxy, steps)

    def _on_step(self, env, active, f1, origin1, xy, maxxy, steps):
        self.last_xy = xy
        self.last_maxxy = maxxy
        self.steps_env.fill_(int(steps))
        if not self.traj_enabled:
            return
        # Time index equals the evaluator step counter. Write the full batch on GPU.
        self._write_slot(self.env, self.motion, slot=int(steps), f1=f1, origin1=origin1)
        self.filled.fill_(int(steps) + 1)

    def on_finish(self, first_ids, env_clip, reached, failed, progress, maxdev, xy, maxxy, fired, term_names, steps, args):
        self._safe(
            "on_finish",
            self._on_finish,
            first_ids,
            env_clip,
            reached,
            failed,
            progress,
            maxdev,
            xy,
            maxxy,
            fired,
            term_names,
            steps,
            args,
        )

    def _on_finish(self, first_ids, env_clip, reached, failed, progress, maxdev, xy, maxxy, fired, term_names, steps, args):
        ids = first_ids.detach().to("cpu").tolist()
        clips = env_clip[first_ids].detach().to("cpu").tolist()
        reached_l = reached.detach().to("cpu").tolist()
        failed_l = failed.detach().to("cpu").tolist()
        progress_l = progress.detach().to("cpu").tolist()
        maxdev_l = maxdev[first_ids].detach().to("cpu").tolist()
        xy_l = xy[first_ids].detach().to("cpu").tolist()
        maxxy_l = maxxy[first_ids].detach().to("cpu").tolist()
        fired_l = fired.detach().to("cpu").tolist()
        success = (reached & progress).detach().to("cpu").tolist()
        strict = (reached & progress & (maxdev[first_ids] < args.strict_eps)).detach().to("cpu").tolist()
        names = list(term_names) + ["nonfinite"]
        for row, env_id in enumerate(ids):
            env_id = int(env_id)
            if env_id >= self.n_cohort:
                continue
            reasons = [names[i] for i, flag_row in enumerate(fired_l) if float(flag_row[row]) > 0]
            # fired is stacked [n_terms+1, n_first]
            outcome = "survive" if bool(reached_l[row]) else "early_terminated"
            rec = {
                "clip": self.names[int(clips[row])],
                "motion_index": int(clips[row]),
                "episode": int(env_id % self.E),
                "env_id": env_id,
                "batch_first": self.batch_first,
                "steps": int(steps),
                "outcome": outcome,
                "reasons": reasons,
                "final_xy": float(xy_l[row]),
                "max_xy": float(maxxy_l[row]),
                "maxdev": float(maxdev_l[row]),
                "survive": bool(reached_l[row]),
                "failed": bool(failed_l[row]),
                "success": bool(success[row]),
                "strict_success": bool(strict[row]),
                "iteration": self.iteration,
                "cohort": self.cohort,
            }
            self.episodes.append(rec)
            if self.traj_enabled:
                self._snapshot_traj(env_id, rec)

    def _snapshot_traj(self, env_id: int, rec: dict):
        length = int(rec["steps"]) + 1
        if length <= 0:
            return
        length = min(length, int(self.qpos_buf.shape[1]))
        key = (int(rec["motion_index"]), int(rec["episode"]))
        qpos = self.qpos_buf[env_id, :length].detach().to("cpu").contiguous()
        frames = self.frame_buf[env_id, :length].detach().to("cpu").contiguous()
        local = self.local_buf[env_id, :length].detach().to("cpu").contiguous()
        origin = self.origin_buf[env_id, :length].detach().to("cpu").contiguous()
        free = self.free_q.long()
        joints = self.joint_q.long()
        self.traj_cpu[key] = {
            "qpos": qpos.numpy(),
            "ref_frame": frames.numpy(),
            "ref_frame_local": local.numpy(),
            "origin": origin.numpy(),
            "root_pos": qpos[:, free[:3]].numpy(),
            "root_quat": qpos[:, free[3:7]].numpy(),
            "joint_pos": qpos[:, joints].numpy(),
            "clip": rec["clip"],
            "episode": rec["episode"],
            "steps": rec["steps"],
            "outcome": rec["outcome"],
            "success": rec["success"],
        }

    def on_unfinished(self, active, env_clip, xy, maxxy, steps):
        self._safe("on_unfinished", self._on_unfinished, active, env_clip, xy, maxxy, steps)

    def _on_unfinished(self, active, env_clip, xy, maxxy, steps):
        if active is None or not bool(active.any()):
            return
        ids = active.nonzero(as_tuple=False).squeeze(-1)
        if ids.ndim == 0:
            ids = ids.unsqueeze(0)
        id_list = ids.detach().to("cpu").tolist()
        clips = env_clip[ids].detach().to("cpu").tolist()
        xy_l = xy[ids].detach().to("cpu").tolist() if xy is not None else [None] * len(id_list)
        maxxy_l = maxxy[ids].detach().to("cpu").tolist() if maxxy is not None else [None] * len(id_list)
        for row, env_id in enumerate(id_list):
            env_id = int(env_id)
            if env_id >= self.n_cohort:
                continue
            rec = {
                "clip": self.names[int(clips[row])],
                "motion_index": int(clips[row]),
                "episode": int(env_id % self.E),
                "env_id": env_id,
                "batch_first": self.batch_first,
                "steps": int(steps),
                "outcome": "unfinished",
                "reasons": ["max_steps"],
                "final_xy": None if xy_l[row] is None else float(xy_l[row]),
                "max_xy": None if maxxy_l[row] is None else float(maxxy_l[row]),
                "maxdev": None,
                "survive": False,
                "failed": False,
                "success": False,
                "strict_success": False,
                "iteration": self.iteration,
                "cohort": self.cohort,
            }
            self.episodes.append(rec)
            if self.traj_enabled:
                self._snapshot_traj(env_id, rec)

    def on_batch_end(self, first, steps):
        self._safe("on_batch_end", self._flush_batch_traj)

    def _flush_batch_traj(self):
        if not self.traj_enabled or not self.traj_cpu:
            return
        traj_dir = self.capture_dir / "traj"
        traj_dir.mkdir(parents=True, exist_ok=True)
        import numpy as np

        by_clip: dict[int, list] = {}
        for (motion_index, episode), payload in self.traj_cpu.items():
            by_clip.setdefault(motion_index, []).append(payload)
        for motion_index, rows in by_clip.items():
            path = traj_dir / f"{motion_index:04d}.npz"
            packed = {"motion_index": np.int32(motion_index), "clip": rows[0]["clip"]}
            for row in rows:
                ep = int(row["episode"])
                packed[f"ep{ep}_qpos"] = row["qpos"]
                packed[f"ep{ep}_ref_frame"] = row["ref_frame"]
                packed[f"ep{ep}_ref_frame_local"] = row["ref_frame_local"]
                packed[f"ep{ep}_origin"] = row["origin"]
                packed[f"ep{ep}_root_pos"] = row["root_pos"]
                packed[f"ep{ep}_root_quat"] = row["root_quat"]
                packed[f"ep{ep}_joint_pos"] = row["joint_pos"]
                packed[f"ep{ep}_steps"] = np.int32(row["steps"])
                packed[f"ep{ep}_outcome"] = np.asarray(row["outcome"])
                packed[f"ep{ep}_success"] = np.asarray(bool(row["success"]))
            if path.exists():
                with np.load(path, allow_pickle=True) as old:
                    merged = {k: old[k] for k in old.files}
                merged.update(packed)
                packed = merged
            np.savez_compressed(path, **packed)
        self.traj_cpu.clear()

    def on_eval_end(self):
        self._safe("on_eval_end", self.dump, True)

    def dump(self, complete: bool = False):
        if self.dumped and complete:
            return
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        if self.traj_enabled:
            self._flush_batch_traj()
        payload = {
            "complete": bool(complete) and not self.errors,
            "cohort": self.cohort,
            "iteration": self.iteration,
            "checkpoint": str(self.checkpoint),
            "out": str(self.out),
            "traj_requested": self.traj_requested,
            "traj_enabled": self.traj_enabled,
            "n_episodes": len(self.episodes),
            "term_names": self.term_names,
            "joint_names": self.joint_names,
            "nq": self.nq,
            "errors": self.errors,
            "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
            "episodes": self.episodes,
        }
        (self.capture_dir / "episodes.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
        manifest = {k: payload[k] for k in payload if k != "episodes"}
        (self.capture_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
        if complete:
            self.dumped = True


_RUNTIME: CaptureRuntime | None = None


def _atexit_dump():
    if _RUNTIME is not None and not _RUNTIME.dumped:
        try:
            _RUNTIME.dump(False)
        except Exception:
            pass


def install_from_eval(module, *, cohort: str, checkpoint: Path, out: Path) -> CaptureRuntime:
    """Replace ``module.main`` with a patched copy. Original main is kept."""
    global _RUNTIME
    report = verify_patch()
    if not report["strip_equals_original"]:
        raise RuntimeError("capture patch strip check failed; refusing to replace eval_tracker.main")
    source = UPSTREAM_EVAL.read_text()
    original_main = extract_main(source)
    patched_main = apply_patch(original_main)
    if strip_patch(patched_main) != original_main:
        raise RuntimeError("patched main does not restore")
    traj = os.environ.get("P1CAPTURE_TRAJ") == "1"
    runtime = CaptureRuntime(cohort=cohort, checkpoint=Path(checkpoint), out=Path(out), traj=traj)
    runtime.capture_dir.mkdir(parents=True, exist_ok=True)
    (runtime.capture_dir / "eval_tracker.main.original.py").write_text(original_main)
    (runtime.capture_dir / "eval_tracker.main.capture.py").write_text(patched_main)
    (runtime.capture_dir / "eval_tracker.main.capture.diff").write_text(unified_diff(original_main, patched_main))
    (runtime.capture_dir / "patch_check.json").write_text(
        json.dumps(
            {
                "strip_equals_original": True,
                "upstream_sha256": sha256_bytes(source.encode()),
                "original_main_sha256": report["original_main_sha256"],
                "patched_main_sha256": report["patched_main_sha256"],
            },
            indent=1,
        )
        + "\n"
    )
    namespace = dict(module.__dict__)
    namespace["_p1cap"] = runtime
    exec(compile(patched_main, "<p1capture eval_tracker.main>", "exec"), namespace)
    module._p1cap_original_main = module.main
    module.main = namespace["main"]
    _RUNTIME = runtime
    atexit.register(_atexit_dump)
    print(
        f"[P1CAPTURE] enabled cohort={cohort} iteration={runtime.iteration} traj={runtime.traj_enabled} dir={runtime.capture_dir}",
        flush=True,
    )
    return runtime
