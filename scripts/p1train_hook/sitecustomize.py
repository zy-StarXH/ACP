"""Lightweight passive instrumentation for formal H0_S1_HeightMap_Seed42 training (worker B).

Injected via PYTHONPATH=scripts/p1train_hook into the ORIGINAL
`python -m instinct_mj.scripts.acp.train_on_dataset` CLI process. It never
replaces or modifies algorithm / reward / network / optimizer / update logic.

Records only items missing from the original logs:
  * real simulated env reward (and done flags) accumulated passively on GPU
    from the vecenv wrapper's returned reward tensor (no per-step host sync),
    flushed only at warmup, first iterations and every 100 iterations;
  * setup/config/dataset loaded counts;
  * first world-model update weight delta + gradient finiteness;
  * first policy update before/after actor-critic weight deltas + gradient
    finiteness (and its returned scalar losses);
  * verified lossless metadata.yaml cache (same lossless double-parse check
    as the benchmark; can be disabled with P1TRAIN_METADATA_CACHE=0).
Nothing is installed unless P1TRAIN_PASSIVE_DIR is set.
"""

from __future__ import annotations

import importlib.abc
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

_PASSIVE = os.environ.get("P1TRAIN_PASSIVE_DIR")
if _PASSIVE:
    _PASSIVE_PATH = Path(_PASSIVE).resolve()
    _TAG = os.environ.get("P1TRAIN_TAG", "H0_S1_HeightMap_Seed42")
    _LOCK = threading.RLock()
    _STATE = {
        "tag": _TAG,
        "pid": os.getpid(),
        "start_time": time.time(),
        "vecenv": None,
        "last_reward_flush": None,
        "metadata_cache": None,
        "setup": None,
        "wm_snapshot": None,
        "policy_snapshot": None,
        "first_wm": None,
        "first_policy": None,
    }

    def _atomic_write_json(name: str, obj) -> None:
        try:
            _PASSIVE_PATH.mkdir(parents=True, exist_ok=True)
            tmp = _PASSIVE_PATH / (name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, default=str, allow_nan=False)
            os.replace(tmp, _PASSIVE_PATH / name)
        except Exception as exc:  # noqa: BLE001
            print(f"[P1TRAIN] passive write failed ({name}): {exc}", flush=True)

    def _to_float(x):
        try:
            if hasattr(x, "detach"):
                return float(x.detach().double().item())
            return float(x)
        except Exception:
            return None

    def _flatten_scalars(obj, prefix=""):
        out = {}
        if isinstance(obj, dict):
            for k, v in obj.items():
                out.update(_flatten_scalars(v, f"{prefix}.{k}" if prefix else str(k)))
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                out.update(_flatten_scalars(v, f"{prefix}[{i}]"))
        else:
            val = _to_float(obj)
            if val is not None:
                out[prefix or "value"] = val
        return out

    def _flush_rewards(reason: str, runner_it=None, log_it=None, phase=None) -> None:
        ve = _STATE.get("vecenv")
        if ve is None or not hasattr(ve, "_p1train_rew_count"):
            return
        try:
            cnt = int(getattr(ve, "_p1train_rew_count", 0))
            if cnt <= 0:
                return
            total_sum = float(ve._p1train_rew_sum.item())
            done_sum = float(ve._p1train_done_sum.item())
            mn = float(ve._p1train_rew_min.item())
            mx = float(ve._p1train_rew_max.item())
            finite = bool(ve._p1train_rew_finite.item())
            prev = _STATE.get("last_reward_flush")
            prev_cnt = int(prev["env_steps_count"]) if prev else 0
            prev_sum = float(prev["reward_sum"]) if prev else 0.0
            prev_done = float(prev["done_flag_sum"]) if prev else 0.0
            win_cnt = cnt - prev_cnt
            rec = {
                "tag": _TAG,
                "pid": os.getpid(),
                "ts": time.time(),
                "reason": reason,
                "runner_it_0based": runner_it,
                "log_it": log_it,
                "phase": phase,
                "env_steps_count": cnt,
                "reward_sum": total_sum,
                "reward_mean_per_env_step": total_sum / cnt,
                "reward_min_per_env_step": mn,
                "reward_max_per_env_step": mx,
                "done_flag_sum": done_sum,
                "done_fraction": done_sum / cnt,
                "rewards_all_finite": finite,
                "window_since_last_flush": {
                    "env_steps_count": win_cnt,
                    "reward_sum": total_sum - prev_sum,
                    "reward_mean_per_env_step": ((total_sum - prev_sum) / win_cnt) if win_cnt > 0 else None,
                    "done_fraction": ((done_sum - prev_done) / win_cnt) if win_cnt > 0 else None,
                },
                "note": "Real simulated environment rewards from InstinctRlVecEnvWrapper.step, summed over reward terms per env per env-step (runner r_sim = rew.sum(-1)); accumulated passively on GPU with no per-step host sync.",
            }
            _STATE["last_reward_flush"] = {
                "env_steps_count": cnt,
                "reward_sum": total_sum,
                "done_flag_sum": done_sum,
                "ts": rec["ts"],
            }
            _atomic_write_json("reward_stats.json", rec)
        except Exception as exc:  # noqa: BLE001
            print(f"[P1TRAIN] reward flush failed: {type(exc).__name__}: {exc}", flush=True)

    def _snapshot_module(module):
        return [(n, p.detach().clone()) for n, p in module.named_parameters()]

    def _delta_and_grad_summary(snap, module) -> dict:
        import torch

        total = 0
        changed = 0
        missing = 0
        grad_numel = 0
        names_nonfinite = []
        names_grad_nonfinite = []
        # aggregate on the module's device; one host read at the end
        p0_dev = next((p for _, p in module.named_parameters()), None)
        dev = p0_dev.device if p0_dev is not None else torch.device("cpu")
        l2sq = torch.zeros((), dtype=torch.float64, device=dev)
        maxabs = torch.zeros((), dtype=torch.float64, device=dev)
        finite = torch.ones((), dtype=torch.bool, device=dev)
        grad_l2sq = torch.zeros((), dtype=torch.float64, device=dev)
        grad_maxabs = torch.zeros((), dtype=torch.float64, device=dev)
        grad_finite = torch.ones((), dtype=torch.bool, device=dev)
        params_now = dict(module.named_parameters())
        for name, old in snap:
            p = params_now.get(name)
            if p is None:
                continue
            d = p.detach().double() - old.double()
            l2sq = l2sq + (d * d).sum()
            maxabs = torch.maximum(maxabs, d.abs().max())
            changed += int((d != 0).sum().item())
            total += int(d.numel())
            ok = torch.isfinite(d).all()
            finite = finite & ok
            if not bool(ok.item()):
                names_nonfinite.append(name)
            g = p.grad
            if g is None:
                missing += 1
            else:
                gd = g.detach().double()
                grad_l2sq = grad_l2sq + (gd * gd).sum()
                grad_maxabs = torch.maximum(grad_maxabs, gd.abs().max())
                grad_numel += int(gd.numel())
                gok = torch.isfinite(gd).all()
                grad_finite = grad_finite & gok
                if not bool(gok.item()):
                    names_grad_nonfinite.append(name)
        return {
            "param_numel": total,
            "changed_numel": changed,
            "changed_fraction": (changed / total) if total else None,
            "delta_l2": math.sqrt(float(l2sq.item())),
            "delta_max_abs": float(maxabs.item()),
            "delta_all_finite": bool(finite.item()),
            "nonfinite_param_tensors": names_nonfinite,
            "grad_numel": grad_numel,
            "grad_missing_tensors": missing,
            "grad_l2_after_update_clip": math.sqrt(float(grad_l2sq.item())) if grad_numel else None,
            "grad_max_abs": float(grad_maxabs.item()) if grad_numel else None,
            "grad_all_finite": bool(grad_finite.item()) if grad_numel else None,
            "nonfinite_grad_tensors": names_grad_nonfinite,
        }

    # ------------------------------------------------------------------ module patches
    def _patch_mesh_terrains(mod) -> None:
        if getattr(mod, "_p1train_patched", False):
            return
        if os.environ.get("P1TRAIN_METADATA_CACHE", "1") != "0" and hasattr(mod, "yaml"):
            import copy as _copy
            import hashlib as _hashlib

            real_yaml = mod.yaml
            if not getattr(real_yaml, "_p1train_is_proxy", False):
                try:
                    import yaml as _real_yaml

                    cache = {}

                    class _YamlCacheProxy:
                        _p1train_is_proxy = True

                        def __getattr__(self, name):
                            return getattr(_real_yaml, name)

                        def safe_load(self, stream):
                            name = getattr(stream, "name", None)
                            if isinstance(name, str) and os.path.basename(name) == "metadata.yaml":
                                path = os.path.abspath(name)
                                st = os.stat(path)
                                key = (path, int(st.st_size), int(st.st_mtime_ns))
                                if key not in cache:
                                    stream.seek(0)
                                    first = _real_yaml.safe_load(stream)
                                    raw = Path(path).read_bytes()
                                    second = _real_yaml.safe_load(raw)
                                    canon = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)  # noqa: E731
                                    h1 = _hashlib.sha256(canon(first).encode()).hexdigest()
                                    h2 = _hashlib.sha256(canon(second).encode()).hexdigest()
                                    rec = {
                                        "path": path,
                                        "size_bytes": len(raw),
                                        "raw_sha256": _hashlib.sha256(raw).hexdigest(),
                                        "canonical_sha256_parse1": h1,
                                        "canonical_sha256_parse2": h2,
                                        "lossless_verified": bool(h1 == h2),
                                        "hits": 0,
                                        "misses": 1,
                                        "ts": time.time(),
                                    }
                                    cache[key] = first
                                    with _LOCK:
                                        _STATE["metadata_cache"] = rec
                                    _atomic_write_json("metadata_cache_verification.json", rec)
                                    print(
                                        f"[P1TRAIN] metadata_cache first_load path={path} size={len(raw)} "
                                        f"lossless_verified={h1 == h2} canonical_sha256={h1}",
                                        flush=True,
                                    )
                                    if h1 != h2:
                                        raise RuntimeError("metadata yaml cache lossless verification failed")
                                    return _copy.deepcopy(first)
                                with _LOCK:
                                    if isinstance(_STATE.get("metadata_cache"), dict):
                                        _STATE["metadata_cache"]["hits"] = int(_STATE["metadata_cache"].get("hits", 0)) + 1
                                return _copy.deepcopy(cache[key])
                            return _real_yaml.safe_load(stream)

                    mod.yaml = _YamlCacheProxy()
                except Exception as exc:  # noqa: BLE001
                    print(f"[P1TRAIN] metadata cache patch failed: {type(exc).__name__}: {exc}", flush=True)
        mod._p1train_patched = True

    def _patch_vecenv(mod) -> None:
        cls = getattr(mod, "InstinctRlVecEnvWrapper", None)
        if cls is None or getattr(cls, "_p1train_patched", False):
            return
        orig_step = cls.step

        def wrapped_step(self, actions):  # noqa: ANN001
            obs, rewards, dones, extras = orig_step(self, actions)
            try:
                import torch

                with torch.no_grad():
                    r = rewards
                    if not torch.is_tensor(r):
                        r = torch.as_tensor(r, device=self.device)
                    if r.ndim >= 2:
                        r_env = r.detach().to(dtype=torch.float64).sum(-1)
                    else:
                        r_env = r.detach().to(dtype=torch.float64)
                    if not hasattr(self, "_p1train_rew_count"):
                        self._p1train_rew_sum = torch.zeros((), dtype=torch.float64, device=r_env.device)
                        self._p1train_done_sum = torch.zeros((), dtype=torch.float64, device=r_env.device)
                        self._p1train_rew_min = torch.full((), float("inf"), dtype=torch.float64, device=r_env.device)
                        self._p1train_rew_max = torch.full((), float("-inf"), dtype=torch.float64, device=r_env.device)
                        self._p1train_rew_finite = torch.ones((), dtype=torch.bool, device=r_env.device)
                        self._p1train_rew_count = 0
                        _STATE["vecenv"] = self
                    self._p1train_rew_sum += r_env.sum()
                    self._p1train_rew_count += int(r_env.numel())
                    self._p1train_rew_min = torch.minimum(self._p1train_rew_min, r_env.min())
                    self._p1train_rew_max = torch.maximum(self._p1train_rew_max, r_env.max())
                    self._p1train_rew_finite = self._p1train_rew_finite & torch.isfinite(r).all()
                    if torch.is_tensor(dones):
                        self._p1train_done_sum += dones.detach().to(dtype=torch.float64).sum()
            except Exception as exc:  # noqa: BLE001
                if not getattr(self, "_p1train_step_warned", False):
                    self._p1train_step_warned = True
                    print(f"[P1TRAIN] reward accumulate warning: {type(exc).__name__}: {exc}", flush=True)
            return obs, rewards, dones, extras

        cls.step = wrapped_step
        cls._p1train_patched = True

    def _patch_runner(mod) -> None:
        cls = getattr(mod, "ACPRunner", None)
        if cls is None or getattr(cls, "_p1train_patched", False):
            return
        orig_setup = cls.setup_training
        orig_collect = cls.collect
        orig_wm = cls.wm_update
        orig_pi = cls.policy_update
        orig_learn = cls.learn

        def wrapped_setup(self, *a, **kw):  # noqa: ANN001
            t0 = time.perf_counter()
            orig_setup(self, *a, **kw)
            dt = time.perf_counter() - t0
            try:
                buf = next(iter(self.unwrapped.scene["motion_reference"].motion_buffers.values()))
                meta = buf.yaml_data
                info = {
                    "tag": _TAG,
                    "pid": os.getpid(),
                    "ts": time.time(),
                    "setup_training_s": dt,
                    "home": os.environ.get("HOME"),
                    "cwd": os.getcwd(),
                    "dataset_path": str(os.environ.get("ACP_DATASET")),
                    "buffer_cfg_path": str(buf.cfg.path),
                    "buffer_cfg_metadata_yaml": str(buf.cfg.metadata_yaml),
                    "metadata_motion_files": len(meta.get("motion_files", [])),
                    "metadata_terrains": len(meta.get("terrains", [])),
                    "metadata_total_frames": int(meta.get("total_frames", -1)),
                    "runner_N": int(self.N),
                    "utd": float(self.utd),
                    "trainer_iters_start": int(getattr(self, "it", 0)),
                    "cfg_selected": {
                        k: self.cfg.get(k)
                        for k in (
                            "seed", "max_iterations", "save_interval", "log_interval", "wm_only_iters",
                            "profile_phases", "compile", "compile_policy", "cuda_graph_wm", "cuda_graph_policy",
                            "exact_scan", "lazy_exact_heightmap", "warmup_steps", "replay_ratio", "buffer_steps",
                            "wm_batches", "wm_batch", "wm_window", "pi_batch", "horizon", "policy_updates_per_iter",
                            "lr", "gamma", "lam", "action_noise", "term_source", "contact_source", "resume",
                        )
                        if k in self.cfg
                    },
                    "resume_path": getattr(self, "resume_path", None),
                    "metadata_cache": _STATE.get("metadata_cache"),
                    "cuda_allocated_bytes": int(__import__("torch").cuda.memory_allocated()) if __import__("torch").cuda.is_available() else None,
                    "cuda_reserved_bytes": int(__import__("torch").cuda.memory_reserved()) if __import__("torch").cuda.is_available() else None,
                }
                _STATE["setup"] = info
                _atomic_write_json("setup.json", info)
                print(
                    f"[P1TRAIN] setup tag={_TAG} pid={info['pid']} N={self.N} utd={self.utd:.4f} "
                    f"motions={info['metadata_motion_files']} terrains={info['metadata_terrains']} "
                    f"home={info['home']} dataset={info['dataset_path']} cache_hits={(info['metadata_cache'] or {}).get('hits')} "
                    f"profile_phases={self.cfg.get('profile_phases')} compile={self.cfg.get('compile')} "
                    f"cuda_graph={self.cfg.get('cuda_graph_wm')}/{self.cfg.get('cuda_graph_policy')}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[P1TRAIN] setup record failed: {type(exc).__name__}: {exc}", flush=True)

        def wrapped_collect(self, n_steps, stats):  # noqa: ANN001
            orig_collect(self, n_steps, stats)
            try:
                with _LOCK:
                    idx = int(getattr(self, "_p1train_collect_calls", 0))
                    self._p1train_collect_calls = idx + 1
                it0 = int(getattr(self, "it", -1))
                if idx == 0:
                    _flush_rewards("warmup_collect", runner_it=0, log_it=0, phase="warmup")
                elif it0 >= 0:
                    log_it = it0 + 1
                    if log_it in (1, 10) or (log_it % 100 == 0):
                        _flush_rewards("periodic_collect", runner_it=it0, log_it=log_it, phase="iteration")
            except Exception:
                pass

        def wrapped_wm(self, *a, **kw):  # noqa: ANN001
            try:
                idx = int(getattr(self, "_p1train_wm_calls", 0))
                self._p1train_wm_calls = idx + 1
                if idx == 0 and _STATE.get("wm_snapshot") is None:
                    _STATE["wm_snapshot"] = _snapshot_module(self.wm)
            except Exception:
                idx = -1
            out = orig_wm(self, *a, **kw)
            if idx == 0:
                try:
                    snap = _STATE.pop("wm_snapshot", None)
                    summary = _delta_and_grad_summary(snap, self.wm) if snap is not None else None
                    out_scalars = _flatten_scalars(out) if out is not None else None
                    rec = {
                        "tag": _TAG,
                        "pid": os.getpid(),
                        "ts": time.time(),
                        "runner_it_0based": int(getattr(self, "it", -1)),
                        "log_it": int(getattr(self, "it", -1)) + 1,
                        "update_call_index": 0,
                        "weights": summary,
                        "returned_values": out_scalars,
                        "returned_all_finite": None if out_scalars is None else all(math.isfinite(v) for v in out_scalars.values()),
                        "note": "First world-model gradient step (CapturedUpdate warmup call; includes first-compile/eager warmup); delta is before->after this update; grad is post-backward/post-clip residual on parameters; one synchronous read at this single milestone.",
                    }
                    _STATE["first_wm"] = rec
                    _atomic_write_json("first_wm_update.json", rec)
                    ws = summary or {}
                    print(
                        f"[P1TRAIN] first_wm_update log_it={rec['log_it']} delta_l2={ws.get('delta_l2')} "
                        f"delta_finite={ws.get('delta_all_finite')} grad_l2={ws.get('grad_l2_after_update_clip')} "
                        f"grad_finite={ws.get('grad_all_finite')} returned_finite={rec['returned_all_finite']}",
                        flush=True,
                    )
                    _flush_rewards("first_wm_update", runner_it=rec["runner_it_0based"], log_it=rec["log_it"], phase="iteration")
                except Exception as exc:  # noqa: BLE001
                    print(f"[P1TRAIN] first_wm record failed: {type(exc).__name__}: {exc}", flush=True)
            return out

        def wrapped_pi(self, *a, **kw):  # noqa: ANN001
            try:
                idx = int(getattr(self, "_p1train_policy_calls", 0))
                self._p1train_policy_calls = idx + 1
                if idx == 0 and _STATE.get("policy_snapshot") is None:
                    _STATE["policy_snapshot"] = {
                        "ac": _snapshot_module(self.ac),
                        "critic": _snapshot_module(self.critic),
                    }
            except Exception:
                idx = -1
            out = orig_pi(self, *a, **kw)
            if idx == 0:
                try:
                    snaps = _STATE.pop("policy_snapshot", None) or {}
                    ac_summary = _delta_and_grad_summary(snaps.get("ac"), self.ac) if snaps.get("ac") is not None else None
                    critic_summary = _delta_and_grad_summary(snaps.get("critic"), self.critic) if snaps.get("critic") is not None else None
                    out_scalars = None
                    if isinstance(out, tuple) and len(out) >= 2:
                        head = out[:5]
                        out_scalars = _flatten_scalars(head)
                        if len(out) >= 6 and isinstance(out[5], dict):
                            for k, v in out[5].items():
                                val = _to_float(v)
                                if val is not None:
                                    out_scalars[f"term.{k}"] = val
                    rec = {
                        "tag": _TAG,
                        "pid": os.getpid(),
                        "ts": time.time(),
                        "runner_it_0based": int(getattr(self, "it", -1)),
                        "log_it": int(getattr(self, "it", -1)) + 1,
                        "update_call_index": 0,
                        "actor_critic_delta": ac_summary,
                        "critic_delta": critic_summary,
                        "returned_values": out_scalars,
                        "returned_all_finite": None if out_scalars is None else all(math.isfinite(v) for v in out_scalars.values()),
                        "note": "First policy+critic update (CapturedUpdate warmup call at the first joint iteration, after wm_only_iters=500); deltas are before->after this update for self.ac (policy network) and runner self.critic; grad is post-backward/post-clip residual; one synchronous read at this single milestone.",
                    }
                    _STATE["first_policy"] = rec
                    _atomic_write_json("first_policy_update.json", rec)
                    ac = ac_summary or {}
                    cr = critic_summary or {}
                    print(
                        f"[P1TRAIN] first_policy_update log_it={rec['log_it']} ac_delta_l2={ac.get('delta_l2')} "
                        f"ac_grad_l2={ac.get('grad_l2_after_update_clip')} ac_grad_finite={ac.get('grad_all_finite')} "
                        f"critic_delta_l2={cr.get('delta_l2')} critic_grad_l2={cr.get('grad_l2_after_update_clip')} "
                        f"critic_grad_finite={cr.get('grad_all_finite')} returned_finite={rec['returned_all_finite']}",
                        flush=True,
                    )
                    _flush_rewards("first_policy_update", runner_it=rec["runner_it_0based"], log_it=rec["log_it"], phase="iteration")
                except Exception as exc:  # noqa: BLE001
                    print(f"[P1TRAIN] first_policy record failed: {type(exc).__name__}: {exc}", flush=True)
            return out

        def wrapped_learn(self, *a, **kw):  # noqa: ANN001
            t0 = time.perf_counter()
            status, err = "completed", None
            try:
                return orig_learn(self, *a, **kw)
            except BaseException as exc:  # noqa: BLE001
                status, err = type(exc).__name__, f"{type(exc).__name__}: {exc}"
                raise
            finally:
                try:
                    _flush_rewards("learn_end", runner_it=int(getattr(self, "it", -1)), log_it=int(getattr(self, "it", -1)) + 1, phase="end")
                    _atomic_write_json(
                        "passive_final.json",
                        {
                            "tag": _TAG,
                            "pid": os.getpid(),
                            "ts": time.time(),
                            "status": status,
                            "error": err,
                            "learn_wall_s": time.perf_counter() - t0,
                            "final_it": int(getattr(self, "it", -1)),
                            "wm_calls": int(getattr(self, "_p1train_wm_calls", 0)),
                            "policy_calls": int(getattr(self, "_p1train_policy_calls", 0)),
                            "collect_calls": int(getattr(self, "_p1train_collect_calls", 0)),
                        },
                    )
                except Exception:
                    pass

        cls.setup_training = wrapped_setup
        cls.collect = wrapped_collect
        cls.wm_update = wrapped_wm
        cls.policy_update = wrapped_pi
        cls.learn = wrapped_learn
        cls._p1train_patched = True

    _TARGETS = {
        "instinct_mj.rl.acp.runner": _patch_runner,
        "instinct_mj.rl.vecenv_wrapper": _patch_vecenv,
        "instinct_mj.terrains.trimesh.mesh_terrains": _patch_mesh_terrains,
    }

    class _P1TrainHookFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._busy = set()

        def find_spec(self, fullname, path, target=None):  # noqa: ANN001
            if fullname not in _TARGETS or fullname in self._busy:
                return None
            self._busy.add(fullname)
            try:
                spec = None
                for finder in list(sys.meta_path):
                    if finder is self:
                        continue
                    try:
                        spec = finder.find_spec(fullname, path, target)
                    except Exception:
                        spec = None
                    if spec is not None:
                        break
                if spec is None or spec.loader is None:
                    return spec
                orig_loader = spec.loader
                patch = _TARGETS[fullname]

                class _WrappedLoader(importlib.abc.Loader):
                    def create_module(self, spec_):  # noqa: ANN001
                        if hasattr(orig_loader, "create_module"):
                            return orig_loader.create_module(spec_)
                        return None

                    def exec_module(self, module):  # noqa: ANN001
                        orig_loader.exec_module(module)
                        try:
                            patch(module)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[P1TRAIN] hook patch failed for {fullname}: {type(exc).__name__}: {exc}", flush=True)

                spec.loader = _WrappedLoader()
                return spec
            finally:
                self._busy.discard(fullname)

    try:
        _PASSIVE_PATH.mkdir(parents=True, exist_ok=True)
        sys.meta_path.insert(0, _P1TrainHookFinder())
    except Exception as _exc:  # noqa: BLE001
        print(f"[P1TRAIN] hook installation failed: {_exc}", flush=True)
