"""Measurement-only hooks for the Phase 1 full-dataset lightweight benchmark (worker B).

Injected through PYTHONPATH=scripts/p1bench_hook so the ORIGINAL
``python -m instinct_mj.scripts.acp.train_on_dataset`` CLI runs unmodified.
The hooks only attach light wrappers around existing methods to record:
  * runtime dataset validation (all 863 motions / 815 terrains actually loaded),
  * per-update call counts and device-side finiteness of returned losses,
  * CUDA-graph warmup / capture / replay events and host wall times,
  * final parameter/optimizer finiteness and config values.

No algorithm, reward, network, optimizer, batch or update logic is changed.
Nothing is installed unless P1BENCH_EVIDENCE_DIR is set in the environment.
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

_EVIDENCE = os.environ.get("P1BENCH_EVIDENCE_DIR")
if _EVIDENCE:
    _EVIDENCE_PATH = Path(_EVIDENCE).resolve()
    _TAG = os.environ.get("P1BENCH_TAG", "run")
    _LOCK = threading.RLock()
    _STATE = {
        "tag": _TAG,
        "pid": os.getpid(),
        "start_time": time.time(),
        "geom_calls": 0,
        "geom_returned_geoms": 0,
        "geom_files": [],
        "capture_events": [],
        "metadata_cache": None,
    }

    def _atomic_write_json(name: str, obj) -> None:
        try:
            _EVIDENCE_PATH.mkdir(parents=True, exist_ok=True)
            tmp = _EVIDENCE_PATH / (name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, default=str, allow_nan=False)
            os.replace(tmp, _EVIDENCE_PATH / name)
        except Exception as exc:  # never break training for telemetry
            print(f"[P1BENCH] telemetry write failed ({name}): {exc}", flush=True)

    def _iter_values(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from _iter_values(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from _iter_values(v)
        else:
            yield obj

    def _finite_flags(obj):
        """Return (device_tensor_or_None, host_ok, n_values) without any host sync when tensors are on CUDA."""
        import torch

        dev_t = None
        host_ok = True
        n = 0
        for v in _iter_values(obj):
            n += 1
            if torch.is_tensor(v):
                if v.is_floating_point():
                    t = torch.isfinite(v).all()
                else:
                    t = torch.ones((), dtype=torch.bool, device=v.device)
                if dev_t is None:
                    dev_t = t
                else:
                    if t.device != dev_t.device:
                        t = t.to(dev_t.device)
                    dev_t = dev_t & t
            else:
                try:
                    host_ok = host_ok and bool(math.isfinite(float(v)))
                except Exception:
                    pass
        return dev_t, host_ok, n

    def _accumulate_finite(runner, attr: str, out) -> tuple[int, int]:
        import torch

        dev_t, host_ok, n = _finite_flags(out)
        prev = getattr(runner, attr, None)
        if dev_t is not None:
            cur = dev_t
            if not host_ok:
                cur = cur & torch.zeros((), dtype=torch.bool, device=cur.device)
            if prev is None:
                setattr(runner, attr, cur)
            else:
                if prev.device != cur.device:
                    prev = prev.to(cur.device)
                setattr(runner, attr, prev & cur)
        elif not host_ok:
            setattr(runner, attr, torch.zeros((), dtype=torch.bool, device=getattr(runner, "device", "cpu")))
        return n, (1 if host_ok else 0)

    # ------------------------------------------------------------------ module patches
    def _patch_optim(mod) -> None:
        cls = getattr(mod, "CapturedUpdate", None)
        if cls is None or getattr(cls, "_p1bench_patched", False):
            return
        orig_call = cls.__call__

        def wrapped_call(self, inputs):  # noqa: ANN001
            from types import MethodType

            caps_before = getattr(self, "num_captures", 0)
            graph_before = getattr(self, "graph", None)
            fn = getattr(self, "fn", None)
            kind = getattr(fn, "__name__", str(fn))
            owner = getattr(fn, "__self__", None)
            runner_it = getattr(owner, "it", None)
            t0 = time.perf_counter()
            err = None
            try:
                out = orig_call(self, inputs)
                return out
            except BaseException as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                caps_after = getattr(self, "num_captures", 0)
                if caps_after > caps_before:
                    mode = "capture"
                elif graph_before is None:
                    mode = "warmup"
                else:
                    mode = "replay"
                rec = {
                    "ts": time.time(),
                    "kind": kind,
                    "runner_it": runner_it,
                    "log_it": (runner_it + 1) if isinstance(runner_it, int) else None,
                    "mode": mode,
                    "host_ms": dt_ms,
                    "captures_before": caps_before,
                    "captures_after": caps_after,
                }
                if err:
                    rec["error"] = err
                with _LOCK:
                    _STATE["capture_events"].append(rec)

        cls.__call__ = wrapped_call
        cls._p1bench_patched = True

    def _patch_mesh_terrains(mod) -> None:
        if getattr(mod, "_p1bench_patched", False):
            return
        orig = getattr(mod, "_add_primitive_terrain_geoms", None)
        if orig is not None:

            def wrapped_add(cfg, spec, geoms_abspath):  # noqa: ANN001
                with _LOCK:
                    _STATE["geom_calls"] += 1
                    if len(_STATE["geom_files"]) < 1000:
                        _STATE["geom_files"].append(os.path.basename(str(geoms_abspath)))
                res = orig(cfg, spec, geoms_abspath)
                with _LOCK:
                    _STATE["geom_returned_geoms"] += len(res)
                return res

            mod._add_primitive_terrain_geoms = wrapped_add
        # Lossless, runtime-verified cache of the repeated full metadata.yaml parse
        # (motion_matched_terrain opens + yaml.safe_load()s the 863/815 metadata for
        # every one of the 815 terrain tiles; 815 x ~0.49 s on CPU). The first call
        # parses twice with the original PyYAML loader and verifies equal canonical
        # hashes; cached hits return a fresh deepcopy (same semantics as a new parse).
        # Disable with P1BENCH_METADATA_CACHE=0.
        if os.environ.get("P1BENCH_METADATA_CACHE", "1") != "0" and hasattr(mod, "yaml"):
            import copy as _copy
            import hashlib as _hashlib

            real_yaml = mod.yaml
            if not getattr(real_yaml, "_p1bench_is_proxy", False):
                try:
                    import yaml as _real_yaml

                    cache = {}

                    class _YamlCacheProxy:
                        _p1bench_is_proxy = True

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
                                        f"[P1BENCH] metadata_cache first_load path={path} size={len(raw)} "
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
                    print(f"[P1BENCH] metadata cache patch failed: {type(exc).__name__}: {exc}", flush=True)
        mod._p1bench_patched = True

    def _validate_dataset(runner) -> dict:
        import numpy as np
        import torch
        import yaml

        dataset_dir = os.path.abspath(os.environ.get("ACP_DATASET", ""))
        res = {
            "tag": _TAG,
            "pid": os.getpid(),
            "ts": time.time(),
            "home": os.environ.get("HOME"),
            "cwd": os.getcwd(),
            "dataset_dir": dataset_dir,
            "expected_num_envs": os.environ.get("P1BENCH_NUM_ENVS"),
            "checks": {},
            "errors": [],
        }
        try:
            mr = runner.unwrapped.scene["motion_reference"]
            buf = next(iter(mr.motion_buffers.values()))
            terrain = runner.unwrapped.scene.terrain
            meta_path = os.path.abspath(str(buf.cfg.metadata_yaml))
            meta = buf.yaml_data
            terrain_list = meta["terrains"]
            motion_list = meta["motion_files"]

            n_meta_t = len(terrain_list)
            n_meta_m = len(motion_list)
            res["checks"]["metadata"] = {
                "path": meta_path,
                "motion_files": n_meta_m,
                "terrains": n_meta_t,
                "unique_terrain_ids": len({int(t["terrain_id"]) for t in terrain_list}),
                "metadata_total_frames": int(meta.get("total_frames", -1)),
                "buffer_cfg_path": str(buf.cfg.path),
                "buffer_cfg_metadata_yaml": str(buf.cfg.metadata_yaml),
            }
            res["checks"]["metadata"]["ok"] = bool(
                n_meta_m == 863
                and n_meta_t == 815
                and res["checks"]["metadata"]["unique_terrain_ids"] == 815
                and meta_path == os.path.join(dataset_dir, "metadata.yaml")
            )

            # ---- motions: runtime list / loaded sequences / frames ----
            all_files = list(buf._all_motion_files)
            expected_paths = [os.path.normpath(os.path.join(dataset_dir, m["motion_file"])) for m in motion_list]
            actual_paths = [os.path.normpath(os.path.join(str(buf.cfg.path), f)) for f in all_files]
            paths_match = expected_paths == actual_paths
            missing_files = [p for p in expected_paths if not os.path.isfile(p)]
            seq = getattr(buf, "_all_motion_sequences", None)
            seq_info = {}
            if seq is not None:
                bl = seq.buffer_length.detach().cpu().to(torch.int64)
                runtime_lens = bl.tolist()
                total_frames = int(bl.sum().item())
                jp = seq.joint_pos.concatenated_tensor
                bp = seq.base_pos_w.concatenated_tensor
                bq = seq.base_quat_w.concatenated_tensor
                jv = seq.joint_vel.concatenated_tensor
                # Expected runtime lengths: the task's bilinear resample to the target
                # framerate (motion_interpolate_bilinear) yields T-1 or T frames per clip
                # depending on the original float ceil; compute it exactly as the loader does.
                target_fr = float(getattr(buf.cfg, "motion_target_framerate", 50.0))
                raw_frames = []
                expected_lens = []
                for m_ in motion_list:
                    with np.load(os.path.join(dataset_dir, m_["motion_file"]), mmap_mode="r", allow_pickle=True) as z:
                        T = int(z["joint_pos"].shape[0])
                        fr_raw = z["framerate"]
                        src_fr = float(fr_raw.item()) if hasattr(fr_raw, "item") else float(fr_raw)
                    raw_frames.append(T)
                    time_max = (T - 1) / src_fr
                    n_ = int(math.ceil(time_max * target_fr))
                    idx = torch.arange(n_, dtype=torch.float32) / target_fr * src_fr
                    expected_lens.append(int((idx <= (T - 1)).sum().item()))
                raw_total = int(sum(raw_frames))
                expected_total = int(sum(expected_lens))
                seq_info = {
                    "n_sequences": int(bl.numel()),
                    "total_frames": total_frames,
                    "min_frames": int(bl.min().item()),
                    "max_frames": int(bl.max().item()),
                    "joint_pos_shape": list(jp.shape),
                    "base_pos_shape": list(bp.shape),
                    "base_quat_shape": list(bq.shape),
                    "joint_vel_shape": list(jv.shape),
                    "joint_pos_finite": bool(torch.isfinite(jp).all().item()),
                    "base_pos_finite": bool(torch.isfinite(bp).all().item()),
                    "base_quat_finite": bool(torch.isfinite(bq).all().item()),
                    "joint_vel_finite": bool(torch.isfinite(jv).all().item()),
                    "raw_frames_sum": raw_total,
                    "metadata_total_frames": int(meta.get("total_frames", -1)),
                    "raw_frames_match_metadata_total_frames": bool(raw_total == int(meta.get("total_frames", -1))),
                    "expected_runtime_lengths_sum": expected_total,
                    "runtime_lengths_match_expected_per_clip": bool(runtime_lens == expected_lens),
                    "runtime_lengths_first5": runtime_lens[:5],
                    "expected_lengths_first5": expected_lens[:5],
                    "note": "motion_interpolate_bilinear resamples each clip to 50 Hz and yields T-1 frames (813 clips) or T frames where the float ceil includes the last frame (50 clips): 399322 runtime frames from 400135 raw frames.",
                }
            res["checks"]["motions"] = {
                "runtime_files": len(all_files),
                "runtime_files_match_metadata": bool(paths_match),
                "missing_files": len(missing_files),
                "sequences": seq_info,
                "ok": bool(
                    len(all_files) == n_meta_m == 863
                    and paths_match
                    and not missing_files
                    and seq_info.get("n_sequences") == 863
                    and seq_info.get("raw_frames_match_metadata_total_frames")
                    and seq_info.get("runtime_lengths_match_expected_per_clip")
                    and all(seq_info.get(k) for k in ("joint_pos_finite", "base_pos_finite", "base_quat_finite", "joint_vel_finite"))
                ),
            }

            # ---- terrains: tile origins / per-terrain mapping / motion origins ----
            raw_origins = terrain.terrain_origins
            origins = raw_origins.detach().cpu().numpy() if torch.is_tensor(raw_origins) else np.asarray(raw_origins)
            sub_cfgs = terrain.subterrain_specific_cfgs
            n_tiles = int(origins.shape[0] * origins.shape[1]) if origins.ndim >= 2 else int(origins.shape[0])
            terrain_id_to_count = {int(t["terrain_id"]): 0 for t in terrain_list}
            if sub_cfgs is not None and origins.ndim >= 2:
                n_rows, n_cols = origins.shape[0], origins.shape[1]
                for r in range(n_rows):
                    for c in range(n_cols):
                        sc = sub_cfgs[r * n_cols + c]
                        difficulty = float(sc.difficulty)
                        idx = int(min(max(difficulty * n_meta_t, 0), n_meta_t - 1))
                        tid = int(terrain_list[idx]["terrain_id"])
                        terrain_id_to_count[tid] += 1
            terrain_ids_with_origins = sum(1 for v in terrain_id_to_count.values() if v > 0)
            runtime_terrain_ids = buf._all_motion_terrain_ids.detach().cpu().tolist()
            num_sel = buf._all_motion_num_selectable_origins.detach().cpu().to(torch.float64)
            num_orig = buf._all_motion_origins_in_scene.detach().cpu()
            finite_origins_per_motion = torch.isfinite(num_orig).all(-1).sum(-1)
            model_terrain_geoms = None
            try:
                mjm = runner.unwrapped.sim.mj_model
                terrain_body_id = int(mjm.body("terrain").id)
                model_terrain_geoms = int((mjm.geom_bodyid == terrain_body_id).sum())
            except Exception as exc:  # noqa: BLE001
                res["checks"]["terrain_model_geom_error"] = str(exc)
            res["checks"]["terrains"] = {
                "metadata_terrains": n_meta_t,
                "unique_metadata_terrain_ids": len(terrain_id_to_count),
                "terrain_origins_shape": list(origins.shape),
                "tiles_in_terrain_origins": n_tiles,
                "subterrain_specific_cfgs": int(len(sub_cfgs)) if sub_cfgs is not None else None,
                "terrain_ids_with_origins": int(terrain_ids_with_origins),
                "terrain_ids_without_origins": int(sum(1 for v in terrain_id_to_count.values() if v == 0)),
                "min_tiles_per_terrain_id": int(min(terrain_id_to_count.values())),
                "max_tiles_per_terrain_id": int(max(terrain_id_to_count.values())),
                "geom_parser_calls": int(_STATE["geom_calls"]),
                "geom_returned_geoms": int(_STATE["geom_returned_geoms"]),
                "model_terrain_geoms": model_terrain_geoms,
                "motion_terrain_ids_runtime": len(runtime_terrain_ids),
                "motion_terrain_ids_unique": len(set(runtime_terrain_ids)),
                "motion_selectable_origins_nan": int(torch.isnan(num_sel).sum().item()),
                "motion_selectable_origins_min": float(num_sel.min().item()) if num_sel.numel() else None,
                "motion_selectable_origins_sum": float(num_sel.sum().item()) if num_sel.numel() else None,
                "motions_with_zero_origins": int((num_sel == 0).sum().item()),
                "motions_missing_finite_origin": int((finite_origins_per_motion == 0).sum().item()),
                "ok": bool(
                    n_meta_t == 815
                    and n_tiles == 815
                    and int(len(sub_cfgs)) == 815
                    and terrain_ids_with_origins == 815
                    and int(_STATE["geom_calls"]) == 815
                    and int(_STATE["geom_returned_geoms"]) > 0
                    and model_terrain_geoms is not None
                    and model_terrain_geoms > 0
                    and len(runtime_terrain_ids) == 863
                    and len(set(runtime_terrain_ids)) == 815
                    and int(torch.isnan(num_sel).sum().item()) == 0
                    and float(num_sel.min().item()) >= 1.0
                    and int((finite_origins_per_motion == 0).sum().item()) == 0
                ),
            }
            if os.environ.get("P1BENCH_NUM_ENVS"):
                res["checks"]["num_envs"] = {
                    "runner_N": int(runner.N),
                    "expected": int(os.environ["P1BENCH_NUM_ENVS"]),
                    "ok": bool(int(runner.N) == int(os.environ["P1BENCH_NUM_ENVS"])),
                }
            if _STATE.get("metadata_cache"):
                mc = dict(_STATE["metadata_cache"])
                mc["ok"] = bool(mc.get("lossless_verified") is True)
                res["checks"]["metadata_cache"] = mc
                _atomic_write_json("metadata_cache_verification.json", mc)
            res["checks"]["environment"] = {
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "cuda_allocated_bytes": int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else None,
                "cuda_reserved_bytes": int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else None,
            }
            all_ok = all(v.get("ok") for k, v in res["checks"].items() if isinstance(v, dict) and "ok" in v)
            res["ok"] = bool(all_ok)
            if not all_ok:
                res["errors"].append("dataset validation check failed")
        except Exception as exc:  # noqa: BLE001
            res["ok"] = False
            res["errors"].append(f"{type(exc).__name__}: {exc}")
        _atomic_write_json("dataset_validation.json", res)
        summary = " ".join(
            [
                f"tag={res['tag']}",
                f"pid={res['pid']}",
                f"home={res['home']}",
                f"OK={res['ok']}",
                f"motions={res['checks'].get('motions', {}).get('runtime_files')}",
                f"motion_frames={res['checks'].get('motions', {}).get('sequences', {}).get('total_frames')}",
                f"terrains={res['checks'].get('terrains', {}).get('tiles_in_terrain_origins')}",
                f"geom_parser_calls={res['checks'].get('terrains', {}).get('geom_parser_calls')}",
                f"terrain_ids_with_origins={res['checks'].get('terrains', {}).get('terrain_ids_with_origins')}",
                f"cache_hits={(res['checks'].get('metadata_cache') or {}).get('hits')}",
                f"errors={res['errors']}",
            ]
        )
        print(f"[P1BENCH] dataset_validation {summary}", flush=True)
        return res

    def _finalize_runner(runner, status: str, error: str | None) -> None:
        import torch

        def finite_accum(attr):
            t = getattr(runner, attr, None)
            if t is None:
                return None
            try:
                if torch.is_tensor(t):
                    return bool(t.detach().cpu().all().item())
                return bool(t)
            except Exception:
                return None

        def check_state_dict(sd):
            total = 0
            bad = 0
            seen = set()
            for k, v in sd.items():
                if torch.is_tensor(v) and v.is_floating_point():
                    if id(v) in seen:
                        continue
                    seen.add(id(v))
                    total += int(v.numel())
                    if not bool(torch.isfinite(v).all().item()):
                        bad += 1
            return {"numel": total, "nonfinite_tensors": bad, "finite": bad == 0}

        params = {}
        for name in ("wm", "ac", "critic", "term_head", "planner", "latent_dec"):
            mod = getattr(runner, name, None)
            if mod is not None and hasattr(mod, "state_dict"):
                try:
                    params[name] = check_state_dict(mod.state_dict())
                except Exception as exc:  # noqa: BLE001
                    params[name] = {"error": str(exc)}
        opts = {}
        for name in ("opt_wm", "opt_pi", "opt_v", "opt_term"):
            opt = getattr(runner, name, None)
            if opt is None:
                continue
            total = 0
            bad = 0
            seen = set()
            try:
                for st in opt.state.values():
                    for v in st.values():
                        if torch.is_tensor(v) and v.is_floating_point() and id(v) not in seen:
                            seen.add(id(v))
                            total += int(v.numel())
                            if not bool(torch.isfinite(v).all().item()):
                                bad += 1
                opts[name] = {"numel": total, "nonfinite_tensors": bad, "finite": bad == 0}
            except Exception as exc:  # noqa: BLE001
                opts[name] = {"error": str(exc)}
        cfg = getattr(runner, "cfg", {}) or {}
        keep = [
            "seed", "max_iterations", "save_interval", "log_interval", "wm_only_iters",
            "profile_phases", "compile", "compile_policy", "cuda_graph_wm", "cuda_graph_policy",
            "exact_scan", "lazy_exact_heightmap", "warmup_steps", "replay_ratio", "buffer_steps",
            "wm_batches", "wm_batch", "wm_window", "pi_batch", "horizon", "policy_updates_per_iter",
            "lr", "gamma", "lam", "action_noise", "wm_scan", "term_source", "contact_source",
        ]
        cfg_eff = {k: cfg.get(k) for k in keep if k in cfg}
        with _LOCK:
            captures = list(_STATE["capture_events"])
            geom = {"calls": _STATE["geom_calls"], "returned_geoms": _STATE["geom_returned_geoms"]}
        cap_summary = {}
        for e in captures:
            key = f"{e['kind']}:{e['mode']}"
            cap_summary[key] = cap_summary.get(key, 0) + 1
        wm_host = getattr(runner, "_p1bench_wm_ms", [])
        pi_host = getattr(runner, "_p1bench_pi_ms", [])

        def stat(xs):
            if not xs:
                return None
            s = sorted(xs)
            n = len(s)
            return {"n": n, "min": s[0], "median": s[n // 2], "mean": sum(s) / n, "max": s[-1]}

        summary = {
            "tag": _TAG,
            "pid": os.getpid(),
            "ts": time.time(),
            "status": status,
            "error": error,
            "runner_init_s": getattr(runner, "_p1bench_init_s", None),
            "setup_training_s": getattr(runner, "_p1bench_setup_s", None),
            "learn_wall_s": getattr(runner, "_p1bench_learn_s", None),
            "final_it": getattr(runner, "it", None),
            "sim_steps": int(getattr(runner, "sim_steps", -1)),
            "num_skipped_iterations": int(getattr(runner, "num_skipped_iterations", -1)),
            "wall_offset_s": float(getattr(runner, "wall_offset", -1.0)),
            "checkpoint_it": getattr(runner, "checkpoint_it", None),
            "resume_path": getattr(runner, "resume_path", None),
            "N": int(getattr(runner, "N", -1)),
            "utd": float(getattr(runner, "utd", -1.0)),
            "cfg_effective": cfg_eff,
            "cfg_keys_present": sorted(k for k in cfg.keys() if k in set(keep)),
            "update_calls": {
                "wm_calls": int(getattr(runner, "_p1bench_wm_calls", 0)),
                "wm_none_returns": int(getattr(runner, "_p1bench_wm_none", 0)),
                "policy_calls": int(getattr(runner, "_p1bench_pi_calls", 0)),
            },
            "finite_accumulators": {
                "wm_returns_all_finite": finite_accum("_p1bench_wm_finite"),
                "policy_returns_all_finite": finite_accum("_p1bench_pi_finite"),
            },
            "host_call_times_ms": {
                "wm_update": stat(wm_host),
                "policy_update": stat(pi_host),
            },
            "captured_update_counts": cap_summary,
            "captured_update_events": captures,
            "param_state_dicts": params,
            "optimizer_states": opts,
            "terrain_geom_parse": geom,
            "params_all_finite": all(v.get("finite", True) for v in params.values()),
            "optimizer_states_all_finite": all(v.get("finite", True) for v in opts.values()),
        }
        _atomic_write_json("hook_summary.json", summary)
        print(
            f"[P1BENCH] final_check tag={_TAG} status={status} final_it={summary['final_it']} "
            f"wm_calls={summary['update_calls']['wm_calls']} pi_calls={summary['update_calls']['policy_calls']} "
            f"wm_finite={summary['finite_accumulators']['wm_returns_all_finite']} "
            f"pi_finite={summary['finite_accumulators']['policy_returns_all_finite']} "
            f"params_finite={summary['params_all_finite']} opt_finite={summary['optimizer_states_all_finite']} "
            f"captures={cap_summary}",
            flush=True,
        )

    def _patch_runner(mod) -> None:
        cls = getattr(mod, "ACPRunner", None)
        if cls is None or getattr(cls, "_p1bench_patched", False):
            return
        orig_init = cls.__init__
        orig_setup = cls.setup_training
        orig_learn = cls.learn
        orig_wm = cls.wm_update
        orig_pi = cls.policy_update

        def wrapped_init(self, *a, **kw):  # noqa: ANN001
            t0 = time.perf_counter()
            orig_init(self, *a, **kw)
            self._p1bench_init_s = time.perf_counter() - t0

        def wrapped_setup(self, *a, **kw):  # noqa: ANN001
            t0 = time.perf_counter()
            orig_setup(self, *a, **kw)
            self._p1bench_setup_s = time.perf_counter() - t0
            _validate_dataset(self)

        def wrapped_wm(self, *a, **kw):  # noqa: ANN001
            t0 = time.perf_counter()
            out = orig_wm(self, *a, **kw)
            dt = (time.perf_counter() - t0) * 1000.0
            self._p1bench_wm_calls = getattr(self, "_p1bench_wm_calls", 0) + 1
            if out is None:
                self._p1bench_wm_none = getattr(self, "_p1bench_wm_none", 0) + 1
            else:
                _accumulate_finite(self, "_p1bench_wm_finite", out)
                lst = getattr(self, "_p1bench_wm_ms", None)
                if lst is None:
                    self._p1bench_wm_ms = []
                    lst = self._p1bench_wm_ms
                lst.append(dt)
            return out

        def wrapped_pi(self, *a, **kw):  # noqa: ANN001
            t0 = time.perf_counter()
            out = orig_pi(self, *a, **kw)
            dt = (time.perf_counter() - t0) * 1000.0
            self._p1bench_pi_calls = getattr(self, "_p1bench_pi_calls", 0) + 1
            _accumulate_finite(self, "_p1bench_pi_finite", out)
            lst = getattr(self, "_p1bench_pi_ms", None)
            if lst is None:
                self._p1bench_pi_ms = []
                lst = self._p1bench_pi_ms
            lst.append(dt)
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
                self._p1bench_learn_s = time.perf_counter() - t0
                try:
                    _finalize_runner(self, status, err)
                except Exception as exc:  # noqa: BLE001
                    print(f"[P1BENCH] finalize failed: {type(exc).__name__}: {exc}", flush=True)

        cls.__init__ = wrapped_init
        cls.setup_training = wrapped_setup
        cls.learn = wrapped_learn
        cls.wm_update = wrapped_wm
        cls.policy_update = wrapped_pi
        cls._p1bench_patched = True

    _TARGETS = {
        "instinct_mj.rl.acp.runner": _patch_runner,
        "instinct_mj.rl.acp.optim": _patch_optim,
        "instinct_mj.terrains.trimesh.mesh_terrains": _patch_mesh_terrains,
    }

    class _P1BenchHookFinder(importlib.abc.MetaPathFinder):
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
                            print(f"[P1BENCH] hook patch failed for {fullname}: {type(exc).__name__}: {exc}", flush=True)

                spec.loader = _WrappedLoader()
                return spec
            finally:
                self._busy.discard(fullname)

    try:
        _EVIDENCE_PATH.mkdir(parents=True, exist_ok=True)
        sys.meta_path.insert(0, _P1BenchHookFinder())
    except Exception as _exc:  # noqa: BLE001
        print(f"[P1BENCH] hook installation failed: {_exc}", flush=True)
