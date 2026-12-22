"""Minimal lossless metadata.yaml parse cache hook for Phase 1 evaluation only.

Injected via PYTHONPATH=artifacts/phase1/eval_queue/hook into the existing
p1eval_select.py --execute process. It patches ONLY the repeated PyYAML load
of metadata.yaml inside instinct_mj.terrains.trimesh.mesh_terrains (called once
per terrain tile during full-scene construction: 815 times). It does not
import or attach any training/benchmark probe or change any algorithm/model/
environment/success rule.

First call parses the metadata twice with the original PyYAML loader and
verifies identical canonical SHA-256; cached hits return a fresh deepcopy
(same semantics as a fresh parse). Verification/hit counts are written to
$P1EVAL_META_CACHE_LOG (first load and atexit). Disable with
P1EVAL_METADATA_CACHE=0.
"""

from __future__ import annotations

import atexit
import copy
import hashlib
import importlib.abc
import json
import os
import sys
import threading
import time
from pathlib import Path

_LOG = os.environ.get("P1EVAL_META_CACHE_LOG")
if _LOG:
    _LOG_PATH = Path(_LOG).resolve()
    _LOCK = threading.RLock()
    _STATE = {
        "log_path": str(_LOG_PATH),
        "pid": os.getpid(),
        "started_ts": time.time(),
        "hits": 0,
        "misses": 0,
        "verification": None,
        "files": [],
    }
    _ATEXIT_STATE = {"registered": False}

    def _write_log() -> None:
        # Non-evaluation processes that only import this module (e.g. an
        # aggregate child) must never overwrite an evaluation's evidence.
        if _STATE["verification"] is None:
            return
        try:
            with _LOCK:
                payload = {
                    "log_path": _STATE["log_path"],
                    "pid": _STATE["pid"],
                    "started_ts": _STATE["started_ts"],
                    "updated_ts": time.time(),
                    "hits": int(_STATE["hits"]),
                    "misses": int(_STATE["misses"]),
                    "total_metadata_loads": int(_STATE["hits"]) + int(_STATE["misses"]),
                    "verification": _STATE["verification"],
                    "files": _STATE["files"][:5],
                }
            _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = _LOG_PATH.with_suffix(_LOG_PATH.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.write("\n")
            os.replace(tmp, _LOG_PATH)
        except Exception:
            pass

    def _patch(mod) -> None:
        if getattr(mod, "_p1eval_meta_cache_patched", False):
            return
        if os.environ.get("P1EVAL_METADATA_CACHE", "1") == "0":
            mod._p1eval_meta_cache_patched = True
            return
        try:
            import yaml as real_yaml

            if getattr(mod.yaml, "_p1eval_is_proxy", False):
                mod._p1eval_meta_cache_patched = True
                return
            cache: dict = {}

            class _YamlCacheProxy:
                _p1eval_is_proxy = True

                def __getattr__(self, name):
                    return getattr(real_yaml, name)

                def safe_load(self, stream):
                    name = getattr(stream, "name", None)
                    if isinstance(name, str) and os.path.basename(name) == "metadata.yaml":
                        path = os.path.abspath(name)
                        st = os.stat(path)
                        key = (path, int(st.st_size), int(st.st_mtime_ns))
                        if key not in cache:
                            stream.seek(0)
                            first = real_yaml.safe_load(stream)
                            raw = Path(path).read_bytes()
                            second = real_yaml.safe_load(raw)
                            canon = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=str)  # noqa: E731
                            h1 = hashlib.sha256(canon(first).encode()).hexdigest()
                            h2 = hashlib.sha256(canon(second).encode()).hexdigest()
                            rec = {
                                "path": path,
                                "size_bytes": len(raw),
                                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                                "canonical_sha256_parse1": h1,
                                "canonical_sha256_parse2": h2,
                                "lossless_verified": bool(h1 == h2),
                                "ts": time.time(),
                            }
                            cache[key] = first
                            with _LOCK:
                                _STATE["misses"] = int(_STATE["misses"]) + 1
                                _STATE["verification"] = rec
                                _STATE["files"].append(path)
                                if not _ATEXIT_STATE["registered"]:
                                    atexit.register(_write_log)
                                    _ATEXIT_STATE["registered"] = True
                            _write_log()
                            print(
                                f"[P1EVAL_META_CACHE] first_load path={path} size={len(raw)} "
                                f"lossless_verified={h1 == h2} canonical_sha256={h1}",
                                flush=True,
                            )
                            if h1 != h2:
                                raise RuntimeError("metadata yaml cache lossless verification failed")
                            return copy.deepcopy(first)
                        with _LOCK:
                            _STATE["hits"] = int(_STATE["hits"]) + 1
                        return copy.deepcopy(cache[key])
                    return real_yaml.safe_load(stream)

            mod.yaml = _YamlCacheProxy()
        except Exception as exc:  # noqa: BLE001
            print(f"[P1EVAL_META_CACHE] patch failed: {type(exc).__name__}: {exc}", flush=True)
        mod._p1eval_meta_cache_patched = True

    class _P1EvalMetaCacheFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._busy = set()

        def find_spec(self, fullname, path, target=None):  # noqa: ANN001
            if fullname != "instinct_mj.terrains.trimesh.mesh_terrains" or fullname in self._busy:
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

                class _WrappedLoader(importlib.abc.Loader):
                    def create_module(self, spec_):  # noqa: ANN001
                        if hasattr(orig_loader, "create_module"):
                            return orig_loader.create_module(spec_)
                        return None

                    def exec_module(self, module):  # noqa: ANN001
                        orig_loader.exec_module(module)
                        try:
                            _patch(module)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[P1EVAL_META_CACHE] hook failed: {type(exc).__name__}: {exc}", flush=True)

                spec.loader = _WrappedLoader()
                return spec
            finally:
                self._busy.discard(fullname)

    try:
        sys.meta_path.insert(0, _P1EvalMetaCacheFinder())
    except Exception as exc:  # noqa: BLE001
        print(f"[P1EVAL_META_CACHE] finder install failed: {exc}", flush=True)
