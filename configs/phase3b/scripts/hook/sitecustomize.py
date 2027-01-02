"""Phase 3B isolated hook entry point (depth modality, I-R auxiliary head support).

Isolated derivative of ``artifacts/phase2b/scripts/hook/sitecustomize.py``.  Injected into
the ORIGINAL ``instinct_mj.scripts.acp.train_on_dataset`` CLI via
``PYTHONPATH=artifacts/phase3b/scripts/hook``.  Active only in the main training
process (``sys.orig_argv`` contains ``-m instinct_mj.scripts.acp.train_on_dataset``)
or in an explicit CPU test process (``P1B_FORCE_HOOK=1``), and only when
``P1B_PASSIVE_DIR`` is set.  The expected auxiliary-head weight is pinned through
``P3B_EXPECTED_AUX_HEIGHT_WEIGHT`` (1.0 for ``D'42`` / ``D'43``, 0.0 for matched T1
control checks).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def _is_target_process() -> bool:
    argv = list(getattr(sys, "orig_argv", []) or [])
    if os.environ.get("P1B_FORCE_HOOK", "0") == "1" and "-c" not in argv:
        return True
    for i, tok in enumerate(argv[:-1]):
        if tok == "-m" and argv[i + 1] == "instinct_mj.scripts.acp.train_on_dataset":
            return True
    return False


_PASSIVE = os.environ.get("P1B_PASSIVE_DIR")
if _PASSIVE and _is_target_process():
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)
        _modality = os.environ.get("P3B_MODALITY", os.environ.get("P2B_MODALITY", "depth")).strip().lower()
        if _modality != "depth":
            raise RuntimeError(f"Phase 3B supports only the depth modality, got {_modality!r}")
        import phase3b_depth_hook as _hook  # noqa: E402
        _hook.install()
    except SystemExit:
        raise
    except BaseException as _exc:  # noqa: BLE001
        try:
            _p = Path(_PASSIVE).resolve()
            _p.mkdir(parents=True, exist_ok=True)
            _rec = {
                "ts": time.time(),
                "pid": os.getpid(),
                "code": "sitecustomize_install_failed",
                "message": f"{type(_exc).__name__}: {_exc}",
            }
            _tmp = _p / f"ALERT.json.tmp{os.getpid()}"
            with open(_tmp, "w", encoding="utf-8") as _f:
                json.dump(_rec, _f, indent=2)
            os.replace(_tmp, _p / "ALERT.json")
            with open(_p / "alerts.jsonl", "a", encoding="utf-8") as _f:
                _f.write(json.dumps(_rec) + "\n")
        except Exception:  # noqa: BLE001
            pass
        print(f"[P3B] FATAL sitecustomize_install_failed: {type(_exc).__name__}: {_exc}", flush=True)
        os._exit(101)
