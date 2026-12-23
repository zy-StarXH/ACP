"""A831 isolated hook entry point (worker B).

Injected into the ORIGINAL ``instinct_mj.scripts.acp.train_on_dataset`` CLI via
``PYTHONPATH=artifacts/A831/B/hook``.  Active only in the main training process
(``sys.orig_argv`` starts with ``-m instinct_mj.scripts.acp.train_on_dataset``)
or in an explicit CPU test process (``A831_FORCE_HOOK=1``), and only when
``A831_PASSIVE_DIR`` is set; helper subprocesses (e.g. glfw's version probe)
inherit PYTHONPATH but are left untouched.

Any hook installation or patch failure is fatal: it writes an alert and exits
with a non-zero code immediately, before any environment step or collection.
"""

from __future__ import annotations

import os
import sys
import time
import json
from pathlib import Path


def _is_target_process() -> bool:
    argv = list(getattr(sys, "orig_argv", []) or [])
    if os.environ.get("A831_FORCE_HOOK", "0") == "1" and "-c" not in argv:
        return True
    for i, tok in enumerate(argv[:-1]):
        if tok == "-m" and argv[i + 1] == "instinct_mj.scripts.acp.train_on_dataset":
            return True
    return False


_PASSIVE = os.environ.get("A831_PASSIVE_DIR")
if _PASSIVE and _is_target_process():
    try:
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import a831_lock as _hook  # noqa: E402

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
            _tmp = _p / "ALERT.json.tmp"
            with open(_tmp, "w", encoding="utf-8") as _f:
                json.dump(_rec, _f, indent=2)
            os.replace(_tmp, _p / "ALERT.json")
            with open(_p / "alerts.jsonl", "a", encoding="utf-8") as _f:
                _f.write(json.dumps(_rec) + "\n")
        except Exception:
            pass
        print(f"[A831] FATAL sitecustomize_install_failed: {type(_exc).__name__}: {_exc}", flush=True)
        os._exit(101)
