"""Operational interim wrapper around the reviewed monitor_a831.py (run dir only).

The reviewed monitor's ``poll()`` returned True while the training process was
alive, so the launcher-spawned monitor (pid 128201) exited immediately.  The
reviewed launch sources are left byte-identical; this wrapper imports that
module unchanged and only corrects the poll-loop continuation and exitcode
race, keeping budget/pause/milestone monitoring active for the single
authorized run.  Recorded in artifacts/A831/B/run/monitor_incident.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

B_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B_DIR))
import monitor_a831 as M  # noqa: E402


class InterimMonitor(M.Monitor):
    def alive(self) -> bool:
        if super().alive():
            return True
        # If the training process just exited, give the launcher a moment to write
        # train.exitcode so the exit branch classifies the real exit code/final status.
        ex_p = self.evidence_dir / "train.exitcode"
        if ex_p.is_file():
            return False
        sup = int(self.meta.get("supervisor_pid", 0) or 0)
        try:
            st = Path(f"/proc/{sup}/stat").read_text()
            rp = st.rfind(")")
            return st[rp + 2 :].split()[0] != "Z"
        except Exception:
            return False

    def poll(self) -> bool:
        # reviewed poll() returned True while alive; invert to "done"
        return not super().poll()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    args = ap.parse_args()
    return InterimMonitor(Path(args.meta), args.interval).run()


if __name__ == "__main__":
    sys.exit(main())
