#!/usr/bin/env python3
"""Append a run's GPU wall time (process wall clock) to B/budget.json and enforce the cap."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
BUDGET = B_DIR / "budget.json"
HARD_CAP_S = 10500.0
GLOBAL_DIAG_CAP_S = 10800.0


def load():
    if BUDGET.is_file():
        return json.loads(BUDGET.read_text())
    return {"role": "B", "hard_cap_s": HARD_CAP_S, "global_diag_cap_s": GLOBAL_DIAG_CAP_S, "runs": [], "total_gpu_s": 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", default=None, help="run_meta.json path")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    b = load()
    if args.add:
        meta = json.loads(Path(args.add).read_text())
        run_id = f"{meta.get('arm')}:{meta.get('pid')}"
        if not any(r.get("run_id") == run_id for r in b["runs"]):
            gs = float(meta.get("gpu_s_accounted", meta.get("wall_s", 0.0)))
            b["runs"].append({
                "run_id": run_id, "arm": meta.get("arm"), "pid": meta.get("pid"),
                "start_iso": meta.get("start_iso"), "end_iso": meta.get("end_iso"),
                "start_epoch": meta.get("start_epoch"), "end_epoch": meta.get("end_epoch"),
                "wall_s": meta.get("wall_s"), "gpu_s_accounted": gs,
                "status": meta.get("status"), "run_meta": str(Path(args.add).resolve()),
            })
            b["total_gpu_s"] = sum(float(r["gpu_s_accounted"]) for r in b["runs"])
        b["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        b["remaining_s"] = HARD_CAP_S - b["total_gpu_s"]
        b["within_cap"] = b["total_gpu_s"] <= HARD_CAP_S
        BUDGET.write_text(json.dumps(b, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps({"total_gpu_s": b["total_gpu_s"], "remaining_s": b["remaining_s"], "within_cap": b["within_cap"]}))
    else:
        print(json.dumps(b, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
