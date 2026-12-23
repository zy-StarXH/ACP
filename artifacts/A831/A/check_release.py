"""CPU-only consistency check for the A831 first launch. Never starts training."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
a = Path(__file__).resolve().parent
b = a.parent / "B"
evidence = json.loads((b / "evidence/cpu_preflight.json").read_text())
files = evidence["provenance"]["hook_files"]
changed = [name for name, sha in files.items()
           if hashlib.sha256((b / name).read_bytes()).hexdigest() != sha]
checks = evidence["checks"]
required = {"hook_selftest", "rng_parity_counters_on_off", "fault_injection",
            "monitor_selftest", "launcher_dry_run_refusals", "no_upstream_h0_changes",
            "budget_stop_selftest"}
failed = required - {key for key, value in checks.items() if value["ok"]}
if changed or failed or not evidence["ok"]:
    sys.exit(f"Preflight not current: changed={changed}, missing or failed={sorted(failed)}")
h0 = json.loads((a / "preflight.json").read_text())
args = h0["launch"].copy()
args[args.index("--agent.max-iterations") + 1] = "3000"
plan = json.loads(subprocess.check_output([sys.executable, str(b / "a831_launch.py")],
                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), text=True))
if not plan["ready"] or plan["plan"]["command"] != args:
    sys.exit("Dry run or CLI mismatch")
if (root / plan["plan"]["experiment_dir"]).exists():
    sys.exit("Experiment directory exists, check prior launch")
print(json.dumps(dict(verified=sorted(files), passed=sorted(checks), dry_run=plan,
                      baseline_sha=hashlib.sha256((b / "evidence/cpu_preflight.json").read_bytes()).hexdigest()), indent=2))
