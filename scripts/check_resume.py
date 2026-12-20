"""Read-only preflight. Never start, install or fetch anything."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
os.chdir(root)
s = json.loads(Path("PROJECT_STATE.json").read_text())
if root != Path(s["project_root"]) or Path(os.environ["PROJECT_ROOT"]) != root:
    raise SystemExit("Project root mismatch")
if subprocess.check_output(["findmnt", "-no", "TARGET", "-T", "."], text=True).strip() != str(root.parent):
    raise SystemExit("Data mount mismatch")
for name in s["evidence_files"]:
    if not Path(name).is_file() or not Path(name).stat().st_size:
        raise SystemExit(f"Missing evidence: {name}")
print(s["status"], s["updated_at"], s["completed_tasks"], flush=True)
print("Next:", s["next_action"], flush=True)
if "E06" in s["completed_tasks"]:
    items = json.loads(Path("artifacts/phase0/dataset/download_manifest.json").read_text())["files"]
    base = root / "datasets/raw/unitree_g1_parkour_94201b8e"
    if len({r["path"] for r in items}) != 3426:
        raise SystemExit("Manifest count mismatch")
    for r in items:
        f = (base / r["path"]).resolve()
        if (not f.is_relative_to(base) or f.stat().st_size != r["bytes"]
                or hashlib.sha256(f.read_bytes()).hexdigest() != r["sha256"]):
            raise SystemExit(f"Invalid local file: {f}")
    print("Local manifest matches", len(items), "files. Skip download.", flush=True)
prefix = Path(s["conda_prefix"])
if "E02" in s["completed_tasks"]:
    if Path(os.environ["CONDA_PREFIX"]) != prefix:
        raise SystemExit("Activate ACP prefix first")
    subprocess.run([str(prefix / "bin/python"), "-m", "pip", "check"], check=True)
    print("Reuse existing environment")
else:
    print("Environment unverified; inspect B.log and processes before any installation")
if s["status"] in ("PAUSING", "PAUSED_QUOTA", "PAUSED_USER", "COMPLETED", "BLOCKED", "FAILED"):
    print("STOP. No automatic restart.")
else:
    print("Check Orca run and worker liveness before dispatch:", s["run_id"])
