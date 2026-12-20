#!/bin/bash
set -eo pipefail
cd /root/gpufree-data/ACP
source scripts/setup_project_env.sh
python scripts/check_resume.py
python - <<'PY'
import json
import runpy
from pathlib import Path
from unittest.mock import patch

path = Path("PROJECT_STATE.json")
original = path.read_bytes()
state = json.loads(original)
read = Path.read_text
def simulated(self, *args, **kwargs):
    if self.resolve() == path.resolve():
        return json.dumps(state)
    return read(self, *args, **kwargs)
with patch.object(Path, "read_text", simulated):
    for status in ["PAUSED_USER", "COMPLETED"]:
        state["status"] = status
        print("Simulated state", status, flush=True)
        runpy.run_path("scripts/check_resume.py")
assert original == path.read_bytes()
print("Live checkpoint unchanged")
PY
bash scripts/env_setup.sh
