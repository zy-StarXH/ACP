"""Coordinator only. Pass a JSON object with changed fields."""
import json, os, sys, tempfile
from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parents[1]
os.chdir(root)
path = Path("PROJECT_STATE.json")
s = json.loads(path.read_text()) if path.exists() else dict(
    project="ACP-MBRL-Depth", phase="Phase0", project_root=str(root),
    conda_prefix=str(root/".conda/acp"), run_id="run_50383b8131ee",
    git_commits={"baseline":"e658c47","InstinctMJ":"a79a54086d8f070cd6441607136dd8a237894f19"},
    completed_tasks=["E01"], running_tasks=[], pending_tasks=["E%02d"%i for i in range(2,13)],
    failed_tasks=[], workers=[], pause_reason=None, quota_exhausted_agent=None, resume_from=None,
    evidence_files=["artifacts/phase0/environment/server.log"], active_processes=[])
s.update(json.loads(sys.argv[1]))
s["updated_at"] = datetime.now().astimezone().isoformat()
assert s["status"] in "INITIALIZING RUNNING PAUSING PAUSED_QUOTA PAUSED_USER BLOCKED REVIEWING COMPLETED FAILED".split()
assert all(Path(p).is_file() for p in s["evidence_files"])
def write(dest, data):
    with tempfile.NamedTemporaryFile("w",dir=root,delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,dest)
write(path,json.dumps(s,ensure_ascii=False,indent=2)+"\n")
with open("logs/checkpoints.jsonl","a") as log:
    print(json.dumps(s,ensure_ascii=False),file=log)
write("PROGRESS.md","# "+s["phase"]+"\n\n"+"\n\n".join(k+"　"+str(s[v]) for k,v in [
    ("最近检查点","updated_at"),("状态","status"),("已完成","completed_tasks"),("进行中","running_tasks"),
    ("待完成","pending_tasks"),("问题","failed_tasks"),("暂停原因","pause_reason"),("下一步","next_action")])+"\n")
