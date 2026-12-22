"""Package Phase 1 reports and measured evidence without datasets or weights."""
from pathlib import Path
import json
import zipfile
import hashlib

root = Path(__file__).resolve().parents[1]
base = root / "artifacts/phase1"
videos = base / "videos"
records = json.loads((videos / "render_log.json").read_text())
assert len(records) == 10
for row in records:
    assert (root / row["video"]).is_file() and row["from_results"]
    assert row["panels"] == ["Reference", "1000", "15000", "30000"]


def bundle(name, files):
    dest = root / "reports" / name
    paths = sorted(set(p for p in files if p.is_file()))
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        hashes = []
        for path in paths:
            relative = path.relative_to(root).as_posix()
            archive.write(path, relative)
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}")
        archive.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
    temp.replace(dest)
    print(dest, len(paths), dest.stat().st_size)


media = [videos / "commands.sh"] + list(videos.glob("*.mp4")) + list(videos.glob("*.md")) + list(videos.glob("*.json"))
bundle("ACP_Phase1_videos.zip", media)
files = media + [root / "reports/ACP_Phase1.pdf"]
for pattern in ("docs/phase1*.md", "docs/phase0_supplement.md", "scripts/p1*.py",
                "scripts/p1*hook/sitecustomize.py", "scripts/setup_project_env.sh",
                "experiments/phase1/H0*/logs/instinct_rl/*/*/params/*.yaml"):
    files.extend(root.glob(pattern))
for pattern in ("summary/*", "curves/*/*.png", "curves/30000/*.csv", "curves/H0_30000.zip",
                "review/*.md", "provenance/*", "videos/keyframes/*_k*.png",
                "eval/*.json", "eval/*.md", "eval/commands.sh", "train/*.json",
                "train/passive/setup.json", "eval_queue/*meta.json", "eval_queue/queue_state.json",
                "eval_queue/hook/sitecustomize.py", "eval_queue/results/*/*.json",
                "eval_queue/results/*/eval.log", "eval_queue/results/*/*.capture/*.json",
                "eval_queue/supplemental/*/*.md", "eval_queue/supplemental/*/*.json",
                "eval_queue/supplemental/01_fixed_1000/attempt1_archive/run_launch_meta.json"):
    files.extend(base.glob(pattern))
bundle("ACP_Phase1_evidence.zip", files)
