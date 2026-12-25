"""Bundle local A831 evidence with the report's relative paths."""
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

report = Path('docs/experiment_A831.md')
files = {report}
for link in re.findall(r'\]\(([^)]+)\)', report.read_text()):
    files.add((report.parent / link).resolve().relative_to(Path.cwd()))
base = Path('artifacts/A831')
tracked = subprocess.check_output(['git','ls-files',str(base)],text=True).splitlines()
files.update(Path(f) for f in tracked if '/selftest/' not in f and '/cpu_check/' not in f)
for node in (base/'B/eval').glob('*_*'):
    if node.is_dir() and (node/'robust_eval.json').exists():
        files.update(node / name for name in ['capture.npz','capture_meta.json','launch.json','patch/patch_proof.json'])
for path in Path('experiments/phase1/A831_S1_HeightMap_Seed42').rglob('params/*.yaml'):
    files.add(path)
dest = base/'ACP_A831.zip'
with ZipFile(dest.with_suffix('.tmp'), 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
    for path in sorted(files):
        assert path.is_file() and not path.is_symlink(), path
        archive.write(path)
with ZipFile(dest.with_suffix('.tmp')) as archive:
    assert archive.testzip() is None
    print(len(archive.namelist()),'files verified')
dest.with_suffix('.tmp').replace(dest)
for path in [dest, report, base/'A/episodes.csv', base/'C/analysis/keyframes/ep0_f045.png',base/'C/analysis/curves/ep0_pelvis_knee_contact.png']:
    link = Path('/mnt/data') / path.name
    if not link.exists():
        link.symlink_to(path.resolve())
    assert link.resolve() == path.resolve()
