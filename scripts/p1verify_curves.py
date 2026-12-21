"""CPU-only coordinator check and packaging of the worker's milestone results."""
import csv
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(__file__).resolve().parents[1]
n = int(sys.argv[1])
base = root / 'artifacts/phase1'
d = base / 'curves' / str(n)
manifest = json.loads((d / 'manifest.json').read_text())
events = EventAccumulator(str(root / manifest['events']['event_dirs'][0]),
                          size_guidance={'scalars': 0}).Reload()


def rows(name):
    with (d / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


tb = rows('tb_scalars.csv')
assert [int(row['step']) for row in tb] == list(range(10, n+1, 10))
tags = ['wm/loss', 'wm/err_8step', 'wm/contact_bce', 'policy/loss', 'critic/value_loss',
        'imagination/reward', 'sim/episode_length', 'sim/terminated_fraction',
        'perf/it_per_s', 'perf/max_mem_gb']
for key, tag in zip(list(tb[0])[1:], tags, strict=True):
    original = {v.step:v.value for v in events.Scalars(tag) if v.step <= n}
    assert original == {int(r['step']):float(r[key]) for r in tb if r[key]}, tag
    print(tag, len(original), original[n])
monitor = [json.loads(line) for line in (base/'train/monitor.jsonl').read_text().splitlines()]
samples = [x['real_sim_reward'].get('reward_stats') for x in monitor]
snapshot = base / 'train' / f'reward_{n}.json'
if snapshot.exists():
    samples.append(json.loads(snapshot.read_text()))
by_step = {s['log_it']:s for s in samples if s and s['log_it'] <= n}
reward = rows('real_reward.csv')
assert [int(r['log_it']) for r in reward] == sorted(by_step)
for row in reward:
    measured = by_step[int(row['log_it'])]
    assert float(row['reward_mean_per_env_step']) == measured['reward_mean_per_env_step']
    assert float(row['window_reward_mean_per_env_step']) == measured['window_since_last_flush']['reward_mean_per_env_step']
    assert int(row['env_steps_count']) == measured['env_steps_count']
print('reward', len(reward), max(by_step))
for r in rows('monitor_snapshots.csv'):
    sample = next(x for x in monitor if x['ts_iso'] == r['ts_iso'])
    for k in ['gpu_mem_used_mib','gpu_util_pct']:
        assert float(r[k]) == sample[k]
images = list(d.glob('*.png'))
assert len(images) == 5
for f in images:
    with Image.open(f) as im:
        im.verify()
archive = d.parent / f'H0_{n}.zip'
if not archive.exists():
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            z.write(f, f.name)
with zipfile.ZipFile(archive) as z:
    assert not z.testzip()
    assert all(z.read(f.name) == f.read_bytes() for f in d.iterdir())
print(archive)
