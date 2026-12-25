"""Reconcile raw robust counts and compare equal observed time intervals."""
import csv
import gzip
import json
from pathlib import Path
from statistics import median

out = Path(__file__).resolve().parent
root = out.parent
nodes = root / 'C/analysis/nodes'
all_rows = []
for folder in sorted(nodes.glob('*_*')):
    with (folder / 'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    raw = json.loads((root / 'B/eval' / folder.name / 'robust_eval.json').read_text())
    assert len(rows) == 8 and raw['mode'] == 'robust'
    for key in ('success', 'strict_success', 'survive'):
        assert sum(int(row[key]) for row in rows) == raw['overall'][key] * 8
    with gzip.open(folder / 'frames.csv.gz', 'rt') as stream:
        frames = list(csv.DictReader(stream))
    for row in rows:
        episode = [f for f in frames if f['episode'] == row['episode']]
        assert [int(f['frame']) for f in episode] == list(range(int(row['term_frame']) + 1))
        window = episode[27:41]
        assert len(window) == 14
        for side in ('left', 'right'):
            impulse = sum(float(f[f'impulse_{side}_ns']) for f in window)
            row[f'support_{side}_ns_27_40'] = round(impulse, 4)
        row['both_air_41'] = int(all(float(episode[41]['meas_flag_'+s]) == 0 for s in ('left','right')))
        if int(row['stable_box_landing']):
            start = int(row['stable_box_landing_frame'])
            contact = episode[start:start+5]
            assert len(contact) == 5
            row['both_contact_points_frames'] = sum(all(float(f[k]) > 0.5 for k in
                ('left_on_box','right_on_box','cp_found_left','cp_found_right')) for f in contact)
        else:
            row['both_contact_points_frames'] = ''
    all_rows.extend(rows)
assert len(all_rows) == 40
with (out/'episodes.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(all_rows)
for node in sorted({r['node'] for r in all_rows}):
    group = [r for r in all_rows if r['node'] == node]
    def total(key):
        return sum(int(r[key]) for r in group)
    def middle(key):
        return median(float(r[key]) for r in group if r[key] != 'NONE')
    print(node, total('double_support_force_27_39'), middle('pelvis_rise_f45_minus_f32_m'),
          total('double_air_force_41_45'),total('window_41_45_observed'),total('both_air_41'),
          total('stable_box_landing'),[r['both_contact_points_frames'] for r in group],
          median(r['support_left_ns_27_40']+r['support_right_ns_27_40'] for r in group),
          middle('right_knee_target_f32'),middle('right_knee_meas_f32'))

with (nodes.parent/'common_frames.csv').open() as stream:
    limits = {int(row['episode']): int(row['last_frame']) for row in csv.DictReader(stream)}
with (out/'common_metrics.csv').open('w') as stream:
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(['node','episodes_with_45','rise_cm_median','double_air','frames','support_impulse_ns_median'])
    for node in sorted({r['node'] for r in all_rows}):
        group = [r for r in all_rows if r['node'] == node]
        rises = [100*float(r['pelvis_rise_f45_minus_f32_m']) for r in group if limits[int(r['episode'])]>=45]
        with gzip.open(nodes/node/'frames.csv.gz', 'rt') as frames:
            block = [f for f in csv.DictReader(frames) if 41<=int(f['frame'])<=min(45,limits[int(f['episode'])])]
        air = sum(all(float(f['meas_flag_'+side])==0 for side in ('left','right')) for f in block)
        writer.writerow([node,len(rises),round(median(rises),3),air,len(block),
                         round(median(r['support_left_ns_27_40']+r['support_right_ns_27_40'] for r in group),2)])
