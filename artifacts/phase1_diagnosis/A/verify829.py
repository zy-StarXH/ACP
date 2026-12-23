"""Validate the first observed deviation across all 8 archived H0 fixed trials."""
import sys
import csv
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent/'C'))
import cpu_traj_829 as c

clip = c.pair_index()[829]
model, hinges, _ = c.build_model(c.DATA / clip["terrain_geoms"])
data = c.mujoco.MjData(model)
ref, fps = c.reference_series(clip, hinges)
assert fps == 50
links = ['pelvis','left_ankle_roll_link','right_ankle_roll_link']
with np.load(c.TRAJ_829) as packed, (out/'fixed829.csv').open('w') as file:
    w = csv.writer(file, lineterminator='\n')
    w.writerow(['ep','steps','first_any','first_pelvis','first_left','first_right','right_dz54','pelvis_xy54','peak_right_rise','right_end_3d','right_end_dz'])
    for ep in range(8):
        pre = f'ep{ep}_'
        q = packed[pre+'qpos'].astype(float)
        q[:, :3] -= packed[pre+'origin']
        frames = packed[pre+'ref_frame_local']
        actual = c.fk_links(model,data,q,hinges)
        target = c.fk_links(model,data,ref[frames],hinges)
        err = np.stack([actual[k]-target[k] for k in links],axis=1)
        dist = np.linalg.norm(err,axis=2)
        meta = c.load_episode_meta(829,ep)
        assert len(q)==meta['steps']+1 and not meta['success']
        assert abs(np.linalg.norm(err[-1,0,:2])-meta['final_xy']) < 0.001
        ankle = actual[links[-1]][:,2]
        w.writerow([ep,len(q)-1,c.first_run((dist>.10).any(1),3),
                    *[c.first_run(v>.10,3) for v in dist.T],
                    *[round(float(v),5) for v in (err[54,2,2],np.linalg.norm(err[54,0,:2]),
                    ankle.max()-ankle[0],dist[-1,2],err[-1,2,2])]])
