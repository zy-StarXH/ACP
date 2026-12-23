"""Describe the final uninterrupted deviation of the triggering body. No scoring changes."""
from pathlib import Path
import numpy as np
import csv

out = Path(__file__).resolve().parent
b = out.parent / "B"
rows = []
pairs = list(csv.DictReader((b/"paired_episodes.csv").open()))
for arm in ("base","noise0"):
    with np.load(b/f"arm_{arm}/capture.npz") as d:
        def states(key):
            return np.concatenate([d["init_"+key][None], d[key]])
        err = states("ref_link_pos") - states("meas_link_pos")
        active = d["active"]
        assert np.max(np.abs((err[1:,:,2]+d["pelvis_err"])[active])) < 1e-5
        for mid, frame in [(67,216),(208,275),(829,52),(831,45)]:
            idx=np.flatnonzero(d["init_motion_id"]==mid)
            assert len(idx)==8 and active[frame-1,idx].all()
            print(arm,mid,frame,"median vertical gaps (pelvis/L/R)",np.median(err[frame,idx,2:5,2],axis=0).round(3))
        for e,p in enumerate(pairs):
            assert int(p["env_id"])==e
            n=int(p[arm+"_steps"])
            assert n==active[:,e].sum()
            reason=p[arm+"_causes"]
            v=err[:n+1,e]
            foot=np.linalg.norm(v[:,3:5],axis=2)
            body=int(foot[-1].argmax())+3
            if "base_pos_too_far" in reason:
                body=2
            metric=np.abs(v[:,2,2]) if body==2 else foot[:,body-3]
            cross=np.flatnonzero(metric<=0.1)
            start=0 if not cross.size else int(cross[-1])+1
            success=p[arm+"_success"]=="True"
            rows.append(dict(arm=arm,motion=p["motion_id"],env=e,episode=p["episode_in_clip"],reason=reason,
                 body="" if success else {2:"pelvis_z",3:"left",4:"right"}[body],end=n,
                 last_run_start="" if success or start>n else start,
                 frames_over="" if success else n+1-start,
                 **{f"{part}_{axis}":round(float(val),5) for i,part in enumerate(["pelvis","left","right"],2)
                 for axis,val in [("xy_m",np.linalg.norm(v[-1,i,:2])),("ref_minus_actual_z_m",v[-1,i,2])]}))
with (out/"terminal_run.csv").open("w") as f:
    writer=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
from collections import Counter
for key in sorted(set((r["motion"],r["arm"]) for r in rows)):
    subset=[r for r in rows if (r["motion"],r["arm"])==key]
    print(*key,Counter(r["reason"] for r in subset),Counter(r["body"] for r in subset),[r["last_run_start"] for r in subset],np.round([np.median([r[k] for r in subset]) for k in list(rows[0])[-6:]],3))
