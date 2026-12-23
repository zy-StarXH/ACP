"""Check actual pre-action target slots, shared random draws and final scores on CPU."""
import csv
import json
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
b = out.parent / "B"
rows = []
arms = []
for name in ("base", "noise0"):
    arm = b / f"arm_{name}"
    meta = json.loads((arm / "capture_meta.json").read_text())
    assert not meta["errors"]
    links = meta["contact"]["contact_links"]
    assert links[4] == "right_ankle_roll_link"
    term = next(t for t in meta["observations"]["layout"] if t["term"] == "contact_targets")
    with np.load(arm / "capture.npz") as z:
        active = z["active"].astype(bool)
        ids = z["init_motion_id"]
        obs = z["obs_policy"][:, :, term["start"]:term["stop"]].reshape(*active.shape, 9, 3)
        raw = z["raw_contact_targets"].reshape(obs.shape)
        present = np.any(obs != 0, axis=-1)
        assert np.array_equal(present[active], np.any(raw != 0, axis=-1)[active])
        assert np.max(np.abs((obs-raw)[active])) <= 0.10001
        delta = z["ref_link_pos"] - z["meas_link_pos"]
        arms.append((active, z["a_eps"], z["reset_event_envs"], ids))
        for env, mid in enumerate(ids):
            t = np.flatnonzero(active[:, env])
            assert np.array_equal(t, np.arange(len(t)))
            flag = present[t, env, 4]
            rows.append(dict(arm=name, motion=int(mid), env=env, steps=len(t),
                             right_seen=int(flag.sum()), right_at_start=int(flag[0]),
                             right_last20=int(flag[-20:].sum()),
                             end_right_z_gap_m=float(delta[t[-1], env, 4, 2])))
        for mid in (829,831):
            sel = [r for r in rows if r["arm"]==name and r["motion"]==mid]
            print(name, mid, len(sel), {k:sum(x[k] for x in sel) for k in ("right_seen","steps","right_at_start","right_last20")}, "end z",np.round([r["end_right_z_gap_m"] for r in sel],3))
a, c = arms
assert np.array_equal(a[3], c[3])
n = min(len(a[0]), len(c[0]))
common = a[0][:n] & c[0][:n]
for field in [1,2]:
    mismatch = a[field][:n] != c[field][:n]
    if mismatch.ndim == 3:
        mismatch = mismatch.any(-1)
    print(field, "first difference", np.argwhere(mismatch & common)[0])
with (out/"actor_targets.csv").open("w") as f:
    writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
