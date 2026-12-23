#!/usr/bin/env python3
"""CPU validation of captured next-onset frames / world target points against dataset contact sidecars."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np, yaml

B_DIR = Path("/root/gpufree-data/ACP/artifacts/phase1_diagnosis/B")
ROOT = Path("/root/gpufree-data/ACP/datasets/raw/unitree_g1_parkour_94201b8e")
MAX_SAMPLE_PER_CLIP = 2000


def main():
    out = {}
    for arm in ("base", "noise0"):
        d = B_DIR / f"arm_{arm}"
        if not (d / "capture.npz").is_file():
            continue
        meta = json.loads((d / "capture_meta.json").read_text())
        z = np.load(d / "capture.npz", allow_pickle=False)
        sel = meta["runner"]["selected_clip_indices"]
        md = yaml.safe_load((ROOT / "metadata.yaml").read_text())
        act = z["active"].astype(bool)
        mid_arr = z["motion_id"].astype(int)
        sf = z["sidecar_frame"].astype(int)
        nof = z["next_onset_frame"].astype(int)
        ex = z["target_exists"].astype(bool)
        tw = z["target_w_pos"]
        origin = z["origin1"]
        checked = 0; bad = 0; errs = []
        for mid in sel:
            p = ROOT / (os.path.splitext(md["motion_files"][mid]["motion_file"])[0] + ".contacts.npz")
            s = np.load(p)
            flag = s["contact_flag"].astype(bool); pos = s["contact_pos_w"]
            Tmax = flag.shape[0]
            prev = np.ones((1, 9), bool)
            onset = flag & ~np.concatenate([prev, flag[:-1]], axis=0)
            ts, es = np.where(act & (mid_arr == mid))
            if len(ts) > MAX_SAMPLE_PER_CLIP:
                idx = np.linspace(0, len(ts) - 1, MAX_SAMPLE_PER_CLIP).astype(int)
                ts, es = ts[idx], es[idx]
            for t, e in zip(ts, es):
                f0 = int(sf[t, e])
                for b in range(9):
                    nfv = int(nof[t, e, b]); ov = bool(ex[t, e, b])
                    if ov != (nfv >= 0):
                        bad += 1; errs.append(["exist_mismatch", mid, int(t), int(e), b, ov, nfv]); continue
                    if not ov:
                        continue
                    js = np.where(onset[f0 + 1 : min(Tmax, f0 + 76), b])[0]
                    exp = f0 + 1 + int(js[0]) if len(js) else -1
                    if exp != nfv:
                        bad += 1; errs.append(["onset_mismatch", mid, int(t), int(e), b, f0, exp, nfv]); continue
                    diff = float(np.abs(tw[t, e, b] - (pos[nfv, b] + origin[t, e])).max())
                    checked += 1
                    if diff > 1e-5:
                        bad += 1; errs.append(["pos_diff", mid, int(t), int(e), b, diff])
        out[arm] = {"checked_exists_link_cells": checked, "bad": bad, "errors_sample": errs[:20],
                    "checked_limit_per_clip": MAX_SAMPLE_PER_CLIP,
                    "rule": "next onset = smallest frame j>sidecar_frame with flag[j] & ~flag[j-1], within 75 frames; world target = sidecar contact_pos_w[j] + origin1"}
    (B_DIR / "evidence" / "target_sidecar_validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: {"checked": v["checked_exists_link_cells"], "bad": v["bad"]} for k, v in out.items()}))


if __name__ == "__main__":
    main()
