"""Deterministic worker for the A831 counter-on/off RNG parity check."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]


def sha_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import a831_lock as H
    import instinct_mj.rl.acp.buffer as acp_buffer
    import instinct_mj.rl.acp.runner as runner
    import instinct_mj.tasks.acp.mdp.reset_bins as rb
    import instinct_mj.motion_reference.motion_files.amass_motion as amass
    import instinct_mj.motion_reference.motion_files.terrain_motion as terrain
    import instinct_mj.terrains.trimesh.mesh_terrains as mt

    spec = importlib.util.spec_from_file_location("d_lock_oracle", ROOT / "artifacts/A831/D/lock_oracle.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    lengths = D.runtime_lengths()
    new = lambda cls, ls, c: cls(D.make_buffer(ls, c), D.N, "cpu", D.G_MAX, **D.KW)  # noqa: E731
    locked = new(rb.ReturnBins, lengths, 831)

    # global-RNG reset sampling sequence
    torch.manual_seed(777)
    frames = []
    for _ in range(5):
        locked.set_start_phase(torch.arange(D.N))
        frames.append(torch.floor(locked.motion_buffer.motion_buffer_start_time_s * 50).long())
    fr = torch.cat(frames)
    state_after_starts = torch.get_rng_state()

    # buffers drive using built-in generator + global RNG (patched ReturnBins)
    hist = D.drive(locked, 831, 25)
    locked.update_probabilities()
    state_after_drive = torch.get_rng_state()

    # Amass motion selection wrapper global RNG
    class FakeAmass:
        def __init__(self):
            self._motion_weights = torch.zeros(863)
            self._motion_weights[831] = 1.0
            self._assigned_env_motion_selection = torch.full((64,), -1, dtype=torch.long)
            self.buffer_device = torch.device("cpu")

    fa = FakeAmass()
    torch.manual_seed(555)
    amass.AmassMotion._sample_assigned_env_motion_selection(fa, torch.arange(64))
    next_rand = torch.rand(8)
    state_after_sample = torch.get_rng_state()

    out = {
        "counters_enabled": H.COUNTERS_ENABLED,
        "frames_hash": sha_tensor(fr),
        "frames_first_last": [int(fr[0]), int(fr[-1])],
        "hist_hash": sha_tensor(hist),
        "hist_last": [float(x) for x in hist[-1].tolist()],
        "weights_hash": sha_tensor(locked.motion_buffer._motion_weights),
        "selection_hash": sha_tensor(fa._assigned_env_motion_selection),
        "next_rand_hash": sha_tensor(next_rand),
        "rng_state_after_starts": hashlib.sha256(state_after_starts.numpy().tobytes()).hexdigest(),
        "rng_state_after_drive": hashlib.sha256(state_after_drive.numpy().tobytes()).hexdigest(),
        "rng_state_after_sample": hashlib.sha256(state_after_sample.numpy().tobytes()).hexdigest(),
        "patched": sorted(H.STATE["patched"]),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
