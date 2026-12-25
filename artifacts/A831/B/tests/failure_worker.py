"""Fault-injection workers for the A831 hook stop conditions (must exit non-zero)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]


def other_clip_sample():
    import instinct_mj.motion_reference.motion_files.amass_motion as amass

    class FakeAmass:
        def __init__(self):
            self._motion_weights = torch.zeros(863)
            self._motion_weights[0] = 1.0  # wrong clip -> must fatal
            self._assigned_env_motion_selection = torch.full((4,), -1, dtype=torch.long)
            self.buffer_device = torch.device("cpu")

    fa = FakeAmass()
    amass.AmassMotion._sample_assigned_env_motion_selection(fa, torch.arange(4))


def writeback_bad():
    import a831_lock as H
    import instinct_mj.tasks.acp.mdp.reset_bins as rb

    spec = importlib.util.spec_from_file_location("d_lock_oracle", ROOT / "artifacts/A831/D/lock_oracle.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    lengths = D.runtime_lengths()
    bins = rb.ReturnBins(D.make_buffer(lengths, 831), D.N, "cpu", D.G_MAX, **D.KW)
    bins.bin_p[0] = 0.001  # non-zero mass outside the four 831 bins -> must fatal at writeback
    bins.update_probabilities()


def nonfinite_collect():
    import a831_lock as H

    T, N = 1, 2
    data = {
        "s": torch.ones(T, N, 2),
        "s1": torch.ones(T, N, 2),
        "a": torch.ones(T, N, 1),
        "r": torch.ones(T, N),
        "f": torch.zeros(T, N, dtype=torch.long),
        "f1": torch.ones(T, N, dtype=torch.long),
        "ep_step": torch.zeros(T, N, dtype=torch.long),
        "done": torch.zeros(T, N, dtype=torch.bool),
    }
    data["s"][0, 0, 0] = float("nan")
    buf = types.SimpleNamespace(data=data, T=T, N=N, size=1, ptr=0)
    buf._row = lambda age: age % buf.T
    motion = types.SimpleNamespace(
        clip_id=torch.full((217,), 831, dtype=torch.long),
        clip_start=torch.zeros(863, dtype=torch.long),
    )
    H._collect_rows_update(types.SimpleNamespace(device=torch.device("cpu"), buffer=buf, motion=motion), 1)


def other_clip_collect():
    import a831_lock as H

    T, N = 1, 2
    data = {
        "s": torch.ones(T, N, 2),
        "s1": torch.ones(T, N, 2),
        "a": torch.ones(T, N, 1),
        "r": torch.ones(T, N),
        "f": torch.zeros(T, N, dtype=torch.long),
        "f1": torch.ones(T, N, dtype=torch.long),
        "ep_step": torch.zeros(T, N, dtype=torch.long),
        "done": torch.zeros(T, N, dtype=torch.bool),
    }
    buf = types.SimpleNamespace(data=data, T=T, N=N, size=1, ptr=0)
    buf._row = lambda age: age % buf.T
    clip = torch.full((217,), 831, dtype=torch.long)
    clip[0] = 7
    motion = types.SimpleNamespace(clip_id=clip, clip_start=torch.zeros(863, dtype=torch.long))
    H._collect_rows_update(types.SimpleNamespace(device=torch.device("cpu"), buffer=buf, motion=motion), 1)


def wm_bad_clip():
    import a831_lock as H

    T, N = 16, 2
    data = {
        "f": torch.zeros(T, N, dtype=torch.long),
        "f1": torch.ones(T, N, dtype=torch.long),
        "done": torch.zeros(T, N, dtype=torch.bool),
    }
    clip = torch.full((217,), 831, dtype=torch.long)
    clip[0] = 9
    buf = types.SimpleNamespace(data=data, T=T, N=N, clip_table=clip)
    buf._row = lambda age: age % buf.T
    out = {
        "age0": torch.zeros(N, dtype=torch.long),
        "env": torch.arange(N, dtype=torch.long),
        "mask": torch.ones(N, 8),
    }
    H._record_wm_windows(buf, out, 8, clip_start=torch.zeros(863, dtype=torch.long))


def legal_origins_bad():
    import a831_lock as H
    import instinct_mj.motion_reference.motion_files.terrain_motion as terrain

    T = terrain.TerrainMotion
    fake_t = T.__new__(T)
    fake_t.buffer_device = torch.device("cpu")
    fake_t.output_device = torch.device("cpu")
    fake_t._assigned_env_motion_selection = torch.tensor([1, 2, 3], dtype=torch.long)  # non-831 outside legal measure
    fake_t._all_motion_num_selectable_origins = torch.ones(863)
    fake_t._all_motion_origins_in_scene = torch.zeros(863, 49, 3)
    fake_t._assigned_env_origins = torch.zeros(3, 3)
    H.STATE["in_legal_measure"] = False
    T._sample_assigned_env_origins(fake_t, torch.arange(3))


def wm_skip_streak():
    import a831_lock as H
    import instinct_mj.rl.acp.runner as runner

    class FakeWmRunner:
        def __init__(self):
            self.it = 0  # unchanged while skipping, as in upstream learn()
            self.cfg = {"wm_batch": 2048, "wm_window": 8}
            self.buffer = types.SimpleNamespace(sample_complete_windows=lambda *a, **k: None)
            self.wm = torch.nn.Linear(1, 1)

        def _report_no_complete_window(self):
            pass

    f = FakeWmRunner()
    for _ in range(50):
        runner.ACPRunner.wm_update(f)


def missing_target():
    import a831_lock as H

    H._patch_reset_bins(types.SimpleNamespace())


def main():
    mode = sys.argv[1]
    {"other_clip_sample": other_clip_sample, "writeback_bad": writeback_bad, "nonfinite_collect": nonfinite_collect,
     "other_clip_collect": other_clip_collect, "wm_bad_clip": wm_bad_clip, "legal_origins_bad": legal_origins_bad,
     "wm_skip_streak": wm_skip_streak, "missing_target": missing_target}[mode]()
    print(f"FAILURE_NOT_TRIGGERED {mode}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
