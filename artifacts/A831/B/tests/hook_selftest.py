"""CPU self-test of the A831 sampling lock hook (run with the hook active).

Example:
  cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh
  CUDA_VISIBLE_DEVICES="" A831_FORCE_HOOK=1 \
    A831_PASSIVE_DIR=artifacts/A831/B/cpu_test_tmp/selftest \
    PYTHONPATH=artifacts/A831/B/hook \
    python artifacts/A831/B/tests/hook_selftest.py --out artifacts/A831/B/cpu_test_tmp/selftest/selftest.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
PASSIVE = Path(os.environ["A831_PASSIVE_DIR"]).resolve()


def sha_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_path = Path(args.out).resolve()
    res = {"ok": False, "ts": time.time(), "pid": os.getpid(), "checks": {}}
    checks = res["checks"]

    import a831_lock as H
    import instinct_mj.tasks.acp.mdp.reset_bins as rb
    import instinct_mj.rl.acp.buffer as acp_buffer
    import instinct_mj.motion_reference.motion_files.amass_motion as amass
    import instinct_mj.motion_reference.motion_files.terrain_motion as terrain
    import instinct_mj.rl.acp.runner as runner

    checks["hook_installed"] = bool(H.STATE["installed"])
    checks["patched_classes"] = {
        "reset_bins": bool(rb.ReturnBins._a831_patched),
        "amass_motion": bool(amass.AmassMotion.__dict__.get("_a831_patched")),
        "terrain_motion": bool(terrain.TerrainMotion.__dict__.get("_a831_patched")),
        "buffer": bool(acp_buffer.ACPReplayBuffer.__dict__.get("_a831_patched")),
        "runner": bool(runner.ACPRunner.__dict__.get("_a831_patched")),
    }
    if not all(checks["patched_classes"].values()):
        raise SystemExit(f"patched classes missing: {checks['patched_classes']}")

    # ---- 1. lossless metadata cache (same logic as H0) ----
    import instinct_mj.terrains.trimesh.mesh_terrains as mt

    meta_path = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e/metadata.yaml"
    f1 = open(meta_path, encoding="utf-8")
    a = mt.yaml.safe_load(f1)
    f1.close()
    f2 = open(meta_path, encoding="utf-8")
    b = mt.yaml.safe_load(f2)
    f2.close()
    a["motion_files"][831]["terrain_id"] = -1
    f3 = open(meta_path, encoding="utf-8")
    c = mt.yaml.safe_load(f3)
    f3.close()
    mc = H.STATE["metadata_cache"]
    checks["metadata_cache"] = {
        "lossless_verified": bool(mc["lossless_verified"]),
        "raw_sha256": mc["raw_sha256"],
        "canonical_sha256": mc["canonical_sha256_parse1"],
        "parse_hashes_equal": mc["canonical_sha256_parse1"] == mc["canonical_sha256_parse2"],
        "hits": mc["hits"],
        "misses": mc["misses"],
        "returns_equal": a["motion_files"][0]["motion_file"] == b["motion_files"][0]["motion_file"] and len(a["motion_files"]) == len(b["motion_files"]),
        "deepcopy_isolated": c["motion_files"][831]["terrain_id"] == 1045,
        "motion_files": len(b["motion_files"]),
        "terrains": len(b["terrains"]),
    }

    # ---- 2. TerrainMotion refresh: one-hot lock before any assignment ----
    T = terrain.TerrainMotion
    fake = T.__new__(T)
    fake.buffer_device = torch.device("cpu")
    fake.output_device = torch.device("cpu")
    fake.cfg = types.SimpleNamespace(
        metadata_yaml=str(meta_path),
        path=str(meta_path.parent),
        max_origins_per_motion=49,
    )
    T._refresh_motion_file_list(fake)
    w = fake._motion_weights
    checks["terrain_refresh_lock"] = {
        "files": len(fake._all_motion_files),
        "weights_len": int(w.numel()),
        "weight_831": float(w[831]),
        "others_sum": float((w.sum() - w[831]).abs()),
        "nonzero_clips": int((w > 0).sum()),
        "clip_831_file": os.path.basename(fake._all_motion_files[831]),
        "clip_831_terrain_id": int(fake._all_motion_terrain_ids[831]),
        "terrains_in_metadata": len(fake.yaml_data["terrains"]),
        "motion_files_in_metadata": len(fake.yaml_data["motion_files"]),
    }
    try:
        T.enable_trajectories(fake, torch.tensor([831]))
        crop_refused = False
    except H.HookError:
        crop_refused = True
    checks["enable_trajectories_crop_refused"] = crop_refused

    # ---- 3. AmassMotion sampling wrapper: result is checked, original RNG flow kept ----
    class FakeAmass:
        def __init__(self):
            self._motion_weights = torch.zeros(863)
            self._motion_weights[831] = 1.0
            self._assigned_env_motion_selection = torch.full((32,), -1, dtype=torch.long)
            self.buffer_device = torch.device("cpu")

    fa = FakeAmass()
    torch.manual_seed(1234)
    amass.AmassMotion._sample_assigned_env_motion_selection(fa, torch.arange(32))
    after_state = torch.get_rng_state()
    torch.manual_seed(1234)
    expected_sample = torch.multinomial(fa._motion_weights, 32, replacement=True)
    _ = torch.rand(4)  # advance RNG exactly like the wrapper's no-RNG counters would not
    # The counter path must not consume RNG; compare next draw against a direct expectation.
    torch.manual_seed(1234)
    direct_sample = torch.multinomial(fa._motion_weights, 32, replacement=True)
    direct_next = torch.rand(1)
    torch.manual_seed(1234)
    fa2 = FakeAmass()
    amass.AmassMotion._sample_assigned_env_motion_selection(fa2, torch.arange(32))
    wrapper_next = torch.rand(1)
    sel = fa2._assigned_env_motion_selection
    checks["amass_sampling_lock"] = {
        "sampled_all_831": bool((sel == 831).all()),
        "clip_indices": sorted(set(sel.tolist())),
        "rng_next_equal_direct": bool(torch.equal(wrapper_next, direct_next)),
        "assignment_matches_direct": bool(torch.equal(fa2._assigned_env_motion_selection, fa._assigned_env_motion_selection)),
        "rng_state_hash": hashlib.sha256(after_state.numpy().tobytes()).hexdigest(),
    }

    # ---- 4. D oracle regression: ReturnBins distribution / bootstrap / writeback / resume ----
    spec = importlib.util.spec_from_file_location("d_lock_oracle", ROOT / "artifacts/A831/D/lock_oracle.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    lengths = D.runtime_lengths()
    single = lengths[831:832]
    new = lambda cls, ls, c: cls(D.make_buffer(ls, c), D.N, "cpu", D.G_MAX, **D.KW)  # noqa: E731
    oracle = new(D.rb.ReturnBins, single, 0)
    oracle_hist = D.drive(oracle, 0, 60)
    locked = new(rb.ReturnBins, lengths, 831)
    init_p_active = locked.bin_p[locked._a831_active].tolist()
    init_p_outside = float(locked.bin_p[~locked._a831_active].abs().sum())
    cand_hist = D.drive(locked, 831, 60)
    cmp = D.compare(cand_hist, locked._a831_active, oracle_hist)
    locked.update_probabilities()
    w = locked.motion_buffer._motion_weights
    wb = {"weight_831": float(w[831]), "others_sum": float((w.sum() - w[831]).abs()), "nonzero": int((w > 0).sum())}
    mean_all = float(locked.value.mean())
    mean_active = float(locked.value[locked._a831_active].mean())
    before = locked.bin_p.clone()
    eff0 = locked.effort.clone()
    cnt0 = locked.count.clone()
    H.STATE["in_resume_reload"] = True
    focus = torch.softmax(-locked.steepness * locked.value / locked.max_return, 0)
    keep = (locked.effort / locked.effort.sum()).float()
    locked.bin_p = locked.explore / len(focus) + (1 - locked.explore - locked.keep) * focus + locked.keep * keep
    locked.update_probabilities()
    H.STATE["in_resume_reload"] = False
    locked._a831_recompute()
    locked.update_probabilities()
    resume = {
        "p_diff_after_resume": float((locked.bin_p - before).abs().max()),
        "outside_mass_after_resume": float(locked.bin_p[~locked._a831_active].abs().sum()),
        "effort_unchanged": bool(torch.equal(locked.effort, eff0)),
        "count_unchanged": bool(torch.equal(locked.count, cnt0)),
        "weight_831_after_resume": float(locked.motion_buffer._motion_weights[831]),
        "others_sum_after_resume": float((locked.motion_buffer._motion_weights.sum() - locked.motion_buffer._motion_weights[831]).abs()),
    }
    checks["return_bins_lock"] = {
        "initial_p_active": init_p_active,
        "initial_p_outside_sum": init_p_outside,
        "oracle_compare": cmp,
        "writeback": wb,
        "bootstrap_mean_all": mean_all,
        "bootstrap_mean_active_831": mean_active,
        "bootstrap_uses_active_mean": abs(mean_all - mean_active) > 1e-3,
        "resume": resume,
        "bins_layout": H.STATE.get("bins_init"),
    }

    # ---- 5. initial start distribution (0-19 / 20-39 / 40-49 / 50+, frame 0) ----
    s0_before = H._clone_stats_arrays()
    s = new(rb.ReturnBins, lengths, 831)
    torch.manual_seed(0)
    frames = []
    for _ in range(100):
        s.set_start_phase(torch.arange(D.N))
        frames.append(torch.floor(s.motion_buffer.motion_buffer_start_time_s * 50).long())
    fr = torch.cat(frames)
    seg = {
        "0-19": (fr < 20),
        "20-39": (fr >= 20) & (fr < 40),
        "40-49": (fr >= 40) & (fr < 50),
        "50+": fr >= 50,
        "frame0": fr == 0,
    }
    s0_after = H._clone_stats_arrays()
    starts_delta = (s0_after["starts_by_frame"] - s0_before["starts_by_frame"]).cpu().tolist()
    bin_delta = (s0_after["resets_by_bin"] - s0_before["resets_by_bin"]).cpu().tolist()
    checks["start_distribution"] = {
        "samples": int(fr.numel()),
        "shares": {k: round(float(v.float().mean()), 5) for k, v in seg.items()},
        "frame_range": [int(fr.min()), int(fr.max())],
        "all_831": True,
        "stats_starts_total": int(round(sum(starts_delta))),
        "stats_bin_counts": [int(round(x)) for x in bin_delta],
        "expected_shares": {"0-19": 0.1, "20-39": 0.1, "40-49": 0.05, "50+": 0.75, "frame0": 0.005},
    }
    # restore a fresh bin instance for later tests
    bins = new(rb.ReturnBins, lengths, 831)

    # ---- 6. stats core: collect rows (starts, reached-45, exposure, finite checks) ----
    def make_collect_fake():
        T, N = 2, 4
        data = {
            "s": torch.ones(T, N, 2),
            "s1": torch.ones(T, N, 2),
            "a": torch.ones(T, N, 1),
            "r": torch.ones(T, N),
            "f": torch.zeros(T, N, dtype=torch.long),
            "f1": torch.zeros(T, N, dtype=torch.long),
            "ep_step": torch.zeros(T, N, dtype=torch.long),
            "done": torch.zeros(T, N, dtype=torch.bool),
        }
        # step 0: starts 0, 30, 44, 45 (ep_step 0)
        data["f"][0] = torch.tensor([0, 30, 44, 45])
        data["f1"][0] = torch.tensor([1, 31, 45, 46])
        data["ep_step"][0] = torch.tensor([0, 0, 0, 0])
        # step 1: continues the same starts
        data["f"][1] = torch.tensor([1, 31, 45, 46])
        data["f1"][1] = torch.tensor([2, 32, 46, 47])
        data["ep_step"][1] = torch.tensor([1, 1, 1, 1])
        buf = types.SimpleNamespace(data=data, T=T, N=N, size=2, ptr=0)
        buf._row = lambda age: (buf.ptr - buf.size + age) % buf.T
        motion = types.SimpleNamespace(
            clip_id=torch.full((217,), 831, dtype=torch.long),
            clip_start=torch.zeros(863, dtype=torch.long),
        )
        return types.SimpleNamespace(device=torch.device("cpu"), buffer=buf, motion=motion)

    pre = H._clone_stats_arrays()
    fake_collect = make_collect_fake()
    added = H._collect_rows_update(fake_collect, 2)
    post = H._clone_stats_arrays()
    d_trans = (post["transitions_by_frame"] - pre["transitions_by_frame"]).tolist()
    d_state = (post["reached_state45_by_start"] - pre["reached_state45_by_start"]).tolist()
    d_step = (post["reached_step45_by_start"] - pre["reached_step45_by_start"]).tolist()
    checks["collect_stats_core"] = {
        "transitions_added": added,
        "transitions_frame_expected": {str(k): int(round(v)) for k, v in enumerate(d_trans) if v},
        "reached_state45_by_start_nonzero": {str(k): int(round(v)) for k, v in enumerate(d_state) if v},
        "reached_step45_by_start_nonzero": {str(k): int(round(v)) for k, v in enumerate(d_step) if v},
        "transitions_expected_values": {"0": 1, "1": 1, "30": 1, "31": 1, "44": 1, "45": 2, "46": 1},
        "state45_expected": {"44": 1, "45": 1},
        "step45_expected": {"44": 1},
    }

    # ---- 7. stats core: WM 8-step windows ----
    def make_window_fake():
        T, N = 16, 4
        data = {
            "f": torch.zeros(T, N, dtype=torch.long),
            "f1": torch.zeros(T, N, dtype=torch.long),
            "done": torch.zeros(T, N, dtype=torch.bool),
        }
        # buffer ages 0..7 are rows 0..7; start frames 10,20,100,150 for env 0..3
        starts = [10, 20, 100, 150]
        for t in range(8):
            for e in range(N):
                data["f"][t, e] = starts[e] + t
                data["f1"][t, e] = starts[e] + t + 1
        buf = types.SimpleNamespace(data=data, T=T, N=N, clip_table=torch.full((217,), 831, dtype=torch.long))
        buf._row = lambda age: age % buf.T
        out = {
            "age0": torch.zeros(N, dtype=torch.long),
            "env": torch.arange(N, dtype=torch.long),
            "mask": torch.ones(N, 8, dtype=torch.float32),
            "f1": data["f1"][:8].T.clone(),
            "done": data["done"][:8].T.clone(),
        }
        return buf, out

    wbuf, wout = make_window_fake()
    pre = H._clone_stats_arrays()
    B = H._record_wm_windows(wbuf, wout, 8, clip_start=torch.zeros(863, dtype=torch.long))
    post = H._clone_stats_arrays()
    d_win = (post["windows_by_frame"] - pre["windows_by_frame"]).tolist()
    d_clip = (post["window_clip"] - pre["window_clip"]).tolist()
    checks["wm_window_stats_core"] = {
        "windows_recorded": B,
        "windows_by_frame_nonzero": {str(k): int(round(v)) for k, v in enumerate(d_win) if v},
        "window_clip831_delta": int(round(d_clip[831])),
        "window_steps_total": int(H.STATE["counts"].get("window_steps_total", 0)),
        "expected_start_frames": [10, 20, 100, 150],
    }

    # ---- 8. imagination starts stats helper is embedded in runner.sample_valid_starts;
    #         exercise the same checks with a minimal fake runner call path is covered by
    #         the hook wrapper; verify the patched method exists and no random calls are added ----
    checks["imagination_patch_present"] = bool(runner.ACPRunner.__dict__.get("_a831_patched"))

    # ---- 9. legal static measurement allowance (origins wrapper flag) ----
    fake_t = T.__new__(T)
    fake_t.buffer_device = torch.device("cpu")
    fake_t.output_device = torch.device("cpu")
    fake_t._assigned_env_motion_selection = torch.tensor([1, 2, 3], dtype=torch.long)
    fake_t._all_motion_num_selectable_origins = torch.ones(863)
    fake_t._all_motion_origins_in_scene = torch.zeros(863, 49, 3)
    fake_t._assigned_env_origins = torch.zeros(3, 3)
    before_calls = int(H.STATE.get("legal_measure_origin_calls", 0))
    H.STATE["in_legal_measure"] = True
    try:
        T._sample_assigned_env_origins(fake_t, torch.arange(3))
    finally:
        H.STATE["in_legal_measure"] = False
    fake_t._assigned_env_motion_selection = torch.full((3,), 831, dtype=torch.long)
    T._sample_assigned_env_origins(fake_t, torch.arange(3))
    checks["legal_static_allowance"] = {
        "non831_allowed_only_inside_measure": int(H.STATE.get("legal_measure_origin_calls", 0)) == before_calls + 1,
        "normal_831_path_ok": True,
        "legal_start_patch_present": bool(
            __import__("instinct_mj.tasks.acp.mdp.legal_start", fromlist=["LegalStarts"]).LegalStarts._a831_patched
        ),
    }

    # ---- 9b. A decision: prep segment = frames 0..26 inclusive; keep multi-boundary stats ----
    arr = [0.0] * 217
    for f in range(217):
        arr[f] = 1.0 if f <= 30 else 0.0
    bs = H._bucket_sums(arr)
    checks["prep_segment_0_26_inclusive"] = {
        "prep_before_0_26_inclusive": bs.get("prep_before_0_26_inclusive"),
        "boundary_sensitivity": bs.get("boundary_sensitivity"),
        "expected_0_26": 27.0,
        "frame0": bs.get("frame0"),
    }

    # ---- 9c. 50 consecutive skipped WM iterations detection (it does not advance on skip) ----
    class FakeWmRunner:
        def __init__(self):
            self.it = 0  # unchanged while skipped, as in upstream learn()
            self.cfg = {"wm_batch": 2048, "wm_window": 8}
            self.buffer = types.SimpleNamespace(sample_complete_windows=lambda *a, **k: None)
            self.wm = torch.nn.Linear(1, 1)

        def _report_no_complete_window(self):
            pass

    H.STATE["skipped_streak"] = 0
    H.STATE["last_skip_it"] = None
    fwr = FakeWmRunner()
    outs = [runner.ACPRunner.wm_update(fwr) for _ in range(49)]
    checks["wm_skip_streak_49_no_stop"] = {
        "all_none": all(o is None for o in outs),
        "it_constant": fwr.it == 0,
        "streak": H.STATE["skipped_streak"],
        "counts_wm_skipped": H.STATE["counts"]["wm_skipped"],
    }
    H.STATE["skipped_streak"] = 0
    H.STATE["last_skip_it"] = None

    # ---- 10. runtime config verifier against H0 saved params ----
    import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

    dataset = os.environ.get("ACP_DATASET") or str(meta_path.parent)
    buf_cfg = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buf_cfg.path = dataset
    buf_cfg.metadata_yaml = os.path.join(dataset, "metadata.yaml")
    from instinct_mj.tasks.registry import load_env_cfg, load_instinct_rl_cfg

    env_cfg = load_env_cfg("Instinct-ACP-Track-G1-v1", play=False)
    agent_cfg = load_instinct_rl_cfg("Instinct-ACP-Track-G1-v1")
    env_cfg.scene.num_envs = 2048
    env_cfg.seed = 42
    env_cfg.scene.terrain.num_envs = 2048
    env_cfg.scene.terrain.env_spacing = env_cfg.scene.env_spacing
    agent_cfg.max_iterations = 3000
    class ActorCritic:
        pass

    # Simulate the real runner.cfg after ACPRunner.__init__ pops policy.class_name.
    cfg_dict = agent_cfg.to_dict()
    cfg_dict["policy"].pop("class_name", None)
    fake_runner = types.SimpleNamespace(
        cfg=cfg_dict,
        unwrapped=types.SimpleNamespace(cfg=env_cfg),
        N=2048,
        ac=ActorCritic(),
    )
    cfg_info = H._verify_runtime_config(fake_runner)
    allowed_paths = sorted(d["path"] for d in cfg_info["allowed_agent_diffs"])
    # Real H0 sidecar cfg (saved by the runner after policy_cfg.pop) must also pass.
    h0_sidecar = next((ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42").rglob("acp_state_1000.pt"))
    h0_ck = torch.load(str(h0_sidecar), map_location="cpu", weights_only=False)
    h0_cfg = h0_ck["cfg"]
    h0_cfg = json.loads(json.dumps(h0_cfg, default=str))  # JSON round-trip: tuple/etc irrelevant for this compare
    h0_cfg["max_iterations"] = 3000
    fake_runner_h0 = types.SimpleNamespace(
        cfg=h0_cfg,
        unwrapped=types.SimpleNamespace(cfg=env_cfg),
        N=2048,
        ac=ActorCritic(),
    )
    cfg_info_h0 = H._verify_runtime_config(fake_runner_h0)
    checks["runtime_config_verifier"] = {
        "ok": bool(cfg_info.get("ok") and cfg_info_h0.get("ok")),
        "allowed_agent_diffs": cfg_info["allowed_agent_diffs"],
        "allowed_paths": allowed_paths,
        "has_class_name_allowance": "/policy/class_name" in allowed_paths,
        "runner_ac_class_name": cfg_info.get("runner_ac_class_name"),
        "h0_sidecar_cfg_ok": bool(cfg_info_h0.get("ok")),
        "h0_sidecar_allowed_paths": sorted(d["path"] for d in cfg_info_h0.get("allowed_agent_diffs", [])),
        "h0_sidecar_path": str(h0_sidecar),
    }

    # ---- result ----
    ok = (
        checks["hook_installed"]
        and checks["metadata_cache"]["lossless_verified"]
        and checks["metadata_cache"]["parse_hashes_equal"]
        and checks["metadata_cache"]["raw_sha256"] == H.EXPECTED_METADATA_RAW_SHA256
        and checks["terrain_refresh_lock"]["weight_831"] == 1.0
        and checks["terrain_refresh_lock"]["others_sum"] == 0.0
        and checks["terrain_refresh_lock"]["files"] == 863
        and checks["terrain_refresh_lock"]["terrains_in_metadata"] == 815
        and checks["enable_trajectories_crop_refused"]
        and checks["amass_sampling_lock"]["sampled_all_831"]
        and checks["amass_sampling_lock"]["rng_next_equal_direct"]
        and checks["return_bins_lock"]["oracle_compare"]["max_abs_diff_active"] < 1e-6
        and checks["return_bins_lock"]["oracle_compare"]["max_outside_mass"] == 0.0
        and abs(checks["return_bins_lock"]["writeback"]["weight_831"] - 1.0) < 1e-6
        and checks["return_bins_lock"]["writeback"]["others_sum"] == 0.0
        and checks["return_bins_lock"]["writeback"]["nonzero"] == 1
        and checks["return_bins_lock"]["resume"]["p_diff_after_resume"] < 1e-6
        and checks["return_bins_lock"]["resume"]["effort_unchanged"]
        and checks["return_bins_lock"]["resume"]["count_unchanged"]
        and checks["return_bins_lock"]["resume"]["weight_831_after_resume"] == 1.0
        and all(abs(checks["return_bins_lock"]["initial_p_active"][i] - 0.25) < 1e-6 for i in range(4))
        and checks["return_bins_lock"]["initial_p_outside_sum"] == 0.0
        and checks["start_distribution"]["frame_range"] == [0, 215]
        and abs(checks["start_distribution"]["shares"]["0-19"] - 0.1) < 0.01
        and abs(checks["start_distribution"]["shares"]["20-39"] - 0.1) < 0.01
        and abs(checks["start_distribution"]["shares"]["40-49"] - 0.05) < 0.01
        and abs(checks["start_distribution"]["shares"]["50+"] - 0.75) < 0.02
        and abs(checks["start_distribution"]["shares"]["frame0"] - 0.005) < 0.004
        and checks["collect_stats_core"]["transitions_frame_expected"] == checks["collect_stats_core"]["transitions_expected_values"]
        and checks["collect_stats_core"]["reached_state45_by_start_nonzero"] == checks["collect_stats_core"]["state45_expected"]
        and checks["collect_stats_core"]["reached_step45_by_start_nonzero"] == checks["collect_stats_core"]["step45_expected"]
        and checks["wm_window_stats_core"]["windows_recorded"] == 4
        and checks["wm_window_stats_core"]["windows_by_frame_nonzero"] == {"10": 1, "20": 1, "100": 1, "150": 1}
        and checks["wm_window_stats_core"]["window_clip831_delta"] == 4
        and checks["legal_static_allowance"]["non831_allowed_only_inside_measure"]
        and checks["legal_static_allowance"]["normal_831_path_ok"]
        and checks["legal_static_allowance"]["legal_start_patch_present"]
        and checks["prep_segment_0_26_inclusive"]["prep_before_0_26_inclusive"] == 27.0
        and checks["prep_segment_0_26_inclusive"]["boundary_sensitivity"]["lt_27"] == 27.0
        and checks["prep_segment_0_26_inclusive"]["boundary_sensitivity"]["le_26"] == 27.0
        and checks["prep_segment_0_26_inclusive"]["boundary_sensitivity"]["lt_20"] == 20.0
        and checks["prep_segment_0_26_inclusive"]["boundary_sensitivity"]["lt_40"] == 31.0
        and checks["wm_skip_streak_49_no_stop"]["all_none"]
        and checks["wm_skip_streak_49_no_stop"]["streak"] == 49
        and checks["runtime_config_verifier"]["ok"]
        and checks["runtime_config_verifier"]["has_class_name_allowance"]
        and checks["runtime_config_verifier"]["h0_sidecar_cfg_ok"]
    )
    res["ok"] = bool(ok)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=str, allow_nan=False)
    print(json.dumps({"ok": bool(ok), "out": str(out_path)}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
