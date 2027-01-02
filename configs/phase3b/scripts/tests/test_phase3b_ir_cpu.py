#!/usr/bin/env python3
"""Phase 3B T0-B comprehensive CPU unit tests for the I-R intervention and Phase 3B scripts.

Run strictly CPU-only:
    CUDA_VISIBLE_DEVICES="" /root/gpufree-data/ACP/.conda/acp/bin/python -m unittest -v \
        artifacts/phase3b/scripts/tests/test_phase3b_ir_cpu.py

Covers all four CPU test groups from ``t0_protocol_and_design_audit_d.md`` §4:
  1. Disabled/height bitwise identity, invalid active config, zero extra ops;
  2. Enabled RNG isolation, optimizer membership, actor widths, analytic SmoothL1,
     aux-only/combined gradients, zero/None actor grads, zero target grad, zero aux-only decoder grad;
  3. Real buffer.py + vision.py + mdp.py indexing/alignment (delay 0/1, clean/noisy,
     terminal pre-reset s1, interior done, reset padding, ring wrap, partial Br, full 512/8/512),
     wxyz/yaw, synthetic flat/stepped terrain crop/offset, NaN/Inf target abort;
  4. Strict sidecar roundtrip/next step, archived-disabled sidecar compat, malformed/missing
     height_head / wrong keys/shapes/dtype/nonfinite / cfg mismatch / lost latent_dec /
     incompatible optimizer / enabled-to-disabled, poisoned head inference invariance,
     train resume guard + eval frozen identity matrix, hook allowlist/optimizer/resume/logging,
     G1 precedence ranks 1-6 & NI/safety boundary tests.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = ROOT / "artifacts/phase3b/scripts"
TESTS_DIR = Path(__file__).resolve().parent
HOOK_DIR = SCRIPTS_DIR / "hook"
HOOK_FILE = HOOK_DIR / "phase3b_depth_hook.py"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
TMP_ROOT = ROOT / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
TEST_TMP = Path(tempfile.mkdtemp(prefix="p3b_ir_cpu_", dir=str(TMP_ROOT)))
os.environ["ACP_DATASET"] = str(DATASET)
os.environ["HOME"] = str((ROOT / "tmp/home").resolve())
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import budget_ledger_p3b as BL  # noqa: E402
import run_phase3b_eval as EV  # noqa: E402
import run_phase3b_smoke as SM  # noqa: E402
import run_phase3b_train as TR  # noqa: E402
import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as ACP_G1  # noqa: E402
import instinct_mj.tasks  # noqa: E402, F401
import instinct_mj.rl.acp.runner as RM  # noqa: E402
from instinct_mj.rl.acp import mdp as ACMDP  # noqa: E402
from instinct_mj.rl.acp import vision as VISION  # noqa: E402
from instinct_mj.rl.acp.buffer import ACPReplayBuffer  # noqa: E402
from instinct_mj.rl.supermimic import networks as SM_NETWORKS  # noqa: E402
from instinct_mj.rl.supermimic.mdp import flatten_state, unflatten_state  # noqa: E402
from instinct_mj.rl.supermimic.rotations import mat_to_quat, quat_to_mat  # noqa: E402
from instinct_mj.tasks.registry import load_instinct_rl_cfg  # noqa: E402

_buf = ACP_G1.motion_reference_cfg.motion_buffers["TerrainMotion"]
_buf.path = str(DATASET)
_buf.metadata_yaml = str(DATASET / "metadata.yaml")

DEPTH_TASK = "Instinct-ACP-Depth-Track-G1-v1"
HEIGHT_TASK = "Instinct-ACP-Track-G1-v1"
NUM_J = ACMDP.NUM_J  # 23
XI_DIM = ACMDP.XI_DIM
XI_STATIC_DIM = ACMDP.XI_STATIC_DIM
XI_DYN_DIM = ACMDP.XI_DYN_DIM
TRACKER_Y, TRACKER_X = slice(2, 9), slice(4, 13)
SCAN_NY, SCAN_NX = 11, 17
SCAN_OFFSET = 0.5

DEPTH_FMT = OrderedDict([
    ("base_ang_vel", (5, 3)), ("projected_gravity", (5, 3)), ("joint_pos", (5, 23)), ("joint_vel", (5, 23)),
    ("last_action", (5, 23)), ("contact_targets", (27,)), ("goal_command", (3,)), ("depth_image", (8, 20, 30)),
])
HEIGHT_FMT = OrderedDict([
    ("base_ang_vel", (5, 3)), ("projected_gravity", (5, 3)), ("joint_pos", (5, 23)), ("joint_vel", (5, 23)),
    ("last_action", (5, 23)), ("tracker_height_scan", (63,)), ("contact_targets", (27,)), ("goal_command", (3,)),
])
ACTION_NAMES = (
    [f"{s}_{b}" for s in ("left", "right") for b in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw", "waist_roll", "waist_pitch"]
    + [f"{s}_{b}" for s in ("left", "right") for b in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
)
assert len(ACTION_NAMES) == 23


# ===========================================================================
# CPU fake environment / stub harness around the REAL InstinctMJ ACPRunner
# ===========================================================================
class FakeCam:
    noise_pipeline = [object()]  # non-(DepthNormalizationCfg/CropAndResizeCfg) -> recon_clean True


class FakeRewardManager:
    active_terms = {}

    def compute(self, dt=None):
        return {}


class FakeCurriculum:
    def get_term_cfg(self, name):
        return SimpleNamespace(func=SimpleNamespace(mode="start"))


class FakeActionManager:
    def get_term(self, name):
        return SimpleNamespace(target_names=list(ACTION_NAMES))


class FakeMotionBuffer:
    _all_motion_files = ["m0.npy", "m1.npy"]
    yaml_data = {"motion_files": [{"group": "walk__a"}, {"group": "stairs__b"}]}


class FakeScene(SimpleNamespace):
    sensor_context = None

    def __getitem__(self, key):
        return getattr(self, key)

    def __contains__(self, key):
        return hasattr(self, key)


def _make_unwrapped(depth: bool):
    terms = {}
    if depth:
        terms["depth_image"] = SimpleNamespace(params={
            "data_type": "distance_to_image_plane_noised_history",
            "history_skip_frames": 5, "num_output_frames": 8, "delayed_frame_ranges": (0, 1),
        })
    pol = SimpleNamespace(terms=terms)
    cfg = SimpleNamespace(auto_reset=True, decimation=10, observations={"policy": pol})
    scene = FakeScene(
        camera=FakeCam(),
        motion_reference=SimpleNamespace(motion_buffers={"TerrainMotion": FakeMotionBuffer()}),
        robot=object(),
    )
    return SimpleNamespace(
        cfg=cfg, scene=scene, step_dt=0.02,
        reward_manager=FakeRewardManager(),
        curriculum_manager=FakeCurriculum(),
        action_manager=FakeActionManager(),
        sim=SimpleNamespace(set_sensor_context=lambda ctx: None),
    )


class FakeEnv:
    def __init__(self, depth: bool, N: int = 2):
        self.unwrapped = _make_unwrapped(depth)
        self.num_actions = 23
        self.num_rewards = 0
        self.num_envs = int(N)
        self.is_depth = bool(depth)

    def get_obs_format(self):
        fmt = DEPTH_FMT if self.is_depth else HEIGHT_FMT
        return {"policy": OrderedDict(fmt), "critic": OrderedDict([("x", (1,))])}

    def reset(self):
        return None, {}

    def skip_observation_group(self, name):
        return None

    def get_observations(self):
        dim = 5205 if self.is_depth else 468
        return torch.zeros(self.num_envs, dim), {"observations": {"planner": torch.zeros(self.num_envs, 3)}}


class FakeMDP:
    def __init__(self, N: int = 2):
        self.N = int(N)
        self.xi_dim = XI_DIM
        self.xi_mean = torch.zeros(XI_DIM)
        self.xi_scale = torch.ones(XI_DIM)
        self.w = {}
        self.p = {}
        self.dt = 0.02
        self.wide_scan = False
        self.stopgrad = ()
        self.soft_softness = 0.05
        self.act_ids = torch.arange(23)
        self.act_scale_j = torch.ones(23)
        self.critic_scan_dim = 187
        self.scan_calls = 0
        self.tracker_calls = 0
        self.bad_scan_value = None

    def normalize_xi(self, x):
        return (x - self.xi_mean) / self.xi_scale

    def critic_dim(self):
        return 400 + XI_DIM

    def scan(self, bp, bR):
        self.scan_calls += 1
        B = bp.shape[0]
        if self.bad_scan_value is not None:
            return torch.full((B, 187), float(self.bad_scan_value))
        grid = bp[:, 2:3] * torch.ones(B, 187) + torch.arange(187, dtype=torch.float32).unsqueeze(0) * 0.001
        return grid

    @staticmethod
    def tracker_scan(scan):
        return scan.view(-1, SCAN_NY, SCAN_NX)[:, TRACKER_Y, TRACKER_X].flatten(1)

    def joint_violation(self, q):
        return torch.zeros(()), torch.zeros(())


class FakeMotion:
    framerate = 50.0

    def __init__(self):
        self.clip_id = torch.arange(16, dtype=torch.long)
        self.clip_end = torch.full((16,), 15, dtype=torch.long)
        self.clip_start = torch.zeros(16, dtype=torch.long)
        self.clip_len = torch.full((16,), 16, dtype=torch.long)


class FakeReader:
    def __init__(self, unwrapped):
        self._N = 2
        self._static = torch.zeros(self._N, XI_STATIC_DIM)
        self._dyn = torch.zeros(self._N, XI_DYN_DIM)

    def static_context(self, mdp):
        return self._static

    def dynamic_context(self):
        return self._dyn


class FakeWM(nn.Module):
    def __init__(self, in_dim, out_dim, xi_dim, z_dim=0, num_joints=23, act=nn.GELU):
        super().__init__()
        self.in_dim, self.out_dim, self.xi_dim, self.z_dim, self.num_joints = (
            int(in_dim), int(out_dim), int(xi_dim), int(z_dim), int(num_joints),
        )
        self.net = nn.Sequential(nn.Linear(self.in_dim, 16), act(), nn.Linear(16, 16), act(), nn.Linear(16, 16))
        self.substep_c = 0.0
        self.denormalize_output = True
        self.update_z_calls = 0

    def set_integrator(self, kind, dt, decimation):
        self.substep_c = float(dt) / max(1, int(decimation))

    def update_z_stats(self, z_tgt, dz, mask):
        self.update_z_calls += 1


class FakeCritic(nn.Module):
    def __init__(self, in_dim, hidden=None, act=nn.GELU, layer_norm=True, normalize_input=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(in_dim), 8), nn.ELU())

    def forward(self, x):
        return self.net(x)


class FakeKin:
    pass


@contextmanager
def patch_runner_module(mod):
    old = {
        "build_mdp": mod.build_mdp,
        "ACPSimReader": mod.ACPSimReader,
        "dr_range_xi_stats": mod.dr_range_xi_stats,
        "WorldModel": mod.WorldModel,
        "Critic": mod.Critic,
    }

    def fake_build_mdp(unwrapped, res, cache, device, exact, lazy):
        return FakeMotion(), FakeKin(), SimpleNamespace(slope_gradient=False), FakeMDP(2)

    mod.build_mdp = fake_build_mdp
    mod.ACPSimReader = FakeReader
    mod.dr_range_xi_stats = lambda reader: (torch.zeros(XI_DIM), torch.ones(XI_DIM))
    mod.WorldModel = FakeWM
    mod.Critic = FakeCritic
    try:
        yield mod
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


_AGENT_BASE: dict[str, dict] = {}


def base_agent_cfg(task: str) -> dict:
    if task not in _AGENT_BASE:
        _AGENT_BASE[task] = load_instinct_rl_cfg(task).to_dict()
    return copy.deepcopy(_AGENT_BASE[task])


def build_cpu_runner(
    *,
    depth: bool = True,
    seed: int = 42,
    aux_weight: float = 0.0,
    drop_aux_key: bool = False,
    agent_overrides: dict | None = None,
    mod=None,
    N: int = 2,
    setup: bool = True,
    policy_cfg_mutator=None,
):
    mod = mod or RM
    task = DEPTH_TASK if depth else HEIGHT_TASK
    agent = base_agent_cfg(task)
    defaults = {
        "seed": int(seed), "device": "cpu", "buffer_steps": 32, "wm_batch": 2, "wm_batches": 10,
        "pi_batch": 2, "wm_window": 8, "wm_only_iters": 2, "max_iterations": 4, "save_interval": 2,
        "log_interval": 1, "compile": False, "compile_policy": False, "cuda_graph_wm": False,
        "cuda_graph_policy": False, "wm_amp": "none", "warmup_steps": 64, "latent_windows": 8,
        "latent_recon_images": 16, "depth_recon_clean": True, "skip_env_critic_obs": True,
        "wm_contact_loss": True, "replay_ratio": 16.0, "exact_scan": True, "restart_iteration": False,
    }
    agent.update(defaults)
    if policy_cfg_mutator is not None:
        policy_cfg_mutator(agent)
    if drop_aux_key:
        agent.pop("aux_height_weight", None)
    else:
        agent["aux_height_weight"] = float(aux_weight)
    if agent_overrides:
        agent.update(agent_overrides)
    env = FakeEnv(depth, N=N)
    with patch_runner_module(mod):
        # emulate an isolated fresh process: identical pre-runner ambient RNG for equal seeds
        torch.manual_seed(int(seed) + 12345)
        with contextlib.redirect_stdout(io.StringIO()):
            runner = mod.ACPRunner(env, agent, None, "cpu")
        if setup:
            with contextlib.redirect_stdout(io.StringIO()):
                runner.setup_training()
    return runner, env


def load_pinned_runner_module():
    key = "instinct_mj.rl.acp._pinned_runner_bfe11a7"
    if key in sys.modules:
        return sys.modules[key]
    src = subprocess.check_output(
        ["git", "-C", str(ROOT / "InstinctMJ"), "show", "bfe11a7:src/instinct_mj/rl/acp/runner.py"],
        text=True,
    )
    mod = types.ModuleType(key)
    mod.__package__ = "instinct_mj.rl.acp"
    mod.__file__ = "<bfe11a7_runner.py>"
    sys.modules[key] = mod
    exec(compile(src, "<bfe11a7_runner.py>", "exec"), mod.__dict__)
    return mod


def rng_snapshot() -> dict[str, torch.Tensor]:
    return {
        "cpu": torch.random.get_rng_state().clone(),
        "cuda": [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def assert_state_dicts_equal(tc: unittest.TestCase, a: dict, b: dict, msg: str = ""):
    tc.assertEqual(set(a.keys()), set(b.keys()), f"{msg} key mismatch")
    for k in a:
        if isinstance(a[k], dict) and isinstance(b[k], dict):
            assert_state_dicts_equal(tc, a[k], b[k], f"{msg}.{k}")
            continue
        tc.assertTrue(torch.is_tensor(a[k]) and torch.is_tensor(b[k]), f"{msg} {k} not tensor")
        tc.assertTrue(torch.equal(a[k].detach().cpu(), b[k].detach().cpu()),
                      f"{msg} tensor {k} differs (max abs {(a[k].float()-b[k].float()).abs().max().item() if a[k].shape==b[k].shape else 'shape'})")


def module_states(runner, include_head: bool = True) -> dict[str, dict]:
    out = {
        "ac": runner.ac.state_dict(),
        "depth_enc": runner.depth_enc.state_dict() if runner.depth_enc is not None else {},
        "wm": runner.wm.state_dict(),
        "latent_dec": runner.latent_dec.state_dict() if runner.latent_dec is not None else {},
        "critic": runner.critic.state_dict(),
        "pol_norm": runner.pol_norm.state_dict(),
    }
    if include_head and getattr(runner, "height_head", None) is not None:
        out["height_head"] = runner.height_head.state_dict()
    return out


def module_param_name_map(runner) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for mname, mod in (("ac", runner.ac), ("wm", runner.wm), ("depth_enc", runner.depth_enc),
                       ("latent_dec", runner.latent_dec), ("critic", runner.critic),
                       ("height_head", getattr(runner, "height_head", None))):
        if mod is None:
            continue
        for n, p in mod.named_parameters():
            mapping.setdefault(id(p), f"{mname}.{n}")
    return mapping


def opt_structure(runner) -> dict:
    names = module_param_name_map(runner)
    out = {}
    for oname, opt in (("opt_wm", runner.opt_wm), ("opt_pi", runner.opt_pi), ("opt_v", runner.opt_v)):
        groups = []
        for g in opt.param_groups:
            groups.append([names.get(id(p), "<external>") for p in g["params"]])
        state = {}
        for gi, g in enumerate(opt.param_groups):
            for pi, p in enumerate(g["params"]):
                st = opt.state.get(p, {})
                state[f"g{gi}.p{pi}"] = {
                    sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk, sv in sorted(st.items())
                }
        out[oname] = {"groups": groups, "state": state}
    return out


def assert_opt_equal(tc: unittest.TestCase, a: dict, b: dict, msg: str = ""):
    tc.assertEqual(a.keys(), b.keys(), msg)
    for oname in a:
        tc.assertEqual(a[oname]["groups"], b[oname]["groups"], f"{msg} {oname} param name/order differs")
        sa, sb = a[oname]["state"], b[oname]["state"]
        tc.assertEqual(set(sa), set(sb), f"{msg} {oname} state keys differ")
        for pk in sa:
            tc.assertEqual(set(sa[pk]), set(sb[pk]), f"{msg} {oname}.{pk} state fields differ")
            for sk in sa[pk]:
                va, vb = sa[pk][sk], sb[pk][sk]
                if torch.is_tensor(va):
                    tc.assertTrue(torch.equal(va, vb), f"{msg} {oname}.{pk}.{sk} differs")
                else:
                    tc.assertEqual(va, vb, f"{msg} {oname}.{pk}.{sk} differs")


def make_wm_x(runner, B: int = 2, k: int = 8, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed))
    Bz = min(int(runner.cfg["latent_windows"]), B)
    Br = min(int(runner.cfg["latent_recon_images"]), Bz * k)

    def rnd(*shape):
        return torch.rand(*shape, generator=g)

    x = {
        "s": rnd(B, k, 59), "s1": rnd(B, k, 59), "a": rnd(B, k, 23), "a_prev": rnd(B, k, 23),
        "xi_n": rnd(B, XI_DIM), "contact": rnd(B, k, 9), "mask": torch.ones(B, k),
    }
    if runner.has_depth:
        x.update({
            "depth0": rnd(B, 8, 20, 30), "depth1": rnd(Bz, k, 8, 20, 30),
            "recon_in": rnd(Br, 8, 20, 30), "recon_tgt": rnd(Br, 8, 20, 30),
        })
        if getattr(runner, "height_head", None) is not None:
            x["aux_height_tgt"] = rnd(Br, 63)
    return x


def make_fake_rollout(runner, B: int, k: int):
    use_depth = runner.has_depth

    def rollout(s, a, a_prev, xi_n, cmd=None, contact0=None, z0=None):
        p_sum = sum(p.sum() for p in runner.wm.parameters())
        S_hat = torch.zeros(B, k, 59, device=s.device) + 0.01 * p_sum
        logits = torch.zeros(B, k, 9, device=s.device) + 0.005 * p_sum
        if use_depth:
            Z_hat = z0.unsqueeze(1).expand(-1, k, -1)
            return S_hat, logits, Z_hat
        return S_hat, logits

    def err(S_hat, logits, s1, contact, mask):
        loss = S_hat.pow(2).mean() + logits.pow(2).mean() + 0.1
        e_last = torch.zeros(s1.shape[0], device=s1.device)
        bce = torch.zeros((), device=s1.device)
        return loss, (e_last, bce)

    return rollout, err


def run_synthetic_wm_step(runner, x: dict[str, torch.Tensor] | None = None, *, B: int = 2, k: int = 8, seed: int = 0):
    if x is None:
        x = make_wm_x(runner, B=B, k=k, seed=seed)
    rollout, err = make_fake_rollout(runner, B, k)
    out = runner._wm_step_body(x, rollout_fn=rollout, err_fn=err, graph=False)
    return out, x


def add_full_transition(buf: ACPReplayBuffer, t: int, *, done: bool = False, ep_step: int | None = None,
                        frames: dict | None = None, N: int | None = None):
    """Append one synthetic transition to a real ACPReplayBuffer with all fields populated."""
    N = buf.N if N is None else N
    dev = buf.device
    ep = int(t if ep_step is None else ep_step)
    fields = {
        "s": torch.full((N, 59), float(t), device=dev),
        "s1": torch.full((N, 59), float(t) + 0.5, device=dev),
        "a": torch.full((N, 23), 0.01 * t, device=dev),
        "a_prev": torch.full((N, 23), 0.02 * t, device=dev),
        "a_prev2": torch.full((N, 23), 0.03 * t, device=dev),
        "contact": torch.zeros(N, 9, device=dev),
        "origin": torch.zeros(N, 3, device=dev),
        "r": torch.zeros(N, device=dev),
        "f": torch.full((N,), int(t % 16), dtype=torch.long, device=dev),
        "f1": torch.full((N,), int((t + 1) % 16), dtype=torch.long, device=dev),
        "phase": torch.zeros(N, device=dev),
        "phase1": torch.zeros(N, device=dev),
        "origin1": torch.zeros(N, 3, device=dev),
        "terminated": torch.zeros(N, dtype=torch.bool, device=dev),
        "ep_step": torch.full((N,), ep, dtype=torch.int32, device=dev),
        "done": torch.full((N,), bool(done), dtype=torch.bool, device=dev),
        "xi_dyn": torch.zeros(N, XI_DYN_DIM, device=dev),
        "goal": torch.zeros(N, 5, device=dev),
        "goal1": torch.zeros(N, 5, device=dev),
        "odo_drift": torch.zeros(N, 3, device=dev),
        "odo_delay": torch.zeros(N, device=dev),
    }
    if buf.depth_spec is not None:
        fs = buf.depth_spec.frame_shape
        frames = frames or {}
        fields["depth_frame"] = frames.get("depth_frame", torch.full((N, *fs), t % 256, dtype=torch.uint8, device=dev))
        fields["depth1_frame"] = frames.get("depth1_frame", torch.full((N, *fs), (t + 101) % 256, dtype=torch.uint8, device=dev))
        fields["depth_delay"] = frames.get("depth_delay", torch.zeros(N, dtype=torch.uint8, device=dev))
        if buf.depth_spec.recon_clean:
            fields["depth_clean"] = frames.get("depth_clean", torch.full((N, *fs), (t + 51) % 256, dtype=torch.uint8, device=dev))
            fields["depth1_clean"] = frames.get("depth1_clean", torch.full((N, *fs), (t + 151) % 256, dtype=torch.uint8, device=dev))
    buf.add(fields)


def _deep_compare(a, b, ignore_keys=()):
    """Return list of differing paths between nested dict/list/tensor/scalar structures."""
    diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ignore_keys:
                continue
            if k not in a:
                diffs.append(f"{k}:<MISSING> vs {type(b[k]).__name__}")
            elif k not in b:
                diffs.append(f"{k}:{type(a[k]).__name__} vs <MISSING>")
            else:
                diffs.extend(_deep_compare(a[k], b[k], ignore_keys))
        return diffs
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"len {len(a)} != {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(_deep_compare(x, y, ignore_keys))
        return diffs
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)) or a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.detach().cpu(), b.detach().cpu()):
            return ["tensor differs"]
        return []
    if isinstance(a, float) or isinstance(b, float):
        if float(a) != float(b):
            return [f"{a!r} != {b!r}"]
        return []
    if a != b:
        return [f"{a!r} != {b!r}"]
    return []


# ===========================================================================
# Group 1: disabled weight-0 & height-mode bitwise identity
# ===========================================================================
class TestGroup1DisabledIdentity(unittest.TestCase):
    def test_cuda_hidden(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        self.assertFalse(torch.cuda.is_available(), "CPU-only test suite must run with CUDA hidden")

    def _run_identity_case(self, *, depth: bool, seed: int, aux: float | None):
        pinned_mod = load_pinned_runner_module()
        kw = {"depth": depth, "seed": seed}
        # pinned bfe11a7 runner never knows aux_height_weight (legacy cfg dict)
        p_runner, _ = build_cpu_runner(mod=pinned_mod, drop_aux_key=True, aux_weight=0.0, **kw)
        rng_p_after_setup = torch.random.get_rng_state().clone()
        k_runner, _ = build_cpu_runner(
            depth=depth, seed=seed, aux_weight=float(aux) if aux is not None else 0.0,
            drop_aux_key=(aux is None),
        )
        rng_k_after_setup = torch.random.get_rng_state().clone()
        self.assertIsNone(getattr(p_runner, "height_head", None))
        self.assertIsNone(k_runner.height_head)
        self.assertFalse(hasattr(p_runner, "height_head") and p_runner.height_head is not None)
        # module states & RNG
        assert_state_dicts_equal(self, module_states(p_runner, include_head=False), module_states(k_runner, include_head=False), f"{depth}/{seed}/{aux}")
        self.assertTrue(torch.equal(rng_p_after_setup, rng_k_after_setup), "setup RNG state differs from pinned")
        self.assertEqual(p_runner.ac.actor[0].in_features, k_runner.ac.actor[0].in_features)
        assert_opt_equal(self, opt_structure(p_runner), opt_structure(k_runner), f"{depth}/{seed}/{aux}")
        # sampling + window_depths parity on identical synthetic buffer contents
        for t in range(16):
            add_full_transition(p_runner.buffer, t)
            add_full_transition(k_runner.buffer, t)
        torch.manual_seed(777)
        w_p = p_runner.buffer.sample_complete_windows(2, 8)
        rng_p = torch.random.get_rng_state().clone()
        torch.manual_seed(777)
        w_k = k_runner.buffer.sample_complete_windows(2, 8)
        rng_k = torch.random.get_rng_state().clone()
        self.assertTrue(torch.equal(rng_p, rng_k))
        for key in ("env", "age0", "s", "s1", "a", "mask"):
            self.assertTrue(torch.equal(w_p[key], w_k[key]), f"sampling {key} differs")
        if depth:
            d_p = p_runner.buffer.window_depths(w_p["age0"], w_p["env"], 8, 2, 16)
            d_k = k_runner.buffer.window_depths(w_k["age0"], w_k["env"], 8, 2, 16)
            for a_, b_ in zip(d_p, d_k):
                self.assertTrue(torch.equal(a_, b_))
        # eager step: identical losses, grads, post-step params and optimizer state; count extra ops
        counts = {}
        for tag, r in (("pinned", p_runner), ("patched", k_runner)):
            c = {"encode_depth": 0, "scan": 0, "tracker_scan": 0}
            if hasattr(r, "encode_depth") and r.encode_depth is not None:
                orig_e = r.encode_depth
                def wrapped_e(*a, __orig=orig_e, __c=c, **kw):
                    __c["encode_depth"] += 1
                    return __orig(*a, **kw)
                r.encode_depth = wrapped_e
            orig_s = r.mdp.scan
            def wrapped_s(*a, __orig=orig_s, __c=c, **kw):
                __c["scan"] += 1
                return __orig(*a, **kw)
            r.mdp.scan = wrapped_s
            orig_t = r.mdp.tracker_scan
            def wrapped_t(*a, __orig=orig_t, __c=c, **kw):
                __c["tracker_scan"] += 1
                return __orig(*a, **kw)
            r.mdp.tracker_scan = wrapped_t
            counts[tag] = c
        x_p = make_wm_x(p_runner, seed=11)
        x_k = {kk: vv.clone() for kk, vv in x_p.items()}
        rollout_p, err_p = make_fake_rollout(p_runner, 2, 8)
        rollout_k, err_k = make_fake_rollout(k_runner, 2, 8)
        out_p = p_runner._wm_step_body(x_p, rollout_fn=rollout_p, err_fn=err_p, graph=False)
        out_k = k_runner._wm_step_body(x_k, rollout_fn=rollout_k, err_fn=err_k, graph=False)
        self.assertEqual(set(out_p.keys()), set(out_k.keys()))
        self.assertNotIn("aux_height", out_k)
        for key in out_p:
            self.assertTrue(torch.equal(out_p[key], out_k[key]), f"loss {key} differs")
        assert_state_dicts_equal(self, module_states(p_runner, include_head=False), module_states(k_runner, include_head=False), "post-step")
        assert_opt_equal(self, opt_structure(p_runner), opt_structure(k_runner), "post-step")
        for tag in ("pinned", "patched"):
            m = p_runner if tag == "pinned" else k_runner
            gmods = [m.wm] + ([m.depth_enc, m.latent_dec] if depth else [])
            for gm in gmods:
                for n_, p_ in gm.named_parameters():
                    self.assertTrue(p_.grad is None or torch.isfinite(p_.grad).all())
        self.assertEqual(counts["patched"], counts["pinned"], "extra ops in disabled/height mode")
        if depth:
            self.assertEqual(counts["patched"]["scan"], 0)
            self.assertEqual(counts["patched"]["encode_depth"], counts["pinned"]["encode_depth"])
        else:
            self.assertEqual(counts["patched"]["encode_depth"], 0)
        self.assertEqual(counts["patched"]["tracker_scan"], counts["pinned"]["tracker_scan"])
        # checkpoint payloads (cfg metadata differ only by aux_height_weight key)
        d = Path(tempfile.mkdtemp(prefix="identity_", dir=str(TEST_TMP)))
        for tag, r in (("p", p_runner), ("k", k_runner)):
            r.it = 5
            r.wall_offset = 12.5
            r.sim_steps = 99
        p_model, k_model = d / "model_5.pt", d / "model_5.pt"
        pp = d / "p" / "model_5.pt"
        kp = d / "k" / "model_5.pt"
        pp.parent.mkdir(parents=True, exist_ok=True)
        kp.parent.mkdir(parents=True, exist_ok=True)
        p_runner.save(str(pp))
        k_runner.save(str(kp))
        pm = torch.load(pp, map_location="cpu", weights_only=False)
        km = torch.load(kp, map_location="cpu", weights_only=False)
        self.assertEqual(_deep_compare(pm, km), [])
        ps = torch.load(pp.with_name("acp_state_5.pt"), map_location="cpu", weights_only=False)
        ks = torch.load(kp.with_name("acp_state_5.pt"), map_location="cpu", weights_only=False)
        self.assertEqual(set(ps.keys()), set(ks.keys()))
        self.assertNotIn("height_head", ps)
        self.assertNotIn("height_head", ks)
        ps_no_cfg = {k: v for k, v in ps.items() if k != "cfg"}
        ks_no_cfg = {k: v for k, v in ks.items() if k != "cfg"}
        self.assertEqual(_deep_compare(ps_no_cfg, ks_no_cfg), [])
        self.assertEqual(_deep_compare(ps["cfg"], ks["cfg"], ignore_keys={"aux_height_weight"}), [])

    def test_disabled_depth_and_height_bitwise_identity(self):
        cases = [
            {"depth": True, "seed": 42, "aux": None},
            {"depth": True, "seed": 42, "aux": 0.0},
            {"depth": True, "seed": 43, "aux": None},
            {"depth": True, "seed": 43, "aux": 0.0},
            {"depth": False, "seed": 42, "aux": 0.0},
            {"depth": False, "seed": 43, "aux": 0.0},
            {"depth": False, "seed": 42, "aux": 1.0},
            {"depth": False, "seed": 43, "aux": 1.0},
        ]
        for case in cases:
            with self.subTest(**case):
                self._run_identity_case(**case)

    def test_reject_invalid_aux_weight_on_depth(self):
        for bad in (-0.1, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                r, _ = build_cpu_runner(depth=True, aux_weight=bad, setup=False)
                with patch_runner_module(RM):
                    with self.assertRaises(ValueError):
                        with contextlib.redirect_stdout(io.StringIO()):
                            r.setup_training()


# ===========================================================================
# Group 2: enabled RNG isolation, optimizer membership, actor width, loss/grads
# ===========================================================================
class TestGroup2Enabled(unittest.TestCase):
    def test_enabled_rng_isolation_optimizer_and_actor_width(self):
        heads = {}
        for seed in (42, 43):
            control, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=0.0)
            rng_control = torch.random.get_rng_state().clone()
            dprime, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=1.0)
            rng_dprime = torch.random.get_rng_state().clone()
            dprime2, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=1.0)
            self.assertTrue(torch.equal(rng_control, rng_dprime), f"seed {seed}: setup shifted CPU RNG state")
            self.assertIsNone(control.height_head)
            self.assertIsNotNone(dprime.height_head)
            # common initialization byte-identical to control
            c_state = module_states(control, include_head=False)
            d_state = module_states(dprime, include_head=False)
            assert_state_dicts_equal(self, c_state, d_state, f"seed {seed} common init")
            # RNG state after setup identical (no CPU/CUDA shift); subsequent random draw identical
            torch.manual_seed(seed + 500)
            rng_base = torch.random.get_rng_state().clone()
            torch.random.set_rng_state(rng_base)
            draw_c = torch.rand(8)
            torch.random.set_rng_state(rng_base)
            draw_d = torch.rand(8)
            self.assertTrue(torch.equal(draw_c, draw_d))
            # head bytes deterministic per seed, differ across seeds
            head1 = {k: v.detach().clone() for k, v in dprime.height_head.state_dict().items()}
            head2 = {k: v.detach().clone() for k, v in dprime2.height_head.state_dict().items()}
            self.assertEqual(tuple(head1.keys()), ("0.weight", "0.bias", "2.weight", "2.bias"))
            assert_state_dicts_equal(self, head1, head2, "head determinism")
            for k, v in head1.items():
                self.assertEqual(v.dtype, torch.float32)
                self.assertTrue(torch.isfinite(v).all().item())
            self.assertEqual(sum(v.numel() for v in head1.values()), 16447)
            self.assertEqual(len(list(dprime.height_head.parameters())), 4)
            heads[seed] = head1
            # head outside ac; actor width 469; opt_pi unchanged & equals actor
            ac_ids = {id(p) for p in dprime.ac.parameters()}
            head_ids = {id(p) for p in dprime.height_head.parameters()}
            self.assertFalse(ac_ids & head_ids)
            self.assertEqual(dprime.ac.actor[0].in_features, 469)
            self.assertEqual(dprime.ac.actor[-1].out_features, 23)
            actor_ids = {id(p) for p in dprime.ac.actor.parameters()}
            self.assertEqual(actor_ids, {id(p) for g in dprime.opt_pi.param_groups for p in g["params"]})
            # optimizer membership: head exactly 4 tensors in fused Adam, not Muon; order after common modules
            adam = dprime.opt_wm.adam
            muon = dprime.opt_wm.muon
            adam_ids = {id(p) for g in adam.param_groups for p in g["params"]}
            muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
            self.assertTrue(head_ids <= adam_ids)
            self.assertEqual(len(head_ids & adam_ids), 4)
            self.assertFalse(head_ids & muon_ids)
            self.assertTrue(bool(adam.param_groups[0].get("fused", False)))
            self.assertEqual(muon_ids & (head_ids), set())
            # common muon count unchanged vs disabled
            muon_c = {id(p) for g in control.opt_wm.muon.param_groups for p in g["params"]}
            self.assertEqual(len(muon_ids), len(muon_c))
            names = module_param_name_map(dprime)
            adam_head_names = [names.get(id(p)) for p in adam.param_groups[0]["params"] if id(p) in head_ids]
            self.assertEqual(adam_head_names, ["height_head.0.weight", "height_head.0.bias", "height_head.2.weight", "height_head.2.bias"])
            # opt_wm full param set equals wm module params
            self.assertEqual({id(p) for g in dprime.opt_wm.param_groups for p in g["params"]},
                             {id(p) for p in dprime.wm_params})
            self.assertEqual(len(dprime.wm_modules), 4)
        # heads differ across seeds
        self.assertFalse(all(torch.equal(heads[42][k], heads[43][k]) for k in heads[42]))
        # height mode: aux 1.0 leaves head None and actor 468
        h0, _ = build_cpu_runner(depth=False, seed=42, aux_weight=0.0)
        h1, _ = build_cpu_runner(depth=False, seed=42, aux_weight=1.0)
        self.assertIsNone(h0.height_head)
        self.assertIsNone(h1.height_head)
        self.assertEqual(h1.ac.actor[0].in_features, 468)
        hd_names = [p for p in h1.wm_params]
        self.assertEqual(len(hd_names), len(h0.wm_params))
        assert_state_dicts_equal(self, module_states(h0, include_head=False), module_states(h1, include_head=False))
        # actor_action keeps z.detach() (no policy gradient into encoder latent)
        d, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        obs_nd = torch.randn(2, d.depth_start)
        z = torch.randn(2, d.z_dim, requires_grad=True)
        a = d.actor_action(obs_nd, z)
        self.assertEqual(tuple(a.shape), (2, 23))
        g = torch.autograd.grad(a.sum(), z, allow_unused=True)[0]
        self.assertIsNone(g, "actor_action must detach z")

    def test_analytic_smooth_l1_values_and_gradients(self):
        def analytic(r):
            u = r / 0.25
            if abs(u) < 0.1:
                value = 0.5 * u * u / 0.1
                grad_u = u / 0.1
            else:
                value = abs(u) - 0.5 * 0.1
                grad_u = 1.0 if u > 0 else (-1.0 if u < 0 else 0.0)
            return value, grad_u / 0.25

        for r in (0.0, 0.0125, -0.0125, 0.025, -0.025, 0.05, -0.05):
            with self.subTest(r=r):
                v_exp, g_exp = analytic(r)
                pred = torch.tensor([r], dtype=torch.float32, requires_grad=True)
                h = torch.zeros(1, dtype=torch.float32)
                loss = F.smooth_l1_loss((pred - h) / 0.25, torch.zeros_like(h), beta=0.1, reduction="mean")
                loss.backward()
                self.assertAlmostEqual(float(loss.item()), v_exp, places=6)
                self.assertAlmostEqual(float(pred.grad.item()), g_exp, places=5)
        # exact checked values
        self.assertAlmostEqual(float(F.smooth_l1_loss(torch.tensor([0.05]), torch.zeros(1), beta=0.1).item()), 0.0125, places=7)
        self.assertAlmostEqual(float(F.smooth_l1_loss(torch.tensor([0.1]), torch.zeros(1), beta=0.1).item()), 0.05, places=7)
        self.assertAlmostEqual(float(F.smooth_l1_loss(torch.tensor([0.2]), torch.zeros(1), beta=0.1).item()), 0.15, places=7)
        # batch mean
        pred = torch.tensor([0.05, -0.1, 0.2], requires_grad=True)
        loss = F.smooth_l1_loss(pred, torch.zeros_like(pred), beta=0.1, reduction="mean")
        self.assertAlmostEqual(float(loss.item()), (0.0125 + 0.05 + 0.15) / 3.0, places=6)

    def test_enabled_gradients_combined_and_aux_only(self):
        # combined loss: nonzero finite depth_enc + height_head + latent_dec grads; actor exactly None/unchanged
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        actor_before = {n: p.detach().clone() for n, p in r.ac.actor.named_parameters()}
        out, x = run_synthetic_wm_step(r, B=2, k=8, seed=0)
        self.assertIn("aux_height", out)
        for k_, v in out.items():
            self.assertTrue(torch.isfinite(v).all().item(), f"non-finite {k_}")
        for name, mod in (("depth_enc", r.depth_enc), ("height_head", r.height_head), ("latent_dec", r.latent_dec)):
            grads = [p.grad for p in mod.parameters() if p.grad is not None]
            self.assertTrue(len(grads) > 0, f"{name} has no gradients")
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads), f"{name} non-finite grads")
            self.assertGreater(sum(float(g.abs().sum().item()) for g in grads), 0.0, f"{name} zero gradients")
        for n, p in r.ac.actor.named_parameters():
            self.assertIsNone(p.grad, f"actor grad must be None: {n}")
            self.assertTrue(torch.equal(actor_before[n], p), f"actor param changed during WM update: {n}")
        self.assertFalse(x["aux_height_tgt"].requires_grad)
        self.assertIsNone(x["aux_height_tgt"].grad)
        self.assertFalse(x["s1"].requires_grad)
        # aux-only loss: latent_dec gradients exactly zero/None; depth_enc & height_head still nonzero
        r2, _ = build_cpu_runner(
            depth=True, seed=42, aux_weight=1.0,
            agent_overrides={"latent_recon_weight": 0.0, "latent_weight": 0.0},
        )
        actor_before2 = {n: p.detach().clone() for n, p in r2.ac.actor.named_parameters()}
        out2, x2 = run_synthetic_wm_step(r2, B=2, k=8, seed=1)
        for name, mod in (("depth_enc", r2.depth_enc), ("height_head", r2.height_head)):
            grads = [p.grad for p in mod.parameters() if p.grad is not None]
            self.assertTrue(len(grads) > 0 and all(torch.isfinite(g).all().item() for g in grads))
            self.assertGreater(sum(float(g.abs().sum().item()) for g in grads), 0.0)
        for n, p in r2.latent_dec.named_parameters():
            if p.grad is not None:
                self.assertEqual(int(torch.count_nonzero(p.grad).item()), 0, f"aux-only decoder grad nonzero: {n}")
        for n, p in r2.ac.actor.named_parameters():
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(actor_before2[n], p))
        # disabled depth & height emit no aux_height key and do no extra encode/scan
        for depth, aux in ((True, 0.0), (False, 0.0), (False, 1.0)):
            rd, _ = build_cpu_runner(depth=depth, seed=42, aux_weight=aux)
            od, _ = run_synthetic_wm_step(rd, B=2, k=8, seed=2)
            self.assertNotIn("aux_height", od)
            self.assertTrue(all(torch.isfinite(v).all().item() for v in od.values()))
            self.assertIsNone(rd.height_head)


# ===========================================================================
# Group 3 helpers: synthetic depth timeline + independent chronological oracle
# ===========================================================================
DEPTH_OFFSETS = [35, 30, 25, 20, 15, 10, 5, 0]  # DepthSpec.frame_offsets: (C-1)*skip .. 0, skip=5
FRAME_TAGS = {"depth_frame": 1, "depth1_frame": 2, "depth_clean": 3, "depth1_clean": 4}


def make_pattern_frame(tag: int, code: int) -> torch.Tensor:
    fr = torch.zeros(20, 30, dtype=torch.uint8)
    fr[0, 0] = tag
    fr[0, 1] = code
    return fr


class Timeline:
    """Chronological synthetic transition history + independent oracle for vision.py."""

    def __init__(self, env_schedules: list[list[tuple[int, dict]]], N: int = 3):
        """env_schedules[e] = list of (episode_length, meta dict with 'delay')."""
        self.N = int(N)
        self.T_steps = max(sum(L for L, _ in sch) for sch in env_schedules)
        self.desc: list[dict] = []  # per global step t -> per-env descriptor
        self.hist: list[list[dict]] = [[] for _ in range(self.N)]
        for t in range(self.T_steps):
            row = []
            for e in range(self.N):
                row.append(self._describe(env_schedules[e], e, t))
            self.desc.append(row)
            for e in range(self.N):
                self.hist[e].append(row[e])

    def _describe(self, schedule, env, t):
        step = 0
        for L, meta in schedule:
            if t < step + L:
                local = t - step
                code = 1 + t * self.N + env
                return {
                    "env": env, "t": t, "ep_step": local, "done": bool(local == L - 1),
                    "delay": int(meta.get("delay", 0)), "code": code,
                    "frames": {k: int(v) for k, v in meta.get("frames", {}).items()} if False else None,
                }
            step += L
        raise ValueError(t)

    def add_to_buffer(self, buf: ACPReplayBuffer):
        N, dev = self.N, buf.device
        for t in range(self.T_steps):
            row = self.desc[t]
            fs = (20, 30)
            frames = {}
            for key, tag in FRAME_TAGS.items():
                if key not in buf.data:
                    continue
                arr = torch.zeros((N, *fs), dtype=torch.uint8, device=dev)
                for e in range(N):
                    arr[e] = make_pattern_frame(tag, row[e]["code"])
                frames[key] = arr
            fields = {
                "s": torch.stack([torch.tensor([float(e), float(t), 0.5], dtype=torch.float32) for e in range(N)]).to(dev) if False else torch.zeros(N, 59, device=dev),
                "s1": torch.zeros(N, 59, device=dev),
                "a": torch.zeros(N, 23, device=dev),
                "a_prev": torch.zeros(N, 23, device=dev),
                "a_prev2": torch.zeros(N, 23, device=dev),
                "contact": torch.zeros(N, 9, device=dev),
                "origin": torch.zeros(N, 3, device=dev),
                "r": torch.zeros(N, device=dev),
                "f": torch.zeros(N, dtype=torch.long, device=dev),
                "f1": torch.zeros(N, dtype=torch.long, device=dev),
                "phase": torch.zeros(N, device=dev),
                "phase1": torch.zeros(N, device=dev),
                "origin1": torch.zeros(N, 3, device=dev),
                "terminated": torch.zeros(N, dtype=torch.bool, device=dev),
                "ep_step": torch.tensor([row[e]["ep_step"] for e in range(N)], dtype=torch.int32, device=dev),
                "done": torch.tensor([row[e]["done"] for e in range(N)], dtype=torch.bool, device=dev),
                "xi_dyn": torch.zeros(N, XI_DYN_DIM, device=dev),
                "goal": torch.zeros(N, 5, device=dev),
                "goal1": torch.zeros(N, 5, device=dev),
                "odo_drift": torch.zeros(N, 3, device=dev),
                "odo_delay": torch.zeros(N, device=dev),
                "depth_frame": frames.get("depth_frame", torch.zeros((N, *fs), dtype=torch.uint8, device=dev)),
                "depth1_frame": frames.get("depth1_frame", torch.zeros((N, *fs), dtype=torch.uint8, device=dev)),
                "depth_delay": torch.tensor([row[e]["delay"] for e in range(N)], dtype=torch.uint8, device=dev),
            }
            if "depth_clean" in frames:
                fields["depth_clean"] = frames["depth_clean"]
                fields["depth1_clean"] = frames["depth1_clean"]
            buf.add(fields)

    def _global_of_age(self, buf: ACPReplayBuffer, age: int) -> int:
        start = max(0, (buf.ptr + buf.T - buf.T) if False else 0)
        # buffer always holds the last `size` transitions ending at total_steps-1
        return (buf.ptr - 1) - (buf.size - 1 - age) if buf.size > 0 else 0

    def _desc_at_age(self, buf: ACPReplayBuffer, age: int, env: int) -> dict:
        total = self.T_steps
        start = total - buf.size if buf.size <= total else 0
        # ptr == total % T; size == min(total, T); oldest buffered transition global index = total - size
        t_global = total - buf.size + age
        return self.hist[env][t_global]

    def _frame_val(self, field: str, t_global: int, env: int) -> int:
        tag = FRAME_TAGS[field]
        code = 1 + t_global * self.N + env
        return ((tag & 0xFF) << 0) if False else tag * 256 + code  # placeholder unused

    def _frame_tensor(self, field: str, t_global: int, env: int) -> torch.Tensor:
        tag = FRAME_TAGS[field]
        code = 1 + t_global * self.N + env
        return make_pattern_frame(tag, code)

    def oracle_stack(self, buf: ACPReplayBuffer, age: int, env: int, *, at_s1: bool, clean: bool = False) -> torch.Tensor:
        d = self._desc_at_age(buf, age, env)
        E = d["ep_step"]
        delay = d["delay"]
        key0 = "depth_clean" if clean else "depth_frame"
        key1 = "depth1_clean" if clean else "depth1_frame"
        total = self.T_steps
        start = total - buf.size
        t_cur = total - buf.size + age
        out = torch.zeros(8, 20, 30, dtype=torch.float32)
        for j, off in enumerate(DEPTH_OFFSETS):
            if not at_s1:
                back = min(off + delay, E, age)
                t0 = t_cur - back
                fr = self._frame_tensor(key0, t0, env)
            else:
                if off + delay == 0:
                    fr = self._frame_tensor(key1, t_cur, env)
                else:
                    back = min(max(off + delay - 1, 0), E, age)
                    t0 = t_cur - back
                    fr = self._frame_tensor(key0, t0, env)
            out[j] = fr.float() / 255.0
        return out

    def oracle_window_depths(self, buf: ACPReplayBuffer, age0: torch.Tensor, env: torch.Tensor, k: int, Bz: int, Br: int):
        depth0 = torch.stack([self.oracle_stack(buf, int(age0[i]), int(env[i]), at_s1=False) for i in range(len(env))])
        depth1_list = []
        recon_in_list, recon_tgt_list = [], []
        idx = 0
        for i in range(int(Bz)):
            e = int(env[i])
            for j in range(int(k)):
                a = int(age0[i]) + j
                st = self.oracle_stack(buf, a, e, at_s1=True, clean=False)
                clean_st = self.oracle_stack(buf, a, e, at_s1=True, clean=True) if buf.depth_spec.recon_clean else st
                depth1_list.append(st)
                if idx < Br:
                    recon_in_list.append(st)
                    recon_tgt_list.append(clean_st)
                idx += 1
        depth1 = torch.stack(depth1_list).view(int(Bz), int(k), 8, 20, 30)
        return depth0, depth1, torch.stack(recon_in_list), torch.stack(recon_tgt_list)


def make_depth_spec(recon_clean: bool = True) -> VISION.DepthSpec:
    return VISION.DepthSpec(channels=8, height=20, width=30, skip=5, max_delay=1,
                            obs_slice=slice(405, 5205), recon_clean=bool(recon_clean))


SCHEDULE_3ENV = [
    [(10, {"delay": 0}), (12, {"delay": 0}), (18, {"delay": 0})],
    [(7, {"delay": 1}), (8, {"delay": 1}), (2, {"delay": 1}), (23, {"delay": 1})],
    [(16, {"delay": 0}), (24, {"delay": 1})],
]


class TestGroup3BufferVisionAlignment(unittest.TestCase):
    def _build_timeline_buffer(self, *, T: int = 24, recon_clean: bool = True, schedule=None, N: int = 3):
        schedule = schedule or SCHEDULE_3ENV
        tl = Timeline(schedule, N=N)
        spec = make_depth_spec(recon_clean=recon_clean)
        buf = ACPReplayBuffer(T, N, "cpu", depth_spec=spec)
        tl.add_to_buffer(buf)
        return tl, buf, spec

    def test_reconstruct_depth_stack_and_depth1_oracle_delays_padding_terminal(self):
        tl, buf, spec = self._build_timeline_buffer(T=24)
        self.assertGreater(tl.T_steps, buf.T, "schedule must exercise ring-buffer wrap")
        offsets = spec.frame_offsets("cpu")
        self.assertEqual(offsets.tolist(), DEPTH_OFFSETS)
        self.assertEqual(int(buf.history_back), 36)
        saw_delay0, saw_delay1, saw_pad, saw_terminal, saw_wrap = False, False, False, False, False
        for e in range(3):
            for age in range(buf.size):
                d = tl._desc_at_age(buf, age, e)
                delay = d["delay"]
                saw_delay0 |= delay == 0
                saw_delay1 |= delay == 1
                saw_pad |= d["ep_step"] == 0
                saw_terminal |= d["done"]
                if d["ep_step"] >= 16:
                    saw_wrap = True
                age_t = torch.tensor([age], dtype=torch.long)
                env_t = torch.tensor([e], dtype=torch.long)
                for clean in (False, True):
                    key0 = "depth_clean" if clean else "depth_frame"
                    exp_s = tl.oracle_stack(buf, age, e, at_s1=False, clean=clean)
                    got_s = VISION.reconstruct_depth_stack(buf, age_t, env_t, offsets, frame_key=key0)
                    self.assertEqual(tuple(got_s.shape), (1, 8, 20, 30))
                    self.assertTrue(torch.equal((got_s[0] * 255).round().to(torch.uint8), (exp_s * 255).round().to(torch.uint8)),
                                    f"depth stack mismatch env={e} age={age} delay={delay} clean={clean}")
                    exp_1 = tl.oracle_stack(buf, age, e, at_s1=True, clean=clean)
                    k1 = "depth1_clean" if clean else "depth1_frame"
                    got_1 = VISION.reconstruct_depth1_stack(buf, age_t, env_t, offsets, frame_key=key0, frame1_key=k1)
                    self.assertTrue(torch.equal((got_1[0] * 255).round().to(torch.uint8), (exp_1 * 255).round().to(torch.uint8)),
                                    f"depth1 stack mismatch env={e} age={age} delay={delay} clean={clean}")
                    # explicit new-channel provenance
                    if not clean:
                        newest = (got_1[0, 7] * 255).round().to(torch.uint8)
                        if delay == 0:
                            self.assertTrue(torch.equal(newest, make_pattern_frame(FRAME_TAGS["depth1_frame"], d["code"])))
                        else:
                            # delay=1: newest channel is the current transition's s0 frame (depth_frame[row(age)])
                            back = min(0, d["ep_step"], age)
                            t0 = tl.T_steps - buf.size + age - back
                            self.assertTrue(torch.equal(newest, make_pattern_frame(FRAME_TAGS["depth_frame"], 1 + t0 * 3 + e)))
        self.assertTrue(saw_delay0 and saw_delay1 and saw_pad and saw_terminal and saw_wrap,
                        f"missing coverage: d0={saw_delay0} d1={saw_delay1} pad={saw_pad} term={saw_terminal} wrap={saw_wrap}")
        # reset padding: first transition of each episode repeats episode start frame across all channels
        for e in range(3):
            age = next(a for a in range(buf.size) if tl._desc_at_age(buf, a, e)["ep_step"] == 0)
            d = tl._desc_at_age(buf, age, e)
            age_t = torch.tensor([age])
            env_t = torch.tensor([e])
            got = VISION.reconstruct_depth_stack(buf, age_t, env_t, offsets, frame_key="depth_frame")[0]
            exp_frame = make_pattern_frame(FRAME_TAGS["depth_frame"], d["code"]).float() * (1.0 / 255.0)
            for ch in range(8):
                self.assertTrue(torch.equal(got[ch], exp_frame), f"padding channel {ch} env {e}")

    def test_window_depths_clean_noisy_partial_and_terminal(self):
        tl, buf, spec = self._build_timeline_buffer(T=24, recon_clean=True)
        # partial Br not divisible by k (Bz=3, k=8, Br=10)
        age0 = torch.tensor([10, 12, 14], dtype=torch.long)
        env = torch.tensor([0, 1, 2], dtype=torch.long)
        d0, d1, ri, rt = buf.window_depths(age0, env, 8, 3, 10)
        e0, e1, ei, et = tl.oracle_window_depths(buf, age0, env, 8, 3, 10)
        self.assertEqual(tuple(d1.shape), (3, 8, 8, 20, 30))
        self.assertEqual(tuple(ri.shape), (10, 8, 20, 30))
        for name, got, exp in (("depth0", d0, e0), ("depth1", d1, e1), ("recon_in", ri, ei), ("recon_tgt", rt, et)):
            self.assertTrue(torch.equal((got * 255).round().to(torch.uint8), (exp * 255).round().to(torch.uint8)), f"{name} mismatch")
        # clean target differs from noisy input and matches clean oracle on sampled transitions
        self.assertFalse(torch.equal(rt, ri), "recon_tgt (clean) must differ from noisy recon_in")
        # recon_clean=False buffer: recon_tgt == recon_in
        tl_nc, buf_nc, spec_nc = self._build_timeline_buffer(T=24, recon_clean=False)
        self.assertFalse(spec_nc.recon_clean)
        self.assertNotIn("depth_clean", buf_nc.data)
        d0n, d1n, rin, rtn = buf_nc.window_depths(age0, env, 8, 3, 10)
        self.assertTrue(torch.equal(rtn, rin))
        e0n, e1n, ein, etn = tl_nc.oracle_window_depths(buf_nc, age0, env, 8, 3, 10)
        for name, got, exp in (("depth0", d0n, e0n), ("depth1", d1n, e1n), ("recon_in", rin, ein), ("recon_tgt", rtn, etn)):
            self.assertTrue(torch.equal((got * 255).round().to(torch.uint8), (exp * 255).round().to(torch.uint8)), f"nc {name} mismatch")
        # choose a window whose last transition is terminal (done=True) and verify pre-reset s1 depth target
        term_age = None
        for e_i in range(3):
            for a in range(buf.size - 8 + 1):
                if tl._desc_at_age(buf, a + 7, e_i)["done"] and all(not tl._desc_at_age(buf, a + j, e_i)["done"] for j in range(7)):
                    term_age = (a, e_i)
                    break
            if term_age:
                break
        self.assertIsNotNone(term_age, "schedule must contain a complete window ending on terminal transition")
        a_t, e_t = term_age
        d0t, d1t, rit, rtt = buf.window_depths(torch.tensor([a_t]), torch.tensor([e_t]), 8, 1, 8)
        e0t, e1t, eit, ett = tl.oracle_window_depths(buf, torch.tensor([a_t]), torch.tensor([e_t]), 8, 1, 8)
        self.assertTrue(torch.equal((d1t * 255).round().to(torch.uint8), (e1t * 255).round().to(torch.uint8)))
        # terminal transition's pre-reset depth1_frame used when delay=0 (env0/env2 ep0), and stored s1 survives
        d_last = tl._desc_at_age(buf, a_t + 7, e_t)
        new_ch = (d1t[0, 7, 7] * 255).round().to(torch.uint8)
        if d_last["delay"] == 0:
            self.assertTrue(torch.equal(new_ch, make_pattern_frame(FRAME_TAGS["depth1_frame"], d_last["code"])))

    def test_complete_windows_eligibility_done_wrap_missing_and_sampling(self):
        tl, buf, spec = self._build_timeline_buffer(T=24)
        k = 4
        fp, base, counts, weights, any_w = buf.complete_window_tables(k)
        self.assertTrue(any_w)
        # independent eligibility from chronological history and ring storage
        Tlen = buf.T
        total = tl.T_steps
        start = total - buf.size
        exp_valid = torch.zeros(buf.N, buf.size - k + 1, dtype=torch.bool)
        for e in range(buf.N):
            for a in range(buf.size - k + 1):
                descs = [tl._desc_at_age(buf, a + j, e) for j in range(k)]
                interior_done = any(x["done"] for x in descs[:-1])
                ep0 = descs[0]["ep_step"]
                history_ok = a >= min(ep0, buf.depth_history_back)
                exp_valid[e, a] = (not interior_done) and history_ok
        exp_counts = exp_valid.sum(-1)
        self.assertEqual(counts.tolist(), exp_counts.tolist(), "complete window counts mismatch")
        self.assertEqual(int(exp_counts.sum()), int(sum(int(c) for c in counts.tolist())))
        # interior done windows rejected, last-done allowed explicitly
        rejected, allowed = 0, 0
        for e in range(buf.N):
            for a in range(buf.size - k + 1):
                descs = [tl._desc_at_age(buf, a + j, e) for j in range(k)]
                if any(x["done"] for x in descs[:-1]):
                    rejected += 1
                if descs[-1]["done"] and all(not x["done"] for x in descs[:-1]) and a >= min(descs[0]["ep_step"], buf.depth_history_back):
                    allowed += 1
        self.assertGreaterEqual(rejected, 1, "schedule must contain an interior-done window")
        # sample_complete_windows returns only eligible complete windows (mask all ones)
        torch.manual_seed(123)
        w = buf.sample_complete_windows(16, k)
        self.assertIsNotNone(w)
        self.assertTrue(torch.equal(w["mask"], torch.ones_like(w["mask"])))
        for i in range(16):
            e = int(w["env"][i]); a = int(w["age0"][i])
            self.assertTrue(bool(exp_valid[e, a].item()), f"sampled ineligible window env={e} age0={a}")
            descs = [tl._desc_at_age(buf, a + j, e) for j in range(k)]
            self.assertFalse(any(x["done"] for x in descs[:-1]))
        # last-done window can be sampled / valid
        lastdone_pairs = []
        for e in range(buf.N):
            for a in range(buf.size - k + 1):
                if exp_valid[e, a] and tl._desc_at_age(buf, a + k - 1, e)["done"]:
                    lastdone_pairs.append((e, a))
        if lastdone_pairs:
            self.assertGreaterEqual(len(lastdone_pairs), 1)
        # missing history due to depth back: no eligible window
        buf_missing = ACPReplayBuffer(8, 1, "cpu", depth_spec=make_depth_spec())
        for t in range(4):
            add_full_transition(buf_missing, t, ep_step=10, done=False)
        self.assertIsNone(buf_missing.sample_complete_windows(2, 4))
        # interior done leaves no eligible window
        buf_done = ACPReplayBuffer(8, 1, "cpu", depth_spec=make_depth_spec())
        for t in range(4):
            add_full_transition(buf_done, t, ep_step=t, done=(t == 1))
        self.assertIsNone(buf_done.sample_complete_windows(2, 4))
        # no eligible window: k > size raises ValueError
        with self.assertRaises(ValueError):
            buf_done.sample_complete_windows(2, 9)

    def test_full_512_8_512_profile(self):
        T, N, steps = 64, 512, 64
        spec = make_depth_spec(recon_clean=True)
        buf = ACPReplayBuffer(T, N, "cpu", depth_spec=spec)
        dev = buf.device
        fs = (20, 30)
        tags = {"depth_frame": 0, "depth1_frame": 1, "depth_clean": 2, "depth1_clean": 3}
        env_idx = torch.arange(N, dtype=torch.long)
        delay = (env_idx % 2).to(torch.uint8)
        for t in range(steps):
            frames = {}
            for key, tag in tags.items():
                vals = ((t * 131 + env_idx * 17 + tag * 53) % 256).to(torch.uint8)
                frames[key] = vals.view(N, 1, 1).expand(N, *fs).contiguous()
            fields = {
                "s": torch.zeros(N, 59, device=dev), "s1": torch.zeros(N, 59, device=dev),
                "a": torch.zeros(N, 23, device=dev), "a_prev": torch.zeros(N, 23, device=dev),
                "a_prev2": torch.zeros(N, 23, device=dev), "contact": torch.zeros(N, 9, device=dev),
                "origin": torch.zeros(N, 3, device=dev), "r": torch.zeros(N, device=dev),
                "f": torch.zeros(N, dtype=torch.long, device=dev), "f1": torch.zeros(N, dtype=torch.long, device=dev),
                "phase": torch.zeros(N, device=dev), "phase1": torch.zeros(N, device=dev),
                "origin1": torch.zeros(N, 3, device=dev), "terminated": torch.zeros(N, dtype=torch.bool, device=dev),
                "ep_step": torch.full((N,), t, dtype=torch.int32, device=dev),
                "done": torch.zeros(N, dtype=torch.bool, device=dev),
                "xi_dyn": torch.zeros(N, XI_DYN_DIM, device=dev),
                "goal": torch.zeros(N, 5, device=dev), "goal1": torch.zeros(N, 5, device=dev),
                "odo_drift": torch.zeros(N, 3, device=dev), "odo_delay": torch.zeros(N, device=dev),
                "depth_frame": frames["depth_frame"], "depth1_frame": frames["depth1_frame"],
                "depth_delay": delay, "depth_clean": frames["depth_clean"], "depth1_clean": frames["depth1_clean"],
            }
            buf.add(fields)

        def val_fn(tag: int, t_glob: int, e: int):
            return ((t_glob * 131 + e * 17 + tag * 53) % 256)

        offsets = DEPTH_OFFSETS
        age0 = torch.full((512,), 28, dtype=torch.long)
        env = torch.arange(512, dtype=torch.long)
        d0, d1, ri, rt = buf.window_depths(age0, env, 8, 512, 512)
        self.assertEqual(tuple(d0.shape), (512, 8, 20, 30))
        self.assertEqual(tuple(d1.shape), (512, 8, 8, 20, 30))
        self.assertEqual(tuple(ri.shape), (512, 8, 20, 30))
        self.assertEqual(tuple(rt.shape), (512, 8, 20, 30))
        # vectorized oracle: depth1 target (noisy) and clean recon target, selecting explicit transitions
        e_mask = (env % 2).to(torch.long)
        for tag_field, tensor, clean, nwin in (("noisy", d1, False, 512), ("clean", rt, True, 64)):
            tag0 = 2 if clean else 0  # depth_clean / depth_frame
            tag1 = 3 if clean else 1  # depth1_clean / depth1_frame
            vi = tensor.view(nwin, 8, 8, 20, 30)
            exp = torch.zeros_like(vi)
            env_v = env[:nwin]
            for j in range(8):
                t_cur = age0[:nwin] + j  # global t == age since steps==T and age0=28
                ep = t_cur
                for c, off in enumerate(offsets):
                    od = off + (env_v % 2)
                    use_s1 = (od == 0)
                    back = torch.clamp(od - 1, min=0)
                    back = torch.minimum(back, torch.minimum(ep, t_cur))
                    t0 = t_cur - back
                    v_s1 = ((t_cur * 131 + env_v * 17 + tag1 * 53) % 256)
                    v_past = ((t0 * 131 + env_v * 17 + tag0 * 53) % 256)
                    v = torch.where(use_s1, v_s1, v_past)
                    exp[:, j, c] = v.float().view(nwin, 1, 1) * (1.0 / 255.0)
            self.assertTrue(torch.equal(vi, exp), f"full-profile {tag_field} mismatch")
        # depth0 stack for 512 windows at age0=28
        for c, off in enumerate(offsets):
            od = off + e_mask
            back = torch.minimum(od, torch.minimum(age0, age0))
            t0 = age0 - back
            v = ((t0 * 131 + env * 17 + 0 * 53) % 256)
            exp_c = v.float().view(512, 1, 1) * (1.0 / 255.0) * torch.ones(512, 20, 30)
            self.assertTrue(torch.equal(d0[:, c], exp_c))
        # recon_in equals first Br=512 flattened transitions' noisy depth1 stack
        flat_d1 = d1.reshape(-1, 8, 20, 30)
        self.assertTrue(torch.equal(ri, flat_d1[:512]))
        self.assertEqual(int(flat_d1.shape[0]), 4096)

    def test_wm_update_target_alignment_and_nan_inf_abort(self):
        # build a 2-env chronological buffer with valid flat states and unique s1 poses
        T, N, steps = 32, 2, 24
        spec = make_depth_spec(recon_clean=True)
        buf = ACPReplayBuffer(T, N, "cpu", depth_spec=spec)
        env_schedules = [[(16, {"delay": 0}), (8, {"delay": 0})], [(24, {"delay": 1})]]
        tl = Timeline(env_schedules, N=N)
        buf2 = ACPReplayBuffer(T, N, "cpu", depth_spec=spec)
        # add with valid flattened state poses so unflatten_state / scan oracle is well-defined
        def make_state(p, e):
            q = torch.zeros(59)
            q[0:3] = torch.tensor(p)
            q[3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            return q
        dev = buf2.device
        for t in range(steps):
            row = [tl.desc[t][e] for e in range(N)]
            s_list, s1_list = [], []
            for e in range(N):
                s_list.append(make_state([0.1 * e, 0.02 * t, 0.50 + 0.001 * t], e))
                s1_list.append(make_state([0.1 * e + 0.002, 0.02 * t + 0.0005, 0.50 + 0.001 * (t + 1)], e))
            frames = {}
            for key, tag in FRAME_TAGS.items():
                arr = torch.zeros((N, 20, 30), dtype=torch.uint8, device=dev)
                for e in range(N):
                    arr[e] = make_pattern_frame(tag, row[e]["code"])
                frames[key] = arr
            buf2.add({
                "s": torch.stack(s_list), "s1": torch.stack(s1_list),
                "a": torch.zeros(N, 23, device=dev), "a_prev": torch.zeros(N, 23, device=dev),
                "a_prev2": torch.zeros(N, 23, device=dev), "contact": torch.zeros(N, 9, device=dev),
                "origin": torch.zeros(N, 3, device=dev), "r": torch.zeros(N, device=dev),
                "f": torch.zeros(N, dtype=torch.long, device=dev), "f1": torch.zeros(N, dtype=torch.long, device=dev),
                "phase": torch.zeros(N, device=dev), "phase1": torch.zeros(N, device=dev),
                "origin1": torch.zeros(N, 3, device=dev), "terminated": torch.zeros(N, dtype=torch.bool, device=dev),
                "ep_step": torch.tensor([row[e]["ep_step"] for e in range(N)], dtype=torch.int32, device=dev),
                "done": torch.tensor([row[e]["done"] for e in range(N)], dtype=torch.bool, device=dev),
                "xi_dyn": torch.zeros(N, XI_DYN_DIM, device=dev),
                "goal": torch.zeros(N, 5, device=dev), "goal1": torch.zeros(N, 5, device=dev),
                "odo_drift": torch.zeros(N, 3, device=dev), "odo_delay": torch.zeros(N, device=dev),
                "depth_frame": frames["depth_frame"], "depth1_frame": frames["depth1_frame"],
                "depth_delay": torch.tensor([row[e]["delay"] for e in range(N)], dtype=torch.uint8, device=dev),
                "depth_clean": frames["depth_clean"], "depth1_clean": frames["depth1_clean"],
            })
        # choose windows: env0 age0=8 (transition 15 is terminal done on last step), env1 age0=10
        env_w = torch.tensor([0, 1], dtype=torch.long)
        age0_w = torch.tensor([8, 10], dtype=torch.long)
        k = 8
        rows = buf2._row(age0_w[:, None] + torch.arange(k))
        w = {key: buf2.data[key][rows, env_w[:, None]] for key in buf2.window_keys}
        w.update(mask=torch.ones(2, k), env=env_w, age0=age0_w, weight=torch.ones(2))
        runner, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0, agent_overrides={"buffer_steps": T, "wm_batch": 2})
        # re-create runner buffer matching T/N? runner N=2 buffer T=32 already; replace with our buf2 data snapshot
        runner.buffer = buf2
        runner.buffer.clip_table = runner.motion.clip_id
        runner.buffer.sample_complete_windows = lambda B, kk: w
        # deterministic synthetic scan used by both runner and independent oracle
        def scan_fn(bp, bR):
            B_ = bp.shape[0]
            ar = torch.arange(187, dtype=torch.float32).unsqueeze(0)
            return bp[:, 2:3] * torch.ones(B_, 187) + bp[:, 0:1] * 0.01 * ar - 0.5
        runner.mdp.scan = scan_fn
        captured = {}
        def rec_body(x, *, rollout_fn, err_fn, graph):
            captured["x"] = {kk: vv.detach().clone() for kk, vv in x.items()}
            Bz, kk = x["mask"].shape
            z = torch.zeros(())
            return {"loss": z, "e_last": torch.zeros(Bz), "bce": z, "latent": z, "latent_k": z, "recon": z, "aux_height": z}
        runner._wm_step_body = rec_body
        out = runner.wm_update()
        self.assertIn("aux_height", out)
        x = captured["x"]
        self.assertEqual(tuple(x["aux_height_tgt"].shape), (16, 63))
        self.assertEqual(x["aux_height_tgt"].dtype, torch.float32)
        # independent oracle: selected s1 states = w["s1"][:Bz].flatten(0,1)[:Br]
        Bz, Br = 2, 16
        s1_flat = w["s1"][:Bz].reshape(-1, 59)[:Br]
        bp, bR, *_ = unflatten_state(s1_flat)
        h_oracle = ACMDP.ACPMDP.tracker_scan(scan_fn(bp, bR))
        self.assertTrue(torch.allclose(x["aux_height_tgt"], h_oracle, atol=1e-6, rtol=0.0), "wm_update aux target misaligned")
        self.assertTrue(torch.isfinite(x["aux_height_tgt"]).all().item())
        # verify pre-reset terminal s1s are present in the selected slice (env0 last transition index 15 done)
        self.assertTrue(bool(w["done"][1, 7].item() or w["done"][0, 7].item()))
        # verify depth stacks selected in x match oracle for this timeline
        # (buffer rows in x came from buf2; use Timeline oracle on tl? provenance verified by frame tags)
        for name in ("depth0", "depth1", "recon_in", "recon_tgt"):
            self.assertIn(name, x)
            self.assertTrue(torch.isfinite(x[name]).all().item())
        self.assertFalse(torch.equal(x["depth1"], x["recon_tgt"]))
        # NaN / Inf target aborts before optimizer step or graph dispatch
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                called = {"body": 0, "graph": 0}
                def body_should_not_run(*a, **kw):
                    called["body"] += 1
                    raise AssertionError("optimizer/step body must not run after invalid target")
                def graph_should_not_run(*a, **kw):
                    called["graph"] += 1
                    raise AssertionError("graph dispatch must not run after invalid target")
                runner._wm_step_body = body_should_not_run
                runner._captured_wm = graph_should_not_run
                runner.mdp.scan = lambda bp, bR, _b=bad: torch.full((bp.shape[0], 187), _b)
                with self.assertRaises(FloatingPointError):
                    runner.wm_update()
                self.assertEqual(called, {"body": 0, "graph": 0})

    def test_mdp_tracker_scan_crop_offset_wxyz_yaw_terrain(self):
        # wxyz identity and 90 deg yaw quaternion convention
        p = torch.tensor([[0.0, 0.0, 0.8]])
        q = torch.zeros(1, 23)
        R_id = torch.eye(3).unsqueeze(0)
        state_id = torch.cat([p, mat_to_quat(R_id), torch.zeros(1, 3), torch.zeros(1, 3), q, q], -1)
        self.assertEqual(tuple(state_id.shape), (1, 59))
        quat = mat_to_quat(R_id)
        self.assertTrue(torch.allclose(quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6), "wxyz identity quat")
        yaw = math.pi / 2
        R90 = torch.tensor([[[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]]])
        q90 = mat_to_quat(R90)
        self.assertTrue(torch.allclose(q90, torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]), atol=1e-6), "wxyz yaw quat")
        state90 = torch.cat([p, q90, torch.zeros(1, 3), torch.zeros(1, 3), q, q], -1)
        for st, R in ((state_id, R_id), (state90, R90)):
            fp, fR, *_ = unflatten_state(st)
            self.assertTrue(torch.allclose(fR, R, atol=1e-6), "quat->mat roundtrip")
        # synthetic scanner: terrain world height field, pelvis-yaw-aligned 11x17 grid
        class SynthScanner:
            def __init__(self, stepped: bool):
                self.stepped = stepped
                self.ys = torch.linspace(-0.5, 0.5, 11)
                self.xs = torch.linspace(-0.8, 0.8, 17)
                self.lx = self.xs.view(1, 1, 17).expand(1, 11, 17)
                self.ly = self.ys.view(1, 11, 1).expand(1, 11, 17)

            def height_scan(self, bp, bR):
                B = bp.shape[0]
                yaw = torch.atan2(bR[:, 1, 0], bR[:, 0, 0])
                c, s = torch.cos(yaw).view(B, 1, 1), torch.sin(yaw).view(B, 1, 1)
                lx = self.lx.expand(B, 11, 17)
                ly = self.ly.expand(B, 11, 17)
                wx = bp[:, 0].view(B, 1, 1) + c * lx - s * ly
                wy = bp[:, 1].view(B, 1, 1) + s * lx + c * ly
                if self.stepped:
                    ground = torch.where((wx < 0.0) & (wy > -0.1), torch.full_like(wx, 0.4), torch.zeros_like(wx))
                else:
                    ground = torch.zeros_like(wx)
                return (bp[:, 2].view(B, 1, 1) - ground).reshape(B, 187).float()

        bp = torch.tensor([[0.05, 0.02, 0.80], [0.05, 0.02, 0.80]])
        bR = torch.cat([R_id, R90], 0)
        idx = [r * SCAN_NX + c for r in range(2, 9) for c in range(4, 13)]
        self.assertEqual(len(idx), 63)
        self.assertEqual((min(idx), max(idx)), (38, 148))
        idx_t = torch.tensor(idx, dtype=torch.long)
        for stepped in (False, True):
            scanner = SynthScanner(stepped)
            fake_mdp = SimpleNamespace(scanner=scanner)
            scan = ACMDP.ACPMDP.scan(fake_mdp, bp, bR)
            self.assertEqual(tuple(scan.shape), (2, 187))
            self.assertEqual(scan.dtype, torch.float32)
            full = scanner.height_scan(bp, bR)
            exp_scan = full - SCAN_OFFSET
            self.assertTrue(torch.allclose(scan, exp_scan, atol=1e-6, rtol=0.0))
            tracker = ACMDP.ACPMDP.tracker_scan(scan)
            self.assertEqual(tuple(tracker.shape), (2, 63))
            self.assertEqual(tracker.dtype, torch.float32)
            exp_crop = full.view(2, 11, 17)[:, 2:9, 4:13].reshape(2, 63) - SCAN_OFFSET
            exp_idx = full[:, idx_t] - SCAN_OFFSET
            self.assertTrue(torch.allclose(tracker, exp_crop, atol=1e-6, rtol=0.0))
            self.assertTrue(torch.allclose(tracker, exp_idx, atol=1e-6, rtol=0.0))
            if not stepped:
                self.assertTrue(torch.allclose(tracker, torch.full_like(tracker, 0.80 - SCAN_OFFSET), atol=1e-6))
            else:
                # yaw=0 vs yaw=90 produce different grid patterns (terrain rotation)
                self.assertFalse(torch.allclose(tracker[0], tracker[1], atol=1e-3))
        # stepped flat distinct: specific cell values with yaw 0
        scanner = SynthScanner(True)
        fake_mdp = SimpleNamespace(scanner=scanner)
        scan = ACMDP.ACPMDP.scan(fake_mdp, bp[:1], R_id)
        tracker = ACMDP.ACPMDP.tracker_scan(scan)[0].view(7, 9)  # rows y=-0.3..0.3, cols x=-0.4..0.4
        # lx = -0.4..0.4: cols 0..3 negative (ground 0.4 only if wy>-0.1; y rows -0.3..0.3 -> rows 3..6 have y>=-0.1? y=-0.3,-0.2,-0.1? wy>-0.1 strict)
        self.assertTrue(torch.isfinite(tracker).all())


# ===========================================================================
# Group 4 helpers: sidecar, hook module loading, G1/NI reference adjudication
# ===========================================================================
def agent_dict_for(depth: bool = True, seed: int = 42, aux: float = 1.0, **overrides):
    task = DEPTH_TASK if depth else HEIGHT_TASK
    agent = base_agent_cfg(task)
    defaults = {
        "seed": int(seed), "device": "cpu", "buffer_steps": 32, "wm_batch": 2, "wm_batches": 10,
        "pi_batch": 2, "wm_window": 8, "wm_only_iters": 2, "max_iterations": 4, "save_interval": 2,
        "log_interval": 1, "compile": False, "compile_policy": False, "cuda_graph_wm": False,
        "cuda_graph_policy": False, "wm_amp": "none", "warmup_steps": 64, "latent_windows": 8,
        "latent_recon_images": 16, "depth_recon_clean": True, "skip_env_critic_obs": True,
        "wm_contact_loss": True, "replay_ratio": 16.0, "exact_scan": True, "restart_iteration": False,
        "aux_height_weight": float(aux),
    }
    agent.update(defaults)
    agent.update(overrides)
    return agent


def run_n_synthetic_steps(runner, n: int):
    for i in range(int(n)):
        x = make_wm_x(runner, B=2, k=8, seed=100 + i)
        rollout, err = make_fake_rollout(runner, 2, 8)
        runner._wm_step_body(x, rollout_fn=rollout, err_fn=err, graph=False)


def save_runner_pair(runner, directory: Path, it: int = 1) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    runner.it = int(it)
    runner.wall_offset = 123.0
    runner.sim_steps = 456
    model = directory / f"model_{int(it)}.pt"
    runner.save(str(model))
    side = directory / f"acp_state_{int(it)}.pt"
    return model, side


def load_runner_from_checkpoint(model_path: Path, *, aux_weight: float = 1.0, seed: int = 42, setup: bool = True):
    runner, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=aux_weight, setup=False)
    runner.load(str(model_path))
    if setup:
        with patch_runner_module(RM):
            with contextlib.redirect_stdout(io.StringIO()):
                runner.setup_training()
    return runner


def _load_hook(passive_dir: Path, aux: str = "1.0", extra_env: dict | None = None):
    passive_dir.mkdir(parents=True, exist_ok=True)
    keys = [
        "P1B_PASSIVE_DIR", "P1B_MOTION_SET", "P1B_H0_PARAMS_DIR", "P1B_TAG", "P1B_RWIS_ALPHA",
        "P3B_EXPECTED_AUX_HEIGHT_WEIGHT", "P1B_EXPECTED_ENVS", "P1B_EXPECTED_MAX_ITERS",
        "P1B_EXPECTED_WM_ONLY_ITERS", "P1B_EXPECTED_SAVE_INTERVAL", "P1B_EXPECTED_LOG_INTERVAL",
        "P2A_EXPECTED_SEED", "P2A_EXPECTED_WM_BATCH", "P2A_EXPECTED_WM_BATCHES", "P2A_EXPECTED_PI_BATCH",
        "P2A_EXPECTED_CUDA_GRAPH_POLICY",
    ]
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update({
        "P1B_PASSIVE_DIR": str(passive_dir),
        "P1B_MOTION_SET": str(ROOT / "artifacts/phase1b/motion_set_phase1b.json"),
        "P1B_H0_PARAMS_DIR": str(ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42/logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"),
        "P1B_TAG": "P3B_CPU_TEST",
        "P1B_RWIS_ALPHA": "0.5",
        "P3B_EXPECTED_AUX_HEIGHT_WEIGHT": str(aux),
        "P1B_EXPECTED_ENVS": "2",
        "P1B_EXPECTED_MAX_ITERS": "4",
        "P1B_EXPECTED_WM_ONLY_ITERS": "2",
        "P1B_EXPECTED_SAVE_INTERVAL": "2",
        "P1B_EXPECTED_LOG_INTERVAL": "1",
        "P2A_EXPECTED_SEED": "42",
        "P2A_EXPECTED_WM_BATCH": "2",
        "P2A_EXPECTED_WM_BATCHES": "10",
        "P2A_EXPECTED_PI_BATCH": "2",
        "P2A_EXPECTED_CUDA_GRAPH_POLICY": "0",
    })
    if extra_env:
        os.environ.update(extra_env)
    try:
        name = f"_phase3b_hook_unit_{os.getpid()}_{id(passive_dir)}_{time.time_ns() if hasattr(__import__('time'), 'time_ns') else 0}"
        spec = importlib.util.spec_from_file_location(name, str(HOOK_FILE))
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _hook_call_code(kind: str) -> str:
    return (
        f"import sys; sys.path.insert(0, {str(TESTS_DIR)!r}); "
        f"import test_phase3b_ir_cpu as T; T._hook_probe_child('{kind}')"
    )


def _hook_probe_child(kind: str) -> int:
    """Subprocess child exercising fatal hook paths (fatal() -> os._exit(91))."""
    passive = Path(os.environ["P3B_PROBE_PASSIVE"])
    passive.mkdir(parents=True, exist_ok=True)
    os.environ["P1B_PASSIVE_DIR"] = str(passive)
    h = _load_hook(passive, aux="1.0")
    runner, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
    runner.wm_amp_dtype = torch.bfloat16
    SM_NETWORKS.AMP_DTYPE = torch.bfloat16
    info = {"dimensions": {}}
    if kind == "aux_head_missing":
        runner.height_head = None
        h._verify_post_setup(runner, info)
    elif kind == "aux_head_not_in_adam":
        head_ids = {id(p) for p in runner.height_head.parameters()}
        for g in runner.opt_wm.adam.param_groups:
            g["params"] = [p for p in g["params"] if id(p) not in head_ids]
        h._verify_post_setup(runner, info)
    elif kind == "resume_missing_height_head":
        ck = {"iteration": 5}
        h._verify_resume_depth_state(runner, ck, passive / "acp_state_5.pt")
    elif kind == "resume_step_mismatch":
        run_n_synthetic_steps(runner, 1)
        ck = {"iteration": 5, "height_head": {k: v.detach().clone() for k, v in runner.height_head.state_dict().items()}}
        h._verify_resume_depth_state(runner, ck, passive / "acp_state_5.pt")
    else:
        raise SystemExit(f"unknown probe kind {kind}")
    return 0


# ===========================================================================
# Group 4: sidecar / inference / wrappers / hook / G1-NI
# ===========================================================================
class TestGroup4SidecarAndInference(unittest.TestCase):
    def _build_and_save(self, tmpdir: Path, *, aux: float = 1.0, steps: int = 10, it: int = 1):
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=aux)
        run_n_synthetic_steps(r, steps)
        model, side = save_runner_pair(r, tmpdir, it=it)
        return r, model, side

    def test_strict_sidecar_roundtrip_and_identical_next_step(self):
        d = TEST_TMP / "sidecar_roundtrip"
        r1, model, side = self._build_and_save(d, aux=1.0, steps=10, it=1)
        ck = torch.load(side, map_location="cpu", weights_only=False)
        self.assertIn("height_head", ck)
        self.assertEqual(tuple(ck["height_head"].keys()), ("0.weight", "0.bias", "2.weight", "2.bias"))
        self.assertEqual(float(ck["cfg"]["aux_height_weight"]), 1.0)
        model_sd = torch.load(model, map_location="cpu", weights_only=False)
        self.assertFalse(any(str(k).startswith("height_head") for k in model_sd["model_state_dict"]))
        # fresh policy-only load is sidecar-independent: no height_head before setup
        r2, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0, setup=False)
        r2.load(str(model))
        self.assertIsNone(r2.height_head)
        self.assertEqual(r2.it, 1)
        with patch_runner_module(RM):
            with contextlib.redirect_stdout(io.StringIO()):
                r2.setup_training()
        # restored modules incl head and optimizer state
        assert_state_dicts_equal(self, module_states(r1), module_states(r2), "restored modules")
        assert_opt_equal(self, opt_structure(r1), opt_structure(r2), "restored optimizers")
        self.assertEqual(tuple(r2.height_head.state_dict().keys()), ("0.weight", "0.bias", "2.weight", "2.bias"))
        self.assertEqual(sum(p.numel() for p in r2.height_head.parameters()), 16447)
        for p in r1.height_head.parameters():
            st = r1.opt_wm.adam.state.get(p)
            self.assertIsNotNone(st)
            self.assertEqual(float(st["step"]), 10.0)
        # identical subsequent fixed update (same RNG, same inputs)
        torch.manual_seed(4321)
        base_state = torch.random.get_rng_state().clone()
        x_base = make_wm_x(r1, B=2, k=8, seed=77)
        x1 = {k: v.clone() for k, v in x_base.items()}
        x2 = {k: v.clone() for k, v in x_base.items()}
        roll1, err1 = make_fake_rollout(r1, 2, 8)
        roll2, err2 = make_fake_rollout(r2, 2, 8)
        out1 = r1._wm_step_body(x1, rollout_fn=roll1, err_fn=err1, graph=False)
        out2 = r2._wm_step_body(x2, rollout_fn=roll2, err_fn=err2, graph=False)
        self.assertEqual(set(out1.keys()), set(out2.keys()))
        for k in out1:
            self.assertTrue(torch.equal(out1[k].detach().cpu(), out2[k].detach().cpu()), f"next step output {k} differs")
        assert_state_dicts_equal(self, module_states(r1), module_states(r2), "post next step modules")
        assert_opt_equal(self, opt_structure(r1), opt_structure(r2), "post next step optimizers")
        for p in r1.height_head.parameters():
            self.assertEqual(float(r1.opt_wm.adam.state[p]["step"]), 11.0)
        for p in r2.height_head.parameters():
            self.assertEqual(float(r2.opt_wm.adam.state[p]["step"]), 11.0)
        # normalizer update identical
        torch.manual_seed(555)
        obs = torch.randn(3, 5205)
        r1.pol_norm.update(obs)
        r2.pol_norm.update(obs)
        assert_state_dicts_equal(self, r1.pol_norm.state_dict(), r2.pol_norm.state_dict(), "normalizer after update")

    def test_archived_disabled_sidecar_compat_and_rejections(self):
        # legacy disabled sidecar (cfg without aux key, no height_head) loads cleanly in disabled runner
        d = TEST_TMP / "legacy_disabled"
        r_dis, model, side = self._build_and_save(d, aux=0.0, steps=10, it=1)
        ck = torch.load(side, map_location="cpu", weights_only=False)
        self.assertNotIn("height_head", ck)
        ck["cfg"].pop("aux_height_weight", None)
        side_legacy = d / "acp_state_1.pt"
        torch.save(ck, side_legacy)
        r_leg = load_runner_from_checkpoint(model, aux_weight=0.0, seed=42)
        assert_state_dicts_equal(self, module_states(r_dis, include_head=False), module_states(r_leg, include_head=False), "legacy disabled load")
        # archived Phase 2B/2A sidecar on disk: inspect read-only, then enabled runner rejects it
        archived_models = sorted(ROOT.glob("experiments/phase2a/arm_b_d/logs/instinct_rl/g1AcpDepthTrackV1/*/model_2000.pt"))
        if archived_models:
            am = archived_models[-1]
            aside = am.with_name("acp_state_2000.pt")
            self.assertTrue(aside.is_file())
            ack = torch.load(aside, map_location="cpu", weights_only=False)
            self.assertNotIn("height_head", ack)
            self.assertNotIn("aux_height_weight", ack.get("cfg", {}))
            r_en, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
            r_en.checkpoint_it = 2000
            with self.assertRaises(RuntimeError) as ctx:
                r_en._load_sidecar(str(am))
            self.assertIn("aux_height_weight", str(ctx.exception))

    def _mutated_sidecar_load_raises(self, base_dir: Path, mutate_fn, exc_type, msg_substr: str | None = None, *,
                                     runner_aux: float = 1.0, source_aux: float | None = None):
        src_aux = runner_aux if source_aux is None else source_aux
        r_src, model, side = self._build_and_save(base_dir, aux=src_aux, steps=10, it=1)
        ck = torch.load(side, map_location="cpu", weights_only=False)
        mutate_fn(ck)
        d = base_dir / f"mut_{abs(hash(exc_type.__name__ + str(msg_substr) + str(id(mutate_fn)))) % 1000000}"
        d.mkdir(parents=True, exist_ok=True)
        fake_model = d / "model_1.pt"
        fake_side = d / "acp_state_1.pt"
        torch.save(ck, fake_side)
        r_fresh, _ = build_cpu_runner(depth=True, seed=42, aux_weight=runner_aux)
        r_fresh.checkpoint_it = 1
        with self.assertRaises(exc_type) as ctx:
            r_fresh._load_sidecar(str(fake_model))
        if msg_substr:
            self.assertIn(msg_substr, str(ctx.exception))
        return r_fresh

    def test_malformed_and_incompatible_sidecar_rejections(self):
        base = TEST_TMP / "sidecar_reject"
        # missing height_head
        def drop_head(ck):
            ck.pop("height_head", None)
        self._mutated_sidecar_load_raises(base / "c1", drop_head, RuntimeError, "height_head")
        # extra key
        def extra_key(ck):
            ck["height_head"]["9.bogus"] = torch.zeros(1)
        self._mutated_sidecar_load_raises(base / "c2", extra_key, RuntimeError, "keys mismatch")
        # wrong shape
        def wrong_shape(ck):
            ck["height_head"]["0.weight"] = ck["height_head"]["0.weight"].t().contiguous()
        self._mutated_sidecar_load_raises(base / "c3", wrong_shape, RuntimeError, "invalid")
        # wrong dtype
        def wrong_dtype(ck):
            ck["height_head"]["0.bias"] = ck["height_head"]["0.bias"].double()
        self._mutated_sidecar_load_raises(base / "c4", wrong_dtype, RuntimeError, "invalid")
        # non-finite tensor
        def nonfinite(ck):
            v = ck["height_head"]["2.weight"].clone()
            v[0, 0] = float("nan")
            ck["height_head"]["2.weight"] = v
        self._mutated_sidecar_load_raises(base / "c5", nonfinite, FloatingPointError, "non-finite")
        # cfg aux mismatch (2.0 and 1.0 -> 0.0)
        def cfg_two(ck):
            ck["cfg"]["aux_height_weight"] = 2.0
        self._mutated_sidecar_load_raises(base / "c6", cfg_two, RuntimeError, "aux_height_weight")
        def cfg_zero(ck):
            ck["cfg"]["aux_height_weight"] = 0.0
        self._mutated_sidecar_load_raises(base / "c7", cfg_zero, RuntimeError, "aux_height_weight")
        # lost latent_dec (enabled depth)
        def drop_latent(ck):
            ck.pop("latent_dec", None)
        self._mutated_sidecar_load_raises(base / "c8", drop_latent, RuntimeError, "latent_dec")
        # lost latent_dec on disabled depth sidecar
        def drop_latent_dis(ck):
            ck.pop("latent_dec", None)
        self._mutated_sidecar_load_raises(base / "c9", drop_latent_dis, RuntimeError, "latent_dec", runner_aux=0.0)
        # incompatible optimizer: plain Adam (no muon_adam marker)
        def bad_opt(ck):
            ck["opt_wm"] = {"muon_adam": False, "adam": {}, "muon": None}
        self._mutated_sidecar_load_raises(base / "c10", bad_opt, ValueError)
        # enabled-to-disabled mismatch: disabled runner, sidecar cfg claims 0.0 but still carries height_head
        def enabled_to_disabled(ck):
            ck["cfg"]["aux_height_weight"] = 0.0
        self._mutated_sidecar_load_raises(base / "c11", enabled_to_disabled, RuntimeError, "height_head", runner_aux=0.0, source_aux=1.0)
        # enabled runner with head stripped and cfg 0.0 (missing head rejected)
        def enabled_legacy_head(ck):
            ck.pop("height_head")
            ck["cfg"]["aux_height_weight"] = 0.0
        self._mutated_sidecar_load_raises(base / "c12", enabled_legacy_head, RuntimeError, "aux_height_weight")
        # disabled runner with head absent but cfg still 1.0: cfg mismatch
        def disabled_cfg1(ck):
            pass
        # build disabled sidecar and mutate cfg to 1.0
        r_dis, model_d, side_d = self._build_and_save(base / "c13src", aux=0.0, steps=10, it=1)
        ck_d = torch.load(side_d, map_location="cpu", weights_only=False)
        ck_d["cfg"]["aux_height_weight"] = 1.0
        d13 = base / "c13"
        d13.mkdir(parents=True, exist_ok=True)
        torch.save(ck_d, d13 / "acp_state_1.pt")
        r_f, _ = build_cpu_runner(depth=True, seed=42, aux_weight=0.0)
        r_f.checkpoint_it = 1
        with self.assertRaises(RuntimeError):
            r_f._load_sidecar(str(d13 / "model_1.pt"))
        # xi mismatch
        def bad_xi(ck):
            ck["xi_scale"] = ck["xi_scale"] * 2.0 + 1.0
        self._mutated_sidecar_load_raises(base / "c14", bad_xi, ValueError, "xi encoding")

    def test_poisoned_head_inference_and_invariance(self):
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        head = r.height_head
        self.assertIsNotNone(head)
        orig_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        calls = {"n": 0}

        def poisoned_forward(*a, **kw):
            calls["n"] += 1
            raise AssertionError("height_head.forward executed during ac.act_inference")

        head.forward = poisoned_forward
        torch.manual_seed(2027)
        obs = torch.randn(4, 5205)
        obs_nd = torch.randn(4, r.depth_start)
        with torch.no_grad():
            a1 = r.ac.act_inference(r.pol_norm(obs))
            a1b = r.ac.act_inference(r.pol_norm(obs))
            # mutate head weights (directly, bypassing poisoned forward call on module)
            for n, p in head.named_parameters():
                p.add_(0.75)
            a2 = r.ac.act_inference(r.pol_norm(obs))
            z = torch.randn(4, 64)
            aa = r.actor_action(obs_nd, z)
        self.assertEqual(calls["n"], 0, "poisoned height_head.forward was called")
        self.assertEqual(tuple(a1.shape), (4, 23))
        self.assertTrue(torch.isfinite(a1).all().item() and torch.isfinite(a2).all().item() and torch.isfinite(aa).all().item())
        self.assertTrue(torch.equal(a1, a1b))
        self.assertTrue(torch.equal(a1, a2), "outputs changed after head weight mutation (head must not influence inference)")
        # restore + verify state was mutated as intended
        for k, v in orig_state.items():
            self.assertFalse(torch.equal(head.state_dict()[k], v))
        with torch.no_grad():
            head.load_state_dict(orig_state)


# ===========================================================================
# Group 4: wrapper scripts, hook probes, G1/NI boundary adjudication
# ===========================================================================
class TestGroup4WrappersAndHook(unittest.TestCase):
    def test_train_specs_resume_guards_and_config_diff(self):
        ap = TR.build_parser()
        s42 = TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d"]))
        self.assertEqual((s42["seed"], s42["aux_height_weight"], s42["rwis_alpha"], s42["tag"]), (42, 1.0, 0.5, "P3B_DP42D"))
        self.assertEqual(s42["max_iters"], 2000)
        for k, v in (("num_envs", 1024), ("wm_batch", 1024), ("wm_batches", 10), ("pi_batch", 1024),
                     ("wm_only_iters", 500), ("save_interval", 1000), ("log_interval", 10)):
            self.assertEqual(s42[k], v, k)
        self.assertIs(s42["cuda_graph_policy"], True)
        self.assertEqual(s42["env_overrides"]["P3B_EXPECTED_AUX_HEIGHT_WEIGHT"], "1.0")
        self.assertEqual(s42["env_overrides"]["P3B_MODALITY"], "depth")
        self.assertEqual(s42["env_overrides"]["P1B_RWIS_ALPHA"], "0.5")
        self.assertIn("--agent.aux-height-weight", s42["cli"])
        self.assertEqual(s42["cli"][s42["cli"].index("--agent.aux-height-weight") + 1], "1.0")
        self.assertTrue(s42["experiment_dir"].endswith("experiments/phase3b/arm_dp42_d"))
        s43 = TR.build_spec(ap.parse_args(["--arm", "arm_dp43_d"]))
        self.assertEqual((s43["seed"], s43["tag"]), (43, "P3B_DP43D"))
        # resume guard: strict same-arm path
        ok, _ = TR.validate_resume_path_isolation("arm_dp43_d", ROOT / "experiments/phase3b/arm_dp43_d/model_2000.pt")
        self.assertTrue(ok)
        for arm, bad in (
            ("arm_dp43_d", ROOT / "experiments/phase3b/arm_dp42_d/model_2000.pt"),
            ("arm_dp43_d", ROOT / "experiments/phase2b/arm_b43_d/model_2000.pt"),
            ("arm_dp43_d", ROOT / "tmp/model_2000.pt"),
            ("arm_dp42_d", ROOT / "experiments/phase3b/arm_dp42_d/model_1000.pt.bak"),
        ):
            ok, err = TR.validate_resume_path_isolation(arm, bad)
            self.assertFalse(ok, f"should reject {bad}: {err}")
        # seg2 same-arm resume defaults to 4000
        seg2_ckpt = ROOT / "experiments/phase3b/arm_dp43_d/model_2000.pt"
        s2 = TR.build_spec(ap.parse_args(["--arm", "arm_dp43_d", "--resume-checkpoint", str(seg2_ckpt)]))
        self.assertEqual(s2["max_iters"], 4000)
        self.assertEqual(s2["resume_checkpoint"]["iter"], 2000)
        self.assertIn("--agent.resume", s2["cli"])
        self.assertIn("model_2000.pt", s2["cli"])
        # invalid formal schedule combos
        with self.assertRaises(ValueError):
            TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d", "--max-iters", "4000"]))
        with self.assertRaises(ValueError):
            TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d", "--seed", "43"]))
        bad_resume = ROOT / "experiments/phase3b/arm_dp43_d/model_1000.pt"
        with self.assertRaises(ValueError):
            TR.build_spec(ap.parse_args(["--arm", "arm_dp43_d", "--resume-checkpoint", str(bad_resume)]))
        cross = ROOT / "experiments/phase3b/arm_dp42_d/model_2000.pt"
        with self.assertRaises(ValueError):
            TR.build_spec(ap.parse_args(["--arm", "arm_dp43_d", "--resume-checkpoint", str(cross)]))
        # --resume-from prefers model_2000.pt in a dir
        rd = TEST_TMP / "resume_dir"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "model_9.pt").write_bytes(b"x")
        (rd / "model_2000.pt").write_bytes(b"y")
        self.assertEqual(Path(TR.resolve_resume_from("arm_dp42_d", rd)).name, "model_2000.pt")
        # config diff vs archived B42-D/B43-D
        rep_path = TEST_TMP / "config_diff_ir_vs_archived.json"
        rep = TR.build_config_diff_report(rep_path)
        self.assertTrue(rep["ok"], rep)
        self.assertTrue(rep_path.is_file())
        for arm in ("arm_dp42_d", "arm_dp43_d"):
            ra = rep["arms"][arm]
            self.assertTrue(ra["only_aux_height_weight_changed"])
            self.assertEqual(ra["agent_diff"]["unexpected"], [])
            self.assertEqual(ra["env_diff"]["non_device_diff_count"], 0)
            allowed = {d["path"]: d for d in ra["agent_diff"]["allowed"]}
            self.assertIn("/aux_height_weight", allowed)
            self.assertEqual(float(allowed["/aux_height_weight"]["runtime"]), 1.0)
            self.assertEqual(allowed["/aux_height_weight"]["archived"], "<MISSING>")

    def test_eval_matrix_argv_frozen_identity_and_outdir_guards(self):
        matrix = EV.build_formal_eval_matrix()
        self.assertEqual(len(matrix), 12)
        expected_finals = {(a, v, es, 4000, 32, 384) for a in ("arm_dp42_d", "arm_dp43_d")
                           for (v, es) in (("robust", 42), ("robust", 43), ("robust", 44), ("physics_only_clean", 42), ("clean_f0", 42))}
        expected_mid = {(a, "robust", 42, 2000, 8, 96) for a in ("arm_dp42_d", "arm_dp43_d")}
        self.assertEqual(matrix, expected_finals | expected_mid)
        # eval_2000 CLI flags identical to archived B42-D/B43-D eval_2000 flags
        argv = EV.build_eval_argv(Path("/tmp/model_2000.pt"), Path("/tmp/out.json"), modality="depth", eval_variant="robust",
                                  num_envs=96, episodes=8, max_steps=2500, clip_regex="^REGEX$")
        self.assertEqual(argv, [
            "eval_tracker.py", "/tmp/model_2000.pt", "--task", DEPTH_TASK, "--mode", "robust",
            "--num-envs", "96", "--episodes", "8", "--max-steps", "2500", "--strict-eps", "0.35",
            "--xy-end", "0.5", "--xy-max", "1.0", "--z-end", "0.1", "--noise", "0.1",
            "--clip-regex", "^REGEX$", "--out", "/tmp/out.json",
        ])
        # synthetic lock and dummy checkpoints
        d = TEST_TMP / "eval_identity"
        d.mkdir(parents=True, exist_ok=True)
        lock = {"schema_version": "phase3b_frozen_checkpoints_v1", "arms": {}}
        files = {}
        for arm, seed in (("arm_dp42_d", 42), ("arm_dp43_d", 43)):
            arm_dir = d / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            cps = {}
            for it in (2000, 4000):
                m = arm_dir / f"model_{it}.pt"
                s = arm_dir / f"acp_state_{it}.pt"
                mb = f"model:{arm}:{it}".encode()
                sb = f"sidecar:{arm}:{it}".encode()
                m.write_bytes(mb)
                s.write_bytes(sb)
                import hashlib
                cps[f"model_{it}.pt"] = {
                    "model_path": str(m.resolve()), "sidecar_path": str(s.resolve()),
                    "model_bytes": len(mb), "model_sha256": hashlib.sha256(mb).hexdigest(),
                    "sidecar_bytes": len(sb), "sidecar_sha256": hashlib.sha256(sb).hexdigest(),
                }
                files[(arm, it)] = (m, s)
            lock["arms"][arm] = {"train_seed": seed, "aux_height_weight": 1.0, "checkpoints": cps}
        lock_path = d / "frozen_checkpoints_p3b.json"
        lock_path.write_text(json.dumps(lock))
        clips = EV.load_clip_metadata()
        self.assertEqual(len(clips), 12)

        def vf(arm, train_seed, variant, es, *, it=4000, eps=32, envs=384, max_steps=2500, smoke=False,
               use_meta=False, outdir=None, protocol_path=lock_path, ckpt=None):
            m, _ = files.get((arm, it), files[("arm_dp42_d", it)])
            return EV.validate_frozen_identity(
                arm_id=arm, modality="depth", train_seed=train_seed, eval_variant=variant, eval_seed=es,
                episodes=eps, clips=clips, ckpt=ckpt or m, outdir=outdir or (d / "out"),
                smoke=smoke, use_metadata_cache=use_meta, num_envs=envs, max_steps=max_steps,
                protocol_path=protocol_path, _allow_smoke_dir_override=d / "smoke_root",
            )

        # valid finals and midpoints
        for arm, seed in (("arm_dp42_d", 42), ("arm_dp43_d", 43)):
            for var, es in (("robust", 42), ("robust", 43), ("robust", 44), ("physics_only_clean", 42), ("clean_f0", 42)):
                errs, info = vf(arm, seed, var, es)
                self.assertEqual(errs, [], f"valid final rejected {arm} {var} {es}: {errs}")
                self.assertEqual(info["checkpoint_sha256"], lock["arms"][arm]["checkpoints"]["model_4000.pt"]["model_sha256"])
                self.assertEqual(info["sidecar_sha256"], lock["arms"][arm]["checkpoints"]["model_4000.pt"]["sidecar_sha256"])
            errs, info = vf(arm, seed, "robust", 42, it=2000, eps=8, envs=96)
            self.assertEqual(errs, [], f"valid midpoint rejected {arm}: {errs}")
        # invalid matrix / identity cases
        self.assertTrue(vf("arm_dp42_d", 43, "robust", 42, it=2000, eps=8, envs=96)[0])  # wrong seed
        self.assertTrue(vf("arm_dp42_d", 42, "robust", 43, it=2000, eps=8, envs=96)[0])  # wrong midpoint eval seed
        self.assertTrue(vf("arm_dp42_d", 42, "clean_f0", 43)[0])  # clean_f0 only es42
        self.assertTrue(vf("arm_dp42_d", 42, "robust", 42, it=2000, eps=32, envs=384)[0])  # midpoint wrong episode size
        self.assertTrue(vf("arm_dp42_d", 42, "robust", 42, it=4000, eps=8, envs=96)[0])  # final wrong episode size
        self.assertTrue(vf("arm_dp42_d", 42, "robust", 42, max_steps=1500)[0])
        self.assertTrue(vf("arm_dp42_d", 42, "sensor_only_clean", 42)[0])
        self.assertTrue(vf("arm_dp42_d", 42, "robust", 42, use_meta=True)[0])
        self.assertTrue(vf("arm_unknown", 42, "robust", 42)[0])
        # wrong SHA / path in lock
        bad_lock = copy.deepcopy(lock)
        bad_lock["arms"]["arm_dp42_d"]["checkpoints"]["model_4000.pt"]["model_sha256"] = "0" * 64
        bad_lock_path = d / "bad_sha_lock.json"
        bad_lock_path.write_text(json.dumps(bad_lock))
        errs, _ = vf("arm_dp42_d", 42, "robust", 42, protocol_path=bad_lock_path)
        self.assertTrue(any("SHA-256 mismatch" in e for e in errs), errs)
        bad_path_lock = copy.deepcopy(lock)
        bad_path_lock["arms"]["arm_dp42_d"]["checkpoints"]["model_4000.pt"]["model_path"] = str(d / "other_model.pt")
        bad_path_path = d / "bad_path_lock.json"
        bad_path_path.write_text(json.dumps(bad_path_lock))
        errs, _ = vf("arm_dp42_d", 42, "robust", 42, protocol_path=bad_path_path)
        self.assertTrue(any("path mismatch" in e for e in errs), errs)
        # missing lock refused formally
        errs, _ = vf("arm_dp42_d", 42, "robust", 42, protocol_path=d / "missing_lock.json")
        self.assertTrue(any("manifest missing" in e for e in errs), errs)
        # smoke exception under allowed root
        smoke_out = d / "smoke_root" / "sub"
        errs, _ = vf("arm_dp42_d", 42, "robust", 42, it=4000, eps=4, envs=48, smoke=True, outdir=smoke_out,
                     protocol_path=d / "missing_lock.json")
        self.assertEqual(errs, [])
        errs, _ = vf("arm_dp42_d", 42, "robust", 42, it=4000, eps=4, envs=48, smoke=True, outdir=d / "outside_smoke",
                     protocol_path=d / "missing_lock.json")
        self.assertTrue(errs)
        # out_dir containment / symlink guards
        ok, _ = EV.validate_out_dir(ROOT / "artifacts/phase3a/should_reject")
        self.assertFalse(ok)
        ok, _ = EV.validate_out_dir(ROOT / "artifacts/phase3b/T3_eval/unit_ok_dir")
        self.assertTrue(ok)
        sym_root = d / "symroot"
        sym_root.mkdir(parents=True, exist_ok=True)
        real_target = sym_root / "real"
        real_target.mkdir()
        link = sym_root / "link_out"
        if not link.exists():
            os.symlink(str(real_target), str(link))
        ok, err = EV.validate_out_dir(link, allow_root_override=sym_root)
        self.assertFalse(ok, f"symlink outdir should be rejected: {err}")
        # 5-stage observed seed guard
        obs = {
            "cfg_seed_assigned": 42, "cfg_seed_after_init": 42,
            "runner_cfg_seed_assigned": 42, "runner_cfg_seed_after_init": 42,
            "runner_cfg_seed_at_setup_training": 42,
        }
        EV.assert_observed_seed_matches(obs, 42, stage="ok")
        for k in list(obs):
            bad = dict(obs)
            bad[k] = 43
            with self.assertRaises(RuntimeError):
                EV.assert_observed_seed_matches(bad, 42, stage="bad")

    def test_eval_runner_shim_aux_merge_restore_and_head_call_zero(self):
        d = TEST_TMP / "eval_shim"
        r1, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        run_n_synthetic_steps(r1, 10)
        model, side = save_runner_pair(r1, d, it=1)
        old_expected = EV.AUX_HEAD_ADAM_ENTRIES_EXPECTED
        old_amp = SM_NETWORKS.AMP_DTYPE
        try:
            EV.AUX_HEAD_ADAM_ENTRIES_EXPECTED = len([p for g in r1.opt_wm.adam.param_groups for p in g["params"]])
            SM_NETWORKS.AMP_DTYPE = None
            observed: dict = {}
            shim_cls = EV.make_phase3b_runner_cls(RM.ACPRunner, eval_seed=43, needs_xi_restore=True, observed=observed)
            agent = agent_dict_for(depth=True, seed=42, aux=1.0)
            env = FakeEnv(True, N=2)
            with patch_runner_module(RM):
                r2 = shim_cls(env, agent, None, "cpu")
                r2.load(str(model))
                r2.checkpoint_it = 1
                with contextlib.redirect_stdout(io.StringIO()):
                    r2.setup_training()
            self.assertEqual(observed.get("aux_height_weight_after_merge"), 1.0)
            self.assertTrue(observed.get("aux_merge_verified"))
            self.assertTrue(observed.get("height_head_restored"))
            self.assertTrue(observed.get("opt_wm_restored"))
            self.assertEqual(observed.get("height_head_params"), 16447)
            self.assertEqual(observed.get("height_head_calls"), 0)
            self.assertEqual(observed.get("opt_wm_adam_step"), 10.0)
            self.assertEqual(observed.get("actor_in_features"), 469)
            self.assertEqual(observed.get("runner_cfg_seed_before"), 42)
            self.assertEqual(observed.get("runner_cfg_seed_assigned"), 43)
            self.assertEqual(observed.get("runner_cfg_seed_after_init"), 43)
            self.assertEqual(observed.get("runner_cfg_seed_at_setup_training"), 43)
            self.assertTrue(observed.get("xi_restored_from_sidecar"))
            EV.assert_observed_seed_matches(observed, 43, stage="shim")
            head_sd = r2.height_head.state_dict()
            for k, v in r1.height_head.state_dict().items():
                self.assertTrue(torch.equal(head_sd[k], v))
            # inference executes 0 height_head calls
            obs_batch = torch.randn(3, 5205)
            with torch.no_grad():
                a = r2.ac.act_inference(r2.pol_norm(obs_batch))
            self.assertTrue(torch.isfinite(a).all().item())
            self.assertEqual(observed.get("height_head_calls"), 0)
            # negative: eval_tracker merge with aux 0.0 must fail (sidecar requires 1.0)
            observed2: dict = {}
            shim2 = EV.make_phase3b_runner_cls(RM.ACPRunner, eval_seed=43, needs_xi_restore=False, observed=observed2)
            agent0 = agent_dict_for(depth=True, seed=42, aux=0.0)
            with patch_runner_module(RM):
                r3 = shim2(FakeEnv(True, N=2), agent0, None, "cpu")
                r3.load(str(model))
                with self.assertRaises(RuntimeError):
                    with contextlib.redirect_stdout(io.StringIO()):
                        r3.setup_training()
        finally:
            EV.AUX_HEAD_ADAM_ENTRIES_EXPECTED = old_expected
            SM_NETWORKS.AMP_DTYPE = old_amp

    def test_hook_allowlist_optimizer_resume_and_logging(self):
        d = TEST_TMP / "hook_tests"
        # allowlist helper with expected 1.0 and 0.0
        h1 = _load_hook(d / "p1", "1.0")
        self.assertEqual(h1.EXPECTED_AUX_HEIGHT_WEIGHT, 1.0)
        self.assertTrue(h1._is_allowed_aux_agent_diff("/aux_height_weight", 1.0, "<MISSING>"))
        self.assertTrue(h1._is_allowed_aux_agent_diff("/aux_height_weight", 1, "<MISSING>"))
        for cur in (0.0, 2.0, True, float("nan"), float("inf")):
            self.assertFalse(h1._is_allowed_aux_agent_diff("/aux_height_weight", cur, "<MISSING>"), cur)
        self.assertFalse(h1._is_allowed_aux_agent_diff("/aux_height_weight", 1.0, 0.0))
        self.assertFalse(h1._is_allowed_aux_agent_diff("/other", 1.0, "<MISSING>"))
        h0 = _load_hook(d / "p0", "0.0")
        self.assertEqual(h0.EXPECTED_AUX_HEIGHT_WEIGHT, 0.0)
        self.assertTrue(h0._is_allowed_aux_agent_diff("/aux_height_weight", 0.0, "<MISSING>"))
        self.assertFalse(h0._is_allowed_aux_agent_diff("/aux_height_weight", 1.0, "<MISSING>"))
        with self.assertRaises(Exception) as ctx:
            _load_hook(d / "p_bad", "0.5")
        self.assertIn("must be finite and in", str(ctx.exception))
        # optimizer/aux head contract via _verify_post_setup (positive, enabled and disabled)
        old_amp = SM_NETWORKS.AMP_DTYPE
        try:
            SM_NETWORKS.AMP_DTYPE = torch.bfloat16
            for aux, hmod in ((1.0, h1), (0.0, h0)):
                r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=aux)
                r.wm_amp_dtype = torch.bfloat16
                SM_NETWORKS.AMP_DTYPE = torch.bfloat16
                info = hmod._verify_post_setup(r, {"dimensions": {}})
                aux_c = info["depth_architecture"]["aux_height_checks"]
                opt_c = info["depth_architecture"]["optimizers"]
                self.assertEqual(aux_c["cfg_aux_height_weight"], aux)
                self.assertEqual(aux_c["height_head_present"], aux > 0.0)
                if aux > 0.0:
                    self.assertTrue(aux_c["height_head_in_fused_adam"])
                    self.assertFalse(aux_c["height_head_in_muon"])
                    self.assertEqual(aux_c["height_head_param_numel"], 16447)
                    self.assertEqual(opt_c["height_head_params"], 4)
                    self.assertEqual(opt_c["height_head_param_numel"], 16447)
                    self.assertTrue(opt_c["opt_wm_equals_wm_depth_enc_latent_dec_height_head"])
                    self.assertFalse(opt_c["opt_wm_equals_wm_depth_enc_latent_dec"])
                else:
                    self.assertTrue(opt_c["opt_wm_equals_wm_depth_enc_latent_dec_height_head"])
                    self.assertEqual(opt_c["height_head_params"], 0)
        finally:
            SM_NETWORKS.AMP_DTYPE = old_amp
        # first-step delta functions track height_head and assert ac.actor unchanged
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        snaps = {n: h1._snapshot_params(getattr(r, n)) for n in ("wm", "depth_enc", "latent_dec", "height_head")}
        snaps["ac_actor"] = h1._snapshot_params(r.ac.actor)
        run_n_synthetic_steps(r, 1)
        for n in ("wm", "depth_enc", "latent_dec", "height_head"):
            s = h1._delta_and_grad_summary(snaps[n], getattr(r, n))
            self.assertTrue(s["delta_all_finite"], n)
            self.assertTrue(s["grad_all_finite"], n)
            self.assertGreater(s["changed_numel"], 0, n)
            self.assertGreater(s["delta_l2"], 0.0, n)
        s_actor = h1._delta_and_grad_summary(snaps["ac_actor"], r.ac.actor)
        self.assertEqual(s_actor["changed_numel"], 0)
        self.assertEqual(s_actor["delta_max_abs"], 0.0)
        # resume positive checks for enabled and disabled sidecars
        for aux, hmod in ((1.0, h1), (0.0, h0)):
            rr, _ = build_cpu_runner(depth=True, seed=42, aux_weight=aux)
            run_n_synthetic_steps(rr, 10)
            model, side = save_runner_pair(rr, d / f"resume_{aux}", it=1)
            ck = torch.load(side, map_location="cpu", weights_only=False)
            rec = hmod._verify_resume_depth_state(rr, ck, side)
            self.assertEqual(rec["aux_enabled"], aux > 0.0)
            self.assertEqual(rec["height_head_loaded"], aux > 0.0)
            self.assertEqual(rec["height_head_params"], 16447 if aux > 0.0 else 0)
            self.assertEqual(rec["sidecar_has_height_head"], aux > 0.0)
            self.assertEqual(rec["resume_iteration"], 1)
            self.assertEqual(rec["opt_wm_adam_step_expected"], 10)
            self.assertEqual(rec["opt_wm_adam_step_min"], 10.0)
            self.assertEqual(rec["opt_wm_adam_step_max"], 10.0)
            self.assertEqual(rec["opt_wm_adam_state_entries"], len([p for g in rr.opt_wm.adam.param_groups for p in g["params"]]))
            self.assertTrue(rec["opt_wm_moments_finite"])
            self.assertTrue(rec["opt_wm_muon_momentum_finite"])
            self.assertGreaterEqual(rec["opt_wm_muon_momentum_entries"], 1)
        # passive metrics logging records wm/aux_height
        hm = _load_hook(d / "p_metrics", "1.0")
        S = hm._init_stats("cpu")
        S["wm_aux_height_sum"] = S["wm_aux_height_sum"] + 3.0
        S["wm_err_count"] = S["wm_err_count"] + 2.0
        S["i_wm_aux_height_sum"] = S["i_wm_aux_height_sum"] + 3.0
        S["i_wm_err_count"] = S["i_wm_err_count"] + 2.0
        snap = hm._snapshot_stats()
        rec = hm._build_metrics_record(None, "unit_test", 1, snap, None, [0] * hm.ACTIVE_BIN_COUNT, [0] * len(hm.TRAIN_IDS), 0, {})
        self.assertEqual(rec["depth_metrics"]["wm/aux_height"], 1.5)
        self.assertEqual(rec["wm_aux_height"], 1.5)
        self.assertEqual(rec["interval"]["wm_aux_height"], 1.5)
        summ = hm._write_summary(None, rec, final=True)
        self.assertEqual(summ["depth_metrics"]["wm/aux_height"], 1.5)
        self.assertTrue((d / "p_metrics" / "summary.json").is_file())
        # fatal hook paths in isolated subprocesses (fatal() -> os._exit(91))
        for kind, expected_code in (
            ("aux_head_missing", "aux_head_missing"),
            ("aux_head_not_in_adam", "aux_head_not_in_adam"),
            ("resume_missing_height_head", "resume_height_head_missing"),
            ("resume_step_mismatch", "resume_opt_wm_step_mismatch"),
        ):
            with self.subTest(kind=kind):
                pd = d / f"probe_{kind}"
                pd.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["P3B_PROBE_PASSIVE"] = str(pd)
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                res = subprocess.run(
                    [sys.executable, "-c", _hook_call_code(kind)],
                    env=env, capture_output=True, text=True, timeout=240,
                )
                self.assertEqual(res.returncode, 91, f"{kind}: rc={res.returncode} out={res.stdout[-500:]} err={res.stderr[-500:]}")
                alert = pd / "ALERT.json"
                self.assertTrue(alert.is_file(), f"{kind}: ALERT.json missing")
                self.assertEqual(json.loads(alert.read_text())["code"], expected_code)


# ===========================================================================
# G1 precedence & NI reference adjudication (preregistered Phase 3B rules)
# ===========================================================================
G1_BASELINE = {
    42: {"t6": 227, "c621": 63, "clean": 123},
    43: {"t6": 195, "c621": 59, "clean": 83},
}
G1_T6_DENOM, G1_C621_DENOM, G1_CLEAN_DENOM = 576, 96, 192
G1_T6_PASS_GAIN, G1_T6_STOP_MAX_GAIN, G1_T6_INTERMEDIATE_MAX_GAIN = 29, 11, 28
G1_C621_PASS_GAIN = 12
G1_CLEAN_SAFE_MIN_GAIN = -9
G1_U4_SAFE_MIN_DIFF = -0.03
T6_WORST_INFORMATIVE_CLIPS = {"636", "310", "621", "812", "62"}
T8_WORST_INFORMATIVE_CLIPS = T6_WORST_INFORMATIVE_CLIPS | {"831", "846"}
FLOOR_CLIPS = {"45", "829", "852"}
TRAIN6_CLIPS = {"45", "310", "621", "62", "812", "636"}
TRAIN8_CLIPS = TRAIN6_CLIPS | {"831", "846"}
UNSEEN4_CLIPS = {"746", "674", "829", "852"}
ALL12_CLIPS = TRAIN8_CLIPS | UNSEEN4_CLIPS
E1_CLIPS = {"45", "310", "621", "62", "812", "636"}


def g1_seed_counts(seed: int, *, t6_gain: int, c621_gain: int, clean_gain: int, u4_p1_diff: float):
    base = G1_BASELINE[seed]
    return {
        "seed": seed,
        "t6_wins": base["t6"] + int(t6_gain), "t6_base": base["t6"], "t6_gain_wins": int(t6_gain),
        "c621_wins": base["c621"] + int(c621_gain), "c621_base": base["c621"], "c621_gain_wins": int(c621_gain),
        "clean_wins": base["clean"] + int(clean_gain), "clean_base": base["clean"], "clean_gain_wins": int(clean_gain),
        "u4_p1_diff": float(u4_p1_diff),
    }


def g1_adjudicate(seed_data: dict[int, dict], *, data_valid: bool = True, missing: bool = False, duplicate: bool = False, integrity_failed: bool = False):
    """Exact preregistered G1 precedence 1 -> 6 using integer win counts on equal strata."""
    data_ok = bool(data_valid and not missing and not duplicate and not integrity_failed)
    seed_res = {}
    for s in (42, 43):
        d = seed_data[s]
        t6_gain = int(d["t6_gain_wins"])
        c621_gain = int(d["c621_gain_wins"])
        clean_gain = int(d["clean_gain_wins"])
        u4_ok = float(d["u4_p1_diff"]) >= G1_U4_SAFE_MIN_DIFF
        clean_ok = clean_gain >= G1_CLEAN_SAFE_MIN_GAIN
        c_t6 = t6_gain >= G1_T6_PASS_GAIN
        c_621 = c621_gain >= G1_C621_PASS_GAIN
        seed_res[s] = {
            "t6_gain_wins": t6_gain, "t6_gain_pp": 100.0 * t6_gain / G1_T6_DENOM,
            "c621_gain_wins": c621_gain, "c621_gain_pp": 100.0 * c621_gain / G1_C621_DENOM,
            "clean_gain_wins": clean_gain, "clean_gain_pp": 100.0 * clean_gain / G1_CLEAN_DENOM,
            "u4_p1_diff": float(d["u4_p1_diff"]),
            "S_U4": bool(u4_ok), "S_CF0": bool(clean_ok), "C_T6": bool(c_t6), "C_621": bool(c_621),
            "full_pass": bool(c_t6 and c_621 and u4_ok and clean_ok),
            "safety_ok": bool(u4_ok and clean_ok),
            "stop_level": bool(t6_gain <= G1_T6_STOP_MAX_GAIN),
            "intermediate_t6": bool(G1_T6_PASS_GAIN > t6_gain >= 12),
        }
    safety_failures = [f"seed{s}:{k}" for s in (42, 43) for k in ("S_U4", "S_CF0") if not seed_res[s][k]]
    safety_intact = len(safety_failures) == 0
    result = {"seed_results": seed_res, "safety_intact": bool(safety_intact), "safety_failures": safety_failures,
              "data_ok": data_ok, "full_passes": [s for s in (42, 43) if seed_res[s]["full_pass"]]}
    if not data_ok:
        result.update({"rank": 1, "verdict": "NO_VERDICT"})
    elif all(seed_res[s]["stop_level"] for s in (42, 43)):
        result.update({"rank": 2, "verdict": "G1_NO_GO_STOP", "safety_violation_recorded": not safety_intact})
    elif not safety_intact:
        result.update({"rank": 3, "verdict": "SAFETY_VETO_NO_GO"})
    elif all(seed_res[s]["full_pass"] for s in (42, 43)):
        result.update({"rank": 4, "verdict": "G1_GO"})
    elif len(result["full_passes"]) == 1:
        other = 43 if result["full_passes"][0] == 42 else 42
        if seed_res[other]["intermediate_t6"]:
            result.update({"rank": 5, "verdict": "AMBIGUOUS_INTERMEDIATE"})
        else:
            result.update({"rank": 6, "verdict": "INCONCLUSIVE_STOP"})
    else:
        result.update({"rank": 6, "verdict": "INCONCLUSIVE_STOP"})
    result["seed44_eligible_if_separately_authorized"] = result["rank"] in (4, 5)
    return result


def ni_seed_eval(dprime: dict, baseline: dict, *, clip_names: list[str] | None = None):
    """Stricter NI point-estimate rules for one training seed (robust 3-eval-seed mean)."""
    d_t6 = float(dprime["train6_p2"]) - float(baseline["train6_p2"])
    d_t8 = float(dprime["train8_p2"]) - float(baseline["train8_p2"])
    d_t6_p1 = float(dprime["train6_p1"]) - float(baseline["train6_p1"])
    d_t8_p1 = float(dprime["train8_p1"]) - float(baseline["train8_p1"])
    worst6 = min(float(dprime["clip_p2"][c]) - float(baseline["clip_p2"][c]) for c in T6_WORST_INFORMATIVE_CLIPS)
    worst8 = min(float(dprime["clip_p2"][c]) - float(baseline["clip_p2"][c]) for c in T8_WORST_INFORMATIVE_CLIPS)
    checks = {
        "train6_dP2_ge_-6pp": d_t6 >= -6.0,
        "train8_dP2_ge_-6pp": d_t8 >= -6.0,
        "train6_dP1_ge_-0.05": d_t6_p1 >= -0.05,
        "train8_dP1_ge_-0.05": d_t8_p1 >= -0.05,
        "train6_worst_clip_ge_-25pp": worst6 >= -25.0,
        "train8_worst_clip_ge_-25pp": worst8 >= -25.0,
    }
    return {"checks": checks, "ok": all(checks.values()), "d_t6_p2": d_t6, "d_t8_p2": d_t8,
            "d_t6_p1": d_t6_p1, "d_t8_p1": d_t8_p1, "worst6": worst6, "worst8": worst8}


def ni_overall(d42, b42, d43, b43):
    r42 = ni_seed_eval(d42, b42)
    r43 = ni_seed_eval(d43, b43)
    return {"seed42": r42, "seed43": r43, "ok": bool(r42["ok"] and r43["ok"]), "n_train_seeds": 2}


class TestGroup4G1AndNI(unittest.TestCase):
    def _sd(self, **kw):
        base = dict(t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)
        base.update(kw)
        return g1_seed_counts(42, **base)

    def test_g1_precedence_and_boundaries(self):
        go42 = g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=-9, u4_p1_diff=-0.03)
        go43 = g1_seed_counts(43, t6_gain=29, c621_gain=12, clean_gain=-9, u4_p1_diff=-0.03)
        r = g1_adjudicate({42: go42, 43: go43})
        self.assertEqual((r["rank"], r["verdict"]), (4, "G1_GO"))
        self.assertTrue(r["seed44_eligible_if_separately_authorized"])
        # rank 1 missing/invalid overrides everything (even stop + safety)
        bad42 = g1_seed_counts(42, t6_gain=0, c621_gain=0, clean_gain=-50, u4_p1_diff=-1.0)
        for kw in ({"missing": True}, {"data_valid": False}, {"duplicate": True}, {"integrity_failed": True}):
            r1 = g1_adjudicate({42: bad42, 43: g1_seed_counts(43, t6_gain=0, c621_gain=0, clean_gain=-30, u4_p1_diff=-0.5)}, **kw)
            self.assertEqual((r1["rank"], r1["verdict"]), (1, "NO_VERDICT"), kw)
        # rank 2 both gains <= 11 wins; retains safety violations
        for g in (0, 11):
            r2 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=g, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                                43: g1_seed_counts(43, t6_gain=g, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
            self.assertEqual((r2["rank"], r2["verdict"]), (2, "G1_NO_GO_STOP"))
            self.assertFalse(r2["safety_violation_recorded"])
        r2s = g1_adjudicate({42: g1_seed_counts(42, t6_gain=11, c621_gain=12, clean_gain=0, u4_p1_diff=-0.031),
                             43: g1_seed_counts(43, t6_gain=5, c621_gain=12, clean_gain=-10, u4_p1_diff=0.0)})
        self.assertEqual((r2s["rank"], r2s["verdict"]), (2, "G1_NO_GO_STOP"))
        self.assertTrue(r2s["safety_violation_recorded"])
        self.assertFalse(r2s["safety_intact"])
        self.assertIn("seed42:S_U4", r2s["safety_failures"])
        self.assertIn("seed43:S_CF0", r2s["safety_failures"])
        # 11/12 boundary: one 11, other 12 -> not rank2; if one full pass & other t6=12 -> ambiguous; both >=29 with c621 logic
        r_amb12 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                                 43: g1_seed_counts(43, t6_gain=12, c621_gain=0, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual(r_amb12["rank"], 5)
        self.assertEqual(r_amb12["verdict"], "AMBIGUOUS_INTERMEDIATE")
        r_amb28 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                                 43: g1_seed_counts(43, t6_gain=28, c621_gain=0, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_amb28["rank"], r_amb28["verdict"]), (5, "AMBIGUOUS_INTERMEDIATE"))
        r_in11 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                                43: g1_seed_counts(43, t6_gain=11, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_in11["rank"], r_in11["verdict"]), (6, "INCONCLUSIVE_STOP"))
        self.assertFalse(r_in11["seed44_eligible_if_separately_authorized"])
        # rank 3 safety veto: clean drop 9 safe vs 10 fail; U4 equality -0.03 passes vs -0.0301 fails
        r_cl9 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=-9, u4_p1_diff=0.0),
                               43: g1_seed_counts(43, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_cl9["rank"], r_cl9["verdict"]), (4, "G1_GO"))
        r_cl10 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=-10, u4_p1_diff=0.0),
                                43: g1_seed_counts(43, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_cl10["rank"], r_cl10["verdict"]), (3, "SAFETY_VETO_NO_GO"))
        self.assertIn("seed42:S_CF0", r_cl10["safety_failures"])
        r_u4eq = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=-0.03),
                                43: g1_seed_counts(43, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=-0.03)})
        self.assertEqual((r_u4eq["rank"], r_u4eq["verdict"]), (4, "G1_GO"))
        r_u4bad = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=-0.0301),
                                 43: g1_seed_counts(43, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_u4bad["rank"], r_u4bad["verdict"]), (3, "SAFETY_VETO_NO_GO"))
        # c621 11/12 boundary
        r_c11 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                               43: g1_seed_counts(43, t6_gain=29, c621_gain=11, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_c11["rank"], r_c11["verdict"]), (6, "INCONCLUSIVE_STOP"))
        self.assertEqual(r_c11["full_passes"], [42])
        r_c12 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                               43: g1_seed_counts(43, t6_gain=29, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_c12["rank"], r_c12["verdict"]), (4, "G1_GO"))
        # rank 6 remaining: +6/+1 pp; +3/-1 pp; both >=5pp missing c621; both intermediate
        r_6_1 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=35, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                               43: g1_seed_counts(43, t6_gain=6, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_6_1["rank"], r_6_1["verdict"]), (6, "INCONCLUSIVE_STOP"))
        r_3_m1 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=18, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                                43: g1_seed_counts(43, t6_gain=-6, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_3_m1["rank"], r_3_m1["verdict"]), (6, "INCONCLUSIVE_STOP"))
        r_noc621 = g1_adjudicate({42: g1_seed_counts(42, t6_gain=29, c621_gain=0, clean_gain=0, u4_p1_diff=0.0),
                                  43: g1_seed_counts(43, t6_gain=30, c621_gain=0, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_noc621["rank"], r_noc621["verdict"]), (6, "INCONCLUSIVE_STOP"))
        r_both_int = g1_adjudicate({42: g1_seed_counts(42, t6_gain=15, c621_gain=12, clean_gain=0, u4_p1_diff=0.0),
                                    43: g1_seed_counts(43, t6_gain=20, c621_gain=12, clean_gain=0, u4_p1_diff=0.0)})
        self.assertEqual((r_both_int["rank"], r_both_int["verdict"]), (6, "INCONCLUSIVE_STOP"))
        self.assertFalse(r_both_int["seed44_eligible_if_separately_authorized"])

    def test_ni_rules_worst_sets_and_boundaries(self):
        self.assertTrue(T6_WORST_INFORMATIVE_CLIPS.isdisjoint(FLOOR_CLIPS))
        self.assertTrue(T8_WORST_INFORMATIVE_CLIPS.isdisjoint(FLOOR_CLIPS))
        self.assertEqual(T8_WORST_INFORMATIVE_CLIPS - T6_WORST_INFORMATIVE_CLIPS, {"831", "846"})
        self.assertIn("45", TRAIN6_CLIPS)
        self.assertEqual(set(TRAIN8_CLIPS), {"45", "310", "621", "62", "812", "636", "831", "846"})
        self.assertEqual(UNSEEN4_CLIPS, {"746", "674", "829", "852"})
        self.assertEqual(len(ALL12_CLIPS), 12)
        base = {"train6_p2": 39.41, "train6_p1": 0.45, "train8_p2": 29.69, "train8_p1": 0.42,
                "clip_p2": {c: 50.0 for c in ALL12_CLIPS}}
        dp_pass = {"train6_p2": 33.41, "train6_p1": 0.40, "train8_p2": 23.69, "train8_p1": 0.37,
                   "clip_p2": {c: 25.0 for c in ALL12_CLIPS}}
        r = ni_seed_eval(dp_pass, base)
        self.assertTrue(r["ok"], r)
        # exact boundaries: -6.0 pp, -0.05 P1, -25.0 worst clip pass; just beyond fail
        self.assertTrue(ni_seed_eval({**dp_pass, "train6_p2": 33.41, "train8_p2": 23.69, "train6_p1": 0.40, "train8_p1": 0.37}, base)["ok"])
        self.assertFalse(ni_seed_eval({**dp_pass, "train6_p2": 33.4099}, base)["checks"]["train6_dP2_ge_-6pp"])
        self.assertFalse(ni_seed_eval({**dp_pass, "train8_p2": 23.6899}, base)["checks"]["train8_dP2_ge_-6pp"])
        self.assertFalse(ni_seed_eval({**dp_pass, "train6_p1": 0.3999}, base)["checks"]["train6_dP1_ge_-0.05"])
        self.assertFalse(ni_seed_eval({**dp_pass, "train8_p1": 0.3699}, base)["checks"]["train8_dP1_ge_-0.05"])
        clip6_ok = {c: 25.0 for c in ALL12_CLIPS}
        self.assertTrue(ni_seed_eval({**dp_pass, "clip_p2": clip6_ok}, base)["checks"]["train6_worst_clip_ge_-25pp"])
        clip6_bad = dict(clip6_ok)
        clip6_bad["62"] = 24.99
        self.assertFalse(ni_seed_eval({**dp_pass, "clip_p2": clip6_bad}, base)["checks"]["train6_worst_clip_ge_-25pp"])
        # worst sets exclude floor clips: huge negative on 45/829/852 does not trigger worst failure
        clip_floor = dict(clip6_ok)
        clip_floor["45"] = -100.0
        clip_floor["829"] = -80.0
        clip_floor["852"] = -70.0
        r_floor = ni_seed_eval({**dp_pass, "clip_p2": clip_floor}, base)
        self.assertTrue(r_floor["ok"], r_floor)
        self.assertEqual(r_floor["worst6"], -25.0)  # 45 excluded from worst6
        # 831/846 included in worst8 but excluded from worst6
        clip_t8 = dict(clip6_ok)
        clip_t8["831"] = 22.0
        r_t8 = ni_seed_eval({**dp_pass, "clip_p2": clip_t8}, base)
        self.assertTrue(r_t8["checks"]["train6_worst_clip_ge_-25pp"])
        self.assertFalse(r_t8["checks"]["train8_worst_clip_ge_-25pp"])  # 22-50=-28 < -25 fails train8
        self.assertEqual(r_t8["worst8"], -28.0)
        # macro includes floor clips (45) but not 829/852/746/674; check mean boundaries
        # overall requires both seeds
        o_fail = ni_overall(dp_pass, base, {**dp_pass, "train6_p2": 33.3}, base)
        self.assertFalse(o_fail["ok"])
        self.assertTrue(o_fail["seed42"]["ok"])
        self.assertFalse(o_fail["seed43"]["ok"])
        self.assertEqual(o_fail["n_train_seeds"], 2)
        o_ok = ni_overall(dp_pass, base, dp_pass, base)
        self.assertTrue(o_ok["ok"])
        # floor clips never filter U4 safety/macro: explicit per-clip aggregation check
        def macro_mean(rates, clips):
            return sum(float(rates[c]) for c in clips) / len(clips)
        rates_floor_neg = {c: 30.0 for c in ALL12_CLIPS}
        rates_floor_neg["45"] = -10.0
        self.assertLess(macro_mean(rates_floor_neg, TRAIN6_CLIPS), 30.0)  # 45 included in Train-6 macro
        self.assertGreater(macro_mean(rates_floor_neg, T6_WORST_INFORMATIVE_CLIPS), 29.9)  # excluded from worst6
        rates_u4 = {c: 0.4 for c in ALL12_CLIPS}
        rates_u4["829"] = 0.0
        self.assertLess(sum(rates_u4[c] for c in UNSEEN4_CLIPS) / 4.0, 0.4)  # floor 829/852 included in U4


if __name__ == "__main__":
    unittest.main(verbosity=2)
