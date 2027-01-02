#!/usr/bin/env python3
"""Phase 3B T0-C comprehensive CPU-only unit test suite for I-R implementation.

Covers all 4 CPU test groups from ``t0_protocol_and_design_audit_d.md`` §4:
  1. Weight-0 & height-mode bitwise identity vs pinned ``bfe11a7``, invalid active config,
     zero extra scans/encodes/head calls;
  2. Enabled RNG isolation, seed reproducibility, height_head architecture/ownership/optimizer
     membership, actor widths (469/468), analytic SmoothL1 values & gradients, aux-only and
     combined loss gradient flow;
  3. Real ``buffer.py`` + ``vision.py`` + ``mdp.py`` indexing, permuted envs, partial Br and
     full 512/8/512 profile, delay 0/1, clean/noisy, terminal pre-reset s1, rejected interior
     done, reset backfill padding, ring wrap, missing history, no eligible window, wxyz
     identity & 90-deg yaw, flat/stepped terrain crop [2:9,4:13] (38..148) & offset -0.5,
     NaN/Inf target abort before optimizer or graph call;
  4. Strict sidecar roundtrip & identical subsequent update, backward compatibility with
     archived disabled sidecars, malformed/missing/mismatched sidecar rejections, inference
     purity with poisoned height_head & mutated weights, and static/unit checks on
     ``budget_ledger_p3b.py``, ``phase3b_depth_hook.py``, ``run_phase3b_train.py``,
     ``run_phase3b_smoke.py``, ``run_phase3b_eval.py``, and ``config_diff_ir_vs_archived.json``.

Run strictly CPU-only:
    CUDA_VISIBLE_DEVICES="" /root/gpufree-data/ACP/.conda/acp/bin/python -m unittest -v \\
        artifacts/phase3b/scripts/tests/test_phase3b_ir_cpu_suite.py
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = ROOT / "artifacts/phase3b/scripts"
HOOK_DIR = SCRIPTS_DIR / "hook"
PROTOCOL_DIR = ROOT / "artifacts/phase3b/T0_protocol"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
TMP_ROOT = ROOT / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
SUITE_TMP = Path(tempfile.mkdtemp(prefix="p3b_ir_cpu_suite_", dir=str(TMP_ROOT)))

os.environ["ACP_DATASET"] = str(DATASET)
os.environ["HOME"] = str((ROOT / "tmp/home").resolve())
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import budget_ledger_p3b as BL  # noqa: E402
import run_phase3b_eval as EV  # noqa: E402
import run_phase3b_smoke as SM  # noqa: E402
import run_phase3b_train as TR  # noqa: E402
import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as ACP_G1  # noqa: E402
import instinct_mj.tasks  # noqa: E402, F401
import instinct_mj.rl.acp.config as ACFG  # noqa: E402
import instinct_mj.rl.acp.runner as RM  # noqa: E402
from instinct_mj.rl.acp import mdp as ACMDP  # noqa: E402
from instinct_mj.rl.acp import vision as VISION  # noqa: E402
from instinct_mj.rl.acp.buffer import ACPReplayBuffer  # noqa: E402
from instinct_mj.rl.supermimic.mdp import unflatten_state  # noqa: E402
from instinct_mj.rl.supermimic.rotations import quat_to_mat, yaw_mat  # noqa: E402
from instinct_mj.tasks.registry import load_instinct_rl_cfg  # noqa: E402

_buf = ACP_G1.motion_reference_cfg.motion_buffers["TerrainMotion"]
_buf.path = str(DATASET)
_buf.metadata_yaml = str(DATASET / "metadata.yaml")

DEPTH_TASK = "Instinct-ACP-Depth-Track-G1-v1"
HEIGHT_TASK = "Instinct-ACP-Track-G1-v1"
XI_DIM = ACMDP.XI_DIM
XI_STATIC_DIM = ACMDP.XI_STATIC_DIM
XI_DYN_DIM = ACMDP.XI_DYN_DIM
SCAN_NY, SCAN_NX = 11, 17
TRACKER_Y, TRACKER_X = slice(2, 9), slice(4, 13)
SCAN_OFFSET = 0.5
AUX_HEAD_KEYS = ("0.weight", "0.bias", "2.weight", "2.bias")
AUX_HEAD_PARAM_COUNT = 16447
AUX_HEAD_BYTES = AUX_HEAD_PARAM_COUNT * 4

DEPTH_FMT = OrderedDict([
    ("base_ang_vel", (5, 3)), ("projected_gravity", (5, 3)), ("joint_pos", (5, 23)),
    ("joint_vel", (5, 23)), ("last_action", (5, 23)), ("contact_targets", (27,)),
    ("goal_command", (3,)), ("depth_image", (8, 20, 30)),
])
HEIGHT_FMT = OrderedDict([
    ("base_ang_vel", (5, 3)), ("projected_gravity", (5, 3)), ("joint_pos", (5, 23)),
    ("joint_vel", (5, 23)), ("last_action", (5, 23)), ("tracker_height_scan", (63,)),
    ("contact_targets", (27,)), ("goal_command", (3,)),
])
ACTION_NAMES = (
    [f"{s}{b}" for s in ("left_", "right_") for b in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw", "waist_roll", "waist_pitch"]
    + [f"{s}{b}" for s in ("left_", "right_") for b in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
)
assert len(ACTION_NAMES) == 23


def tearDownModule() -> None:
    shutil.rmtree(SUITE_TMP, ignore_errors=True)


# ===========================================================================
# Minimal CPU fake env/stubs around REAL InstinctMJ ACPRunner
# ===========================================================================
class FakeCam:
    noise_pipeline = [object()]  # forces recon_clean=True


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
        self.custom_scan_fn = None
        self.last_scan_inputs = None

    def normalize_xi(self, x):
        return (x - self.xi_mean) / self.xi_scale

    def critic_dim(self):
        return 400 + XI_DIM

    def scan(self, bp, bR):
        self.scan_calls += 1
        self.last_scan_inputs = (bp.detach().clone(), bR.detach().clone())
        if self.custom_scan_fn is not None:
            return self.custom_scan_fn(bp, bR)
        B = bp.shape[0]
        if self.bad_scan_value is not None:
            return torch.full((B, 187), float(self.bad_scan_value), dtype=torch.float32)
        return bp[:, 2:3] * torch.ones(B, 187) + torch.arange(187, dtype=torch.float32).unsqueeze(0) * 0.001

    def tracker_scan(self, scan):
        self.tracker_calls += 1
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
        # 3 Linear layers in Sequential so Muon picks the middle Linear(16, 16) weight
        self.net = nn.Sequential(nn.Linear(self.in_dim, 16), act(), nn.Linear(16, 16), act(), nn.Linear(16, 16))
        self.substep_c = 0.0
        self.denormalize_output = True

    def set_integrator(self, kind, dt, decimation):
        self.substep_c = float(dt) / max(1, int(decimation))

    def update_z_stats(self, z_tgt, dz, mask):
        pass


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
    agent.update({
        "seed": int(seed), "device": "cpu", "buffer_steps": 32, "wm_batch": 2, "wm_batches": 10,
        "pi_batch": 2, "wm_window": 8, "wm_only_iters": 2, "max_iterations": 4, "save_interval": 2,
        "log_interval": 1, "compile": False, "compile_policy": False, "cuda_graph_wm": False,
        "cuda_graph_policy": False, "wm_amp": "none", "warmup_steps": 64, "latent_windows": 8,
        "latent_recon_images": 16, "depth_recon_clean": True, "skip_env_critic_obs": True,
        "wm_contact_loss": True, "replay_ratio": 16.0, "exact_scan": True, "restart_iteration": False,
    })
    if policy_cfg_mutator is not None:
        policy_cfg_mutator(agent)
    if drop_aux_key:
        agent.pop("aux_height_weight", None)
    else:
        agent["aux_height_weight"] = float(aux_weight)
    if agent_overrides:
        agent.update(agent_overrides)
    env = FakeEnv(depth, N=N)
    torch.manual_seed(int(seed))
    with patch_runner_module(mod):
        runner = mod.ACPRunner(env, agent, None, "cpu")
        if setup:
            runner.setup_training()
    return runner, env


def load_pinned_runner_module():
    key = "instinct_mj.rl.acp._pinned_runner_bfe11a7_suite"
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


def load_pinned_config_src() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT / "InstinctMJ"), "show", "bfe11a7:src/instinct_mj/rl/acp/config.py"],
        text=True,
    )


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
        groups = [[names.get(id(p), "<external>") for p in g["params"]] for g in opt.param_groups]
        state = {}
        for gi, g in enumerate(opt.param_groups):
            for pi, p in enumerate(g["params"]):
                st = opt.state.get(p, {})
                state[f"g{gi}.p{pi}"] = {
                    sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv)
                    for sk, sv in sorted(st.items())
                }
        out[oname] = {"groups": groups, "state": state}
    return out


def assert_state_dicts_equal(tc: unittest.TestCase, a: dict, b: dict, msg: str = ""):
    tc.assertEqual(set(a.keys()), set(b.keys()), f"{msg} key mismatch")
    for k in a:
        tc.assertTrue(torch.is_tensor(a[k]) and torch.is_tensor(b[k]), f"{msg} {k} not tensor")
        tc.assertEqual(a[k].dtype, b[k].dtype, f"{msg} {k} dtype mismatch")
        tc.assertEqual(tuple(a[k].shape), tuple(b[k].shape), f"{msg} {k} shape mismatch")
        tc.assertTrue(torch.equal(a[k].detach().cpu(), b[k].detach().cpu()), f"{msg} tensor {k} differs")


def assert_opt_equal(tc: unittest.TestCase, a: dict, b: dict, msg: str = ""):
    tc.assertEqual(set(a.keys()), set(b.keys()), msg)
    for oname in a:
        tc.assertEqual(a[oname]["groups"], b[oname]["groups"], f"{msg} {oname} param membership/order differs")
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
    rnd = lambda *shape: torch.rand(*shape, generator=g)  # noqa: E731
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


def make_fake_rollout(runner, B: int, k: int, *, zero_dynamics: bool = False):
    use_depth = runner.has_depth

    def rollout(s, a, a_prev, xi_n, cmd=None, contact0=None, z0=None):
        p_sum = sum(p.sum() for p in runner.wm.parameters())
        if zero_dynamics:
            S_hat = torch.zeros(B, k, 59, device=s.device)
            logits = torch.zeros(B, k, 9, device=s.device)
        else:
            S_hat = torch.zeros(B, k, 59, device=s.device) + 0.01 * p_sum
            logits = torch.zeros(B, k, 9, device=s.device) + 0.005 * p_sum
        if use_depth:
            Z_hat = z0.unsqueeze(1).expand(-1, k, -1)
            return S_hat, logits, Z_hat
        return S_hat, logits

    def err(S_hat, logits, s1, contact, mask):
        loss = torch.zeros((), device=s1.device) if zero_dynamics else (S_hat.pow(2).mean() + logits.pow(2).mean() + 0.1)
        e_last = torch.zeros(s1.shape[0], device=s1.device)
        bce = torch.zeros((), device=s1.device)
        return loss, (e_last, bce)

    return rollout, err


def add_marked_transition(
    buf: ACPReplayBuffer,
    t: int,
    *,
    done: torch.Tensor | bool = False,
    ep_step: torch.Tensor | int | None = None,
    delay: torch.Tensor | int = 0,
):
    """Append one transition with unique (env, t) markers across s, s1, and all uint8 depth planes."""
    N = buf.N
    dev = buf.device
    env_ids = torch.arange(N, device=dev, dtype=torch.float32)
    ep = torch.full((N,), int(t if ep_step is None else ep_step), dtype=torch.int32, device=dev) if not torch.is_tensor(ep_step) else ep_step.to(dtype=torch.int32, device=dev)
    dn = torch.full((N,), bool(done), dtype=torch.bool, device=dev) if not torch.is_tensor(done) else done.to(dtype=torch.bool, device=dev)
    # Encode unique (env, t) in s and s1: col 0 = env, col 1 = t, col 2 = z = 1.0 + 0.01*t + 0.1*env, col 3..6 = identity quat [1,0,0,0]
    s = torch.full((N, 59), float(t), device=dev)
    s[:, 0] = env_ids
    s[:, 1] = float(t)
    s[:, 2] = 0.8 + 0.01 * float(t) + 0.1 * env_ids
    s[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)

    s1 = torch.full((N, 59), float(t) + 0.5, device=dev)
    s1[:, 0] = env_ids + 100.0
    s1[:, 1] = float(t) + 0.5
    s1[:, 2] = 0.9 + 0.01 * float(t) + 0.1 * env_ids
    s1[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)

    fields = {
        "s": s, "s1": s1,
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
        "ep_step": ep,
        "done": dn,
        "xi_dyn": torch.zeros(N, XI_DYN_DIM, device=dev),
        "goal": torch.zeros(N, 5, device=dev),
        "goal1": torch.zeros(N, 5, device=dev),
        "odo_drift": torch.zeros(N, 3, device=dev),
        "odo_delay": torch.zeros(N, device=dev),
    }
    if buf.depth_spec is not None:
        H, W = buf.depth_spec.frame_shape
        d_t = torch.full((N,), int(delay), dtype=torch.uint8, device=dev) if not torch.is_tensor(delay) else delay.to(dtype=torch.uint8, device=dev)
        # Distinct uint8 value per (env, t, stream): pixel (0,0)=t%256, pixel (0,1)=env%256, pixel (0,2)=stream_tag
        def make_plane(stream_tag: int) -> torch.Tensor:
            arr = torch.full((N, H, W), (t + stream_tag + 7) % 256, dtype=torch.uint8, device=dev)
            arr[:, 0, 0] = (t % 256)
            arr[:, 0, 1] = torch.arange(N, device=dev, dtype=torch.uint8)
            arr[:, 0, 2] = stream_tag
            return arr

        fields["depth_frame"] = make_plane(10)
        fields["depth1_frame"] = make_plane(20)
        fields["depth_delay"] = d_t
        if buf.depth_spec.recon_clean:
            fields["depth_clean"] = make_plane(30)
            fields["depth1_clean"] = make_plane(40)
    buf.add(fields)


def _oracle_reconstruct(
    raw_planes: dict[str, list[np.ndarray]],
    ep_steps: list[np.ndarray],
    delays: list[np.ndarray],
    offsets: list[int],
    age: int,
    env: int,
    *,
    is_s1: bool,
    clean: bool,
) -> np.ndarray:
    """Independent chronological Python oracle for a single (C, H, W) uint8->float32 stack."""
    fk = "depth_clean" if clean else "depth_frame"
    fk1 = "depth1_clean" if clean else "depth1_frame"
    ep = int(ep_steps[age][env])
    d = int(delays[age][env])
    planes = []
    for off_c in offsets:
        total = int(off_c) + d
        if is_s1:
            if total == 0:
                planes.append(raw_planes[fk1][age][env])
            else:
                back = min(max(total - 1, 0), ep, age)
                planes.append(raw_planes[fk][age - back][env])
        else:
            back = min(total, ep, age)
            planes.append(raw_planes[fk][age - back][env])
    return np.stack(planes, axis=0).astype(np.float32) * (1.0 / 255.0)


# ===========================================================================
# GROUP 1: Weight-0 & Height-Mode Bitwise Identity
# ===========================================================================
class TestGroup1Weight0AndHeightIdentity(unittest.TestCase):
    def test_00_cpu_only_guard(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        self.assertFalse(torch.cuda.is_available(), "CPU-only test suite must run with CUDA hidden")

    def test_01_config_default_and_backward_compat(self):
        self.assertTrue(hasattr(ACFG.ACPRunnerCfg, "aux_height_weight"))
        self.assertEqual(ACFG.ACPRunnerCfg().aux_height_weight, 0.0)
        self.assertNotIn("aux_height_weight", load_pinned_config_src())
        # Missing key in dict cfg works cleanly in __init__ and setup_training
        r, _ = build_cpu_runner(depth=True, seed=42, drop_aux_key=True)
        self.assertEqual(r.aux_height_weight, 0.0)
        self.assertIsNone(r.height_head)

    def _assert_parity_with_pinned(self, *, depth: bool, seed: int, aux_weight: float, drop_aux_key: bool):
        pinned_mod = load_pinned_runner_module()
        rp, _ = build_cpu_runner(depth=depth, seed=seed, drop_aux_key=True, mod=pinned_mod)
        rn, _ = build_cpu_runner(depth=depth, seed=seed, aux_weight=aux_weight, drop_aux_key=drop_aux_key, mod=RM)

        self.assertIsNone(rn.height_head)
        self.assertEqual(rn.wm_modules, [rn.wm, rn.depth_enc, rn.latent_dec] if depth else [rn.wm])

        # Common module states & RNG parity immediately after setup
        sp, sn = module_states(rp, include_head=False), module_states(rn, include_head=False)
        for name in sp:
            assert_state_dicts_equal(self, sp[name], sn[name], f"post-setup {name} (depth={depth}, seed={seed}, aux={aux_weight})")

        rng_p_post = torch.random.get_rng_state().clone()
        # Re-run setupRNG comparison deterministically from scratch
        rp2, _ = build_cpu_runner(depth=depth, seed=seed, drop_aux_key=True, mod=pinned_mod)
        rng_pinned = torch.random.get_rng_state().clone()
        draw_pinned = torch.randn(64)
        rn2, _ = build_cpu_runner(depth=depth, seed=seed, aux_weight=aux_weight, drop_aux_key=drop_aux_key, mod=RM)
        rng_new = torch.random.get_rng_state().clone()
        draw_new = torch.randn(64)
        self.assertTrue(torch.equal(rng_pinned, rng_new), "post-setup global CPU RNG diverged")
        self.assertTrue(torch.equal(draw_pinned, draw_new), "post-setup subsequent RNG draw diverged")
        self.assertTrue(torch.equal(rng_p_post, rng_new))

        # Optimizer membership and order
        assert_opt_equal(self, opt_structure(rp2), opt_structure(rn2), "post-setup optimizer")

        # Synthetic buffer sampling parity (seed RNG identically before sampling)
        for r in (rp2, rn2):
            if depth:
                ds = VISION.DepthSpec(8, 20, 30, 5, 1, slice(405, 5205), recon_clean=True)
                r.buffer = ACPReplayBuffer(32, 2, "cpu", depth_spec=ds)
            else:
                r.buffer = ACPReplayBuffer(32, 2, "cpu", depth_spec=None)
            for t in range(16):
                add_marked_transition(r.buffer, t, delay=(t % 2))
        torch.manual_seed(999)
        wp = rp2.buffer.sample_complete_windows(4, 8)
        dp = rp2.buffer.window_depths(wp["age0"], wp["env"], 8, 4, 16) if depth else None
        torch.manual_seed(999)
        wn = rn2.buffer.sample_complete_windows(4, 8)
        dn = rn2.buffer.window_depths(wn["age0"], wn["env"], 8, 4, 16) if depth else None
        for k in wp:
            self.assertTrue(torch.equal(wp[k], wn[k]), f"sample key {k} mismatch")
        if depth:
            for i in range(4):
                self.assertTrue(torch.equal(dp[i], dn[i]), f"window_depths[{i}] mismatch")

        # Count encode_depth calls and verify zero extra scans/encodes/head calls
        enc_calls = {"pinned": 0, "new": 0}
        if depth:
            orig_ep, orig_en = rp2.encode_depth, rn2.encode_depth
            rp2.encode_depth = lambda x, amp=True, _f=orig_ep: (enc_calls.__setitem__("pinned", enc_calls["pinned"] + 1) or _f(x, amp=amp))
            rn2.encode_depth = lambda x, amp=True, _f=orig_en: (enc_calls.__setitem__("new", enc_calls["new"] + 1) or _f(x, amp=amp))

        x = make_wm_x(rp2, B=2, k=8, seed=123)
        roll_p, err_p = make_fake_rollout(rp2, 2, 8)
        roll_n, err_n = make_fake_rollout(rn2, 2, 8)
        out_p = rp2._wm_step_body(copy.deepcopy(x), rollout_fn=roll_p, err_fn=err_p, graph=False)
        out_n = rn2._wm_step_body(copy.deepcopy(x), rollout_fn=roll_n, err_fn=err_n, graph=False)
        self.assertEqual(set(out_p.keys()), set(out_n.keys()))
        self.assertNotIn("aux_height", out_n)
        for k in out_p:
            self.assertTrue(torch.equal(out_p[k], out_n[k]), f"loss output {k} differs")
        self.assertEqual(enc_calls["pinned"], enc_calls["new"], "extra encode_depth call detected")
        self.assertEqual(rn2.mdp.scan_calls, 0, "unexpected mdp.scan call on disabled/height runner")

        # Check grads & post-step params & optimizer state
        for label in ("wm", "depth_enc", "latent_dec", "critic", "ac"):
            mp, mn = getattr(rp2, label), getattr(rn2, label)
            if mp is None:
                continue
            for (np_, pp), (nn_, pn) in zip(mp.named_parameters(), mn.named_parameters()):
                self.assertEqual(np_, nn_)
                self.assertEqual(pp.grad is None, pn.grad is None, f"grad None mismatch {label}.{np_}")
                if pp.grad is not None:
                    self.assertTrue(torch.equal(pp.grad, pn.grad), f"grad differs {label}.{np_}")
                self.assertTrue(torch.equal(pp, pn), f"post-step param differs {label}.{np_}")
        assert_opt_equal(self, opt_structure(rp2), opt_structure(rn2), "post-step optimizer")

        # Checkpoint & sidecar payload parity (only config metadata aux_height_weight may differ)
        ck_p = SUITE_TMP / f"pin_d{int(depth)}_s{seed}_a{aux_weight}_m{int(drop_aux_key)}.pt"
        ck_n = SUITE_TMP / f"new_d{int(depth)}_s{seed}_a{aux_weight}_m{int(drop_aux_key)}.pt"
        rp2.save(str(ck_p))
        rn2.save(str(ck_n))
        mp_ck, mn_ck = torch.load(ck_p, weights_only=False), torch.load(ck_n, weights_only=False)
        self.assertEqual(set(mp_ck.keys()), set(mn_ck.keys()))
        sp_ck = torch.load(rp2._sidecar(str(ck_p)), weights_only=False)
        sn_ck = torch.load(rn2._sidecar(str(ck_n)), weights_only=False)
        self.assertNotIn("height_head", sn_ck)
        self.assertEqual(set(sp_ck.keys()), set(sn_ck.keys()))
        cfg_p = {k: v for k, v in sp_ck["cfg"].items() if k != "aux_height_weight"}
        cfg_n = {k: v for k, v in sn_ck["cfg"].items() if k != "aux_height_weight"}
        self.assertEqual(cfg_p.keys(), cfg_n.keys())

    def test_02_disabled_depth_missing_key_and_zero_seeds_42_43(self):
        for seed in (42, 43):
            for drop_key in (True, False):
                with self.subTest(seed=seed, drop_aux_key=drop_key):
                    self._assert_parity_with_pinned(depth=True, seed=seed, aux_weight=0.0, drop_aux_key=drop_key)

    def test_03_height_mode_zero_and_one_seeds_42_43(self):
        for seed in (42, 43):
            for aux_w in (0.0, 1.0):
                with self.subTest(seed=seed, aux_weight=aux_w):
                    self._assert_parity_with_pinned(depth=False, seed=seed, aux_weight=aux_w, drop_aux_key=False)

    def test_04_invalid_active_aux_height_weight_rejected(self):
        for bad in (-1.0, -1e-9, float("nan"), float("inf"), float("-inf")):
            with self.subTest(aux_weight=bad):
                with self.assertRaises(ValueError):
                    build_cpu_runner(depth=True, seed=42, aux_weight=bad)

    def test_05_non_64_z_dim_rejected_when_enabled(self):
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0, setup=False)
        r.z_dim = 32
        with self.assertRaises(ValueError):
            with patch_runner_module(RM):
                r.setup_training()


# ===========================================================================
# GROUP 2: Enabled RNG Isolation, Optimizer Membership, SmoothL1 & Grad Flow
# ===========================================================================
class TestGroup2EnabledRngOptLossAndGrads(unittest.TestCase):
    def test_01_enabled_rng_isolation_and_seed_reproducibility(self):
        head_by_seed = {}
        for seed in (42, 43):
            r_dis, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=0.0)
            rng_dis = torch.random.get_rng_state().clone()
            draw_dis = torch.randn(256)

            r_en1, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=1.0)
            rng_en1 = torch.random.get_rng_state().clone()
            draw_en1 = torch.randn(256)

            r_en2, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=1.0)
            rng_en2 = torch.random.get_rng_state().clone()
            draw_en2 = torch.randn(256)

            # RNG completely isolated from disabled baseline
            self.assertTrue(torch.equal(rng_dis, rng_en1), f"seed={seed} RNG changed by enabled head")
            self.assertTrue(torch.equal(draw_dis, draw_en1), f"seed={seed} subsequent draw changed")
            self.assertTrue(torch.equal(rng_en1, rng_en2))
            self.assertTrue(torch.equal(draw_en1, draw_en2))

            # Common params identical to disabled baseline
            s_dis = module_states(r_dis, include_head=False)
            s_en = module_states(r_en1, include_head=False)
            for name in s_dis:
                assert_state_dicts_equal(self, s_dis[name], s_en[name], f"seed={seed} common {name}")

            # Head init reproducible twice per seed and matches fork_rng(seed + 30000)
            assert_state_dicts_equal(self, r_en1.height_head.state_dict(), r_en2.height_head.state_dict(), f"seed={seed} head repeat")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 30000)
                ref_head = nn.Sequential(
                    nn.Linear(64, 128, device="cpu", dtype=torch.float32),
                    nn.ELU(),
                    nn.Linear(128, 63, device="cpu", dtype=torch.float32),
                )
            assert_state_dicts_equal(self, r_en1.height_head.state_dict(), ref_head.state_dict(), f"seed={seed} vs standalone fork_rng")
            head_by_seed[seed] = r_en1.height_head.state_dict()

        # Different seeds produce distinct head weights
        any_diff = any(not torch.equal(head_by_seed[42][k], head_by_seed[43][k]) for k in AUX_HEAD_KEYS)
        self.assertTrue(any_diff, "seed 42 and seed 43 height_head initializations unexpectedly identical")

    def test_02_head_architecture_ownership_optimizer_and_actor_widths(self):
        r_dis_d, _ = build_cpu_runner(depth=True, seed=42, aux_weight=0.0)
        r_en_d, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        r_h, _ = build_cpu_runner(depth=False, seed=42, aux_weight=0.0)

        head = r_en_d.height_head
        self.assertIsInstance(head, nn.Sequential)
        self.assertEqual([type(m).__name__ for m in head], ["Linear", "ELU", "Linear"])
        self.assertEqual((head[0].in_features, head[0].out_features), (64, 128))
        self.assertEqual((head[2].in_features, head[2].out_features), (128, 63))
        sd = head.state_dict()
        self.assertEqual(tuple(sd.keys()), AUX_HEAD_KEYS)
        params = list(head.parameters())
        self.assertEqual(len(params), 4)
        total_params = sum(p.numel() for p in params)
        total_bytes = sum(p.numel() * p.element_size() for p in params)
        self.assertEqual(total_params, AUX_HEAD_PARAM_COUNT)
        self.assertEqual(total_bytes, AUX_HEAD_BYTES)
        self.assertTrue(all(p.dtype == torch.float32 and torch.isfinite(p).all().item() for p in params))

        # Outside self.ac and appended last in wm_modules
        ac_ids = {id(p) for p in r_en_d.ac.parameters()}
        head_ids = {id(p) for p in params}
        self.assertEqual(len(head_ids & ac_ids), 0)
        self.assertFalse(any(m is head for m in r_en_d.ac.modules()))
        self.assertEqual(len(r_en_d.wm_modules), 4)
        self.assertIs(r_en_d.wm_modules[-1], head)

        # Optimizer membership: all 4 in opt_wm.adam, 0 added to opt_wm.muon, 0 in opt_pi / opt_v
        adam_dis = [p for g in r_dis_d.opt_wm.adam.param_groups for p in g["params"]]
        adam_en = [p for g in r_en_d.opt_wm.adam.param_groups for p in g["params"]]
        muon_dis = [p for g in r_dis_d.opt_wm.muon.param_groups for p in g["params"]] if r_dis_d.opt_wm.muon else []
        muon_en = [p for g in r_en_d.opt_wm.muon.param_groups for p in g["params"]] if r_en_d.opt_wm.muon else []
        self.assertEqual(len(adam_en), len(adam_dis) + 4)
        self.assertEqual(len(muon_en), len(muon_dis))
        self.assertTrue(head_ids <= {id(p) for p in adam_en})
        self.assertEqual(len(head_ids & {id(p) for p in muon_en}), 0)
        self.assertEqual(len(head_ids & {id(p) for g in r_en_d.opt_pi.param_groups for p in g["params"]}), 0)
        self.assertEqual(len(head_ids & {id(p) for g in r_en_d.opt_v.param_groups for p in g["params"]}), 0)

        # Actor input widths preserved
        d_linears = [m for m in r_en_d.ac.actor.modules() if isinstance(m, nn.Linear)]
        h_linears = [m for m in r_h.ac.actor.modules() if isinstance(m, nn.Linear)]
        self.assertEqual((d_linears[0].in_features, d_linears[-1].out_features), (469, 23))
        self.assertEqual((h_linears[0].in_features, h_linears[-1].out_features), (468, 23))

    def test_03_analytic_smooth_l1_values_and_gradients(self):
        # L(r) = smooth_l1(r / 0.25, 0, beta=0.1) where u = r / 0.25, transition |u|=0.1 -> |r|=0.025 m
        scale, beta = 0.25, 0.1
        residuals = [0.0, 0.0125, -0.0125, 0.025, -0.025, 0.05, -0.05]
        for r_val in residuals:
            with self.subTest(residual_m=r_val):
                h = torch.full((4, 63), 0.3, dtype=torch.float32, requires_grad=False)
                pred = torch.full((4, 63), 0.3 + r_val, dtype=torch.float32, requires_grad=True)
                loss = F.smooth_l1_loss((pred - h) / scale, torch.zeros_like(h), beta=beta, reduction="mean")
                u = r_val / scale
                if abs(u) < beta:
                    exp_loss = 0.5 * (u ** 2) / beta
                    exp_du = u / beta
                else:
                    exp_loss = abs(u) - 0.5 * beta
                    exp_du = 1.0 if u > 0 else -1.0
                exp_grad_elem = (exp_du / scale) / pred.numel()
                self.assertAlmostEqual(loss.item(), exp_loss, delta=1e-6)
                (grad_pred,) = torch.autograd.grad(loss, pred)
                self.assertTrue(torch.allclose(grad_pred, torch.full_like(pred, exp_grad_elem), atol=1e-7, rtol=1e-6))
                self.assertIsNone(h.grad)

    def test_04_aux_only_and_combined_gradient_flow(self):
        # Case A: Aux-only
        r_aux, _ = build_cpu_runner(
            depth=True, seed=42, aux_weight=1.0,
            agent_overrides={"latent_weight": 0.0, "latent_recon_weight": 0.0},
        )
        x = make_wm_x(r_aux, B=2, k=8, seed=7)
        # Ensure non-degenerate inputs & target
        self.assertGreater(x["recon_in"].std().item(), 0.05)
        self.assertGreater(x["aux_height_tgt"].std().item(), 0.05)
        x["aux_height_tgt"] = x["aux_height_tgt"].clone().requires_grad_(False)
        roll, err = make_fake_rollout(r_aux, 2, 8, zero_dynamics=True)
        out_aux = r_aux._wm_step_body(x, rollout_fn=roll, err_fn=err, graph=False)
        self.assertIn("aux_height", out_aux)
        self.assertTrue(torch.isfinite(out_aux["aux_height"]).item())
        self.assertFalse(out_aux["aux_height"].requires_grad)

        def grad_norm(mod):
            gs = [p.grad.detach().float() for p in mod.parameters() if p.grad is not None]
            if not gs:
                return 0.0, True
            all_fin = all(torch.isfinite(g).all().item() for g in gs)
            n = math.sqrt(sum(float((g * g).sum().item()) for g in gs))
            return n, all_fin

        enc_n, enc_fin = grad_norm(r_aux.depth_enc)
        head_n, head_fin = grad_norm(r_aux.height_head)
        act_n, act_fin = grad_norm(r_aux.ac.actor)
        dec_n, dec_fin = grad_norm(r_aux.latent_dec)
        self.assertTrue(enc_fin and enc_n > 0.0, f"aux-only depth_enc grad invalid: {enc_n}")
        self.assertTrue(head_fin and head_n > 0.0, f"aux-only height_head grad invalid: {head_n}")
        self.assertTrue(act_fin and act_n == 0.0, f"aux-only ac.actor must have zero/None grad, got {act_n}")
        self.assertTrue(dec_fin and dec_n == 0.0, f"aux-only latent_dec must have zero/None grad, got {dec_n}")
        self.assertIsNone(x["aux_height_tgt"].grad)

        # Case B: Combined loss + single encode_depth call for recon_in
        r_comb, _ = build_cpu_runner(
            depth=True, seed=42, aux_weight=1.0,
            agent_overrides={"latent_weight": 1.0, "latent_recon_weight": 1.0},
        )
        xc = make_wm_x(r_comb, B=2, k=8, seed=7)
        recon_in_ptr = xc["recon_in"].data_ptr()
        encode_ptrs = []
        orig_enc = r_comb.encode_depth
        def spy_enc(inp, amp=True):
            encode_ptrs.append(inp.data_ptr())
            return orig_enc(inp, amp=amp)
        r_comb.encode_depth = spy_enc

        actor_before = {k: v.clone() for k, v in r_comb.ac.actor.state_dict().items()}
        enc_before = {k: v.clone() for k, v in r_comb.depth_enc.state_dict().items()}
        head_before = {k: v.clone() for k, v in r_comb.height_head.state_dict().items()}

        roll_c, err_c = make_fake_rollout(r_comb, 2, 8, zero_dynamics=False)
        out_c = r_comb._wm_step_body(xc, rollout_fn=roll_c, err_fn=err_c, graph=False)
        # Exactly one encode_depth call on recon_in (shared between latent_dec and height_head)
        self.assertEqual(encode_ptrs.count(recon_in_ptr), 1, f"expected 1 recon_in encode call, got {len(encode_ptrs)} total")
        self.assertGreater(out_c["loss"].item(), 0.0)
        self.assertTrue(torch.isfinite(out_c["aux_height"]).item())
        for mod_name in ("depth_enc", "height_head", "latent_dec", "wm"):
            gn, fin = grad_norm(getattr(r_comb, mod_name))
            self.assertTrue(fin and gn > 0.0, f"combined {mod_name} grad invalid: {gn}")
        act_nc, act_finc = grad_norm(r_comb.ac.actor)
        self.assertTrue(act_finc and act_nc == 0.0, f"combined ac.actor grad must be 0, got {act_nc}")
        self.assertIsNone(xc["aux_height_tgt"].grad)

        # Actor unchanged; depth_enc & height_head changed
        for k, v in r_comb.ac.actor.state_dict().items():
            self.assertTrue(torch.equal(actor_before[k], v), f"ac.actor.{k} changed during WM step")
        self.assertTrue(any(not torch.equal(enc_before[k], v) for k, v in r_comb.depth_enc.state_dict().items()))
        self.assertTrue(any(not torch.equal(head_before[k], v) for k, v in r_comb.height_head.state_dict().items()))


# ===========================================================================
# GROUP 3: Real buffer.py + vision.py + mdp.py Indexing, Crop & Alignment
# ===========================================================================
class TestGroup3RealBufferVisionMdpIndexingCropAlignment(unittest.TestCase):
    def _record_and_fill(self, buf: ACPReplayBuffer, steps: int, *, delay_fn=None, done_fn=None, ep_fn=None):
        raw = {k: [] for k in ("depth_frame", "depth1_frame", "depth_clean", "depth1_clean", "s1")}
        ep_hist, d_hist = [], []
        N = buf.N
        for t in range(steps):
            d_val = delay_fn(t) if delay_fn else 0
            dn_val = done_fn(t) if done_fn else False
            ep_val = ep_fn(t) if ep_fn else t
            add_marked_transition(buf, t, done=dn_val, ep_step=ep_val, delay=d_val)
            # Record chronological snapshot (row written is (ptr - 1) % T)
            row = (buf.ptr - 1) % buf.T
            raw["s1"].append(buf.data["s1"][row].cpu().numpy().copy())
            if buf.depth_spec is not None:
                raw["depth_frame"].append(buf.data["depth_frame"][row].cpu().numpy().copy())
                raw["depth1_frame"].append(buf.data["depth1_frame"][row].cpu().numpy().copy())
                if buf.depth_spec.recon_clean:
                    raw["depth_clean"].append(buf.data["depth_clean"][row].cpu().numpy().copy())
                    raw["depth1_clean"].append(buf.data["depth1_clean"][row].cpu().numpy().copy())
                ep_hist.append(buf.data["ep_step"][row].cpu().numpy().copy())
                d_hist.append(buf.data["depth_delay"][row].cpu().numpy().copy())
        return raw, ep_hist, d_hist

    def test_01_indexing_oracle_permuted_envs_partial_br_and_full_512_8_512(self):
        ds = VISION.DepthSpec(8, 20, 30, 5, 1, slice(405, 5205), recon_clean=True)
        offsets = ds.frame_offsets("cpu").tolist()
        # Partial Br not divisible by k (B=10, k=8, Bz=7, Br=19)
        buf = ACPReplayBuffer(T=64, N=12, device="cpu", depth_spec=ds)
        raw, ep_hist, d_hist = self._record_and_fill(buf, 55, delay_fn=lambda t: torch.arange(12) % 2)
        env = torch.tensor([11, 3, 7, 0, 9, 5, 2, 10, 1, 6], dtype=torch.long)
        age0 = torch.tensor([40, 41, 42, 43, 44, 45, 46, 38, 39, 47], dtype=torch.long)
        B, k, Bz, Br = 10, 8, 7, 19
        depth0, depth1, recon_in, recon_tgt = buf.window_depths(age0, env, k, Bz, Br)
        rows = buf._row(age0.unsqueeze(1) + torch.arange(k).unsqueeze(0))
        s1_win = buf.data["s1"][rows, env.unsqueeze(1)]
        flat_s1 = s1_win[:Bz].flatten(0, 1)[:Br]
        self.assertEqual(flat_s1.shape, (Br, 59))
        self.assertEqual(recon_in.shape, (Br, 8, 20, 30))
        self.assertEqual(recon_tgt.shape, (Br, 8, 20, 30))

        for i in range(Br):
            b, j = divmod(i, k)
            a_ij = int(age0[b].item()) + j
            e_b = int(env[b].item())
            np.testing.assert_array_equal(flat_s1[i].numpy(), raw["s1"][a_ij][e_b])
            exp_in = _oracle_reconstruct(raw, ep_hist, d_hist, offsets, a_ij, e_b, is_s1=True, clean=False)
            exp_tgt = _oracle_reconstruct(raw, ep_hist, d_hist, offsets, a_ij, e_b, is_s1=True, clean=True)
            np.testing.assert_array_equal(recon_in[i].numpy(), exp_in)
            np.testing.assert_array_equal(recon_tgt[i].numpy(), exp_tgt)
            np.testing.assert_array_equal(depth1[b, j].numpy(), exp_in)
        for b in range(B):
            exp_d0 = _oracle_reconstruct(raw, ep_hist, d_hist, offsets, int(age0[b].item()), int(env[b].item()), is_s1=False, clean=False)
            np.testing.assert_array_equal(depth0[b].numpy(), exp_d0)

        # Full 512/8/512 profile -> all 8 steps of the first 64 windows
        buf_full = ACPReplayBuffer(T=60, N=8, device="cpu", depth_spec=ds)
        raw_f, ep_f, d_f = self._record_and_fill(buf_full, 55, delay_fn=lambda t: torch.arange(8) % 2)
        torch.manual_seed(42)
        w = buf_full.sample_complete_windows(512, 8)
        self.assertIsNotNone(w)
        d0_f, d1_f, rin_f, rtgt_f = buf_full.window_depths(w["age0"], w["env"], 8, 512, 512)
        self.assertEqual(d0_f.shape, (512, 8, 20, 30))
        self.assertEqual(d1_f.shape, (512, 8, 8, 20, 30))
        self.assertEqual(rin_f.shape, (512, 8, 20, 30))
        flat_f = w["s1"][:512].flatten(0, 1)[:512]
        self.assertEqual(flat_f.shape, (512, 59))
        # Spot check ALL 512 flattened targets against oracle
        for i in range(512):
            b, j = divmod(i, 8)
            a_ij = int(w["age0"][b].item()) + j
            e_b = int(w["env"][b].item())
            self.assertEqual(float(flat_f[i, 0].item()), float(e_b + 100.0))
            self.assertEqual(float(flat_f[i, 1].item()), float(a_ij + 0.5))
            np.testing.assert_array_equal(rin_f[i].numpy(), d1_f[b, j].numpy())
            # Also check delay=0 uses depth1_frame (stream tag 20), delay=1 uses depth_frame (stream tag 10)
            exp_tag = 20 if int(d_f[a_ij][e_b]) == 0 else 10
            self.assertAlmostEqual(float(rin_f[i, -1, 0, 2].item()) * 255.0, float(exp_tag), places=3)
            exp_clean_tag = 40 if int(d_f[a_ij][e_b]) == 0 else 30
            self.assertAlmostEqual(float(rtgt_f[i, -1, 0, 2].item()) * 255.0, float(exp_clean_tag), places=3)

    def test_02_delay_clean_noisy_terminal_interior_padding_wrap_missing_empty(self):
        # 1) recon_clean=False returns noised stack as recon_tgt
        ds_noisy = VISION.DepthSpec(8, 20, 30, 5, 1, slice(405, 5205), recon_clean=False)
        buf_n = ACPReplayBuffer(T=50, N=2, device="cpu", depth_spec=ds_noisy)
        self._record_and_fill(buf_n, 45)
        w_n = buf_n.sample_complete_windows(2, 8)
        _, _, rin_n, rtgt_n = buf_n.window_depths(w_n["age0"], w_n["env"], 8, 2, 16)
        self.assertTrue(torch.equal(rin_n, rtgt_n))

        # 2) Terminal pre-reset s1 allowed on last transition, rejected on interior; ring wrap preserves chronological order
        ds = VISION.DepthSpec(8, 20, 30, 5, 1, slice(405, 5205), recon_clean=True)
        offsets = ds.frame_offsets("cpu").tolist()
        buf = ACPReplayBuffer(T=60, N=2, device="cpu", depth_spec=ds)
        # Write 85 transitions (wraps ring buffer since 85 > 60).
        # Env 0 has done=True at t=80 (last buffered age is 59 -> t=84, so t=80 is age 55);
        # windows ending at t=80 (start t=73, age0=48) are VALID; windows containing t=80 in interior (start t=74..80) are REJECTED!
        def done_fn(t):
            return torch.tensor([t == 80, False], dtype=torch.bool)
        def ep_fn(t):
            e0 = t if t <= 80 else (t - 81)
            return torch.tensor([e0, t], dtype=torch.int32)
        def delay_fn(t):
            return torch.tensor([0, 1], dtype=torch.uint8)
        raw, ep_hist, d_hist = self._record_and_fill(buf, 85, delay_fn=delay_fn, done_fn=done_fn, ep_fn=ep_fn)
        self.assertEqual(buf.size, 60)
        self.assertEqual(buf.ptr, 25)  # wrapped

        # Shift raw/ep/delay to retained chronological window [25..84]
        raw_w = {k: v[-60:] for k, v in raw.items()}
        ep_w = ep_hist[-60:]
        d_w = d_hist[-60:]

        flat_prefix, base, counts, weights, any_win = buf.complete_window_tables(8)
        self.assertTrue(any_win)
        # Reconstruct exact valid boolean mask for env 0
        n = 60 - 8 + 1
        valid_e0 = (flat_prefix[:n].diff(prepend=torch.tensor([0])) > 0).tolist()
        self.assertTrue(valid_e0[48], "window ending on terminal transition (t=80) must be eligible")
        for s_bad in range(49, 53):
            self.assertFalse(valid_e0[s_bad], f"window with interior done (age0={s_bad}) must be rejected")
        # Reset backfill check at t=81 (age 56, ep_step=0): stack should clamp to t=81 for all past channels
        # Check using reconstruct_depth1_stack directly on (age=56, env=0)
        d1_pad = buf.depth1_at(torch.tensor([56]), torch.tensor([0]))
        exp_pad = _oracle_reconstruct(raw_w, ep_w, d_w, offsets, 56, 0, is_s1=True, clean=False)
        np.testing.assert_array_equal(d1_pad[0].numpy(), exp_pad)
        # Missing history check: age0=0..35 with ep_step >= 36 must be rejected for depth_history_back=36
        self.assertEqual(ds.history_back, 36)
        self.assertFalse(valid_e0[35], "age0=35 < depth_history_back=36 must be rejected")
        self.assertTrue(valid_e0[36], "age0=36 == depth_history_back=36 must be eligible")

        # 3) No eligible window (missing history: ep_step > age0 for all retained rows) -> None, 0 scans
        buf_empty = ACPReplayBuffer(T=40, N=2, device="cpu", depth_spec=ds)
        for t in range(10):
            add_marked_transition(buf_empty, t, ep_step=t + 50)  # age0 < min(ep_step, 36) always
        self.assertIsNone(buf_empty.sample_complete_windows(2, 8))
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
        r.buffer = buf_empty
        r.mdp.scan_calls = 0
        self.assertIsNone(r.wm_update())
        self.assertEqual(r.mdp.scan_calls, 0)

    def test_03_wxyz_yaw_flat_stepped_terrain_crop_and_offset(self):
        # Verify wxyz quaternion convention: identity & +90 deg yaw
        q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        c45 = math.cos(math.pi / 4.0)
        s45 = math.sin(math.pi / 4.0)
        q_90 = torch.tensor([[c45, 0.0, 0.0, s45]], dtype=torch.float32)
        R_id = quat_to_mat(q_id)
        R_90 = quat_to_mat(q_90)
        torch.testing.assert_close(R_id[0], torch.eye(3), atol=1e-6, rtol=1e-6)
        exp_R90 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        torch.testing.assert_close(R_90[0], exp_R90, atol=1e-6, rtol=1e-6)

        # Build the exact 11 x 17 y-major planner grid offsets (1.6 m x 1.0 m @ 0.1 m)
        x = torch.arange(-0.8, 0.8 + 0.05, 0.1, dtype=torch.float32)
        y = torch.arange(-0.5, 0.5 + 0.05, 0.1, dtype=torch.float32)
        gx, gy = torch.meshgrid(x, y, indexing="xy")
        offsets = torch.stack((gx.flatten(), gy.flatten()), -1)  # (187, 2)
        self.assertEqual(tuple(offsets.shape), (187, 2))
        max_dist = 2.0

        # Deterministic CPU terrain stub (flat, stepped, and ray miss)
        def terrain_ground_and_miss(world_xy: torch.Tensor):
            wx, wy = world_xy[..., 0], world_xy[..., 1]
            # Miss cell when wx > 10.0
            miss = wx > 10.0
            # Stepped surface (boundaries between 0.1m grid lines): z = 0.4 where wx >= 0.05 else 0.0; elevated corner at (wx >= 0.15, wy >= 0.15) -> 0.7
            z = torch.where(wx >= 0.05, torch.full_like(wx, 0.4), torch.zeros_like(wx))
            z = torch.where((wx >= 0.15) & (wy >= 0.15), torch.full_like(wx, 0.7), z)
            return z, miss

        def stub_scan(bp: torch.Tensor, bR: torch.Tensor, *, flat_mode: bool = False):
            H = yaw_mat(bR)[..., :2, :2]
            xy = bp[:, None, :2] + torch.matmul(offsets.unsqueeze(0), H.transpose(-1, -2))
            if flat_mode:
                g = torch.full(xy.shape[:-1], 0.25, dtype=torch.float32)
                miss = torch.zeros_like(g, dtype=torch.bool)
            else:
                g, miss = terrain_ground_and_miss(xy)
            h = torch.where(miss, torch.full_like(g, max_dist), torch.clamp(bp[:, 2:3] - g, max=max_dist))
            return h.float() - SCAN_OFFSET

        # Verify exact asymmetric crop indices 38..148 by rows
        expected_indices = [r * SCAN_NX + c for r in range(2, 9) for c in range(4, 13)]
        self.assertEqual(len(expected_indices), 63)
        self.assertEqual(expected_indices[0], 38)
        self.assertEqual(expected_indices[-1], 148)
        idx_scan = torch.arange(187, dtype=torch.float32).unsqueeze(0)
        cropped_idx = ACMDP.ACPMDP.tracker_scan(idx_scan)[0].long().tolist()
        self.assertEqual(cropped_idx, expected_indices)

        # Verify flat + stepped + miss with identity and 90 deg yaw
        bp = torch.tensor([
            [0.0, 0.0, 0.85],   # identity on stepped
            [0.0, 0.0, 0.85],   # 90 deg yaw on stepped
            [10.2, 0.0, 0.90],  # triggers miss rays on +x side
        ], dtype=torch.float32)
        bR = torch.cat([R_id, R_90, R_id], dim=0)

        for flat_mode in (True, False):
            full_s = stub_scan(bp, bR, flat_mode=flat_mode)
            got = ACMDP.ACPMDP.tracker_scan(full_s)
            self.assertEqual(tuple(got.shape), (3, 63))
            self.assertEqual(got.dtype, torch.float32)
            # Independent pure-Python calculation
            exp = np.zeros((3, 63), dtype=np.float32)
            for bi in range(3):
                yaw = 0.0 if bi in (0, 2) else (math.pi / 2.0)
                c, s = math.cos(yaw), math.sin(yaw)
                px, py, pz = bp[bi].tolist()
                out_i = 0
                for rr in range(2, 9):
                    for cc in range(4, 13):
                        ox, oy = offsets[rr * SCAN_NX + cc].tolist()
                        wx = px + c * ox - s * oy
                        wy = py + s * ox + c * oy
                        if flat_mode:
                            dist = min(pz - 0.25, max_dist)
                        elif wx > 10.0:
                            dist = max_dist
                        else:
                            gz = 0.7 if (wx >= 0.15 and wy >= 0.15) else (0.4 if wx >= 0.05 else 0.0)
                            dist = min(pz - gz, max_dist)
                        exp[bi, out_i] = dist - 0.5
                        out_i += 1
            max_err = float(np.abs(got.numpy() - exp).max())
            self.assertLessEqual(max_err, 1e-6, f"flat_mode={flat_mode} max_err={max_err}")

    def test_04_nan_inf_and_bad_layout_abort_before_optimizer_or_graph(self):
        ds = VISION.DepthSpec(8, 20, 30, 5, 1, slice(405, 5205), recon_clean=True)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            for use_graph in (False, True):
                with self.subTest(bad_val=bad_val, cuda_graph_wm=use_graph):
                    r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
                    r.cfg["cuda_graph_wm"] = use_graph
                    r.buffer = ACPReplayBuffer(T=50, N=2, device="cpu", depth_spec=ds)
                    for t in range(45):
                        add_marked_transition(r.buffer, t, delay=0)
                    r.mdp.bad_scan_value = bad_val
                    calls = {"body": 0, "graph": 0, "step": 0}
                    r._wm_step_body = lambda *a, **k: (calls.__setitem__("body", calls["body"] + 1) or {})
                    r._captured_wm = lambda *a, **k: (calls.__setitem__("graph", calls["graph"] + 1) or {})
                    orig_step = r.opt_wm.step
                    r.opt_wm.step = lambda *a, **k: (calls.__setitem__("step", calls["step"] + 1) or orig_step(*a, **k))
                    before = copy.deepcopy(module_states(r))
                    with self.assertRaises(FloatingPointError):
                        r.wm_update()
                    self.assertEqual(calls, {"body": 0, "graph": 0, "step": 0})
                    for nm in before:
                        assert_state_dicts_equal(self, before[nm], module_states(r)[nm], nm)

        # Invalid shape & dtype raise RuntimeError before body/graph/step
        for bad_fn in (
            lambda bp, bR: torch.zeros(bp.shape[0], 187, dtype=torch.float64),
            lambda bp, bR: torch.zeros(bp.shape[0], 187, dtype=torch.float32)[:, :187],  # overridden by tracker_scan below
        ):
            r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
            r.buffer = ACPReplayBuffer(T=50, N=2, device="cpu", depth_spec=ds)
            for t in range(45):
                add_marked_transition(r.buffer, t, delay=0)
            if bad_fn is not None:
                r.mdp.custom_scan_fn = bad_fn
            if bad_fn(torch.zeros(1, 3), torch.eye(3).unsqueeze(0)).dtype == torch.float32:
                r.mdp.tracker_scan = lambda s: torch.zeros(s.shape[0], 62, dtype=torch.float32)
            calls = {"body": 0, "graph": 0}
            r._wm_step_body = lambda *a, **k: calls.__setitem__("body", calls["body"] + 1)
            r._captured_wm = lambda *a, **k: calls.__setitem__("graph", calls["graph"] + 1)
            with self.assertRaises(RuntimeError):
                r.wm_update()
            self.assertEqual(calls, {"body": 0, "graph": 0})


# ===========================================================================
# GROUP 4: Sidecar Persistence, Backward Compat, Inference Purity & Scripts
# ===========================================================================
class TestGroup4PersistenceCompatInferenceAndScripts(unittest.TestCase):
    def _save_enabled_after_step(self, tag: str, seed: int = 42):
        r, _ = build_cpu_runner(depth=True, seed=seed, aux_weight=1.0)
        x = make_wm_x(r, B=2, k=8, seed=11)
        roll, err = make_fake_rollout(r, 2, 8)
        r._wm_step_body(x, rollout_fn=roll, err_fn=err, graph=False)
        r.it = 1
        r.sim_steps = 128
        r.wall_offset = 1.25
        ck = SUITE_TMP / f"{tag}_model_1.pt"
        r.save(str(ck))
        return r, ck

    def _fresh_loaded_runner(self, ck: Path, *, depth: bool = True, seed: int = 42, aux_weight: float = 1.0, drop_aux_key: bool = False):
        r2, _ = build_cpu_runner(depth=depth, seed=seed, aux_weight=aux_weight, drop_aux_key=drop_aux_key, setup=False)
        r2.load(str(ck))
        with patch_runner_module(RM):
            r2.setup_training()
        return r2

    def test_01_strict_sidecar_roundtrip_and_identical_next_step(self):
        r1, ck = self._save_enabled_after_step("roundtrip")
        r2 = self._fresh_loaded_runner(ck, depth=True, seed=42, aux_weight=1.0)

        self.assertEqual(r1.it, r2.it)
        self.assertEqual(r1.sim_steps, r2.sim_steps)
        self.assertEqual(r1.wall_offset, r2.wall_offset)
        for nm in module_states(r1):
            assert_state_dicts_equal(self, module_states(r1)[nm], module_states(r2)[nm], f"reload {nm}")
        assert_opt_equal(self, opt_structure(r1), opt_structure(r2), "reload optimizer")

        # Identical subsequent fixed update on both runners
        x_next = make_wm_x(r1, B=2, k=8, seed=99)
        out1 = r1._wm_step_body(copy.deepcopy(x_next), rollout_fn=make_fake_rollout(r1, 2, 8)[0], err_fn=make_fake_rollout(r1, 2, 8)[1], graph=False)
        out2 = r2._wm_step_body(copy.deepcopy(x_next), rollout_fn=make_fake_rollout(r2, 2, 8)[0], err_fn=make_fake_rollout(r2, 2, 8)[1], graph=False)
        self.assertEqual(set(out1.keys()), set(out2.keys()))
        for k in out1:
            self.assertTrue(torch.equal(out1[k], out2[k]), f"next-step output {k} differs")
        for nm in module_states(r1):
            assert_state_dicts_equal(self, module_states(r1)[nm], module_states(r2)[nm], f"next-step {nm}")
        assert_opt_equal(self, opt_structure(r1), opt_structure(r2), "next-step optimizer")

    def test_02_archived_disabled_sidecar_loads_cleanly_when_disabled(self):
        r_dis, _ = build_cpu_runner(depth=True, seed=42, drop_aux_key=True)
        roll, err = make_fake_rollout(r_dis, 2, 8)
        r_dis._wm_step_body(make_wm_x(r_dis, B=2, k=8, seed=5), rollout_fn=roll, err_fn=err, graph=False)
        r_dis.it = 1
        ck = SUITE_TMP / "arch_dis_model_1.pt"
        r_dis.save(str(ck))
        # Simulate archived sidecar without aux_height_weight key
        side = Path(r_dis._sidecar(str(ck)))
        sc = torch.load(side, weights_only=False)
        sc["cfg"].pop("aux_height_weight", None)
        sc.pop("height_head", None)
        torch.save(sc, side)

        r_re = self._fresh_loaded_runner(ck, depth=True, seed=42, drop_aux_key=True)
        self.assertIsNone(r_re.height_head)
        assert_state_dicts_equal(self, r_dis.wm.state_dict(), r_re.wm.state_dict(), "arch_dis wm")
        assert_state_dicts_equal(self, r_dis.latent_dec.state_dict(), r_re.latent_dec.state_dict(), "arch_dis latent_dec")

    def test_03_sidecar_rejections_matrix(self):
        _, base_ck = self._save_enabled_after_step("reject_base")
        base_side = Path(RM.ACPRunner._sidecar(str(base_ck)))

        def clone_mutated(name: str, mutator):
            m_ck = SUITE_TMP / f"{name}_model_1.pt"
            s_ck = Path(RM.ACPRunner._sidecar(str(m_ck)))
            shutil.copy2(base_ck, m_ck)
            sc = torch.load(base_side, weights_only=False)
            mutator(sc)
            torch.save(sc, s_ck)
            return m_ck

        cases = [
            ("missing_head", lambda sc: sc.pop("height_head"), RuntimeError, True, 1.0),
            ("head_not_dict", lambda sc: sc.__setitem__("height_head", [1, 2, 3]), RuntimeError, True, 1.0),
            ("extra_key", lambda sc: sc["height_head"].__setitem__("extra", torch.zeros(1)), RuntimeError, True, 1.0),
            ("missing_key", lambda sc: sc["height_head"].pop("2.bias"), RuntimeError, True, 1.0),
            ("wrong_shape", lambda sc: sc["height_head"].__setitem__("2.bias", torch.zeros(62)), RuntimeError, True, 1.0),
            ("wrong_dtype_f64", lambda sc: sc["height_head"].__setitem__("2.bias", sc["height_head"]["2.bias"].double()), RuntimeError, True, 1.0),
            ("wrong_dtype_f16", lambda sc: sc["height_head"].__setitem__("2.bias", sc["height_head"]["2.bias"].half()), RuntimeError, True, 1.0),
            ("nonfinite_nan", lambda sc: sc["height_head"].__setitem__("2.bias", torch.full((63,), float("nan"))), FloatingPointError, True, 1.0),
            ("nonfinite_inf", lambda sc: sc["height_head"].__setitem__("0.bias", torch.full((128,), float("inf"))), FloatingPointError, True, 1.0),
            ("weight_mismatch_0", lambda sc: sc["cfg"].__setitem__("aux_height_weight", 0.0), RuntimeError, True, 1.0),
            ("weight_mismatch_05", lambda sc: sc["cfg"].__setitem__("aux_height_weight", 0.5), RuntimeError, True, 1.0),
            ("invalid_weight_str", lambda sc: sc["cfg"].__setitem__("aux_height_weight", "bad"), RuntimeError, True, 1.0),
            ("invalid_weight_none", lambda sc: sc["cfg"].__setitem__("aux_height_weight", None), RuntimeError, True, 1.0),
            ("missing_latent_dec", lambda sc: sc.pop("latent_dec"), RuntimeError, True, 1.0),
            ("enabled_to_disabled", lambda sc: sc["cfg"].__setitem__("aux_height_weight", 0.0), RuntimeError, True, 0.0),
            ("incompatible_opt", lambda sc: sc.__setitem__("opt_wm", {"muon_adam": False}), ValueError, True, 1.0),
        ]
        for name, mut, exc_t, is_depth, active_w in cases:
            with self.subTest(case=name):
                ck = clone_mutated(name, mut)
                with self.assertRaises(exc_t):
                    self._fresh_loaded_runner(ck, depth=is_depth, seed=42, aux_weight=active_w)

    def test_04_height_mode_sidecar_aux_mismatch_characterization(self):
        """Assert D #13 fixed contract: height-mode reloads normalize aux_height_weight to 0.0,
        while unexpected 'height_head' on height or disabled-depth sidecars still raises RuntimeError."""
        # Case A: archived height sidecar (missing aux_height_weight) -> active height runner with aux_height_weight=1.0
        r_h, _ = build_cpu_runner(depth=False, seed=42, drop_aux_key=True)
        r_h.it = 1
        ck_arch = SUITE_TMP / "height_arch_model_1.pt"
        r_h.save(str(ck_arch))
        side_arch = Path(r_h._sidecar(str(ck_arch)))
        sc_arch = torch.load(side_arch, weights_only=False)
        sc_arch["cfg"].pop("aux_height_weight", None)
        sc_arch.pop("height_head", None)
        torch.save(sc_arch, side_arch)
        r_re1 = self._fresh_loaded_runner(ck_arch, depth=False, seed=42, aux_weight=1.0)
        self.assertIsNone(r_re1.height_head)
        assert_state_dicts_equal(self, r_h.wm.state_dict(), r_re1.wm.state_dict(), "height arch->1.0 wm")

        # Case B (vice versa): height sidecar with aux_height_weight=1.0 -> active height runner missing aux_height_weight / 0.0
        r_h1, _ = build_cpu_runner(depth=False, seed=42, aux_weight=1.0)
        r_h1.it = 1
        ck_h1 = SUITE_TMP / "height_aux1_model_1.pt"
        r_h1.save(str(ck_h1))
        for drop_key, tag in ((True, "missing"), (False, "zero")):
            with self.subTest(case=f"height_aux1_to_{tag}"):
                r_re2 = self._fresh_loaded_runner(ck_h1, depth=False, seed=42, aux_weight=0.0, drop_aux_key=drop_key)
                self.assertIsNone(r_re2.height_head)
                assert_state_dicts_equal(self, r_h1.wm.state_dict(), r_re2.wm.state_dict(), f"height 1.0->{tag} wm")

        # Case C: unexpected 'height_head' on height sidecar STILL raises RuntimeError
        ck_bad_h = SUITE_TMP / "height_unexpected_head_model_1.pt"
        side_bad_h = Path(RM.ACPRunner._sidecar(str(ck_bad_h)))
        shutil.copy2(ck_arch, ck_bad_h)
        sc_bad_h = torch.load(side_arch, weights_only=False)
        sc_bad_h["height_head"] = {"0.weight": torch.zeros(128, 64, dtype=torch.float32)}
        torch.save(sc_bad_h, side_bad_h)
        for active_w in (0.0, 1.0):
            with self.subTest(case=f"height_unexpected_head_active_{active_w}"):
                with self.assertRaises(RuntimeError) as ctx:
                    self._fresh_loaded_runner(ck_bad_h, depth=False, seed=42, aux_weight=active_w)
                self.assertIn("height_head", str(ctx.exception))

        # Case D: unexpected 'height_head' on disabled-depth sidecar STILL raises RuntimeError
        r_dis, _ = build_cpu_runner(depth=True, seed=42, aux_weight=0.0)
        r_dis.it = 1
        ck_bad_d = SUITE_TMP / "depth_dis_unexpected_head_model_1.pt"
        side_bad_d = Path(RM.ACPRunner._sidecar(str(ck_bad_d)))
        r_dis.save(str(ck_bad_d))
        sc_bad_d = torch.load(side_bad_d, weights_only=False)
        sc_bad_d["height_head"] = {"0.weight": torch.zeros(128, 64, dtype=torch.float32)}
        torch.save(sc_bad_d, side_bad_d)
        with self.assertRaises(RuntimeError) as ctx:
            self._fresh_loaded_runner(ck_bad_d, depth=True, seed=42, aux_weight=0.0)
        self.assertIn("height_head", str(ctx.exception))

    def test_05_missing_latent_dec_partial_mutation_check(self):
        """Assert C atomicity fix: missing 'latent_dec' raises RuntimeError BEFORE mutating height_head (or wm)."""
        r1, base_ck = self._save_enabled_after_step("partial_mut_base")
        m_ck = SUITE_TMP / "partial_mut_model_1.pt"
        s_ck = Path(RM.ACPRunner._sidecar(str(m_ck)))
        shutil.copy2(base_ck, m_ck)
        sc = torch.load(RM.ACPRunner._sidecar(str(base_ck)), weights_only=False)
        sc.pop("latent_dec")
        torch.save(sc, s_ck)

        r2, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0, setup=True)
        head_before = {k: v.clone() for k, v in r2.height_head.state_dict().items()}
        wm_before = {k: v.clone() for k, v in r2.wm.state_dict().items()}
        r2.load(str(m_ck))
        with self.assertRaises(RuntimeError) as ctx:
            r2._load_sidecar(str(m_ck))
        self.assertIn("latent_dec", str(ctx.exception))
        # Both height_head and wm must remain bitwise identical to pre-load state.
        assert_state_dicts_equal(self, head_before, r2.height_head.state_dict(), "missing latent_dec height_head")
        assert_state_dicts_equal(self, wm_before, r2.wm.state_dict(), "missing latent_dec wm")
        mutated = any(not torch.equal(head_before[k], r2.height_head.state_dict()[k]) for k in AUX_HEAD_KEYS)
        self.assertFalse(mutated, "height_head was mutated before missing latent_dec RuntimeError")

    def test_06_inference_purity_poisoned_head_and_weight_mutation(self):
        r, _ = build_cpu_runner(depth=True, seed=42, aux_weight=1.0, N=4)
        calls = {"head": 0}

        def poisoned_forward(*args, **kwargs):
            calls["head"] += 1
            raise RuntimeError("height_head must never execute during policy inference")

        r.height_head.forward = poisoned_forward
        g = torch.Generator().manual_seed(1234)
        obs = torch.randn(4, 5205, generator=g)
        r.ac.eval()
        r.pol_norm.eval()
        with torch.no_grad():
            a1 = r.ac.act_inference(r.pol_norm(obs)).clone()
        self.assertEqual(tuple(a1.shape), (4, 23))
        self.assertTrue(torch.isfinite(a1).all().item())
        self.assertEqual(calls["head"], 0)

        # Mutate height_head weights wildly and verify bitwise identical inference
        with torch.no_grad():
            for p in r.height_head.parameters():
                p.add_(123.45)
        with torch.no_grad():
            a2 = r.ac.act_inference(r.pol_norm(obs)).clone()
        self.assertEqual(calls["head"], 0)
        self.assertTrue(torch.equal(a1, a2))

    def test_07_budget_ledger_p3b_unit(self):
        with tempfile.TemporaryDirectory(dir=str(SUITE_TMP)) as td:
            led_path = Path(td) / "budget_ledger.json"
            ps_path = Path(td) / "PROJECT_STATE.json"
            ps_path.write_text(json.dumps({
                "status": "RUNNING",
                "phase3b_start": {"start_iso": "2027-01-01T18:00:00+08:00", "start_epoch": 1798797600.0},
            }), encoding="utf-8")

            # Production canonical path enforcement
            ok, err = BL.validate_ledger_path(led_path, allow_test_ledger_path=False)
            self.assertFalse(ok)
            self.assertIn("non-canonical", err)
            ok_trav, _ = BL.validate_ledger_path(Path(td) / ".." / "x.json", allow_test_ledger_path=True)
            self.assertFalse(ok_trav)

            # Initialize & verify baseline + advisory-only flags
            led = BL.default_ledger(ps_path)
            self.assertAlmostEqual(led["project_gpu_cumulative"]["prior_used_s"], 272681.64809309767, places=6)
            self.assertFalse(led["server_rental_tracking"]["hard_rental_cap_enforced"])
            self.assertFalse(led["server_rental_tracking"]["obsolete_20h_rental_cap_revived"])
            self.assertFalse(led["server_rental_tracking"]["auto_shutdown_enabled"])
            BL.atomic_json(led_path, led)

            # Reserve -> update -> single-use handshake consume -> double-consume rejected -> append_run
            BL.reserve_active_run(
                led_path,
                {"run_id": "unit_r1", "handshake_token": "tok_abc", "kind": "smoke"},
                project_state_path=ps_path,
                _allow_test_ledger_path=True,
            )
            BL.update_active_run(
                led_path, run_id="unit_r1", handshake_token="tok_abc",
                updates={"child_pid": 999999}, project_state_path=ps_path, _allow_test_ledger_path=True,
            )
            ok1, errs1, _ = BL.verify_active_run_ownership(
                led_path, run_id="unit_r1", handshake_token="tok_abc",
                project_state_path=ps_path, consume_handshake=True, _allow_test_ledger_path=True,
            )
            self.assertTrue(ok1, errs1)
            ok2, errs2, _ = BL.verify_active_run_ownership(
                led_path, run_id="unit_r1", handshake_token="tok_abc",
                project_state_path=ps_path, consume_handshake=True, _allow_test_ledger_path=True,
            )
            self.assertFalse(ok2)
            out = BL.append_run(
                led_path, {"run_id": "unit_r1", "wall_s": 120.0, "kind": "smoke", "status": "ok"},
                project_state_path=ps_path, _allow_test_ledger_path=True,
            )
            self.assertAlmostEqual(out["phase3b_budget"]["phase3b_gpu_used_s"], 120.0, places=6)
            self.assertAlmostEqual(out["phase3b_budget"]["project_total_gpu_used_s"], 272681.64809309767 + 120.0, places=6)
            self.assertIsNone(out.get("active_run"))

    def test_08_config_diff_ir_vs_archived_json(self):
        path = PROTOCOL_DIR / "config_diff_ir_vs_archived.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(doc.get("ok"))
        self.assertEqual(set(doc["arms"].keys()), {"arm_dp42_d", "arm_dp43_d"})
        for arm, exp_comp, exp_seed in (("arm_dp42_d", "B42-D", 42), ("arm_dp43_d", "B43-D", 43)):
            a = doc["arms"][arm]
            self.assertTrue(a["ok"])
            self.assertTrue(a["only_aux_height_weight_changed"])
            self.assertEqual(a["comparator"], exp_comp)
            self.assertEqual(a["seed"], exp_seed)
            self.assertEqual(a["aux_height_weight"], 1.0)
            self.assertEqual(a["agent_diff"]["unexpected"], [])
            self.assertEqual(a["env_diff"]["unexpected"], [])
            self.assertEqual(a["env_diff"]["non_device_diff_count"], 0)
            allowed_paths = {d["path"] for d in a["agent_diff"]["allowed"]}
            self.assertEqual(allowed_paths, {"/aux_height_weight", "/run_name"})

    def test_09_hook_constants_and_allowlist_helper(self):
        hook_path = HOOK_DIR / "phase3b_depth_hook.py"
        spec = importlib.util.spec_from_file_location("_p3b_hook_unit", str(hook_path))
        mod = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory(dir=str(SUITE_TMP)) as td:
            with mock.patch.dict(os.environ, {"P3B_EXPECTED_AUX_HEIGHT_WEIGHT": "1.0", "P1B_PASSIVE_DIR": td}):
                spec.loader.exec_module(mod)
        self.assertEqual(mod.AUX_HEAD_TENSOR_COUNT, 4)
        self.assertEqual(mod.AUX_HEAD_PARAM_COUNT, 16447)
        self.assertEqual(mod.AUX_HEAD_KEYS, AUX_HEAD_KEYS)
        self.assertEqual(mod.AUX_HEAD_SHAPES, {"0.weight": (128, 64), "0.bias": (128,), "2.weight": (63, 128), "2.bias": (63,)})
        self.assertTrue(mod._is_allowed_aux_agent_diff("/aux_height_weight", 1.0, "<MISSING>"))
        self.assertFalse(mod._is_allowed_aux_agent_diff("/aux_height_weight", 0.0, "<MISSING>"))
        self.assertFalse(mod._is_allowed_aux_agent_diff("/aux_height_weight", True, "<MISSING>"))
        self.assertFalse(mod._is_allowed_aux_agent_diff("/aux_height_weight", float("nan"), "<MISSING>"))
        self.assertFalse(mod._is_allowed_aux_agent_diff("/aux_height_weight", 1.0, 0.0))
        self.assertFalse(mod._is_allowed_aux_agent_diff("/other", 1.0, "<MISSING>"))

    def test_10_train_smoke_eval_static_and_resume_validator(self):
        # Train script resume validator on synthetic same-arm checkpoint inside temp dir
        with tempfile.TemporaryDirectory(dir=str(SUITE_TMP)) as td:
            fake_arm_root = Path(td) / "arm_dp42_d"
            fake_arm_root.mkdir(parents=True)
            m_ck = fake_arm_root / "model_2.pt"
            s_ck = fake_arm_root / "acp_state_2.pt"
            hh = {
                "0.weight": torch.zeros(128, 64, dtype=torch.float32),
                "0.bias": torch.zeros(128, dtype=torch.float32),
                "2.weight": torch.zeros(63, 128, dtype=torch.float32),
                "2.bias": torch.zeros(63, dtype=torch.float32),
            }
            good_side = {
                "wm": {},
                "latent_dec": {"out.weight": torch.zeros(1)},
                "height_head": hh,
                "cfg": {"aux_height_weight": 1.0, "seed": 42},
                "iteration": 2,
                "opt_wm": {
                    "muon_adam": True,
                    "adam": {"state": {0: {"step": torch.tensor(20.0), "exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)}}},
                    "muon": {"state": {0: {"momentum_buffer": torch.zeros(1)}}},
                },
            }
            torch.save({"iter": 2}, m_ck)
            torch.save(good_side, s_ck)
            with mock.patch.dict(TR.ARMS["arm_dp42_d"], {"experiment_rel": str(fake_arm_root)}):
                res_ok = TR.verify_resume_checkpoint_cpu("arm_dp42_d", m_ck)
                self.assertTrue(res_ok["ok"], res_ok)
                self.assertEqual(res_ok["height_head_params"], 16447)

                # Reject missing height_head
                bad1 = copy.deepcopy(good_side)
                bad1.pop("height_head")
                torch.save(bad1, s_ck)
                self.assertFalse(TR.verify_resume_checkpoint_cpu("arm_dp42_d", m_ck)["ok"])

                # Reject wrong aux_height_weight
                bad2 = copy.deepcopy(good_side)
                bad2["cfg"]["aux_height_weight"] = 0.0
                torch.save(bad2, s_ck)
                self.assertFalse(TR.verify_resume_checkpoint_cpu("arm_dp42_d", m_ck)["ok"])

                # Reject wrong Adam step count
                bad3 = copy.deepcopy(good_side)
                bad3["opt_wm"]["adam"]["state"][0]["step"] = torch.tensor(19.0)
                torch.save(bad3, s_ck)
                self.assertFalse(TR.verify_resume_checkpoint_cpu("arm_dp42_d", m_ck)["ok"])

                # Reject missing latent_dec
                bad4 = copy.deepcopy(good_side)
                bad4.pop("latent_dec")
                torch.save(bad4, s_ck)
                self.assertFalse(TR.verify_resume_checkpoint_cpu("arm_dp42_d", m_ck)["ok"])

                # Reject non-finite height_head
                bad5 = copy.deepcopy(good_side)
                bad5["height_head"]["2.bias"] = torch.full((63,), float("nan"), dtype=torch.float32)
                torch.save(bad5, s_ck)
                self.assertFalse(TR.verify_resume_checkpoint_cpu("arm_dp42_d", m_ck)["ok"])

                # Reject cross-arm / outside experiment_rel path
                outside = Path(td) / "model_2.pt"
                torch.save({"iter": 2}, outside)
                self.assertFalse(TR.verify_resume_checkpoint_cpu("arm_dp42_d", outside)["ok"])

        # Smoke script constants
        self.assertEqual(SM.AUX_HEAD_KEYS, AUX_HEAD_KEYS)
        self.assertEqual(SM.AUX_HEAD_PARAM_COUNT, 16447)
        self.assertEqual((SM.TRACKER_Y, SM.TRACKER_X, SM.SCAN_OFFSET), (slice(2, 9), slice(4, 13), 0.5))

        # Eval script matrix constants
        self.assertEqual(set(EV.P3B_ARMS.keys()), {"arm_dp42_d", "arm_dp43_d"})
        self.assertEqual(len(EV.P3B_FINAL_VARIANTS), 5)  # x 2 seeds = 10 final evaluations
        self.assertEqual(EV.P3B_MIDPOINT_VARIANTS, (("robust", 42),))
        self.assertEqual(EV.AUX_HEAD_PARAM_COUNT, 16447)
        self.assertEqual(EV.AUX_HEAD_ADAM_ENTRIES_EXPECTED, 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
