#!/usr/bin/env python3
"""Phase 3C T0-B CPU-only unit tests (strictly no GPU).

Run with either:
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python -m pytest -v artifacts/phase3c/scripts/tests/test_p3c_diag_cpu.py
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /root/gpufree-data/ACP/.conda/acp/bin/python -m unittest -v artifacts/phase3c/scripts/tests/test_p3c_diag_cpu.py
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

# Keep any optional CPU caches (e.g. Warp) on the project disk before torch/InstinctMJ imports.
_ROOT_EARLY = Path(__file__).resolve().parents[4]
os.environ.setdefault("XDG_CACHE_HOME", str(_ROOT_EARLY / ".cache"))

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = _ROOT_EARLY
SCRIPTS = ROOT / "artifacts/phase3c/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import budget_ledger_p3c as BL  # noqa: E402
import p3c_common as C  # noqa: E402
import run_p3c_collect_snapshots as CS  # noqa: E402
import run_p3c_frozen_diag as FD  # noqa: E402


def _write_ps(path: Path, *, phase: str = "phase3c", status: str = "RUNNING", pause_reason: str | None = None, start_epoch: float = 1798866796.181463) -> Path:
    obj = {"phase": phase, "status": status, "pause_reason": pause_reason, "updated_at": "2027-01-02T13:13:16+08:00",
           "phase3c_start": {"start_iso": BL.epoch_to_iso(start_epoch), "start_epoch": start_epoch}}
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def _run_rec(run_id: str, start: float, end: float, *, status: str = "completed", exit_code: int = 0) -> dict:
    return {
        "run_id": run_id, "pid": 12345, "cmd": f"python -c 'run {run_id}'", "status": status, "exit_code": exit_code,
        "start_epoch": float(start), "end_epoch": float(end), "peak_vram_mib": 321.5,
        # Deliberately bogus caller-provided ISO strings must be ignored and re-derived from epochs.
        "start_iso": "1999-01-01T00:00:00+00:00", "end_iso": "1999-01-01T00:00:00+00:00",
    }


class TestBudgetLedgerP3C(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
        self.tmpdir = tempfile.TemporaryDirectory(prefix="p3c_ledger_test_", dir=str(ROOT / "tmp"))
        self.tmp = Path(self.tmpdir.name)
        self.ps = _write_ps(self.tmp / "PROJECT_STATE.json")
        self.led = self.tmp / "budget_ledger.json"

    def tearDown(self):
        self.tmpdir.cleanup()

    def _init(self):
        return BL.init_ledger(self.led, project_state_path=self.ps, _allow_test_ledger_path=True)

    def test_phase3b_baseline_read_only_and_prior_values(self):
        sha_before = C.sha256_file(BL.PHASE3B_LEDGER_PATH)
        self.assertEqual(sha_before, BL.PHASE3B_LEDGER_SHA256)
        led = self._init()
        self.assertEqual(C.sha256_file(BL.PHASE3B_LEDGER_PATH), sha_before)
        self.assertEqual(led["schema_version"], "phase3c_budget_ledger_v1")
        self.assertEqual(led["phase"], "phase3c")
        self.assertEqual(led["project_gpu_cumulative"]["prior_ledger_sha256"], BL.PHASE3B_LEDGER_SHA256)
        self.assertAlmostEqual(led["project_gpu_cumulative"]["prior_used_s"], 300040.8903313808, places=6)
        self.assertAlmostEqual(led["project_gpu_cumulative"]["prior_used_h"], 83.34469175871689, places=6)
        self.assertAlmostEqual(led["project_gpu_cumulative"]["phase3b_gpu_used_s"], 27359.242238283157, places=6)
        self.assertFalse(led["server_rental_tracking"]["hard_rental_cap_enforced"])
        self.assertEqual(led["phase3c_budget"]["phase3c_gpu_used_s"], 0.0)
        self.assertEqual(led["phase3c_budget"]["sum_diff_s"], 0.0)
        self.assertIsNone(led["active_run"])
        # Re-loading an existing ledger also verifies the baseline and preserves fields.
        led2 = BL.load_ledger(self.led, project_state_path=self.ps, _allow_test_ledger_path=True)
        self.assertEqual(led2["project_gpu_cumulative"]["prior_ledger_sha256"], BL.PHASE3B_LEDGER_SHA256)
        self.assertEqual(C.sha256_file(BL.PHASE3B_LEDGER_PATH), sha_before)

    def test_start_iso_from_start_epoch_and_sum_diff_zero(self):
        self._init()
        tok = "tok-a"
        BL.reserve_run(self.led, run_id="run1", kind="snapshot_collect", tag="pool", cmd="cmd1", handshake_token=tok, project_state_path=self.ps, _allow_test_ledger_path=True)
        ok, errs = BL.verify_child_ownership(self.led, run_id="run1", handshake_token=tok, pid=4242, project_state_path=self.ps, _allow_test_ledger_path=True)
        self.assertTrue(ok, errs)
        ok2, errs2 = BL.verify_child_ownership(self.led, run_id="run1", handshake_token=tok, pid=4242, project_state_path=self.ps, _allow_test_ledger_path=True)
        self.assertFalse(ok2)
        self.assertTrue(any("consumed" in e for e in errs2))
        start, end = 1700000000.0, 1700000123.4
        rec = _run_rec("run1", start, end)
        rec["pid"] = 4242
        led = BL.finalize_run(self.led, rec, project_state_path=self.ps, _allow_test_ledger_path=True)
        got = led["runs"][0]
        self.assertEqual(got["start_iso"], BL.epoch_to_iso(start))
        self.assertEqual(got["end_iso"], BL.epoch_to_iso(end))
        self.assertNotEqual(got["start_iso"], got["end_iso"])
        self.assertNotEqual(got["start_iso"], "1999-01-01T00:00:00+00:00")
        self.assertAlmostEqual(got["elapsed_s"], end - start, places=9)
        self.assertAlmostEqual(got["wall_s"], end - start, places=9)
        self.assertEqual(got["iso_derived_from_epoch"], True)
        self.assertAlmostEqual(led["phase3c_budget"]["phase3c_gpu_used_s"], end - start, places=9)
        self.assertEqual(led["phase3c_budget"]["sum_diff_s"], 0.0)
        self.assertTrue(led["phase3c_budget"]["sum_check_passed"])
        self.assertAlmostEqual(led["phase3c_budget"]["project_total_gpu_used_s"], 300040.8903313808 + (end - start), places=6)
        self.assertIsNone(led["active_run"])
        # Second run and exact summation.
        BL.reserve_run(self.led, run_id="run2", kind="frozen_diag", tag="ckpt", cmd="cmd2", handshake_token="tok-b", project_state_path=self.ps, _allow_test_ledger_path=True)
        BL.finalize_run(self.led, _run_rec("run2", 1700000200.0, 1700000250.25), project_state_path=self.ps, _allow_test_ledger_path=True)
        led = BL.load_ledger(self.led, project_state_path=self.ps, _allow_test_ledger_path=True)
        used = (end - start) + (1700000250.25 - 1700000200.0)
        self.assertEqual(len(led["runs"]), 2)
        self.assertAlmostEqual(led["phase3c_budget"]["phase3c_gpu_used_s"], used, places=9)
        self.assertAlmostEqual(led["phase3c_budget"]["sum_of_elapsed_s"], used, places=9)
        self.assertEqual(led["phase3c_budget"]["sum_diff_s"], 0.0)
        self.assertEqual(led["runs"][1]["start_iso"], BL.epoch_to_iso(1700000200.0))
        self.assertEqual(led["runs"][1]["end_iso"], BL.epoch_to_iso(1700000250.25))
        # Rental wall-clock is strictly separate and computed from phase3c_start_epoch.
        snap = BL.budget_snapshot(led, now_epoch=1798866796.181463 + 3600.0)
        self.assertAlmostEqual(snap["phase3c_rental_wall_s"], 3600.0, places=6)
        self.assertEqual(snap["hard_rental_cap_enforced"], False)
        self.assertAlmostEqual(snap["phase3c_gpu_used_s"], used, places=9)

    def test_paused_guard_and_wrong_phase(self):
        self._init()
        for status in ("PAUSED_QUOTA", "PAUSED_USER", "PAUSING"):
            ps = _write_ps(self.tmp / f"ps_{status}.json", status=status)
            ok, errs, info = BL.check_project_state_launchable(ps)
            self.assertFalse(ok, status)
            self.assertTrue(any("paused" in e.lower() for e in errs))
            with self.assertRaises(RuntimeError):
                BL.reserve_run(self.led, run_id=f"r_{status}", kind="k", tag="t", cmd="c", handshake_token="tok", project_state_path=ps, _allow_test_ledger_path=True)
        ps_wrong = _write_ps(self.tmp / "ps_wrong_phase.json", phase="phase2b")
        ok, errs, _ = BL.check_project_state_launchable(ps_wrong)
        self.assertFalse(ok)
        self.assertTrue(any("phase3c" in e for e in errs))
        ps_paused_reason = _write_ps(self.tmp / "ps_reason.json", status="RUNNING", pause_reason="PAUSED_QUOTA")
        ok, errs, _ = BL.check_project_state_launchable(ps_paused_reason)
        self.assertFalse(ok)
        # Active run reserved under RUNNING, then PROJECT_STATE becomes paused: child ownership refuses.
        BL.reserve_run(self.led, run_id="r_pause", kind="k", tag="t", cmd="c", handshake_token="tokp", project_state_path=self.ps, _allow_test_ledger_path=True)
        ok, errs = BL.verify_child_ownership(self.led, run_id="r_pause", handshake_token="tokp", pid=5555, project_state_path=ps, _allow_test_ledger_path=True)
        self.assertFalse(ok)
        self.assertTrue(any("paused" in e.lower() for e in errs))
        self.assertIsNotNone(BL.load_ledger(self.led, project_state_path=self.ps, _allow_test_ledger_path=True)["active_run"])

    def test_single_gpu_flock_lock(self):
        lock_path = self.tmp / "gpu.lock"
        with BL.gpu_single_lock(lock_path, _allow_test_lock_path=True):
            with self.assertRaises(RuntimeError) as ctx:
                with BL.gpu_single_lock(lock_path, _allow_test_lock_path=True):
                    pass
            self.assertIn("busy", str(ctx.exception))
        # Reacquirable after release.
        with BL.gpu_single_lock(lock_path, _allow_test_lock_path=True):
            pass

    def test_active_run_duplicate_and_path_guards(self):
        self._init()
        BL.reserve_run(self.led, run_id="a1", kind="k", tag="t", cmd="c", handshake_token="t1", project_state_path=self.ps, _allow_test_ledger_path=True)
        with self.assertRaises(RuntimeError):
            BL.reserve_run(self.led, run_id="a2", kind="k", tag="t", cmd="c", handshake_token="t2", project_state_path=self.ps, _allow_test_ledger_path=True)
        with self.assertRaises(RuntimeError):
            BL.finalize_run(self.led, _run_rec("wrong", 1.0, 2.0), project_state_path=self.ps, _allow_test_ledger_path=True)
        BL.finalize_run(self.led, _run_rec("a1", 10.0, 20.0), project_state_path=self.ps, _allow_test_ledger_path=True)
        with self.assertRaises(ValueError):
            BL.finalize_run(self.led, _run_rec("a1", 30.0, 40.0), project_state_path=self.ps, allow_missing_active=True, _allow_test_ledger_path=True)
        # Invalid epoch ordering rejected.
        BL.reserve_run(self.led, run_id="a3", kind="k", tag="t", cmd="c", handshake_token="t3", project_state_path=self.ps, _allow_test_ledger_path=True)
        with self.assertRaises(ValueError):
            BL.finalize_run(self.led, _run_rec("a3", 100.0, 50.0), project_state_path=self.ps, _allow_test_ledger_path=True)
        # Foreign schema refused without mutation.
        foreign = self.tmp / "foreign.json"
        foreign.write_text(json.dumps({"schema_version": "other_v0", "runs": [], "x": 1}), encoding="utf-8")
        before = foreign.read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            BL.load_ledger(foreign, project_state_path=self.ps, _allow_test_ledger_path=True)
        self.assertEqual(foreign.read_text(encoding="utf-8"), before)
        # Path guards.
        ok, err = BL.validate_ledger_path(Path("a/../budget_ledger.json"), allow_test_ledger_path=True)
        self.assertFalse(ok)
        ok, err = BL.validate_ledger_path(self.led, allow_test_ledger_path=False)
        self.assertFalse(ok)
        link = self.tmp / "link.json"
        os.symlink(self.led, link)
        ok, err = BL.validate_ledger_path(link, allow_test_ledger_path=True)
        self.assertFalse(ok)
        self.assertIn("symlink", err)


class TestAdamMath(unittest.TestCase):
    def test_closed_form_u_and_delta_and_no_mutation(self):
        g = [torch.tensor([[1.0, -2.0], [0.5, 0.0]], dtype=torch.float32), torch.tensor([3.0, -4.0], dtype=torch.float32)]
        m = [torch.tensor([[0.1, -0.2], [0.05, 0.0]], dtype=torch.float32), torch.tensor([0.3, -0.4], dtype=torch.float32)]
        v = [torch.tensor([[0.01, 0.04], [0.0025, 0.0]], dtype=torch.float32), torch.tensor([0.09, 0.16], dtype=torch.float32)]
        snap = [x.clone() for x in g + m + v]
        t = 50.0
        beta1, beta2, eps, lr, clip_scale = 0.9, 0.999, 1e-8, 2e-4, 0.5
        u = C.adam_preconditioned_u(g, v, [t, t], clip_scale=clip_scale, beta2=beta2, eps=eps)
        exp_u = [(clip_scale * gd.double()) / (torch.sqrt(vd.double() / (1.0 - beta2**t)) + eps) for gd, vd in zip(g, v)]
        for got, exp in zip(u, exp_u):
            self.assertEqual(got.dtype, torch.float64)
            self.assertTrue(torch.allclose(got, exp, atol=1e-12, rtol=0.0))
        delta = C.adam_sim_update_delta(g, m, v, [t, t], lr=lr, beta1=beta1, beta2=beta2, eps=eps, clip_scale=clip_scale)
        for got, gd, md, vd in zip(delta, g, m, v):
            gc = clip_scale * gd.double()
            m_new = beta1 * md.double() + (1.0 - beta1) * gc
            v_new = beta2 * vd.double() + (1.0 - beta2) * gc * gc
            t_new = t + 1.0
            exp = -lr * (m_new / (1.0 - beta1**t_new)) / (torch.sqrt(v_new / (1.0 - beta2**t_new)) + eps)
            self.assertTrue(torch.allclose(got, exp, atol=1e-12, rtol=0.0))
        for orig, cur in zip(snap, g + m + v):
            self.assertTrue(torch.equal(orig, cur))
        # Linear clip scaling and zero-grad behavior.
        u_full = C.adam_preconditioned_u(g, v, [t, t], clip_scale=1.0, beta2=beta2, eps=eps)
        for a, b in zip(u, u_full):
            self.assertTrue(torch.allclose(a, clip_scale * b, atol=1e-14, rtol=0.0))
        zeros = [torch.zeros_like(x) for x in g]
        u0 = C.adam_preconditioned_u(zeros, v, [t, t])
        self.assertTrue(all(float(x.abs().max().item()) == 0.0 for x in u0))

    def test_simulated_delta_matches_real_torch_adam_next_step(self):
        torch.manual_seed(7)
        p = nn.Parameter(torch.randn(8))
        opt = torch.optim.Adam([p], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        for step_i in range(3):
            p.grad = torch.linspace(-1.0, 1.0, 8) * (step_i + 1) * 0.25
            opt.step()
            opt.zero_grad(set_to_none=True)
        st = opt.state[p]
        t_saved = float(st["step"].item())
        self.assertEqual(t_saved, 3.0)
        m_t = st["exp_avg"].detach().clone()
        v_t = st["exp_avg_sq"].detach().clone()
        p_before = p.detach().clone()
        # Ensure our helper leaves optimizer state and parameter untouched.
        m_snap, v_snap, p_snap = m_t.clone(), v_t.clone(), p_before.clone()
        g_next = torch.linspace(0.2, -0.4, 8)
        delta = C.adam_sim_update_delta([g_next], [m_t], [v_t], [t_saved], lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, clip_scale=1.0)[0]
        self.assertTrue(torch.equal(m_snap, m_t))
        self.assertTrue(torch.equal(v_snap, v_t))
        self.assertTrue(torch.equal(p_snap, p.detach()))
        p.grad = g_next.clone()
        opt.step()
        real_delta = (p.detach().double() - p_before.double())
        self.assertTrue(torch.allclose(real_delta, delta, atol=2e-7, rtol=2e-5), f"max diff {float((real_delta - delta).abs().max().item()):.3e}")
        # Also verify read-only helper does not mutate parameter or state.
        self.assertFalse(torch.equal(p.detach(), p_before))


class _DummyNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_mean", torch.zeros(1, 5))
        self.register_buffer("_std", torch.ones(1, 5))
        self.register_buffer("count", torch.tensor(0))


class _DummyWM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("z_mean", torch.zeros(4))
        self.register_buffer("z_std", torch.ones(4))


class TestInvarianceChecker(unittest.TestCase):
    def _tensors(self, norm, wm):
        return C.collect_module_tensors([("pol_norm", norm), ("wm", wm)])

    def test_frozen_pass_and_mutations_fail(self):
        norm, wm = _DummyNorm(), _DummyWM()
        before = C.snapshot_tensors(self._tensors(norm, wm))
        rep = C.compare_tensor_snapshots(before, self._tensors(norm, wm))
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["max_abs_diff"], 0.0)
        self.assertTrue(rep["bitwise_equal_all"])
        self.assertTrue(rep["digest_equal"])
        self.assertEqual(C.assert_tensors_unchanged(before, self._tensors(norm, wm))["max_abs_diff"], 0.0)
        # 1e-7 parameter mutation must fail.
        with torch.no_grad():
            wm.lin.weight[0, 0] += 1e-7
        rep = C.compare_tensor_snapshots(before, self._tensors(norm, wm))
        self.assertFalse(rep["ok"])
        self.assertGreater(rep["max_abs_diff"], 0.0)
        self.assertLess(rep["max_abs_diff"], 2e-7)
        self.assertIn("wm.lin.weight", rep["changed_keys"])
        self.assertFalse(rep["digest_equal"])
        with self.assertRaises(RuntimeError):
            C.assert_tensors_unchanged(before, self._tensors(norm, wm))
        with torch.no_grad():
            wm.lin.weight[0, 0] -= 1e-7
        self.assertTrue(C.compare_tensor_snapshots(before, self._tensors(norm, wm))["ok"])
        # 1e-7 running-normalizer buffer mutation must fail.
        with torch.no_grad():
            norm._mean[0, 2] += 1e-7
        rep = C.compare_tensor_snapshots(before, self._tensors(norm, wm))
        self.assertFalse(rep["ok"])
        self.assertIn("pol_norm._mean", rep["changed_keys"])
        with self.assertRaises(RuntimeError):
            C.assert_tensors_unchanged(before, self._tensors(norm, wm))
        with torch.no_grad():
            norm._mean[0, 2] -= 1e-7
        # wm.z_mean buffer mutation must fail.
        with torch.no_grad():
            wm.z_mean[3] += 1e-6
        rep = C.compare_tensor_snapshots(before, self._tensors(norm, wm))
        self.assertFalse(rep["ok"])
        self.assertIn("wm.z_mean", rep["changed_keys"])
        # Snapshot is immune to later mutation of source tensors.
        with torch.no_grad():
            wm.z_mean[3] -= 1e-6
        snap2 = C.snapshot_tensors(self._tensors(norm, wm))
        with torch.no_grad():
            wm.z_std[0] += 0.5
        self.assertTrue(C.compare_tensor_snapshots(snap2, self._tensors(norm, wm))["ok"] is False)
        self.assertEqual(C.compare_tensor_snapshots(snap2, snap2)["max_abs_diff"], 0.0)

    def test_optimizer_state_invariance(self):
        torch.manual_seed(3)
        p = nn.Parameter(torch.randn(6))
        opt = torch.optim.Adam([p], lr=1e-3)
        p.grad = torch.linspace(-1, 1, 6)
        opt.step()
        opt.zero_grad(set_to_none=True)
        before = C.snapshot_tensors(C.collect_optimizer_tensors(opt, "adam"))
        self.assertGreaterEqual(len(before), 3)
        after_same = C.collect_optimizer_tensors(opt, "adam")
        self.assertTrue(C.compare_tensor_snapshots(before, after_same)["ok"])
        st = opt.state[p]
        with torch.no_grad():
            st["exp_avg_sq"][0] += 1e-7
        rep = C.compare_tensor_snapshots(before, C.collect_optimizer_tensors(opt, "adam"))
        self.assertFalse(rep["ok"])
        self.assertIn("adam.group0.param0.exp_avg_sq", rep["changed_keys"])


class TestUnseenClipAssertion(unittest.TestCase):
    def test_train8_passes(self):
        res = C.assert_train8_only(list(C.TRAIN8), context="t")
        self.assertEqual(res["n"], 8)
        self.assertEqual(res["unseen_count"], 0)
        self.assertEqual(res["outside_train8_count"], 0)
        self.assertEqual(set(res["counts"]), {str(x) for x in C.TRAIN8})
        # Repeated mixed Train-8 tensor also passes.
        t = torch.tensor([636, 310, 621, 812, 45, 831, 846, 62] * 3)
        self.assertEqual(C.assert_train8_only(t)["n"], 24)

    def test_unseen_and_outside_raise(self):
        for c in C.UNSEEN4:
            with self.assertRaises(ValueError) as ctx:
                C.assert_train8_only([636, c], context="unseen")
            self.assertIn("UNSEEN", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            C.assert_train8_only(torch.tensor([[636, 746], [310, 621]]))
        self.assertIn("UNSEEN", str(ctx.exception))
        for c in (0, 1, 999, 863):
            with self.assertRaises(ValueError) as ctx:
                C.assert_train8_only([310, c], context="outside")
            self.assertIn("outside Train-8", str(ctx.exception))
        # Windows with an allowed clip plus an unseen clip must fail even in 2-D.
        with self.assertRaises(ValueError):
            C.assert_train8_only(torch.tensor([[636, 636], [852, 852]]))


class TestPhysicalMetrics(unittest.TestCase):
    def test_state_error_decomposition_and_masking(self):
        err = torch.zeros(2, 3, 58, dtype=torch.float32)
        # window 0, step 0: pos [0.3,0.4,0] -> l2 0.5; rot [0,0,1.2] -> 1.2; lin [3,4,0] -> 5; ang [0,0,0.5]; q all 0.2; qd all -0.4
        err[0, 0, 0:3] = torch.tensor([0.3, 0.4, 0.0])
        err[0, 0, 3:6] = torch.tensor([0.0, 0.0, 1.2])
        err[0, 0, 6:9] = torch.tensor([3.0, 4.0, 0.0])
        err[0, 0, 9:12] = torch.tensor([0.0, 0.0, 0.5])
        err[0, 0, 12:35] = 0.2
        err[0, 0, 35:58] = -0.4
        # window 1 step 0: pos 1.0, rot 0.0, lin 0.0, ang 0.0, q 0.0, qd 0.0
        err[1, 0, 0] = 1.0
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        out = C.state_error_metrics(err, mask)
        self.assertAlmostEqual(out["pelvis_pos_l2_m"]["k1"], (0.5 + 1.0) / 2, places=7)
        self.assertAlmostEqual(out["pelvis_rot_l2_rad"]["k1"], (1.2 + 0.0) / 2, places=7)
        self.assertAlmostEqual(out["lin_vel_l2_mps"]["k1"], 2.5, places=7)
        self.assertAlmostEqual(out["ang_vel_l2_radps"]["k1"], 0.25, places=7)
        self.assertAlmostEqual(out["joint_q_mae_rad"]["k1"], 0.1, places=7)
        self.assertAlmostEqual(out["joint_qd_mae_radps"]["k1"], 0.2, places=7)
        # masked mean over the 4 valid (window,step) entries: (0.5 + 0 + 1.0 + 0) / 4
        self.assertAlmostEqual(out["pelvis_pos_l2_m"]["masked_mean"], 0.375, places=7)
        # step 1: only mask window 0 valid, error there is zero -> 0.0; step 2: only mask window 1 valid -> pos 0.0
        self.assertEqual(out["pelvis_pos_l2_m"]["by_k"], [out["pelvis_pos_l2_m"]["k1"], 0.0, 0.0])
        self.assertEqual(out["pelvis_pos_l2_m"]["valid_counts_by_step"], [2, 1, 1])
        # Integration check with real WorldModel.state_error on synthetic S/S1.
        from instinct_mj.rl.supermimic.mdp import unflatten_state
        from instinct_mj.rl.supermimic.networks import WorldModel
        base = torch.zeros(1, 2, 59)
        base[..., 3] = 1.0  # identity quaternion w=1
        S0 = unflatten_state(base)
        shifted = base.clone()
        shifted[..., 0] = 0.3
        shifted[..., 1] = 0.4
        shifted[..., 13:36] = 0.2
        S1_hat = unflatten_state(shifted)
        ev = WorldModel.state_error(S1_hat, S0)
        m3 = torch.ones(1, 2)
        om = C.state_error_metrics(ev, m3)
        self.assertAlmostEqual(om["pelvis_pos_l2_m"]["masked_mean"], 0.5, places=6)
        self.assertAlmostEqual(om["joint_q_mae_rad"]["masked_mean"], 0.2, places=6)
        self.assertAlmostEqual(om["joint_qd_mae_radps"]["masked_mean"], 0.0, places=6)

    def test_contact_metrics_bce_brier_acc_f1_and_mask(self):
        # Case A: logits 0.0, targets all 1 -> bce = ln 2, brier = 0.25, acc = 0 (pred False vs True), f1 = 0 (all FN)
        logits = torch.zeros(2, 3, 9)
        target = torch.ones(2, 3, 9)
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        m = C.contact_metrics(logits, target, mask)
        ln2 = math.log(2.0)
        self.assertAlmostEqual(m["contact_bce"]["k1"], ln2, places=6)
        self.assertAlmostEqual(m["contact_bce"]["masked_mean"], ln2, places=6)
        self.assertAlmostEqual(m["brier"]["k1"], 0.25, places=6)
        self.assertAlmostEqual(m["acc"]["k1"], 0.0, places=6)
        self.assertAlmostEqual(m["f1"]["k1"], 0.0, places=6)
        self.assertAlmostEqual(m["f1"]["masked_mean"], 0.0, places=6)
        self.assertEqual(m["f1"]["valid_counts_by_step"], [2, 1, 1])
        # runner_bce_exact = sum(bce_sum_links * mask) / B = 2 windows * (2+1)=3 entries * 9 links * ln2 / 2
        expected_runner = (2 * 9 * ln2 + 1 * 9 * ln2 + 1 * 9 * ln2) / 2.0
        self.assertAlmostEqual(m["runner_bce_exact"], expected_runner, places=5)
        # Case B: logits large positive -> pred True; target all zeros -> bce tiny, brier ~0, acc=0, f1=0 (FP only)
        lg = torch.full((1, 2, 9), 30.0)
        tg = torch.zeros(1, 2, 9)
        mk = torch.ones(1, 2)
        mb = C.contact_metrics(lg, tg, mk)
        # BCE for logit 30 vs target 0 is log(1+exp(30)) = 30 (softplus); brier is ~0.
        self.assertAlmostEqual(mb["contact_bce"]["masked_mean"], 30.0, places=5)
        self.assertAlmostEqual(mb["brier"]["masked_mean"], 1.0, places=6)  # sigmoid(30)≈1 vs target 0
        self.assertEqual(mb["acc"]["masked_mean"], 0.0)
        self.assertEqual(mb["f1"]["masked_mean"], 0.0)
        # Case C: exact known TP/FP/FN across links/steps/windows.
        lg = torch.full((2, 2, 9), -10.0)  # pred False
        tg = torch.zeros(2, 2, 9)
        tg[0, 0, :4] = 1.0  # 4 targets missed (FN) at k1; window1 step1 no targets
        # make 1 TP & 1 FP at step 0 by positive logits
        lg[0, 0, :4] = 10.0  # 4 TP
        lg[0, 0, 4] = 10.0   # 1 FP (target 0)
        # window 1 step 0: pred False, target zeros -> TN
        # k=1 max mask: step 0: window0 has 4 TP, 1 FP; window1 all TN; totals TP=4,FP=1,FN=0 -> pooled F1=2*4/(2*4+1)=8/9
        mk = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        mc = C.contact_metrics(lg, tg, mk)
        self.assertAlmostEqual(mc["f1"]["k1"], 8.0 / 9.0, places=6)
        self.assertAlmostEqual(mc["f1"]["masked_mean"], 8.0 / 9.0, places=6)
        # acc at k1: window0: 4 correct of 9? (4 TP + 4 TN = 8 correct, 1 FP wrong) -> 8/9; window1: 9/9 -> pooled (8+9)/18=17/18
        self.assertAlmostEqual(mc["acc"]["k1"], 17.0 / 18.0, places=6)
        # masked_step_stats k=1 vs 1..8 behavior
        vals = torch.tensor([[1.0, 10.0, 10.0], [3.0, 30.0, 30.0]])
        msk = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        st = C.masked_step_stats(vals, msk)
        self.assertAlmostEqual(st["k1"], 2.0, places=7)
        self.assertAlmostEqual(st["masked_mean"], (1 + 3 + 10 + 30) / 4, places=7)
        self.assertEqual(st["by_k"], [2.0, 10.0, 30.0])
        self.assertEqual(st["valid_counts_by_step"], [2, 1, 1])

    def test_scan_mae_and_edge_flags_y_major(self):
        # Flat target grid all zeros -> no edge cells; pred error 0.01 everywhere.
        tg = torch.zeros(4, 63)
        pr = torch.full((4, 63), 0.01)
        out = C.scan_mae_strata(pr, tg)
        self.assertAlmostEqual(out["overall_m"], 0.01, places=7)
        self.assertAlmostEqual(out["flat_m"], 0.01, places=7)
        self.assertAlmostEqual(out["overall_norm"], 0.01 / 0.25, places=7)
        self.assertIsNone(out["edge_m"])
        self.assertTrue(out["edge_empty"])
        self.assertEqual(out["edge_cells"], 0)
        self.assertEqual(out["flat_cells"], 4 * 63)
        # Stepped target along x (last 4 columns = 0.2 m high) -> verify y-major definition [7,9].
        tg2 = torch.zeros(1, 63)
        grid = tg2.view(1, 7, 9)
        grid[0, :, 5:] = 0.2
        edge = C.edge_flags_y_major(grid)
        # boundary between col 4 and col 5 -> both columns flagged across all 7 rows = 14 cells
        self.assertEqual(int(edge.sum().item()), 14)
        self.assertTrue(bool(edge[0, :, 4].all().item()) and bool(edge[0, :, 5].all().item()))
        self.assertFalse(bool(edge[0, :, 0:4].any().item()) and bool(edge[0, :, 6:].any().item()))
        pr2 = tg2 + 0.02
        out2 = C.scan_mae_strata(pr2, tg2)
        self.assertAlmostEqual(out2["edge_m"], 0.02, places=7)
        self.assertAlmostEqual(out2["flat_m"], 0.02, places=7)
        self.assertAlmostEqual(out2["edge_norm"], 0.08, places=7)
        self.assertEqual(out2["edge_cells"], 14)
        self.assertEqual(out2["flat_cells"], 63 - 14)
        # Single spike: spike cell and its 4-neighbours are flagged (each participates in a >=0.05 m jump).
        g = torch.zeros(1, 7, 9)
        g[0, 3, 4] = 0.05
        ef = C.edge_flags_y_major(g)
        expected = torch.zeros(1, 7, 9, dtype=torch.bool)
        expected[0, 3, 4] = expected[0, 2, 4] = expected[0, 4, 4] = expected[0, 3, 3] = expected[0, 3, 5] = True
        self.assertTrue(torch.equal(ef, expected))
        with self.assertRaises(ValueError):
            C.edge_flags_y_major(torch.zeros(1, 9, 7))  # wrong order (not y-major)

    def test_depth_quantize_dequantize_roundtrip(self):
        q = torch.randint(0, 256, (4, 8, 20, 30), dtype=torch.uint8)
        x = C.depth_dequantize(q)
        self.assertEqual(x.dtype, torch.float32)
        self.assertTrue(torch.equal(C.depth_quantize(x), q))
        vals = torch.tensor([-0.2, 0.0, 0.5, 1.0, 1.3])
        self.assertEqual(C.depth_quantize(vals).tolist(), [0, 0, 128, 255, 255])


class TestClipLockAndRepeat(unittest.TestCase):
    def test_train8_clip_lock_return_bins_active_only(self):
        os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
        from types import SimpleNamespace
        C.install_train8_clip_lock()
        from instinct_mj.tasks.acp.mdp.reset_bins import ReturnBins
        nclip = 863
        seq = SimpleNamespace(framerate=torch.full((nclip,), 50.0), buffer_length=torch.full((nclip,), 200, dtype=torch.long))
        mb = SimpleNamespace(
            _all_motion_sequences=seq, _motion_weights=torch.ones(nclip) / nclip,
            assigned_env_motion_selection=torch.tensor([636, 310, 621, 62], dtype=torch.long),
            motion_buffer_start_time_s=torch.zeros(4), env_ids_to_assigned_ids=lambda ids: ids.to(torch.long), num_clips=nclip,
        )
        bins = ReturnBins(mb, 4, "cpu", 10.0)
        active = bins._p3c_active
        self.assertGreater(int(active.sum().item()), 0)
        self.assertEqual(float(bins.bin_p[~active].abs().sum().item()), 0.0)
        train_mask = torch.isin(bins.bin_clip, torch.tensor(C.TRAIN8, dtype=torch.long))
        self.assertTrue(bool(active[train_mask].all().item()) or int((active & ~train_mask).sum().item()) == 0)
        self.assertEqual(int((active & ~train_mask).sum().item()), 0)
        bins.update_probabilities()
        w = mb._motion_weights
        train_idx = torch.tensor(C.TRAIN8, dtype=torch.long)
        self.assertAlmostEqual(float(w[train_idx].sum().item()), 1.0, places=5)
        outside = torch.ones(nclip, dtype=torch.bool)
        outside[train_idx] = False
        self.assertEqual(float(w[outside].abs().sum().item()), 0.0)
        self.assertTrue(bool((w[train_idx] > 0).all().item()))
        bins.set_start_phase(torch.arange(4))
        self.assertTrue(bool(active[bins.start_bin].all().item()))
        self.assertTrue(bool(torch.isfinite(mb.motion_buffer_start_time_s).all().item()))

    def test_repeat_comparison_identical_and_divergent(self):
        (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
        tmpdir = TemporaryDirectory(prefix="p3c_repeat_test_", dir=str(ROOT / "tmp"))
        old_root = C.EXPERIMENTS_P3C
        C.EXPERIMENTS_P3C = Path(tmpdir.name)
        try:
            def make_batches(name: str, base: list[dict] | None = None):
                if base is not None:
                    out = []
                    for i, b in enumerate(base):
                        nb = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                        nb["batch_name"] = f"{name}_b{C.BATCH_SEEDS[i]}"
                        nb["pool_name"] = name
                        out.append(nb)
                    return out
                out = []
                for sd in C.BATCH_SEEDS:
                    L = torch.long
                    out.append({
                        "batch_name": f"{name}_b{sd}", "pool_name": name, "seed_group": 42, "kind": "from_B", "batch_seed": sd,
                        "s": torch.randn(8, 4, 5), "s1": torch.randn(8, 4, 5), "a": torch.randn(8, 4, 3), "a_prev": torch.randn(8, 4, 3),
                        "xi_dyn": torch.randn(8, 4, 4), "xi_raw": torch.randn(8, 5), "contact": torch.zeros(8, 4, 2), "mask": torch.ones(8, 4),
                        "aux_height_tgt": torch.randn(8, 3),
                        "depth0": torch.randint(0, 255, (8, 4, 2, 2), dtype=torch.uint8),
                        "depth1": torch.randint(0, 255, (8, 4, 4, 2, 2), dtype=torch.uint8),
                        "recon_in": torch.randint(0, 255, (8, 4, 2, 2), dtype=torch.uint8),
                        "recon_tgt": torch.randint(0, 255, (8, 4, 2, 2), dtype=torch.uint8),
                        "window_env": torch.arange(8), "window_age0": torch.arange(8), "window_f_start": torch.arange(8),
                        "window_clip_id": torch.tensor([C.TRAIN8[i] for i in range(8)], dtype=L),
                        "window_terrain_id": torch.zeros(8, dtype=L), "window_episode_uid": torch.arange(8),
                        "window_ep_step": torch.zeros(8, dtype=L), "window_done_last_step": torch.zeros(8, dtype=torch.bool),
                        "clip_id": torch.tensor([C.TRAIN8[i] for i in range(8)], dtype=L), "terrain_id": torch.zeros(8, dtype=L),
                        "env_id": torch.arange(8), "ep_step": torch.zeros(8, dtype=L), "episode_uid": torch.arange(8),
                        "depth_delay": torch.zeros(8, dtype=torch.uint8), "done_at_s1": torch.zeros(8, dtype=torch.bool),
                        "sample_window_idx": torch.arange(8) // 4, "sample_step": torch.arange(8) % 4,
                    })
                return out

            def write(name: str, batches: list[dict]):
                d = C.snapshot_pool_dir(name)
                d.mkdir(parents=True, exist_ok=True)
                C.atomic_torch_save(d / "batches.pt", {"schema_version": "phase3c_snapshot_pool_v1", "pool_name": name, "collection_seed": 4201, "collector_checkpoint": "B42-D_4000", "batch_seeds": list(C.BATCH_SEEDS), "batches": batches})
                C.atomic_write_json(d / "meta.json", {"pool_name": name, "collection_seed": 4201, "batches_pt_sha256": C.sha256_file(d / "batches.pt")})

            base = make_batches(CS.C.REPEAT_BASE_POOL)
            write(CS.C.REPEAT_BASE_POOL, base)
            rep = make_batches(CS.C.REPEAT_POOL, base)
            write(CS.C.REPEAT_POOL, rep)
            r0 = CS.compare_repeat_pools(CS.C.REPEAT_BASE_POOL, CS.C.REPEAT_POOL)
            self.assertTrue(r0["summary"]["fully_bitwise_identical"])
            self.assertIsNone(r0["per_batch"][0]["first_diverging_window_s"])
            rep[2]["s"][5, 1, 1] += 1e-3
            rep[2]["depth0"][7, 0, 0, 0] = (rep[2]["depth0"][7, 0, 0, 0].to(torch.int16) + 1).to(torch.uint8)
            write(CS.C.REPEAT_POOL, rep)
            r1 = CS.compare_repeat_pools(CS.C.REPEAT_BASE_POOL, CS.C.REPEAT_POOL)
            self.assertFalse(r1["summary"]["fully_bitwise_identical"])
            self.assertAlmostEqual(r1["summary"]["max_abs_diff_all_float_keys"], 1e-3, delta=2e-5)
            self.assertEqual(r1["summary"]["total_depth0_diff_elements"], 1)
            self.assertEqual(r1["per_batch"][2]["first_diverging_window_s"], 5)
            self.assertEqual(r1["per_batch"][0]["first_diverging_window_s"], None)
            self.assertFalse(r1["per_batch"][2]["uint8"]["depth0"]["bitwise_equal"])
        finally:
            C.EXPERIMENTS_P3C = old_root
            tmpdir.cleanup()

    def test_flatten_numeric_and_masked_summary_helpers(self):
        flat = FD._flatten_numeric({"a": {"b": 1.5, "c": None, "flag": True, "s": "skip"}, "lst": [1.0, None, 3.0], "n": 2})
        self.assertEqual(flat["a.b"], 1.5)
        self.assertNotIn("a.c", flat)  # None leaves are omitted; summarizers use .get -> None
        self.assertNotIn("a.flag", flat)
        self.assertEqual(flat["lst[0]"], 1.0)
        self.assertIsNone(flat["lst[1]"])
        self.assertEqual(flat["n"], 2.0)
        stats = C.quantile_stats([1.0, 2.0, 3.0, None])
        self.assertEqual(stats["n"], 3)
        self.assertAlmostEqual(stats["p50"], 2.0, places=9)
        self.assertAlmostEqual(stats["min"], 1.0, places=9)
        self.assertAlmostEqual(stats["max"], 3.0, places=9)


class TestDryRunCLI(unittest.TestCase):
    def _run(self, script: Path, extra: list[str] | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(SCRIPTS) + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [sys.executable, str(script)] + list(extra or [])
        return subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)

    def test_collect_dry_run_zero_side_effect(self):
        ledger = BL.DEFAULT_LEDGER
        existed = ledger.exists()
        before_stat = ledger.stat().st_mtime_ns if existed else None
        cp = self._run(SCRIPTS / "run_p3c_collect_snapshots.py")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        plan = json.loads(cp.stdout)
        self.assertTrue(plan["dry_run"])
        self.assertFalse(plan["execute"])
        self.assertEqual([p["pool_name"] for p in plan["pools"]], [p["name"] for p in C.POOLS])
        self.assertEqual(plan["matched_config"]["allowed_motion_ids"], list(C.TRAIN8))
        self.assertEqual(plan["matched_config"]["forbidden_heldout_motion_ids"], list(C.UNSEEN4))
        self.assertEqual(plan["matched_config"]["num_envs"], 1024)
        self.assertEqual(plan["matched_config"]["wm_batch"], 1024)
        self.assertEqual(plan["matched_config"]["wm_window"], 8)
        self.assertEqual(plan["matched_config"]["depth_history_skip"], 5)
        self.assertEqual(plan["matched_config"]["depth_frame_offsets"], [35, 30, 25, 20, 15, 10, 5, 0])
        self.assertEqual(plan["matched_config"]["legacy_use_metadata_cache_flag"], False)
        self.assertEqual(plan["matched_config"]["metadata_cache_mode"], "verified-lossless")
        self.assertFalse(plan["matched_config"]["cuda_graph_wm"])
        self.assertFalse(plan["matched_config"]["cuda_graph_policy"])
        self.assertFalse(plan["matched_config"]["compile"])
        self.assertFalse(plan["matched_config"]["compile_policy"])
        for p in plan["pools"]:
            self.assertTrue(Path(p["checkpoint_files"]["model_path"]).is_file(), p)
            self.assertTrue(Path(p["checkpoint_files"]["state_path"]).is_file(), p)
        seeds = {p["pool_name"]: p["collection_seed"] for p in plan["pools"]}
        self.assertEqual(seeds, {"pool_s42_from_B": 4201, "pool_s42_from_Dp": 4202, "pool_s43_from_B": 4301, "pool_s43_from_Dp": 4302, "pool_s42_from_B_rep2": 4201})
        self.assertFalse(plan["execute"])
        if not existed:
            self.assertFalse(ledger.exists(), "dry-run must not create the budget ledger")
        else:
            self.assertEqual(ledger.stat().st_mtime_ns, before_stat)
        # Optional subset pool selection works.
        cp2 = self._run(SCRIPTS / "run_p3c_collect_snapshots.py", ["--pools", "pool_s43_from_Dp,pool_s42_from_B"])
        self.assertEqual(cp2.returncode, 0, cp2.stderr)
        plan2 = json.loads(cp2.stdout)
        self.assertEqual([p["pool_name"] for p in plan2["pools"]], ["pool_s42_from_B", "pool_s43_from_Dp"])

    def test_diag_dry_run_zero_side_effect(self):
        ledger = BL.DEFAULT_LEDGER
        existed = ledger.exists()
        before_stat = ledger.stat().st_mtime_ns if existed else None
        cp = self._run(SCRIPTS / "run_p3c_frozen_diag.py")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        plan = json.loads(cp.stdout)
        self.assertTrue(plan["dry_run"])
        self.assertFalse(plan["execute"])
        self.assertEqual(len(plan["checkpoints"]), 8)
        self.assertEqual([c["checkpoint_key"] for c in plan["checkpoints"]], [s["key"] for s in C.CHECKPOINT_SPECS])
        self.assertEqual(plan["matched_config"]["legacy_use_metadata_cache_flag"], False)
        self.assertEqual(plan["matched_config"]["metadata_cache_mode"], "verified-lossless")
        self.assertEqual(plan["matched_config"]["depth_history_skip"], 5)
        self.assertEqual(plan["matched_config"]["depth_frame_offsets"], [35, 30, 25, 20, 15, 10, 5, 0])
        self.assertEqual(plan["matched_config"]["allowed_motion_ids"], list(C.TRAIN8))
        self.assertEqual(plan["matched_config"]["forbidden_heldout_motion_ids"], list(C.UNSEEN4))
        self.assertTrue(plan["matched_config"]["zero_optimizer_step"])
        self.assertTrue(plan["matched_config"]["zero_normalizer_update"])
        self.assertFalse(plan["matched_config"]["invent_aux_head_on_BD"])
        for c in plan["checkpoints"]:
            self.assertTrue(Path(c["checkpoint_files"]["model_path"]).is_file(), c)
            self.assertTrue(Path(c["checkpoint_files"]["state_path"]).is_file(), c)
            self.assertEqual(c["batches"]["n_batches"], 8)
            self.assertIn("result_json", c["outputs"])
            self.assertIn("latents_pt", c["outputs"])
        aux = {c["checkpoint_key"]: c["aux_height_weight"] for c in plan["checkpoints"]}
        self.assertEqual(aux["B42-D_2000"], 0.0)
        self.assertEqual(aux["D'42_4000"], 1.0)
        if not existed:
            self.assertFalse(ledger.exists(), "dry-run must not create the budget ledger")
        else:
            self.assertEqual(ledger.stat().st_mtime_ns, before_stat)



def _skim_sidecar_bins(key: str) -> dict[str, torch.Tensor]:
    spec = C.CHECKPOINT_BY_KEY[key]
    cp = C.resolve_checkpoint_paths(spec, with_sha=False)
    sd = torch.load(cp["state_path"], map_location="cpu", weights_only=False)
    out = {k: sd[k].detach().clone() for k in ("bin_clip", "bin_local", "bin_G", "bin_w_avg", "return_count", "return_effort")}
    del sd
    return out


def _make_fake_p0_runner(arrays: dict[str, torch.Tensor]):
    C.install_train8_clip_lock()
    from instinct_mj.tasks.acp.mdp.reset_bins import ReturnBins
    n_clips = 863
    bin_clip = arrays["bin_clip"]
    counts = torch.bincount(bin_clip, minlength=n_clips)
    lengths = counts * 50 + 1  # tail==0 layout -> identical bin_clip/bin_local (7973 bins, 31 active)
    seq = SimpleNamespace(framerate=torch.full((n_clips,), 50.0), buffer_length=lengths)
    mb = SimpleNamespace(
        _all_motion_sequences=seq, _motion_weights=torch.ones(n_clips) / n_clips,
        assigned_env_motion_selection=torch.tensor([636, 310, 621, 62], dtype=torch.long),
        motion_buffer_start_time_s=torch.zeros(4), env_ids_to_assigned_ids=lambda ids: ids.to(torch.long), num_clips=n_clips,
    )
    bins = ReturnBins(mb, 4, "cpu", 10.0)

    class FakeRunner:
        def __init__(self):
            self.reset_bins = bins
            self._arrays = arrays
            self.load_calls = 0
            self.normal_publish_calls = 0

        def _load_sidecar(self, path):
            self.load_calls += 1
            bins.bin_G.copy_(self._arrays["bin_G"])
            bins.bin_w_avg.copy_(self._arrays["bin_w_avg"])
            bins.count.copy_(self._arrays["return_count"])
            bins.effort.copy_(self._arrays["return_effort"])
            focus = torch.softmax(-bins.steepness * bins.value / bins.max_return, 0)
            total = bins.effort.sum()
            keep = (bins.effort / total.clamp(min=1e-300)).float() if bool(total > 0) else torch.full_like(focus, 1 / len(focus))
            bins.bin_p = bins.explore / len(focus) + (1 - bins.explore - bins.keep) * focus + bins.keep * keep
            bins.update_probabilities()

        def setup_training(self):
            self._load_sidecar("fake")
            self.reset_bins.update_probabilities()
            self.normal_publish_calls += 1

    return FakeRunner(), bins, mb


class TestP0ResumeSidecarLock(unittest.TestCase):
    def test_resume_hook_both_bd_and_dp(self):
        os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
        for key in ("B42-D_2000", "D'42_2000"):
            arrays = _skim_sidecar_bins(key)
            self.assertEqual(int(arrays["bin_clip"].numel()), 7973)
            fake, bins, mb = _make_fake_p0_runner(arrays)
            self.assertEqual(int(bins.bin_clip.numel()), 7973)
            self.assertEqual(int(bins._p3c_active.sum().item()), 31)
            self.assertTrue(torch.equal(bins.bin_clip, arrays["bin_clip"]))
            st = C.setup_training_with_resume_lock(fake, context=f"test {key}")
            self.assertEqual(st["resume_publish_intercepted"], 1)
            self.assertTrue(st["hook_ran_before_runner_line_491"])
            self.assertTrue(st["hook_restored_after_sidecar"])
            self.assertEqual(st["active_bin_count"], 31)
            self.assertEqual(st["bin_p_outside_abs_sum"], 0.0)
            self.assertTrue(st["effort_unchanged_by_recompute"] and st["count_unchanged_by_recompute"] and st["value_unchanged_by_recompute"])
            self.assertTrue(st["final_effort_unchanged"] and st["final_count_unchanged"])
            self.assertTrue(torch.equal(bins.effort.detach(), arrays["return_effort"]))
            self.assertTrue(torch.equal(bins.count.detach(), arrays["return_count"]))
            self.assertTrue(torch.equal(bins.value.detach(), arrays["bin_G"]))
            self.assertTrue(st["restored_effort_nonuniform"])
            self.assertAlmostEqual(st["restored_effort_sum"], float(arrays["return_effort"].sum().item()), places=6)
            self.assertEqual(st["restored_effort_nonzero_count"], 31)
            w = mb._motion_weights.detach().cpu()
            train_idx = torch.tensor(C.TRAIN8, dtype=torch.long)
            outside_mask = torch.ones(863, dtype=torch.bool)
            outside_mask[train_idx] = False
            self.assertAlmostEqual(float(w[train_idx].sum().item()), 1.0, places=5)
            self.assertEqual(float(w[outside_mask].abs().sum().item()), 0.0)
            self.assertTrue(bool((w[train_idx] > 0).all().item()))
            self.assertAlmostEqual(st["motion_weights_after_setup"]["train_sum"], 1.0, places=5)
            self.assertEqual(st["motion_weights_after_setup"]["outside_sum"], 0.0)
            self.assertEqual(float(bins.bin_p[~bins._p3c_active].abs().sum().item()), 0.0)
            self.assertAlmostEqual(float(bins.bin_p[bins._p3c_active].sum().item()), 1.0, places=5)
            # Normal publication after the data is restored must stay strict: later contamination rejected.
            bins.bin_p[~bins._p3c_active] = 0.1
            with self.assertRaises(RuntimeError):
                bins.update_probabilities()
            bins._p3c_recompute()
            bins.update_probabilities()  # clean again
            bins.bin_p[~bins._p3c_active] = 1e-7
            with self.assertRaises(RuntimeError):
                bins.update_probabilities()

    def test_resume_hook_missing_publication_raises(self):
        os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
        arrays = _skim_sidecar_bins("B42-D_2000")
        fake, bins, mb = _make_fake_p0_runner(arrays)

        class NoPublishRunner:
            def __init__(self):
                self.reset_bins = bins

            def _load_sidecar(self, path):
                bins.bin_G.copy_(arrays["bin_G"])

            def setup_training(self):
                self._load_sidecar("fake")

        with self.assertRaises(RuntimeError) as ctx:
            C.setup_training_with_resume_lock(NoPublishRunner(), context="no publish")
        self.assertIn("did not run", str(ctx.exception))


def _make_disk_fake_runner_bundle(key: str):
    """Build a CPU fake live runner directly from a locked checkpoint/sidecar pair for P1.1 tests."""
    class FakeMod:
        def __init__(self, sd):
            self._sd = {k: v.clone() for k, v in sd.items()}

        def state_dict(self):
            return {k: v.clone() for k, v in self._sd.items()}

    def fake_opt(side_opt, tensor_lr):
        params = [nn.Parameter(torch.zeros(1)) for _ in side_opt["param_groups"][0]["params"]]
        pg = dict(side_opt["param_groups"][0])
        pg["params"] = params
        if tensor_lr and isinstance(pg.get("lr"), (int, float)) and not isinstance(pg.get("lr"), bool):
            pg["lr"] = torch.tensor(float(pg["lr"]), dtype=torch.float32)
        state = {}
        side_state = side_opt.get("state", {})
        for i, pid in enumerate(side_opt["param_groups"][0]["params"]):
            ss = side_state.get(pid, side_state.get(str(pid)))
            if ss:
                state[params[i]] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ss.items()}
        return SimpleNamespace(param_groups=[pg], state=state)

    spec = C.CHECKPOINT_BY_KEY[key]
    cp = C.resolve_checkpoint_paths(spec, with_sha=False)
    md = torch.load(cp["model_path"], map_location="cpu", weights_only=True)
    ck = torch.load(cp["state_path"], map_location="cpu", weights_only=False)
    disk_model = md["model_state_dict"]
    prefix = "encoders._parallel_blocks.depth_image."

    def make_fake():
        return SimpleNamespace(
            ac=FakeMod(disk_model),
            pol_norm=FakeMod(md["policy_normalizer_state_dict"]),
            depth_enc=FakeMod({k[len(prefix):]: v for k, v in disk_model.items() if k.startswith(prefix)}),
            wm=FakeMod(ck["wm"]),
            latent_dec=FakeMod(ck["latent_dec"]),
            height_head=(FakeMod(ck["height_head"]) if "height_head" in ck else None),
            opt_wm=SimpleNamespace(adam=fake_opt(ck["opt_wm"]["adam"], True), muon=fake_opt(ck["opt_wm"]["muon"], False)),
            mdp=SimpleNamespace(xi_mean=ck["xi_mean"].clone(), xi_scale=ck["xi_scale"].clone()),
        )

    return spec, cp, make_fake


class TestP11ExactLoadVerification(unittest.TestCase):
    def test_require_frozen_lock_ok_and_missing_or_bad(self):
        info = C.require_frozen_lock_ok()
        self.assertTrue(info["overall_pass"])
        self.assertTrue(Path(info["lock_path"]).is_file())
        with TemporaryDirectory(prefix="p3c_lock_test_", dir=str(ROOT / "tmp")) as td:
            missing = Path(td) / "missing.json"
            with mock.patch.object(C, "FROZEN_LOCK_PATH", missing):
                with self.assertRaises(RuntimeError):
                    C.require_frozen_lock_ok()
                with self.assertRaises(RuntimeError):
                    C.verify_against_frozen_lock(C.CHECKPOINT_SPECS[0], C.resolve_checkpoint_paths(C.CHECKPOINT_SPECS[0]), require_present=True)
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({"overall_pass": False, "errors": ["x"]}), encoding="utf-8")
            with mock.patch.object(C, "FROZEN_LOCK_PATH", bad):
                with self.assertRaises(RuntimeError):
                    C.require_frozen_lock_ok()

    def test_depth_spec_report_and_offsets(self):
        from instinct_mj.rl.acp.vision import DepthSpec
        ds = DepthSpec(channels=8, height=20, width=30, skip=5, max_delay=1, obs_slice=slice(405, 5205), recon_clean=True)
        rep = C.depth_spec_report(ds)
        self.assertEqual(rep["skip"], 5)
        self.assertEqual(rep["channels"], 8)
        self.assertEqual(rep["frame_offsets"], [35, 30, 25, 20, 15, 10, 5, 0])
        self.assertEqual(rep["history_back"], 36)
        self.assertTrue(rep["offsets_match_expected"])
        ds4 = DepthSpec(channels=8, height=20, width=30, skip=4, max_delay=1, obs_slice=slice(405, 5205), recon_clean=True)
        rep4 = C.depth_spec_report(ds4)
        self.assertEqual(rep4["frame_offsets"], [28, 24, 20, 16, 12, 8, 4, 0])
        self.assertFalse(rep4["offsets_match_expected"])

    def test_exact_load_verification_fake_runner(self):
        class FakeMod:
            def __init__(self, sd):
                self._sd = {k: v.clone() for k, v in sd.items()}

            def state_dict(self):
                return {k: v.clone() for k, v in self._sd.items()}

        def fake_opt(side_opt, tensor_lr):
            params = [nn.Parameter(torch.zeros(1)) for _ in side_opt["param_groups"][0]["params"]]
            pg = dict(side_opt["param_groups"][0])
            pg["params"] = params
            if tensor_lr and isinstance(pg.get("lr"), (int, float)) and not isinstance(pg.get("lr"), bool):
                pg["lr"] = torch.tensor(float(pg["lr"]), dtype=torch.float32)
            state = {}
            side_state = side_opt.get("state", {})
            for i, pid in enumerate(side_opt["param_groups"][0]["params"]):
                ss = side_state.get(pid, side_state.get(str(pid)))
                if ss:
                    state[params[i]] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ss.items()}
            return SimpleNamespace(param_groups=[pg], state=state)

        for key in ("B42-D_2000", "D'42_2000"):
            spec = C.CHECKPOINT_BY_KEY[key]
            cp = C.resolve_checkpoint_paths(spec, with_sha=False)
            md = torch.load(cp["model_path"], map_location="cpu", weights_only=True)
            ck = torch.load(cp["state_path"], map_location="cpu", weights_only=False)
            disk_model = md["model_state_dict"]
            prefix = "encoders._parallel_blocks.depth_image."

            def make_fake():
                return SimpleNamespace(
                    ac=FakeMod(disk_model),
                    pol_norm=FakeMod(md["policy_normalizer_state_dict"]),
                    depth_enc=FakeMod({k[len(prefix):]: v for k, v in disk_model.items() if k.startswith(prefix)}),
                    wm=FakeMod(ck["wm"]),
                    latent_dec=FakeMod(ck["latent_dec"]),
                    height_head=(FakeMod(ck["height_head"]) if "height_head" in ck else None),
                    opt_wm=SimpleNamespace(adam=fake_opt(ck["opt_wm"]["adam"], True), muon=fake_opt(ck["opt_wm"]["muon"], False)),
                    mdp=SimpleNamespace(xi_mean=ck["xi_mean"].clone(), xi_scale=ck["xi_scale"].clone()),
                )

            fake = make_fake()
            rep = C.verify_loaded_state_against_disk(fake, cp["model_path"], cp["state_path"], spec)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["summary"]["max_abs_diff"], 0.0)
            self.assertTrue(rep["summary"]["all_exact_equal"])
            self.assertTrue(rep["summary"]["xi_equal_after"])
            self.assertGreater(rep["summary"]["n_tensor_comparisons"], 50)
            self.assertTrue(rep["opt_wm"]["ok"])
            self.assertTrue(rep["opt_wm"]["adam"]["scalars"]["group0.lr"]["equal"])
            self.assertEqual(rep["opt_wm"]["adam"]["scalars"]["group0.lr"]["max_abs_diff"], 0.0)
            self.assertTrue(rep["opt_wm"]["muon"]["scalars"]["group0.weight_decay"]["equal"])
            # One-ULP xi deviation is corrected by assigning verified sidecar clones.
            fake2 = make_fake()
            xi = fake2.mdp.xi_mean.clone()
            xi[0] = torch.nextafter(xi[0], torch.tensor(float("inf")))
            fake2.mdp.xi_mean = xi
            rep2 = C.verify_loaded_state_against_disk(fake2, cp["model_path"], cp["state_path"], spec)
            self.assertTrue(rep2["xi"]["xi_mean"]["reassigned_from_sidecar"])
            self.assertTrue(rep2["xi"]["xi_mean"]["equal_after"])
            self.assertGreater(rep2["xi"]["xi_mean"]["max_abs_diff_before"], 0.0)
            self.assertEqual(rep2["xi"]["xi_mean"]["max_abs_diff_after"], 0.0)
            self.assertEqual(rep2["summary"]["max_abs_diff"], 0.0)
            # Any parameter/buffer/optimizer mutation fails closed.
            fake3 = make_fake()
            fake3.wm._sd["z_mean"][0] += 10.0
            with self.assertRaises(RuntimeError) as ctx:
                C.verify_loaded_state_against_disk(fake3, cp["model_path"], cp["state_path"], spec)
            self.assertIn("wm.z_mean", str(ctx.exception))
            fake4 = make_fake()
            p0 = fake4.opt_wm.adam.param_groups[0]["params"][0]
            fake4.opt_wm.adam.state[p0]["exp_avg"][0, 0] += 1.0
            with self.assertRaises(RuntimeError) as ctx:
                C.verify_loaded_state_against_disk(fake4, cp["model_path"], cp["state_path"], spec)
            self.assertIn("opt_wm.adam.state", str(ctx.exception))
            if spec["aux_height_weight"] == 0.0:
                fake5 = make_fake()
                fake5.height_head = FakeMod({})
                with self.assertRaises(RuntimeError):
                    C.verify_loaded_state_against_disk(fake5, cp["model_path"], cp["state_path"], spec)


    def test_optimizer_missing_state_fails_closed_and_raises(self):
        for key in ("B42-D_2000", "D'42_2000"):
            spec, cp, make_fake = _make_disk_fake_runner_bundle(key)
            fake = make_fake()
            p0 = fake.opt_wm.adam.param_groups[0]["params"][0]
            self.assertIn("exp_avg", fake.opt_wm.adam.state[p0])
            del fake.opt_wm.adam.state[p0]["exp_avg"]
            rep = C.verify_loaded_state_against_disk(fake, cp["model_path"], cp["state_path"], spec, raise_on_error=False)
            self.assertIs(rep["ok"], False)
            self.assertIs(rep["opt_wm"]["ok"], False)
            self.assertIs(rep["opt_wm"]["adam"]["ok"], False)
            self.assertIs(rep["summary"]["all_exact_equal"], False)
            self.assertIn("param0.exp_avg", rep["opt_wm"]["adam"]["state"]["missing_state"])
            self.assertTrue(any("param0.exp_avg" in e for e in rep["opt_wm"]["adam"]["errors"]), rep["opt_wm"]["adam"]["errors"])
            self.assertTrue(any("param0.exp_avg" in e for e in rep["errors"]), rep["errors"])
            with self.assertRaises(RuntimeError) as ctx:
                C.verify_loaded_state_against_disk(fake, cp["model_path"], cp["state_path"], spec)
            self.assertIn("param0.exp_avg", str(ctx.exception))
            # Missing live optimizer must also fail nested + parent + top-level closed.
            fake2 = make_fake()
            fake2.opt_wm.muon = None
            rep2 = C.verify_loaded_state_against_disk(fake2, cp["model_path"], cp["state_path"], spec, raise_on_error=False)
            self.assertIs(rep2["ok"], False)
            self.assertIs(rep2["opt_wm"]["ok"], False)
            self.assertIs(rep2["opt_wm"]["muon"]["ok"], False)
            with self.assertRaises(RuntimeError):
                C.verify_loaded_state_against_disk(fake2, cp["model_path"], cp["state_path"], spec)

    def test_muon_group_setting_mutation_fails_closed_and_raises(self):
        spec, cp, make_fake = _make_disk_fake_runner_bundle("B42-D_2000")
        rep0 = C.verify_loaded_state_against_disk(make_fake(), cp["model_path"], cp["state_path"], spec)
        self.assertTrue(rep0["ok"])
        for setting in ("momentum", "nesterov", "ns_coefficients", "ns_steps", "adjust_lr_fn", "lr", "weight_decay", "eps"):
            self.assertIn(f"group0.{setting}", rep0["opt_wm"]["muon"]["group_settings"])
            self.assertTrue(rep0["opt_wm"]["muon"]["group_settings"][f"group0.{setting}"]["equal"], setting)
        for key, field, bad_value in (
            ("B42-D_2000", "momentum", 0.5),
            ("D'42_2000", "ns_steps", 3),
            ("D'42_2000", "adjust_lr_fn", "other"),
        ):
            spec_k, cp_k, make_k = _make_disk_fake_runner_bundle(key)
            fake = make_k()
            orig = fake.opt_wm.muon.param_groups[0][field]
            self.assertNotEqual(orig, bad_value)
            fake.opt_wm.muon.param_groups[0][field] = bad_value
            rep = C.verify_loaded_state_against_disk(fake, cp_k["model_path"], cp_k["state_path"], spec_k, raise_on_error=False)
            self.assertIs(rep["ok"], False)
            self.assertIs(rep["opt_wm"]["ok"], False)
            self.assertIs(rep["opt_wm"]["muon"]["ok"], False)
            self.assertIs(rep["opt_wm"]["adam"]["ok"], True)
            self.assertFalse(rep["opt_wm"]["muon"]["group_settings"][f"group0.{field}"]["equal"])
            self.assertTrue(any(field in e for e in rep["opt_wm"]["muon"]["errors"]), rep["opt_wm"]["muon"]["errors"])
            self.assertTrue(any(field in e for e in rep["errors"]), rep["errors"])
            with self.assertRaises(RuntimeError) as ctx:
                C.verify_loaded_state_against_disk(fake, cp_k["model_path"], cp_k["state_path"], spec_k)
            self.assertIn(field, str(ctx.exception))

class TestP15MonitoringAndP21Ledger(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
        self.tmpdir = TemporaryDirectory(prefix="p3c_mon_test_", dir=str(ROOT / "tmp"))
        self.tmp = Path(self.tmpdir.name)
        self.ps = _write_ps(self.tmp / "PROJECT_STATE.json")
        self.led = self.tmp / "budget_ledger.json"

    def tearDown(self):
        self.tmpdir.cleanup()

    @staticmethod
    def _wait(pred, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.005)
        return bool(pred())

    def test_nvidia_smi_sampler_failure_file_not_found_and_success(self):
        # Persistent rc=127 -> stops after 2 failures, status unavailable, peak None.
        calls = {"n": 0}

        def rc127(*a, **k):
            calls["n"] += 1
            return subprocess.CompletedProcess(args=a[0], returncode=127, stdout="", stderr="missing nvsmi_wrapper.py")

        with mock.patch("p3c_common.subprocess.run", side_effect=rc127) as mrun:
            smp = C.NvidiaSmiSampler(interval_s=0.005, max_consecutive_failures=2, device_id="1")
            with smp:
                self.assertTrue(self._wait(lambda: smp.status == "unavailable"))
                self.assertEqual(smp.query_count, 2)
                time.sleep(0.03)
                self.assertEqual(smp.query_count, 2)  # polling stopped
            summ = smp.summary()
            self.assertEqual(summ["nvidia_smi_status"], "unavailable")
            self.assertIsNone(summ["peak_smi_mib"])
            self.assertIn("rc=127", summ["sampler_error"])
            self.assertEqual(mrun.call_args[0][0][:3], ["nvidia-smi", "-i", "1"])
        # FileNotFoundError stops immediately without raising.
        with mock.patch("p3c_common.subprocess.run", side_effect=FileNotFoundError("nvidia-smi missing")) as mrun2:
            smp2 = C.NvidiaSmiSampler(interval_s=0.005, max_consecutive_failures=2)
            with smp2:
                self.assertTrue(self._wait(lambda: smp2.status == "unavailable"))
            s2 = smp2.summary()
            self.assertEqual(s2["nvidia_smi_status"], "unavailable")
            self.assertIsNone(s2["peak_smi_mib"])
            self.assertIn("FileNotFoundError", s2["sampler_error"])
            self.assertEqual(smp2.query_count, 1)
        # Success path queries only the target device and records the peak.
        with mock.patch("p3c_common.subprocess.run", return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="1234\n", stderr="")) as mok:
            smp3 = C.NvidiaSmiSampler(interval_s=0.005, max_consecutive_failures=2, device_id="1")
            with smp3:
                self.assertTrue(self._wait(lambda: smp3.samples >= 1))
            s3 = smp3.summary()
            self.assertEqual(s3["nvidia_smi_status"], "available")
            self.assertEqual(s3["peak_smi_mib"], 1234.0)
            self.assertIsNone(s3["sampler_error"])
            cmd = mok.call_args[0][0]
            self.assertEqual(cmd[:3], ["nvidia-smi", "-i", "1"])
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,0"}):
            self.assertEqual(C.NvidiaSmiSampler().device_id, "3")

    def test_peak_vram_record_sources(self):
        rec = C.build_peak_vram_record(
            {"nvidia_smi_status": "unavailable", "sampler_error": "rc=127", "peak_smi_mib": None},
            {"torch_peak_allocated_mib": 1000.0, "torch_peak_reserved_mib": 1234.0,
             "cuda_mem_info_start": {"free_mib": 100.0, "total_mib": 200.0},
             "cuda_mem_info_end": {"free_mib": 50.0, "total_mib": 200.0}},
        )
        self.assertEqual(rec["peak_vram_mib"], 1234.0)
        self.assertEqual(rec["peak_vram_source"], "torch_max_memory_reserved_mib_fallback")
        self.assertEqual(rec["nvidia_smi_status"], "unavailable")
        self.assertIsNone(rec["peak_smi_mib"])
        self.assertEqual(rec["sampler_error"], "rc=127")
        self.assertEqual(rec["cuda_mem_info_start"]["free_mib"], 100.0)
        rec2 = C.build_peak_vram_record(
            {"nvidia_smi_status": "available", "sampler_error": None, "peak_smi_mib": 3000.0},
            {"torch_peak_allocated_mib": 1000.0, "torch_peak_reserved_mib": 4000.0},
        )
        self.assertEqual(rec2["peak_vram_mib"], 3000.0)
        self.assertEqual(rec2["peak_vram_source"], "nvidia_smi")
        self.assertEqual(rec2["torch_peak_reserved_mib"], 4000.0)
        rec3 = C.build_peak_vram_record({"nvidia_smi_status": "unavailable", "peak_smi_mib": 999.0}, None)
        self.assertIsNone(rec3["peak_vram_mib"])
        self.assertEqual(rec3["peak_vram_source"], "unavailable")
        self.assertIsNone(rec3["peak_smi_mib"])

    def test_corrupted_ledger_total_reconciliation_caught(self):
        BL.init_ledger(self.led, project_state_path=self.ps, _allow_test_ledger_path=True)
        BL.reserve_run(self.led, run_id="r1", kind="snapshot_collect", tag="pool", cmd="c", handshake_token="t1", project_state_path=self.ps, _allow_test_ledger_path=True)
        led = BL.finalize_run(self.led, _run_rec("r1", 1700000000.0, 1700000100.0), project_state_path=self.ps, _allow_test_ledger_path=True)
        self.assertEqual(led["phase3c_budget"]["sum_diff_s"], 0.0)
        self.assertEqual(led["phase3c_budget"]["pre_recompute_persisted_diff_s"], 0.0)
        audit0 = BL.audit_persisted_totals(led)
        self.assertTrue(audit0["ok"])
        self.assertEqual(audit0["sum_diff_s"], 0.0)
        self.assertAlmostEqual(audit0["epoch_derived_sum_s"], 100.0, places=9)
        for field, delta in (("phase3c_gpu_used_s", 1.0), ("sum_of_elapsed_s", 0.5), ("project_total_gpu_used_s", 2.0)):
            corrupt = copy.deepcopy(led)
            corrupt["phase3c_budget"][field] += delta
            audit = BL.audit_persisted_totals(corrupt)
            self.assertFalse(audit["ok"], field)
            self.assertAlmostEqual(audit["sum_diff_s"], delta, places=6)
            self.assertIn(f"{field}_vs_expected_s", audit["components"])
            with self.assertRaises(RuntimeError) as ctx:
                BL.recompute_totals(copy.deepcopy(corrupt))
            self.assertIn("reconciliation failed", str(ctx.exception))
            snap = BL.budget_snapshot(corrupt)
            self.assertFalse(snap["sum_check_passed"])
            self.assertAlmostEqual(snap["sum_diff_s"], delta, places=6)
        corrupt_file = self.tmp / "corrupt_ledger.json"
        bad = copy.deepcopy(led)
        bad["phase3c_budget"]["phase3c_gpu_used_s"] += 1.0
        corrupt_file.write_text(json.dumps(bad, indent=2), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            BL.load_ledger(corrupt_file, project_state_path=self.ps, _allow_test_ledger_path=True)

    def test_peak_fields_persisted_and_validated(self):
        BL.init_ledger(self.led, project_state_path=self.ps, _allow_test_ledger_path=True)
        BL.reserve_run(self.led, run_id="rp1", kind="frozen_diag", tag="ckpt", cmd="c", handshake_token="tp1", project_state_path=self.ps, _allow_test_ledger_path=True)
        rec = _run_rec("rp1", 1700000000.0, 1700000040.0)
        rec.update(C.build_peak_vram_record(
            {"nvidia_smi_status": "unavailable", "sampler_error": "nvidia-smi rc=127", "peak_smi_mib": None},
            {"torch_peak_allocated_mib": 2000.0, "torch_peak_reserved_mib": 2500.0,
             "cuda_mem_info_start": {"free_mib": 20000.0, "total_mib": 24564.0},
             "cuda_mem_info_end": {"free_mib": 19000.0, "total_mib": 24564.0}},
        ))
        self.assertEqual(rec["peak_vram_mib"], 2500.0)
        self.assertEqual(rec["peak_vram_source"], "torch_max_memory_reserved_mib_fallback")
        led = BL.finalize_run(self.led, rec, project_state_path=self.ps, _allow_test_ledger_path=True)
        stored = led["runs"][-1]
        for k in ("nvidia_smi_status", "sampler_error", "peak_smi_mib", "cuda_mem_info_start", "cuda_mem_info_end",
                  "torch_peak_allocated_mib", "torch_peak_reserved_mib", "peak_vram_mib", "peak_vram_source"):
            self.assertIn(k, stored)
        self.assertEqual(stored["peak_smi_mib"], None)
        self.assertEqual(stored["peak_vram_mib"], 2500.0)
        self.assertEqual(stored["peak_vram_source"], "torch_max_memory_reserved_mib_fallback")
        self.assertEqual(stored["torch_peak_allocated_mib"], 2000.0)
        # Invalid source / inconsistent peak/source rejected.
        for bad_update in (
            {"peak_vram_source": "bogus"},
            {"peak_vram_source": "nvidia_smi", "peak_smi_mib": 100.0, "peak_vram_mib": 200.0},
            {"peak_vram_source": "torch_max_memory_reserved_mib_fallback", "torch_peak_reserved_mib": None},
            {"peak_vram_source": "unavailable", "peak_vram_mib": 100.0},
        ):
            bad = dict(rec)
            bad["run_id"] = "rp_bad"
            bad.update(bad_update)
            with self.assertRaises(ValueError):
                BL._validate_run_record(bad)
        # nvidia_smi available takes precedence and stores smi peak.
        rec2 = _run_rec("rp2", 1700000100.0, 1700000110.0)
        rec2.update(C.build_peak_vram_record(
            {"nvidia_smi_status": "available", "sampler_error": None, "peak_smi_mib": 3000.0},
            {"torch_peak_allocated_mib": 2000.0, "torch_peak_reserved_mib": 3500.0},
        ))
        self.assertEqual(rec2["peak_vram_mib"], 3000.0)
        self.assertEqual(rec2["peak_vram_source"], "nvidia_smi")
        BL._validate_run_record(rec2)


class TestP13P16CoverageAndIdentity(unittest.TestCase):
    def test_probe_coverage_arrays_pass_fail_dedup(self):
        def make(n_per_clip):
            uid, eps, clips, ters, envs = 0, [], [], [], []
            for ci, c in enumerate(C.TRAIN8):
                for j in range(n_per_clip):
                    for step in (0, 1):
                        uid = uid + 1
                        eps.append(step); clips.append(c); ters.append(100 + ci); envs.append(ci)
                    # uid was incremented inside loop -> use explicit episode ids
            # rebuild explicitly with one uid per episode
            e_uid, e_eps, e_clip, e_ter, e_env = [], [], [], [], []
            uid = 1000
            for ci, c in enumerate(C.TRAIN8):
                for j in range(n_per_clip):
                    for step in (0, 1):
                        e_uid.append(uid); e_eps.append(step); e_clip.append(c); e_ter.append(100 + ci); e_env.append(ci)
                    uid += 1
            return e_uid, e_eps, e_clip, e_ter, e_env

        uid, eps, clips, ters, envs = make(3)
        rep = C.audit_probe_coverage_arrays("pool_s42_from_B", uid, eps, clips, ters, envs)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["split_semantics"], "feasibility_only")
        self.assertEqual(rep["split_label"], "feasibility_only")
        self.assertIs(rep["feasibility_only"], True)
        self.assertIn("run_p3c_ridge_probe.py", rep["canonical_split_note"])
        self.assertEqual(rep["dedup_unique_transitions"], 8 * 3 * 2)
        self.assertEqual(rep["fit_unique_episodes_total"], 16)  # 2 fit of 3 per clip
        self.assertEqual(rep["heldout_unique_episodes_total"], 8)
        self.assertEqual(rep["unique_episodes_per_clip"], {str(c): 3 for c in C.TRAIN8})
        for c in C.TRAIN8:
            sp = rep["split_per_clip"][str(c)]
            self.assertEqual(sp["n_fit_episodes"], 2)
            self.assertEqual(sp["n_heldout_episodes"], 1)
            self.assertEqual(sp["n_fit_samples"], 4)
            self.assertEqual(sp["n_heldout_samples"], 2)
        uid2, eps2, clips2, ters2, envs2 = make(2)
        rep2 = C.audit_probe_coverage_arrays("pool_s42_from_B", uid2, eps2, clips2, ters2, envs2)
        self.assertTrue(rep2["ok"])
        self.assertEqual(rep2["fit_unique_episodes_total"], 8)
        uid1, eps1, clips1, ters1, envs1 = make(1)
        with self.assertRaises(RuntimeError) as ctx:
            C.audit_probe_coverage_arrays("pool_s42_from_B", uid1, eps1, clips1, ters1, envs1)
        self.assertIn("insufficient probe coverage", str(ctx.exception))
        self.assertIn("unique_episodes=1 < 2", str(ctx.exception))
        r_fail = C.audit_probe_coverage_arrays("pool_s42_from_B", uid2, eps2, clips2, ters2, envs2, raise_on_fail=False, min_pool_fit_episodes=9)
        self.assertFalse(r_fail["ok"])
        self.assertTrue(any("pool fit unique episodes=8 < 9" in x for x in r_fail["failures"]))
        # Duplicate consistent rows are deduplicated.
        rep_dup = C.audit_probe_coverage_arrays("pool_s42_from_B", uid2 + uid2[:4], eps2 + eps2[:4], clips2 + clips2[:4], ters2 + ters2[:4], envs2 + envs2[:4], raise_on_fail=False)
        self.assertEqual(rep_dup["n_duplicate_rows"], 4)
        self.assertEqual(rep_dup["dedup_unique_transitions"], len(uid2))
        # Inconsistent duplicate / unseen clip / same uid in two clips raise.
        with self.assertRaises(RuntimeError):
            C.audit_probe_coverage_arrays("p", [1, 1], [0, 0], [636, 310], [841, 841], [0, 0])
        with self.assertRaises(ValueError):
            C.audit_probe_coverage_arrays("p", [1, 2], [0, 0], [636, 746], [841, 900], [0, 1])
        with self.assertRaises(RuntimeError):
            C.audit_probe_coverage_arrays("p", [1, 1], [0, 1], [636, 310], [841, 888], [0, 1])

    @staticmethod
    def _valid_pool_docs(pool_name: str):
        spec = C.POOL_BY_NAME[pool_name]
        names = [f"{pool_name}_b{sd}" for sd in C.BATCH_SEEDS]
        meta = {
            "schema_version": "phase3c_snapshot_meta_v1", "pool_name": pool_name, "seed_group": spec["seed_group"],
            "kind": spec["kind"], "collector_checkpoint": spec["collector"], "collection_seed": spec["collection_seed"],
            "batch_seeds": list(C.BATCH_SEEDS), "unseen_clip_count": 0, "outside_train8_count": 0, "finite_all": True,
            "batch_digests": {nm: f"h{i}" for i, nm in enumerate(names)},
        }
        batches = [{
            "schema_version": "phase3c_snapshot_batch_v1", "batch_name": nm, "pool_name": pool_name,
            "seed_group": spec["seed_group"], "kind": spec["kind"], "collector_checkpoint": spec["collector"],
            "batch_seed": sd,
        } for nm, sd in zip(names, C.BATCH_SEEDS)]
        payload = {
            "schema_version": "phase3c_snapshot_pool_v1", "pool_name": pool_name, "seed_group": spec["seed_group"],
            "kind": spec["kind"], "collector_checkpoint": spec["collector"], "collection_seed": spec["collection_seed"],
            "batch_seeds": list(C.BATCH_SEEDS), "batches": batches,
        }
        return meta, payload

    def test_validate_pool_identity_strict(self):
        meta, payload = self._valid_pool_docs("pool_s42_from_B")
        res = C.validate_pool_identity("pool_s42_from_B", meta, payload)
        self.assertTrue(res["ok"])
        self.assertEqual(res["batch_seeds"], list(C.BATCH_SEEDS))
        self.assertEqual(res["batch_names"], [f"pool_s42_from_B_b{sd}" for sd in C.BATCH_SEEDS])
        mutations = []
        m = copy.deepcopy(meta); m["batch_seeds"] = [1001, 1001, 1003, 1004]; mutations.append((m, None))
        m = copy.deepcopy(meta); m["collector_checkpoint"] = "D'42_4000"; mutations.append((m, None))
        m = copy.deepcopy(meta); m["collection_seed"] = 4202; mutations.append((m, None))
        m = copy.deepcopy(meta); m["kind"] = "from_Dp"; mutations.append((m, None))
        m = copy.deepcopy(meta); m["unseen_clip_count"] = 1; mutations.append((m, None))
        m = copy.deepcopy(meta); m["batch_digests"] = {"x": "1"}; mutations.append((m, None))
        p = copy.deepcopy(payload); p["batches"][1]["batch_seed"] = 1001; mutations.append((meta, p))
        p = copy.deepcopy(payload); p["batches"][1]["batch_name"] = p["batches"][0]["batch_name"]; mutations.append((meta, p))
        p = copy.deepcopy(payload); p["collection_seed"] = 999; mutations.append((meta, p))
        p = copy.deepcopy(payload); p["batches"] = p["batches"][:3]; mutations.append((meta, p))
        p = copy.deepcopy(payload); p["batches"][0]["kind"] = "from_Dp"; mutations.append((meta, p))
        for mm, pp in mutations:
            with self.assertRaises(RuntimeError):
                C.validate_pool_identity("pool_s42_from_B", mm, pp)
        # Repeat pool identity also validates against its pool spec.
        meta_r, payload_r = self._valid_pool_docs(C.REPEAT_POOL)
        self.assertTrue(C.validate_pool_identity(C.REPEAT_POOL, meta_r, payload_r)["ok"])

    def test_snapshot_schema_validation(self):
        req = set(C.REQUIRED_SNAPSHOT_TENSOR_KEYS)
        for k in ("window_age0", "sample_window_idx", "sample_step", "episode_uid", "ep_step", "env_id", "clip_id", "terrain_id"):
            self.assertIn(k, req)
        with self.assertRaises(RuntimeError):
            C.validate_snapshot_batch_schema({})
        b = {}
        for k, shp in C.EXPECTED_SNAPSHOT_SHAPES.items():
            dt = torch.uint8 if k in ("depth0", "depth1", "recon_in", "recon_tgt") else (torch.bool if k in ("window_done_last_step", "done_at_s1") else (torch.uint8 if k == "depth_delay" else torch.float32 if k in ("s", "s1", "a", "a_prev", "xi_dyn", "xi_raw", "contact", "mask", "aux_height_tgt") else torch.int64))
            b[k] = torch.zeros(shp, dtype=dt)
        idx = torch.arange(512, dtype=torch.long)
        b["sample_window_idx"] = idx // 8
        b["sample_step"] = idx % 8
        b["window_env"] = torch.arange(1024, dtype=torch.long)
        b["window_clip_id"] = torch.tensor([C.TRAIN8[i % 8] for i in range(1024)], dtype=torch.long)
        b["window_terrain_id"] = torch.arange(1024, dtype=torch.long)
        b["window_episode_uid"] = torch.arange(1024, dtype=torch.long)
        b["clip_id"] = b["window_clip_id"][b["sample_window_idx"]].clone()
        b["terrain_id"] = b["window_terrain_id"][b["sample_window_idx"]].clone()
        b["episode_uid"] = b["window_episode_uid"][b["sample_window_idx"]].clone()
        b["env_id"] = b["window_env"][b["sample_window_idx"]].clone()
        rep = C.validate_snapshot_batch_schema(b)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["n_keys"], len(C.REQUIRED_SNAPSHOT_TENSOR_KEYS))
        b["clip_id"][0] = 746
        with self.assertRaises(RuntimeError):
            C.validate_snapshot_batch_schema(b)
        b["clip_id"][0] = b["window_clip_id"][0]
        b["sample_step"][0] = 1
        with self.assertRaises(RuntimeError):
            C.validate_snapshot_batch_schema(b)

    def test_diag_validate_child_result_preflight_hashes(self):
        self.assertEqual(C.ADAM_CLIP_SEMANTICS, "fixed_clip_counterfactual")
        (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="p3c_res_test_", dir=str(ROOT / "tmp")) as td:
            spec = C.CHECKPOINT_BY_KEY["B42-D_2000"]
            lat_path = Path(td) / "latents.pt"
            lat_path.write_bytes(b"latents")
            lat_sha = C.sha256_file(lat_path)
            pools = [p["name"] for p in C.expected_pool_specs_for_seed(42)]
            preflight = {pn: {"batches_pt": f"/x/{pn}/batches.pt", "meta_path": f"/x/{pn}/meta.json",
                              "batches_pt_sha256": f"sha_{pn}", "meta_json_sha256": f"msha_{pn}",
                              "collector_checkpoint": C.POOL_BY_NAME[pn]["collector"],
                              "collection_seed": C.POOL_BY_NAME[pn]["collection_seed"]} for pn in pools}
            names = [f"{pn}_b{sd}" for pn in pools for sd in C.BATCH_SEEDS]
            res = {
                "schema_version": FD.RESULT_SCHEMA, "checkpoint_key": spec["key"],
                "invariants": {"tensor_state": {"ok": True, "max_abs_diff": 0.0}, "disk_unchanged": True, "xi_tensors_included_in_state_digest": True},
                "depth_spec": {"offsets_match_expected": True, "skip": 5},
                "resume_lock": {"resume_publish_intercepted": 1, "hook_ran_before_runner_line_491": True},
                "load_verification": {"ok": True, "summary": {"all_exact_equal": True, "max_abs_diff": 0.0}},
                "schema_validation": {"all_ok": True},
                "config": {"metadata_cache_enabled": True, "metadata_cache_lossless_verified": True, "metadata_cache_verified_by_build": True},
                "contract": {"ok": True, "ok_after_eval": True, "height_head_forward_calls": 0, "height_head_forward_calls_after_eval": 0, "height_head_present": False},
                "finite_all": True,
                "t1": {"batches": [{"batch_name": n} for n in names]},
                "t2": {"batches": [{"batch_name": n} for n in names]},
                "latents_export": {"latents_pt": str(lat_path), "latents_pt_sha256": lat_sha},
                "input_snapshots": {pn: {"batches_pt": f"/x/{pn}/batches.pt", "meta_path": f"/x/{pn}/meta.json",
                                          "batches_pt_sha256": f"sha_{pn}", "meta_json_sha256": f"msha_{pn}",
                                          "collector_checkpoint": C.POOL_BY_NAME[pn]["collector"],
                                          "collection_seed": C.POOL_BY_NAME[pn]["collection_seed"],
                                          "batch_seeds": list(C.BATCH_SEEDS)} for pn in pools},
            }
            self.assertEqual(FD._validate_child_result(res, spec, preflight), [])
            bad = copy.deepcopy(res); bad["input_snapshots"][pools[0]]["batches_pt_sha256"] = "tampered"
            errs = FD._validate_child_result(bad, spec, preflight)
            self.assertTrue(any("batches_pt sha != preflight" in e for e in errs), errs)
            bad = copy.deepcopy(res); bad["input_snapshots"][pools[1]]["meta_json_sha256"] = "tampered"
            errs = FD._validate_child_result(bad, spec, preflight)
            self.assertTrue(any("meta_json sha != preflight" in e for e in errs), errs)
            bad = copy.deepcopy(res); bad["input_snapshots"].pop(pools[0])
            errs = FD._validate_child_result(bad, spec, preflight)
            self.assertTrue(any("pools" in e for e in errs), errs)
            bad = copy.deepcopy(res); bad["depth_spec"]["skip"] = 4
            errs = FD._validate_child_result(bad, spec, preflight)
            self.assertTrue(any("depth_spec" in e for e in errs), errs)
            bad = copy.deepcopy(res); bad["resume_lock"]["resume_publish_intercepted"] = 0
            errs = FD._validate_child_result(bad, spec, preflight)
            self.assertTrue(any("resume lock" in e for e in errs), errs)

if __name__ == "__main__":
    unittest.main()
