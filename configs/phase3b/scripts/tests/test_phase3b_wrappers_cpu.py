#!/usr/bin/env python3
"""Phase 3B T0-B-Fix focused CPU-only wrapper/ledger/porcelain/smoke-helper tests.

Run strictly CPU-only:
    CUDA_VISIBLE_DEVICES="" /root/gpufree-data/ACP/.conda/acp/bin/python -m unittest -v \
        artifacts/phase3b/scripts/tests/test_phase3b_wrappers_cpu.py

Covers the surgical fixes for T0-D audit findings #1-#11/#13 and the two T0-C runner edge cases:
  * P0 #1: exclusive flock GPU-slot reservation/contention rejection, timeout reaping, interrupted
    startup charging and clean run_id active_run reservation/clearing for budget_ledger_p3b,
    run_phase3b_train and run_phase3b_smoke (including direct standalone smoke child guard);
  * P1 #2-#8/#12: collection 6-list stats dict, parity key separation + full NumPy RNG tuple,
    2-D mask terminal gathering, y-major [B,7,9] single-step edge detection, false input_copy_exact
    detection, steady-state budget projection (~6.0 h not 9.155 h on a 36 s startup), diagnostics schema;
  * P1 #9-#11: check_pinned_repos_clean() on the actual allowed 2-file InstinctMJ diff and on temp
    repos (extra file / wrong HEAD / missing diff), formal override rejection, seg1 provenance hash
    & symlink escape rejection, strict 5-stage observed-seed guard, xi restore exception propagation,
    canonical T3_eval paths, frozen lock registration and run_meta/eval_meta pair;
  * P2 #13 + C: height sidecar <-> positive aux_height_weight reload; missing latent_dec leaves
    height_head and wm weights completely unmutated; strict depth incompatibility preserved.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = ROOT / "artifacts/phase3b/scripts"
TESTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import budget_ledger_p3b as BL  # noqa: E402
import run_phase3b_eval as EV  # noqa: E402
import run_phase3b_smoke as SM  # noqa: E402
import run_phase3b_train as TR  # noqa: E402
import instinct_mj.rl.acp.runner as RM  # noqa: E402

TMP_ROOT = ROOT / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
TEST_TMP = Path(tempfile.mkdtemp(prefix="p3b_wrappers_cpu_", dir=str(TMP_ROOT)))


def _load_hook_module(td: Path, *, profile: str = "probe", extra_env: dict[str, str] | None = None):
    """Import a fresh phase3b_depth_hook instance with a temp passive dir (no repo writes)."""
    importlib.invalidate_caches()
    hook_path = SCRIPTS_DIR / "hook" / "phase3b_depth_hook.py"
    name = f"_p3b_hook_r2_{abs(hash((str(td), profile, str(sorted((extra_env or {}).items()))))) % 10_000_000}"
    spec = importlib.util.spec_from_file_location(name, str(hook_path))
    mod = importlib.util.module_from_spec(spec)
    env_patch = {
        "P3B_EXPECTED_AUX_HEIGHT_WEIGHT": "1.0",
        "P1B_PASSIVE_DIR": str(td),
        "P3B_HOOK_PROFILE": profile,
        "P2A_EXPECTED_CUDA_GRAPH_POLICY": "0" if profile == "probe" else "1",
    }
    if extra_env:
        env_patch.update(extra_env)
    with mock.patch.dict(os.environ, env_patch, clear=False):
        spec.loader.exec_module(mod)
    return mod


def _pid_running(pid: int) -> bool:
    """True if pid exists and is not a zombie."""
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text().split()
        if len(stat) > 2 and stat[2] == "Z":
            return False
    except Exception:  # noqa: BLE001
        pass
    return True


def _write_ps(tmp: Path, status: str = "RUNNING") -> Path:
    ps = tmp / "PROJECT_STATE.json"
    ps.write_text(
        json.dumps({
            "status": status,
            "pause_reason": None,
            "updated_at": "2027-01-01T19:00:00+08:00",
            "phase3b_start": {"start_iso": "2027-01-01T18:00:00+08:00", "start_epoch": 1798797600.0},
        }),
        encoding="utf-8",
    )
    return ps


def _make_ledger_env(tmp: Path, status: str = "RUNNING") -> tuple[Path, Path]:
    ps = _write_ps(tmp, status=status)
    led = tmp / "budget_ledger.json"
    if not led.exists():
        BL.atomic_json(led, BL.default_ledger(ps))
    return led, ps


def _load_ledger(led: Path, ps: Path) -> dict:
    return BL.load_ledger(led, project_state_path=ps, _allow_test_ledger_path=True)


def _make_train_spec(tmp: Path, cli: list[str] | None = None, max_iters: int = 1) -> dict:
    ap = TR.build_parser()
    spec = dict(TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d", "--mode", "smoke", "--max-iters", str(max_iters)])))
    spec.update({
        "mode": "smoke",
        "max_iters": int(max_iters),
        "experiment_dir": str(tmp / "exp"),
        "meta_dir": str(tmp / "meta"),
        "passive_dir": str(tmp / "meta" / "passive"),
        "train_log": str(tmp / "exp" / "train.log"),
        "cli": list(cli or [sys.executable, "-c", "pass"]),
        "env_overrides": {},
        "resume_checkpoint": None,
        "ledger": str(tmp / "budget_ledger.json"),
    })
    return spec


@contextlib.contextmanager
def _no_parent_env():
    keys = ("P3B_SMOKE_PARENT_RUN_ID", "P3B_SMOKE_PARENT_TOKEN")
    with mock.patch.dict(os.environ, {}, clear=False):
        for k in keys:
            os.environ.pop(k, None)
        yield


class TestP0LaunchControls(unittest.TestCase):
    def test_budget_ledger_gpu_slot_reservation_update_contention(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            BL.reserve_gpu_slot(
                led, run_id="unit_run_1", record={"kind": "unit"},
                project_state_path=ps, check_gpu_apps=True, gpu_apps_fn=lambda: [], process_checker=lambda: [],
                _allow_test_ledger_path=True,
            )
            act = _load_ledger(led, ps)["active_run"]
            self.assertEqual(act["run_id"], "unit_run_1")
            self.assertEqual(act["pid"], os.getpid())
            self.assertEqual(act["supervisor_pid"], os.getpid())
            self.assertEqual(act["status"], "RESERVING")
            # any existing active_run (alive or stale) is rejected for another run
            with self.assertRaises(RuntimeError):
                BL.reserve_gpu_slot(
                    led, run_id="unit_run_2", record={}, project_state_path=ps,
                    gpu_apps_fn=lambda: [], process_checker=lambda: [], _allow_test_ledger_path=True,
                )
            # update by matching run_id (supervisor owns it)
            BL.update_run_slot(
                led, run_id="unit_run_1", updates={"pid": 424242, "status": "RUNNING"},
                project_state_path=ps, enforce_owner=False, _allow_test_ledger_path=True,
            )
            act = _load_ledger(led, ps)["active_run"]
            self.assertEqual(act["pid"], 424242)
            self.assertEqual(act["status"], "RUNNING")
            with self.assertRaises(RuntimeError):
                BL.update_run_slot(led, run_id="wrong_id", updates={"status": "X"}, project_state_path=ps,
                                   enforce_owner=False, _allow_test_ledger_path=True)
            # mismatched clear_active_if_run_id does NOT clear active; duplicate run_id append refused
            led_doc = BL.append_run(led, {"run_id": "unit_run_1", "wall_s": 2.0, "status": "completed"},
                                    project_state_path=ps, clear_active_if_run_id="other", _allow_test_ledger_path=True)
            self.assertIsNotNone(led_doc["active_run"])
            self.assertAlmostEqual(led_doc["phase3b_budget"]["phase3b_gpu_used_s"], 2.0, places=6)
            with self.assertRaises(ValueError):
                BL.append_run(led, {"run_id": "unit_run_1", "wall_s": 1.0}, project_state_path=ps,
                              clear_active_if_run_id="other", _allow_test_ledger_path=True)
            led_doc = BL.append_run(led, {"run_id": "unit_run_1b", "wall_s": 1.0}, project_state_path=ps,
                                    clear_active_if_run_id="unit_run_1", _allow_test_ledger_path=True)
            self.assertIsNone(led_doc["active_run"])
            self.assertAlmostEqual(led_doc["phase3b_budget"]["phase3b_gpu_used_s"], 3.0, places=6)

    def test_budget_ledger_rejects_live_gpu_apps_and_paused_state(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            with self.assertRaises(RuntimeError) as ctx:
                BL.reserve_gpu_slot(led, run_id="busy_1", record={}, project_state_path=ps,
                                    gpu_apps_fn=lambda: ["1234 python 512MiB"], process_checker=lambda: [],
                                    _allow_test_ledger_path=True)
            self.assertIn("GPU busy", str(ctx.exception))
            self.assertIsNone(_load_ledger(led, ps)["active_run"])
            ps_paused = _write_ps(tmp, status="PAUSED_QUOTA")
            with self.assertRaises(RuntimeError):
                BL.reserve_gpu_slot(led, run_id="paused_1", record={}, project_state_path=ps_paused,
                                    gpu_apps_fn=lambda: [], process_checker=lambda: [], _allow_test_ledger_path=True)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])

    def test_train_contention_rejection_does_not_spawn(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            spec = _make_train_spec(tmp, cli=[sys.executable, "-c", "raise SystemExit(0)"])
            BL.reserve_gpu_slot(led, run_id="existing_run", record={"kind": "other"}, project_state_path=ps,
                                gpu_apps_fn=lambda: [], process_checker=lambda: [], _allow_test_ledger_path=True)
            spawned = {"n": 0}

            def _must_not_spawn(*a, **kw):
                spawned["n"] += 1
                raise AssertionError("child spawned despite contention")

            args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "smoke"])
            rc = TR.execute_run(
                args, spec, _ledger_path_override=led, _project_state_override=ps, _allow_test_ledger_path=True,
                _popen_fn=_must_not_spawn, _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                _skip_completion_evidence=True,
            )
            self.assertEqual(rc, 3)
            self.assertEqual(spawned["n"], 0)
            doc = _load_ledger(led, ps)
            self.assertEqual(doc["active_run"]["run_id"], "existing_run")
            self.assertEqual(len(doc["runs"]), 0)

    def test_train_timeout_reaps_child_charges_and_clears_active_run(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            spec = _make_train_spec(tmp, cli=[sys.executable, "-c", "import time; time.sleep(30)"])
            args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "smoke"])
            t0 = time.time()
            rc = TR.execute_run(
                args, spec, _ledger_path_override=led, _project_state_override=ps, _allow_test_ledger_path=True,
                _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                _wall_cap_override=0.6, _sigint_at_override=0.35, _sigkill_at_override=0.5, _poll_s_override=0.02,
                _skip_completion_evidence=True,
            )
            elapsed = time.time() - t0
            self.assertNotEqual(rc, 0)
            self.assertLess(elapsed, 10.0)
            doc = _load_ledger(led, ps)
            self.assertIsNone(doc["active_run"])
            self.assertEqual(len(doc["runs"]), 1)
            rec = doc["runs"][0]
            self.assertGreaterEqual(rec["wall_s"], 0.3)
            self.assertTrue(rec["timed_out"])
            self.assertIn(rec["status"], ("timeout", "error"))
            self.assertFalse(rec["validation_ok"])
            self.assertFalse(rec["exitcode"] == 0)
            self.assertGreater(rec["wall_s"], 0.0001)
            self.assertFalse(BL._pid_alive(rec["pid"]), f"child pid {rec['pid']} still alive after reap")
            self.assertTrue(rec["run_id"].startswith(spec["run_name"]))

    def test_train_interrupted_startup_charges_and_clears_active_run(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            spec = _make_train_spec(tmp)

            def _spawn_fails(*a, **kw):
                raise RuntimeError("spawn boom")

            args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "smoke"])
            rc = TR.execute_run(
                args, spec, _ledger_path_override=led, _project_state_override=ps, _allow_test_ledger_path=True,
                _popen_fn=_spawn_fails, _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                _wall_cap_override=1.0, _skip_completion_evidence=True,
            )
            self.assertEqual(rc, 1)
            doc = _load_ledger(led, ps)
            self.assertIsNone(doc["active_run"])
            self.assertEqual(len(doc["runs"]), 1)
            rec = doc["runs"][0]
            self.assertIn("spawn boom", rec["error"])
            self.assertEqual(rec["status"], "error")
            self.assertGreaterEqual(rec["wall_s"], 0.0)
            self.assertTrue(rec["charged"] if "charged" in rec else True)

    def test_train_success_run_id_consistency_and_pid_update(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            spec = _make_train_spec(tmp, cli=[sys.executable, "-c", "pass"])
            observed: dict = {}
            orig_update = BL.update_run_slot

            def _capture_update(*a, **kw):
                observed["run_id"] = kw.get("run_id")
                observed["updates"] = dict(kw.get("updates") or {})
                return orig_update(*a, **kw)

            args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "smoke"])
            with mock.patch.object(BL, "update_run_slot", side_effect=_capture_update):
                rc = TR.execute_run(
                    args, spec, _ledger_path_override=led, _project_state_override=ps, _allow_test_ledger_path=True,
                    _gpu_apps_fn=lambda: [], _process_checker=lambda: [], _skip_completion_evidence=True,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(observed["updates"]["status"], "RUNNING")
            self.assertIsInstance(observed["updates"]["pid"], int)
            doc = _load_ledger(led, ps)
            self.assertIsNone(doc["active_run"])
            self.assertEqual(len(doc["runs"]), 1)
            rec = doc["runs"][0]
            self.assertEqual(rec["run_id"], observed["run_id"])
            self.assertEqual(rec["pid"], observed["updates"]["pid"])
            self.assertEqual(rec["status"], "completed")
            self.assertTrue(rec["validation_ok"])

    def test_smoke_suite_reservation_contention_and_close(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            ctx = SM.reserve_suite_slot(led, ps, "unit_smoke", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                        allow_test=True, poll_s=0.01)
            act = _load_ledger(led, ps)["active_run"]
            self.assertEqual(act["run_id"], ctx["suite_run_id"])
            self.assertEqual(act["kind"], "smoke_suite")
            self.assertEqual(act["status"], "RESERVING")
            self.assertEqual(act["pid"], os.getpid())
            with self.assertRaises(RuntimeError):
                SM.reserve_suite_slot(led, ps, "unit_smoke_2", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                      allow_test=True)
            SM.close_suite_slot(ctx)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])
            with self.assertRaises(RuntimeError) as c2:
                SM.reserve_suite_slot(led, ps, "busy", gpu_apps_fn=lambda: ["999 gpu 1MiB"], process_checker=lambda: [],
                                      allow_test=True)
            self.assertIn("GPU busy", str(c2.exception))
            self.assertIsNone(_load_ledger(led, ps)["active_run"])

    def test_smoke_child_timeout_reaps_charges_and_finally(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            ctx = SM.reserve_suite_slot(led, ps, "unit_child", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                        allow_test=True, poll_s=0.01)
            res = SM.run_child_attempt(
                ctx, "dummy_timeout", [sys.executable, "-c", "import time; time.sleep(30)"],
                os.environ.copy(), cwd=tmp, log=tmp / "dummy_timeout.log", timeout_s=0.3,
                record_extra={"mode": "dummy"},
            )
            self.assertTrue(res["timed_out"])
            self.assertNotEqual(res["returncode"], 0)
            self.assertTrue(res["charged"])
            self.assertGreaterEqual(res["wall_s"], 0.25)
            self.assertLess(res["wall_s"], 10.0)
            self.assertFalse(BL._pid_alive(res["pid"]), "timed-out child was not reaped")
            doc = _load_ledger(led, ps)
            self.assertIsNotNone(doc["active_run"])
            self.assertEqual(doc["active_run"]["run_id"], ctx["suite_run_id"])
            self.assertEqual(len(doc["runs"]), 1)
            rec = doc["runs"][0]
            self.assertEqual(rec["run_id"], f"{ctx['suite_run_id']}::dummy_timeout")
            self.assertEqual(rec["status"], "timeout")
            self.assertAlmostEqual(rec["wall_s"], res["wall_s"], places=6)
            SM.close_suite_slot(ctx)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])

    def test_smoke_child_interrupted_startup_charges(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)

            def _bad_popen(*a, **kw):
                raise RuntimeError("smoke spawn boom")

            ctx = SM.reserve_suite_slot(led, ps, "unit_child_fail", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                        allow_test=True, popen_fn=_bad_popen, poll_s=0.01)
            res = SM.run_child_attempt(ctx, "dummy_fail", ["x"], os.environ.copy(), cwd=tmp,
                                       log=tmp / "dummy_fail.log", timeout_s=5.0)
            self.assertIn("smoke spawn boom", res["error"])
            self.assertTrue(res["charged"])
            self.assertGreaterEqual(res["wall_s"], 0.0)
            doc = _load_ledger(led, ps)
            self.assertIsNotNone(doc["active_run"])
            self.assertEqual(len(doc["runs"]), 1)
            self.assertEqual(doc["runs"][0]["status"], "error")
            self.assertIn("smoke spawn boom", doc["runs"][0]["error"])
            SM.close_suite_slot(ctx)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])

    def test_smoke_child_ledger_guard_standalone_and_parent_token(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            calls = {"n": 0}

            def _fn(args):
                calls["n"] += 1
                return 0

            with _no_parent_env():
                rc = SM._child_ledger_guard(
                    "unit_child", _fn, None, led_path=led, ps_path=ps, allow_test=True,
                    gpu_apps_fn=lambda: [], process_checker=lambda: [],
                )
                self.assertEqual(rc, 0)
                self.assertEqual(calls["n"], 1)
                doc = _load_ledger(led, ps)
                self.assertIsNone(doc["active_run"])
                self.assertEqual(len(doc["runs"]), 1)
                rec = doc["runs"][0]
                self.assertEqual(rec["kind"], "smoke_child_standalone")
                self.assertEqual(rec["status"], "completed")
                self.assertGreaterEqual(rec["wall_s"], 0.0)
                # raising child -> charged as error and active cleared
                def _boom(args):
                    raise RuntimeError("child body failed")
                rc2 = SM._child_ledger_guard(
                    "unit_child_boom", _boom, None, led_path=led, ps_path=ps, allow_test=True,
                    gpu_apps_fn=lambda: [], process_checker=lambda: [],
                )
                self.assertEqual(rc2, 1)
                doc = _load_ledger(led, ps)
                self.assertIsNone(doc["active_run"])
                self.assertEqual(len(doc["runs"]), 2)
                self.assertEqual(doc["runs"][-1]["status"], "error")
            # GPU busy -> standalone child refuses before invoking fn
            calls["n"] = 0
            with _no_parent_env():
                rc3 = SM._child_ledger_guard(
                    "unit_child_busy", _fn, None, led_path=led, ps_path=ps, allow_test=True,
                    gpu_apps_fn=lambda: ["77 python 1MiB"], process_checker=lambda: [],
                )
            self.assertEqual(rc3, 3)
            self.assertEqual(calls["n"], 0)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])
            # parent-token path verifies suite reservation and does NOT charge separately or call gpu check
            ctx = SM.reserve_suite_slot(led, ps, "unit_parent", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                        allow_test=True, poll_s=0.01)
            with mock.patch.dict(os.environ, {"P3B_SMOKE_PARENT_RUN_ID": ctx["suite_run_id"],
                                              "P3B_SMOKE_PARENT_TOKEN": ctx["suite_token"]}):
                rc4 = SM._child_ledger_guard(
                    "unit_child_parent", _fn, None, led_path=led, ps_path=ps, allow_test=True,
                    gpu_apps_fn=lambda: ["must not call"], process_checker=lambda: [],
                )
                self.assertEqual(rc4, 0)
                self.assertEqual(calls["n"], 1)
                self.assertEqual(len(_load_ledger(led, ps)["runs"]), 2)
            with mock.patch.dict(os.environ, {"P3B_SMOKE_PARENT_RUN_ID": ctx["suite_run_id"],
                                              "P3B_SMOKE_PARENT_TOKEN": "wrong-token"}):
                calls["n"] = 0
                rc5 = SM._child_ledger_guard(
                    "unit_child_bad_token", _fn, None, led_path=led, ps_path=ps, allow_test=True,
                    gpu_apps_fn=lambda: [], process_checker=lambda: [],
                )
                self.assertEqual(rc5, 2)
                self.assertEqual(calls["n"], 0)
            SM.close_suite_slot(ctx)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])


class TestP1SmokeHelpersAndSchema(unittest.TestCase):
    def test_collection_stats_six_fresh_lists_match_runner(self):
        stats = SM._new_collect_stats()
        self.assertEqual(stats, {"ep_len": [], "term": [], "done": [], "jl_soft": [], "rec_episodes": [], "rec_samples": []})
        runner_src = (ROOT / "InstinctMJ/src/instinct_mj/rl/acp/runner.py").read_text(encoding="utf-8")
        m = re.search(r'stats = \{("ep_len"[^}]*)\}', runner_src)
        self.assertIsNotNone(m, "runner learn stats dict not found")
        runner_keys = set(re.findall(r'"([^"]+)"\s*:', m.group(1)))
        self.assertEqual(runner_keys, set(stats.keys()))
        # one normal transition + one done transition exercise every accessed key
        stats["jl_soft"].append(torch.tensor(0.1))
        stats["ep_len"].append(torch.tensor(12.0))
        stats["term"].append(torch.tensor(1.0))
        stats["done"].append(torch.tensor(1.0))
        stats2 = SM._new_collect_stats()
        self.assertEqual({k: len(v) for k, v in stats2.items()}, {k: 0 for k in stats})
        stats2["jl_soft"].append(torch.tensor(0.2))
        self.assertEqual(len(stats["jl_soft"]), 1, "fresh stats dict must not share lists")

    def test_hash_module_separates_param_digest_from_state_keys(self):
        mod = nn.Sequential(nn.Linear(3, 4), nn.ELU(), nn.Linear(4, 2))
        h = SM.hash_module(mod)
        self.assertEqual(set(h.keys()), {"state", "params_sha256", "param_count"})
        self.assertEqual(set(h["state"].keys()), {"0.weight", "0.bias", "2.weight", "2.bias"})
        self.assertNotIn("__params__", h["state"])
        self.assertEqual(len(h["params_sha256"]), 64)
        self.assertEqual(h["param_count"], sum(p.numel() for p in mod.parameters()))
        with torch.no_grad():
            mod[0].weight.add_(0.25)
        h2 = SM.hash_module(mod)
        self.assertNotEqual(h2["params_sha256"], h["params_sha256"])
        self.assertNotEqual(h2["state"]["0.weight"], h["state"]["0.weight"])
        # height_head-shaped 4-key state dict never mixes with a 5th params key
        head = nn.Sequential(nn.Linear(64, 128), nn.ELU(), nn.Linear(128, 63))
        hh = SM.hash_module(head)
        self.assertEqual(set(hh["state"].keys()), set(SM.AUX_HEAD_KEYS))
        self.assertEqual(hh["param_count"], SM.AUX_HEAD_PARAM_COUNT)

    def test_hash_rng_state_full_numpy_tuple(self):
        np.random.seed(1234)
        h1 = SM.hash_rng_state()
        for k in ("numpy_full", "numpy_pos", "numpy_has_gauss", "numpy_cached_gaussian", "torch_cpu", "python_random", "torch_cuda_all"):
            self.assertIn(k, h1)
        st = np.random.get_state()
        self.assertEqual(h1["numpy_pos"], int(st[2]))
        self.assertEqual(h1["numpy_has_gauss"], int(st[3]))
        # identical state hashes identically
        h_same = SM.hash_rng_state()
        self.assertEqual(h_same["numpy_full"], h1["numpy_full"])
        # changing only position (same key array) changes the full tuple hash
        np.random.set_state((st[0], st[1], (int(st[2]) + 1) % 624, st[3], st[4]))
        h_pos = SM.hash_rng_state()
        self.assertNotEqual(h_pos["numpy_full"], h1["numpy_full"])
        # changing only cached gaussian / has_gauss changes the full tuple hash
        np.random.set_state((st[0], st[1], st[2], 1, 0.123456))
        h_gauss = SM.hash_rng_state()
        self.assertNotEqual(h_gauss["numpy_full"], h1["numpy_full"])
        np.random.rand()
        h3 = SM.hash_rng_state()
        self.assertNotEqual(h3["numpy_full"], h_gauss["numpy_full"])

    def test_gather_done_samples_2d_mask_correct_env_and_row(self):
        rows_phys = torch.tensor([3, 1, 0], dtype=torch.long)  # logical ages 0,1,2 -> physical rows
        N, D = 3, 4
        data_s1 = torch.zeros(4, N, D)
        for phys in range(4):
            for env in range(N):
                data_s1[phys, env, 0] = phys * 100 + env
        done_mask = torch.zeros(3, N, dtype=torch.bool)
        done_mask[0, 2] = True   # logical row 0 -> phys 3, env 2
        done_mask[2, 0] = True   # logical row 2 -> phys 0, env 0
        states, t_idx, e_idx = SM._gather_done_samples(data_s1, rows_phys, done_mask)
        self.assertEqual(tuple(states.shape), (2, D))
        self.assertEqual(t_idx.tolist(), [0, 2])
        self.assertEqual(e_idx.tolist(), [2, 0])
        self.assertEqual(states[:, 0].tolist(), [3 * 100 + 2, 0 * 100 + 0])
        # empty mask returns [0, D]
        empty, ti, ei = SM._gather_done_samples(data_s1, rows_phys, torch.zeros_like(done_mask))
        self.assertEqual(tuple(empty.shape), (0, D))
        self.assertEqual(ti.numel(), 0)

    def test_edge_flags_y_major_single_step(self):
        # horizontal step across rows 2/3 (y-major [1,7,9]): exactly rows 2 and 3 (9 cols each) are edge
        grid = torch.zeros(1, 7, 9)
        grid[:, 3:, :] = 1.0
        edge = SM._edge_flags_y_major(grid)
        self.assertEqual(tuple(edge.shape), (1, 7, 9))
        self.assertEqual(int(edge.sum()), 18)
        nz_rows = sorted(set(edge[0].nonzero()[:, 0].tolist()))
        self.assertEqual(nz_rows, [2, 3])
        # vertical step across cols 6/7: exactly cols 6 and 7 (7 rows each) are edge
        grid_v = torch.zeros(1, 7, 9)
        grid_v[:, :, 7:] = 2.0
        edge_v = SM._edge_flags_y_major(grid_v)
        self.assertEqual(int(edge_v.sum()), 14)
        nz_cols = sorted(set(edge_v[0].nonzero()[:, 1].tolist()))
        self.assertEqual(nz_cols, [6, 7])
        # single cell impulse -> itself + 4 neighbours
        imp = torch.zeros(1, 7, 9)
        imp[0, 3, 4] = 0.2
        self.assertEqual(int(SM._edge_flags_y_major(imp).sum()), 5)
        # below threshold (0.049 m) is flat
        small = torch.zeros(1, 7, 9)
        small[:, 3, :] = 0.049
        self.assertEqual(int(SM._edge_flags_y_major(small).sum()), 0)
        # source must use [B,7,9] not [B,9,7] and the helper
        src = Path(SM.__file__).read_text(encoding="utf-8")
        self.assertIn("view(-1, 7, 9)", src)
        self.assertNotIn("view(-1, 9, 7)", src)
        self.assertIn("_edge_flags_y_major(tg)", src)

    def test_all_input_copy_exact_false_detection(self):
        self.assertFalse(SM._all_input_copy_exact({"input_copy_exact": {"a": False, "b": True}}))
        self.assertTrue(SM._all_input_copy_exact({"input_copy_exact": {"a": True, "b": True}}))
        self.assertFalse(SM._all_input_copy_exact({"input_copy_exact": {}}))
        self.assertFalse(SM._all_input_copy_exact({}))
        # demonstrates the old buggy truthiness of a non-empty dict_values view holding False
        self.assertTrue(bool({"a": False, "b": True}.values()))
        src = Path(SM.__file__).read_text(encoding="utf-8")
        self.assertNotIn('input_copy_exact"].values()', src)
        self.assertIn("_all_input_copy_exact", src)

    def test_budget_projection_steady_state_36s_startup_sanity(self):
        legacy_iter = 36.0 / 15.0 - sum(SM.HIST_TRAIN_SEGS_S.values()) / 4000.0
        proj = SM._budget_projection(36.0, legacy_iter, 5.0, scan_included_in_step=True)
        base_h = proj["stage3_1_projected_total_gpu_h"]
        self.assertGreater(base_h, 5.4)
        self.assertLess(base_h, 6.2)  # ~6.0 h before contingency, NOT the old 9.155 h startup-inflated value
        self.assertNotAlmostEqual(base_h, 9.155, places=2)
        self.assertLess(base_h, 9.0)
        self.assertGreater(proj["stage3_1_projected_total_incl_contingency_gpu_h"], base_h)
        self.assertLess(proj["stage3_1_projected_total_incl_contingency_gpu_h"], 9.0)
        self.assertFalse(proj["planning_line_check"]["stage3_1_planning_line_exceeded"])
        self.assertAlmostEqual(proj["incremental_train_s"], 0.0, places=6)
        self.assertAlmostEqual(proj["legacy_incremental_iter_s_ignored"], legacy_iter, places=6)
        # incremental steady WM step cost applied ONLY as 10 steps x 8000 iters
        proj2 = SM._budget_projection(36.0, 0.0, None, incremental_wm_step_s=0.01, fixed_startup_refill_s=120.0,
                                      measured_smoke_and_controls_s=50.0)
        self.assertAlmostEqual(proj2["incremental_10step_per_iter_s"], 0.1, places=9)
        self.assertAlmostEqual(proj2["incremental_train_s"], 800.0, places=6)
        self.assertAlmostEqual(proj2["fixed_startup_refill_s"], 120.0, places=6)
        self.assertAlmostEqual(proj2["measured_smoke_and_controls_s_once"], 50.0, places=6)
        exp_train = sum(SM.HIST_TRAIN_SEGS_S.values()) + 800.0
        self.assertAlmostEqual(proj2["projected_training_s"], exp_train, places=6)
        # overrun check triggers promptly on huge incremental step cost
        proj3 = SM._budget_projection(36.0, 0.0, None, incremental_wm_step_s=0.5)
        self.assertTrue(proj3["planning_line_check"]["stage3_1_planning_line_exceeded"])

    def _valid_diag_fixture(self) -> dict:
        return {
            "grads": {
                "encoder_grad_norm_recon": 0.12, "encoder_grad_norm_aux": 0.07,
                "encoder_grad_cosine": 0.31, "total_wm_pre_clip_grad_norm": 0.44,
            },
            "losses": {
                "recon_l1": 0.21, "aux_height_loss": 0.09, "wm_dynamics_loss": 0.33, "latent_loss": 0.14,
            },
            "latent_rollout_horizon_err": [0.5 + 0.05 * i for i in range(8)],
            "latent_rollout_horizon_err_by_k": {f"k={i+1}": 0.5 + 0.05 * i for i in range(8)},
            "z_dispersion": 0.27,
            "scan_mae": {
                "pred_flat_mae": 0.04, "pred_edge_mae": None, "const0_flat_mae": 0.09, "const0_edge_mae": None,
                "flat_cell_count": 126, "edge_cell_count": 0, "flat_empty": False, "edge_empty": True,
            },
        }

    def test_diag_schema_validation_and_source_markers(self):
        self.assertEqual(SM.DIAG_GRAD_KEYS, ("encoder_grad_norm_recon", "encoder_grad_norm_aux", "encoder_grad_cosine", "total_wm_pre_clip_grad_norm"))
        self.assertEqual(SM.DIAG_LOSS_KEYS, ("recon_l1", "aux_height_loss", "wm_dynamics_loss", "latent_loss"))
        self.assertEqual(
            SM.SCAN_MAE_KEYS,
            ("pred_flat_mae", "pred_edge_mae", "const0_flat_mae", "const0_edge_mae",
             "flat_cell_count", "edge_cell_count", "flat_empty", "edge_empty"),
        )
        valid = self._valid_diag_fixture()
        self.assertEqual(SM._validate_diag_payload(valid), [])
        # both strata non-empty with finite MAEs also valid
        v2 = copy.deepcopy(valid)
        v2["scan_mae"].update({"pred_edge_mae": 0.12, "const0_edge_mae": 0.2, "edge_cell_count": 9, "edge_empty": False})
        self.assertEqual(SM._validate_diag_payload(v2), [])
        # empty stratum must have explicit null MAEs (not numeric)
        bad = copy.deepcopy(valid)
        bad["scan_mae"]["pred_edge_mae"] = 0.0
        self.assertTrue(SM._validate_diag_payload(bad))
        bad = copy.deepcopy(valid)
        bad["scan_mae"]["flat_empty"] = True
        self.assertTrue(SM._validate_diag_payload(bad))
        bad = copy.deepcopy(valid)
        bad["grads"].pop("encoder_grad_norm_aux")
        self.assertTrue(SM._validate_diag_payload(bad))
        bad = copy.deepcopy(valid)
        bad["latent_rollout_horizon_err"] = bad["latent_rollout_horizon_err"][:7]
        self.assertTrue(SM._validate_diag_payload(bad))
        bad = copy.deepcopy(valid)
        bad["losses"]["wm_dynamics_loss"] = float("nan")
        self.assertTrue(SM._validate_diag_payload(bad))
        bad = copy.deepcopy(valid)
        bad["z_dispersion"] = "bad"
        self.assertTrue(SM._validate_diag_payload(bad))
        src = Path(SM.__file__).read_text(encoding="utf-8")
        start = src.index("def child_diag(args)")
        end = src.index("def _child_env(", start)
        diag_src = src[start:end]
        self.assertIn("update_z_stats", diag_src)
        self.assertIn("_validate_diag_payload(out)", diag_src)
        self.assertIn("view(-1, 7, 9)", diag_src)
        self.assertIn("encoder_grad_norm_recon", diag_src)
        self.assertIn("aux_height_loss", diag_src)
        self.assertIn("latent_rollout_horizon_err_by_k", diag_src)
        self.assertIn("pred_flat_mae", diag_src)
        self.assertIn('"const0_edge_mae": _stratum_mean(zero_err, edge)', diag_src)

    def test_snapshot_restore_inplace_preserves_pointer_and_exact_step_check(self):
        lin = nn.Linear(2, 2)
        norm = nn.BatchNorm1d(2)
        opt = types.SimpleNamespace(
            adam=types.SimpleNamespace(
                param_groups=[{"params": list(lin.parameters())}],
                state={p: {"step": torch.tensor(3.0), "exp_avg": torch.zeros_like(p)} for p in lin.parameters()},
            ),
            muon=None,
        )
        runner = types.SimpleNamespace(wm_modules=[lin], pol_norm=norm, opt_wm=opt)
        snap = SM._snapshot_runner_state(runner)
        self.assertTrue(any(":step" in k for k in snap))
        with torch.no_grad():
            lin.weight.add_(1.5)
            lin.bias.sub_(0.25)
            for st in opt.adam.state.values():
                st["step"].add_(1.0)
                st["exp_avg"].add_(2.0)
        ptrs_before = {k: int(v.data_ptr()) for k, v in SM._iter_state_refs(runner).items()}
        info = SM._apply_snapshot_inplace(runner, snap)
        self.assertTrue(info["ptrs_preserved"])
        self.assertTrue(info["all_restored_exact"])
        ptrs_after = {k: int(v.data_ptr()) for k, v in SM._iter_state_refs(runner).items()}
        self.assertEqual(ptrs_after, ptrs_before)
        for k, v in snap.items():
            self.assertTrue(torch.equal(SM._iter_state_refs(runner)[k].detach(), v))
        # exact int counter check catches step mismatch; float tolerance would ignore it
        a = {"x": torch.ones(2), "opt:step": torch.tensor(5.0)}
        b = {"x": torch.ones(2) + 1e-6, "opt:step": torch.tensor(5.0)}
        c = {"x": torch.ones(2), "opt:step": torch.tensor(5.0 + 1e-4)}
        self.assertFalse(SM._compare_state(a, c, atol=1e-5, rtol=1e-4)["ok"])
        self.assertIn("opt:step", SM._compare_state(a, c, atol=1e-5, rtol=1e-4)["exact_int_failures"])
        self.assertFalse(SM._compare_state(a, c, atol=1e-5, rtol=1e-4)["ok"])
        out_g = {"loss": torch.tensor(1.0), "aux_height": torch.tensor(2.0)}
        out_e = {"loss": torch.tensor(1.0), "aux_height": torch.tensor(2.0)}
        self.assertTrue(SM._compare_outputs(out_g, out_e, atol=1e-5, rtol=1e-4)["ok"])
        out_e2 = {"loss": torch.tensor(1.0)}
        self.assertFalse(SM._compare_outputs(out_g, out_e2, atol=1e-5, rtol=1e-4)["ok"])


class TestP1FormalGuardsAndProvenance(unittest.TestCase):
    def _init_git_repo(self, path: Path, files: dict[str, str]) -> str:
        path.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "-C", str(path), "init", "-q"])
        for rel, content in files.items():
            p = path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        subprocess.check_call(["git", "-C", str(path), "add", "-A"])
        subprocess.check_call([
            "git", "-C", str(path), "-c", "user.name=Unit Test", "-c", "user.email=unit@test.local",
            "commit", "-q", "-m", "init",
        ])
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

    def test_check_pinned_repos_clean_actual_repo_and_temp_repos(self):
        # actual repository state (InstinctMJ exact base + exactly config.py & runner.py modified; mjlab clean)
        self.assertEqual(TR.check_pinned_repos_clean(), [])
        self.assertEqual(EV.check_pinned_repos_clean(), [])
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            allowed = {"src/instinct_mj/rl/acp/config.py": "cfg\n", "src/instinct_mj/rl/acp/runner.py": "run\n"}
            i_repo = tmp / "InstinctMJ"
            m_repo = tmp / "mjlab"
            i_head = self._init_git_repo(i_repo, dict(allowed, **{"src/other.py": "other\n"}))
            m_head = self._init_git_repo(m_repo, {"mjlab_file.py": "keep\n"})
            # modify both approved files (porcelain lines begin with leading space " M ...")
            for rel in allowed:
                with open(i_repo / rel, "a", encoding="utf-8") as f:
                    f.write("# phase3b ir\n")
            porcelain = subprocess.check_output(["git", "-C", str(i_repo), "status", "--porcelain"], text=True)
            self.assertIn(" M src/instinct_mj/rl/acp/config.py", porcelain)
            import hashlib as _hl
            temp_allow = {
                rel: _hl.sha256((i_repo / rel).read_bytes()).hexdigest() for rel in allowed
            }
            with mock.patch.object(TR, "INSTINCTMJ_COMMIT", i_head), mock.patch.object(TR, "MJLAB_COMMIT", m_head), \
                 mock.patch.object(EV, "INSTINCTMJ_COMMIT", i_head), mock.patch.object(EV, "MJLAB_COMMIT", m_head), \
                 mock.patch.object(TR, "ALLOWED_DIRTY_SHA256", temp_allow), \
                 mock.patch.object(EV, "INSTINCTMJ_ALLOWED_DIRTY_SHA256", temp_allow):
                self.assertEqual(TR.check_pinned_repos_clean(i_repo, m_repo), [])
                self.assertEqual(EV.check_pinned_repos_clean(i_repo, m_repo), [])
                # R2 P1 #9: modifying bytes of an allowed path (unchanged porcelain path) is REJECTED
                with open(i_repo / "src/instinct_mj/rl/acp/config.py", "a", encoding="utf-8") as f:
                    f.write("# byte change with unchanged porcelain path\n")
                porcelain_same = subprocess.check_output(["git", "-C", str(i_repo), "status", "--porcelain"], text=True)
                self.assertEqual(porcelain, porcelain_same)
                errs_bytes = TR.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("SHA-256" in e and "config.py" in e for e in errs_bytes), errs_bytes)
                errs_bytes_ev = EV.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("SHA-256" in e and "config.py" in e for e in errs_bytes_ev), errs_bytes_ev)
                # restore original modified content for the remaining checks
                with open(i_repo / "src/instinct_mj/rl/acp/config.py", "w", encoding="utf-8") as f:
                    f.write("cfg\n# phase3b ir\n")
                self.assertEqual(TR.check_pinned_repos_clean(i_repo, m_repo), [])
                # extra untracked file rejected
                (i_repo / "extra_untracked.txt").write_text("x", encoding="utf-8")
                errs = TR.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("outside the allowed I-R files" in e and "extra_untracked.txt" in e for e in errs), errs)
                errs_ev = EV.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("extra_untracked.txt" in e for e in errs_ev), errs_ev)
                (i_repo / "extra_untracked.txt").unlink()
                # missing approved modification rejected
                orig_runner = (i_repo / "src/instinct_mj/rl/acp/runner.py").read_text(encoding="utf-8")
                (i_repo / "src/instinct_mj/rl/acp/runner.py").write_text("run\n", encoding="utf-8")
                errs_missing = TR.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("missing the approved I-R modifications" in e for e in errs_missing), errs_missing)
                (i_repo / "src/instinct_mj/rl/acp/runner.py").write_text(orig_runner, encoding="utf-8")
                # wrong InstinctMJ HEAD rejected even with the right dirty set
                subprocess.check_call(["git", "-C", str(i_repo), "add", "-A"])
                subprocess.check_call([
                    "git", "-C", str(i_repo), "-c", "user.name=Unit Test", "-c", "user.email=unit@test.local",
                    "commit", "-q", "-m", "wrong head",
                ])
                errs_head = TR.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("HEAD" in e and "pinned" in e for e in errs_head), errs_head)
                # wrong / dirty mjlab rejected
                errs_mj = EV.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("HEAD" in e for e in errs_mj), errs_mj)
                (m_repo / "dirty.txt").write_text("d", encoding="utf-8")
                with mock.patch.object(EV, "INSTINCTMJ_COMMIT", i_head), \
                     mock.patch.object(EV, "INSTINCTMJ_ALLOWED_DIRTY_SHA256", temp_allow):
                    errs_dirty = EV.check_pinned_repos_clean(i_repo, m_repo)
                self.assertTrue(any("mjlab not clean" in e for e in errs_dirty), errs_dirty)

    def test_formal_override_rejection_and_smoke_allowance(self):
        ap = TR.build_parser()
        for argv in (
            ["--arm", "arm_dp42_d", "--wm-only-iters", "5"],
            ["--arm", "arm_dp42_d", "--experiment-dir", "/tmp/other"],
            ["--arm", "arm_dp42_d", "--num-envs", "512"],
            ["--arm", "arm_dp42_d", "--wm-batch", "512"],
            ["--arm", "arm_dp42_d", "--wm-batches", "5"],
            ["--arm", "arm_dp42_d", "--pi-batch", "512"],
            ["--arm", "arm_dp42_d", "--save-interval", "10"],
            ["--arm", "arm_dp42_d", "--log-interval", "1"],
        ):
            with self.assertRaises(ValueError, msg=f"formal override accepted: {argv}"):
                TR.build_spec(ap.parse_args(argv))
        # smoke mode keeps explicit test overrides allowed
        s_smoke = TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d", "--mode", "smoke", "--wm-only-iters", "5",
                                               "--experiment-dir", str(TEST_TMP / "smoke_exp")]))
        self.assertEqual(s_smoke["wm_only_iters"], 5)
        # seg2 spec (path isolation only in build_spec; provenance is enforced in check_preconditions)
        s2 = TR.build_spec(ap.parse_args(["--arm", "arm_dp43_d", "--resume-checkpoint",
                                          str(ROOT / "experiments/phase3b/arm_dp43_d/model_2000.pt")]))
        self.assertEqual(s2["max_iters"], 4000)
        self.assertEqual(s2["resume_checkpoint"]["iter"], 2000)

    def test_seg1_completion_provenance_hash_and_symlink_escape(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            arm_root = tmp / "experiments/phase3b/arm_dp42_d"
            arm_root.mkdir(parents=True)
            model = arm_root / "model_2000.pt"
            side = arm_root / "acp_state_2000.pt"
            torch.save({"iter": 2000}, model)
            side.write_bytes(b"sidecar-payload")
            import hashlib
            m_sha = hashlib.sha256(model.read_bytes()).hexdigest()
            s_sha = hashlib.sha256(side.read_bytes()).hexdigest()
            rec = {
                "schema_version": "phase3b_seg1_complete_v1",
                "arm": "arm_dp42_d", "seed": 42, "aux_height_weight": 1.0, "rwis_alpha": 0.5,
                "status": "completed", "exitcode": 0, "validation_ok": True,
                "checkpoint_iter": 2000, "max_iters": 2000,
                "model_path": str(model.resolve()), "sidecar_path": str(side.resolve()),
                "model_sha256": m_sha, "sidecar_sha256": s_sha,
            }
            (arm_root / "seg1_complete.json").write_text(json.dumps(rec), encoding="utf-8")
            with mock.patch.object(TR, "ROOT", tmp):
                res = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertTrue(res["ok"], res["errors"])
                # hash mismatch on sidecar rejected
                side.write_bytes(b"tampered")
                res_bad = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertFalse(res_bad["ok"])
                self.assertTrue(any("sidecar SHA-256" in e for e in res_bad["errors"]), res_bad["errors"])
                side.write_bytes(b"sidecar-payload")
                # symlink escape of model rejected
                outside = tmp / "outside_model.pt"
                torch.save({"iter": 2000}, outside)
                model.unlink()
                os.symlink(str(outside), str(model))
                res_sym = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertFalse(res_sym["ok"])
                self.assertTrue(any("symlink" in e or "escapes" in e for e in res_sym["errors"]), res_sym["errors"])
                model.unlink()
                torch.save({"iter": 2000}, model)
                # symlink escape of sidecar rejected
                side.unlink()
                outside_s = tmp / "outside_sidecar.pt"
                outside_s.write_bytes(b"sidecar-payload")
                os.symlink(str(outside_s), str(side))
                res_sym_s = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertFalse(res_sym_s["ok"])
                self.assertTrue(any("symlink" in e or "escapes" in e for e in res_sym_s["errors"]), res_sym_s["errors"])
                side.unlink()
                side.write_bytes(b"sidecar-payload")
                # wrong recorded arm rejected
                bad_arm = dict(rec, arm="arm_dp43_d")
                (arm_root / "seg1_complete.json").write_text(json.dumps(bad_arm), encoding="utf-8")
                res_arm = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertFalse(res_arm["ok"])
                # missing seg1 record rejected
                (arm_root / "seg1_complete.json").unlink()
                res_missing = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertFalse(res_missing["ok"])
                self.assertTrue(any("segment-one record" in e for e in res_missing["errors"]), res_missing["errors"])
                # wrong model iteration rejected
                (arm_root / "seg1_complete.json").write_text(json.dumps(rec), encoding="utf-8")
                torch.save({"iter": 1999}, model)
                res_iter = TR.verify_seg2_resume_provenance("arm_dp42_d", model)
                self.assertFalse(res_iter["ok"])
                self.assertTrue(any("model checkpoint iter" in e for e in res_iter["errors"]), res_iter["errors"])

    def test_observed_seed_guard_strict_five_stages(self):
        keys = EV.OBSERVED_SEED_STAGES
        self.assertEqual(len(keys), 5)
        good = {
            "cfg_seed_assigned": 42, "cfg_seed_after_init": 42,
            "runner_cfg_seed_assigned": 42, "runner_cfg_seed_after_init": 42,
            "runner_cfg_seed_at_setup_training": 42,
        }
        EV.assert_observed_seed_matches(good, 42, stage="ok")
        with self.assertRaises(RuntimeError):
            EV.assert_observed_seed_matches({}, 42, stage="empty")
        with self.assertRaises(RuntimeError):
            EV.assert_observed_seed_matches([], 42, stage="badtype")  # type: ignore[arg-type]
        for k in keys:
            missing = dict(good)
            missing.pop(k)
            with self.assertRaises(RuntimeError, msg=f"missing stage {k} accepted at final gate"):
                EV.assert_observed_seed_matches(missing, 42, stage="post_tracker_return")
            bad = dict(good)
            bad[k] = 43
            with self.assertRaises(RuntimeError, msg=f"wrong seed stage {k} accepted"):
                EV.assert_observed_seed_matches(bad, 42, stage="post_tracker_return")
        bad_bool = dict(good, **{"cfg_seed_assigned": True})
        with self.assertRaises(RuntimeError):
            EV.assert_observed_seed_matches(bad_bool, 42, stage="bool")
        # intermediate construction sites may pass require_all=False with the stages recorded so far
        EV.assert_observed_seed_matches({"cfg_seed_assigned": 42, "cfg_seed_after_init": 42}, 42,
                                        stage="env_post_init", require_all=False,
                                        required_keys=("cfg_seed_assigned", "cfg_seed_after_init"))

    def test_xi_restore_exception_propagates_and_positive_restore(self):
        class DummyBase:
            @staticmethod
            def _sidecar(path):
                return str(Path(path).with_suffix(".side.pt"))

            def __init__(self, env=None, train_cfg=None, *a, **kw):
                self.cfg = dict(train_cfg or {})
                self.mdp = types.SimpleNamespace(xi_mean=None, xi_scale=None)
                self.device = "cpu"

            def setup_training(self, *a, **kw):
                return None

            def _load_sidecar(self, path):
                return "orig"

        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            model = tmp / "model_1.pt"
            torch.save({"iter": 1}, model)
            side = Path(DummyBase._sidecar(str(model)))
            # negative: missing xi sidecar must raise (never silently swallowed)
            obs_bad: dict = {}
            shim_bad = EV.make_phase3b_runner_cls(DummyBase, eval_seed=43, needs_xi_restore=True, observed=obs_bad)
            obj_bad = shim_bad(None, {"seed": 42})
            with self.assertRaises(RuntimeError) as ctx:
                obj_bad._load_sidecar(str(model))
            self.assertIn("xi restore failed", str(ctx.exception))
            self.assertIn("xi_restore_error", obs_bad)
            self.assertNotIn("xi_restored_from_sidecar", obs_bad)
            # sidecar missing xi_mean/xi_scale also raises
            torch.save({"xi_mean": torch.ones(3)}, side)
            obj_bad2 = shim_bad(None, {"seed": 42})
            with self.assertRaises(RuntimeError):
                obj_bad2._load_sidecar(str(model))
            # positive: xi restored and original _load_sidecar result returned
            torch.save({"xi_mean": torch.ones(3), "xi_scale": torch.full((3,), 2.0)}, side)
            obs_ok: dict = {}
            shim_ok = EV.make_phase3b_runner_cls(DummyBase, eval_seed=43, needs_xi_restore=True, observed=obs_ok)
            obj_ok = shim_ok(None, {"seed": 42})
            ret = obj_ok._load_sidecar(str(model))
            self.assertEqual(ret, "orig")
            self.assertEqual(obs_ok.get("xi_restored_from_sidecar"), True)
            self.assertTrue(torch.equal(obj_ok.mdp.xi_mean, torch.ones(3)))
            self.assertTrue(torch.equal(obj_ok.mdp.xi_scale, torch.full((3,), 2.0)))

    def test_canonical_eval_out_dir_and_meta_pair_and_lock_registration(self):
        canonical = EV.canonical_eval_out_dir("arm_dp42_d", "robust", 42, 4000)
        self.assertEqual(canonical, (ROOT / "artifacts/phase3b/T3_eval/arm_dp42_d/robust_es42").resolve())
        mid = EV.canonical_eval_out_dir("arm_dp42_d", "robust", 42, 2000)
        self.assertEqual(mid, (ROOT / "artifacts/phase3b/T3_eval/arm_dp42_d/eval_2000").resolve())
        ok, err, expected = EV.validate_canonical_eval_out_dir(canonical, "arm_dp42_d", "robust", 42, 4000)
        self.assertTrue(ok, err)
        self.assertEqual(expected, canonical)
        ok_bad, err_bad, _ = EV.validate_canonical_eval_out_dir(
            ROOT / "artifacts/phase3b/T3_eval/arm_dp42_d/random_subdir", "arm_dp42_d", "robust", 42, 4000
        )
        self.assertFalse(ok_bad)
        self.assertIn("must equal canonical", err_bad)
        ok_smoke, _, _ = EV.validate_canonical_eval_out_dir(
            ROOT / "artifacts/phase3b/T1_smoke/run_x", "arm_dp42_d", "robust", 42, 4000, smoke=True
        )
        self.assertTrue(ok_smoke)
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            meta = {
                "schema_version": "phase3b_eval_run_meta_v1",
                "arm": "arm_dp42_d", "arm_id": "arm_dp42_d", "train_seed": 42,
                "checkpoint_iter": 4000, "eval_variant": "robust", "eval_seed": 42,
                "model_sha256": "a" * 64, "sidecar_sha256": "b" * 64,
                "checkpoint_sha256": "a" * 64, "acp_state_sha256": "b" * 64,
                "use_metadata_cache": False, "aux_height_weight": 1.0,
                "height_head_restored": True, "opt_wm_adam_count": 32, "height_head_forward_calls": 0,
                "observed_seed": {k: 42 for k in EV.OBSERVED_SEED_STAGES},
                "status": "completed",
            }
            EV._write_eval_meta_pair(tmp / "evaldir", meta, stop_at=tmp)
            rm = json.loads((tmp / "evaldir/run_meta.json").read_text())
            em = json.loads((tmp / "evaldir/eval_meta.json").read_text())
            self.assertEqual(rm, em)
            for k in ("model_sha256", "sidecar_sha256", "arm", "train_seed", "checkpoint_iter",
                      "use_metadata_cache", "aux_height_weight", "height_head_restored",
                      "opt_wm_adam_count", "height_head_forward_calls"):
                self.assertIn(k, em)
            # frozen lock registration helper (create -> idempotent -> conflict refused)
            lock = tmp / "T2_train" / "frozen_checkpoints_p3b.json"
            model = tmp / "model_2000.pt"
            side = tmp / "acp_state_2000.pt"
            torch.save({"iter": 2000}, model)
            side.write_bytes(b"side")
            r1 = BL.register_frozen_checkpoint(lock, arm="arm_dp42_d", train_seed=42, aux_height_weight=1.0,
                                               model_path=model, sidecar_path=side)
            self.assertTrue(r1["ok"])
            self.assertFalse(r1["unchanged"])
            doc = json.loads(lock.read_text())
            self.assertEqual(doc["schema_version"], "phase3b_frozen_checkpoints_v1")
            ent = doc["arms"]["arm_dp42_d"]["checkpoints"]["model_2000.pt"]
            self.assertEqual(ent["model_sha256"], BL.sha256_file(model))
            self.assertEqual(ent["sidecar_sha256"], BL.sha256_file(side))
            r2 = BL.register_frozen_checkpoint(lock, arm="arm_dp42_d", train_seed=42, aux_height_weight=1.0,
                                               model_path=model, sidecar_path=side)
            self.assertTrue(r2["ok"] and r2["unchanged"])
            side.write_bytes(b"different")
            with self.assertRaises(RuntimeError):
                BL.register_frozen_checkpoint(lock, arm="arm_dp42_d", train_seed=42, aux_height_weight=1.0,
                                              model_path=model, sidecar_path=side)


    def test_train_completion_evidence_requires_checkpoint_and_clean_summary(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            exp = tmp / "exp"
            passive = tmp / "passive"
            run_dir = exp / "logs/instinct_rl/g1AcpDepthTrackV1/run1"
            run_dir.mkdir(parents=True)
            passive.mkdir()
            hh = {
                "0.weight": torch.zeros(128, 64), "0.bias": torch.zeros(128),
                "2.weight": torch.zeros(63, 128), "2.bias": torch.zeros(63),
            }
            torch.save({"iter": 1}, run_dir / "model_1.pt")
            torch.save({
                "iteration": 1, "wm": {}, "opt_wm": {}, "latent_dec": {}, "height_head": hh,
                "cfg": {"aux_height_weight": 1.0, "seed": 42},
            }, run_dir / "acp_state_1.pt")
            summary = {
                "status": "completed", "error": None, "interrupt": None,
                "counts": {"wm_ok": 10, "wm_full_finite_checks": 10},
                "ac_actor_end_unchanged": {"ok": True, "changed_numel": 0, "delta_max_abs": 0.0, "delta_all_finite": True},
                "hook_profile": "smoke",
            }
            (passive / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            spec = {"max_iters": 1, "aux_height_weight": 1.0, "seed": 42}
            ev = TR.verify_completion_evidence(spec, rc=0, sigkill_sent=False, t_start=time.time() - 0.5,
                                               exp_dir=exp, passive_dir=passive)
            self.assertTrue(ev["ok"], ev["errors"])
            # interrupted summary rejected
            (passive / "summary.json").write_text(json.dumps(dict(summary, interrupt={"saved": True})), encoding="utf-8")
            self.assertFalse(TR.verify_completion_evidence(spec, rc=0, sigkill_sent=False, t_start=time.time() - 0.5,
                                                           exp_dir=exp, passive_dir=passive)["ok"])
            # fatal alert rejected
            (passive / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (passive / "ALERT.json").write_text("{}", encoding="utf-8")
            self.assertFalse(TR.verify_completion_evidence(spec, rc=0, sigkill_sent=False, t_start=time.time() - 0.5,
                                                           exp_dir=exp, passive_dir=passive)["ok"])
            (passive / "ALERT.json").unlink()
            # actor-change summary rejected
            bad_acc = dict(summary, ac_actor_end_unchanged={"ok": False, "changed_numel": 1, "delta_max_abs": 0.1, "delta_all_finite": True})
            (passive / "summary.json").write_text(json.dumps(bad_acc), encoding="utf-8")
            self.assertFalse(TR.verify_completion_evidence(spec, rc=0, sigkill_sent=False, t_start=time.time() - 0.5,
                                                           exp_dir=exp, passive_dir=passive)["ok"])
            (passive / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            # missing expected max_iters checkpoint rejected
            self.assertFalse(TR.verify_completion_evidence(dict(spec, max_iters=2), rc=0, sigkill_sent=False,
                                                           t_start=time.time() - 0.5, exp_dir=exp, passive_dir=passive)["ok"])
            # non-zero rc rejected
            self.assertFalse(TR.verify_completion_evidence(spec, rc=1, sigkill_sent=False, t_start=time.time() - 0.5,
                                                           exp_dir=exp, passive_dir=passive)["ok"])


class TestP2RunnerSidecarFix(unittest.TestCase):
    def test_height_sidecar_reload_with_positive_aux_weight_succeeds(self):
        import test_phase3b_ir_cpu_suite as SUITE
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            r_h, _ = SUITE.build_cpu_runner(depth=False, seed=42, drop_aux_key=True)
            r_h.it = 1
            r_h.sim_steps = 128
            r_h.wall_offset = 1.0
            ck = tmp / "model_1.pt"
            r_h.save(str(ck))
            side = Path(r_h._sidecar(str(ck)))
            sc = torch.load(side, weights_only=False)
            sc["cfg"].pop("aux_height_weight", None)
            self.assertNotIn("height_head", sc)
            torch.save(sc, side)
            r2, _ = SUITE.build_cpu_runner(depth=False, seed=42, aux_weight=1.0, setup=False)
            self.assertIsNone(r2.height_head)
            r2.load(str(ck))
            with SUITE.patch_runner_module(RM):
                r2.setup_training()  # D #13: must NOT raise despite missing saved key vs positive active scalar
            self.assertIsNone(r2.height_head)
            self.assertEqual(r2.it, 1)
            self.assertEqual(r2.sim_steps, 128)
            SUITE.assert_state_dicts_equal(self, r_h.wm.state_dict(), r2.wm.state_dict(), "height reload wm")
            # unexpected height_head on non-depth stays strictly rejected
            bad = tmp / "bad_height.pt"
            shutil.copy2(ck, bad)
            sc2 = torch.load(side, weights_only=False)
            sc2["height_head"] = {
                "0.weight": torch.zeros(128, 64), "0.bias": torch.zeros(128),
                "2.weight": torch.zeros(63, 128), "2.bias": torch.zeros(63),
            }
            torch.save(sc2, Path(r2._sidecar(str(bad))))
            r3, _ = SUITE.build_cpu_runner(depth=False, seed=42, aux_weight=1.0, setup=False)
            r3.load(str(bad))
            with SUITE.patch_runner_module(RM):
                with self.assertRaises(RuntimeError) as ctx:
                    r3.setup_training()
            self.assertIn("height_head", str(ctx.exception))

    def test_missing_latent_dec_leaves_height_head_and_wm_unmutated(self):
        import test_phase3b_ir_cpu_suite as SUITE
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            r1, _ = SUITE.build_cpu_runner(depth=True, seed=42, aux_weight=1.0)
            x = SUITE.make_wm_x(r1, B=2, k=8, seed=11)
            roll, err = SUITE.make_fake_rollout(r1, 2, 8)
            r1._wm_step_body(x, rollout_fn=roll, err_fn=err, graph=False)
            r1.it = 1
            r1.sim_steps = 128
            r1.wall_offset = 1.25
            base = tmp / "model_1.pt"
            r1.save(str(base))
            m_ck = tmp / "mut_model_1.pt"
            s_ck = Path(RM.ACPRunner._sidecar(str(m_ck)))
            shutil.copy2(base, m_ck)
            sc = torch.load(RM.ACPRunner._sidecar(str(base)), weights_only=False)
            sc.pop("latent_dec")
            torch.save(sc, s_ck)
            r2, _ = SUITE.build_cpu_runner(depth=True, seed=42, aux_weight=1.0, setup=True)
            head_before = {k: v.clone() for k, v in r2.height_head.state_dict().items()}
            wm_before = {k: v.clone() for k, v in r2.wm.state_dict().items()}
            r2.load(str(m_ck))
            with self.assertRaises(RuntimeError) as ctx:
                r2._load_sidecar(str(m_ck))
            self.assertIn("latent_dec", str(ctx.exception))
            self.assertTrue(all(torch.equal(head_before[k], v) for k, v in r2.height_head.state_dict().items()),
                            "height_head was mutated before missing-latent_dec error")
            self.assertTrue(all(torch.equal(wm_before[k], v) for k, v in r2.wm.state_dict().items()),
                            "wm was mutated before missing-latent_dec error")
            # strict depth incompatibility checks remain strict (saved 0.0 vs active 1.0)
            bad = tmp / "dep_model_1.pt"
            bad_side = Path(RM.ACPRunner._sidecar(str(bad)))
            shutil.copy2(base, bad)
            sc3 = torch.load(RM.ACPRunner._sidecar(str(base)), weights_only=False)
            sc3["cfg"]["aux_height_weight"] = 0.0
            torch.save(sc3, bad_side)
            r4, _ = SUITE.build_cpu_runner(depth=True, seed=42, aux_weight=1.0, setup=False)
            r4.load(str(bad))
            with SUITE.patch_runner_module(RM):
                with self.assertRaises(RuntimeError) as ctx2:
                    r4.setup_training()
            self.assertIn("aux_height_weight", str(ctx2.exception))


class TestR2RemainingFindings(unittest.TestCase):
    # ---------------- P0 #1: group reaping, owner verification, pending charges, signals ----------------
    def test_reap_process_group_waits_for_surviving_descendant(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            pfile = tmp / "desc.pid"
            leader_code = (
                "import subprocess, sys\n"
                "d = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "open(sys.argv[1], 'w').write(str(d.pid))\n"
                "sys.exit(0)\n"
            )
            proc = subprocess.Popen([sys.executable, "-c", leader_code, str(pfile)], start_new_session=True)
            leader_rc = proc.wait(timeout=5)
            self.assertEqual(leader_rc, 0)
            desc_pid = int(pfile.read_text().strip())
            self.assertTrue(_pid_running(desc_pid), "descendant should still be alive after leader exit")
            rc = BL.reap_process_group(proc, proc.pid, grace_s=1.5)
            self.assertEqual(rc, 0)
            deadline = time.time() + 5.0
            while time.time() < deadline and _pid_running(desc_pid):
                time.sleep(0.05)
            self.assertFalse(_pid_running(desc_pid), "surviving descendant was not reaped from process group")
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass

    def test_append_run_expected_owner_verification(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            BL.reserve_gpu_slot(led, run_id="ownerA", record={"kind": "suite"}, project_state_path=ps,
                                gpu_apps_fn=lambda: [], process_checker=lambda: [], _allow_test_ledger_path=True)
            with self.assertRaises(RuntimeError) as ctx:
                BL.append_run(led, {"run_id": "attemptX", "wall_s": 1.0}, project_state_path=ps,
                              clear_active=False, expected_owner_run_id="ownerB", _allow_test_ledger_path=True)
            self.assertIn("expected owner", str(ctx.exception))
            doc = _load_ledger(led, ps)
            self.assertEqual(doc["active_run"]["run_id"], "ownerA")
            self.assertEqual(len(doc["runs"]), 0)
            # matching owner succeeds
            doc = BL.append_run(led, {"run_id": "attemptY", "wall_s": 1.0}, project_state_path=ps,
                                clear_active=False, expected_owner_run_id="ownerA", _allow_test_ledger_path=True)
            self.assertEqual(doc["active_run"]["run_id"], "ownerA")
            self.assertEqual(len(doc["runs"]), 1)
            self.assertEqual(doc["runs"][0]["run_id"], "attemptY")

    def _formal_spec_for_test(self, tmp: Path, cli: list[str]) -> dict:
        ap = TR.build_parser()
        spec = dict(TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d"])))
        spec.update({
            "mode": "formal",
            "max_iters": 2000,
            "experiment_dir": str(tmp / "exp"),
            "meta_dir": str(tmp / "meta"),
            "passive_dir": str(tmp / "meta" / "passive"),
            "train_log": str(tmp / "exp" / "train.log"),
            "cli": cli,
            "env_overrides": {},
            "resume_checkpoint": None,
            "ledger": str(tmp / "budget_ledger.json"),
        })
        return spec

    def _make_formal_child_fixture(self, tmp: Path, cli_marker: str = "") -> tuple[Path, Path, list[str]]:
        fix = tmp / "fixtures"
        fix.mkdir(parents=True, exist_ok=True)
        f_model, f_side, f_sum = fix / "model_2000.pt", fix / "acp_state_2000.pt", fix / "summary.json"
        torch.save({"iter": 2000}, f_model)
        torch.save({
            "wm": {}, "opt_wm": {}, "latent_dec": {}, "height_head": {},
            "cfg": {"aux_height_weight": 1.0, "seed": 42}, "iteration": 2000,
        }, f_side)
        f_sum.write_text(json.dumps({
            "status": "completed", "error": None, "interrupt": None,
            "counts": {"wm_ok": 2000, "wm_full_finite_checks": 2000},
            "ac_actor_end_unchanged": {"ok": True},
        }), encoding="utf-8")
        exp = tmp / "exp"
        passive = tmp / "meta" / "passive"
        code = (
            "import os, shutil\n"
            f"rd = os.path.join({str(exp)!r}, 'logs', 'instinct_rl', 'g1AcpDepthTrackV1', 'run1')\n"
            "os.makedirs(rd, exist_ok=True)\n"
            f"shutil.copyfile({str(f_model)!r}, os.path.join(rd, 'model_2000.pt'))\n"
            f"shutil.copyfile({str(f_side)!r}, os.path.join(rd, 'acp_state_2000.pt'))\n"
            f"os.makedirs({str(passive)!r}, exist_ok=True)\n"
            f"shutil.copyfile({str(f_sum)!r}, os.path.join({str(passive)!r}, 'summary.json'))\n"
        )
        return exp, passive, [sys.executable, "-c", code + cli_marker]

    def test_train_execute_run_registration_or_append_io_error_fails_closed(self):
        for mode in ("registration_error", "append_error"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
                tmp = Path(td)
                led, ps = _make_ledger_env(tmp)
                _, _, cli = self._make_formal_child_fixture(tmp)
                spec = self._formal_spec_for_test(tmp, cli)
                args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "formal"])
                kwargs = dict(
                    _ledger_path_override=led, _project_state_override=ps, _allow_test_ledger_path=True,
                    _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                )
                if mode == "registration_error":
                    def _reg_fail(*a, **kw):
                        raise OSError("injected frozen lock I/O error")
                    rc = TR.execute_run(args, spec, _register_checkpoint_fn=_reg_fail, **kwargs)
                else:
                    with mock.patch.object(BL, "append_run", side_effect=OSError("injected ledger append I/O error")):
                        rc = TR.execute_run(args, spec, **kwargs)
                self.assertEqual(rc, 1, f"{mode}: accounting failure must return non-zero")
                self.assertFalse((Path(spec["experiment_dir"]) / "seg1_complete.json").exists(),
                                 f"{mode}: seg1_complete.json completion marker must be withheld")
                doc = _load_ledger(led, ps)
                self.assertIsNotNone(doc["active_run"], f"{mode}: active_run ownership must be retained")
                self.assertEqual(doc["active_run"]["status"], "ACCOUNTING_ERROR")
                self.assertTrue(doc["active_run"].get("pending_charge_path"))
                pending = list((Path(spec["meta_dir"])).glob("pending_charge_*.json"))
                self.assertEqual(len(pending), 1, f"{mode}: recoverable pending charge file missing")
                pend_doc = json.loads(pending[0].read_text())
                self.assertEqual(pend_doc["run_rec"]["status"], "accounting_error")
                self.assertFalse(pend_doc["run_rec"]["validation_ok"])
                self.assertTrue(pend_doc["run_rec"]["completion_markers_withheld"])
                run_meta = json.loads((Path(spec["meta_dir"]) / "run_meta.json").read_text())
                self.assertTrue(run_meta["active_run_retained"])
                self.assertFalse(run_meta["validation_ok"])

    def test_train_finalize_helper_pending_charge_cases(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            for case in ("append_io", "register_io"):
                with self.subTest(case=case):
                    sub = tmp / case
                    sub.mkdir()
                    led, ps = _make_ledger_env(sub)
                    run_id = f"r_{case}"
                    BL.reserve_gpu_slot(led, run_id=run_id, record={"kind": "train"}, project_state_path=ps,
                                        gpu_apps_fn=lambda: [], process_checker=lambda: [], _allow_test_ledger_path=True)
                    model = sub / "model_2000.pt"
                    side = sub / "acp_state_2000.pt"
                    torch.save({"iter": 2000}, model)
                    side.write_bytes(b"side")
                    rec = {
                        "run_id": run_id, "status": "completed", "validation_ok": True, "wall_s": 1.0,
                        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                        "sidecar_sha256": hashlib.sha256(side.read_bytes()).hexdigest(),
                        "model_path": str(model), "sidecar_path": str(side), "arm": "arm_dp42_d",
                    }
                    spec = {"mode": "formal", "arm": "arm_dp42_d", "seed": 42, "aux_height_weight": 1.0}
                    if case == "append_io":
                        with mock.patch.object(BL, "append_run", side_effect=OSError("io append")):
                            ok, rec2 = TR._finalize_train_ledger_and_registration(
                                rec, validation_ok=True, spec=spec, led_path=led, ps_path=ps, meta_dir=sub,
                                run_id=run_id, allow_test_ledger_path=True, register_checkpoint_fn=None,
                            )
                    else:
                        def _reg_fail(*a, **kw):
                            raise OSError("io register")
                        ok, rec2 = TR._finalize_train_ledger_and_registration(
                            rec, validation_ok=True, spec=spec, led_path=led, ps_path=ps, meta_dir=sub,
                            run_id=run_id, allow_test_ledger_path=True, register_checkpoint_fn=_reg_fail,
                        )
                    self.assertFalse(ok)
                    self.assertFalse(rec2["validation_ok"])
                    self.assertEqual(rec2["status"], "accounting_error")
                    self.assertTrue(rec2["completion_markers_withheld"])
                    self.assertTrue(Path(rec2["pending_charge_path"]).is_file())
                    doc = _load_ledger(led, ps)
                    self.assertEqual(doc["active_run"]["run_id"], run_id)
                    self.assertEqual(doc["active_run"]["status"], "ACCOUNTING_ERROR")
                    self.assertEqual(len(doc["runs"]), 0)

    def test_smoke_charge_failure_persists_pending_charge_and_retains_active(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            ctx = SM.reserve_suite_slot(led, ps, "charge_fail", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                        allow_test=True, poll_s=0.01)
            ctx["pending_dir"] = tmp / "pending"
            with mock.patch.object(BL, "append_run", side_effect=OSError("ledger full")):
                res = SM.run_child_attempt(
                    ctx, "dummy_charge_fail", [sys.executable, "-c", "pass"], os.environ.copy(),
                    cwd=tmp, log=tmp / "dummy.log", timeout_s=10.0,
                )
            self.assertFalse(res["charged"])
            self.assertTrue(res.get("pending_charge_path"))
            self.assertTrue(Path(res["pending_charge_path"]).is_file())
            self.assertTrue(ctx["retain_active"])
            doc = _load_ledger(led, ps)
            self.assertIsNotNone(doc["active_run"])
            self.assertEqual(doc["active_run"]["run_id"], ctx["suite_run_id"])
            self.assertEqual(doc["active_run"]["status"], "ACCOUNTING_ERROR")
            self.assertEqual(len(doc["runs"]), 0)
            SM.close_suite_slot(ctx)
            self.assertIsNotNone(_load_ledger(led, ps)["active_run"], "close must retain active_run on uncharged attempt")
            # standalone guard append failure
            tmp2 = tmp / "standalone"
            tmp2.mkdir()
            led2, ps2 = _make_ledger_env(tmp2)
            pend_dir = tmp2 / "pending_guards"
            with _no_parent_env(), mock.patch.dict(os.environ, {"P3B_SMOKE_PENDING_DIR": str(pend_dir)}), \
                 mock.patch.object(BL, "append_run", side_effect=OSError("guard ledger full")):
                rc = SM._child_ledger_guard(
                    "dummy_guard", lambda _a: 0, None, led_path=led2, ps_path=ps2, allow_test=True,
                    gpu_apps_fn=lambda: [], process_checker=lambda: [],
                )
            self.assertEqual(rc, 1)
            doc2 = _load_ledger(led2, ps2)
            self.assertIsNotNone(doc2["active_run"])
            self.assertEqual(doc2["active_run"]["status"], "ACCOUNTING_ERROR")
            self.assertEqual(len(doc2["runs"]), 0)
            self.assertTrue(list(pend_dir.glob("pending_charge_*.json")))

    def test_smoke_prelaunch_projection_with_prior_charge_halts_before_any_child(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            BL.append_run(led, {"run_id": "prior_retry_huge", "wall_s": 4.5 * 3600.0, "status": "error"},
                          project_state_path=ps, clear_active=False, _allow_test_ledger_path=True)
            sroot, eroot = tmp / "T1_smoke", tmp / "T1_exp"
            args = SM.build_parser().parse_args(["--execute", "--stamp", "prelaunch_over"])
            rc = SM.run_all(
                args, _ledger_path_override=led, _project_state_override=ps, _allow_test_ledger_path=True,
                _smoke_root_override=sroot, _smoke_exp_root_override=eroot,
                _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
            )
            self.assertEqual(rc, 1)
            doc = _load_ledger(led, ps)
            self.assertIsNone(doc["active_run"], "no attempt spawned -> active_run cleared")
            self.assertEqual(len(doc["runs"]), 1, "no smoke attempt should be spawned after pre-launch projection refusal")
            out_root = sroot / "run_prelaunch_over"
            self.assertTrue((out_root / "t1_smoke_report_FAILED.json").is_file())
            rep = json.loads((out_root / "t1_smoke_report_FAILED.json").read_text())
            self.assertIn("pre_launch", str(rep.get("failure_reason")))
            self.assertGreater(float(rep["budget_projection"]["prior_phase3b_charges_s"]), 4.0 * 3600.0 - 1.0)

    def test_smoke_sampler_finish_error_does_not_skip_reap_or_charge(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            ctx = SM.reserve_suite_slot(led, ps, "sampler_err", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                                        allow_test=True, poll_s=0.01)
            ctx["pending_dir"] = tmp / "pending"

            class BadSampler:
                def __init__(self, *a, **kw):
                    pass

                def start(self):
                    pass

                def finish(self):
                    raise RuntimeError("nvidia-smi sampler finish boom")

            with mock.patch.object(SM, "NvidiaSmiSampler", BadSampler):
                res = SM.run_child_attempt(
                    ctx, "dummy_smi", [sys.executable, "-c", "import time; time.sleep(30)"],
                    os.environ.copy(), cwd=tmp, log=tmp / "dummy_smi.log", timeout_s=0.3, smi_sampler=True,
                )
            self.assertTrue(res["timed_out"])
            self.assertIn("sampler finish boom", str(res.get("sampler_error")))
            self.assertTrue(res["charged"], "sampler error must not skip charging")
            self.assertFalse(_pid_running(res["pid"]), "sampler error must not skip reaping")
            doc = _load_ledger(led, ps)
            self.assertEqual(len(doc["runs"]), 1)
            self.assertTrue(doc["runs"][0]["charged"])
            self.assertEqual(doc["runs"][0]["status"], "timeout")
            SM.close_suite_slot(ctx)
            self.assertIsNone(_load_ledger(led, ps)["active_run"])

    def test_smoke_supervisor_sigterm_during_dummy_child(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            sroot, eroot = tmp / "T1_smoke", tmp / "T1_exp"
            script = (
                "import sys\n"
                f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
                "import run_phase3b_smoke as SM\n"
                "args = SM.build_parser().parse_args(['--execute', '--stamp', 'unit_sigterm'])\n"
                f"rc = SM.run_all(args, _ledger_path_override={str(led)!r}, _project_state_override={str(ps)!r}, "
                "_allow_test_ledger_path=True, "
                f"_smoke_root_override={str(sroot)!r}, _smoke_exp_root_override={str(eroot)!r}, "
                "_gpu_apps_fn=lambda: [], _process_checker=lambda: [], "
                "_test_parity_child_cmd=[sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "sys.exit(rc)\n"
            )
            proc = subprocess.Popen([sys.executable, "-c", script], cwd=str(ROOT), env=os.environ.copy(),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            child_pid = None
            deadline = time.time() + 15.0
            while time.time() < deadline:
                try:
                    doc = _load_ledger(led, ps)
                    act = doc.get("active_run")
                    if isinstance(act, dict) and isinstance(act.get("child_pid"), int):
                        child_pid = int(act["child_pid"])
                        break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.05)
            self.assertIsNotNone(child_pid, "supervisor did not publish child_pid into active_run after spawn")
            self.assertTrue(_pid_running(child_pid))
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=20)
            self.assertNotEqual(proc.returncode, 0, f"supervisor should fail after SIGTERM; out={out}")
            deadline = time.time() + 5.0
            while time.time() < deadline and _pid_running(child_pid):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child_pid), "dummy child survived supervisor SIGTERM")
            doc = _load_ledger(led, ps)
            self.assertIsNone(doc.get("active_run"), "charged interrupted attempt should clear active_run")
            self.assertEqual(len(doc["runs"]), 1)
            rec = doc["runs"][0]
            self.assertEqual(rec["tag"], "parity_s42_aux0.0")
            self.assertEqual(rec["status"], "interrupted")
            self.assertEqual(rec["interrupted_signal"], int(signal.SIGTERM))
            self.assertTrue(rec["charged"])
            self.assertGreater(rec["wall_s"], 0.0)
            out_root = sroot / "run_unit_sigterm"
            self.assertTrue((out_root / "t1_smoke_report_FAILED.json").is_file())
            self.assertTrue((out_root / "t1_smoke_report_FAILED.md").is_file())

    def test_train_supervisor_sigterm_during_dummy_child(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            script = (
                "import sys\n"
                f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
                "import run_phase3b_train as TR\n"
                "ap = TR.build_parser()\n"
                "args = ap.parse_args(['--arm', 'arm_dp42_d', '--mode', 'smoke'])\n"
                "spec = dict(TR.build_spec(ap.parse_args(['--arm', 'arm_dp42_d', '--mode', 'smoke', '--max-iters', '1'])))\n"
                f"spec.update({{'mode':'smoke','max_iters':1,'experiment_dir':{str(tmp/'exp')!r},"
                f"'meta_dir':{str(tmp/'meta')!r},'passive_dir':{str(tmp/'meta'/'passive')!r},"
                f"'train_log':{str(tmp/'train.log')!r},'cli':[sys.executable,'-c','import time; time.sleep(60)'],"
                "'env_overrides':{},'resume_checkpoint':None})\n"
                f"rc = TR.execute_run(args, spec, _ledger_path_override={str(led)!r}, _project_state_override={str(ps)!r}, "
                "_allow_test_ledger_path=True, _gpu_apps_fn=lambda: [], _process_checker=lambda: [], "
                "_wall_cap_override=120.0, _skip_completion_evidence=True)\n"
                "sys.exit(rc)\n"
            )
            proc = subprocess.Popen([sys.executable, "-c", script], cwd=str(ROOT), env=os.environ.copy(),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            child_pid = None
            deadline = time.time() + 15.0
            while time.time() < deadline:
                try:
                    doc = _load_ledger(led, ps)
                    act = doc.get("active_run")
                    if isinstance(act, dict) and isinstance(act.get("child_pid"), int):
                        child_pid = int(act["child_pid"])
                        break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.05)
            self.assertIsNotNone(child_pid, "train supervisor did not publish child_pid into active_run after spawn")
            self.assertTrue(_pid_running(child_pid))
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 128 + int(signal.SIGTERM), f"unexpected rc / out={out}")
            deadline = time.time() + 5.0
            while time.time() < deadline and _pid_running(child_pid):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child_pid), "dummy train child survived supervisor SIGTERM")
            doc = _load_ledger(led, ps)
            self.assertIsNone(doc.get("active_run"))
            self.assertEqual(len(doc["runs"]), 1)
            rec = doc["runs"][0]
            self.assertEqual(rec["status"], "interrupted")
            self.assertEqual(rec["interrupted_signal"], int(signal.SIGTERM))
            self.assertTrue(rec["accounting_ok"])
            self.assertGreater(rec["wall_s"], 0.0)

    # ---------------- P1 #5: graph defects ----------------
    def test_hook_captured_wm_wrapper_graph_stats_from_none_150_and_10_calls(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            mod = _load_hook_module(Path(td), profile="probe")

            class FakeCapture:
                def __init__(self):
                    self.warmup_left = 3
                    self.num_captures = 0
                    self.graph = None
                    self.inputs = {}

                def __call__(self, x):
                    if self.warmup_left > 0:
                        self.warmup_left -= 1
                    elif self.graph is None:
                        self.graph = object()
                        self.num_captures += 1
                    return {"e_last": torch.zeros(2)}

            for n_calls in (150, 10):
                mod.STATE["graph_stats"] = None
                wrapped = mod._CapturedWMWrapper(None, FakeCapture())
                x = {"s": torch.zeros(1)}
                for _ in range(n_calls):
                    out = wrapped(x)
                    self.assertIn("e_last", out)
                gs = mod.STATE["graph_stats"]
                self.assertIsInstance(gs, dict)
                self.assertEqual(gs["calls"], n_calls)
                self.assertEqual(gs["warmup_calls"], 3)
                self.assertEqual(gs["capture_calls"], 1)
                self.assertEqual(gs["capture_call_indices"], [4])
                self.assertEqual(gs["replay_calls"], n_calls - 4)
                self.assertEqual(gs["replay_call_indices"], list(range(5, n_calls + 1)))
                self.assertEqual(gs["num_captures"], 1)
                self.assertEqual(gs["max_num_captures"], 1)
                self.assertEqual(gs["fallback_calls"], 0)
                self.assertTrue(gs["graph_exists_after"])
                self.assertEqual(gs["warmup_left_trace"][:4], [3, 2, 1, 0])

    def test_graph_sequence_ok_ideal_and_corrupted_traces(self):
        def _ideal():
            calls = []
            for i in range(1, 8):
                wl_before = {1: 3, 2: 2, 3: 1}.get(i, 0)
                wl_after = {1: 2, 2: 1, 3: 0}.get(i, 0)
                if i <= 3:
                    c = {"capture_kind": "warmup", "num_captures_before": 0, "num_captures_after": 0,
                         "graph_exists_before": False, "graph_exists_after": False}
                elif i == 4:
                    c = {"capture_kind": "capture", "num_captures_before": 0, "num_captures_after": 1,
                         "graph_exists_before": False, "graph_exists_after": True}
                else:
                    c = {"capture_kind": "changed_input_replay" if i <= 6 else "target_only_change",
                         "num_captures_before": 1, "num_captures_after": 1,
                         "graph_exists_before": True, "graph_exists_after": True}
                c.update({"call": i, "warmup_left_before": wl_before, "warmup_left_after": wl_after})
                calls.append(c)
            return calls

        ideal = _ideal()
        self.assertTrue(SM._graph_sequence_ok(ideal))
        corruptions = [
            lambda cs: cs[3].__setitem__("num_captures_before", 1),  # capture call must start at 0
            lambda cs: cs[4].__setitem__("num_captures_before", 0),  # replay call 5 must start at 1
            lambda cs: cs[3].__setitem__("capture_kind", "changed_input_replay"),
            lambda cs: cs[2].__setitem__("warmup_left_before", 9),
            lambda cs: cs[0].__setitem__("graph_exists_after", True),
            lambda cs: cs[6].__setitem__("graph_exists_after", False),
            lambda cs: cs.pop(),
            lambda cs: cs[4].pop("num_captures_after"),
            lambda cs: cs[1].__setitem__("num_captures_after", 1),
        ]
        for idx, mut in enumerate(corruptions):
            bad = copy.deepcopy(ideal)
            mut(bad)
            self.assertFalse(SM._graph_sequence_ok(bad), f"corruption {idx} was accepted")
        self.assertFalse(SM._graph_sequence_ok(None))
        self.assertFalse(SM._graph_sequence_ok(ideal[:6]))
        src = Path(SM.__file__).read_text(encoding="utf-8")
        self.assertIn("_graph_sequence_ok(calls)", src)
        self.assertNotIn("and all(\n            c[\"num_captures_before\"] == 1", src)

    # ---------------- P1 #6: paths, WM keys, bins exact ----------------
    def test_stamp_validation_containment_and_exclusive_expdir(self):
        for bad in ("a/../../example", "..", ".", "x/y", "a\\b", "", "/abs"):
            ok, err = BL.validate_smoke_stamp(bad)
            self.assertFalse(ok, f"stamp accepted: {bad!r}")
            self.assertTrue(err)
        for good in ("20270101_120000", "unit-1.2_ok"):
            ok, err = BL.validate_smoke_stamp(good)
            self.assertTrue(ok, err)
        args = SM.build_parser().parse_args(["--execute", "--stamp", "a/../../example"])
        rc = SM.run_all(args, _smoke_root_override=TEST_TMP / "smoke_traversal",
                        _smoke_exp_root_override=TEST_TMP / "exp_traversal",
                        _gpu_apps_fn=lambda: [], _process_checker=lambda: [], _allow_test_ledger_path=True)
        self.assertEqual(rc, 3)
        self.assertFalse((TEST_TMP / "smoke_traversal").exists())
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            root = tmp / "root"
            root.mkdir()
            outside = tmp / "outside"
            outside.mkdir()
            sym = root / "run_link"
            os.symlink(str(outside), str(sym))
            ok, err = BL.validate_smoke_outdir_containment(sym, smoke_root=root)
            self.assertFalse(ok)
            self.assertIn("symlink", str(err))
            sub = root / "sub"
            os.symlink(str(outside), str(sub))
            ok2, err2 = BL.validate_smoke_outdir_containment(root / "sub" / "run_x", smoke_root=root)
            self.assertFalse(ok2)
            self.assertIn("symlink", str(err2))
            ok3, err3 = BL.validate_smoke_outdir_containment(root / "run_ok", smoke_root=root)
            self.assertTrue(ok3, err3)
            # run_training_cli containment + exclusive mkdir / verified reload reuse
            eroot = tmp / "exp_root"
            eroot.mkdir()
            ctx = {"exp_root": eroot, "led_path": tmp / "led.json", "ps_path": tmp / "ps.json", "allow_test": True,
                   "attempts": [], "cancel": {"signum": None}, "suite_run_id": "dummy_suite", "suite_token": "tok"}
            existing = eroot / "existing"
            existing.mkdir()
            with self.assertRaises(SM.SmokeHalt):
                SM.run_training_cli(ctx=ctx, tag="t", seed=42, aux_weight=1.0, num_envs=1024, max_iters=15,
                                    exp_dir=existing, passive_dir=tmp / "p1", log_path=tmp / "l1",
                                    timeout_s=1.0)
            with self.assertRaises(SM.SmokeHalt):
                SM.run_training_cli(ctx=ctx, tag="t", seed=42, aux_weight=1.0, num_envs=1024, max_iters=15,
                                    exp_dir=existing, passive_dir=tmp / "p2", log_path=tmp / "l2", timeout_s=1.0,
                                    allow_existing_exp_dir=eroot / "other_dir")
            outside_exp = tmp / "outside_exp"
            with self.assertRaises(SM.SmokeHalt):
                SM.run_training_cli(ctx=ctx, tag="t", seed=42, aux_weight=1.0, num_envs=1024, max_iters=15,
                                    exp_dir=outside_exp, passive_dir=tmp / "p3", log_path=tmp / "l3", timeout_s=1.0)
            fresh = eroot / "fresh_exclusive"
            fake_res = {"tag": "t", "charged": True, "returncode": 0, "wall_s": 0.0, "record": {"start_epoch": time.time()}}
            with mock.patch.object(SM, "run_child_attempt", return_value=fake_res) as m_rc:
                SM.run_training_cli(ctx=ctx, tag="t", seed=42, aux_weight=1.0, num_envs=1024, max_iters=15,
                                    exp_dir=fresh, passive_dir=tmp / "p4", log_path=tmp / "l4", timeout_s=1.0)
                self.assertEqual(m_rc.call_count, 1)
            self.assertTrue(fresh.is_dir())
            # reuse allowed only when matching verified reload exp dir
            with mock.patch.object(SM, "run_child_attempt", return_value=fake_res) as m_rc2:
                SM.run_training_cli(ctx=ctx, tag="reload", seed=42, aux_weight=1.0, num_envs=1024, max_iters=16,
                                    exp_dir=fresh, passive_dir=tmp / "p5", log_path=tmp / "l5", timeout_s=1.0,
                                    allow_existing_exp_dir=fresh)
                self.assertEqual(m_rc2.call_count, 1)

    def test_hook_complete_wm_output_keys_and_missing_key_on_update2(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            mod = _load_hook_module(Path(td), profile="probe")
            runner = types.SimpleNamespace(
                wm_modules=[], has_depth=True, height_head=object(), aux_height_weight=1.0, term_head=None
            )
            out1 = {
                "wm": torch.tensor(1.0), "wm8": torch.tensor(1.0), "bce": torch.tensor(0.5),
                "latent": torch.tensor(1.0), "latent_k": torch.tensor(1.0), "recon": torch.tensor(1.0),
                "aux_height": torch.tensor(1.0),
            }
            mod._validate_wm_update_outputs(runner, out1)  # update 1 complete -> OK
            out2 = dict(out1)
            out2.pop("recon")  # update 2 missing required depth output key
            with self.assertRaises(mod.HookError) as ctx:
                mod._validate_wm_update_outputs(runner, out2)
            self.assertIn("recon", str(ctx.exception))

            def _fatal(code, message, details=None, exit_code=91):
                raise RuntimeError(f"{code}: {message}")

            with mock.patch.object(mod, "fatal", side_effect=_fatal):
                with self.assertRaises(RuntimeError) as ctx2:
                    mod._check_wm_update_full_finite(runner, out2)
            self.assertIn("wm_output_invalid", str(ctx2.exception))
            self.assertIn("recon", str(ctx2.exception))
            # non-tensor / non-finite values rejected
            bad_val = dict(out1, wm="not-a-tensor")
            with self.assertRaises(mod.HookError):
                mod._validate_wm_update_outputs(runner, bad_val)
            bad_nan = dict(out1, aux_height=torch.tensor(float("nan")))
            with self.assertRaises(mod.HookError):
                mod._validate_wm_update_outputs(runner, bad_nan)
            # aux=0 control must NOT provide aux_height; aux=1 missing aux_height rejected
            runner0 = types.SimpleNamespace(
                wm_modules=[], has_depth=True, height_head=None, aux_height_weight=0.0, term_head=None
            )
            out0 = {k: v for k, v in out1.items() if k != "aux_height"}
            mod._validate_wm_update_outputs(runner0, out0)
            with self.assertRaises(mod.HookError):
                mod._validate_wm_update_outputs(runner, out0)

    def test_hook_bins_exact_match_pass_missing_and_altered(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            mod = _load_hook_module(tmp / "hook", profile="probe")
            clip = torch.tensor([0, 0, 1, 1, 2], dtype=torch.long)
            local = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)
            bins = types.SimpleNamespace(
                bin_clip=clip.clone(), bin_local=local.clone(),
                bin_G=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64),
                bin_w_avg=torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.03125], dtype=torch.float64),
                count=torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0], dtype=torch.float64),
                effort=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64),
                v2=True,
            )
            side = {
                "bin_clip": clip.clone(), "bin_local": local.clone(),
                "bin_G": bins.bin_G.clone(), "bin_w_avg": bins.bin_w_avg.clone(),
                "return_count": bins.count.clone(), "return_effort": bins.effort.clone(),
                "bins_v2": True,
            }
            ok = mod._verify_bins_restored_exact(bins, side)
            self.assertTrue(ok["bins_exact_match"], ok["errors"])
            self.assertEqual(ok["n_bins"], 5)
            # missing key -> fail
            missing = dict(side)
            missing.pop("bin_G")
            res_m = mod._verify_bins_restored_exact(bins, missing)
            self.assertFalse(res_m["bins_exact_match"])
            self.assertTrue(any("bin_G" in e for e in res_m["errors"]))
            missing_rc = dict(side)
            missing_rc.pop("return_count")
            self.assertFalse(mod._verify_bins_restored_exact(bins, missing_rc)["bins_exact_match"])
            missing_eff = dict(side)
            missing_eff.pop("return_effort")
            self.assertFalse(mod._verify_bins_restored_exact(bins, missing_eff)["bins_exact_match"])
            # layout mismatch / missing layout -> fail
            lay = dict(side)
            lay["bins_v2"] = not bool(side.get("bins_v2"))
            self.assertFalse(mod._verify_bins_restored_exact(bins, lay)["bins_exact_match"])
            lay2 = dict(side)
            lay2.pop("bins_v2")
            self.assertFalse(mod._verify_bins_restored_exact(bins, lay2)["bins_exact_match"])
            # altered values -> fail
            for key in ("bin_G", "bin_w_avg", "return_count", "return_effort"):
                altered = dict(side)
                arr = side[key].clone()
                arr[0] = arr[0] + 1.0
                altered[key] = arr
                res_a = mod._verify_bins_restored_exact(bins, altered)
                self.assertFalse(res_a["bins_exact_match"], f"altered {key} accepted")
                self.assertTrue(any(key in e for e in res_a["errors"]), res_a["errors"])
            # partial coverage -> fail
            partial = dict(side)
            for key in ("bin_clip", "bin_local", "bin_G", "bin_w_avg", "return_count", "return_effort"):
                partial[key] = side[key][:-1]
            res_p = mod._verify_bins_restored_exact(bins, partial)
            self.assertFalse(res_p["bins_exact_match"])
            # key mismatch (same count, different clip/local) -> fail
            keydiff = dict(side)
            keydiff["local"] = side["bin_local"].clone()
            kc = side["bin_clip"].clone()
            kc[0] = 9
            keydiff["bin_clip"] = kc
            self.assertFalse(mod._verify_bins_restored_exact(bins, keydiff)["bins_exact_match"])
            src = Path(SCRIPTS_DIR / "hook" / "phase3b_depth_hook.py").read_text(encoding="utf-8")
            self.assertIn('"bins_exact_match": bool(bins_exact.get("bins_exact_match"))', src)
            smoke_src = Path(SM.__file__).read_text(encoding="utf-8")
            self.assertIn('ev0.get("bins_exact_match") is True', smoke_src)
            self.assertIn('pre_refill.get("bins_exact_match") is True', smoke_src)
            self.assertIn('re0.get("bins_exact_match") is True', smoke_src)

    # ---------------- P1 #8: production timing & prior charges/scan cost ----------------
    def test_measure_steady_wm_step_production_target_generation_aux1_only(self):
        calls = {"scan": 0, "step": 0}

        class FakeMdp:
            def scan(self, bp, bR):
                calls["scan"] += 1
                return torch.zeros(bp.shape[0], 187)

            def tracker_scan(self, scan):
                return torch.zeros(scan.shape[0], 63)

        class FakeRunner:
            def __init__(self, aux):
                self.cfg = {"latent_windows": 512, "latent_recon_images": 512,
                            "aux_height_weight": 1.0 if aux else 0.0}
                self.mdp = FakeMdp()
                self.height_head = object() if aux else None
                self._wm_step_body = self.step
                self._wm_rollout_eager = object()
                self._wm_err_eager = object()

            def step(self, x, *, rollout_fn=None, err_fn=None, graph=False):
                calls["step"] += 1
                if "aux_height_tgt" in x:
                    # B=2, k=8 -> Bz=2, Br=min(512, 16)=16 -> (16, 63)
                    assert x["aux_height_tgt"].shape == (16, 63) and bool(torch.isfinite(x["aux_height_tgt"]).all().item())
                out = {
                    "loss": torch.tensor(1.0), "e_last": torch.ones(2), "bce": torch.tensor(0.5),
                    "latent": torch.tensor(1.0), "latent_k": torch.tensor(1.0), "recon": torch.tensor(1.0),
                }
                if self.height_head is not None:
                    out["aux_height"] = torch.tensor(1.0)
                return out

        class FakeHookMod:
            def __init__(self):
                self.seen = []

            def _check_wm_update_full_finite(self, runner, out):
                self.seen.append(set(out.keys()))

        # saved original hook module check avoidance: exercise incremental hook overhead via fake module
        saved_hook = sys.modules.pop("phase3b_depth_hook", None)
        fake_hook = FakeHookMod()
        sys.modules["phase3b_depth_hook"] = fake_hook
        try:
            for aux in (False, True):
                calls["scan"] = 0
                calls["step"] = 0
                fake_hook.seen.clear()
                runner = FakeRunner(aux)
                B, kk = 2, 8
                s1 = torch.zeros(B, kk, 59)
                s1[:, :, 3] = 1.0  # valid quaternion w=1
                x = {"s": torch.zeros(B, kk, 59), "a": torch.zeros(B, kk, 23), "a_prev": torch.zeros(B, kk, 23),
                     "xi_n": torch.zeros(B, 110), "s1": s1, "contact": torch.zeros(B, kk, 9),
                     "mask": torch.ones(B, kk), "depth0": torch.zeros(B, 8, 20, 30),
                     "depth1": torch.zeros(B, kk, 8, 20, 30), "recon_in": torch.zeros(4, 8, 20, 30),
                     "recon_tgt": torch.zeros(4, 8, 20, 30)}
                res = SM._measure_steady_wm_step(runner, x, build_aux_target=aux, n_warmup=1, n_steps=2)
                if aux:
                    self.assertEqual(calls["scan"], 3, "aux=1 must build aux_height_tgt inside every timed/warmup step")
                    self.assertTrue(res["aux_target_in_timed_step"])
                else:
                    self.assertEqual(calls["scan"], 0, "aux=0 must NOT build aux_height_tgt")
                    self.assertFalse(res["aux_target_in_timed_step"])
                self.assertEqual(calls["step"], 3)
                self.assertEqual(len(fake_hook.seen), 3, "hook full-finite check must run inside every timed step")
                self.assertIn("wm", fake_hook.seen[0])
                self.assertIn("wm8", fake_hook.seen[0])
                if aux:
                    self.assertIn("aux_height", fake_hook.seen[0])
                    self.assertIn("recon", fake_hook.seen[0])
                else:
                    self.assertNotIn("aux_height", fake_hook.seen[0])
                self.assertTrue(res["hook_checks_in_timed_step"])
                self.assertTrue(res["synchronized"])
                self.assertGreaterEqual(res["mean_step_s"], 0.0)
        finally:
            sys.modules.pop("phase3b_depth_hook", None)
            if saved_hook is not None:
                sys.modules["phase3b_depth_hook"] = saved_hook
        src = Path(SM.__file__).read_text(encoding="utf-8")
        self.assertIn("unflatten_state", src)
        self.assertIn("torch.isfinite(h_tgt).all().item()", src)
        self.assertIn("_check_wm_update_full_finite", src)

    def test_budget_projection_prior_retry_unique_and_scan_cost_crosses_9h(self):
        # unique ledger charges: duplicate run_id counted once; prior retry charge included once
        led = {
            "runs": [
                {"run_id": "retry_old", "wall_s": 7200.0},
                {"run_id": "retry_old", "wall_s": 7200.0},  # duplicate same run_id counted once
                {"run_id": "suite::a", "suite_run_id": "suite1", "wall_s": 500.0},
                {"run_id": "suite::b", "wall_s": 300.0},
            ]
        }
        res = BL.sum_unique_ledger_charges(led, exclude_run_ids={"suite::b"}, exclude_suite_run_id="suite1")
        self.assertAlmostEqual(res["total_s"], 7200.0, places=6)  # unique run_id once; suite exclusions dropped
        self.assertEqual(res["included_runs"], 1)
        # prior failed retry charge pushes projection over 9 h
        proj = SM._budget_projection(
            36.0, 0.0, None, incremental_wm_step_s=0.0, scan_included_in_step=True, prior_phase3b_charges_s=2.0 * 3600.0
        )
        self.assertAlmostEqual(proj["prior_phase3b_charges_s"], 7200.0, places=6)
        self.assertTrue(proj["planning_line_check"]["stage3_1_planning_line_exceeded"])
        self.assertGreater(proj["stage3_1_projected_total_incl_contingency_gpu_h"], 9.0)
        # nonzero scan delta (not included in step timing) adds once per WM step and can cross 9 h
        proj_scan = SM._budget_projection(36.0, 0.0, aux_scan_ms=350.0, scan_included_in_step=False)
        self.assertAlmostEqual(proj_scan["aux_scan_per_wm_step_s"], 0.35, places=9)
        self.assertAlmostEqual(proj_scan["aux_scan_train_s"], 8000.0 * 10.0 * 0.35, places=3)
        self.assertTrue(proj_scan["planning_line_check"]["stage3_1_planning_line_exceeded"])
        # when scan is already inside production timing, it is not double-counted
        proj_in = SM._budget_projection(36.0, 0.0, aux_scan_ms=350.0, scan_included_in_step=True)
        self.assertAlmostEqual(proj_in["aux_scan_train_s"], 0.0, places=6)
        self.assertFalse(proj_in["planning_line_check"]["stage3_1_planning_line_exceeded"])

    def test_training_budget_review_advisory_logging(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            # prior charges near/over the 9 h line
            for i, wall in enumerate((16000.0, 17000.0)):
                BL.append_run(led, {"run_id": f"prior_{i}", "wall_s": wall, "status": "completed"},
                              project_state_path=ps, clear_active=False, _allow_test_ledger_path=True)
            spec = {"mode": "formal", "max_iters": 2000, "run_phase_label": "train_0_to_2000", "run_name": "unit"}
            entry = TR.train_budget_review(
                led, ps, spec, t_start=time.time() - 10.0, passive_dir=tmp / "passive", meta_dir=tmp / "meta",
                current_iter=500, milestone="iter_500", allow_test_ledger_path=True,
            )
            self.assertTrue(entry["planning_line_exceeded_advisory"])
            self.assertEqual(entry["action"], "advisory_review_only_no_auto_shutdown")
            self.assertTrue((tmp / "meta" / "budget_review.jsonl").is_file())
            self.assertTrue((tmp / "meta" / "budget_review_latest.json").is_file())
            # advisory only: no auto-shutdown / active run untouched
            self.assertIsNone(_load_ledger(led, ps)["active_run"])

    def test_populated_allowlists_and_smoke_guard(self):
        audited = {
            "src/instinct_mj/rl/acp/config.py": "0f2243fe0d547b2c357facfde5e97ffde5698674e7288b40a8d47189f9e5268c",
            "src/instinct_mj/rl/acp/runner.py": "9e7d635d85774c1ade220a9fee7a36926115121dd3338c4c6ae0515ce7f1cd7a",
        }
        self.assertEqual(TR.ALLOWED_DIRTY_SHA256, audited)
        self.assertEqual(EV.INSTINCTMJ_ALLOWED_DIRTY_SHA256, audited)
        self.assertEqual(SM.check_pinned_repos_clean(), [])
        self.assertEqual(TR.check_pinned_repos_clean(), [])
        self.assertEqual(EV.check_pinned_repos_clean(), [])
        # smoke calls repo guard BEFORE ledger reservation in run_all source
        src = Path(SM.__file__).read_text(encoding="utf-8")
        i_guard = src.index('repo_errs = check_pinned_repos_clean()', src.index("def run_all("))
        i_res = src.index("ctx = reserve_suite_slot(", i_guard)
        self.assertLess(i_guard, i_res)


class TestR3FinalBlockers(unittest.TestCase):
    class _FakeProc:
        def __init__(self, pid: int = 42424, rc: int = 0):
            self.pid = pid
            self._rc = rc

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

        def send_signal(self, sig):
            return None

    # ---------------- P0 #1: confirmed group exit before release ----------------
    def test_reap_process_group_always_live_raises_and_probe_error_raises(self):
        proc = self._FakeProc(pid=42424, rc=0)
        sent = []

        def _alive_killpg(pgid, sig):
            sent.append((pgid, sig))
            if sig == 0:
                return None  # group always alive (no ESRCH)
            return None

        with mock.patch.object(BL.os, "killpg", side_effect=_alive_killpg):
            with self.assertRaises(BL.ProcessGroupReapError) as ctx:
                BL.reap_process_group(proc, 42424, grace_s=0.02, kill_wait_s=0.02, poll_interval_s=0.005)
        exc = ctx.exception
        self.assertEqual(exc.reason, "group_still_alive_after_deadline")
        self.assertEqual(exc.pid, 42424)
        self.assertEqual(exc.pgid, 42424)
        self.assertEqual(exc.leader_returncode, 0)
        sigs = [s for _, s in sent]
        self.assertIn(signal.SIGTERM, sigs)
        self.assertIn(signal.SIGKILL, sigs)
        self.assertNotIsInstance(exc, SystemExit)

        # non-ESRCH probe OSError must never be interpreted as dead
        with mock.patch.object(BL.os, "killpg", side_effect=OSError(errno.EPERM, "Operation not permitted")):
            with self.assertRaises(BL.ProcessGroupReapError) as ctx2:
                BL.reap_process_group(proc, 42424, grace_s=0.02, kill_wait_s=0.02, poll_interval_s=0.005)
        self.assertIn("probe_failed_initial", ctx2.exception.reason)
        self.assertEqual(ctx2.exception.pgid, 42424)
        self.assertEqual(ctx2.exception.leader_returncode, 0)

        # ESRCH (ProcessLookupError) = confirmed gone -> returns leader rc
        with mock.patch.object(BL.os, "killpg", side_effect=ProcessLookupError(errno.ESRCH, "No such process")):
            rc = BL.reap_process_group(proc, 42424, grace_s=0.02, kill_wait_s=0.02, poll_interval_s=0.005)
        self.assertEqual(rc, 0)

    def _formal_fixture(self, tmp: Path) -> tuple[dict, list[str]]:
        ap = TR.build_parser()
        spec = dict(TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d"])))
        spec.update({
            "mode": "formal", "max_iters": 2000,
            "experiment_dir": str(tmp / "exp"), "meta_dir": str(tmp / "meta"),
            "passive_dir": str(tmp / "meta" / "passive"), "train_log": str(tmp / "exp" / "train.log"),
            "env_overrides": {}, "resume_checkpoint": None, "ledger": str(tmp / "budget_ledger.json"),
        })
        fix = tmp / "fixtures"
        fix.mkdir(parents=True, exist_ok=True)
        f_model, f_side, f_sum = fix / "model_2000.pt", fix / "acp_state_2000.pt", fix / "summary.json"
        torch.save({"iter": 2000}, f_model)
        torch.save({
            "wm": {}, "opt_wm": {}, "latent_dec": {}, "height_head": {},
            "cfg": {"aux_height_weight": 1.0, "seed": 42}, "iteration": 2000,
        }, f_side)
        f_sum.write_text(json.dumps({
            "status": "completed", "error": None, "interrupt": None,
            "counts": {"wm_ok": 2000, "wm_full_finite_checks": 2000},
            "ac_actor_end_unchanged": {"ok": True},
        }), encoding="utf-8")
        exp = tmp / "exp"
        passive = tmp / "meta" / "passive"
        code = (
            "import os, shutil\n"
            f"rd = os.path.join({str(exp)!r}, 'logs', 'instinct_rl', 'g1AcpDepthTrackV1', 'run1')\n"
            "os.makedirs(rd, exist_ok=True)\n"
            f"shutil.copyfile({str(f_model)!r}, os.path.join(rd, 'model_2000.pt'))\n"
            f"shutil.copyfile({str(f_side)!r}, os.path.join(rd, 'acp_state_2000.pt'))\n"
            f"os.makedirs({str(passive)!r}, exist_ok=True)\n"
            f"shutil.copyfile({str(f_sum)!r}, os.path.join({str(passive)!r}, 'summary.json'))\n"
        )
        return spec, [sys.executable, "-c", code]

    def test_train_reap_unverified_retains_slot_withholds_markers_and_blocks_relaunch(self):
        for reason in ("group_still_alive_after_deadline", "probe_failed_initial"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
                tmp = Path(td)
                led, ps = _make_ledger_env(tmp)
                spec, cli = self._formal_fixture(tmp)
                args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "formal"])
                spawn_count = {"n": 0}
                real_popen = subprocess.Popen

                def _counting_popen(*a, **kw):
                    spawn_count["n"] += 1
                    return real_popen(*a, **kw)

                reap_exc = BL.ProcessGroupReapError(
                    f"{reason} test", pid=1234, pgid=1234, reason=reason, leader_returncode=0
                )
                with mock.patch.object(BL, "reap_process_group", side_effect=reap_exc), \
                     mock.patch.object(BL, "register_frozen_checkpoint") as m_reg:
                    rc = TR.execute_run(
                        args, spec, _ledger_path_override=led, _project_state_override=ps,
                        _allow_test_ledger_path=True, _popen_fn=_counting_popen,
                        _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                        _wall_cap_override=30.0, _poll_s_override=0.01,
                    )
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(m_reg.call_count, 0, "frozen checkpoint registration must be withheld")
                self.assertEqual(spawn_count["n"], 1)
                self.assertFalse((tmp / "exp" / "seg1_complete.json").exists(),
                                 "seg1_complete.json must be withheld on reap-unverified")
                doc = _load_ledger(led, ps)
                self.assertEqual(len(doc["runs"]), 0, "reap-unverified attempt must not be appended as charged")
                act = doc.get("active_run")
                self.assertIsNotNone(act, "active_run ownership must be retained")
                self.assertEqual(act["status"], "REAP_UNVERIFIED")
                self.assertEqual(act.get("reap_error"), str(reap_exc))
                self.assertIsNotNone(act.get("pgid"))
                pending = list((tmp / "meta").glob("pending_charge_*.json"))
                self.assertEqual(len(pending), 1, "recoverable pending charge file missing")
                pdoc = json.loads(pending[0].read_text())
                self.assertEqual(pdoc["run_rec"]["status"], "reap_unverified")
                self.assertEqual(pdoc["reap_error"], str(reap_exc))
                self.assertGreater(float(pdoc["elapsed_s"]), 0.0)
                self.assertIn("pid", pdoc)
                self.assertIn("pgid", pdoc)
                run_meta = json.loads((tmp / "meta" / "run_meta.json").read_text())
                self.assertTrue(run_meta["active_run_retained"])
                self.assertFalse(run_meta["validation_ok"])
                self.assertEqual(run_meta["status"], "reap_unverified")
                # further launch is blocked (active_run retained -> reserve refuses, no spawn)
                with mock.patch.object(BL, "reap_process_group", side_effect=AssertionError("must not spawn")):
                    rc2 = TR.execute_run(
                        args, spec, _ledger_path_override=led, _project_state_override=ps,
                        _allow_test_ledger_path=True, _popen_fn=_counting_popen,
                        _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                        _wall_cap_override=30.0, _poll_s_override=0.01,
                    )
                self.assertEqual(rc2, 3)
                self.assertEqual(spawn_count["n"], 1, "second launch must be blocked without spawning")

    def test_smoke_reap_unverified_retains_slot_withholds_pass_report_and_blocks_children(self):
        for reason in ("group_still_alive_after_deadline", "probe_failed_initial"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
                tmp = Path(td)
                led, ps = _make_ledger_env(tmp)
                sroot, eroot = tmp / "T1_smoke", tmp / "T1_exp"
                spawn_count = {"n": 0}
                real_popen = subprocess.Popen

                def _counting_popen(*a, **kw):
                    spawn_count["n"] += 1
                    return real_popen(*a, **kw)

                reap_exc = BL.ProcessGroupReapError(
                    f"{reason} test", pid=1234, pgid=1234, reason=reason, leader_returncode=0
                )
                args = SM.build_parser().parse_args(["--execute", "--stamp", f"reap_{reason[:8]}"])
                with mock.patch.object(BL, "reap_process_group", side_effect=reap_exc):
                    rc = SM.run_all(
                        args, _ledger_path_override=led, _project_state_override=ps,
                        _allow_test_ledger_path=True, _smoke_root_override=sroot, _smoke_exp_root_override=eroot,
                        _popen_fn=_counting_popen, _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                        _poll_s=0.01, _test_parity_child_cmd=[sys.executable, "-c", "pass"],
                    )
                self.assertNotEqual(rc, 0)
                self.assertEqual(spawn_count["n"], 1, "no subsequent child may be launched after reap-unverified")
                out_root = sroot / f"run_reap_{reason[:8]}"
                self.assertFalse((out_root / "t1_smoke_report.json").exists(), "PASS report must be withheld")
                self.assertTrue((out_root / "t1_smoke_report_FAILED.json").is_file())
                rep = json.loads((out_root / "t1_smoke_report_FAILED.json").read_text())
                self.assertFalse(rep["ok"])
                self.assertIn("reap unverified", str(rep.get("failure_reason")).lower())
                self.assertTrue(rep.get("active_run_retained"))
                doc = _load_ledger(led, ps)
                self.assertEqual(len(doc["runs"]), 0)
                act = doc.get("active_run")
                self.assertIsNotNone(act, "active_run ownership must be retained")
                self.assertEqual(act["status"], "REAP_UNVERIFIED")
                self.assertEqual(act.get("reap_error"), str(reap_exc))
                self.assertIsNotNone(act.get("pgid"))
                pending = list(out_root.glob("pending_charge_*.json"))
                self.assertEqual(len(pending), 1)
                pdoc = json.loads(pending[0].read_text())
                self.assertEqual(pdoc["status"], "REAP_UNVERIFIED")
                self.assertEqual(pdoc["reap_error"], str(reap_exc))
                self.assertGreater(float(pdoc["elapsed_s"]), 0.0)
                self.assertIn("pid", pdoc)
                self.assertIn("pgid", pdoc)

    # ---------------- P1 #6: strict non-empty finite tensor WM outputs ----------------
    def test_hook_python_float_and_empty_tensor_outputs_rejected_before_counters(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            mod = _load_hook_module(Path(td), profile="probe")
            runner = types.SimpleNamespace(
                wm_modules=[], has_depth=True, height_head=object(), aux_height_weight=1.0, term_head=None
            )
            out1 = {
                "wm": torch.tensor(1.0), "wm8": torch.tensor(1.0), "bce": torch.tensor(0.5),
                "latent": torch.tensor(1.0), "latent_k": torch.tensor(1.0), "recon": torch.tensor(1.0),
                "aux_height": torch.tensor(1.0),
            }
            mod._validate_wm_update_outputs(runner, out1)  # update 1 valid
            bad_cases = {
                "python_float": dict(out1, recon=2.0),
                "python_int": dict(out1, recon=1),
                "empty_tensor": dict(out1, recon=torch.tensor([])),
                "empty_2d_tensor": dict(out1, recon=torch.zeros(0, 4)),
            }
            for name, out_bad in bad_cases.items():
                with self.subTest(case=name):
                    with self.assertRaises(mod.HookError):
                        mod._validate_wm_update_outputs(runner, out_bad)

                    def _fatal(code, message, details=None, exit_code=91):
                        raise RuntimeError(f"{code}: {message}")

                    before_ok = int(mod.STATE["counts"].get("wm_ok", 0))
                    before_fin = int(mod.STATE["counts"].get("wm_full_finite_checks", 0))
                    with mock.patch.object(mod, "fatal", side_effect=_fatal):
                        with self.assertRaises(RuntimeError) as ctx:
                            mod._check_wm_update_full_finite(runner, out_bad)
                    self.assertIn("wm_output_invalid", str(ctx.exception))
                    self.assertEqual(int(mod.STATE["counts"].get("wm_ok", 0)), before_ok)
                    self.assertEqual(int(mod.STATE["counts"].get("wm_full_finite_checks", 0)), before_fin)
            # source order: full-finite validation precedes success/finite counter increments and aggregation
            src = Path(SCRIPTS_DIR / "hook" / "phase3b_depth_hook.py").read_text(encoding="utf-8")
            i_check = src.index("_check_wm_update_full_finite(self, out)")
            i_fin = src.index('STATE["counts"]["wm_full_finite_checks"]', i_check)
            i_ok = src.index('STATE["counts"]["wm_ok"]', i_fin)
            i_agg = src.index('S = _init_stats(self.device)', i_ok)
            self.assertLess(i_check, i_fin)
            self.assertLess(i_fin, i_ok)
            self.assertLess(i_ok, i_agg)

    # ---------------- P1 #8: prior-ledger errors & final review double count ----------------
    def test_smoke_prior_ledger_read_failure_halts_gate_cleanly(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            sroot, eroot = tmp / "T1_smoke", tmp / "T1_exp"
            real_load = BL.load_ledger
            call_count = {"n": 0}

            def _flaky_load(*a, **kw):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return real_load(*a, **kw)  # reservation succeeds
                raise OSError("injected prior ledger read failure after reservation")

            spawn_count = {"n": 0}
            real_popen = subprocess.Popen

            def _counting_popen(*a, **kw):
                spawn_count["n"] += 1
                return real_popen(*a, **kw)

            args = SM.build_parser().parse_args(["--execute", "--stamp", "prior_read_fail"])
            with mock.patch.object(BL, "load_ledger", side_effect=_flaky_load):
                rc = SM.run_all(
                    args, _ledger_path_override=led, _project_state_override=ps,
                    _allow_test_ledger_path=True, _smoke_root_override=sroot, _smoke_exp_root_override=eroot,
                    _popen_fn=_counting_popen, _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                    _poll_s=0.01,
                )
            self.assertNotEqual(rc, 0, "prior-ledger read failure must halt with non-zero exit")
            self.assertEqual(spawn_count["n"], 0, "no GPU child may be spawned under unknown prior usage")
            self.assertGreaterEqual(call_count["n"], 2)
            out_root = sroot / "run_prior_read_fail"
            self.assertTrue((out_root / "t1_smoke_report_FAILED.json").is_file())
            self.assertFalse((out_root / "t1_smoke_report.json").exists())
            rep = json.loads((out_root / "t1_smoke_report_FAILED.json").read_text())
            self.assertFalse(rep["ok"])
            self.assertIn("injected prior ledger read failure", str(rep.get("failure_reason")))
            self.assertTrue(rep.get("active_run_retained"))

    def test_train_final_review_does_not_double_count_appended_segment(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            # ledger: 5.5 h prior work + 1.0 h current segment already appended = 6.5 h (23400 s)
            BL.append_run(led, {"run_id": "prior_other", "wall_s": 19800.0, "status": "completed"},
                          project_state_path=ps, clear_active=False, _allow_test_ledger_path=True)
            BL.append_run(led, {"run_id": "current_seg", "wall_s": 3600.0, "status": "completed"},
                          project_state_path=ps, clear_active=False, _allow_test_ledger_path=True)
            spec = {"mode": "formal", "max_iters": 2000, "run_phase_label": "train_resume_2000_to_4000",
                    "run_name": "unit_final"}
            entry = TR.train_budget_review(
                led, ps, spec, t_start=time.time() - 3600.0, passive_dir=tmp / "passive", meta_dir=tmp / "meta",
                current_iter=2000, milestone="final", run_id="current_seg", allow_test_ledger_path=True,
            )
            expected = (23400.0 + 7166.6) / 3600.0  # ~8.4907 h
            self.assertAlmostEqual(entry["recorded_phase3b_gpu_used_s"], 23400.0, places=6)
            self.assertTrue(entry["current_run_already_charged"])
            self.assertAlmostEqual(entry["incremental_elapsed_s"], 0.0, places=9)
            self.assertAlmostEqual(entry["planned_evals_s"], 7166.6, places=6)
            self.assertAlmostEqual(entry["projected_phase3b_gpu_h"], expected, places=4)
            self.assertNotAlmostEqual(entry["projected_phase3b_gpu_h"], expected + 1.0, places=2)
            self.assertLess(entry["projected_phase3b_gpu_h"], 9.0)
            # before append (run_id absent) elapsed estimate IS added
            (tmp / "before").mkdir()
            led2, ps2 = _make_ledger_env(tmp / "before")
            BL.append_run(led2, {"run_id": "prior_other", "wall_s": 19800.0, "status": "completed"},
                          project_state_path=ps2, clear_active=False, _allow_test_ledger_path=True)
            entry2 = TR.train_budget_review(
                led2, ps2, spec, t_start=time.time() - 3600.0, passive_dir=tmp / "p2", meta_dir=tmp / "m2",
                current_iter=2000, milestone="boundary", run_id="current_seg", allow_test_ledger_path=True,
            )
            self.assertFalse(entry2["current_run_already_charged"])
            self.assertAlmostEqual(entry2["incremental_elapsed_s"], 3600.0, places=3)
            self.assertAlmostEqual(entry2["projected_phase3b_gpu_h"], (19800.0 + 3600.0 + 7166.6) / 3600.0, places=3)

    # ---------------- P0 #1 smoke train reaping retained slot check on normal survivor test remains ----------------
    def test_reap_process_group_normal_descendant_still_succeeds(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            pfile = tmp / "desc.pid"
            leader_code = (
                "import subprocess, sys\n"
                "d = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "open(sys.argv[1], 'w').write(str(d.pid))\n"
                "sys.exit(0)\n"
            )
            proc = subprocess.Popen([sys.executable, "-c", leader_code, str(pfile)], start_new_session=True)
            self.assertEqual(proc.wait(timeout=5), 0)
            desc_pid = int(pfile.read_text().strip())
            rc = BL.reap_process_group(proc, proc.pid, grace_s=1.5, kill_wait_s=2.0, poll_interval_s=0.02)
            self.assertEqual(rc, 0)
            deadline = time.time() + 5.0
            while time.time() < deadline and _pid_running(desc_pid):
                time.sleep(0.05)
            self.assertFalse(_pid_running(desc_pid))


class TestR4FinalClosure(unittest.TestCase):
    class _PollFailProc:
        def __init__(self, pid: int):
            self.pid = int(pid)
            self.poll_calls = 0

        def poll(self):
            self.poll_calls += 1
            raise OSError("persistent injected proc.poll failure")

        def wait(self, timeout=None):
            self.poll_calls += 1
            raise OSError("persistent injected proc.wait failure")

        def send_signal(self, sig):
            return None

    def test_smoke_poll_persistently_failing_retains_slot_writes_pending_no_clear(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            proc_obj = self._PollFailProc(5555)

            def _fake_popen(*a, **kw):
                return proc_obj

            ctx = SM.reserve_suite_slot(
                led, ps, "poll_fail", gpu_apps_fn=lambda: [], process_checker=lambda: [],
                allow_test=True, popen_fn=_fake_popen, poll_s=0.01,
            )
            ctx["pending_dir"] = tmp / "pending"
            with mock.patch.object(BL, "clear_active_run_by_id") as m_clear:
                res = SM.run_child_attempt(
                    ctx, "dummy_pollfail", ["x"], os.environ.copy(), cwd=tmp, log=tmp / "dummy.log", timeout_s=1.0,
                )
                self.assertEqual(m_clear.call_count, 0)
                SM.close_suite_slot(ctx)
                self.assertEqual(m_clear.call_count, 0, "close_suite_slot must not clear active_run while retained")
            self.assertTrue(ctx["retain_active"])
            self.assertTrue(ctx["accounting_failed"])
            self.assertTrue(res.get("reap_error"))
            self.assertIn("poll", str(res["reap_error"]).lower())
            self.assertFalse(res["charged"])
            self.assertEqual(res["record"]["status"], "reap_unverified")
            self.assertEqual(res["record"]["exitcode"], -1)
            pending = list((tmp / "pending").glob("pending_charge_*.json"))
            self.assertEqual(len(pending), 1, "pending charge must be written even when poll persistently fails")
            pdoc = json.loads(pending[0].read_text())
            self.assertEqual(pdoc["status"], "REAP_UNVERIFIED")
            self.assertIn("poll", str(pdoc["reap_error"]).lower())
            self.assertGreater(float(pdoc["elapsed_s"]), 0.0)
            self.assertEqual(pdoc["pid"], 5555)
            doc = _load_ledger(led, ps)
            self.assertEqual(len(doc["runs"]), 0)
            self.assertIsNotNone(doc["active_run"])
            self.assertEqual(doc["active_run"]["run_id"], ctx["suite_run_id"])
            self.assertEqual(doc["active_run"]["status"], "REAP_UNVERIFIED")
            self.assertIn("poll", str(doc["active_run"].get("reap_error")).lower())
            # poll was attempted only by wait loop + reaper initial probe; never by failure handler
            self.assertLessEqual(proc_obj.poll_calls, 2, f"failure handler polled proc again: {proc_obj.poll_calls}")

    def test_train_poll_persistently_failing_retains_slot_writes_pending_no_markers(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            proc_obj = self._PollFailProc(6666)

            def _fake_popen(*a, **kw):
                return proc_obj

            ap = TR.build_parser()
            spec = dict(TR.build_spec(ap.parse_args(["--arm", "arm_dp42_d", "--mode", "smoke", "--max-iters", "1"])))
            spec.update({
                "mode": "formal", "max_iters": 2000,
                "experiment_dir": str(tmp / "exp"), "meta_dir": str(tmp / "meta"),
                "passive_dir": str(tmp / "meta" / "passive"), "train_log": str(tmp / "exp" / "train.log"),
                "env_overrides": {}, "resume_checkpoint": None,
            })
            args = TR.build_parser().parse_args(["--arm", "arm_dp42_d", "--mode", "formal"])
            with mock.patch.object(BL, "register_frozen_checkpoint") as m_reg:
                rc = TR.execute_run(
                    args, spec, _ledger_path_override=led, _project_state_override=ps,
                    _allow_test_ledger_path=True, _popen_fn=_fake_popen,
                    _gpu_apps_fn=lambda: [], _process_checker=lambda: [],
                    _wall_cap_override=30.0, _poll_s_override=0.01,
                )
                self.assertEqual(m_reg.call_count, 0)
            self.assertNotEqual(rc, 0)
            pending = list((tmp / "meta").glob("pending_charge_*.json"))
            self.assertEqual(len(pending), 1, "pending charge must be written even when poll persistently fails")
            pdoc = json.loads(pending[0].read_text())
            self.assertEqual(pdoc["status"], "REAP_UNVERIFIED")
            self.assertIn("poll", str(pdoc["reap_error"]).lower())
            self.assertGreater(float(pdoc["elapsed_s"]), 0.0)
            self.assertEqual(pdoc["pid"], 6666)
            self.assertTrue(pdoc["active_run_retained"])
            doc = _load_ledger(led, ps)
            self.assertEqual(len(doc["runs"]), 0)
            self.assertIsNotNone(doc["active_run"])
            self.assertEqual(doc["active_run"]["status"], "REAP_UNVERIFIED")
            self.assertIn("poll", str(doc["active_run"].get("reap_error")).lower())
            self.assertFalse((tmp / "exp" / "seg1_complete.json").exists())
            run_meta = json.loads((tmp / "meta" / "run_meta.json").read_text())
            self.assertTrue(run_meta["active_run_retained"])
            self.assertTrue(run_meta.get("retain_active"))
            self.assertFalse(run_meta["validation_ok"])
            self.assertEqual(run_meta["status"], "reap_unverified")
            self.assertLessEqual(proc_obj.poll_calls, 2, f"failure handler polled proc again: {proc_obj.poll_calls}")

    def test_reserve_active_run_rejects_reap_unverified_slot_with_dead_pids_and_retained_pgid(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            tmp = Path(td)
            led, ps = _make_ledger_env(tmp)
            doc = _load_ledger(led, ps)
            doc["active_run"] = {
                "run_id": "old_reap_unverified", "kind": "eval", "status": "REAP_UNVERIFIED",
                "pid": 999991, "child_pid": 999992, "supervisor_pid": 999993, "pgid": 888888,
                "handshake_token": "old_token", "reap_error": "group_still_alive_after_deadline",
                "pending_charge_path": "/tmp/pending.json", "start_epoch": time.time() - 10,
            }
            BL.atomic_json(led, doc)
            write_count = {"n": 0}
            real_atomic = BL.atomic_json

            def _counting_atomic(*a, **kw):
                write_count["n"] += 1
                return real_atomic(*a, **kw)

            with mock.patch.object(BL, "_pid_alive", return_value=False), \
                 mock.patch.object(BL, "atomic_json", side_effect=_counting_atomic):
                with self.assertRaises(RuntimeError) as ctx:
                    BL.reserve_active_run(
                        led, {"run_id": "next_eval", "handshake_token": "tok_next", "kind": "eval"},
                        project_state_path=ps, require_running=True, _allow_test_ledger_path=True,
                    )
            self.assertIn("active_run", str(ctx.exception))
            self.assertEqual(write_count["n"], 0, "refused reservation must not overwrite the ledger")
            after = _load_ledger(led, ps)
            self.assertEqual(after["active_run"]["run_id"], "old_reap_unverified")
            self.assertEqual(after["active_run"]["status"], "REAP_UNVERIFIED")
            self.assertEqual(after["active_run"]["pgid"], 888888)
            self.assertEqual(len(after.get("runs", [])), 0)
            # check_active_run_absent agrees (shared semantics)
            errs = BL.check_active_run_absent(after)
            self.assertTrue(any("active_run already present" in e for e in errs), errs)

    def test_hook_complex_tensor_outputs_rejected_before_counters(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            mod = _load_hook_module(Path(td), profile="probe")
            runner = types.SimpleNamespace(
                wm_modules=[], has_depth=True, height_head=object(), aux_height_weight=1.0, term_head=None
            )
            out1 = {
                "wm": torch.tensor(1.0), "wm8": torch.tensor(1.0), "bce": torch.tensor(0.5),
                "latent": torch.tensor(1.0), "latent_k": torch.tensor(1.0), "recon": torch.tensor(1.0),
                "aux_height": torch.tensor(1.0),
            }
            mod._validate_wm_update_outputs(runner, out1)  # update 1 valid
            bad_cases = {
                "complex_inf_imag": dict(out1, recon=torch.tensor(complex(1.0, float("inf")))),
                "complex_finite": dict(out1, recon=torch.tensor(complex(1.0, 0.0))),
            }
            for name, out_bad in bad_cases.items():
                with self.subTest(case=name):
                    self.assertTrue(out_bad["recon"].is_complex())
                    with self.assertRaises(mod.HookError) as hctx:
                        mod._validate_wm_update_outputs(runner, out_bad)
                    self.assertIn("complex", str(hctx.exception).lower())

                    def _fatal(code, message, details=None, exit_code=91):
                        raise RuntimeError(f"{code}: {message}")

                    before_ok = int(mod.STATE["counts"].get("wm_ok", 0))
                    before_fin = int(mod.STATE["counts"].get("wm_full_finite_checks", 0))
                    with mock.patch.object(mod, "fatal", side_effect=_fatal):
                        with self.assertRaises(RuntimeError) as ctx2:
                            mod._check_wm_update_full_finite(runner, out_bad)
                    self.assertIn("wm_output_invalid", str(ctx2.exception))
                    self.assertEqual(int(mod.STATE["counts"].get("wm_ok", 0)), before_ok)
                    self.assertEqual(int(mod.STATE["counts"].get("wm_full_finite_checks", 0)), before_fin)
            src = Path(SCRIPTS_DIR / "hook" / "phase3b_depth_hook.py").read_text(encoding="utf-8")
            i_start = src.index("def _validate_wm_update_outputs(")
            i_end = src.index("def _check_wm_update_full_finite(", i_start)
            validator_src = src[i_start:i_end]
            self.assertIn("if v.is_complex():", validator_src)
            self.assertIn("torch.isfinite(v.detach()).all()", validator_src)
            self.assertNotIn(".double()", validator_src)



class TestCheck1ParityRedesign(unittest.TestCase):
    @staticmethod
    def _hex(s: str) -> str:
        return hashlib.sha256(str(s).encode()).hexdigest()

    def _mk_trace(self, *, mutate=None, drop_step=None, reverse_order=False, decimation=4,
                  solver_ok=True, mutate_solver=None):
        steps = []
        for i in range(SM.PARITY_TRACE_STEPS):
            pre = {k: f"pre:{k}:{i}" for k in SM.PARITY_REQUIRED_PRE_FIELDS}
            subs = []
            for sidx in range(decimation):
                spre = {
                    "qpos_pre": self._hex(f"qpos_pre:{i}:{sidx}"),
                    "qvel_pre": self._hex(f"qvel_pre:{i}:{sidx}"),
                    "ctrl_pre": self._hex(f"ctrl_pre:{i}:{sidx}"),
                    "qacc_warmstart_pre": self._hex(f"qacc_warmstart_pre:{i}:{sidx}"),
                    "qfrc_applied_pre": self._hex(f"qfrc:{i}:{sidx}"),
                    "xfrc_applied_pre": self._hex(f"xfrc:{i}:{sidx}"),
                    "rng_pre": {"torch_cpu": self._hex(f"rng:{i}:{sidx}"), "torch_cuda_all": []},
                    "rng_pre_full_sha256": self._hex(f"rng_full:{i}:{sidx}"),
                }
                sol = {
                    "fields": {
                        "nefc": {"sha256": self._hex(f"nefc:{i}:{sidx}"), "finite": True,
                                 "shape": [4], "dtype": "torch.int32"},
                        "overflow": {"sha256": self._hex(f"overflow:{i}:{sidx}"), "finite": True,
                                     "shape": [4], "dtype": "torch.int64"},
                    },
                    "available": ["nefc", "overflow"],
                    "errors": [],
                    "ok": bool(solver_ok),
                }
                if mutate_solver:
                    mutate_solver(i, sidx, sol)
                spost = {
                    "qpos_post": self._hex(f"qpos_post:{i}:{sidx}"),
                    "qvel_post": self._hex(f"qvel_post:{i}:{sidx}"),
                    "solver": sol,
                }
                subs.append({"substep": sidx, "pre": spre, "post": spost})
            raw = {"decimation_expected": decimation, "substep_count": len(subs), "substeps": subs}
            post = {k: f"post:{k}:{i}" for k in SM.PARITY_REQUIRED_POST_FIELDS}
            st = {"step": i, "pre_step": pre, "raw_physics": raw, "post_env_step": post}
            if mutate:
                mutate(i, st)
            steps.append(st)
        order = list(range(SM.PARITY_TRACE_STEPS))
        if drop_step is not None:
            steps = [st for st in steps if st["step"] != drop_step]
            order = [i for i in order if i != drop_step]
        if reverse_order:
            order = list(reversed(order))
        return {
            "n_steps": SM.PARITY_TRACE_STEPS, "expected_steps": SM.PARITY_TRACE_STEPS,
            "step_order": order, "steps": steps,
        }

    def _verdict_all_ok_common(self, orig, mutated, **over):
        cmp_t = SM.compare_parity_traces(orig, mutated)
        cmp_c = SM.compare_parity_traces(orig, orig)
        kw = dict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        kw.update(over)
        return SM.evaluate_parity_pair_verdict(**kw), cmp_t, cmp_c

    def test_literal_native_parity_pass_and_extra_gate(self):
        orig = self._mk_trace()
        v, cmp_t, _ = self._verdict_all_ok_common(orig, self._mk_trace())
        self.assertTrue(cmp_t["all_equal"])
        self.assertTrue(cmp_t["solver_evidence_valid"])
        self.assertTrue(v["ok"])
        self.assertEqual(v["verdict"], "PASS")
        self.assertEqual(v["branch"], "literal_native_bitwise_parity")
        self.assertTrue(v["literal_native_parity"])
        self.assertFalse(v["conditional_pass"])
        v_fail, _, _ = self._verdict_all_ok_common(
            orig, self._mk_trace(), native_extra_gates_ok=False, native_extra_mismatches=["sample"],
        )
        self.assertFalse(v_fail["ok"])
        self.assertEqual(v_fail["branch"], "native_equality_gates_failed")

    def test_control_deterministic_treatment_diverges_fails(self):
        orig = self._mk_trace()

        def _mut(i, st):
            if i == 8:
                st["raw_physics"]["substeps"][2]["post"]["qpos_post"] = self._hex("different")

        v, cmp_t, _ = self._verdict_all_ok_common(orig, self._mk_trace(mutate=_mut))
        self.assertEqual(cmp_t["first_unequal_substep"], 2)
        self.assertEqual(cmp_t["first_unequal_subphase"], "post")
        self.assertFalse(v["ok"])
        self.assertEqual(v["verdict"], "FAIL")
        self.assertEqual(v["branch"], "treatment_diverged_while_control_deterministic")

    def test_both_diverge_post_physics_with_valid_solver_conditional_pass(self):
        orig = self._mk_trace()

        def _mut_t(i, st):
            if i == 11:
                st["raw_physics"]["substeps"][2]["post"]["qvel_post"] = self._hex("treatment-diff")

        def _mut_c(i, st):
            if i == 3:
                st["raw_physics"]["substeps"][1]["post"]["qpos_post"] = self._hex("control-diff")

        tr = self._mk_trace(mutate=_mut_t)
        cr = self._mk_trace(mutate=_mut_c)
        cmp_t = SM.compare_parity_traces(orig, tr)
        cmp_c = SM.compare_parity_traces(orig, cr)
        self.assertEqual((cmp_t["first_unequal_step"], cmp_t["first_unequal_substep"],
                          cmp_t["first_unequal_subphase"]), (11, 2, "post"))
        self.assertEqual(cmp_t["first_unequal_fields"], ["qvel_post"])
        self.assertTrue(cmp_t["prefix_equal"])
        self.assertTrue(cmp_t["pre_inputs_equal_at_first_split"])
        self.assertTrue(cmp_t["solver_evidence_valid"])
        self.assertEqual((cmp_c["first_unequal_step"], cmp_c["first_unequal_substep"],
                          cmp_c["first_unequal_subphase"]), (3, 1, "post"))
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        self.assertTrue(v["ok"])
        self.assertEqual(v["verdict"], "PASS")
        self.assertEqual(v["branch"], "controlled_parity_pass_with_repeated_raw_physics_split")
        self.assertFalse(v["literal_native_parity"])
        self.assertTrue(v["conditional_pass"])
        self.assertTrue(v["preserves_downstream_native_differences"])
        self.assertEqual(v["first_unequal_aux0_vs_aux1"]["step"], 11)
        self.assertEqual(v["first_unequal_aux0_vs_aux0_rep2"]["step"], 3)

    def test_solver_counters_only_diff_fails(self):
        orig = self._mk_trace()

        def _mut(i, st):
            if i == 2 and False:
                pass

        def _mut_solver_t(i, sidx, sol):
            if i == 2 and sidx == 1:
                sol["fields"]["nefc"]["sha256"] = self._hex("changed-nefc")

        def _mut_solver_c(i, sidx, sol):
            if i == 2 and sidx == 1:
                sol["fields"]["nefc"]["sha256"] = self._hex("changed-nefc-control")

        tr = self._mk_trace(mutate_solver=_mut_solver_t)
        cr = self._mk_trace(mutate_solver=_mut_solver_c)
        cmp_t = SM.compare_parity_traces(orig, tr)
        cmp_c = SM.compare_parity_traces(orig, cr)
        self.assertEqual(cmp_t["first_unequal_phase"], "raw_physics")
        self.assertEqual(cmp_t["first_unequal_fields"], ["solver.nefc"])
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"], "solver counters-only difference must never pass conditional")
        self.assertEqual(v["verdict"], "FAIL")
        self.assertNotEqual(v["branch"], "controlled_parity_pass_with_repeated_raw_physics_split")

    def test_qpos_post_split_without_valid_solver_evidence_fails(self):
        orig = self._mk_trace()

        def _mut_t(i, st):
            if i == 5:
                st["raw_physics"]["substeps"][1]["post"]["qpos_post"] = self._hex("diff")
                st["raw_physics"]["substeps"][1]["post"]["solver"]["ok"] = False
                st["raw_physics"]["substeps"][1]["post"]["solver"]["errors"] = ["read_error"]

        def _mut_c(i, st):
            if i == 5:
                st["raw_physics"]["substeps"][1]["post"]["qvel_post"] = self._hex("diff2")
                st["raw_physics"]["substeps"][1]["post"]["solver"]["ok"] = False

        cmp_t = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_t))
        cmp_c = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_c))
        self.assertFalse(cmp_t["solver_evidence_valid"])
        self.assertFalse(cmp_c["solver_evidence_valid"])
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"])
        self.assertEqual(v["verdict"], "FAIL")
        self.assertIn("solver", " ".join(v.get("reasons", []) + v.get("failures", [])).lower())

    def test_pre_substep_ctrl_divergence_and_pre_step_phases_fail(self):
        orig = self._mk_trace()
        # ctrl_pre differs before physics at substep 1 -> subphase pre, must FAIL even if control also diverges
        def _mut_t(i, st):
            if i == 4:
                st["raw_physics"]["substeps"][1]["pre"]["ctrl_pre"] = self._hex("diff-ctrl")

        def _mut_c(i, st):
            if i == 4:
                st["raw_physics"]["substeps"][1]["pre"]["ctrl_pre"] = self._hex("diff-ctrl-control")

        cmp_t = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_t))
        cmp_c = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_c))
        self.assertEqual(cmp_t["first_unequal_phase"], "raw_physics")
        self.assertEqual(cmp_t["first_unequal_subphase"], "pre")
        self.assertEqual(cmp_t["first_unequal_fields"], ["ctrl_pre"])
        self.assertFalse(cmp_t["pre_inputs_equal_at_first_split"])
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"])
        self.assertEqual(v["verdict"], "FAIL")

        cases = {
            "t0_pre_step": (0, "pre_step", "runner_obs"),
            "action": (4, "pre_step", "action_a_in"),
            "norm": (4, "pre_step", "norm_obs"),
            "sensor": (4, "post_env_step", "obs1"),
            "pre_physics_rng": (4, "pre_step", "pre_noise_rng"),
            "post_action_rng": (4, "pre_step", "post_action_rng"),
        }
        for name, (step, phase, field) in cases.items():
            with self.subTest(case=name):
                def _mt(i, st, step=step, phase=phase, field=field):
                    if i == step:
                        st[phase][field] = f"diff-{name}"

                def _mc(i, st, step=step, phase=phase, field=field):
                    if i == step:
                        st[phase][field] = f"diff-control-{name}"

                vt = SM.evaluate_parity_pair_verdict(
                    seed=42, integrity=True, t0=True, head=True, shared_replay=True,
                    sampling_isolation=True,
                    pair_treatment=SM.compare_parity_traces(orig, self._mk_trace(mutate=_mt)),
                    pair_control=SM.compare_parity_traces(orig, self._mk_trace(mutate=_mc)),
                    require_control_repeat=True,
                )
                self.assertFalse(vt["ok"], name)
                self.assertEqual(vt["verdict"], "FAIL")

    def test_decimation_mismatch_and_missing_substep_raw_fail(self):
        orig = self._mk_trace()

        def _short(i, st):
            if i == 1:
                st["raw_physics"]["substeps"] = st["raw_physics"]["substeps"][:3]
                st["raw_physics"]["substep_count"] = 3

        cmp_bad = SM.compare_parity_traces(orig, self._mk_trace(mutate=_short))
        self.assertFalse(cmp_bad["complete"])
        self.assertFalse(cmp_bad["raw_physics_isolated"])
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_bad,
            pair_control=SM.compare_parity_traces(orig, self._mk_trace()),
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"])

        def _no_raw(i, st):
            st["raw_physics"] = {}

        cmp_none = SM.compare_parity_traces(orig, self._mk_trace(mutate=_no_raw))
        self.assertFalse(cmp_none["complete"])
        self.assertFalse(cmp_none["raw_physics_isolated"])

    def test_unresolved_env_step_without_raw_physics_fails(self):
        orig = self._mk_trace()

        def _mut(i, st):
            if i == 2:
                st["raw_physics"]["substeps"][0]["post"]["qpos_post"] = self._hex("diff")

        fake_cmp = dict(SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut)))
        fake_cmp.update({"complete": True, "raw_physics_isolated": False})
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=fake_cmp,
            pair_control=SM.compare_parity_traces(orig, self._mk_trace(mutate=lambda i, st: st["raw_physics"]["substeps"][0]["post"].__setitem__("qpos_post", self._hex("d2")) if i == 2 else None)),
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"])
        self.assertTrue(any("unresolved_env_step" in x for x in v.get("reasons", []) + v.get("failures", [])))

    def test_sampling_head_missing_trace_integrity_t0_replay_failures(self):
        orig = self._mk_trace()

        def _mut(i, st):
            if i == 6:
                st["raw_physics"]["substeps"][2]["post"]["qpos_post"] = self._hex("diff")

        good_t = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut))
        good_c = SM.compare_parity_traces(orig, self._mk_trace(mutate=lambda i, st: st["raw_physics"]["substeps"][1]["post"].__setitem__("qvel_post", self._hex("d2")) if i == 2 else None))
        base = dict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True, sampling_isolation=True,
            pair_treatment=good_t, pair_control=good_c, require_control_repeat=True,
        )
        self.assertTrue(SM.evaluate_parity_pair_verdict(**base)["ok"])
        failures = {
            "integrity": {"integrity": {"ok": False}},
            "t0": {"t0": {"ok": False}},
            "head": {"head": {"ok": False}},
            "replay": {"shared_replay": {"ok": False}},
            "sampling": {"sampling_isolation": {"ok": False}},
        }
        for name, over in failures.items():
            with self.subTest(failure=name):
                kw = dict(base); kw.update(over)
                v = SM.evaluate_parity_pair_verdict(**kw)
                self.assertFalse(v["ok"])
                self.assertEqual(v["verdict"], "FAIL")
                self.assertEqual(v["branch"], "unconditional_failure")
        missing = self._mk_trace(drop_step=10)
        cmp_missing = SM.compare_parity_traces(orig, missing)
        self.assertFalse(cmp_missing["complete"])
        kw = dict(base); kw["pair_treatment"] = cmp_missing
        v_missing = SM.evaluate_parity_pair_verdict(**kw)
        self.assertFalse(v_missing["ok"])
        self.assertEqual(v_missing["verdict"], "FAIL")
        rev = self._mk_trace(reverse_order=True)
        self.assertFalse(SM.compare_parity_traces(orig, rev)["complete"])

        def _drop_field(i, st):
            if i == 0:
                st["post_env_step"].pop("stored_row", None)
        v_field = SM.compare_parity_traces(orig, self._mk_trace(mutate=_drop_field))
        self.assertFalse(v_field["complete"])
        self.assertTrue(any("stored_row" in x for x in v_field["missing_fields_B"]))

    def test_compare_parity_traces_phase_order_and_first_split(self):
        orig = self._mk_trace()

        def _pre(i, st):
            if i == 7:
                st["pre_step"]["norm_obs"] = "changed"

        def _raw(i, st):
            if i == 7:
                st["raw_physics"]["substeps"][3]["post"]["qpos_post"] = self._hex("changed")

        def _post(i, st):
            if i == 7:
                st["post_env_step"]["am_action"] = "changed"

        c_pre = SM.compare_parity_traces(orig, self._mk_trace(mutate=_pre))
        c_raw = SM.compare_parity_traces(orig, self._mk_trace(mutate=_raw))
        c_post = SM.compare_parity_traces(orig, self._mk_trace(mutate=_post))
        self.assertEqual((c_pre["first_unequal_step"], c_pre["first_unequal_phase"]), (7, "pre_step"))
        self.assertEqual(c_pre["first_unequal_fields"], ["norm_obs"])
        self.assertEqual((c_raw["first_unequal_step"], c_raw["first_unequal_phase"],
                          c_raw["first_unequal_substep"], c_raw["first_unequal_subphase"]),
                         (7, "raw_physics", 3, "post"))
        self.assertEqual(c_raw["first_unequal_fields"], ["qpos_post"])
        self.assertEqual((c_post["first_unequal_step"], c_post["first_unequal_phase"]), (7, "post_env_step"))
        self.assertEqual(c_post["first_unequal_fields"], ["am_action"])

    def test_as_torch_tensor_real_warpbridge_torcharray_interior_bit_nan_dict_and_unsupported(self):
        import types
        import warp as wp
        wp.init()
        from mjlab.sim.sim import Simulation
        from mjlab.sim.sim_data import WarpBridge, TorchArray

        base = torch.zeros((1024, 36), dtype=torch.float32)
        wpa = wp.from_torch(base)
        sim = Simulation.__new__(Simulation)  # real Simulation.data property
        sim._data_bridge = WarpBridge(types.SimpleNamespace(qpos=wpa))
        q = sim.data.qpos
        self.assertIsInstance(q, TorchArray)
        self.assertIs(SM._as_torch_tensor(q), q._tensor)
        self.assertIsInstance(SM._as_torch_tensor(wpa), torch.Tensor)
        self.assertIs(SM._finite_structured(q), True)

        def digest_proxy(proxy):
            return SM._digest_structured(proxy)

        d0 = digest_proxy(q)
        self.assertEqual(len(d0), 64)
        q[500, 10] = 1.0  # interior element change
        d1 = digest_proxy(q)
        self.assertNotEqual(d1, d0)
        # one-ULP / one-bit change
        one = torch.tensor(1.0, dtype=torch.float32)
        nxt = torch.nextafter(one, torch.tensor(2.0, dtype=torch.float32)).item()
        q[500, 10] = nxt
        d2 = digest_proxy(q)
        self.assertNotEqual(d2, d1)
        # NaN fails finite check and changes digest
        q[500, 10] = float("nan")
        self.assertIs(SM._finite_structured(q), False)
        d3 = digest_proxy(q)
        self.assertNotEqual(d3, d2)
        # direct tensor-like strict failures
        self.assertIs(SM._finite_structured(q._tensor), False)
        # 1-key dict hashing works and is value-sensitive
        dd0 = SM._digest_structured({"qpos": torch.tensor([1.0])})
        dd1 = SM._digest_structured({"qpos": torch.tensor([2.0])})
        self.assertEqual(len(dd0), 64)
        self.assertNotEqual(dd0, dd1)
        # unsupported objects raise TypeError (never fallback to str/repr or None)
        for bad in (object(), "not-a-tensor", 3.14, {"x": object()}, [object()]):
            with self.assertRaises(TypeError):
                SM._as_torch_tensor(bad) if not isinstance(bad, (dict, list)) else SM._digest_structured(bad)
        with self.assertRaises(TypeError):
            SM._finite_structured(object())
        with self.assertRaises(TypeError):
            SM._digest_structured(object())

    def _valid_schema_data(self, aux: float = 0.0):
        h = "ab" * 32
        empty = hashlib.sha256(b"").hexdigest()
        trainable = {"state": {"w": h}, "params_sha256": h, "param_count": 1}
        pol = {
            "state": {k: h for k in SM.BUFFER_ONLY_NORMALIZER_KEYS["pol_norm"]},
            "params_sha256": empty, "param_count": 0,
        }
        wm_in = {
            "state": {k: h for k in SM.BUFFER_ONLY_NORMALIZER_KEYS["wm_in_norm"]},
            "params_sha256": empty, "param_count": 0,
        }
        post_setup = {}
        for mk in SM.POST_SETUP_MODULES:
            if mk == "pol_norm":
                post_setup[mk] = copy.deepcopy(pol)
            elif mk == "wm_in_norm":
                post_setup[mk] = copy.deepcopy(wm_in)
            else:
                post_setup[mk] = copy.deepcopy(trainable)
        post_setup["height_head"] = None
        post_setup["actor_first_in_features"] = 469
        finite = {mk: True for mk in SM.POST_SETUP_MODULES}
        if aux > 0.0:
            post_setup["height_head"] = {
                "state": {k: h for k in SM.AUX_HEAD_KEYS},
                "params_sha256": h, "param_count": SM.AUX_HEAD_PARAM_COUNT,
            }
            finite["height_head"] = True
        return {
            "post_setup": post_setup,
            "post_setup_finite": finite,
            "post_setup_all_finite": True,
            "post_reset": {
                "qpos_sha256": h, "qvel_sha256": h, "qpos_shape": [1024, 36], "qvel_shape": [1024, 35],
                "episode_length_buf": h, "f": h, "phase": h, "origin": h, "clip_id": h,
                "assigned_motion_selection": h,
            },
            "post_reset_finite": {k: True for k in SM.POST_RESET_FINITE_KEYS},
            "post_reset_all_finite": True,
        }

    def test_post_setup_and_post_reset_schemas_production_shapes_and_negatives(self):
        h = "ab" * 32
        for aux in (0.0, 1.0):
            data = self._valid_schema_data(aux)
            self.assertEqual(SM.validate_post_setup_schema(data, aux), [], f"aux={aux}")
            self.assertEqual(SM.validate_post_reset_schema(data), [], f"aux={aux}")
        # actual v2 production parity JSONs at both weights pass with setup finite flags supplied
        v2_dir = ROOT / "artifacts/phase3b/T1_smoke/run_t1_smoke_v2"
        for aux, fname in ((0.0, "parity_s42_aux0.0.json"), (1.0, "parity_s42_aux1.0.json")):
            path = v2_dir / fname
            self.assertTrue(path.is_file(), f"missing production fixture {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            finite_keys = list(SM.POST_SETUP_MODULES) + (["height_head"] if aux > 0.0 else [])
            doc["post_setup_finite"] = {k: True for k in finite_keys}
            doc["post_setup_all_finite"] = True
            doc["post_reset_finite"] = {k: True for k in SM.POST_RESET_FINITE_KEYS}
            doc["post_reset_all_finite"] = True
            self.assertEqual(SM.validate_post_setup_schema(doc, aux), [], f"actual v2 aux={aux}")
            self.assertEqual(SM.validate_post_reset_schema(doc), [], f"actual v2 aux={aux}")
            # equal-but-nonfinite production shapes rejected by finite flags
            doc_bad = copy.deepcopy(doc)
            doc_bad["post_setup_finite"]["ac"] = False
            doc_bad["post_setup_all_finite"] = False
            self.assertTrue(SM.validate_post_setup_schema(doc_bad, aux))
        data = self._valid_schema_data(0.0)
        # missing buffer key rejected even if common to both children (schema validator is per child)
        for mk, key in (("pol_norm", "_mean"), ("wm_in_norm", "floor")):
            with self.subTest(missing_buffer=f"{mk}.{key}"):
                bad = copy.deepcopy(data)
                del bad["post_setup"][mk]["state"][key]
                errs = SM.validate_post_setup_schema(bad, 0.0)
                self.assertTrue(any(mk in e and "state_keys" in e for e in errs), errs)
        # buffer-only normalizer param_count must be 0 with empty params stream sha
        bad = copy.deepcopy(data)
        bad["post_setup"]["pol_norm"]["param_count"] = 1
        self.assertTrue(any("pol_norm:param_count" in e for e in SM.validate_post_setup_schema(bad, 0.0)))
        bad = copy.deepcopy(data)
        bad["post_setup"]["wm_in_norm"]["params_sha256"] = h
        self.assertTrue(any("wm_in_norm:params_sha256" in e for e in SM.validate_post_setup_schema(bad, 0.0)))
        # trainable modules must keep positive param_count
        bad = copy.deepcopy(data)
        bad["post_setup"]["wm"]["param_count"] = 0
        self.assertTrue(any("post_setup.wm:param_count" in e for e in SM.validate_post_setup_schema(bad, 0.0)))
        # missing module / finite false / post_reset missing / nonfinite
        bad = copy.deepcopy(data); bad["post_setup"].pop("wm")
        self.assertTrue(any("post_setup" in e for e in SM.validate_post_setup_schema(bad, 0.0)))
        bad = copy.deepcopy(data)
        bad["post_setup_finite"]["ac"] = False; bad["post_setup_all_finite"] = False
        self.assertTrue(SM.validate_post_setup_schema(bad, 0.0))
        bad = copy.deepcopy(data); bad["post_reset"].pop("qpos_sha256")
        self.assertTrue(SM.validate_post_reset_schema(bad))
        bad = copy.deepcopy(data)
        bad["post_reset_finite"]["qpos"] = False; bad["post_reset_all_finite"] = False
        self.assertTrue(SM.validate_post_reset_schema(bad))
        # D' head schema requires approved state keys/count exactly
        bad = self._valid_schema_data(1.0)
        bad["post_setup"]["height_head"]["param_count"] = 1
        self.assertTrue(SM.validate_post_setup_schema(bad, 1.0))

    def test_qacc_warmstart_pre_difference_and_missing_fail_conditional(self):
        orig = self._mk_trace()

        def _mut_t(i, st):
            if i == 2:
                st["raw_physics"]["substeps"][1]["pre"]["qacc_warmstart_pre"] = self._hex("qacc-diff")
                st["raw_physics"]["substeps"][1]["post"]["qvel_post"] = self._hex("qvel-post-diff")

        def _mut_c(i, st):
            if i == 2:
                st["raw_physics"]["substeps"][1]["pre"]["qacc_warmstart_pre"] = self._hex("qacc-diff-c")
                st["raw_physics"]["substeps"][1]["post"]["qvel_post"] = self._hex("qvel-post-diff-c")

        cmp_t = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_t))
        cmp_c = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_c))
        self.assertEqual(cmp_t["first_unequal_phase"], "raw_physics")
        self.assertEqual(cmp_t["first_unequal_subphase"], "pre")
        self.assertEqual(cmp_t["first_unequal_substep"], 1)
        self.assertEqual(cmp_t["first_unequal_fields"], ["qacc_warmstart_pre"])
        self.assertFalse(cmp_t["pre_inputs_equal_at_first_split"])
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"])
        self.assertNotEqual(v["branch"], "controlled_parity_pass_with_repeated_raw_physics_split")

        def _drop_qacc(i, st):
            if i == 0:
                st["raw_physics"]["substeps"][0]["pre"].pop("qacc_warmstart_pre", None)

        cmp_missing = SM.compare_parity_traces(orig, self._mk_trace(mutate=_drop_qacc))
        self.assertFalse(cmp_missing["complete"])
        self.assertFalse(cmp_missing["raw_physics_isolated"])
        self.assertTrue(any("qacc_warmstart_pre" in x for x in cmp_missing["missing_fields_B"]))
        v_missing = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_missing,
            pair_control=SM.compare_parity_traces(orig, self._mk_trace()),
            require_control_repeat=True,
        )
        self.assertFalse(v_missing["ok"])

    def test_malformed_split_digests_and_nonpost_or_range_fail(self):
        orig = self._mk_trace()

        def _mut_t(i, st):
            if i == 4:
                st["raw_physics"]["substeps"][1]["post"]["qpos_post"] = "treatment-diff"

        def _mut_c(i, st):
            if i == 4:
                st["raw_physics"]["substeps"][1]["post"]["qvel_post"] = "control-diff"

        cmp_t = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_t))
        cmp_c = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_c))
        self.assertFalse(cmp_t["complete"])
        self.assertFalse(cmp_c["complete"])
        self.assertFalse(cmp_t["raw_physics_isolated"])
        v = SM.evaluate_parity_pair_verdict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=cmp_t, pair_control=cmp_c,
            require_control_repeat=True,
        )
        self.assertFalse(v["ok"])
        self.assertNotEqual(v["branch"], "controlled_parity_pass_with_repeated_raw_physics_split")

        def _mut_pre_bad(i, st):
            if i == 4:
                st["raw_physics"]["substeps"][1]["pre"]["ctrl_pre"] = "not-a-valid-sha256"

        cmp_bad_pre = SM.compare_parity_traces(orig, self._mk_trace(mutate=_mut_pre_bad))
        self.assertFalse(cmp_bad_pre["complete"])
        self.assertTrue(any("malformed_digest" in e for e in cmp_bad_pre["errors"]))

        # Genuine distinct 64-hex split evidence passes, then explicit strictness rejects weakened dicts.
        good_t = SM.compare_parity_traces(orig, self._mk_trace(
            mutate=lambda i, st: st["raw_physics"]["substeps"][1]["post"].__setitem__("qpos_post", self._hex("qpos-t")) if i == 4 else None
        ))
        good_c = SM.compare_parity_traces(orig, self._mk_trace(
            mutate=lambda i, st: st["raw_physics"]["substeps"][1]["post"].__setitem__("qpos_post", self._hex("qpos-c")) if i == 3 else None
        ))
        base = dict(
            seed=42, integrity=True, t0=True, head=True, shared_replay=True,
            sampling_isolation=True, pair_treatment=good_t, pair_control=good_c,
            require_control_repeat=True,
        )
        self.assertTrue(SM.evaluate_parity_pair_verdict(**base)["ok"])
        bad_variants = {
            "subphase_none": {**good_t, "first_unequal_subphase": None},
            "subphase_pre": {**good_t, "first_unequal_subphase": "pre"},
            "substep_out_of_range": {**good_t, "first_unequal_substep": 4, "first_unequal_decimation": 4},
            "substep_negative": {**good_t, "first_unequal_substep": -1},
            "decimation_missing": {**good_t, "first_unequal_decimation": None},
            "fields_solver_only": {**good_t, "first_unequal_fields": ["solver.nefc"]},
            "malformed_values": {**good_t, "first_unequal_values_aux0_rep1": {"qpos_post": "treatment-diff", "qvel_post": self._hex("x")}},
        }
        bad_variants["pre_inputs_missing"] = {k: v for k, v in good_t.items() if k != "pre_inputs_equal_at_first_split"}
        bad_variants["pre_inputs_false"] = {**good_t, "pre_inputs_equal_at_first_split": False}
        for name, bad_pair in bad_variants.items():
            with self.subTest(variant=name):
                kw = dict(base); kw["pair_treatment"] = bad_pair
                vv = SM.evaluate_parity_pair_verdict(**kw)
                self.assertFalse(vv["ok"], name)
                self.assertNotEqual(vv["branch"], "controlled_parity_pass_with_repeated_raw_physics_split")

    def test_tracer_remove_raises_on_restore_and_binding_failure(self):
        import types as _types
        # restore exception must NOT be swallowed
        tr = SM._CollectTraceRecorder(_types.SimpleNamespace(), _types.SimpleNamespace(), n_steps=1)
        h = _types.SimpleNamespace(fn=lambda: 1)
        old = h.fn
        restore = tr._patch_attr(h, "fn", lambda: 2, "holder.fn")
        self.assertIsNot(h.fn, old)
        tr._restores = [("holder.fn", lambda: (_ for _ in ()).throw(OSError("restore boom")))]
        with self.assertRaises(RuntimeError) as ctx:
            tr.remove()
        self.assertIn("restore_failed:holder.fn", str(ctx.exception))
        self.assertIn("OSError", str(ctx.exception))
        # restoration that leaves the wrong binding must be caught by explicit verification
        tr2 = SM._CollectTraceRecorder(_types.SimpleNamespace(), _types.SimpleNamespace(), n_steps=1)
        h2 = _types.SimpleNamespace(fn=lambda: 1)
        old2 = h2.fn
        tr2._patch_attr(h2, "fn", lambda: 2, "holder2.fn")
        tr2._restores = [("holder2.fn", lambda: setattr(h2, "fn", lambda: 999))]
        with self.assertRaises(RuntimeError) as ctx2:
            tr2.remove()
        self.assertIn("binding_not_restored:holder2.fn", str(ctx2.exception))

    def test_snapshot_save_load_manifest_checksum_and_restore_cpu(self):
        class FakeSpec:
            channels = 1; height = 4; width = 4; skip = 1; max_delay = 0
            obs_slice = slice(0, 16); recon_clean = True
            shape = (1, 4, 4); frame_shape = (4, 4); flat_dim = 16; history_back = 0

        class FakeBuffer:
            def __init__(self, T, N, device="cpu", depth_spec=None, depth_offsets=True):
                self.T = T; self.N = N; self.device = torch.device(device)
                self.depth_spec = depth_spec
                self.data = {
                    "s": torch.zeros(T, N, 3, dtype=torch.float32),
                    "f": torch.zeros(T, N, dtype=torch.long),
                    "depth_frame": torch.zeros(T, N, 4, 4, dtype=torch.uint8),
                }
                self.ptr = 0; self.size = 0; self._version = 0; self._cw_cache = None
                self.depth_offsets = torch.tensor([0], dtype=torch.long) if depth_offsets else None
                self.depth_history_back = 0; self.history_back = 3
                self.window_keys = ("s", "s1", "a"); self.start_keys = ("s",); self.hist_keys = ("s",)

            def _row(self, age):
                return (self.ptr - self.size + age) % self.T

        buf = FakeBuffer(8, 2, depth_spec=FakeSpec())
        buf.ptr = 6; buf.size = 5; buf._version = 11
        for i in range(5):
            row = buf._row(torch.tensor(i))
            buf.data["s"][row] = torch.arange(6, dtype=torch.float32).reshape(2, 3) + i * 10.0
            buf.data["f"][row] = i + 100
            buf.data["depth_frame"][row] = (i + 1) % 256
        native_rng = SM._capture_rng_full()
        try:
            with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
                td = Path(td)
                info = SM.save_pre_sample_snapshot(
                    buf, td, seed=42, run_id="suite_run", profile="smoke", producer_pid=4321,
                )
                self.assertTrue(Path(info["pt_path"]).is_file())
                self.assertTrue(Path(info["manifest_path"]).is_file())
                payload, manifest = SM.load_pre_sample_snapshot(
                    Path(info["pt_path"]), Path(info["manifest_path"]),
                    expected_run_id="suite_run", expected_seed=42, expected_profile="smoke", expected_producer_pid=4321,
                )
                self.assertEqual(payload["buffer"]["data"]["s"].shape, (5, 2, 3))
                self.assertEqual(payload["buffer"]["data"]["f"].shape, (5, 2))
                self.assertEqual(payload["buffer"]["data"]["depth_frame"].shape, (5, 2, 4, 4))
                self.assertEqual(set(payload["buffer"]["data"]), set(buf.data))
                self.assertEqual(payload["buffer"]["size"], 5)
                self.assertEqual(payload["buffer"]["capacity"], 8)
                self.assertEqual(payload["buffer"]["ptr"], 6)
                self.assertEqual(payload["buffer"]["row_mapping"], [1, 2, 3, 4, 5])
                self.assertEqual(manifest["snapshot_sha256"], SM.sha256_file(Path(info["pt_path"])))
                self.assertEqual(manifest["producer_pid"], 4321)
                self.assertEqual(manifest["manifest_sha256"], SM._canonical_manifest_digest(manifest))
                self.assertEqual(manifest["window_keys"], ["s", "s1", "a"])
                self.assertEqual(manifest["depth_spec"], payload["buffer"]["depth_spec"])
                self.assertTrue(SM._is_hex64(manifest["depth_offsets_sha256"]))
                clone, restore_info = SM._new_buffer_copy_from_snapshot(buf, payload)
                self.assertTrue(restore_info["buffer_digest_match"])
                self.assertTrue(restore_info.get("compact_valid_rows_only"))
                self.assertEqual((clone.ptr, clone.size, clone.T), (6, 5, 8))
                rows_src = buf._row(torch.arange(5))
                self.assertTrue(torch.equal(clone.data["s"], buf.data["s"][rows_src]))
                self.assertTrue(torch.equal(clone.data["f"], buf.data["f"][rows_src]))
                self.assertTrue(torch.equal(clone.data["depth_frame"], buf.data["depth_frame"][rows_src]))
                self.assertTrue(torch.equal(clone.depth_offsets, buf.depth_offsets))
                self.assertIsNot(clone.depth_offsets, buf.depth_offsets)
                self.assertTrue(torch.equal(clone._row(torch.arange(5)), torch.arange(5)))
                # RNG restore verifies producer digest
                torch.manual_seed(999); np.random.seed(999)
                SM._restore_snapshot_rng_and_verify(payload, manifest)
                self.assertEqual(SM.hash_rng_state(), payload["rng_digest"])
                for bad in (dict(expected_seed=43), dict(expected_producer_pid=999), dict(expected_run_id="other"),
                            dict(expected_profile="probe")):
                    with self.assertRaises(ValueError):
                        SM.load_pre_sample_snapshot(Path(info["pt_path"]), Path(info["manifest_path"]), **bad)
                # tampered manifest checksum
                bad_man = dict(manifest); bad_man["seed"] = 43
                with self.assertRaises(ValueError):
                    SM.verify_snapshot_manifest(bad_man, Path(info["pt_path"]))
                # manifest window_keys tampered WITH recomputed checksum -> payload mismatch rejected
                bad_w = dict(manifest); bad_w["window_keys"] = ["s", "s1", "a", "extra"]
                bad_w["manifest_sha256"] = SM._canonical_manifest_digest(bad_w)
                bad_w_path = td / "bad_manifest.json"
                bad_w_path.write_text(json.dumps(bad_w), encoding="utf-8")
                with self.assertRaises(ValueError):
                    SM.load_pre_sample_snapshot(Path(info["pt_path"]), bad_w_path)
                # tampered payload bytes
                pt = Path(info["pt_path"]); orig_bytes = pt.read_bytes()
                pt.write_bytes(orig_bytes + b"corrupt")
                with self.assertRaises(ValueError):
                    SM.load_pre_sample_snapshot(pt, Path(info["manifest_path"]))
                pt.write_bytes(orig_bytes)
                # absent depth metadata rejected before snapshot/sampling
                for kwargs in (dict(depth_spec=None), dict(depth_offsets=False)):
                    bad_buf = FakeBuffer(8, 2, depth_spec=FakeSpec() if kwargs.get("depth_spec", "x") is not None else None,
                                         depth_offsets=kwargs.get("depth_offsets", True))
                    with self.assertRaises(ValueError):
                        SM.save_pre_sample_snapshot(bad_buf, td / "x", seed=42, run_id="r", profile="smoke", producer_pid=1)
        finally:
            SM._restore_rng_full(native_rng)

    def test_sampling_suite_exact_keys_weight_and_depth_metadata(self):
        class FakeSpec:
            recon_clean = True
        class FakeSamplingBuffer:
            window_keys = ("s", "s1", "a", "done")
            def __init__(self, *, depth_spec=True, depth_offsets=True, drop_weight=False, drop_key=None, drop_depth_key=None):
                self.device = torch.device("cpu"); self.N = 2; self.T = 8; self.ptr = 4; self.size = 4
                self._version = 1; self._cw_cache = None
                self.depth_spec = FakeSpec() if depth_spec else None
                self.depth_offsets = torch.tensor([0], dtype=torch.long) if depth_offsets else None
                self.window_keys = list(self.window_keys)
                self.data = {
                    "s": torch.zeros(8, 2, 59), "s1": torch.zeros(8, 2, 59), "a": torch.zeros(8, 2, 3),
                    "done": torch.zeros(8, 2, dtype=torch.bool),
                    "depth_frame": torch.zeros(8, 2, 4, 4, dtype=torch.uint8),
                    "depth1_frame": torch.zeros(8, 2, 4, 4, dtype=torch.uint8),
                    "depth_delay": torch.zeros(8, 2, dtype=torch.uint8),
                    "depth_clean": torch.zeros(8, 2, 4, 4, dtype=torch.uint8),
                    "depth1_clean": torch.zeros(8, 2, 4, 4, dtype=torch.uint8),
                }
                if drop_depth_key:
                    self.data.pop(drop_depth_key)
                self.drop_weight = drop_weight; self.drop_key = drop_key; self.sample_called = 0
            def _row(self, age): return (self.ptr - self.size + age) % self.T
            def complete_window_tables(self, k):
                return (torch.arange(8), torch.tensor([0, 4]), torch.tensor([1, 1]),
                        torch.tensor([1.0, 1.0]), True)
            def sample_complete_windows(self, B, k):
                self.sample_called += 1
                w = {key: torch.zeros(B, k, 59) for key in self.window_keys if key != "done"}
                w["done"] = torch.zeros(B, k, dtype=torch.bool)
                w["a"] = torch.zeros(B, k, 3)
                w["mask"] = torch.ones(B, k); w["env"] = torch.arange(B)
                w["age0"] = torch.zeros(B, dtype=torch.long); w["weight"] = torch.ones(B)
                if self.drop_weight:
                    w.pop("weight")
                if self.drop_key:
                    w.pop(self.drop_key)
                return w
            def window_depths(self, age0, env, k, Bz, Br):
                return (torch.ones(Bz, 1, 2, 2), torch.ones(Bz, k, 1, 2, 2),
                        torch.ones(Br, 1, 2, 2), torch.ones(Br, 1, 2, 2))
        cfg = {"wm_window": 1, "wm_batch": 2, "latent_windows": 2, "latent_recon_images": 2}
        ok_buf = FakeSamplingBuffer()
        res = SM._perform_sampling_suite(ok_buf, cfg)
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertIn("weight", res["expected_sample_keys"])
        self.assertEqual(res["window_keys"], sorted(ok_buf.window_keys))
        self.assertIn("weight", res["sample_field_names"])
        self.assertIn("weight", res["sample"])
        for label, buf_kw, expect_err in (
            ("missing_weight", dict(drop_weight=True), "missing_returned_fields"),
            ("missing_window_key", dict(drop_key="done"), "missing_returned_fields"),
            ("missing_depth_spec", dict(depth_spec=False), "missing_depth_spec_metadata"),
            ("missing_depth_offsets", dict(depth_offsets=False), "missing_depth_offsets_metadata"),
            ("missing_depth_buffer_key", dict(drop_depth_key="depth_frame"), "missing_depth_buffer_keys"),
        ):
            with self.subTest(case=label):
                b = FakeSamplingBuffer(**buf_kw)
                r = SM._perform_sampling_suite(b, cfg)
                self.assertFalse(r["ok"], label)
                self.assertTrue(any(expect_err in e for e in r.get("errors", [])), r.get("errors"))
                if label in ("missing_depth_spec", "missing_depth_offsets", "missing_depth_buffer_key"):
                    self.assertEqual(b.sample_called, 0, "must reject absent depth metadata before sampling")

    def test_full_64_step_replay_catches_step_ge_4_divergence_and_final_buffers(self):
        class Norm(nn.Module):
            def __init__(self, d=3):
                super().__init__()
                self.register_buffer("_mean", torch.zeros(1, d))
                self.register_buffer("_var", torch.ones(1, d))
                self.register_buffer("_std", torch.ones(1, d))
                self.register_buffer("count", torch.tensor(0))
                self.eps = 0.01; self.until = None
            def forward(self, x):
                return (x - self._mean) / (torch.sqrt(self._var) + self.eps)
            def update(self, x):
                cx = x.shape[0]; self.count += cx; rate = cx / self.count
                vx = torch.var(x, dim=0, unbiased=False, keepdim=True)
                mx = torch.mean(x, dim=0, keepdim=True)
                dm = mx - self._mean
                self._mean += rate * dm
                self._var += rate * (vx - self._var + dm * (mx - self._mean))
                self._std = torch.sqrt(self._var)
        class AC(nn.Module):
            def __init__(self):
                super().__init__(); self.actor = nn.Linear(3, 2)
            def act_inference(self, obs):
                return self.actor(obs)
        class R:
            def __init__(self):
                self.pol_norm = Norm(3); self.ac = AC(); self.wm = types.SimpleNamespace(in_norm=Norm(5))
                self.action_noise_std = 0.1; self.device = "cpu"
        torch.manual_seed(7)
        r_base = R()
        initial_pol = SM._snapshot_state_dict(r_base.pol_norm)
        initial_wm = SM._snapshot_state_dict(r_base.wm.in_norm)
        torch.manual_seed(11)
        initial_rng = SM._capture_rng_full()
        # Build 64 ordered records with full per-step pre-noise RNG states.
        records = []
        for i in range(64):
            torch.manual_seed(5000 + i)
            pre_rng = SM._capture_rng_full()
            torch.manual_seed(9000 + i)
            records.append({
                "step": i,
                "obs_in": torch.randn(4, 3), "wm_in": torch.randn(4, 5),
                "action_a_in": torch.randn(4, 2), "pre_noise_rng_full": pre_rng,
            })
        # Producer native trace values from the same initial state/RNG/input sequence.
        r_prod = copy.deepcopy(r_base)
        SM._load_state_dict_cpu(r_prod.pol_norm, initial_pol)
        SM._load_state_dict_cpu(r_prod.wm.in_norm, initial_wm)
        SM._restore_rng_full(initial_rng)
        exp_steps = []
        with torch.no_grad():
            for i, rec in enumerate(records):
                r_prod.pol_norm.update(rec["obs_in"])
                norm_out = r_prod.pol_norm(rec["obs_in"])
                a_mean = r_prod.ac.act_inference(norm_out)
                SM._restore_rng_full(rec["pre_noise_rng_full"])
                noisy = torch.clamp(a_mean + 0.1 * torch.randn_like(a_mean), -20.0, 20.0)
                rng_after = SM.hash_rng_state()
                r_prod.wm.in_norm.update(rec["wm_in"])
                exp_steps.append({
                    "step": i,
                    "norm_obs": SM._digest_structured(norm_out),
                    "ac_inference_out": SM._digest_structured(a_mean),
                    "action_a_in": SM._digest_structured(noisy),
                    "post_action_rng": rng_after,
                    "pol_norm_state_end": SM.hash_module(r_prod.pol_norm)["state"],
                    "wm_in_norm_state_end": SM.hash_module(r_prod.wm.in_norm)["state"],
                })
        expected = {
            "steps": exp_steps,
            "initial_pol_norm_state_sha256": SM._digest_structured(initial_pol),
            "initial_wm_in_norm_state_sha256": SM._digest_structured(initial_wm),
            "initial_rng_digest": SM._digest_rng_full(initial_rng),
        }
        payload = {
            "records": records, "initial_pol_norm_state": initial_pol,
            "initial_wm_in_norm_state": initial_wm, "initial_rng": initial_rng,
            "initial_rng_digest": SM._digest_rng_full(initial_rng),
        }
        r_probe = copy.deepcopy(r_base)
        res = SM._run_shared_replay(r_probe, payload, expected=expected)
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertEqual(res["n_records"], 64)
        self.assertTrue(res["full_64_coverage"])
        self.assertTrue(res["expected_match"])
        self.assertTrue(res["final_buffers_match_expected"])
        self.assertTrue(res["native_rng_restored"] and res["native_norm_state_unchanged"])
        # A divergence at step 10 (>=4) must be caught, not just steps 0..3.
        payload_bad = dict(payload)
        recs_bad = copy.deepcopy(records)
        recs_bad[10]["obs_in"] = recs_bad[10]["obs_in"].clone()
        recs_bad[10]["obs_in"][0, 0] += 0.5
        payload_bad["records"] = recs_bad
        res_bad = SM._run_shared_replay(copy.deepcopy(r_base), payload_bad, expected=expected)
        self.assertFalse(res_bad["ok"])
        self.assertIn(10, res_bad["mismatch_steps"])
        self.assertFalse(res_bad["expected_match"])
        # Reject shorter-than-64 packs
        short = dict(payload)
        short["records"] = records[:4]
        res_short = SM._run_shared_replay(copy.deepcopy(r_base), short, expected=expected)
        self.assertFalse(res_short["ok"])
        self.assertFalse(res_short["full_64_coverage"])

    def test_canonical_timing_batch_digest_matching(self):
        class Mdp:
            def normalize_xi(self, xi):
                return xi * 1.0
        class R:
            def __init__(self):
                self.mdp = Mdp()
            def xi_of(self, env, dyn):
                return torch.stack([env.float(), dyn.float()], dim=-1)
        r = R()
        w = {
            "env": torch.tensor([0, 1]), "xi_dyn": torch.zeros(2, 3), "s": torch.ones(2, 1, 4),
            "a": torch.ones(2, 1, 2), "a_prev": torch.zeros(2, 1, 2), "s1": torch.ones(2, 1, 4),
            "contact": torch.zeros(2, 1, 2), "mask": torch.ones(2, 1),
        }
        raw = {"w": w, "d0": torch.ones(2, 1, 1, 2, 2), "d1": torch.ones(2, 1, 1, 2, 2),
               "ri": torch.ones(2, 1, 1, 2, 2), "rt": torch.ones(2, 1, 1, 2, 2)}
        x1 = SM._build_canonical_timing_inputs(r, raw)
        x2 = SM._build_canonical_timing_inputs(r, raw)
        d1 = SM._steady_timing_batch_digest(x1)
        d2 = SM._steady_timing_batch_digest(x2)
        self.assertEqual(d1, d2)
        self.assertTrue(SM._is_hex64(d1))
        raw2 = dict(raw)
        raw2["w"] = dict(w); raw2["w"]["s"] = w["s"].clone(); raw2["w"]["s"][0, 0, 1] += 1.0
        x3 = SM._build_canonical_timing_inputs(r, raw2)
        self.assertNotEqual(SM._steady_timing_batch_digest(x3), d1)
        # xi_n is part of the timing digest
        raw3 = dict(raw); raw3["w"] = dict(w); raw3["w"]["xi_dyn"] = w["xi_dyn"].clone(); raw3["w"]["xi_dyn"][0, 0] = 2.0
        x4 = SM._build_canonical_timing_inputs(r, raw3)
        self.assertNotEqual(SM._steady_timing_batch_digest(x4), d1)

class TestProbeCudaGraphPolicyFix(unittest.TestCase):
    def test_profile_locks_formal_smoke_reject_false_probe_accepts_false(self):
        base = {"P1B_EXPECTED_ENVS": "1024", "P2A_EXPECTED_WM_BATCH": "1024",
                "P2A_EXPECTED_PI_BATCH": "1024", "P1B_EXPECTED_MAX_ITERS": "2000"}
        smoke_env = {"P1B_EXPECTED_ENVS": "1024", "P2A_EXPECTED_WM_BATCH": "1024",
                     "P2A_EXPECTED_PI_BATCH": "1024", "P1B_EXPECTED_MAX_ITERS": "15"}
        probe_env = {"P1B_EXPECTED_ENVS": "128", "P2A_EXPECTED_WM_BATCH": "128",
                     "P2A_EXPECTED_PI_BATCH": "128", "P1B_EXPECTED_MAX_ITERS": "15",
                     "P2A_EXPECTED_SEED": "42", "P2A_EXPECTED_CUDA_GRAPH_POLICY": "0"}
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            td = Path(td)
            formal = _load_hook_module(td / "formal", profile="formal", extra_env=base)
            self.assertIs(formal.HOOK_PROFILE_LOCKS["formal"]["cuda_graph_policy"], True)
            self.assertEqual(formal.HOOK_PROFILE_LOCKS["formal"]["cuda_graph_wm"], (True,))
            self.assertEqual(formal.HOOK_PROFILE_LOCKS["formal"]["envs"], 1024)
            _, mism = formal._profile_lock_errors()
            self.assertEqual(mism, {})
            formal_bad = _load_hook_module(td / "formal_bad", profile="formal", extra_env={**base, "P2A_EXPECTED_CUDA_GRAPH_POLICY": "0"})
            self.assertIs(formal_bad.EXPECTED_CUDA_GRAPH_POLICY, False)
            _, mism_fb = formal_bad._profile_lock_errors()
            self.assertIn("P2A_EXPECTED_CUDA_GRAPH_POLICY", mism_fb)

            smoke = _load_hook_module(td / "smoke", profile="smoke", extra_env=smoke_env)
            self.assertIs(smoke.HOOK_PROFILE_LOCKS["smoke"]["cuda_graph_policy"], True)
            self.assertEqual(smoke.HOOK_PROFILE_LOCKS["smoke"]["cuda_graph_wm"], (True,))
            self.assertEqual(smoke.HOOK_PROFILE_LOCKS["smoke"]["envs"], 1024)
            _, mism_s = smoke._profile_lock_errors()
            self.assertEqual(mism_s, {})
            smoke_bad = _load_hook_module(td / "smoke_bad", profile="smoke", extra_env={**smoke_env, "P2A_EXPECTED_CUDA_GRAPH_POLICY": "0"})
            _, mism_sb = smoke_bad._profile_lock_errors()
            self.assertIn("P2A_EXPECTED_CUDA_GRAPH_POLICY", mism_sb)

            probe = _load_hook_module(td / "probe", profile="probe", extra_env=probe_env)
            self.assertIs(probe.HOOK_PROFILE_LOCKS["probe"]["cuda_graph_policy"], False)
            self.assertEqual(probe.HOOK_PROFILE_LOCKS["probe"]["cuda_graph_wm"], (True, False))
            self.assertIs(probe.EXPECTED_CUDA_GRAPH_POLICY, False)
            _, mism_p = probe._profile_lock_errors()
            self.assertEqual(mism_p, {})
            probe_bad = _load_hook_module(td / "probe_bad", profile="probe", extra_env={**probe_env, "P2A_EXPECTED_CUDA_GRAPH_POLICY": "1"})
            _, mism_pb = probe_bad._profile_lock_errors()
            self.assertIn("P2A_EXPECTED_CUDA_GRAPH_POLICY", mism_pb)

    def test_probe_check_policy_graph_options_and_build_validation(self):
        from instinct_mj.rl.acp.runner import ACPRunner
        class FakeRunner(ACPRunner):
            pass
        base_cfg = {
            "cuda_graph_policy": False,
            "contact_source": "reference", "term_source": "analytic",
            "wmres_cut": False, "wmres_cap_clips": "",
            "imagine_ref_replay_eps": 0.0, "imagine_link_hazard_eps": 0.0, "abpt_one_step_weight": 0.0,
            "checkpoint_imagination": False, "wm_ref_contacts": False, "wm_contact_feedback": False,
            "no_critic": False,
        }
        for cwm in (True, False):
            with self.subTest(cuda_graph_wm=cwm):
                obj = object.__new__(FakeRunner)
                obj.cfg = dict(base_cfg, cuda_graph_wm=cwm)
                obj.planner = None
                # policy graph is disabled; the option checker must accept both WM modes when enabled/legacy
                if cwm:
                    FakeRunner.check_policy_graph_options(obj)  # no raise
                else:
                    with self.assertRaises(ValueError):
                        FakeRunner.check_policy_graph_options(obj)  # policy graph itself incompatible with eager WM
        with self.assertRaises(ValueError):
            SM.build_env_and_runner(
                seed=42, aux_weight=1.0, num_envs=128, cuda_graph_wm=False, cuda_graph_policy=True,
            )

    def test_probe_child_env_expected_policy_and_build_env_runner_wiring(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            td = Path(td)
            env_probe = SM._child_env(1.0, td / "p", hook=True, seed=42, profile="probe", envs=128, max_iters=15)
            self.assertEqual(env_probe["P2A_EXPECTED_CUDA_GRAPH_POLICY"], "0")
            env_smoke = SM._child_env(1.0, td / "s", hook=True, seed=42, profile="smoke", envs=1024, max_iters=15)
            self.assertEqual(env_smoke["P2A_EXPECTED_CUDA_GRAPH_POLICY"], "1")
            env_formal = SM._child_env(1.0, td / "f", hook=True, seed=42, profile="formal", envs=1024, max_iters=15)
            self.assertEqual(env_formal["P2A_EXPECTED_CUDA_GRAPH_POLICY"], "1")

            class _Agent:
                def __init__(self):
                    pass
                def to_dict(self):
                    return dict(vars(self))
            class _Cfg:
                def __init__(self):
                    self.scene = types.SimpleNamespace(num_envs=0)
            class _Env:
                def __init__(self, cfg=None, device=None):
                    self.cfg = cfg
            class _Vec:
                def __init__(self, env, policy_group=None, critic_group=None):
                    self.env = env
                    self.unwrapped = env
            class _Runner:
                def __init__(self, vec, cfg, log_dir, device):
                    self.cfg = cfg
                    self.vec = vec

            def _loaders():
                return (
                    lambda task: _Cfg(),
                    lambda task: _Env,
                    lambda task: _Agent(),
                    lambda task: _Runner,
                    _Vec,
                )
            with mock.patch.object(SM, "load_env_cfg_and_classes", side_effect=_loaders):
                for cwm, cgp in ((True, False), (False, False), (True, True)):
                    _env, _vec, runner, _agent = SM.build_env_and_runner(
                        seed=42, aux_weight=1.0, num_envs=128,
                        cuda_graph_wm=cwm, cuda_graph_policy=cgp,
                    )
                    self.assertEqual(runner.cfg["cuda_graph_wm"], cwm)
                    self.assertEqual(runner.cfg["cuda_graph_policy"], cgp)
                with self.assertRaises(ValueError):
                    SM.build_env_and_runner(
                        seed=42, aux_weight=1.0, num_envs=128,
                        cuda_graph_wm=False, cuda_graph_policy=True,
                    )

    def test_probe_two_runner_hook_instance_hooks_g_then_e(self):
        with tempfile.TemporaryDirectory(dir=str(TEST_TMP)) as td:
            td = Path(td)
            mod = _load_hook_module(td, profile="probe", extra_env={"P2A_EXPECTED_CUDA_GRAPH_POLICY": "0"})
            class _Cap:
                def __init__(self):
                    self.warmup_left = 0; self.num_captures = 0; self.graph = None; self.inputs = {}
                def __call__(self, x):
                    self.num_captures += 1
                    return {"loss": torch.tensor(1.0), "e_last": torch.zeros(2), "bce": torch.tensor(0.1)}
            g = types.SimpleNamespace(_captured_wm=_Cap())
            orig_wm_err = lambda *a, **k: (None, (torch.tensor(0.5),))
            e = types.SimpleNamespace(_captured_wm=None, wm_err=orig_wm_err)
            mod._install_instance_hooks(g)
            self.assertIsInstance(g._captured_wm, mod._CapturedWMWrapper)
            self.assertEqual(mod.STATE["m2_capture_path"], "captured_wm")
            # second runner e in same probe process must also get its own eager wm_err hook
            mod._install_instance_hooks(e)
            self.assertIsNone(e._captured_wm)
            self.assertIsNot(e.wm_err, orig_wm_err)
            self.assertEqual(mod.STATE["m2_capture_path"], "eager_wm_err")
            # both hooks remain independently active; reinstall is idempotent per runner
            g_wrapper = g._captured_wm
            e_wrapper = e.wm_err
            mod._install_instance_hooks(g)
            mod._install_instance_hooks(e)
            self.assertIs(g._captured_wm, g_wrapper)
            self.assertIs(e.wm_err, e_wrapper)
            g_out = g._captured_wm({})
            self.assertIn("e_last", g_out)
            e_out = e.wm_err()
            self.assertEqual(float(e_out[1][0].item()), 0.5)
            self.assertEqual(int(mod.STATE["graph_stats"]["calls"]), 1)
            self.assertIs(mod.HOOK_PROFILE_LOCKS["probe"]["cuda_graph_policy"], False)


class TestGraphSyncFix(unittest.TestCase):
    def _make_runner_pair(self):
        from instinct_mj.rl.acp.optim import MuonAdam

        class Norm(nn.Module):
            def __init__(self, d=4):
                super().__init__()
                self.register_buffer("_mean", torch.zeros(1, d))
                self.register_buffer("_std", torch.ones(1, d))
                self.register_buffer("_var", torch.ones(1, d))
                self.register_buffer("count", torch.tensor(0))
                self.register_buffer("passthrough", torch.zeros(d, dtype=torch.bool), persistent=False)
            def forward(self, x):
                return (x - self._mean) / (self._std + 0.1)

        class WM(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(4, 4), nn.ELU(), nn.Linear(4, 4), nn.ELU(), nn.Linear(4, 2))
                self.register_buffer("z_mean", torch.zeros(4))
                self.register_buffer("z_std", torch.ones(4))
                self.register_buffer("dz_std", torch.ones(4))
                self.in_norm = Norm(4)

        class R:
            def __init__(self):
                self.wm_modules = [WM()]
                self.pol_norm = Norm(4)
                self.opt_wm = MuonAdam(self.wm_modules, 1e-3)

        def make():
            torch.manual_seed(1234)
            return R()
        return make(), make()

    def test_copy_runner_full_state_post_step_deep_copy_and_child_graph_contract(self):
        import inspect
        src, dst = self._make_runner_pair()
        # initial dst/src snapshots equal (same seed)
        init_cmp = SM._compare_state(SM._snapshot_runner_state(src), SM._snapshot_runner_state(dst), atol=0.0, rtol=0.0)
        self.assertTrue(init_cmp["ok"])
        # Run one real optimizer step on src: populates Adam exp_avg/exp_avg_sq/step, Muon momentum_buffer, grads.
        x = torch.randn(3, 4)
        loss = src.wm_modules[0].net(x).square().mean()
        loss.backward()
        src.opt_wm.step()
        # Update normalizer buffers + module buffers so non-param state differs as well.
        with torch.no_grad():
            src.wm_modules[0].z_mean.add_(0.25)
            src.wm_modules[0].z_std.mul_(1.25)
            src.wm_modules[0].dz_std.add_(0.125)
            src.wm_modules[0].in_norm.mean.add_(0.5) if hasattr(src.wm_modules[0].in_norm, "mean") else None
            src.wm_modules[0].in_norm._mean.add_(0.5)
            src.wm_modules[0].in_norm._std.mul_(1.1)
            src.pol_norm._mean.add_(0.75)
            src.pol_norm.count.add_(7)
            src.wm_modules[0].in_norm.count.add_(3)
            src.wm_modules[0].in_norm.passthrough.fill_(True)
        # confirm Adam + Muon state populated
        self.assertTrue(len(src.opt_wm.adam.state) > 0)
        self.assertTrue(len(src.opt_wm.muon.state) > 0)
        self.assertTrue(any(st.get("exp_avg") is not None for st in src.opt_wm.adam.state.values()))
        self.assertTrue(any(st.get("momentum_buffer") is not None for st in src.opt_wm.muon.state.values()))
        self.assertTrue(any(st.get("step") is not None for st in src.opt_wm.adam.state.values()))
        # record dst pointer addresses before copy (copy must preserve dst objects/pointers)
        dst_refs_before = {k: int(v.data_ptr()) for k, v in SM._iter_state_refs(dst).items()}
        covered_before = set(dst_refs_before)
        SM._copy_runner_full_state(dst, src)
        snap_src = SM._snapshot_runner_state(src)
        snap_dst = SM._snapshot_runner_state(dst)
        cmp0 = SM._compare_state(snap_src, snap_dst, atol=0.0, rtol=0.0)
        self.assertTrue(cmp0["ok"], cmp0)
        self.assertEqual(cmp0["max_abs_diff"], 0.0)
        self.assertEqual(cmp0["missing"], [])
        self.assertGreaterEqual(cmp0["n_tensors"], 12)
        # all pre-existing dst param/buffer pointers preserved (only newly created grads/opt states may be new)
        dst_refs_after = {k: int(v.data_ptr()) for k, v in SM._iter_state_refs(dst).items()}
        for k in covered_before:
            if k in dst_refs_after and ("grad:" not in k) and ("opt:" not in k):
                self.assertEqual(dst_refs_after[k], dst_refs_before[k], f"dst address changed for {k}")
        # optimizer state is keyed by DST parameter objects, not src parameter objects
        dst_params = [p for m in dst.wm_modules for p in m.parameters()]
        src_params = [p for m in src.wm_modules for p in m.parameters()]
        dst_param_ids = {id(p) for p in dst_params}
        src_param_ids = {id(p) for p in src_params}
        for sub in ("adam", "muon"):
            so = getattr(src.opt_wm, sub); do = getattr(dst.opt_wm, sub)
            if so is None:
                continue
            for st_key in do.state:
                self.assertIn(id(st_key), dst_param_ids, f"{sub} state keyed by non-dst parameter")
                self.assertNotIn(id(st_key), src_param_ids)
        # no storage aliasing: representative params/buffers/grads/opt state tensors differ
        sp0 = src.wm_modules[0].net[0].weight; dp0 = dst.wm_modules[0].net[0].weight
        self.assertNotEqual(sp0.data_ptr(), dp0.data_ptr())
        self.assertIsNot(src.pol_norm._mean, dst.pol_norm._mean)
        src_grad = src.wm_modules[0].net[0].weight.grad
        dst_grad = dst.wm_modules[0].net[0].weight.grad
        self.assertIsNotNone(src_grad); self.assertIsNotNone(dst_grad)
        self.assertNotEqual(src_grad.data_ptr(), dst_grad.data_ptr())
        s_adam = next(iter(src.opt_wm.adam.state.values()))
        d_adam = next(iter(dst.opt_wm.adam.state.values()))
        for k in ("exp_avg", "exp_avg_sq"):
            self.assertNotEqual(s_adam[k].data_ptr(), d_adam[k].data_ptr())
        s_muon = next(iter(src.opt_wm.muon.state.values()))
        d_muon = next(iter(dst.opt_wm.muon.state.values()))
        self.assertNotEqual(s_muon["momentum_buffer"].data_ptr(), d_muon["momentum_buffer"].data_ptr())
        baseline_dst = {k: v.detach().clone() for k, v in snap_dst.items()}
        # mutate ALL src state after copy; dst must remain bitwise identical to baseline
        with torch.no_grad():
            sp0.add_(0.37)
            src.wm_modules[0].z_mean.add_(9.0)
            src.wm_modules[0].z_std.add_(4.0)
            src.wm_modules[0].in_norm._mean.add_(2.0)
            src.pol_norm._mean.add_(3.0)
            src.wm_modules[0].in_norm.passthrough.zero_()
            src_grad.add_(5.0)
            s_adam["exp_avg"].add_(6.0)
            s_adam["exp_avg_sq"].add_(7.0)
            s_adam["step"].add_(8)
            s_muon["momentum_buffer"].add_(9.0)
        post_dst = SM._snapshot_runner_state(dst)
        cmp_after = SM._compare_state(baseline_dst, post_dst, atol=0.0, rtol=0.0)
        self.assertTrue(cmp_after["ok"], cmp_after)
        self.assertEqual(cmp_after["max_abs_diff"], 0.0)
        # and src actually changed (check catches mutations)
        cmp_src_changed = SM._compare_state(snap_src, SM._snapshot_runner_state(src), atol=0.0, rtol=0.0)
        self.assertFalse(cmp_src_changed["ok"])

        # child_graph source contract: per-call resync of ONLY e, exact (atol=0/rtol=0) pre-step on all calls,
        # call7 restores both g and e from pre6 snapshot, scope advertises per_call_eager_resync_to_graph_pre_step,
        # and parent Check3 requires exact zero.
        src_graph = inspect.getsource(SM.child_graph)
        self.assertIn('"per_call_eager_resync_to_graph_pre_step": True', src_graph)
        self.assertNotIn("_copy_runner_full_state(g, e)", src_graph)
        self.assertGreaterEqual(src_graph.count("_copy_runner_full_state(e, g)"), 2)  # initial + per-call
        self.assertIn("if call_idx <= 6:", src_graph)
        self.assertIn("_compare_state(pre_g, pre_e, atol=0.0, rtol=0.0)", src_graph)
        self.assertNotIn("atol=(0.0 if call_idx == 1 else atol)", src_graph)
        self.assertIn("pre_state_exact_zero", src_graph)
        self.assertIn('_apply_snapshot_inplace(g, pre6_snap["g"])', src_graph)
        self.assertIn('_apply_snapshot_inplace(e, pre6_snap["e"])', src_graph)
        src_graph_parent = inspect.getsource(SM.run_all)
        self.assertIn("per_call_eager_resync_to_graph_pre_step", src_graph_parent)
        self.assertIn("pre_step_state_exact_zero", src_graph_parent)

        # simulated 6-call resync + call7 restore loop: exact pre-step parity every call and g pointers untouched
        g, e = self._make_runner_pair()
        g_ptrs0 = {k: int(v.data_ptr()) for k, v in SM._iter_state_refs(g).items()}
        pre6 = None
        for call in range(1, 7):
            SM._copy_runner_full_state(e, g)
            self.assertTrue(SM._compare_state(SM._snapshot_runner_state(g), SM._snapshot_runner_state(e),
                                              atol=0.0, rtol=0.0)["ok"])
            if call == 6:
                pre6 = {"g": SM._snapshot_runner_state(g), "e": SM._snapshot_runner_state(e)}
        self.assertTrue(SM._compare_state(pre6["g"], pre6["e"], atol=0.0, rtol=0.0)["ok"])
        # restore both in place for call7
        rinfo_g = SM._apply_snapshot_inplace(g, pre6["g"])
        rinfo_e = SM._apply_snapshot_inplace(e, pre6["e"])
        self.assertTrue(rinfo_g["ptrs_preserved"] and rinfo_g["all_restored_exact"])
        self.assertTrue(rinfo_e["ptrs_preserved"] and rinfo_e["all_restored_exact"])
        self.assertTrue(SM._compare_state(SM._snapshot_runner_state(g), SM._snapshot_runner_state(e),
                                          atol=0.0, rtol=0.0)["ok"])
        # g data_ptr addresses never changed by any e-sync (snapshot refs are same before/after copy)
        g_ptrs1 = {k: int(v.data_ptr()) for k, v in SM._iter_state_refs(g).items()}
        self.assertEqual(g_ptrs0, g_ptrs1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
