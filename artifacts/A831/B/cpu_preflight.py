#!/usr/bin/env python3
"""CPU-only preflight and regression evidence for the A831 sampling hook.

Must be run with CUDA_VISIBLE_DEVICES="" (it refuses otherwise).  Writes only
under artifacts/A831/B/ and spawns child processes with a clean environment
(no P1TRAIN_/P1BENCH_/P1CAPTURE vars, no H0 hook on PYTHONPATH).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/gpufree-data/ACP")
B_DIR = ROOT / "artifacts/A831/B"
HOOK_DIR = B_DIR / "hook"
TESTS_DIR = B_DIR / "tests"
EVID_DIR = B_DIR / "evidence"
H0_DIR = ROOT / "experiments/phase1/H0_S1_HeightMap_Seed42"
H0_PARAMS = H0_DIR / "logs/instinct_rl/g1AcpTrackV1/2026-12-21_16-40-22_g1AcpTrackV1_supermimic/params"
H0_ENV_SHA = "816151e76f57345850721daf57b2ad2325590784745c2752fb94ecc0941b25f5"
H0_AGENT_SHA = "89a6edf6a5c797051e23f09eace1341d7a9ff17f1acd5c3fb1000b9604515c76"
DATASET = ROOT / "datasets/raw/unitree_g1_parkour_94201b8e"
META_SHA = "8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(repo: Path, *args) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def clean_env(passive_dir: Path, counters: str = "1", force_hook: bool = True) -> dict:
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE")):
            continue
        env[k] = v
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HOME"] = str(ROOT / "tmp/home")
    env["ACP_DATASET"] = str(DATASET)
    env["A831_PASSIVE_DIR"] = str(passive_dir)
    env["A831_COUNTERS"] = counters
    if force_hook:
        env["A831_FORCE_HOOK"] = "1"
    else:
        env.pop("A831_FORCE_HOOK", None)
    pp = [str(HOOK_DIR)]
    for p in env.get("PYTHONPATH", "").split(":"):
        if p and "p1train_hook" not in p and "p1bench_hook" not in p and str(HOOK_DIR) not in pp:
            pp.append(p)
    env["PYTHONPATH"] = ":".join(pp)
    env.pop("A831_H0_PARAMS_DIR", None)
    return env


def run(cmd, env, timeout=600):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
    return {
        "cmd": cmd,
        "exitcode": p.returncode,
        "wall_s": time.time() - t0,
        "stdout_tail": p.stdout[-4000:],
        "stderr_tail": p.stderr[-4000:],
    }


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, allow_nan=False)
    os.replace(tmp, path)


def main() -> int:
    res = {"ok": False, "ts": time.time(), "checks": {}}
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print("REFUSE: run with CUDA_VISIBLE_DEVICES=''")
        return 2
    import torch

    if torch.cuda.is_available():
        print("REFUSE: CUDA appears available")
        return 2
    for k in list(os.environ):
        if k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE")):
            print(f"REFUSE: inherited hook env {k}")
            return 2
    EVID_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- environment / provenance ----------------
    prov = {
        "prefix": sys.prefix,
        "prefix_ok": str(Path(sys.prefix).resolve()) == str(ROOT / ".conda/acp"),
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "instinct_mj_head": git(ROOT / "InstinctMJ", "rev-parse", "HEAD"),
        "instinct_mj_clean": git(ROOT / "InstinctMJ", "status", "--porcelain") == "",
        "mjlab_head": git(ROOT / "mjlab", "rev-parse", "HEAD"),
        "mjlab_clean": git(ROOT / "mjlab", "status", "--porcelain") == "",
        "disk_free_gib": shutil.disk_usage(ROOT).free / 2**30,
        "h0_env_sha256": sha256_file(H0_PARAMS / "env.yaml"),
        "h0_agent_sha256": sha256_file(H0_PARAMS / "agent.yaml"),
        "h0_weights_sha256": {
            f"model_{n}.pt": sha256_file(next(H0_DIR.rglob(f"model_{n}.pt"))) for n in (3000, 30000)
        },
        "metadata_raw_sha256": sha256_file(DATASET / "metadata.yaml"),
        "hook_files": {
            "hook/a831_lock.py": sha256_file(HOOK_DIR / "a831_lock.py"),
            "hook/sitecustomize.py": sha256_file(HOOK_DIR / "sitecustomize.py"),
            "cpu_preflight.py": sha256_file(B_DIR / "cpu_preflight.py"),
            "tests/hook_selftest.py": sha256_file(TESTS_DIR / "hook_selftest.py"),
            "tests/parity_worker.py": sha256_file(TESTS_DIR / "parity_worker.py"),
            "tests/failure_worker.py": sha256_file(TESTS_DIR / "failure_worker.py"),
            "tests/user_code_probe.py": sha256_file(TESTS_DIR / "user_code_probe.py"),
            "a831_launch.py": sha256_file(B_DIR / "a831_launch.py"),
            "monitor_a831.py": sha256_file(B_DIR / "monitor_a831.py"),
            "tests/monitor_selftest.py": sha256_file(TESTS_DIR / "monitor_selftest.py"),
            "tests/budget_stop_selftest.py": sha256_file(TESTS_DIR / "budget_stop_selftest.py"),
        },
    }
    res["provenance"] = prov
    if not (
        prov["prefix_ok"]
        and prov["instinct_mj_head"].startswith("bfe11a7")
        and prov["instinct_mj_clean"]
        and prov["mjlab_head"].startswith("ffdc192")
        and prov["mjlab_clean"]
        and prov["h0_env_sha256"] == H0_ENV_SHA
        and prov["h0_agent_sha256"] == H0_AGENT_SHA
        and prov["metadata_raw_sha256"] == META_SHA
        and prov["disk_free_gib"] >= 5.0
    ):
        atomic_json(EVID_DIR / "cpu_preflight.json", res)
        print("FAILED provenance checks")
        return 3

    # ---------------- dataset / mapping / H0 config diff ----------------
    import yaml

    meta = yaml.safe_load(open(DATASET / "metadata.yaml", encoding="utf-8"))
    m831 = meta["motion_files"][831]
    terrain_ids = [int(t["terrain_id"]) for t in meta["terrains"]]
    spec = importlib.util.spec_from_file_location("d_lock_oracle", ROOT / "artifacts/A831/D/lock_oracle.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    lengths = D.runtime_lengths()
    import numpy as np

    with np.load(DATASET / m831["motion_file"], allow_pickle=True) as z:
        orig_frames = int(z["joint_pos"].shape[0])
        orig_fps = float(np.asarray(z["framerate"]).item())
    mapping = {
        "motion_files": len(meta["motion_files"]),
        "terrains": len(meta["terrains"]),
        "total_frames": int(meta.get("total_frames", -1)),
        "clip_831": {
            "index": 831,
            "motion_file": m831["motion_file"],
            "name": Path(m831["motion_file"]).stem,
            "terrain_id": int(m831["terrain_id"]),
            "terrain_index": terrain_ids.index(int(m831["terrain_id"])),
            "terrain_file": meta["terrains"][terrain_ids.index(int(m831["terrain_id"]))]["terrain_file"],
            "runtime_frames": int(lengths[831]),
            "original_frames": orig_frames,
            "original_fps": orig_fps,
        },
        "runtime_lengths_sum": int(lengths.sum()),
        "reference_table_kept": len(lengths) == 863 and len(meta["terrains"]) == 815,
    }
    res["dataset_mapping"] = mapping
    if not (mapping["motion_files"] == 863 and mapping["terrains"] == 815 and mapping["clip_831"]["terrain_id"] == 1045
            and mapping["clip_831"]["name"] == "box_jump_on_180_001__A361" and mapping["clip_831"]["runtime_frames"] == 217):
        atomic_json(EVID_DIR / "cpu_preflight.json", res)
        print("FAILED mapping checks")
        return 3

    # ---------------- A831 expected config vs H0 saved params ----------------
    os.environ["HOME"] = str(ROOT / "tmp/home")
    os.environ["ACP_DATASET"] = str(DATASET)
    import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1

    buf_cfg = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
    buf_cfg.path = str(DATASET)
    buf_cfg.metadata_yaml = str(DATASET / "metadata.yaml")
    from instinct_mj.tasks.registry import load_env_cfg, load_instinct_rl_cfg
    from instinct_mj.utils.dict import class_to_dict

    env_cfg = load_env_cfg("Instinct-ACP-Track-G1-v1", play=False)
    agent_cfg = load_instinct_rl_cfg("Instinct-ACP-Track-G1-v1")
    env_cfg.scene.num_envs = 2048
    env_cfg.seed = 42
    env_cfg.scene.terrain.num_envs = 2048
    env_cfg.scene.terrain.env_spacing = env_cfg.scene.env_spacing
    agent_cfg.max_iterations = 3000

    def canon(o):
        return yaml.safe_load(yaml.safe_dump(o, sort_keys=True))

    def diff_rec(a, b, path=""):
        out = []
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a:
                    if b.get(k) is None:
                        continue
                    out.append({"path": f"{path}/{k}", "a831": "<MISSING>", "h0": b.get(k)})
                elif k not in b:
                    out.append({"path": f"{path}/{k}", "a831": a.get(k), "h0": "<MISSING>"})
                else:
                    out.extend(diff_rec(a[k], b[k], f"{path}/{k}"))
            return out
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return [{"path": f"{path}.len", "a831": len(a), "h0": len(b)}]
            for i, (x, y) in enumerate(zip(a, b)):
                out.extend(diff_rec(x, y, f"{path}[{i}]"))
            return out
        if type(a) is not type(b):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
                if float(a) == float(b):
                    return []
            return [{"path": path, "a831": a, "h0": b}]
        if a != b:
            return [{"path": path, "a831": a, "h0": b}]
        return []

    h0_env = yaml.safe_load(open(H0_PARAMS / "env.yaml", encoding="utf-8"))
    h0_agent = yaml.safe_load(open(H0_PARAMS / "agent.yaml", encoding="utf-8"))
    env_diffs = diff_rec(canon(class_to_dict(env_cfg)), h0_env)
    agent_diffs = diff_rec(canon(agent_cfg.to_dict()), h0_agent)
    allowed_agent, unexpected_agent = [], []
    for d in agent_diffs:
        if d["path"] == "/max_iterations" and d["a831"] == 3000 and d["h0"] == 30000:
            d["reason"] = "authorized total iterations 3000 (H0 was 30000)"
            allowed_agent.append(d)
        elif d["path"] == "/run_name":
            d["reason"] = "runtime run_name only (depends on CUDA_VISIBLE_DEVICES presence; permitted by V9)"
            allowed_agent.append(d)
        else:
            unexpected_agent.append(d)
    config_diff = {
        "ts": time.time(),
        "task": "Instinct-ACP-Track-G1-v1",
        "h0_params_dir": str(H0_PARAMS),
        "h0_env_sha256": prov["h0_env_sha256"],
        "h0_agent_sha256": prov["h0_agent_sha256"],
        "authorized_cli_overrides_vs_H0": {"--agent.max-iterations": 3000, "H0": 30000},
        "runtime_env_mutations_applied_for_cpu_comparison": [
            "scene.num_envs=2048 (--num-envs)",
            "scene.seed=42 (run_train cfg.env.seed=seed)",
            "scene.terrain.num_envs=2048 and scene.terrain.env_spacing=scene.env_spacing (Scene construction)",
        ],
        "env_diff_count": len(env_diffs),
        "env_diffs": env_diffs[:50],
        "agent_diff_count": len(unexpected_agent),
        "agent_allowed_diffs": allowed_agent,
        "agent_unexpected_diffs": unexpected_agent[:50],
        "config_equivalence_ok": len(env_diffs) == 0 and len(unexpected_agent) == 0,
        "runtime_check": "hook _verify_runtime_config verifies self.cfg + class_to_dict(runner.unwrapped.cfg) against H0 saved yaml hashes at setup_training before warmup collection",
    }
    atomic_json(EVID_DIR / "config_diff.json", config_diff)
    res["config_diff"] = {k: config_diff[k] for k in ("env_diff_count", "agent_diff_count", "agent_allowed_diffs", "config_equivalence_ok")}
    if not config_diff["config_equivalence_ok"]:
        atomic_json(EVID_DIR / "cpu_preflight.json", res)
        print("FAILED config diff checks")
        return 3

    # ---------------- partition probabilities ----------------
    part = {
        "ts": time.time(),
        "clip": {"id": 831, "name": "box_jump_on_180_001__A361", "terrain_id": 1045, "runtime_frames": 217},
        "full_table": {"motion_files": 863, "terrains": 815, "bins": 7973},
        "locked_bins": {
            "indices": [7819, 7820, 7821, 7822],
            "first_frames": [0, 50, 100, 150],
            "sizes": [50, 50, 50, 66],
            "legal_start_frames": [0, 215],
        },
        "mixture": {"explore_uniform": 0.5, "low_return_focus": 0.4, "historical_effort": 0.1},
        "initial_probability": {
            "per_active_bin": 0.25,
            "components_per_bin": {"uniform": 0.5 / 4, "focus": 0.4 * 0.25, "keep": 0.1 * 0.25},
            "outside_bins": 0.0,
        },
        "rules": {
            "initial_p": "0.25 on each of the four 831 bins, exactly 0 on all other 7969 bins",
            "focus": "softmax(-25 * V[831_bins] / v_max) over the four 831 bins only",
            "keep": "effort[831_bins] / sum(effort[831_bins]) (sum of squared focus history), four bins only",
            "uniform": "0.5 / 4 per active bin",
            "writeback": "motion_weights[831] = sum(p[7819:7823]) ~ 1, exact 0 elsewhere",
            "bootstrap_clip_end": "mean V over the four 831 bins (A decision; not the all-7973 mean)",
            "start_frame": "bin uniform in [first, first+size), four bins equal 0.25 initially -> expected 0-19 10%, 20-39 10%, 40-49 5%, 50+ 75%, frame0 0.5%",
            "sampling_call": "original full-863 torch.multinomial call kept; any sampled id != 831 stops the run immediately (no rewrite)",
        },
        "expected_initial_start_shares": {"0-19": 0.1, "20-39": 0.1, "40-49": 0.05, "50+": 0.75, "frame0": 0.005},
    }
    atomic_json(EVID_DIR / "partition_probabilities.json", part)
    res["partition_probabilities_written"] = True

    # ---------------- hook selftest subprocess ----------------
    selftest_dir = EVID_DIR / "selftest"
    if selftest_dir.exists():
        shutil.rmtree(selftest_dir)
    selftest_dir.mkdir(parents=True)
    r_self = run(
        [sys.executable, str(TESTS_DIR / "hook_selftest.py"), "--out", str(selftest_dir / "selftest.json")],
        clean_env(selftest_dir),
        timeout=600,
    )
    selftest_json = load_json(selftest_dir / "selftest.json") or {}
    res["checks"]["hook_selftest"] = {
        "exitcode": r_self["exitcode"],
        "wall_s": r_self["wall_s"],
        "ok": bool(selftest_json.get("ok")),
        "stderr_tail": r_self["stderr_tail"][-500:],
        "out": str(selftest_dir / "selftest.json"),
    }

    # ---------------- budget stop (pre-collect save) selftest ----------------
    bstop_dir = EVID_DIR / "budget_stop_selftest"
    if bstop_dir.exists():
        shutil.rmtree(bstop_dir)
    bstop_dir.mkdir(parents=True)
    r_bstop = run(
        [sys.executable, str(TESTS_DIR / "budget_stop_selftest.py"), "--out", str(bstop_dir / "budget_stop_selftest.json")],
        clean_env(bstop_dir),
        timeout=300,
    )
    bstop_json = load_json(bstop_dir / "budget_stop_selftest.json") or {}
    res["checks"]["budget_stop_selftest"] = {
        "ok": bool(bstop_json.get("ok")),
        "exitcode": r_bstop["exitcode"],
        "wall_s": r_bstop["wall_s"],
        "out": str(bstop_dir / "budget_stop_selftest.json"),
        "stderr_tail": r_bstop["stderr_tail"][-800:],
    }

    # ---------------- counter on/off parity ----------------
    parity = {}
    for tag, counters in (("on", "1"), ("off", "0")):
        d = EVID_DIR / "parity" / tag
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        r = run(
            [sys.executable, str(TESTS_DIR / "parity_worker.py"), "--out", str(d / "out.json")],
            clean_env(d, counters=counters),
            timeout=600,
        )
        parity[tag] = {"exitcode": r["exitcode"], "wall_s": r["wall_s"], "out": load_json(d / "out.json"), "dir": str(d)}
    on = parity["on"]["out"] or {}
    off = parity["off"]["out"] or {}
    keys = [k for k in on if k != "counters_enabled"]
    p_diff = {k: {"on": on.get(k), "off": off.get(k)} for k in keys if on.get(k) != off.get(k)}
    parity_check = {
        "ok": parity["on"]["exitcode"] == 0 and parity["off"]["exitcode"] == 0 and bool(on) and bool(off) and not p_diff,
        "counters_on": on.get("counters_enabled"),
        "counters_off": off.get("counters_enabled"),
        "compared_keys": keys,
        "differences": p_diff,
        "hashes": {k: on.get(k) for k in ("frames_hash", "hist_hash", "weights_hash", "selection_hash", "next_rand_hash", "rng_state_after_starts", "rng_state_after_drive", "rng_state_after_sample")},
    }
    atomic_json(EVID_DIR / "parity" / "parity_check.json", parity_check)
    res["checks"]["rng_parity_counters_on_off"] = {"ok": parity_check["ok"], "differences": len(p_diff), "hashes": parity_check["hashes"]}

    # ---------------- fault injection ----------------
    failures = {
        "other_clip_sample": {"must_exit_nonzero": True, "alert_code": "other_clip_sampled"},
        "writeback_bad": {"must_exit_nonzero": True, "alert_code": "writeback_bin_p_outside"},
        "nonfinite_collect": {"must_exit_nonzero": True, "alert_code": "nonfinite_collect"},
        "other_clip_collect": {"must_exit_nonzero": True, "alert_code": "other_clip_collect"},
        "wm_bad_clip": {"must_exit_nonzero": True, "alert_code": "other_clip_wm_window"},
        "legal_origins_bad": {"must_exit_nonzero": True, "alert_code": "other_clip_origins"},
        "wm_skip_streak": {"must_exit_nonzero": True, "alert_code": "no_valid_wm_window_streak"},
        "missing_target": {"must_exit_nonzero": True, "alert_code": None},
    }
    fault_results = {}
    for mode, exp in failures.items():
        d = EVID_DIR / "fault_injection" / mode
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        r = run([sys.executable, str(TESTS_DIR / "failure_worker.py"), mode], clean_env(d), timeout=300)
        alert = load_json(d / "ALERT.json")
        code = alert.get("code") if isinstance(alert, dict) else None
        fault_results[mode] = {
            "exitcode": r["exitcode"],
            "nonzero": r["exitcode"] != 0,
            "alert_code": code,
            "alert_matches": (exp["alert_code"] is None) or (code == exp["alert_code"]),
            "triggered": "FAILURE_NOT_TRIGGERED" not in r["stdout_tail"],
            "wall_s": r["wall_s"],
        }
    # sitecustomize install failure: passive dir points at a file -> must exit non-zero before user code
    d = EVID_DIR / "fault_injection" / "sitecustomize_install_failure"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    blocker = d / "passive_is_a_file"
    blocker.write_text("x", encoding="utf-8")
    env_fail = clean_env(blocker)
    r_site = run([sys.executable, str(TESTS_DIR / "user_code_probe.py")], env_fail, timeout=120)
    fault_results["sitecustomize_install_failure"] = {
        "exitcode": r_site["exitcode"],
        "nonzero": r_site["exitcode"] != 0,
        "user_code_not_executed": "USER_CODE_EXECUTED" not in r_site["stdout_tail"],
        "stderr_tail": r_site["stderr_tail"][-300:],
    }
    atomic_json(EVID_DIR / "fault_injection" / "fault_injection_summary.json", fault_results)
    fault_ok = all(
        v.get("nonzero", False) and v.get("alert_matches", True) and v.get("triggered", True)
        for k, v in fault_results.items()
    ) and fault_results["sitecustomize_install_failure"]["user_code_not_executed"]
    res["checks"]["fault_injection"] = {"ok": bool(fault_ok), "results": fault_results}

    # ---------------- monitor unit test ----------------
    mon_dir = EVID_DIR / "monitor_selftest"
    if mon_dir.exists():
        shutil.rmtree(mon_dir)
    mon_dir.mkdir(parents=True)
    r_mon = run([sys.executable, str(TESTS_DIR / "monitor_selftest.py"), "--dir", str(mon_dir)], clean_env(mon_dir, force_hook=False), timeout=180)
    mon_json = load_json(mon_dir / "monitor_selftest.json") or {}
    res["checks"]["monitor_selftest"] = {"ok": bool(mon_json.get("ok")), "exitcode": r_mon["exitcode"], "checks": mon_json.get("checks"), "wall_s": r_mon["wall_s"]}
    if not res["checks"]["monitor_selftest"]["ok"]:
        res["checks"]["monitor_selftest"]["stderr_tail"] = r_mon["stderr_tail"][-1000:]

    # ---------------- launcher dry-run / auth refusal / lock conflict ----------------
    import fcntl

    ldir = EVID_DIR / "launcher"
    if ldir.exists():
        shutil.rmtree(ldir)
    (ldir / "run").mkdir(parents=True)
    exp_default = ROOT / "experiments/phase1/A831_S1_HeightMap_Seed42"
    exp_existed_before = exp_default.exists()
    env_l = clean_env(ldir / "unused", force_hook=False)
    r_dry = run(
        [sys.executable, str(B_DIR / "a831_launch.py"), "--evidence-dir", str(ldir / "run"), "--lock-file", str(ldir / "run/test.lock")],
        env_l,
        timeout=180,
    )
    dry_rep = load_json(ldir / "run/launch_check.json") or load_json(ldir / "run/launch_refused.json") or {}
    # auth refusal
    (ldir / "exec").mkdir()
    r_noauth = run(
        [sys.executable, str(B_DIR / "a831_launch.py"), "--execute", "--evidence-dir", str(ldir / "exec"),
         "--experiment-dir", str(ldir / "exec_exp"), "--lock-file", str(ldir / "exec/test.lock")],
        env_l,
        timeout=180,
    )
    noauth_rep = load_json(ldir / "exec/launch_refused.json") or {}
    # lock conflict: hold flock in this process while launching
    lock_path = ldir / "run/held.lock"
    lf = open(lock_path, "a+", encoding="utf-8")
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    r_lock = run(
        [sys.executable, str(B_DIR / "a831_launch.py"), "--evidence-dir", str(ldir / "run"), "--lock-file", str(lock_path)],
        env_l,
        timeout=180,
    )
    lf.close()
    launcher_check = {
        "dry_run": {
            "exitcode": r_dry["exitcode"],
            "ready": bool(dry_rep.get("ready")),
            "errors": dry_rep.get("errors"),
            "command": (dry_rep.get("info") or {}).get("command"),
            "budget": (dry_rep.get("info") or {}).get("budget"),
            "experiment_dir_not_created": (not exp_existed_before) and (not exp_default.exists()) and not (ldir / "run/exp").exists(),
        },
        "execute_without_authorization_refused": {
            "exitcode": r_noauth["exitcode"],
            "errors": noauth_rep.get("errors", []),
            "experiment_dir_not_created": not (ldir / "exec_exp").exists(),
        },
        "lock_conflict_refused": {"exitcode": r_lock["exitcode"], "stdout": r_lock["stdout_tail"][-300:]},
    }
    launcher_ok = (
        launcher_check["dry_run"]["exitcode"] == 0
        and launcher_check["dry_run"]["ready"]
        and launcher_check["dry_run"]["command"][:3] == [sys.executable, "-u", "-m"]
        and "--agent.max-iterations" in launcher_check["dry_run"]["command"]
        and launcher_check["dry_run"]["command"][launcher_check["dry_run"]["command"].index("--agent.max-iterations") + 1] == "3000"
        and launcher_check["dry_run"]["budget"]["gpu_wall_limit_s"] == 9360.0
        and launcher_check["dry_run"]["budget"]["eval_reserve_s"] == 1200.0
        and launcher_check["dry_run"]["budget"].get("budget_stop_margin_s") == 60.0
        and launcher_check["dry_run"]["budget"].get("soft_stop_threshold_s") == 8100.0
        and launcher_check["dry_run"]["experiment_dir_not_created"]
        and launcher_check["execute_without_authorization_refused"]["exitcode"] != 0
        and any("authorized-by-a" in str(e) for e in launcher_check["execute_without_authorization_refused"]["errors"])
        and launcher_check["execute_without_authorization_refused"]["experiment_dir_not_created"]
        and launcher_check["lock_conflict_refused"]["exitcode"] == 2
    )
    atomic_json(ldir / "launcher_check.json", launcher_check)
    res["checks"]["launcher_dry_run_refusals"] = {"ok": bool(launcher_ok), **launcher_check}

    # ---------------- final checks ----------------
    # H0 files untouched and upstream clean
    prov2 = {
        "h0_env_sha256": sha256_file(H0_PARAMS / "env.yaml"),
        "h0_agent_sha256": sha256_file(H0_PARAMS / "agent.yaml"),
        "instinct_mj_clean": git(ROOT / "InstinctMJ", "status", "--porcelain") == "",
        "mjlab_clean": git(ROOT / "mjlab", "status", "--porcelain") == "",
    }
    res["checks"]["no_upstream_h0_changes"] = {
        "ok": (
            prov2["h0_env_sha256"] == H0_ENV_SHA
            and prov2["h0_agent_sha256"] == H0_AGENT_SHA
            and prov2["instinct_mj_clean"]
            and prov2["mjlab_clean"]
        ),
        **prov2,
    }
    res["ok"] = bool(
        res["checks"]["hook_selftest"]["ok"]
        and res["checks"]["rng_parity_counters_on_off"]["ok"]
        and res["checks"]["fault_injection"]["ok"]
        and res["checks"]["no_upstream_h0_changes"]["ok"]
        and res["checks"]["monitor_selftest"]["ok"]
        and res["checks"]["launcher_dry_run_refusals"]["ok"]
        and config_diff["config_equivalence_ok"]
    )
    res["summary"] = {
        "sampling_lock": "pass" if res["checks"]["hook_selftest"]["ok"] else "fail",
        "budget_stop_save": "pass" if res["checks"]["budget_stop_selftest"]["ok"] else "fail",
        "rng_parity": "pass" if res["checks"]["rng_parity_counters_on_off"]["ok"] else "fail",
        "fault_injection": "pass" if res["checks"]["fault_injection"]["ok"] else "fail",
        "monitor_selftest": "pass" if res["checks"]["monitor_selftest"]["ok"] else "fail",
        "launcher": "pass" if res["checks"]["launcher_dry_run_refusals"]["ok"] else "fail",
        "config_diff": "pass" if config_diff["config_equivalence_ok"] else "fail",
        "gpu_used": False,
    }
    atomic_json(EVID_DIR / "cpu_preflight.json", res)
    print(json.dumps({"ok": res["ok"], "summary": res["summary"], "out": str(EVID_DIR / "cpu_preflight.json")}, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
