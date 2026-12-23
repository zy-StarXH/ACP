#!/usr/bin/env python3
"""CPU-only self-check for the A831 evaluation entry (E role).

Runs with CUDA_VISIBLE_DEVICES="" and never imports the simulator or starts an
evaluation. It verifies upstream hashes, the reversible passive patch, the
lossless metadata-cache hook (on a tiny synthetic module using the real
metadata.yaml), selection/argv/seed/plan, training-hook isolation, the state
gate, hard process-group timeout, capture-schema reuse, and the output
validator (on a clearly-labelled synthetic fixture, not real eval data).

Writes only under artifacts/A831/E/.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MUJOCO_GL"] = "disable"
sys.dont_write_bytecode = True

E_DIR = Path(__file__).resolve().parent
ROOT = Path("/root/gpufree-data/ACP")
SELFTEST = E_DIR / "selftest"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    SELFTEST.mkdir(parents=True, exist_ok=True)
    run = load_module("a831_run_eval", E_DIR / "run_a831_eval.py")
    import numpy as np
    import torch

    results: dict = {"mode": "cpu_selfcheck", "time_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    checks: dict = {}
    errors: list[str] = []

    # 1. environment
    checks["environment"] = {
        "python": sys.version.split()[0],
        "prefix": sys.prefix,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_utilities_used": False,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "ran_simulator_or_eval": False,
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        errors.append("CUDA_VISIBLE_DEVICES is not empty")

    # 2. static checks
    static = run.static_checks()
    checks["static"] = static
    if not static["ok"]:
        errors.append(f"static checks failed: {static['errors']}")

    # 3. reversible patch + action-noise split bit-equivalence
    sys.path.insert(0, str(Path(run.DIAG_CAPTURE).parent))
    sys.path.insert(0, str(ROOT / "scripts"))
    import diag_capture as dc
    from p1eval_common import ROBUST_ARGV, TASK as COMMON_TASK, anchored_regex
    from p1eval_seed import EVAL_SEED

    full = run.EVAL_PATH.read_text(encoding="utf-8")
    main_src = dc.extract_main(full)
    patched = dc.apply_patch(main_src)
    roundtrip = dc.strip_patch(patched) == main_src
    compile(patched, "<a831_selftest_patched_main>", "exec")
    patch_dir = SELFTEST / "patch"
    if patch_dir.exists():
        shutil.rmtree(patch_dir)
    patched2, proof = dc.build_main_source(full, path=run.EVAL_PATH, base=patch_dir)
    hook_calls = [n for n in ("on_ready", "on_batch_begin", "on_pre_state", "on_action",
                              "on_post_step", "on_reset", "on_batch_end") if f"_p1d.{n}(" in patched]
    noise_cases = []
    for seed in (0, 42, 1234):
        for noise in (0.1, 0.0):
            torch.manual_seed(seed)
            a = torch.randn(8, 23)
            orig = torch.clamp(a + noise * torch.randn_like(a), -20, 20)
            s_orig = torch.get_rng_state().clone()
            torch.manual_seed(seed)
            a2 = torch.randn(8, 23)
            a_pre = a2
            eps = torch.randn_like(a2)
            split = torch.clamp(a_pre + noise * eps, -20, 20)
            s_split = torch.get_rng_state().clone()
            noise_cases.append({
                "seed": seed, "noise": noise,
                "bitwise_equal": bool(torch.equal(orig, split)),
                "max_abs_diff": float((orig - split).abs().max()),
                "rng_state_after_equal": bool(torch.equal(s_orig, s_split)),
            })
    checks["patch_and_noise"] = {
        "upstream_sha256": sha256_file(run.EVAL_PATH),
        "diag_capture_sha256": sha256_file(run.DIAG_CAPTURE),
        "diag_capture_upstream_sha256": dc.UPSTREAM_SHA256,
        "main_sha256": hashlib.sha256(main_src.encode()).hexdigest(),
        "patched_main_sha256": hashlib.sha256(patched.encode()).hexdigest(),
        "proof_hashes_match": (proof["main_sha256"] == hashlib.sha256(main_src.encode()).hexdigest()
                               and proof["patched_main_sha256"] == hashlib.sha256(patched2.encode()).hexdigest()),
        "strip_equals_original": roundtrip,
        "compiles": True,
        "patch_replacements": len(dc.REPLACEMENTS),
        "hook_calls_present": hook_calls,
        "source_has_original_noise_line": "a = torch.clamp(a + noise * torch.randn_like(a), -20, 20)" in full,
        "source_starts_phase0": 'start.mode = "start"' in full,
        "source_robust_default_noise": "noise = args.noise if args.noise is not None else (0.0 if paper else 0.1)" in full,
        "noise_split_equivalence": noise_cases,
        "noise_split_all_ok": all(c["bitwise_equal"] and c["rng_state_after_equal"] for c in noise_cases),
    }
    if not (roundtrip and proof["strip_equals_original"] and len(hook_calls) == 7
            and checks["patch_and_noise"]["noise_split_all_ok"]):
        errors.append("patch or action-noise split check failed")

    # 4. mapping / protocol / dataset metadata
    import yaml
    pairings = json.loads(run.PAIRINGS.read_text(encoding="utf-8"))
    rows = pairings["clips"]
    meta_raw = run.META_YAML.read_bytes()
    meta = yaml.safe_load(meta_raw)
    m831 = [r for r in rows if int(r["motion_id"]) == 831]
    row831 = m831[0] if len(m831) == 1 else {}
    pattern = run.clip_regex()
    import re
    matched = [r["motion_name"] for r in rows if re.search(pattern, r["motion_name"])]
    protocol = {
        "pairings_clips": len(rows),
        "pairings_terrains": len({int(r["terrain_id"]) for r in rows}),
        "metadata_raw_sha256": hashlib.sha256(meta_raw).hexdigest(),
        "metadata_num_clips": meta.get("num_clips"),
        "metadata_motion_files": len(meta.get("motion_files") or []),
        "metadata_terrains": len(meta.get("terrains") or []),
        "mapping_831": {k: row831.get(k) for k in ("motion_id", "motion_name", "terrain_id", "frames", "eval_family")},
        "regex": pattern,
        "regex_matches": matched,
        "regex_equals_p1eval_common": pattern == anchored_regex([run.CLIP_NAME]),
        "robust_args": list(run.ROBUST_ARGS),
        "robust_args_equal_p1eval_common_num_envs_8": (
            list(run.ROBUST_ARGS) == [("8" if x == "128" else x) for x in ROBUST_ARGV]
        ),
        "task_matches": run.TASK == COMMON_TASK,
        "seed_matches": run.SEED == EVAL_SEED == 42,
        "episodes": run.EPISODES, "num_envs": run.NUM_ENVS, "max_steps": run.MAX_STEPS,
        "single_batch_clips": run.NUM_ENVS // run.EPISODES,
        "batch_count": 1,
        "start_phase0": 'start.mode = "start"' in full,
        "noise": run.NOISE,
        "dataset_files_present": all((run.DATASET / row831.get(k, "")).is_file()
                                     for k in ("motion_file", "contacts_file", "terrain_file", "terrain_geoms")),
        "metadata_831_entry": next(({k: e.get(k) for k in ("motion_file", "terrain_id", "group")}
                                    for e in meta.get("motion_files", [])
                                    if "box_jump_on_180_001__A361" in str(e.get("motion_file"))), None),
    }
    checks["selection_protocol"] = protocol
    if not (protocol["pairings_clips"] == 863 and protocol["pairings_terrains"] == 815
            and protocol["metadata_num_clips"] == 863 and protocol["metadata_terrains"] == 815
            and protocol["metadata_motion_files"] == 863
            and row831.get("motion_name") == run.CLIP_NAME and int(row831.get("terrain_id")) == 1045
            and matched == [run.CLIP_NAME] and protocol["regex_equals_p1eval_common"]
            and protocol["robust_args_equal_p1eval_common_num_envs_8"]
            and protocol["task_matches"] and protocol["seed_matches"]
            and protocol["single_batch_clips"] == 1 and protocol["dataset_files_present"]
            and protocol["metadata_831_entry"] and int(protocol["metadata_831_entry"]["terrain_id"]) == 1045):
        errors.append("selection/protocol check failed")

    # 5. capture schema reuse (B arm_base meta + recorder methods)
    b_meta = json.loads((ROOT / "artifacts/phase1_diagnosis/B/arm_base/capture_meta.json").read_text(encoding="utf-8"))
    b_shapes = b_meta.get("array_shapes") or {}
    missing_required = [k for k in run.REQUIRED_CAPTURE_KEYS if k not in b_shapes]
    methods = [m for m in ("on_ready", "on_batch_begin", "on_pre_state", "on_action", "on_post_step", "on_reset", "on_batch_end", "save")
               if hasattr(dc.CaptureRecorder, m)]
    checks["capture_schema_reuse"] = {
        "b_base_capture_keys": len(b_shapes),
        "required_keys": len(run.REQUIRED_CAPTURE_KEYS),
        "missing_required_in_b_schema": missing_required,
        "recorder_methods_present": methods,
        "b_capture_meta_sha256": sha256_file(ROOT / "artifacts/phase1_diagnosis/B/arm_base/capture_meta.json"),
        "shared_patch": "same diag_capture.py imported by run_a831_eval.worker_main",
    }
    if missing_required or len(methods) != 8:
        errors.append("capture schema reuse check failed")

    # 6. actual lossless metadata cache hook CPU exercise (fake tiny module, real metadata.yaml)
    fake_root = SELFTEST / "fake_pkg"
    if fake_root.exists():
        shutil.rmtree(fake_root)
    pkg = fake_root / "instinct_mj" / "terrains" / "trimesh"
    pkg.mkdir(parents=True)
    (fake_root / "instinct_mj" / "__init__.py").write_text("")
    (fake_root / "instinct_mj" / "terrains" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "mesh_terrains.py").write_text(
        "import yaml\n"
        "def load_yaml(path):\n"
        "    with open(path, 'r', encoding='utf-8') as fh:\n"
        "        return yaml.safe_load(fh)\n"
    )
    cache_probe_log = SELFTEST / "metadata_cache_probe.json"
    if cache_probe_log.exists():
        cache_probe_log.unlink()
    probe_code = (
        "import json, sys\n"
        "import instinct_mj.terrains.trimesh.mesh_terrains as mt\n"
        "a = mt.load_yaml(sys.argv[1])\n"
        "b = mt.load_yaml(sys.argv[1])\n"
        "sc = sys.modules.get('sitecustomize')\n"
        "print('PROBE_JSON=' + json.dumps({'sitecustomize': getattr(sc, '__file__', None), "
        "'equal': a == b, 'num_clips': a.get('num_clips'), 'terrains': len(a.get('terrains') or [])}))\n"
    )
    probe_env = dict(os.environ)
    probe_env.update({
        "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": f"{run.HOOK_DIR}:{fake_root}",
        "PYTHONDONTWRITEBYTECODE": "1", "P1EVAL_META_CACHE": "1",
        "P1EVAL_META_CACHE_LOG": str(cache_probe_log),
    })
    pr = subprocess.run([sys.executable, "-c", probe_code, str(run.META_YAML)],
                        env=probe_env, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    cache_log = json.loads(cache_probe_log.read_text(encoding="utf-8")) if cache_probe_log.is_file() else None
    ver = (cache_log or {}).get("verification") or {}
    probe_obj = {}
    for line in pr.stdout.splitlines():
        if line.startswith("PROBE_JSON="):
            probe_obj = json.loads(line[len("PROBE_JSON="):])
    prior_evidence = ROOT / "artifacts/phase1/eval_queue/results/02_fixed_5000/metadata_cache_verification.json"
    prior = json.loads(prior_evidence.read_text(encoding="utf-8")) if prior_evidence.is_file() else {}
    checks["metadata_cache_hook_exercise"] = {
        "kind": "synthetic tiny module using real metadata.yaml; not an evaluation",
        "probe_exitcode": pr.returncode,
        "probe_stdout": pr.stdout.strip(),
        "probe_parsed": probe_obj,
        "probe_stderr": pr.stderr[-500:],
        "cache_log": {
            "hits": (cache_log or {}).get("hits"), "misses": (cache_log or {}).get("misses"),
            "total_metadata_loads": (cache_log or {}).get("total_metadata_loads"),
            "verification": ver,
        },
        "probe_ok": bool(
            pr.returncode == 0 and cache_log and cache_log.get("hits") == 1 and cache_log.get("misses") == 1
            and ver.get("lossless_verified") is True and ver.get("raw_sha256") == run.META_SHA256
            and ver.get("canonical_sha256_parse1") == ver.get("canonical_sha256_parse2")
            and probe_obj.get("sitecustomize") == str(run.HOOK_FILE) and probe_obj.get("equal") is True
            and "lossless_verified=True" in pr.stdout
        ),
        "prior_phase1_full_scene_evidence": {
            "path": str(prior_evidence.relative_to(ROOT)),
            "hits": prior.get("hits"), "misses": prior.get("misses"),
            "total_metadata_loads": prior.get("total_metadata_loads"),
            "lossless_verified": (prior.get("verification") or {}).get("lossless_verified"),
        },
    }
    if not checks["metadata_cache_hook_exercise"]["probe_ok"]:
        errors.append("metadata cache hook CPU exercise failed")
    if not ((prior.get("verification") or {}).get("lossless_verified") is True and prior.get("total_metadata_loads") == 815):
        errors.append("prior full-scene metadata cache evidence not 815/lossless")

    # 7. training-hook isolation unit + fresh Python sitecustomize check
    fake_base = {
        "PATH": os.environ.get("PATH", ""), "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "PYTHONPATH": f"{ROOT}/scripts/p1train_hook:/tmp/x", "P1TRAIN_PASSIVE_DIR": "/tmp/passive",
        "P1TRAIN_TAG": "x", "P1BENCH_FOO": "1", "P1CAPTURE": "1", "P1CAPTURE_DIR": "/tmp/cap",
        "ACP_DATASET": "/bad/dataset", "HOME": "/root", "PYTHONHASHSEED": "7",
    }
    iso_out = SELFTEST / "isolation_out"
    env, removed = run.clean_child_env(iso_out, base=fake_base)
    iso_code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(E_DIR)!r})\n"
        "import run_a831_eval as r\n"
        "print(json.dumps(r.isolation_report()))\n"
    )
    iso_env = dict(env)
    iso_env["CUDA_VISIBLE_DEVICES"] = ""
    ir = subprocess.run([sys.executable, "-c", iso_code], env=iso_env, cwd=str(ROOT),
                        capture_output=True, text=True, timeout=120)
    iso_report = json.loads(ir.stdout) if ir.returncode == 0 and ir.stdout.strip().startswith("{") else {}
    removed_ok = all(k in removed for k in ("P1TRAIN_PASSIVE_DIR", "P1TRAIN_TAG", "P1BENCH_FOO", "P1CAPTURE", "P1CAPTURE_DIR"))
    remain_bad = [k for k in env if k.startswith(("P1TRAIN_", "P1BENCH_", "P1CAPTURE"))]
    checks["training_hook_isolation"] = {
        "cleaned_env": {k: env.get(k) for k in (
            "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "P1EVAL_META_CACHE", "P1EVAL_META_CACHE_LOG",
            "PYTHONHASHSEED", "PYTHONNOUSERSITE", "WANDB_MODE", "ACP_DATASET", "HOME")},
        "removed_env_keys": sorted(removed),
        "removed_expected_keys": removed_ok,
        "remaining_training_or_capture_keys": remain_bad,
        "fresh_python_exitcode": ir.returncode,
        "fresh_python_isolation": iso_report,
        "all_ok": bool(
            env.get("PYTHONPATH") == str(run.HOOK_DIR) and env.get("PYTHONHASHSEED") == "42"
            and env.get("PYTHONDONTWRITEBYTECODE") == "1" and env.get("P1EVAL_META_CACHE") == "1"
            and env.get("P1EVAL_META_CACHE_LOG") == str(iso_out / "metadata_cache_verification.json")
            and env.get("ACP_DATASET") == str(run.DATASET) and env.get("HOME") == str(ROOT / "tmp/home")
            and env.get("WANDB_MODE") == "disabled" and removed_ok and not remain_bad
            and iso_report.get("ok") is True
            and iso_report.get("checks", {}).get("no_training_hook_modules") is True
            and iso_report.get("checks", {}).get("no_training_hook_env") is True
            and iso_report.get("checks", {}).get("no_training_hook_sys_path") is True
        ),
    }
    if not checks["training_hook_isolation"]["all_ok"]:
        errors.append("training-hook isolation check failed")

    # 7b. worker child deadline guard in a fresh process (returns before any simulator/GPU import)
    wd_out = SELFTEST / "worker_deadline_out"
    if wd_out.exists():
        shutil.rmtree(wd_out)
    wd_env, _ = run.clean_child_env(wd_out)
    wd_env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.time()
    wd = subprocess.run(
        [sys.executable, str(E_DIR / "run_a831_eval.py"), "--worker", "--node", "H0_3000",
         "--outdir", str(wd_out), "--checkpoint-dir", str(ROOT / "nonexistent"),
         "--deadline-epoch", f"{time.time() - 5:.6f}"],
        env=wd_env, cwd=str(ROOT), capture_output=True, text=True, timeout=60,
    )
    wd_meta = json.loads((wd_out / "run_meta.json").read_text(encoding="utf-8")) if (wd_out / "run_meta.json").is_file() else {}
    checks["worker_deadline_guard"] = {
        "exitcode": wd.returncode, "wall_s": time.time() - t0, "stderr": wd.stderr[-400:],
        "run_meta_status": wd_meta.get("status"), "run_meta_error": wd_meta.get("error"),
        "isolation_ok": (wd_meta.get("isolation") or {}).get("ok"),
        "ok": bool(wd.returncode == 124 and wd_meta.get("status") == "error"
                   and "deadline already passed" in str(wd_meta.get("error"))
                   and (wd_meta.get("isolation") or {}).get("ok") is True),
    }
    if not checks["worker_deadline_guard"]["ok"]:
        errors.append("worker child deadline guard failed")

    # 8. state gate unit tests
    state_dir = SELFTEST / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    def gate_case(payload, name):
        p = state_dir / f"{name}.json"
        if payload is None:
            if p.exists():
                p.unlink()
        else:
            p.write_text(json.dumps(payload))
        try:
            out = run.state_gate(p)
            return {"allowed": True, "gate": out}
        except Exception as exc:
            return {"allowed": False, "error": f"{type(exc).__name__}: {exc}"}
    gate_cases = {
        "running": gate_case({"status": "RUNNING", "phase": "A831", "a831_gpu_limit_s": 9360, "a831_gpu_used_s": 0}, "running"),
        "pausing": gate_case({"status": "PAUSING"}, "pausing"),
        "paused_quota": gate_case({"status": "PAUSED_QUOTA"}, "paused_quota"),
        "paused_user": gate_case({"status": "PAUSED_USER"}, "paused_user"),
        "pause_reason": gate_case({"status": "RUNNING", "pause_reason": "PAUSED_QUOTA"}, "pause_reason"),
        "quota_agent": gate_case({"status": "RUNNING", "quota_exhausted_agent": "C"}, "quota_agent"),
        "missing": gate_case(None, "missing"),
        "budget_exhausted": gate_case({"status": "RUNNING", "a831_gpu_limit_s": 9360, "a831_gpu_used_s": 9360}, "budget_exhausted"),
    }
    checks["state_gate"] = {
        "cases": gate_cases,
        "ok": bool(gate_cases["running"]["allowed"] and not gate_cases["pausing"]["allowed"]
                   and not gate_cases["paused_quota"]["allowed"] and not gate_cases["paused_user"]["allowed"]
                   and not gate_cases["pause_reason"]["allowed"] and not gate_cases["quota_agent"]["allowed"]
                   and not gate_cases["missing"]["allowed"] and not gate_cases["budget_exhausted"]["allowed"]),
    }
    if not checks["state_gate"]["ok"]:
        errors.append("state gate unit check failed")

    # 9. timeout / process-group kill unit (CPU only)
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    deadline = time.time() + 0.5
    timed_out = False
    while proc.poll() is None:
        if time.time() >= deadline:
            timed_out = True
            run.terminate_group(proc, grace=2.0)
            break
        time.sleep(0.05)
    kill_wall = time.time() - t0
    checks["timeout_kill"] = {
        "spawned_sleep_s": 30, "limit_s": 0.5, "timed_out": timed_out,
        "returncode": proc.poll(), "wall_s": kill_wall,
        "ok": bool(timed_out and proc.poll() is not None and kill_wall < 5.0),
    }
    if not checks["timeout_kill"]["ok"]:
        errors.append("timeout kill check failed")

    # 10. output status + plan CLI
    checks["output_status_unit"] = {
        "absent": run.output_status(SELFTEST / "does_not_exist")["state"],
        "incomplete": run.output_status(SELFTEST / "patch")["state"],
        "ok": (run.output_status(SELFTEST / "does_not_exist")["state"] == "absent"
               and run.output_status(SELFTEST / "patch")["state"] == "incomplete"),
    }
    plan_env = dict(os.environ)
    plan_env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    t0 = time.time()
    pr_plan = subprocess.run(
        [sys.executable, str(E_DIR / "run_a831_eval.py"), "--plan", "--nodes", "all", "--json"],
        env=plan_env, cwd=str(ROOT), capture_output=True, text=True, timeout=60,
    )
    plan_time = time.time() - t0
    plan = json.loads(pr_plan.stdout) if pr_plan.returncode == 0 else {}
    node_by = {n["node"]: n for n in plan.get("nodes", [])}
    plan_ok = bool(
        pr_plan.returncode == 0 and plan.get("ok") is True and plan.get("static", {}).get("ok") is True
        and plan.get("protocol", {}).get("mode") == "robust" and plan.get("protocol", {}).get("noise") == 0.1
        and plan.get("protocol", {}).get("seed") == 42 and plan.get("protocol", {}).get("episodes") == 8
        and plan.get("protocol", {}).get("num_envs") == 8 and plan.get("protocol", {}).get("max_steps") == 2500
        and plan.get("protocol", {}).get("batch_clips") == [831]
        and plan.get("protocol", {}).get("terrain_id") == 1045
        and plan.get("protocol", {}).get("clip_regex") == "^(?:box_jump_on_180_001__A361)$"
        and plan.get("default_nodes") == ["A831_1000", "A831_2000", "A831_3000"]
        and plan.get("optional_nodes") == ["H0_3000", "H0_30000"]
        and list(node_by) == ["A831_1000", "A831_2000", "A831_3000", "H0_3000", "H0_30000"]
        and all(n["outdir"].startswith(str(ROOT / "artifacts/A831/B/eval")) for n in node_by.values())
        and node_by["H0_3000"]["ready"] and node_by["H0_30000"]["ready"]
        and node_by["H0_3000"]["checkpoint_hashes"]["preflight_match"]
        and node_by["H0_30000"]["checkpoint_hashes"]["preflight_match"]
    )
    checks["plan_cli"] = {
        "exitcode": pr_plan.returncode, "wall_s": plan_time, "stderr": pr_plan.stderr[-500:],
        "protocol": plan.get("protocol"), "default_nodes": plan.get("default_nodes"),
        "optional_nodes": plan.get("optional_nodes"),
        "nodes": {k: {"ready": v["ready"], "reason": v.get("reason"),
                      "output_status": v["output_status"]["state"], "outdir": v["outdir"],
                      "preflight_match": (v.get("checkpoint_hashes") or {}).get("preflight_match")}
                  for k, v in node_by.items()},
        "ok": plan_ok,
    }
    if not plan_ok or not checks["output_status_unit"]["ok"]:
        errors.append("plan CLI or output status check failed")

    # 11. output validator on a clearly synthetic fixture (not an eval result)
    fixture = SELFTEST / "synthetic_fixture_NOT_EVAL"
    if fixture.exists():
        shutil.rmtree(fixture)
    fixture.mkdir(parents=True)
    h0_dir = run.resolve_checkpoint_dir("H0_3000")["checkpoint_dir"]
    h0_info = run.resolve_checkpoint_dir("H0_3000")
    h0_hashes = run.checkpoint_hashes(h0_info, "H0_3000")["hashes"]
    T, N = 2, 8
    static_keys = set(run.REQUIRED_CAPTURE_KEYS) - set(run.STEP_KEYS)
    arrays = {}
    shapes_out, dtypes_out = {}, {}
    dtype_map = {"float32": np.float32, "float64": np.float64, "int32": np.int32,
                 "int64": np.int64, "bool": np.bool_, "uint8": np.uint8}
    for key in run.REQUIRED_CAPTURE_KEYS:
        shp = list(b_shapes[key])
        if key in run.STEP_KEYS:
            shp[0] = T
            if len(shp) > 1 and shp[1] == 48:
                shp[1] = N
        elif shp and shp[0] == 48:
            shp[0] = N
        dt = dtype_map[b_meta["array_dtypes"][key]]
        arr = np.zeros(shp, dtype=dt)
        if key in ("env_clip_global", "init_motion_id", "motion_id"):
            arr[...] = 831
        if key in ("active", "unfinished_active"):
            arr[...] = True
        arrays[key] = arr
        shapes_out[key], dtypes_out[key] = shp, b_meta["array_dtypes"][key]
    npz_path = fixture / "capture.npz"
    np.savez(npz_path, **arrays)
    cm = copy.deepcopy(b_meta)
    cm["array_shapes"], cm["array_dtypes"], cm["errors"] = shapes_out, dtypes_out, []
    cm["steps_used"] = T
    cm["npz_bytes"] = npz_path.stat().st_size
    cm["npz_sha256"] = sha256_file(npz_path)
    cm["runner"].update({
        "mode": "robust", "noise_arg": 0.1, "episodes_arg": 8, "num_envs_arg": 8,
        "max_steps_arg": 2500, "seed_cfg": 42, "xy_end": 0.5, "xy_max": 1.0,
        "z_end": 0.1, "strict_eps": 0.35, "get_up_xy": False, "auto_reset": False,
        "selected_clip_indices": [831], "selected_clip_names": [run.CLIP_NAME],
        "selected_clip_families": ["stepping"],
    })
    cm["batch"] = {"first": 0, "clips": [831], "env_clip": [831] * N, "batch_begin_time": 0.0}
    cm["batch_end"] = {"steps_total": T, "reset_calls_after_init": 0, "wall_s_since_ready": 0.0}
    (fixture / "capture_meta.json").write_text(json.dumps(cm, indent=1) + "\n")
    raw = {
        "checkpoint": str(Path(h0_dir) / "model_3000.pt"), "task": run.TASK, "mode": "robust",
        "overall": {"survive": 0.0, "success": 0.0, "strict_success": 0.0, "label_agreement": 1.0},
        "families": {"stepping": {"clips": 1}},
        "clips": [{"clip": run.CLIP_NAME, "family": "stepping", "episodes": 8, "unfinished": 0,
                   "survive": 0.0, "success": 0.0, "strict_success": 0.0, "max_xy_median": 0.0,
                   "label_agreement": 1.0, "onset_err_median": 0.0, "onset_err_p90": 0.0, "onsets": 0}],
        "max_xy_episodes": {},
    }
    (fixture / "robust_eval.json").write_text(json.dumps(raw, indent=1) + "\n")
    (fixture / "robust_eval.json.seed.json").write_text(json.dumps({
        "seed": 42, "pythonhashseed": "42", "node": "H0_3000",
        "checkpoint": str(Path(h0_dir) / "model_3000.pt"), "noise": 0.1,
        "clip_regex": run.clip_regex(), "argv_tail": ["--mode", "robust"],
    }, indent=1) + "\n")
    (fixture / "patch").mkdir()
    orig_txt, patched_txt = "# synthetic original main\n", "# synthetic patched main\n"
    (fixture / "patch/eval_tracker.main.original.py").write_text(orig_txt)
    (fixture / "patch/eval_tracker.main.patched.py").write_text(patched_txt)
    (fixture / "patch/patch_proof.json").write_text(json.dumps({
        "upstream_path": str(run.EVAL_PATH), "upstream_sha256": run.EVAL_SHA256,
        "main_sha256": hashlib.sha256(orig_txt.encode()).hexdigest(),
        "patched_main_sha256": hashlib.sha256(patched_txt.encode()).hexdigest(),
        "strip_equals_original": True, "patch_replacements": 7,
    }, indent=1) + "\n")
    (fixture / "metadata_cache_verification.json").write_text(json.dumps({
        "log_path": str(fixture / "metadata_cache_verification.json"), "pid": 0,
        "hits": 814, "misses": 1, "total_metadata_loads": 815,
        "verification": {"path": str(run.META_YAML), "size_bytes": run.META_YAML.stat().st_size,
                         "raw_sha256": run.META_SHA256,
                         "canonical_sha256_parse1": "a" * 64, "canonical_sha256_parse2": "a" * 64,
                         "lossless_verified": True},
        "files": [str(run.META_YAML)],
    }, indent=1) + "\n")
    (fixture / "eval.log").write_text(
        f"[P1EVAL_META_CACHE] first_load path={run.META_YAML} size={run.META_YAML.stat().st_size} "
        f"lossless_verified=True canonical_sha256={'a' * 64}\n"
        f"batch 1 of 1: {T} steps, unfinished 0\n"
        "overall (mean over 1 clips, 8 episodes, 0 unfinished): survive 0.000 success 0.000 strict 0.000 label agreement 1.000\n"
    )
    (fixture / "supervisor.json").write_text(json.dumps({
        "node": "H0_3000", "status": "returned", "exitcode": 0, "timed_out": False,
        "paused_detected": None, "wall_s": 1.0, "time_limit_s": 900.0,
    }, indent=1) + "\n")
    run_meta = {
        "node": "H0_3000", "pid": 0, "status": "returned", "error": None, "wall_s": 1.0,
        "seed": 42, "pythonhashseed": "42",
        "checkpoint": str(Path(h0_dir) / "model_3000.pt"), "checkpoint_sha256": h0_hashes["model_sha256"],
        "acp_state": str(Path(h0_dir) / "acp_state_3000.pt"), "acp_state_sha256": h0_hashes["acp_state_sha256"],
        "eval_tracker": str(run.EVAL_PATH), "eval_tracker_sha256_before": run.EVAL_SHA256,
        "eval_tracker_sha256_after": run.EVAL_SHA256, "eval_tracker_unchanged": True,
        "observed_seed": {"cfg_seed_assigned": 42, "cfg_seed_after_init": 42},
        "isolation": {"ok": True},
        "capture": {"steps_used": T, "npz": str(npz_path), "meta": str(fixture / "capture_meta.json")},
    }
    (fixture / "run_meta.json").write_text(json.dumps(run_meta, indent=1) + "\n")
    val_good = run.validate_outputs(fixture, node="H0_3000")
    bad = SELFTEST / "synthetic_fixture_bad_NOT_EVAL"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(fixture, bad)
    bcache = json.loads((bad / "metadata_cache_verification.json").read_text(encoding="utf-8"))
    bcache["total_metadata_loads"], bcache["hits"] = 814, 813
    (bad / "metadata_cache_verification.json").write_text(json.dumps(bcache) + "\n")
    val_bad = run.validate_outputs(bad, node="H0_3000")
    checks["validator_synthetic_fixture"] = {
        "kind": "synthetic CPU fixture, NOT an evaluation result; tests validate_outputs only",
        "good_ok": val_good["ok"], "good_errors": val_good["errors"],
        "bad_ok": val_bad["ok"], "bad_errors": val_bad["errors"],
        "ok": bool(val_good["ok"] and not val_bad["ok"]),
    }
    if not checks["validator_synthetic_fixture"]["ok"]:
        errors.append("output validator synthetic fixture check failed")

    results["checks"] = checks
    results["errors"] = errors
    results["ok"] = not errors
    out_path = E_DIR / "cpu_selfcheck.json"
    out_path.write_text(json.dumps(run.clean_json(results), ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    print(json.dumps({
        "ok": results["ok"], "errors": errors,
        "checks": {k: (v.get("ok") if isinstance(v, dict) else None) for k, v in checks.items()},
        "output": str(out_path),
    }, ensure_ascii=False, indent=1))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
