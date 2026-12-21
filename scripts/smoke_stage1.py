#!/usr/bin/env python3
"""Stage 1 height-scan smoke driver for B (2026-12-21 supplemental task).

Mirrors ``instinct_mj.scripts.instinct_rl.train.run_train`` / ``train_on_dataset``:
* sets ``ACP_DATASET`` and overrides the module-level TerrainMotion buffer exactly as
  ``instinct_mj.scripts.acp.train_on_dataset`` does (before loading the task cfg);
* builds the real ``Instinct-ACP-Track-G1-v1`` env / ``InstinctRlVecEnvWrapper`` /
  ``ACPRunner`` through the task registry and calls the real ``ACPRunner.learn()``;
* only adds lightweight measurement hooks (wrapping methods on the runner instance,
  never replacing the update logic) and project-local HOME/caches (``sandbox_home``).

Writes structured evidence to ``--run-dir/result.json`` and copies it plus the
monitor trace to ``--evidence-dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import stat as stat_mod
import subprocess
import sys
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="Instinct-ACP-Track-G1-v1")
    p.add_argument("--dataset", default="tmp/e10_paired_subset")
    p.add_argument("--tag", required=True, help="short tag, e.g. run1 / run2_resume")
    p.add_argument("--run-dir", required=True, help="new runner log_dir / run directory (inside project)")
    p.add_argument("--evidence-dir", default="artifacts/phase0_supplement/smoke_test")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iterations", type=int, default=23)
    p.add_argument("--save-interval", type=int, default=None, help="default: max_iterations")
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=64)
    p.add_argument("--wm-only-iters", type=int, default=8)
    p.add_argument("--resume-run", default=None, help="previous run dir (absolute or project-relative)")
    p.add_argument("--resume-checkpoint", default="model_.*.pt")
    p.add_argument("--no-compile", action="store_true", help="sets agent.compile=False (original True)")
    p.add_argument("--no-compile-policy", action="store_true", help="sets agent.compile_policy=False (original True)")
    p.add_argument("--no-cuda-graph-wm", action="store_true", help="sets agent.cuda_graph_wm=False (original True)")
    p.add_argument("--no-cuda-graph-policy", action="store_true", help="sets agent.cuda_graph_policy=False (original True)")
    p.add_argument("--no-exact-scan", action="store_true", help="sets agent.exact_scan=False (original True)")
    p.add_argument("--deadline-epoch", type=float, default=None, help="unix time after which the driver aborts before new work")
    p.add_argument("--monitor-interval", type=float, default=1.0)
    return p.parse_args()


# ---------------------------------------------------------------------------------------------
# Monitor (pure stdlib; no torch CUDA calls inside the sampling thread)
# ---------------------------------------------------------------------------------------------
class Monitor(threading.Thread):
    def __init__(self, path: Path, interval: float, phase_ref: dict, log_fd: int = 1):
        super().__init__(daemon=True)
        self.path = path
        self.interval = interval
        self.phase_ref = phase_ref
        self.log_fd = log_fd
        self.stop_evt = threading.Event()
        self.t0 = time.time()
        self.f = open(path, "w", buffering=1)

    @staticmethod
    def _read_kv_status() -> dict:
        out = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:") or line.startswith("VmHWM:") or line.startswith("VmSize:"):
                k, v = line.split(":", 1)
                out[k] = int(v.strip().split()[0])
        return out

    @staticmethod
    def _pgrp_rss_kb() -> tuple[int, int]:
        try:
            my_pgrp = os.getpgrp()
            page_kb = os.sysconf("SC_PAGE_SIZE") // 1024
            total = 0
            n = 0
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    st = Path(f"/proc/{d}/stat").read_text()
                    rp = st.rfind(")")
                    rest = st[rp + 2 :].split()
                    if int(rest[2]) != my_pgrp:
                        continue
                    statm = Path(f"/proc/{d}/statm").read_text().split()
                    total += int(statm[1]) * page_kb
                    n += 1
                except Exception:
                    continue
            return total, n
        except Exception:
            return 0, 0

    def sample(self) -> dict:
        rec = {
            "t": round(time.time(), 3),
            "elapsed_s": round(time.time() - self.t0, 3),
            "phase": self.phase_ref.get("phase", ""),
        }
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
            for ln in lines:
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) < 8:
                    continue
                if int(parts[0]) != 0:
                    continue
                rec.update(
                    {
                        "gpu_index": int(parts[0]),
                        "gpu_name": parts[1],
                        "gpu_mem_used_mib": float(parts[2]),
                        "gpu_mem_total_mib": float(parts[3]),
                        "gpu_util_pct": float(parts[4]),
                        "gpu_mem_util_pct": float(parts[5]),
                        "gpu_power_w": None if parts[6] in ("[N/A]", "N/A", "") else float(parts[6]),
                        "gpu_temp_c": None if parts[7] in ("[N/A]", "N/A", "") else float(parts[7]),
                    }
                )
                break
            if "gpu_util_pct" not in rec:
                rec["gpu_query_stderr"] = out.stderr.strip()[:200]
        except Exception as e:  # pragma: no cover
            rec["gpu_query_error"] = str(e)
        try:
            rec.update({"main_" + k.lower() + "_kb": v for k, v in self._read_kv_status().items()})
        except Exception:
            pass
        try:
            rss, n = self._pgrp_rss_kb()
            rec["pgrp_rss_kb"] = rss
            rec["pgrp_procs"] = n
        except Exception:
            pass
        try:
            st = os.fstat(self.log_fd)
            if stat_mod.S_ISREG(st.st_mode):
                rec["log_bytes"] = st.st_size
        except Exception:
            pass
        return rec

    def _write(self, rec: dict) -> None:
        try:
            self.f.write(json.dumps(rec, allow_nan=False) + "\n")
            self.f.flush()
        except Exception:
            pass

    def run(self) -> None:
        try:
            self._write(self.sample())
            while not self.stop_evt.wait(self.interval):
                self._write(self.sample())
        except Exception:
            pass

    def stop(self) -> None:
        self.stop_evt.set()
        self.join(timeout=3)
        try:
            self.f.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(json_clean(obj), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_manifest(path: Path) -> dict:
    st = path.stat()
    return {"path": str(path), "name": path.name, "size_bytes": int(st.st_size), "sha256": sha256_file(path)}


def rel_or_abs(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except Exception:
        return str(p)


def main() -> None:
    args = parse_args()
    start_wall = time.time()
    start_iso = datetime.now().astimezone().isoformat()
    pid = os.getpid()
    run_dir = Path(args.run_dir)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    evidence_dir = Path(args.evidence_dir)
    evidence_dir = (evidence_dir if evidence_dir.is_absolute() else ROOT / evidence_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # ---- project-local environment (same helpers as scripts/integration_e10.py) ----
    sys.path.insert(0, str(ROOT / "scripts"))
    from env_common import ensure_nvidia_lib_path, sandbox_home  # noqa: E402

    ensure_nvidia_lib_path()
    sandbox_home()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    dataset = Path(args.dataset)
    dataset = (dataset if dataset.is_absolute() else ROOT / dataset).resolve()
    assert (dataset / "metadata.yaml").is_file(), f"missing metadata.yaml in dataset view {dataset}"
    os.environ["ACP_DATASET"] = str(dataset)

    # Exactly the train_on_dataset.py mechanism: override the module-level motion buffer before the task cfg is loaded.
    import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as acp_g1  # noqa: E402

    if os.environ.get("ACP_DATASET"):
        ds = os.path.expanduser(os.environ["ACP_DATASET"])
        buf_cfg = acp_g1.motion_reference_cfg.motion_buffers["TerrainMotion"]
        buf_cfg.path = ds
        buf_cfg.metadata_yaml = os.path.join(ds, "metadata.yaml")

    import torch  # noqa: E402
    import warp as wp  # noqa: E402
    from mjlab.utils.os import dump_yaml, get_checkpoint_path  # noqa: E402
    from mjlab.utils.torch import configure_torch_backends  # noqa: E402

    import instinct_mj.tasks  # noqa: E402,F401
    from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls, load_vecenv_cls  # noqa: E402
    from instinct_mj.utils.dict import class_to_dict  # noqa: E402

    device = "cuda:0"
    if args.deadline_epoch is not None and time.time() > args.deadline_epoch:
        raise SystemExit(f"deadline {args.deadline_epoch} already passed before GPU start")

    # ---- configuration: real task cfg/runner cfg, explicit smoke overrides with originals recorded ----
    env_cfg = load_env_cfg(args.task, play=False)
    agent_cfg = load_instinct_rl_cfg(args.task)
    originals = {
        "env.task": args.task,
        "env.scene.num_envs": int(env_cfg.scene.num_envs),
        "env.seed": getattr(env_cfg, "seed", None),
        "agent.seed": int(agent_cfg.seed),
        "agent.max_iterations": int(agent_cfg.max_iterations),
        "agent.save_interval": int(agent_cfg.save_interval),
        "agent.log_interval": int(agent_cfg.log_interval),
        "agent.warmup_steps": int(agent_cfg.warmup_steps),
        "agent.wm_only_iters": int(agent_cfg.wm_only_iters),
        "agent.compile": bool(agent_cfg.compile),
        "agent.compile_policy": bool(agent_cfg.compile_policy),
        "agent.cuda_graph_wm": bool(agent_cfg.cuda_graph_wm),
        "agent.cuda_graph_policy": bool(agent_cfg.cuda_graph_policy),
        "agent.exact_scan": bool(agent_cfg.exact_scan),
    }
    seed = int(args.seed)
    env_cfg.seed = seed
    env_cfg.scene.num_envs = int(args.num_envs)
    agent_cfg.device = device
    agent_cfg.seed = seed
    agent_cfg.max_iterations = int(args.max_iterations)
    agent_cfg.save_interval = int(args.save_interval if args.save_interval is not None else args.max_iterations)
    agent_cfg.log_interval = int(args.log_interval)
    agent_cfg.warmup_steps = int(args.warmup_steps)
    agent_cfg.wm_only_iters = int(args.wm_only_iters)
    agent_cfg.compile = not args.no_compile
    agent_cfg.compile_policy = not args.no_compile_policy
    agent_cfg.cuda_graph_wm = not args.no_cuda_graph_wm
    agent_cfg.cuda_graph_policy = not args.no_cuda_graph_policy
    agent_cfg.exact_scan = not args.no_exact_scan
    overrides = {
        "env.scene.num_envs": {"original": originals["env.scene.num_envs"], "effective": int(env_cfg.scene.num_envs)},
        "env.seed": {"original": originals["env.seed"], "effective": int(env_cfg.seed)},
        "agent.seed": {"original": originals["agent.seed"], "effective": int(agent_cfg.seed)},
        "agent.max_iterations": {"original": originals["agent.max_iterations"], "effective": int(agent_cfg.max_iterations)},
        "agent.save_interval": {"original": originals["agent.save_interval"], "effective": int(agent_cfg.save_interval)},
        "agent.log_interval": {"original": originals["agent.log_interval"], "effective": int(agent_cfg.log_interval)},
        "agent.warmup_steps": {"original": originals["agent.warmup_steps"], "effective": int(agent_cfg.warmup_steps)},
        "agent.wm_only_iters": {"original": originals["agent.wm_only_iters"], "effective": int(agent_cfg.wm_only_iters)},
        "agent.compile": {"original": originals["agent.compile"], "effective": bool(agent_cfg.compile)},
        "agent.compile_policy": {"original": originals["agent.compile_policy"], "effective": bool(agent_cfg.compile_policy)},
        "agent.cuda_graph_wm": {"original": originals["agent.cuda_graph_wm"], "effective": bool(agent_cfg.cuda_graph_wm)},
        "agent.cuda_graph_policy": {"original": originals["agent.cuda_graph_policy"], "effective": bool(agent_cfg.cuda_graph_policy)},
        "agent.exact_scan": {"original": originals["agent.exact_scan"], "effective": bool(agent_cfg.exact_scan)},
    }
    resume_run = None
    resume_path = None
    if args.resume_run:
        resume_run = Path(args.resume_run)
        resume_run = (resume_run if resume_run.is_absolute() else ROOT / resume_run).resolve()
        agent_cfg.load_run = str(resume_run)
        agent_cfg.load_checkpoint = args.resume_checkpoint
        agent_cfg.resume = True
        # Anchor the run-dir / exact checkpoint patterns: get_checkpoint_path treats them as regexes and a sibling
        # failed-attempt directory (e.g. run1_attempt1_failed) would otherwise match the "run1" prefix and win the sort.
        _run_pat = "^" + re.escape(resume_run.name) + "$"
        _ckpt_pat = args.resume_checkpoint
        if all(ch not in _ckpt_pat for ch in "*?[]()|+^$\\"):
            _ckpt_pat = "^" + re.escape(_ckpt_pat) + "$"
        resume_path = get_checkpoint_path(
            log_path=resume_run.parent, run_dir=_run_pat, checkpoint=_ckpt_pat
        )
        assert resume_path.parent.resolve() == resume_run.resolve(), f"resolved checkpoint outside requested run dir: {resume_path}"
        assert resume_path.is_file(), f"resume checkpoint not found: {resume_path}"
        assert (resume_run / ("acp_state_" + resume_path.name[len("model_") :])).is_file(), "sidecar missing"

    # ---- monitor starts before any GPU work (captures build / compile / warmup / stable phases) ----
    phase_ref = {"phase": "pre_gpu"}
    monitor_path = evidence_dir / f"{args.tag}_monitor.jsonl"
    monitor = Monitor(monitor_path, args.monitor_interval, phase_ref)
    monitor.start()

    print(
        f"[SMOKE] start tag={args.tag} pid={pid} time={start_iso} deadline_epoch={args.deadline_epoch} "
        f"argv={' '.join(sys.argv)}",
        flush=True,
    )
    print(
        f"[SMOKE] dataset={dataset} ACP_DATASET={os.environ['ACP_DATASET']} HOME={os.environ.get('HOME')} "
        f"torch={torch.__version__} cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"resume_run={resume_run} resume_path={resume_path}",
        flush=True,
    )

    # ---- records ----
    collect_records: list = []
    wm_records: list = []
    policy_records: list = []
    imagine_records: list = []
    start_sample_records: list = []
    window_sample_records: list = []
    save_records: list = []
    setup_record: dict = {}
    resume_record: dict = {}
    initial = {"snapshots": None, "optimizer_steps": None}
    build_record: dict = {}
    learn_wall: dict = {}
    steps_acc = {
        "n": 0,
        "reward_sum": None,
        "abs_reward_sum": None,
        "reward_max_abs": None,
        "done_sum": None,
        "finite": None,
        "reset_envs_calls": 0,
        "reset_env_ids": 0,
        "add_calls": 0,
    }
    writer_state = {"status": "running", "error": None}

    def _tensor_now(dev):
        return torch.zeros((), dtype=torch.float64, device=dev)

    def to_floats_dict(d: dict) -> dict:
        keys = list(d.keys())
        tensors, idx, vals = [], [], []
        for i, k in enumerate(keys):
            v = d[k]
            if torch.is_tensor(v):
                tensors.append(v.detach().double().mean().reshape(()))
                idx.append(i)
                vals.append(None)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(float(v))
            else:
                vals.append(v)
        if tensors:
            arr = torch.stack(tensors).tolist()
            for i, x in zip(idx, arr):
                vals[i] = float(x)
        return {k: vals[i] for i, k in enumerate(keys)}

    def snapshot_module(module) -> list:
        return [p.detach().clone() for p in module.parameters()]

    def delta_info(params_list, snap) -> dict:
        dev = params_list[0].device if params_list else torch.device("cpu")
        sq = torch.zeros((), dtype=torch.float64, device=dev)
        mx = torch.zeros((), dtype=torch.float64, device=dev)
        finite = torch.ones((), dtype=torch.bool, device=dev)
        n_params = 0
        for p, s in zip(params_list, snap):
            n_params += p.numel()
            pd = p.detach()
            d = pd.double() - s.double()
            sq = sq + (d * d).sum()
            if d.numel():
                mx = torch.maximum(mx, d.abs().max())
            finite.logical_and_(torch.isfinite(pd).all())
        l2 = float(sq.sqrt().item())
        return {
            "num_params": int(n_params),
            "delta_l2": l2,
            "delta_max_abs": float(mx.item()),
            "params_finite": bool(finite.item()),
            "changed": bool(l2 > 0.0),
        }

    def grad_info(params_list) -> dict:
        dev = params_list[0].device if params_list else torch.device("cpu")
        sq = torch.zeros((), dtype=torch.float64, device=dev)
        mx = torch.zeros((), dtype=torch.float64, device=dev)
        finite = torch.ones((), dtype=torch.bool, device=dev)
        n_t = 0
        n_p = 0
        for p in params_list:
            g = p.grad
            if g is None:
                continue
            n_t += 1
            n_p += g.numel()
            gd = g.detach()
            sq = sq + (gd.double() * gd.double()).sum()
            if gd.numel():
                mx = torch.maximum(mx, gd.abs().max().double())
            finite.logical_and_(torch.isfinite(gd).all())
        return {
            "num_grad_tensors": int(n_t),
            "num_grad_params": int(n_p),
            "has_grads": bool(n_t > 0),
            "grad_l2": float(sq.sqrt().item()),
            "grad_max_abs": float(mx.item()),
            "grad_finite": bool(finite.item()),
        }

    def module_update_info(module, snap) -> dict:
        params = list(module.parameters())
        out = delta_info(params, snap)
        out.update(grad_info(params))
        return out

    def optimizer_step_snapshot(opt) -> dict:
        info = {"type": type(opt).__name__}
        try:
            if hasattr(opt, "adam"):
                st = opt.adam.state
                steps = []
                for _p, s in st.items():
                    if "step" in s and torch.is_tensor(s["step"]):
                        steps.append(s["step"].detach().double().reshape(()))
                info["adam_state_entries"] = len(st)
                if steps:
                    vals = torch.stack(steps).tolist()
                    info["adam_step_min"] = float(min(vals))
                    info["adam_step_max"] = float(max(vals))
                    info["adam_step_mean"] = float(sum(vals) / len(vals))
            if hasattr(opt, "muon") and opt.muon is not None:
                st = opt.muon.state
                info["muon_state_entries"] = len(st)
                info["muon_state_keys"] = sorted({k for s in st.values() for k in s.keys()})
                steps = []
                for _p, s in st.items():
                    if "step" in s and torch.is_tensor(s["step"]):
                        steps.append(s["step"].detach().double().reshape(()))
                if steps:
                    vals = torch.stack(steps).tolist()
                    info["muon_step_min"] = float(min(vals))
                    info["muon_step_max"] = float(max(vals))
            lrs = []
            for g in opt.param_groups:
                lr = g.get("lr")
                if torch.is_tensor(lr):
                    lrs.append(float(lr.detach().double().cpu().item()))
                else:
                    lrs.append(float(lr))
            info["lr_values"] = lrs[:4]
        except Exception as e:
            info["error"] = repr(e)
        return info

    def compare_nested(a, b, acc=None, tag="") -> dict:
        if acc is None:
            acc = {
                "compared_tensors": 0,
                "compared_scalars": 0,
                "max_abs_diff": 0.0,
                "exact_equal": True,
                "mismatches": [],
            }

        def note(msg):
            if len(acc["mismatches"]) < 25:
                acc["mismatches"].append(f"{tag}: {msg}")

        if isinstance(a, dict) and isinstance(b, dict):
            ka, kb = set(a.keys()), set(b.keys())
            if ka != kb:
                note(f"keys differ missing_a={sorted(map(str, ka - kb))[:6]} missing_b={sorted(map(str, kb - ka))[:6]}")
                acc["exact_equal"] = False
            for k in ka & kb:
                compare_nested(a[k], b[k], acc, f"{tag}.{k}")
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                note(f"len {len(a)} != {len(b)}")
                acc["exact_equal"] = False
            for i, (x, y) in enumerate(zip(a, b)):
                compare_nested(x, y, acc, f"{tag}[{i}]")
        elif torch.is_tensor(a) and torch.is_tensor(b):
            ac_ = a.detach().cpu()
            bc_ = b.detach().cpu()
            if ac_.shape != bc_.shape or ac_.dtype != bc_.dtype:
                note(f"shape/dtype {tuple(ac_.shape)}/{ac_.dtype} vs {tuple(bc_.shape)}/{bc_.dtype}")
                acc["exact_equal"] = False
                return acc
            acc["compared_tensors"] += 1
            if ac_.is_floating_point():
                if ac_.numel():
                    md = float((ac_.double() - bc_.double()).abs().max().item())
                else:
                    md = 0.0
                acc["max_abs_diff"] = max(acc["max_abs_diff"], md)
                if md != 0.0:
                    acc["exact_equal"] = False
                    note(f"tensor max diff {md}")
            else:
                if not torch.equal(ac_, bc_):
                    acc["exact_equal"] = False
                    note("non-float tensor differs")
        elif isinstance(a, (int, float, bool)) and isinstance(b, (int, float, bool)):
            acc["compared_scalars"] += 1
            if a != b:
                acc["exact_equal"] = False
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
                    acc["max_abs_diff"] = max(acc["max_abs_diff"], abs(float(a) - float(b)))
                note(f"scalar {a!r} != {b!r}")
        elif a is None or b is None or isinstance(a, str) or isinstance(b, str):
            if a != b:
                acc["exact_equal"] = False
                note(f"value {a!r} != {b!r}")
        else:
            note(f"type {type(a).__name__} vs {type(b).__name__}")
            acc["exact_equal"] = False
        return acc

    def finalize(status: str, error: str | None) -> None:
        phase_ref["phase"] = "finalize"
        try:
            # compute timing summaries
            iter_groups = defaultdict(lambda: {"collect": [], "wm": [], "policy": [], "capture": False, "wm_modes": set(), "policy_modes": set()})
            for r in collect_records:
                if not r.get("is_initial_warmup"):
                    iter_groups[r["iter_idx"]]["collect"].append(r["elapsed_s"])
            for r in wm_records:
                iter_groups[r["iter_idx"]]["wm"].append(r["elapsed_s"])
                iter_groups[r["iter_idx"]]["capture"] |= bool(r.get("captured_this_call"))
                if r.get("graph_mode") is not None:
                    iter_groups[r["iter_idx"]]["wm_modes"].add(r.get("graph_mode"))
            for r in policy_records:
                iter_groups[r["iter_idx"]]["policy"].append(r["elapsed_s"])
                iter_groups[r["iter_idx"]]["capture"] |= bool(r.get("captured_this_call"))
                if r.get("graph_mode") is not None:
                    iter_groups[r["iter_idx"]]["policy_modes"].add(r.get("graph_mode"))
            per_iter = []
            wm_only_iters_eff = int(agent_cfg.wm_only_iters)
            for it in sorted(iter_groups):
                g = iter_groups[it]
                total = sum(g["collect"]) + sum(g["wm"]) + sum(g["policy"])
                per_iter.append(
                    {
                        "iter_idx": it,
                        "iter_num": it + 1,
                        "wm_only_iteration": bool(it < wm_only_iters_eff),
                        "collect_ms": sum(g["collect"]) * 1e3,
                        "wm_ms": sum(g["wm"]) * 1e3,
                        "policy_ms": sum(g["policy"]) * 1e3,
                        "iter_total_ms": total * 1e3,
                        "had_capture": g["capture"],
                        "policy_calls": len(g["policy"]),
                        "wm_calls": len(g["wm"]),
                        "policy_graph_modes": sorted(g["policy_modes"]),
                        "wm_graph_modes": sorted(g["wm_modes"]),
                    }
                )
            def stat(vals):
                if not vals:
                    return None
                return {"n": len(vals), "mean": float(sum(vals) / len(vals)), "min": float(min(vals)), "max": float(max(vals))}
            wm_only_stable = [x for x in per_iter if x["wm_only_iteration"] and not x["had_capture"] and (not x["wm_graph_modes"] or set(x["wm_graph_modes"]) == {"replay"})]
            policy_stable = [x for x in per_iter if x["policy_calls"] > 0 and not x["had_capture"] and set(x["policy_graph_modes"]) == {"replay"} and (not x["wm_graph_modes"] or set(x["wm_graph_modes"]) == {"replay"})]
            stable = [x for x in per_iter if x["policy_calls"] > 0 and not x["had_capture"] and set(x["policy_graph_modes"]) == {"replay"} and (not x["wm_graph_modes"] or set(x["wm_graph_modes"]) == {"replay"})]
            stable_tot = [x["iter_total_ms"] for x in stable]
            wm_only_stable_tot = [x["iter_total_ms"] for x in wm_only_stable]
            policy_stable_tot = [x["iter_total_ms"] for x in policy_stable]
            timing_summary = {
                "build": build_record,
                "setup_training_s": setup_record.get("elapsed_s"),
                "warmup_collect_s": next((r["elapsed_s"] for r in collect_records if r.get("is_initial_warmup")), None),
                "warmup_collect_env_steps": next((r["real_env_steps"] for r in collect_records if r.get("is_initial_warmup")), None),
                "warmup_collect_vec_steps_per_s": (
                    (next((r["n_steps_requested"] for r in collect_records if r.get("is_initial_warmup")), 0) / next((r["elapsed_s"] for r in collect_records if r.get("is_initial_warmup")), 1))
                    if collect_records and collect_records[0].get("is_initial_warmup") else None
                ),
                "wm_only_iters_effective": wm_only_iters_eff,
                "initial_compile_capture": {
                    "wm_first_call_ms": wm_records[0]["elapsed_ms"] if wm_records else None,
                    "wm_capture_call_ms": next((r["elapsed_ms"] for r in wm_records if r.get("captured_this_call")), None),
                    "wm_capture_iter_idx": next((r["iter_idx"] for r in wm_records if r.get("captured_this_call")), None),
                    "policy_first_call_ms": policy_records[0]["elapsed_ms"] if policy_records else None,
                    "policy_capture_call_ms": next((r["elapsed_ms"] for r in policy_records if r.get("captured_this_call")), None),
                    "policy_capture_iter_idx": next((r["iter_idx"] for r in policy_records if r.get("captured_this_call")), None),
                    "first_iter_total_ms": per_iter[0]["iter_total_ms"] if per_iter else None,
                    "policy_graph_modes": {m: sum(1 for r in policy_records if r.get("graph_mode") == m) for m in sorted({r.get("graph_mode") for r in policy_records})},
                    "wm_graph_modes": {m: sum(1 for r in wm_records if r.get("graph_mode") == m) for m in sorted({r.get("graph_mode") for r in wm_records})},
                },
                "per_iteration": per_iter,
                "wm_only_stable_iterations": wm_only_stable,
                "wm_only_stable_iter_total_ms": stat(wm_only_stable_tot),
                "wm_only_stable_iter_per_s": (1000.0 / stat(wm_only_stable_tot)["mean"]) if wm_only_stable_tot else None,
                "policy_stable_iterations": policy_stable,
                "policy_stable_iter_total_ms": stat(policy_stable_tot),
                "policy_stable_iter_per_s": (1000.0 / stat(policy_stable_tot)["mean"]) if policy_stable_tot else None,
                "stable_iterations": stable,
                "stable_iter_total_ms": stat(stable_tot),
                "stable_iter_per_s": (1000.0 / stat(stable_tot)["mean"]) if stable_tot else None,
                "learn_wall_s": learn_wall.get("learn_wall_s"),
            }
            # aggregate collect / reward
            real_env_steps = sum(r["real_env_steps"] for r in collect_records)
            rew_total = sum(r["env_reward_sum"] for r in collect_records)
            rew_mean_per_env_step = rew_total / real_env_steps if real_env_steps else None
            collect_summary = {
                "calls": len(collect_records),
                "total_real_env_steps": real_env_steps,
                "total_vectorized_steps": sum(r["n_steps_requested"] for r in collect_records),
                "total_env_reward_sum": rew_total,
                "mean_env_reward_per_env_step": rew_mean_per_env_step,
                "total_done_flags_from_env_step": sum(r["env_step_done_sum"] for r in collect_records),
                "total_buffer_done_flags_written": sum(r["buffer_done_written"] for r in collect_records),
                "total_reset_envs_calls": sum(r["reset_envs_calls"] for r in collect_records),
                "total_reset_env_ids": sum(r["reset_env_ids"] for r in collect_records),
                "total_buffer_add_calls": sum(r["buffer_add_calls"] for r in collect_records),
                "all_obs_reward_actions_finite": all(r["obs_reward_actions_finite"] for r in collect_records),
                "all_written_replay_finite": all(r["written_replay_finite"] for r in collect_records),
            }
            wm_finite = all(r.get("all_finite", True) for r in wm_records)
            policy_finite = all(r.get("all_finite", True) for r in policy_records)
            # checkpoint files in this run_dir
            ckpts = []
            for pattern in ("model_*.pt", "acp_state_*.pt"):
                for f in sorted(run_dir.glob(pattern)):
                    if f.is_file():
                        ckpts.append(file_manifest(f))
            # resume verification summary
            resume_verify = resume_record if args.resume_run else None
            # final state
            final_info = {}
            try:
                final_info = {
                    "final_iter": int(runner.it),
                    "sim_steps": int(runner.sim_steps),
                    "buffer_ptr": int(runner.buffer.ptr),
                    "buffer_size": int(runner.buffer.size),
                    "status": status,
                }
                if initial["snapshots"] is not None:
                    final_info["delta_from_initial"] = {}
                    for name, module in (("actor", runner.ac.actor), ("ac", runner.ac), ("critic", runner.critic), ("wm", runner.wm)):
                        try:
                            final_info["delta_from_initial"][name] = delta_info(list(module.parameters()), initial["snapshots"][name])
                        except Exception as e:
                            final_info["delta_from_initial"][name] = {"error": repr(e)}
                final_info["optimizer_steps_final"] = {
                    "opt_pi": optimizer_step_snapshot(runner.opt_pi),
                    "opt_v": optimizer_step_snapshot(runner.opt_v),
                    "opt_wm": optimizer_step_snapshot(runner.opt_wm),
                }
                final_info["optimizer_steps_initial"] = initial["optimizer_steps"]
            except Exception as e:
                final_info["error"] = repr(e)
            # monitor summary
            mon_summary = {"trace_path": str(monitor_path), "trace_in_evidence": str(evidence_dir / f"{args.tag}_monitor.jsonl")}
            try:
                lines = [json.loads(x) for x in monitor_path.read_text().splitlines() if x.strip()]
                if lines:
                    def collect_key(k):
                        return [x[k] for x in lines if isinstance(x.get(k), (int, float))]
                    gpu_util = collect_key("gpu_util_pct")
                    gpu_mem = collect_key("gpu_mem_used_mib")
                    gpu_power = collect_key("gpu_power_w")
                    main_rss = collect_key("main_vmrss_kb")
                    main_hwm = collect_key("main_vmhwm_kb")
                    pgid_rss = collect_key("pgrp_rss_kb")
                    log_bytes = collect_key("log_bytes")
                    def s(vals):
                        if not vals:
                            return None
                        return {"n": len(vals), "mean": float(sum(vals) / len(vals)), "min": float(min(vals)), "max": float(max(vals)), "last": float(vals[-1])}
                    mon_summary.update(
                        {
                            "samples": len(lines),
                            "duration_s": lines[-1]["elapsed_s"] - lines[0]["elapsed_s"],
                            "gpu_name": next((x.get("gpu_name") for x in lines if x.get("gpu_name")), None),
                            "gpu_mem_total_mib": next((x.get("gpu_mem_total_mib") for x in lines if x.get("gpu_mem_total_mib")), None),
                            "gpu_baseline_mem_used_mib": lines[0].get("gpu_mem_used_mib"),
                            "gpu_mem_used_mib": s(gpu_mem),
                            "gpu_util_pct": s(gpu_util),
                            "gpu_power_w": s(gpu_power),
                            "main_vmrss_kb": s(main_rss),
                            "main_vmhwm_kb": s(main_hwm),
                            "pgrp_rss_kb": s(pgid_rss),
                            "log_bytes_trace": s(log_bytes),
                        }
                    )
            except Exception as e:
                mon_summary["error"] = repr(e)
            try:
                sys.stdout.flush()
                st = os.fstat(1)
                if stat_mod.S_ISREG(st.st_mode):
                    mon_summary["raw_log_bytes_at_exit"] = int(st.st_size)
            except Exception:
                pass
            result = {
                "tag": args.tag,
                "status": status,
                "error": error,
                "start_time": start_iso,
                "start_epoch": start_wall,
                "end_time": datetime.now().astimezone().isoformat(),
                "end_epoch": time.time(),
                "pid": pid,
                "argv": sys.argv,
                "task": args.task,
                "dataset_view": str(dataset),
                "dataset_metadata_yaml": str(dataset / "metadata.yaml"),
                "project_root": str(ROOT),
                "home": os.environ.get("HOME"),
                "python": sys.executable,
                "torch_version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "device": device,
                "resume_run": str(resume_run) if resume_run else None,
                "resume_path": str(resume_path) if resume_path else None,
                "overrides_from_task_defaults": overrides,
                "agent_cfg_effective": agent_cfg.to_dict(),
                "env_cfg_summary": {
                    "num_envs": int(env_cfg.scene.num_envs),
                    "seed": int(env_cfg.seed),
                    "run_name": getattr(env_cfg, "run_name", None),
                    "episode_length_s": getattr(env_cfg, "episode_length_s", None),
                    "decimation": getattr(env_cfg, "decimation", None),
                    "sim_dt": getattr(getattr(env_cfg, "sim", None), "mujoco", None) and getattr(env_cfg.sim.mujoco, "timestep", None),
                    "tracker_perception": getattr(env_cfg, "tracker_perception", None),
                    "simplified_collision": getattr(env_cfg, "simplified_collision", None),
                    "params_env_yaml": str(run_dir / "params" / "env.yaml"),
                    "params_agent_yaml": str(run_dir / "params" / "agent.yaml"),
                },
                "build": build_record,
                "setup_training": setup_record,
                "warmup_collect": next((r for r in collect_records if r.get("is_initial_warmup")), None),
                "collect_calls": collect_records,
                "collect_summary": collect_summary,
                "wm_calls": wm_records,
                "wm_summary": {
                    "calls": len(wm_records),
                    "updated_calls": sum(1 for r in wm_records if not r.get("no_complete_window")),
                    "no_complete_window_calls": sum(1 for r in wm_records if r.get("no_complete_window")),
                    "all_losses_finite": all(r.get("losses_finite", True) for r in wm_records),
                    "all_grads_finite": all(r.get("grad_finite", True) for r in wm_records if r.get("has_grads", True)),
                    "any_capture": any(r.get("captured_this_call") for r in wm_records),
                    "first": wm_records[0] if wm_records else None,
                    "last": wm_records[-1] if wm_records else None,
                },
                "policy_calls": policy_records,
                "policy_summary": {
                    "calls": len(policy_records),
                    "all_losses_finite": all(r.get("losses_finite", True) for r in policy_records),
                    "all_params_finite": all(r.get("params_finite", True) for r in policy_records),
                    "all_grads_finite": all(
                        bool(r.get("actor", {}).get("grad_finite", False)) and bool(r.get("critic", {}).get("grad_finite", False))
                        for r in policy_records
                    ),
                    "all_actor_changed": all(bool(r.get("actor", {}).get("changed", False)) for r in policy_records),
                    "all_critic_changed": all(bool(r.get("critic", {}).get("changed", False)) for r in policy_records),
                    "any_capture": any(r.get("captured_this_call") for r in policy_records),
                },
                "imagine_calls": imagine_records,
                "imagine_summary": {
                    "calls": len(imagine_records),
                    "eager_calls": sum(1 for r in imagine_records if not r.get("capturing")),
                    "capture_calls": sum(1 for r in imagine_records if r.get("capturing")),
                },
                "start_sampling_calls": start_sample_records,
                "window_sampling_summary": {
                    "calls": len(window_sample_records),
                    "none_calls": sum(1 for r in window_sample_records if not r.get("returned")),
                    "first": window_sample_records[0] if window_sample_records else None,
                    "last": window_sample_records[-1] if window_sample_records else None,
                },
                "save_calls": save_records,
                "resume_verification": resume_verify,
                "timing_summary": timing_summary,
                "final": final_info,
                "checkpoint_files": ckpts,
                "monitor_summary": mon_summary,
                "raw_log_path": str(evidence_dir / f"{args.tag}_train.log"),
                "result_paths": {
                    "run_dir_result": str(run_dir / "result.json"),
                    "evidence_result": str(evidence_dir / f"{args.tag}_result.json"),
                    "evidence_monitor": str(evidence_dir / f"{args.tag}_monitor.jsonl"),
                },
            }
            write_json(run_dir / "result.json", result)
            write_json(evidence_dir / f"{args.tag}_result.json", result)
            try:
                shutil.copyfile(monitor_path, evidence_dir / f"{args.tag}_monitor.jsonl")
            except Exception:
                pass
            print(f"[SMOKE] result written: {run_dir / 'result.json'} and {evidence_dir / f'{args.tag}_result.json'}", flush=True)
        except Exception as e:
            print(f"[SMOKE] finalize error: {e!r}\n{traceback.format_exc()}", flush=True)

    try:
        # ---- build real env / wrapper / runner (mirrors run_train) ----
        configure_torch_backends()
        if device.startswith("cuda"):
            wp.set_device(device)
        print(
            f"[SMOKE] task={args.task} device={device} seed={seed} num_envs={env_cfg.scene.num_envs} "
            f"effective_overrides={json.dumps(overrides)}",
            flush=True,
        )
        phase_ref["phase"] = "build_env"
        torch.cuda.synchronize()
        t = time.perf_counter()
        env_cls = load_env_cls(args.task)
        env = env_cls(cfg=env_cfg, device=device, render_mode=None)
        build_record["env_build_s"] = time.perf_counter() - t
        phase_ref["phase"] = "build_wrapper"
        torch.cuda.synchronize()
        t = time.perf_counter()
        vecenv_cls = load_vecenv_cls(args.task)
        vec_env = vecenv_cls(
            env,
            policy_group=agent_cfg.policy_observation_group,
            critic_group=agent_cfg.critic_observation_group,
        )
        build_record["wrapper_init_s"] = time.perf_counter() - t
        phase_ref["phase"] = "build_runner"
        torch.cuda.synchronize()
        t = time.perf_counter()
        runner_cls = load_runner_cls(args.task)
        agent_cfg_dict = agent_cfg.to_dict()
        runner = runner_cls(vec_env, agent_cfg_dict, log_dir=str(run_dir), device=device)
        build_record["runner_init_s"] = time.perf_counter() - t
        print(
            f"[SMOKE] build done env={build_record['env_build_s']:.3f}s "
            f"wrapper={build_record['wrapper_init_s']:.3f}s runner={build_record['runner_init_s']:.3f}s",
            flush=True,
        )

        # ---- resume: model file load + exact match verification (before learn/setup_training) ----
        if resume_path is not None:
            phase_ref["phase"] = "resume_load_model"
            disk_model = torch.load(resume_path, map_location="cpu", weights_only=True)
            torch.cuda.synchronize()
            t = time.perf_counter()
            infos = runner.load(str(resume_path))
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t
            build_record["resume_model_load_s"] = load_s
            cmp_model = compare_nested(runner.ac.state_dict(), disk_model["model_state_dict"], tag="model_state_dict")
            cmp_norm = compare_nested(
                {k: v.state_dict() for k, v in runner.normalizers.items()},
                {k: disk_model[f"{k}_normalizer_state_dict"] for k in runner.normalizers},
                tag="normalizers",
            )
            cmp_optpi = compare_nested(runner.opt_pi.state_dict(), disk_model["optimizer_state_dict"], tag="optimizer_state_dict")
            resume_record["model_load"] = {
                "path": str(resume_path),
                "file": file_manifest(resume_path),
                "load_s": load_s,
                "infos": infos,
                "checkpoint_iter": int(disk_model["iter"]),
                "runner_checkpoint_it_after_load": int(runner.checkpoint_it),
                "runner_it_after_load": int(runner.it),
                "iteration_restored": int(runner.it) == int(disk_model["iter"]),
                "ac_weights_match_disk": cmp_model,
                "normalizer_match_disk": cmp_norm,
                "actor_optimizer_match_disk": cmp_optpi,
                "sidecar_path": str(resume_path.parent / ("acp_state_" + resume_path.name[len("model_") :])),
                "sidecar_file": file_manifest(resume_path.parent / ("acp_state_" + resume_path.name[len("model_") :])),
            }
            print(
                f"[SMOKE] resume model loaded path={resume_path} in {load_s:.3f}s iter={runner.it} "
                f"weights_exact={cmp_model['exact_equal']} norm_exact={cmp_norm['exact_equal']} opt_exact={cmp_optpi['exact_equal']}",
                flush=True,
            )

        # ---- save params yaml (same as run_train) ----
        (run_dir / "params").mkdir(parents=True, exist_ok=True)
        dump_yaml(run_dir / "params" / "env.yaml", class_to_dict(env_cfg))
        dump_yaml(run_dir / "params" / "agent.yaml", class_to_dict(agent_cfg))

        if args.deadline_epoch is not None and time.time() > args.deadline_epoch:
            raise TimeoutError(f"deadline {args.deadline_epoch} exceeded before training start")

        # ---- measurement hooks (instance-level wrappers; real methods still execute) ----
        # 1) setup_training timing + initial snapshots
        orig_setup = runner.setup_training

        def wrapped_setup_training():
            phase_ref["phase"] = "setup_training"
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_setup()
            torch.cuda.synchronize()
            setup_record["elapsed_s"] = time.perf_counter() - t0
            initial["snapshots"] = {
                "actor": snapshot_module(runner.ac.actor),
                "ac": snapshot_module(runner.ac),
                "critic": snapshot_module(runner.critic),
                "wm": snapshot_module(runner.wm),
            }
            initial["optimizer_steps"] = {
                "opt_pi": optimizer_step_snapshot(runner.opt_pi),
                "opt_v": optimizer_step_snapshot(runner.opt_v),
                "opt_wm": optimizer_step_snapshot(runner.opt_wm),
            }
            install_buffer_hooks()
            print(
                f"[SMOKE] setup_training done in {setup_record['elapsed_s']:.3f}s "
                f"training_ready={runner.training_ready} initial_opt_steps={json.dumps(json_clean(initial['optimizer_steps']))}",
                flush=True,
            )
            return out

        runner.setup_training = wrapped_setup_training

        # 2) sidecar load verification on resume
        if resume_path is not None:
            orig_sidecar = runner._load_sidecar

            def wrapped_load_sidecar(path):
                sidecar_path = runner._sidecar(str(path))
                ck_disk = torch.load(sidecar_path, map_location="cpu", weights_only=False)
                t0 = time.perf_counter()
                out = orig_sidecar(path)
                dt = time.perf_counter() - t0
                cmp_wm = compare_nested(runner.wm.state_dict(), ck_disk["wm"], tag="wm")
                cmp_critic = compare_nested(runner.critic.state_dict(), ck_disk["critic"], tag="critic")
                cmp_opt_wm = compare_nested(runner.opt_wm.state_dict(), ck_disk["opt_wm"], tag="opt_wm")
                cmp_opt_v = compare_nested(runner.opt_v.state_dict(), ck_disk["opt_v"], tag="opt_v")
                xi_mean_diff = float((ck_disk["xi_mean"].to(runner.device) - runner.mdp.xi_mean).abs().max().item())
                xi_scale_diff = float((ck_disk["xi_scale"].to(runner.device) - runner.mdp.xi_scale).abs().max().item())
                rec = {
                    "sidecar_path": str(sidecar_path),
                    "load_s": dt,
                    "iteration_field": int(ck_disk["iteration"]),
                    "runner_it_after_sidecar": int(runner.it),
                    "sim_steps_restored": int(runner.sim_steps),
                    "wall_offset_restored": float(runner.wall_offset),
                    "keys": sorted(k for k in ck_disk.keys() if isinstance(k, str)),
                    "wm_weights_match_disk": cmp_wm,
                    "critic_weights_match_disk": cmp_critic,
                    "wm_optimizer_match_disk": cmp_opt_wm,
                    "critic_optimizer_match_disk": cmp_opt_v,
                    "xi_mean_abs_max_diff": xi_mean_diff,
                    "xi_scale_abs_max_diff": xi_scale_diff,
                    "optimizer_steps_after_load": {
                        "opt_pi": optimizer_step_snapshot(runner.opt_pi),
                        "opt_v": optimizer_step_snapshot(runner.opt_v),
                        "opt_wm": optimizer_step_snapshot(runner.opt_wm),
                    },
                    "return_bins_restored": {
                        "count_sum": float(runner.reset_bins.count.sum().item()) if getattr(runner, "reset_bins", None) is not None else None,
                        "bin_G_mean": float(runner.reset_bins.bin_G.mean().item()) if getattr(runner, "reset_bins", None) is not None else None,
                    },
                }
                resume_record["sidecar_load"] = rec
                print(
                    f"[SMOKE] resume sidecar loaded {sidecar_path} in {dt:.3f}s iter={rec['iteration_field']} "
                    f"wm_exact={cmp_wm['exact_equal']} critic_exact={cmp_critic['exact_equal']} "
                    f"opt_wm_exact={cmp_opt_wm['exact_equal']} opt_v_exact={cmp_opt_v['exact_equal']} "
                    f"opt_steps={json.dumps(json_clean(rec['optimizer_steps_after_load']))}",
                    flush=True,
                )
                return out

            runner._load_sidecar = wrapped_load_sidecar

        # 3) env.step / reset_envs accumulation (rewards, dones, finiteness, reset counts)
        dev_obj = runner.device
        steps_acc["reward_sum"] = _tensor_now(dev_obj)
        steps_acc["abs_reward_sum"] = _tensor_now(dev_obj)
        steps_acc["reward_max_abs"] = _tensor_now(dev_obj)
        steps_acc["done_sum"] = _tensor_now(dev_obj)
        steps_acc["finite"] = torch.ones((), dtype=torch.bool, device=dev_obj)
        orig_env_step = runner.env.step

        def wrapped_env_step(actions):
            obs, rew, dones, extras = orig_env_step(actions)
            steps_acc["n"] += 1
            with torch.no_grad():
                steps_acc["reward_sum"].add_(rew.detach().double().sum())
                steps_acc["abs_reward_sum"].add_(rew.detach().double().abs().sum())
                steps_acc["reward_max_abs"].copy_(torch.maximum(steps_acc["reward_max_abs"], rew.detach().double().abs().max()))
                steps_acc["done_sum"].add_(dones.detach().double().sum())
                fin = torch.isfinite(rew).all() & torch.isfinite(obs).all() & torch.isfinite(actions).all()
                p_obs = (extras.get("observations") or {}).get("planner")
                if p_obs is not None and torch.is_tensor(p_obs):
                    fin = fin & torch.isfinite(p_obs).all()
                steps_acc["finite"].logical_and_(fin)
            return obs, rew, dones, extras

        runner.env.step = wrapped_env_step
        if hasattr(runner.env, "reset_envs"):
            orig_reset_envs = runner.env.reset_envs

            def wrapped_reset_envs(env_ids):
                steps_acc["reset_envs_calls"] += 1
                try:
                    steps_acc["reset_env_ids"] += int(env_ids.numel())
                except Exception:
                    pass
                return orig_reset_envs(env_ids)

            runner.env.reset_envs = wrapped_reset_envs

        # 4) collect
        orig_collect = runner.collect

        def wrapped_collect(n_steps, stats):
            call_idx = len(collect_records)
            is_warmup = call_idx == 0
            it_idx = int(runner.it)
            sim_before = int(runner.sim_steps)
            ptr_before, size_before = int(runner.buffer.ptr), int(runner.buffer.size)
            steps_acc["n"] = 0
            steps_acc["reward_sum"].zero_()
            steps_acc["abs_reward_sum"].zero_()
            steps_acc["reward_max_abs"].zero_()
            steps_acc["done_sum"].zero_()
            steps_acc["finite"].fill_(True)
            steps_acc["reset_envs_calls"] = 0
            steps_acc["reset_env_ids"] = 0
            adds_before = steps_acc["add_calls"]
            phase_ref["phase"] = "warmup_collect" if is_warmup else f"iter_{it_idx + 1}_collect"
            if args.deadline_epoch is not None and time.time() > args.deadline_epoch:
                raise TimeoutError(f"deadline {args.deadline_epoch} exceeded before collect")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_collect(n_steps, stats)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            ptr_after, size_after = int(runner.buffer.ptr), int(runner.buffer.size)
            n_written = int(n_steps)
            buf_finite = None
            buf_done_written = None
            try:
                n_written = min(n_written, size_after) if size_after < runner.buffer.T else n_written
                if ptr_before + n_written <= runner.buffer.T:
                    rows_idx = torch.arange(ptr_before, ptr_before + n_written, device=dev_obj)
                else:
                    rows_idx = torch.arange(ptr_before, ptr_before + n_written, device=dev_obj) % runner.buffer.T
                fin_t = torch.ones((), dtype=torch.bool, device=dev_obj)
                for key in ("s", "s1", "a", "a_prev", "contact", "done", "terminated", "f", "f1"):
                    if key in runner.buffer.data:
                        fin_t.logical_and_(torch.isfinite(runner.buffer.data[key][rows_idx].float()).all())
                buf_finite = bool(fin_t.item())
                buf_done_written = float(runner.buffer.data["done"][rows_idx].float().sum().item())
            except Exception as e:
                buf_finite = None
                buf_done_written = None
            n_steps_env = steps_acc["n"]
            fin_ok = bool(steps_acc["finite"].item())
            rec = {
                "call": call_idx,
                "is_initial_warmup": is_warmup,
                "iter_idx": it_idx,
                "iter_num": it_idx + 1,
                "n_steps_requested": int(n_steps),
                "elapsed_s": dt,
                "elapsed_ms": dt * 1e3,
                "sim_steps_before": sim_before,
                "sim_steps_after": int(runner.sim_steps),
                "real_env_steps": int(runner.sim_steps) - sim_before,
                "env_step_calls": int(n_steps_env),
                "env_reward_sum": float(steps_acc["reward_sum"].item()),
                "env_reward_mean_per_env_step": float(steps_acc["reward_sum"].item()) / max(n_steps_env * runner.N, 1),
                "env_reward_abs_mean_per_env_step": float(steps_acc["abs_reward_sum"].item()) / max(n_steps_env * runner.N, 1),
                "env_reward_max_abs": float(steps_acc["reward_max_abs"].item()),
                "env_step_done_sum": float(steps_acc["done_sum"].item()),
                "reset_envs_calls": int(steps_acc["reset_envs_calls"]),
                "reset_env_ids": int(steps_acc["reset_env_ids"]),
                "buffer_add_calls": int(steps_acc["add_calls"] - adds_before),
                "obs_reward_actions_finite": fin_ok,
                "buffer_ptr_before": ptr_before,
                "buffer_size_before": size_before,
                "buffer_ptr_after": ptr_after,
                "buffer_size_after": size_after,
                "buffer_written_rows": int(n_written),
                "buffer_done_written": buf_done_written,
                "written_replay_finite": buf_finite,
            }
            collect_records.append(rec)
            phase_ref["phase"] = f"iter_{it_idx + 1}_updates"
            print(
                f"[SMOKE] collect call={call_idx} {'warmup' if is_warmup else f'iter {it_idx + 1}'} "
                f"n_vec={n_steps} env_steps={rec['real_env_steps']} {dt:.3f}s "
                f"rew_mean={rec['env_reward_mean_per_env_step']:.5f} done={rec['env_step_done_sum']:.0f} "
                f"buf_size={size_after} reset_ids={rec['reset_env_ids']} finite={fin_ok}/{buf_finite}",
                flush=True,
            )
            return out

        runner.collect = wrapped_collect

        # 5) buffer hooks installed at the end of setup_training (the replay buffer is built there)
        def install_buffer_hooks():
            nonlocal steps_acc
            orig_add = runner.buffer.add

            def wrapped_add(tr):
                steps_acc["add_calls"] += 1
                return orig_add(tr)

            runner.buffer.add = wrapped_add
            orig_sample_complete = runner.buffer.sample_complete_windows

            def wrapped_sample_complete(B, k, env_range=None):
                w = orig_sample_complete(B, k, env_range)
                rec = {
                    "call": len(window_sample_records),
                    "iter_idx": int(runner.it),
                    "requested_B": int(B),
                    "k": int(k),
                    "returned": w is not None,
                }
                if w is not None:
                    rec["s_shape"] = [int(x) for x in w["s"].shape]
                    rec["mask_shape"] = [int(x) for x in w["mask"].shape]
                    rec["age0_shape"] = [int(x) for x in w["age0"].shape]
                    rec["env_shape"] = [int(x) for x in w["env"].shape]
                window_sample_records.append(rec)
                return w

            runner.buffer.sample_complete_windows = wrapped_sample_complete
            orig_sample_starts = runner.sample_valid_starts

            def wrapped_sample_starts(B):
                s, h = orig_sample_starts(B)
                fin_t = torch.ones((), dtype=torch.bool, device=dev_obj)
                for d in (s, h):
                    for v in d.values():
                        if torch.is_tensor(v) and v.is_floating_point():
                            fin_t.logical_and_(torch.isfinite(v).all())
                rec = {
                    "call": len(start_sample_records),
                    "iter_idx": int(runner.it),
                    "requested_B": int(B),
                    "actual_B": int(s["s"].shape[0]),
                    "start_state_shape": [int(x) for x in s["s"].shape],
                    "hist_shape": [int(x) for x in h["s"].shape],
                    "buffer_size": int(runner.buffer.size),
                    "starts_finite": bool(fin_t.item()),
                }
                start_sample_records.append(rec)
                return s, h

            runner.sample_valid_starts = wrapped_sample_starts

        # 6) _imagine wrapper (capture-safe: no tensor host sync while stream is capturing)
        orig_imagine = runner._imagine

        def wrapped_imagine(*a, **kw):
            capturing = bool(torch.cuda.is_current_stream_capturing())
            t0 = time.perf_counter()
            out = orig_imagine(*a, **kw)
            dt = time.perf_counter() - t0
            rec = {
                "call": len(imagine_records),
                "iter_idx": int(runner.it),
                "capturing": capturing,
                "elapsed_ms": dt * 1e3,
                "B": int(out["S0"][0].shape[0]),
                "H": len(out["Ss"]),
                "n_start_state_tensors": len(out["S0"]),
            }
            if not capturing:
                try:
                    lastS = out["Ss"][-1]
                    lastA = out["As"][-1]
                    lastL = out["Ls"][-1]
                    fin_parts = [torch.isfinite(x).all() for x in (*lastS, lastA, lastL)]
                    fin_parts += [torch.isfinite(x).all() for x in out["S0"]]
                    rec["last_state_action_logits_finite"] = bool(torch.stack(fin_parts).all().item())
                    rec["start_states_finite"] = bool(torch.stack([torch.isfinite(x).all() for x in out["S0"]]).all().item())
                    rec["last_action_abs_mean"] = float(lastA.detach().double().abs().mean().item())
                    rec["last_action_abs_max"] = float(lastA.detach().double().abs().max().item())
                    rec["last_contact_logit_mean"] = float(lastL.detach().double().mean().item())
                    rec["last_state_abs_max"] = float(torch.stack([x.detach().double().abs().max() for x in lastS]).max().item())
                except Exception as e:
                    rec["post_check_error"] = repr(e)
            imagine_records.append(rec)
            return out

        runner._imagine = wrapped_imagine

        # 7) wm_update wrapper
        orig_wm_update = runner.wm_update

        def wrapped_wm_update():
            it_idx = int(runner.it)
            snap = snapshot_module(runner.wm)
            captured = getattr(runner, "_captured_wm", None)
            cap_before = int(captured.num_captures) if captured is not None else None
            phase_ref["phase"] = f"iter_{it_idx + 1}_wm"
            if args.deadline_epoch is not None and time.time() > args.deadline_epoch:
                raise TimeoutError(f"deadline {args.deadline_epoch} exceeded before wm_update")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_wm_update()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            cap_after = int(captured.num_captures) if captured is not None else None
            wm_mode = "eager_no_graph" if captured is None else ("eager_warmup" if cap_before == 0 and cap_after == 0 else ("capture" if cap_before == 0 and cap_after > cap_before else "replay"))
            rec = {
                "call": len(wm_records),
                "iter_idx": it_idx,
                "iter_num": it_idx + 1,
                "elapsed_s": dt,
                "elapsed_ms": dt * 1e3,
                "capture_count_before": cap_before,
                "capture_count_after": cap_after,
                "captured_this_call": bool(cap_before is not None and cap_after > cap_before),
                "graph_mode": wm_mode,
                "no_complete_window": out is None,
            }
            if out is None:
                rec["all_finite"] = True
                wm_records.append(rec)
                print(f"[SMOKE] wm call={rec['call']} iter={it_idx + 1} NO COMPLETE WINDOW {dt*1e3:.1f}ms", flush=True)
                return out
            vals = to_floats_dict(out)
            rec["metrics"] = vals
            rec["losses_finite"] = all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals.values())
            upd = module_update_info(runner.wm, snap)
            rec.update(upd)
            rec["all_finite"] = bool(rec["losses_finite"] and upd["params_finite"] and upd["grad_finite"])
            rec["optimizer_steps"] = optimizer_step_snapshot(runner.opt_wm)
            try:
                rec["cuda_mem_allocated_mb"] = float(torch.cuda.memory_allocated() / 2**20)
                rec["cuda_max_mem_allocated_mb"] = float(torch.cuda.max_memory_allocated() / 2**20)
            except Exception:
                pass
            wm_records.append(rec)
            if rec["call"] < 3 or rec["captured_this_call"] or rec["call"] % 10 == 9 or rec["call"] == 0:
                print(
                    f"[SMOKE] wm call={rec['call']} iter={it_idx + 1} loss={vals.get('wm', float('nan')):.4f} "
                    f"e8={vals.get('wm8', float('nan')):.4f} bce={vals.get('bce', float('nan')):.4f} "
                    f"grad_l2={upd['grad_l2']:.4f} delta_l2={upd['delta_l2']:.3e} "
                    f"cap={cap_before}->{cap_after} {dt*1e3:.1f}ms finite={rec['all_finite']}",
                    flush=True,
                )
            return out

        runner.wm_update = wrapped_wm_update

        # 8) policy_update wrapper
        orig_policy_update = runner.policy_update

        def wrapped_policy_update():
            it_idx = int(runner.it)
            snap_actor = snapshot_module(runner.ac.actor)
            snap_ac = snapshot_module(runner.ac)
            snap_critic = snapshot_module(runner.critic)
            captured = getattr(runner, "_captured_policy", None)
            cap_before = int(captured.num_captures) if captured is not None else None
            phase_ref["phase"] = f"iter_{it_idx + 1}_policy"
            if args.deadline_epoch is not None and time.time() > args.deadline_epoch:
                raise TimeoutError(f"deadline {args.deadline_epoch} exceeded before policy_update")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_policy_update()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            cap_after = int(captured.num_captures) if captured is not None else None
            pi, v, ir, gn, surv, terms = out
            scalar = to_floats_dict({"pi_loss": pi, "critic_value_loss": v, "imagination_reward": ir, "actor_grad_norm_reported": gn, "imagination_survival": surv})
            term_vals = to_floats_dict(terms)
            actor_info = module_update_info(runner.ac.actor, snap_actor)
            ac_info = module_update_info(runner.ac, snap_ac)
            critic_info = module_update_info(runner.critic, snap_critic)
            pol_mode = "eager_no_graph" if captured is None else ("eager_warmup" if cap_before == 0 and cap_after == 0 else ("capture" if cap_before == 0 and cap_after > cap_before else "replay"))
            rec = {
                "call": len(policy_records),
                "iter_idx": it_idx,
                "iter_num": it_idx + 1,
                "elapsed_s": dt,
                "elapsed_ms": dt * 1e3,
                "capture_count_before": cap_before,
                "capture_count_after": cap_after,
                "captured_this_call": bool(cap_before is not None and cap_after > cap_before),
                "graph_mode": pol_mode,
                "metrics": scalar,
                "reward_terms": term_vals,
                "actor": actor_info,
                "ac": ac_info,
                "critic": critic_info,
                "losses_finite": all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in scalar.values()),
                "reward_terms_finite": all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in term_vals.values()),
                "params_finite": bool(actor_info["params_finite"] and ac_info["params_finite"] and critic_info["params_finite"]),
                "optimizer_steps": {
                    "opt_pi": optimizer_step_snapshot(runner.opt_pi),
                    "opt_v": optimizer_step_snapshot(runner.opt_v),
                    "opt_wm": optimizer_step_snapshot(runner.opt_wm),
                },
                "cuda_mem_allocated_mb": float(torch.cuda.memory_allocated() / 2**20),
                "cuda_max_mem_allocated_mb": float(torch.cuda.max_memory_allocated() / 2**20),
                "cuda_mem_reserved_mb": float(torch.cuda.memory_reserved() / 2**20),
            }
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                rec["cuda_mem_free_mb"] = float(free_b / 2**20)
                rec["cuda_mem_total_mb"] = float(total_b / 2**20)
            except Exception:
                pass
            rec["all_finite"] = bool(rec["losses_finite"] and rec["reward_terms_finite"] and rec["params_finite"] and actor_info["grad_finite"] and critic_info["grad_finite"])
            policy_records.append(rec)
            print(
                f"[SMOKE] policy call={rec['call']} iter={it_idx + 1} loss={scalar['pi_loss']:.4f} v={scalar['critic_value_loss']:.5f} "
                f"imag_r={scalar['imagination_reward']:.4f} surv={scalar['imagination_survival']:.4f} gn={scalar['actor_grad_norm_reported']:.4f} "
                f"actor_dl2={actor_info['delta_l2']:.3e} actor_grad_l2={actor_info['grad_l2']:.4f} "
                f"critic_dl2={critic_info['delta_l2']:.3e} critic_grad_l2={critic_info['grad_l2']:.4f} "
                f"cap={cap_before}->{cap_after} {dt*1e3:.0f}ms finite={rec['all_finite']}",
                flush=True,
            )
            return out

        runner.policy_update = wrapped_policy_update

        # 9) save hook
        orig_save = runner.save

        def wrapped_save(path, infos=None):
            t0 = time.perf_counter()
            out = orig_save(path, infos) if infos is not None else orig_save(path)
            dt = time.perf_counter() - t0
            model_path = Path(path)
            sidecar_path = Path(runner._sidecar(str(path)))
            files = [file_manifest(f) for f in (model_path, sidecar_path) if f.is_file()]
            sidecar_iter = model_iter = None
            try:
                sidecar_iter = int(torch.load(sidecar_path, map_location="cpu", weights_only=False)["iteration"])
            except Exception:
                pass
            try:
                model_d = torch.load(model_path, map_location="cpu", weights_only=True)
                model_iter = int(model_d["iter"])
            except Exception:
                pass
            rec = {
                "call": len(save_records),
                "iter": int(runner.it),
                "path": str(model_path),
                "elapsed_s": dt,
                "files": files,
                "model_iter_field": model_iter,
                "sidecar_iteration": sidecar_iter,
                "iteration_matches": bool(model_iter == sidecar_iter == int(runner.it)),
            }
            save_records.append(rec)
            print(
                f"[SMOKE] save call={rec['call']} iter={rec['iter']} {dt:.3f}s "
                + " ".join(f"{f['name']}={f['size_bytes']}B" for f in files)
                + f" iter_match={rec['iteration_matches']}",
                flush=True,
            )
            return out

        runner.save = wrapped_save

        # ---- real training loop ----
        phase_ref["phase"] = "learn"
        torch.cuda.synchronize()
        t_learn = time.perf_counter()
        print(
            f"[SMOKE] calling runner.learn(num_learning_iterations={agent_cfg.max_iterations}, "
            f"init_at_random_ep_len={getattr(agent_cfg, 'init_at_random_ep_len', False)})",
            flush=True,
        )
        writer_state["status"] = "completed"
        try:
            runner.learn(
                num_learning_iterations=agent_cfg.max_iterations,
                init_at_random_ep_len=getattr(agent_cfg, "init_at_random_ep_len", False),
            )
        except KeyboardInterrupt:
            writer_state["status"] = "interrupted"
            print("[SMOKE] KeyboardInterrupt during learn; attempting state save for diagnosis", flush=True)
            try:
                torch.cuda.synchronize()
                if getattr(runner, "training_ready", False):
                    p = run_dir / f"model_{int(runner.it)}_interrupted.pt"
                    runner.save(str(p))
                    print(f"[SMOKE] interrupted checkpoint saved to {p}", flush=True)
            except Exception as e:
                print(f"[SMOKE] interrupted save failed: {e!r}", flush=True)
            raise
        finally:
            torch.cuda.synchronize()
            learn_wall["learn_wall_s"] = time.perf_counter() - t_learn
            print(f"[SMOKE] learn returned/raised after {learn_wall['learn_wall_s']:.3f}s it={runner.it} sim_steps={runner.sim_steps}", flush=True)
        phase_ref["phase"] = "done"
        print(
            f"[SMOKE] DONE tag={args.tag} it={runner.it} sim_steps={runner.sim_steps} "
            f"collect_calls={len(collect_records)} wm_calls={len(wm_records)} policy_calls={len(policy_records)} "
            f"saves={len(save_records)} learn_wall_s={learn_wall.get('learn_wall_s')}",
            flush=True,
        )

    except BaseException as e:
        writer_state["status"] = "interrupted" if isinstance(e, (KeyboardInterrupt, TimeoutError)) else "failed"
        tb = traceback.format_exc()
        writer_state["error"] = tb
        print(f"[SMOKE] ERROR status={writer_state['status']} {e!r}\n{tb}", flush=True)
        raise
    finally:
        try:
            monitor.stop()
        except Exception:
            pass
        try:
            finalize(writer_state["status"], writer_state["error"])
        except Exception as e:
            print(f"[SMOKE] finalize failed: {e!r}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
