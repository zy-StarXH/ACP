"""Seed the independent evaluator only.

``eval_tracker`` has no seed flag. This module sets Python, NumPy and Torch,
then assigns ``cfg.seed`` before the environment is constructed. The
environment's own ``seed()`` calls ``mjlab.utils.random.seed_rng``, which
seeds those generators again and also initialises Warp. Success thresholds
are not touched, and the upstream file is not edited.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

EVAL_SEED = 42

ENV_INIT_SNIPPET = "self.cfg.seed = self.seed(self.cfg.seed)"
SEED_RNG_SNIPPETS = (
    "random.seed(seed)",
    "np.random.seed(seed)",
    "torch.manual_seed(seed)",
    "wp.rand_init(wp.int32(seed))",
    "torch_deterministic: bool = False",
    "MuJoCo Warp is not fully deterministic",
)


def seed_sidecar(out: Path) -> Path:
    return out.with_name(out.name + ".seed.json")


def ensure_hash_seed(seed: int = EVAL_SEED) -> None:
    """Restart this interpreter once so PYTHONHASHSEED is real.

    Assigning the variable inside a running process does not change the hash
    seed CPython already chose. ``seed_rng`` does that assignment too late.
    """
    wanted = str(seed)
    if os.environ.get("PYTHONHASHSEED") == wanted:
        return
    if os.environ.get("P1EVAL_HASH_REEXEC") == "1":
        raise SystemExit(f"PYTHONHASHSEED stayed {os.environ.get('PYTHONHASHSEED')!r} after restart")
    os.environ["PYTHONHASHSEED"] = wanted
    os.environ["P1EVAL_HASH_REEXEC"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)


def host_seed(seed: int = EVAL_SEED, *, allow_cuda: bool) -> dict:
    """Seed the host generators. Warp is left to the environment's seed_rng."""
    if not allow_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return {
        "seed": seed,
        "random": True,
        "numpy": True,
        "torch_manual_seed": True,
        "cuda_available": bool(torch.cuda.is_available()),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
    }


def install_env_seed(module, seed: int, observed: dict) -> None:
    """Patch one loaded eval_tracker module so its env cfg receives ``seed``.

    Only ``cfg.seed`` is written. The factory calls the original class.
    """
    orig_cfg = module.load_env_cfg
    orig_cls = module.load_env_cls

    def load_env_cfg(task):
        cfg = orig_cfg(task)
        cfg.seed = int(seed)
        observed["cfg_seed_assigned"] = int(cfg.seed)
        return cfg

    def load_env_cls(task):
        cls = orig_cls(task)

        def factory(*args, **kwargs):
            env = cls(*args, **kwargs)
            cfg = kwargs.get("cfg", args[0] if args else None)
            observed["cfg_seed_after_init"] = getattr(cfg, "seed", None)
            return env

        return factory

    module.load_env_cfg = load_env_cfg
    module.load_env_cls = load_env_cls


def source_hooks(project_root: Path) -> dict:
    env_text = (project_root / "mjlab/src/mjlab/envs/manager_based_rl_env.py").read_text()
    rng_text = (project_root / "mjlab/src/mjlab/utils/random.py").read_text()
    tracker = (project_root / "InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py").read_text()
    return {
        "env_consumes_cfg_seed": ENV_INIT_SNIPPET in env_text and "if self.cfg.seed is not None:" in env_text,
        "seed_calls_seed_rng": "random_utils.seed_rng(seed)" in env_text,
        "seed_rng_covers": [line for line in SEED_RNG_SNIPPETS if line in rng_text],
        "seed_rng_complete": all(line in rng_text for line in SEED_RNG_SNIPPETS),
        "upstream_has_seed_flag": "--seed" in tracker,
        "upstream_sets_cfg_seed": "cfg.seed" in tracker,
    }


def host_seed_repeatable() -> dict:
    def draw() -> list[float]:
        host_seed(EVAL_SEED, allow_cuda=False)
        import random

        import numpy as np
        import torch

        return [random.random(), float(np.random.random()), float(torch.rand(()).item())]

    first = draw()
    second = draw()
    host_seed(EVAL_SEED + 1, allow_cuda=False)
    import random

    import numpy as np
    import torch

    other = [random.random(), float(np.random.random()), float(torch.rand(()).item())]
    return {
        "repeat_equal": first == second,
        "other_seed_differs": other != first,
        "cuda_available": bool(torch.cuda.is_available()),
    }


def patch_does_not_touch_thresholds() -> dict:
    class Cfg:
        seed = None
        xy_end = 0.5
        mode = "robust"

    class Env:
        def __init__(self, cfg, device):
            self.cfg = cfg
            self.device = device

    class Module:
        def load_env_cfg(self, task):
            del task
            return Cfg()

        def load_env_cls(self, task):
            del task
            return Env

    observed: dict = {}
    module = Module()
    install_env_seed(module, EVAL_SEED, observed)
    cfg = module.load_env_cfg("Instinct-ACP-Track-G1-v1")
    env = module.load_env_cls("Instinct-ACP-Track-G1-v1")(cfg=cfg, device="cpu")
    return {
        "assigned": observed.get("cfg_seed_assigned"),
        "after_init": observed.get("cfg_seed_after_init"),
        "xy_end": cfg.xy_end,
        "mode": cfg.mode,
        "device": env.device,
        "ok": observed.get("cfg_seed_assigned") == EVAL_SEED
        and observed.get("cfg_seed_after_init") == EVAL_SEED
        and cfg.xy_end == 0.5
        and cfg.mode == "robust",
    }


def limitations() -> list[str]:
    return [
        "PYTHONHASHSEED only takes effect if the interpreter is started with it. The wrapper restarts itself once when it is missing. seed_rng writes the variable too late to change the running interpreter.",
        "The environment calls seed_rng(seed) with torch_deterministic left at its default False, so deterministic algorithms stay off. The wrapper does not turn them on.",
        "mjlab records that MuJoCo Warp is not fully deterministic. The same seed can still diverge across devices or Warp versions.",
        "cfg.seed is injected only by this wrapper. python -m instinct_mj.scripts.acp.eval_tracker leaves the environment seed as None.",
        "The upstream JSON does not store the seed, the thresholds, or the category. The wrapper writes a sidecar next to --out, and the 28-class table is a separate offline file.",
        "Action noise, reset noise and startup randomization stay at the robust defaults. Seeding changes the draw sequence, not the success rule.",
    ]


def evidence(project_root: Path) -> dict:
    hooks = source_hooks(project_root)
    draws = host_seed_repeatable()
    patch = patch_does_not_touch_thresholds()
    ok = (
        hooks["env_consumes_cfg_seed"]
        and hooks["seed_calls_seed_rng"]
        and hooks["seed_rng_complete"]
        and not hooks["upstream_has_seed_flag"]
        and not hooks["upstream_sets_cfg_seed"]
        and draws["repeat_equal"]
        and draws["other_seed_differs"]
        and draws["cuda_available"] is False
        and patch["ok"]
    )
    return {
        "seed": EVAL_SEED,
        "ok": ok,
        "ran_eval": False,
        "hooks": hooks,
        "host_seed": draws,
        "patch": patch,
        "passed_to": ["PYTHONHASHSEED", "random", "numpy", "torch.manual_seed", "cfg.seed"],
        "env_then_calls": ["random.seed", "np.random.seed", "wp.rand_init", "torch.manual_seed"],
        "not_enabled": ["torch.use_deterministic_algorithms"],
        "limitations": limitations(),
    }


def write_evidence(project_root: Path, path: Path) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    payload = evidence(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    return payload


def main() -> None:
    project = Path("/root/gpufree-data/ACP")
    out = project / "artifacts/phase1/eval/reproducibility.json"
    payload = write_evidence(project, out)
    json.dump({"ok": payload["ok"], "cuda_available": payload["host_seed"]["cuda_available"]}, sys.stdout)
    sys.stdout.write("\n")
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
