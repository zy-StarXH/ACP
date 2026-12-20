#!/usr/bin/env python3
"""E02: environment version / path / import export / pip check verification.

Must be executed with the project Conda prefix interpreter:
  /root/gpufree-data/ACP/.conda/acp/bin/python scripts/env_verify.py

Sets a project-scoped HOME and caches so importing InstinctMJ (whose config module
calls write_acp_g1_mjcf to ~/.cache/instinct_mj) never writes outside the project.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SANDBOX_HOME = ROOT / "tmp" / "home"
SANDBOX_HOME.mkdir(parents=True, exist_ok=True)
os.environ["HOME"] = str(SANDBOX_HOME)
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

OUT_DIR = ROOT / "artifacts" / "phase0" / "environment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DISTRIBUTIONS = [
    "instinct-mj",
    "mjlab",
    "instinct-rl",
    "mujoco-core",
    "mujoco-warp",
    "warp-lang",
    "torch",
    "torchvision",
    "triton",
    "numpy",
    "scipy",
    "rsl-rl-lib",
    "tyro",
    "prettytable",
    "pyyaml",
    "opencv-python",
    "pyvista",
    "vtk",
    "mediapy",
    "onnxruntime",
    "onnxscript",
    "pytorch-kinematics",
    "scikit-learn",
    "numpy-quaternion",
    "pandas",
    "coacd",
    "shapely",
    "trimesh",
    "viser",
    "mjviser",
    "tensordict",
    "wandb",
    "tensorboard",
    "imageio-ffmpeg",
    "gymnasium",
    "cuda-toolkit",
    "nvidia-cublas",
    "nvidia-cudnn-cu13",
    "nvidia-cuda-runtime",
]

IMPORTS = [
    ("torch", None, ["cuda", "Tensor", "nn"]),
    ("mujoco", None, ["MjModel", "MjData", "MjSpec", "Renderer", "__version__"]),
    ("mujoco_warp", None, ["put_model", "put_data", "step", "forward", "reset_data"]),
    ("warp", None, ["launch", "ScopedDevice", "zeros", "array"]),
    ("mjlab", None, ["__file__"]),
    ("mjlab.envs", "ManagerBasedRlEnv", ["ManagerBasedRlEnv"]),
    ("mjlab.envs", "ManagerBasedRlEnvCfg", ["ManagerBasedRlEnvCfg"]),
    ("mjlab.sim", "Simulation", ["Simulation", "SimulationCfg", "MujocoCfg"]),
    ("mjlab.tasks.registry", "load_env_cfg", ["load_env_cfg", "list_tasks"]),
    ("mjlab.viewer", "OffscreenRenderer", ["OffscreenRenderer"]),
    ("instinct_mj", None, ["__file__"]),
    ("instinct_mj.tasks.registry", "list_tasks", ["list_tasks", "load_env_cfg", "load_instinct_rl_cfg", "load_runner_cls"]),
    ("instinct_mj.tasks.acp.env", "AcpRlEnv", ["AcpRlEnv", "ACP_ENV_ENTRY_POINT"]),
    ("instinct_mj.assets.acp_g1", "get_acp_g1_spec", ["get_acp_g1_spec", "ACP_G1_XML", "write_acp_g1_mjcf"]),
    ("instinct_mj.rl.acp.runner", "ACPRunner", ["ACPRunner"]),
    ("instinct_mj.rl.acp.stage3_runner", "ACPStage3Runner", ["ACPStage3Runner"]),
    ("instinct_rl", None, ["__file__"]),
]


def dist_info(name: str) -> dict:
    try:
        dist = md.distribution(name)
        return {
            "version": dist.version,
            "location": str(dist._path.parent) if getattr(dist, "_path", None) is not None else None,
            "requires_python": dist.metadata.get("Requires-Python"),
        }
    except md.PackageNotFoundError:
        return {"version": None, "location": None, "error": "not installed"}


def check_import(mod_name: str, attr: str | None, names: list[str]) -> dict:
    rec: dict = {"module": mod_name, "attr": attr, "required_names": names}
    try:
        mod = importlib.import_module(mod_name)
        rec["file"] = getattr(mod, "__file__", None)
        obj = getattr(mod, attr) if attr else mod
        rec["object"] = f"{getattr(obj, '__module__', mod_name)}.{getattr(obj, '__name__', attr)}"
        missing = [n for n in names if not hasattr(mod, n)]
        rec["missing"] = missing
        rec["ok"] = len(missing) == 0
    except Exception as exc:  # noqa: BLE001
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
    return rec


def under(path: str | None, bases: list[str]) -> bool | None:
    if not path:
        return None
    p = os.path.realpath(path)
    return any(p == b or p.startswith(b.rstrip("/") + "/") for b in bases)


def main() -> int:
    prefix = os.path.realpath(sys.prefix)
    expected_prefix = os.path.realpath(str(ROOT / ".conda/acp"))
    allowed_bases = [
        expected_prefix,
        os.path.realpath(str(ROOT / "mjlab")),
        os.path.realpath(str(ROOT / "InstinctMJ")),
    ]
    record: dict = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "host": os.uname().nodename,
        "platform": sys.platform,
        "python": {
            "version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "executable": sys.executable,
            "real_executable": os.path.realpath(sys.executable),
            "prefix": prefix,
            "base_prefix": os.path.realpath(sys.base_prefix),
            "expected_prefix": expected_prefix,
            "prefix_matches": prefix == expected_prefix,
            "is_venv": sys.prefix != sys.base_prefix,
            "conda_meta_exists": Path(expected_prefix, "conda-meta").is_dir(),
            "sys_path_site": [p for p in sys.path if "site-packages" in p],
            "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE"),
            "user_site_enabled": bool(getattr(sys, "flags", None) and sys.flags.no_user_site == 0),
        },
        "env": {
            k: os.environ.get(k)
            for k in [
                "HOME",
                "CONDA_PREFIX",
                "CONDA_DEFAULT_ENV",
                "CONDA_PKGS_DIRS",
                "CONDA_ENVS_PATH",
                "UV_PROJECT_ENVIRONMENT",
                "UV_CACHE_DIR",
                "XDG_CACHE_HOME",
                "TMPDIR",
                "VIRTUAL_ENV",
                "PYTHONPATH",
                "MUJOCO_GL",
                "PYTHONNOUSERSITE",
            ]
        },
        "distributions": {name: dist_info(name) for name in DISTRIBUTIONS},
        "imports": [],
    }
    for mod_name, attr, names in IMPORTS:
        rec = check_import(mod_name, attr, names)
        rec["file_under_project_or_prefix"] = under(rec.get("file"), allowed_bases)
        record["imports"].append(rec)

    # Distribution install locations: editable packages resolve to project dirs,
    # everything else must be inside .conda/acp.
    record["distribution_location_checks"] = {}
    for name, info in record["distributions"].items():
        location = info.get("location")
        if location is None:
            continue
        if name in ("instinct-mj", "mjlab", "instinct-rl"):
            # uv installs editable / git packages as .pth or direct_url metadata under the prefix
            record["distribution_location_checks"][name] = {
                "location": location,
                "in_prefix_or_project": under(location, allowed_bases),
            }
        else:
            record["distribution_location_checks"][name] = {
                "location": location,
                "in_prefix": under(location, [expected_prefix]),
            }

    # pip check
    pip_proc = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=120,
    )
    record["pip_check"] = {
        "cmd": [sys.executable, "-m", "pip", "check"],
        "returncode": pip_proc.returncode,
        "stdout": pip_proc.stdout.strip(),
        "stderr": pip_proc.stderr.strip(),
    }
    pip_ver = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True)
    record["pip_version"] = pip_ver.stdout.strip()

    # pip list snapshot
    pip_list = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True, timeout=120
    )
    if pip_list.returncode == 0:
        try:
            record["pip_list"] = json.loads(pip_list.stdout)
        except json.JSONDecodeError:
            record["pip_list_raw"] = pip_list.stdout
    else:
        record["pip_list_error"] = pip_list.stderr

    # Git commits and compat patch metadata
    def git(args: list[str], cwd: Path) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: {exc}"

    record["sources"] = {
        "InstinctMJ_head": git(["rev-parse", "HEAD"], ROOT / "InstinctMJ"),
        "InstinctMJ_dirty": git(["status", "--short"], ROOT / "InstinctMJ"),
        "mjlab_head": git(["rev-parse", "HEAD"], ROOT / "mjlab"),
        "mjlab_dirty": git(["status", "--short"], ROOT / "mjlab"),
    }

    # Task registry quick count (ACP tasks)
    try:
        from instinct_mj.tasks.registry import list_tasks as instinct_list_tasks

        tasks = instinct_list_tasks()
        record["instinct_task_count"] = len(tasks)
        record["acp_task_ids"] = sorted(t for t in tasks if "ACP" in t)
    except Exception as exc:  # noqa: BLE001
        record["task_registry_error"] = f"{type(exc).__name__}: {exc}"

    # Installed console scripts (package entry point exports) and task-list CLI smoke.
    bin_dir = Path(expected_prefix) / "bin"
    script_names = [
        "instinct-train",
        "instinct-play",
        "instinct-list-envs",
        "instinct-supermimic-eval",
        "instinct-amass-filter",
        "train",
        "play",
        "list-envs",
        "export-scene",
    ]
    record["console_scripts"] = {
        name: {"exists": (bin_dir / name).is_file(), "executable": os.access(bin_dir / name, os.X_OK)}
        for name in script_names
    }
    try:
        cli_env = os.environ.copy()
        cli_env["HOME"] = str(SANDBOX_HOME)
        cli_proc = subprocess.run(
            [str(bin_dir / "instinct-list-envs")],
            capture_output=True,
            text=True,
            env=cli_env,
            timeout=120,
        )
        out_path = OUT_DIR / "instinct_list_envs.txt"
        out_path.write_text(
            f"$ instinct-list-envs\nreturncode={cli_proc.returncode}\n--- stdout ---\n{cli_proc.stdout}\n--- stderr ---\n{cli_proc.stderr}\n"
        )
        listed = [ln.split("|")[2].strip() for ln in cli_proc.stdout.splitlines() if ln.count("|") >= 3 and "Instinct-" in ln]
        record["instinct_list_envs_cli"] = {
            "returncode": cli_proc.returncode,
            "stdout_file": str(out_path.relative_to(ROOT)),
            "listed_count": len(listed),
            "listed_acp_tasks": [t for t in listed if "ACP" in t],
        }
    except Exception as exc:  # noqa: BLE001
        record["instinct_list_envs_cli"] = {"error": f"{type(exc).__name__}: {exc}"}

    record["all_import_ok"] = all(r["ok"] for r in record["imports"])
    record["pip_check_ok"] = pip_proc.returncode == 0
    record["location_checks_ok"] = all(
        v.get("in_prefix_or_project", v.get("in_prefix", True)) for v in record["distribution_location_checks"].values()
    )

    json_path = OUT_DIR / "env_verify.json"
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    lines = []
    lines.append(f"E02 environment verification {record['timestamp']}")
    lines.append(f"python: {sys.version.splitlines()[0]}")
    lines.append(f"executable: {sys.executable} -> {os.path.realpath(sys.executable)}")
    lines.append(f"prefix: {prefix} (expected {expected_prefix}, matches={record['python']['prefix_matches']})")
    lines.append(f"base_prefix: {record['python']['base_prefix']}")
    lines.append(f"conda-meta: {record['python']['conda_meta_exists']}")
    lines.append(f"pip: {record['pip_version']}")
    lines.append(f"all_import_ok={record['all_import_ok']} pip_check_ok={record['pip_check_ok']} location_checks_ok={record['location_checks_ok']}")
    lines.append("")
    lines.append("Key distributions:")
    for name in [
        "instinct-mj",
        "mjlab",
        "instinct-rl",
        "torch",
        "torchvision",
        "mujoco-core",
        "mujoco-warp",
        "warp-lang",
        "numpy",
        "rsl-rl-lib",
        "trimesh",
        "viser",
        "mjviser",
    ]:
        info = record["distributions"][name]
        lines.append(f"  {name:18s} {str(info.get('version')):14s} {info.get('location')}")
    lines.append("")
    lines.append("Imports:")
    for r in record["imports"]:
        lines.append(f"  ok={r['ok']} {r['module']}" + (f".{r['attr']}" if r.get("attr") else "") + f" file={r.get('file')}")
        if not r["ok"]:
            lines.append(f"    error={r.get('error')} missing={r.get('missing')}")
    lines.append("")
    lines.append(
        "console scripts: "
        + ", ".join(f"{k}={'ok' if v['exists'] and v['executable'] else 'missing'}" for k, v in record["console_scripts"].items())
    )
    if "listed_count" in record.get("instinct_list_envs_cli", {}):
        lines.append(
            f"instinct-list-envs rc={record['instinct_list_envs_cli']['returncode']} listed={record['instinct_list_envs_cli']['listed_count']} acp={len(record['instinct_list_envs_cli']['listed_acp_tasks'])}"
        )
    lines.append("")
    lines.append(f"pip check rc={pip_proc.returncode}")
    if pip_proc.stdout.strip():
        lines.append(pip_proc.stdout.strip())
    if pip_proc.stderr.strip():
        lines.append("stderr: " + pip_proc.stderr.strip())
    lines.append("")
    lines.append("Sources:")
    lines.append(f"  InstinctMJ HEAD {record['sources']['InstinctMJ_head']}")
    lines.append("  InstinctMJ status:\n" + "\n".join("    " + x for x in record["sources"]["InstinctMJ_dirty"].splitlines()))
    lines.append(f"  mjlab HEAD {record['sources']['mjlab_head']}")
    lines.append(f"  mjlab status: {record['sources']['mjlab_dirty'] or '(clean)'}")
    txt_path = OUT_DIR / "env_verify.txt"
    txt_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if (record["all_import_ok"] and record["pip_check_ok"] and record["python"]["prefix_matches"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
