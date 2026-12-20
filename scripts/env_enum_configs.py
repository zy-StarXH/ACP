#!/usr/bin/env python3
"""E05: enumerate all ACP task/config definitions and instantiate their configs.

Writes artifacts/phase0/environment/acp_configs.{json,txt}. Read-only with respect to
project code/datasets; process-scoped HOME and dataset symlink stay under tmp/.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import inspect
import json
import os
import re
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_common import ROOT, SANDBOX_HOME, sandbox_home  # noqa: E402

sandbox_home()
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

DATASET_DIR = ROOT / "datasets" / "raw" / "unitree_g1_parkour_94201b8e"
# InstinctMJ's default MOTION_FOLDER is ~/Datasets/acp/acp_motions_v1_50hz. Point it
# at the arrived dataset inside the sandbox HOME so cfg factories can be instantiated.
sandbox_dataset = SANDBOX_HOME / "Datasets" / "acp" / "acp_motions_v1_50hz"
if DATASET_DIR.is_dir():
    sandbox_dataset.parent.mkdir(parents=True, exist_ok=True)
    if not sandbox_dataset.exists():
        sandbox_dataset.symlink_to(DATASET_DIR, target_is_directory=True)

OUT_DIR = ROOT / "artifacts" / "phase0" / "environment"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def qual(obj: Any) -> str | None:
    if obj is None:
        return None
    mod = getattr(obj, "__module__", None)
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    if name is None:
        return repr(obj)
    return f"{mod}.{name}" if mod else name


def short_repr(v: Any, maxlen: int = 160) -> str:
    try:
        s = repr(v)
    except Exception:  # noqa: BLE001
        s = f"<repr-error {type(v).__name__}>"
    if len(s) > maxlen:
        s = s[: maxlen - 3] + "..."
    return s


def serial(v: Any, depth: int = 0) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
            return str(v)
        return v
    if isinstance(v, enum.Enum):
        return v.name
    if isinstance(v, (Path, os.PathLike)):
        return str(v)
    if isinstance(v, (types.FunctionType, types.BuiltinFunctionType, type)):
        return qual(v)
    if isinstance(v, bytes):
        return f"<bytes {len(v)}>"
    if isinstance(v, (list, tuple)):
        if depth >= 3:
            return short_repr(v)
        if len(v) > 64:
            return [serial(x, depth + 1) if i < 8 else "..." for i, x in enumerate(v)]
        return [serial(x, depth + 1) for x in v]
    if isinstance(v, dict):
        if depth >= 3:
            return short_repr(v)
        return {str(k): serial(val, depth + 1) for k, val in list(v.items())[:80]}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        if depth >= 2:
            return {
                "__class__": qual(type(v)),
                **{
                    f.name: serial(getattr(v, f.name), depth + 1)
                    for f in dataclasses.fields(v)
                    if f.name in ("name", "class_type", "func", "func_name", "mode", "weight", "stiffness", "damping", "effort_limit")
                },
            }
        return {
            "__class__": qual(type(v)),
            **{f.name: serial(getattr(v, f.name), depth + 1) for f in dataclasses.fields(v)},
        }
    return short_repr(v)


def head_doc(obj: Any) -> str | None:
    doc = inspect.getdoc(obj)
    return doc.splitlines()[0] if doc else None


def summarize_sim(cfg: Any) -> dict:
    out = {}
    sim = getattr(cfg, "sim", None)
    if sim is None:
        return out
    for f in dataclasses.fields(sim):
        if f.name == "mujoco":
            mc = getattr(sim, "mujoco")
            out["mujoco"] = {mf.name: serial(getattr(mc, mf.name)) for mf in dataclasses.fields(mc)}
        else:
            out[f.name] = serial(getattr(sim, f.name))
    return out


def summarize_scene(cfg: Any) -> dict:
    scene = getattr(cfg, "scene", None)
    if scene is None:
        return {}
    out: dict = {"class": qual(type(scene))}
    for f in ("num_envs", "env_spacing"):
        if hasattr(scene, f):
            out[f] = serial(getattr(scene, f))
    entities = {}
    for name, ent in (getattr(scene, "entities", None) or {}).items():
        rec: dict = {"class": qual(type(ent))}
        spec_fn = getattr(ent, "spec_fn", None)
        rec["spec_fn"] = qual(spec_fn)
        init = getattr(ent, "init_state", None)
        if init is not None:
            rec["init_state"] = serial(init)
        art = getattr(ent, "articulation", None)
        if art is not None and hasattr(art, "actuators"):
            rec["num_actuators"] = len(art.actuators)
            rec["actuators"] = []
            for act in art.actuators:
                d = {"class": qual(type(act))}
                for af in ("target_names_expr", "stiffness", "damping", "effort_limit", "delay_min_lag", "delay_max_lag"):
                    if hasattr(act, af):
                        d[af] = serial(getattr(act, af))
                rec["actuators"].append(d)
        entities[name] = rec
    out["entities"] = entities
    sensors = []
    for s in getattr(scene, "sensors", None) or ():
        d = {"name": getattr(s, "name", None), "class": qual(type(s))}
        for sf in ("update_period", "history_length", "depth_range", "enable_noise", "shape"):
            if hasattr(s, sf):
                d[sf] = serial(getattr(s, sf))
        sensors.append(d)
    out["sensors"] = sensors
    terrain = getattr(scene, "terrain", None)
    if terrain is not None:
        d = {"class": qual(type(terrain))}
        tg = getattr(terrain, "terrain_generator", None)
        if tg is not None:
            d["terrain_generator_class"] = qual(type(tg))
            for tf in ("num_rows", "num_cols", "size", "curriculum"):
                if hasattr(tg, tf):
                    d[tf] = serial(getattr(tg, tf))
            subs = getattr(tg, "sub_terrains", None) or {}
            d["sub_terrains"] = {
                k: {"class": qual(type(v)), "proportion": serial(getattr(v, "proportion", None))}
                for k, v in subs.items()
            }
        out["terrain"] = d
    viewer = getattr(cfg, "viewer", None)
    if viewer is not None and dataclasses.is_dataclass(viewer):
        out["viewer"] = {f.name: serial(getattr(viewer, f.name)) for f in dataclasses.fields(viewer)}
    return out


def summarize_terms(terms: Any) -> dict:
    out = {}
    if isinstance(terms, dict):
        for group, val in terms.items():
            if dataclasses.is_dataclass(val) and hasattr(val, "terms"):
                trecs = {}
                for tn, tc in val.terms.items():
                    trec = {
                        "func": qual(getattr(tc, "func", None)),
                        "history_length": serial(getattr(tc, "history_length", None)),
                        "scale": serial(getattr(tc, "scale", None)),
                        "noise": qual(type(getattr(tc, "noise", None))) if getattr(tc, "noise", None) is not None else None,
                        "params_keys": sorted((getattr(tc, "params", None) or {}).keys()),
                    }
                    trecs[tn] = trec
                out[group] = {
                    "class": qual(type(val)),
                    "concatenate_terms": serial(getattr(val, "concatenate_terms", None)),
                    "enable_corruption": serial(getattr(val, "enable_corruption", None)),
                    "terms": trecs,
                }
            elif isinstance(val, dict):
                out[group] = {
                    k: {
                        "class": qual(type(tc)),
                        "func": qual(getattr(tc, "func", None)),
                        "weight": serial(getattr(tc, "weight", None)),
                        "mode": serial(getattr(tc, "mode", None)),
                        "time_out": serial(getattr(tc, "time_out", None)),
                        "params_keys": sorted((getattr(tc, "params", None) or {}).keys()),
                    }
                    for k, tc in val.items()
                }
            else:
                out[group] = {
                    "class": qual(type(val)),
                    "func": qual(getattr(val, "func", None)),
                    "weight": serial(getattr(val, "weight", None)),
                    "mode": serial(getattr(val, "mode", None)),
                    "time_out": serial(getattr(val, "time_out", None)),
                    "params_keys": sorted((getattr(val, "params", None) or {}).keys()),
                }
    else:
        out = {"type": qual(type(terms))}
    return out


def summarize_env_cfg(cfg: Any) -> dict:
    out: dict = {
        "class": qual(type(cfg)),
        "doc": head_doc(type(cfg)),
        "fields": {},
        "sim": summarize_sim(cfg),
        "scene": summarize_scene(cfg),
        "observations": summarize_terms(getattr(cfg, "observations", None)),
        "actions": summarize_terms(getattr(cfg, "actions", None)),
        "rewards": summarize_terms(getattr(cfg, "rewards", None)),
        "terminations": summarize_terms(getattr(cfg, "terminations", None)),
        "events": summarize_terms(getattr(cfg, "events", None)),
        "commands": summarize_terms(getattr(cfg, "commands", None)),
        "curriculum": summarize_terms(getattr(cfg, "curriculum", None)),
    }
    for f in dataclasses.fields(cfg):
        if f.name in (
            "scene",
            "sim",
            "observations",
            "actions",
            "rewards",
            "terminations",
            "events",
            "commands",
            "curriculum",
            "viewer",
        ):
            continue
        if f.name.startswith("_"):
            continue
        out["fields"][f.name] = serial(getattr(cfg, f.name))
    if hasattr(cfg, "viewer") and dataclasses.is_dataclass(getattr(cfg, "viewer")):
        out["viewer"] = {f.name: serial(getattr(cfg.viewer, f.name)) for f in dataclasses.fields(cfg.viewer)}
    return out


def summarize_rl_cfg(cfg: Any) -> dict:
    out: dict = {"class": qual(type(cfg)), "doc": head_doc(type(cfg)), "fields": {}}
    if dataclasses.is_dataclass(cfg):
        for f in dataclasses.fields(cfg):
            if f.name.startswith("_"):
                continue
            val = getattr(cfg, f.name)
            if dataclasses.is_dataclass(val) and not isinstance(val, type):
                out["fields"][f.name] = {
                    "__class__": qual(type(val)),
                    **{sf.name: serial(getattr(val, sf.name), 1) for sf in dataclasses.fields(val)},
                }
            else:
                out["fields"][f.name] = serial(val, 1)
    return out


def collect_config_symbols(prefix: str) -> list[dict]:
    import pkgutil

    import instinct_mj

    pkg = importlib.import_module(prefix)
    records = []
    modules = [pkg]
    for info in pkgutil.walk_packages(pkg.__path__, prefix=prefix + "."):
        try:
            modules.append(importlib.import_module(info.name))
        except Exception as exc:  # noqa: BLE001
            records.append({"module": info.name, "import_error": f"{type(exc).__name__}: {exc}"})
    seen = set()
    for mod in modules:
        mod_name = getattr(mod, "__name__", None)
        if mod_name is None:
            continue
        for name, obj in sorted(vars(mod).items()):
            if name.startswith("_") or getattr(obj, "__module__", None) != mod_name:
                continue
            is_cfg = isinstance(obj, type) and ("Cfg" in name or name.endswith("Configs"))
            is_factory = isinstance(obj, (types.FunctionType,)) and (
                name.startswith(("make_", "g1_", "get_")) or "cfg" in name.lower()
            )
            is_literal = name in ("TrackerPerception", "TRACKER_PERCEPTION_MODES")
            if not (is_cfg or is_factory or is_literal):
                continue
            key = (mod_name, name)
            if key in seen:
                continue
            seen.add(key)
            rec: dict = {"module": mod_name, "name": name}
            if isinstance(obj, type):
                rec["kind"] = "dataclass" if dataclasses.is_dataclass(obj) else "class"
                rec["qualname"] = qual(obj)
                rec["bases"] = [qual(b) for b in getattr(obj, "__mro__", ())[1:-1]]
                if dataclasses.is_dataclass(obj):
                    rec["fields"] = [
                        {"name": f.name, "default": short_repr(f.default if f.default is not dataclasses.MISSING else f.default_factory, 100)
                         if (f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING) else "<required>"}
                        for f in dataclasses.fields(obj)
                    ]
                rec["doc"] = head_doc(obj)
            else:
                rec["kind"] = "function" if isinstance(obj, types.FunctionType) else "constant"
                rec["qualname"] = qual(obj)
                if isinstance(obj, types.FunctionType):
                    rec["signature"] = str(inspect.signature(obj))
                else:
                    rec["value"] = serial(obj)
                rec["doc"] = head_doc(obj)
            records.append(rec)
    return records


def scan_env_vars() -> list[dict]:
    roots = [
        ROOT / "InstinctMJ/src/instinct_mj/tasks/acp",
        ROOT / "InstinctMJ/src/instinct_mj/rl/acp",
        ROOT / "InstinctMJ/src/instinct_mj/scripts/acp",
    ]
    out = []
    pat = re.compile(r'os\.environ(?:\.get)?\s*[\[(]\s*["\']([A-Z0-9_]+)["\'](?:\s*,\s*["\']([^"\']+)["\'])?')
    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.py")):
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                for m in pat.finditer(line):
                    out.append(
                        {
                            "var": m.group(1),
                            "default": m.group(2),
                            "file": str(p.relative_to(ROOT)),
                            "line": i,
                            "code": line.strip()[:160],
                        }
                    )
    return out


def main() -> int:
    import mjlab  # noqa: F401
    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks import registry as reg
    from instinct_mj.tasks.registry import (
        list_tasks,
        load_env_cfg,
        load_env_cls,
        load_instinct_rl_cfg,
        load_runner_cls,
        load_vecenv_cls,
    )

    all_tasks = list_tasks()
    acp_tasks = [t for t in all_tasks if "ACP" in t.upper()]
    out: dict = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "dataset_symlink": str(sandbox_dataset) if sandbox_dataset.exists() else None,
        "dataset_symlink_target": str(sandbox_dataset.resolve()) if sandbox_dataset.exists() else None,
        "all_registered_task_count": len(all_tasks),
        "all_registered_tasks": all_tasks,
        "acp_task_count": len(acp_tasks),
        "acp_tasks": {},
        "config_symbols": collect_config_symbols("instinct_mj.tasks.acp")
        + collect_config_symbols("instinct_mj.rl.acp"),
        "env_vars": scan_env_vars(),
        "default_motion_folder": None,
    }
    try:
        import instinct_mj.tasks.acp.config.g1.acp_tracking_cfg as atc

        out["default_motion_folder"] = atc.MOTION_FOLDER
    except Exception as exc:  # noqa: BLE001
        out["default_motion_folder_error"] = f"{type(exc).__name__}: {exc}"

    errors = {}
    for task in acp_tasks:
        rec: dict = {"task_id": task}
        try:
            tc = reg._REGISTRY[task]
            rec["entry_points"] = {
                "env": tc.env_entry_point,
                "vecenv": tc.vecenv_entry_point,
                "runner": tc.runner_entry_point,
            }
            rec["env_cfg_class"] = qual(type(load_env_cfg(task, play=False)))
            rec["play_env_cfg_class"] = qual(type(load_env_cfg(task, play=True)))
            rec["rl_cfg_class"] = qual(type(load_instinct_rl_cfg(task)))
            rec["env_cls"] = qual(load_env_cls(task))
            rec["vecenv_cls"] = qual(load_vecenv_cls(task))
            rec["runner_cls"] = qual(load_runner_cls(task))
            rec["env_cfg"] = summarize_env_cfg(load_env_cfg(task, play=False))
            rec["play_env_cfg"] = summarize_env_cfg(load_env_cfg(task, play=True))
            rec["rl_cfg"] = summarize_rl_cfg(load_instinct_rl_cfg(task))
        except Exception as exc:  # noqa: BLE001
            import traceback

            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
            errors[task] = rec["error"]
        out["acp_tasks"][task] = rec

    out["errors"] = errors
    out["ok"] = len(errors) == 0 and len(acp_tasks) > 0

    json_path = OUT_DIR / "acp_configs.json"
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n")

    lines = []
    lines.append(f"E05 ACP configs enumeration {out['timestamp']}")
    lines.append(f"python: {sys.executable}")
    lines.append(f"registered tasks total: {len(all_tasks)}; ACP tasks: {len(acp_tasks)}; ok={out['ok']}")
    lines.append(f"default MOTION_FOLDER: {out['default_motion_folder']}")
    lines.append("")
    for task in acp_tasks:
        rec = out["acp_tasks"][task]
        lines.append(f"== {task} ==")
        if "error" in rec:
            lines.append(f"  ERROR: {rec['error']}")
            continue
        lines.append(f"  env_cfg: {rec['env_cfg_class']}")
        lines.append(f"  play_env_cfg: {rec['play_env_cfg_class']}")
        lines.append(f"  rl_cfg: {rec['rl_cfg_class']}")
        lines.append(f"  entry_points: {rec['entry_points']}")
        lines.append(f"  runtime classes: env={rec['env_cls']} vecenv={rec['vecenv_cls']} runner={rec['runner_cls']}")
        ec = rec["env_cfg"]
        fields = ec["fields"]
        lines.append(
            "  env: num_envs={} decimation={} dt={} episode_len_s={} tracker_perception={} simplified_collision={} run_name={}".format(
                ec["scene"].get("num_envs"),
                fields.get("decimation"),
                ec["sim"].get("mujoco", {}).get("timestep"),
                fields.get("episode_length_s"),
                fields.get("tracker_perception"),
                fields.get("simplified_collision"),
                fields.get("run_name"),
            )
        )
        lines.append(
            "  obs_groups={} action_terms={} reward_groups={} terminations={} events={} commands={} sensors={}".format(
                {g: list(v.get("terms", {}).keys()) for g, v in ec["observations"].items()},
                list(ec["actions"].keys()),
                {g: (list(v.keys()) if isinstance(v, dict) and "class" not in v else [g]) for g, v in ec["rewards"].items()},
                list(ec["terminations"].keys()),
                list(ec["events"].keys()),
                list(ec["commands"].keys()),
                [s.get("name") for s in ec["scene"].get("sensors", [])],
            )
        )
        pfields = rec["play_env_cfg"]["fields"]
        lines.append(
            "  play: num_envs={} tracker_perception={} run_name={} viewer={}".format(
                rec["play_env_cfg"]["scene"].get("num_envs"),
                pfields.get("tracker_perception"),
                pfields.get("run_name"),
                rec["play_env_cfg"].get("viewer"),
            )
        )
        rf = rec["rl_cfg"]["fields"]
        lines.append(
            "  rl: experiment={} max_iters={} policy={} contact_source={} train_planner={}".format(
                rf.get("experiment_name"),
                rf.get("max_iterations"),
                rf.get("policy", {}).get("__class__") if isinstance(rf.get("policy"), dict) else rf.get("policy"),
                rf.get("contact_source"),
                rf.get("train_planner"),
            )
        )
        lines.append("")
    lines.append(f"config symbol records: {len(out['config_symbols'])}")
    for sym in out["config_symbols"]:
        if sym.get("module") == "instinct_mj.tasks.acp.config.g1.__init__" or (
            "config/g1" in sym.get("module", "") or "config" in sym.get("module", "")
        ):
            lines.append(f"  {sym.get('module')}.{sym.get('name')} [{sym.get('kind')}] {sym.get('qualname', '')}")
    lines.append("")
    lines.append("env var references:")
    for ev in out["env_vars"]:
        lines.append(f"  {ev['var']} default={ev['default']!r} at {ev['file']}:{ev['line']}")
    txt_path = OUT_DIR / "acp_configs.txt"
    txt_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:220]))
    if errors:
        print("ERRORS:", json.dumps(errors, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
