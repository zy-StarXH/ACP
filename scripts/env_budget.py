#!/usr/bin/env python3
"""Estimate locked dependency download/install budget and report current project usage.

Reads InstinctMJ/uv.lock (no network, no package imports) and selects the wheel that
would be installed for CPython 3.11 on Linux x86_64. The lock omits ``size`` for the
NVIDIA-index warp-lang wheel, so that wheel uses the size published on PyPI for the
same sha256 (150.1 MiB, see docs/environment.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "InstinctMJ" / "uv.lock"
WARP_NVIDIA_SIZE = 150_140_619  # bytes, PyPI warp_lang-1.20.0-py3-none-manylinux_2_28_x86_64.whl
WARP_NVIDIA_SHA = "18ac0c593fbb9f2686639daf7919f5fbbdb267800799193a279b760c3cba2ef0"


def wheel_score(url: str) -> int:
    fn = url.rsplit("/", 1)[-1]
    if "manylinux" in fn and "x86_64" in fn and any(t in fn for t in ("cp311", "abi3", "py3-none", "py2.py3")):
        return 0
    if "py3-none-any" in fn or "py2.py3-none-any" in fn:
        return 1
    if "manylinux" in fn and "x86_64" in fn:
        return 2
    if "linux_x86_64" in fn:
        return 3
    return 99


def lock_estimate() -> dict:
    lock = tomllib.loads(LOCK.read_text())
    rows = []
    skipped_editable = []
    for pkg in lock["package"]:
        src = pkg.get("source", {})
        if any(k in src for k in ("editable", "virtual", "directory", "git")):
            skipped_editable.append({"name": pkg["name"], "version": pkg.get("version"), "source": src})
            continue
        if pkg["name"] == "warp-lang" and "pypi.nvidia.com" in str(src):
            rows.append(
                {
                    "name": pkg["name"],
                    "version": pkg["version"],
                    "wheel": "warp_lang-1.20.0-py3-none-manylinux_2_28_x86_64.whl",
                    "size": WARP_NVIDIA_SIZE,
                    "sha256": WARP_NVIDIA_SHA,
                    "note": "size from PyPI metadata (same sha256); omitted in uv.lock",
                }
            )
            continue
        if pkg["name"] == "warp-lang" and "pypi.org" in str(src):
            continue  # darwin-only resolution entry
        wheels = pkg.get("wheels", [])
        if not wheels:
            rows.append({"name": pkg["name"], "version": pkg["version"], "wheel": None, "size": 0})
            continue
        best = sorted(wheels, key=lambda w: (wheel_score(w["url"]), w.get("size", 0)))[0]
        if wheel_score(best["url"]) >= 99:
            raise RuntimeError(f"no Linux x86_64/py311-compatible wheel for {pkg['name']}=={pkg['version']}")
        rows.append(
            {
                "name": pkg["name"],
                "version": pkg["version"],
                "wheel": best["url"].rsplit("/", 1)[-1],
                "size": best.get("size", 0),
            }
        )
    rows.sort(key=lambda r: r["size"], reverse=True)
    download = sum(r["size"] for r in rows)
    download_gib = download / 2**30
    # Conservative plan: uv/conda caches keep compressed wheels (~download),
    # the unpacked environment is assumed up to 2.2x wheel bytes plus metadata.
    conda_download_gib = 0.15
    cache_gib = download_gib + conda_download_gib
    env_gib = download_gib * 2.2 + 0.30  # include conda Python prefix
    return {
        "lock_file": str(LOCK.relative_to(ROOT)),
        "package_count": len(rows),
        "wheel_download_bytes": download,
        "wheel_download_GiB": round(download_gib, 3),
        "conda_download_GiB_est": conda_download_gib,
        "cache_est_GiB": round(cache_gib, 3),
        "env_installed_est_GiB": round(env_gib, 3),
        "env_plus_cache_est_GiB": round(env_gib + cache_gib, 3),
        "budget_cap_GiB": 30.0,
        "within_budget": (env_gib + cache_gib) < 30.0,
        "largest_wheels": [
            {"name": r["name"], "version": r["version"], "MiB": round(r["size"] / 2**20, 2)} for r in rows[:15]
        ],
        "skipped_editable_or_git": skipped_editable,
    }


def du_bytes(path: Path) -> int:
    """Physical allocated bytes, counting hardlinked inodes once (like du)."""
    if not path.exists():
        return 0
    total = 0
    seen: set[tuple[int, int]] = set()
    for dirpath, _dirnames, filenames in os.walk(path):
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                st = p.lstat()
            except FileNotFoundError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_blocks * 512
    return total


def du_bytes_many(paths: list[Path]) -> int:
    """Physical bytes across several trees with hardlinked inodes counted once."""
    total = 0
    seen: set[tuple[int, int]] = set()
    for path in paths:
        if not path.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(path):
            for fn in filenames:
                p = Path(dirpath) / fn
                try:
                    st = p.lstat()
                except FileNotFoundError:
                    continue
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
                total += st.st_blocks * 512
    return total


def disk_free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path, default=ROOT / "artifacts/phase0/environment/budget.json")
    args = ap.parse_args()
    est = lock_estimate()
    usage = {
        "conda_prefix": str(ROOT / ".conda/acp"),
        "conda_prefix_GiB": round(du_bytes(ROOT / ".conda/acp") / 2**30, 3),
        "conda_pkgs_cache_GiB": round(du_bytes(ROOT / ".conda/pkgs") / 2**30, 3),
        "uv_cache_GiB": round(du_bytes(ROOT / ".cache/uv") / 2**30, 3),
        "project_root_GiB": round(du_bytes(ROOT) / 2**30, 3),
        "disk_free_GiB": round(disk_free_bytes(ROOT) / 2**30, 3),
        "reserve_GiB": 5.0,
        "reserve_ok": disk_free_bytes(ROOT) / 2**30 > 5.0,
        "env_plus_cache_GiB_observed": round(
            du_bytes_many([ROOT / ".conda/acp", ROOT / ".conda/pkgs", ROOT / ".cache/uv"]) / 2**30, 3
        ),
        "note": "uv hardlinks archive-v0 into .conda/acp; observed total deduplicates inodes",
    }
    usage["env_plus_cache_within_30GiB"] = usage["env_plus_cache_GiB_observed"] <= 30.0
    out = {"estimate": est, "usage": usage}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
