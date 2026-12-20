"""Shared helpers for project-scoped environment scripts (B)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT / ".conda" / "acp"
SANDBOX_HOME = ROOT / "tmp" / "home"


def nvidia_lib_dirs() -> list[str]:
    site = PREFIX / "lib" / "python3.11" / "site-packages"
    dirs = []
    for name in ("cudnn", "nvshmem", "nccl", "cusparselt", "cu13"):
        d = site / "nvidia" / name / "lib"
        if d.is_dir():
            dirs.append(str(d))
    # torch lazily dlopens its CUDA linalg addon by bare soname
    # (Depth-Track camera intrinsic inverse); keep torch/lib on the loader path.
    torch_lib = site / "torch" / "lib"
    if torch_lib.is_dir():
        dirs.append(str(torch_lib))
    return dirs


def ensure_nvidia_lib_path() -> None:
    """Prepend the project's bundled NVIDIA/cuDNN libs to LD_LIBRARY_PATH and re-exec.

    The host has system cuDNN 9.8 in /usr/lib/x86_64-linux-gnu while the locked
    torch 2.15.0+cu132 wheel is built against cuDNN 9.26 (wheel nvidia-cudnn-cu13).
    The preload in torch only runs for some layouts; prepending the project libs
    keeps the locked wheel self-consistent without modifying the host.
    """
    wanted = nvidia_lib_dirs()
    current = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    missing = [d for d in wanted if d not in current]
    if not missing:
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join(missing + current)
    os.environ["ACP_ENV_LD_REEXEC"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])


def sandbox_home() -> None:
    """Use a project-local HOME so InstinctMJ's import-time cache writes stay in-project."""
    SANDBOX_HOME.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(SANDBOX_HOME)
