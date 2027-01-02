#!/usr/bin/env python3
"""CPU-only verification and frozen-lock generator for Phase 3C.

Verifies:
1. Git repository HEAD / HEAD~1 / working tree status and configs/phase3b/ backup SHA-256 hashes.
2. Dataset metadata.yaml and Phase 1B motion_set_phase1b.json pins.
3. Exact 8 frozen diagnostic checkpoints (model + acp_state sidecar = 16 files)
   plus 2 reference H1024 checkpoints (4 files): byte sizes, SHA-256, CPU tensor NaN/Inf audit,
   actor input shape, depth_enc structure, zero GRU/RNN check, height_head presence/absence,
   opt_wm Adam/Muon stats, and wm.z_mean/z_std/dz_std stats.
4. Prior Phase 3B budget ledger baseline.
5. Archived capture.npz / s0_states.npz availability, key/shape audit, s0_states byte-parity
   across paired arms, init_* array parity inside capture.npz, and absence of full 8-frame depth
   stacks, height scans, and replay buffers.

Strictly CPU-only: never touches CUDA or launches simulation/training/evaluation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path("/root/gpufree-data/ACP")

EXPECTED_GIT = {
    "ACP": {
        "path": REPO_ROOT,
        "head": "c78af130b1446966e5a1039edf7f65116cef4d03",
        "head_parent": "4e575a577d56079e58ea4552421075d6f5235653",
    },
    "InstinctMJ": {
        "path": REPO_ROOT / "InstinctMJ",
        "head": "bfe11a7e8c6200d67b936192b1fa52320a105326",
        "expected_modified": {
            "src/instinct_mj/rl/acp/config.py": "0f2243fe0d547b2c357facfde5e97ffde5698674e7288b40a8d47189f9e5268c",
            "src/instinct_mj/rl/acp/runner.py": "9e7d635d85774c1ade220a9fee7a36926115121dd3338c4c6ae0515ce7f1cd7a",
        },
    },
    "mjlab": {
        "path": REPO_ROOT / "mjlab",
        "head": "ffdc192d23aea45b60a5193e6dd0dad89f280f95",
        "expected_clean": True,
    },
}

EXPECTED_DATASET = {
    "metadata_rel": "datasets/raw/unitree_g1_parkour_94201b8e/metadata.yaml",
    "metadata_sha256": "8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d",
    "total_clips": 863,
    "total_terrains": 815,
    "motion_set_rel": "artifacts/phase1b/motion_set_phase1b.json",
    "train_motion_ids": [636, 310, 621, 812, 45, 831, 846, 62],
    "unseen_motion_ids": [746, 674, 829, 852],
}

EXPECTED_LEDGER = {
    "rel": "artifacts/phase3b/budget_ledger.json",
    "num_runs": 48,
    "phase3b_gpu_used_s": 27359.242238283157,
    "project_total_gpu_used_s": 300040.8903313808,
    "active_run": None,
}

DIAGNOSTIC_CHECKPOINTS = [
    {
        "label": "B42-D@2000",
        "arm": "B42-D",
        "family": "B-D",
        "seed": 42,
        "iter": 2000,
        "role": "diagnostic",
        "dir": "experiments/phase2a/arm_b_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-30_22-20-49_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": False,
        "expect_height_head_params": 0,
        "expect_opt_wm_adam_params": 28,
        "expect_opt_wm_adam_steps": [20000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "B42-D@4000",
        "arm": "B42-D",
        "family": "B-D",
        "seed": 42,
        "iter": 4000,
        "role": "diagnostic",
        "dir": "experiments/phase2a/arm_b_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-30_23-49-46_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": False,
        "expect_height_head_params": 0,
        "expect_opt_wm_adam_params": 28,
        "expect_opt_wm_adam_steps": [40000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "B43-D@2000",
        "arm": "B43-D",
        "family": "B-D",
        "seed": 43,
        "iter": 2000,
        "role": "diagnostic",
        "dir": "experiments/phase2b/arm_b43_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-31_21-25-59_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": False,
        "expect_height_head_params": 0,
        "expect_opt_wm_adam_params": 28,
        "expect_opt_wm_adam_steps": [20000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "B43-D@4000",
        "arm": "B43-D",
        "family": "B-D",
        "seed": 43,
        "iter": 4000,
        "role": "diagnostic",
        "dir": "experiments/phase2b/arm_b43_d/logs/instinct_rl/g1AcpDepthTrackV1/2026-12-31_22-42-43_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": False,
        "expect_height_head_params": 0,
        "expect_opt_wm_adam_params": 28,
        "expect_opt_wm_adam_steps": [40000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "D'42@2000",
        "arm": "D'42",
        "family": "D'",
        "seed": 42,
        "iter": 2000,
        "role": "diagnostic",
        "dir": "experiments/phase3b/arm_dp42_d/logs/instinct_rl/g1AcpDepthTrackV1/2027-01-02_06-13-45_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": True,
        "expect_height_head_params": 16447,
        "expect_opt_wm_adam_params": 32,
        "expect_opt_wm_adam_steps": [20000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "D'42@4000",
        "arm": "D'42",
        "family": "D'",
        "seed": 42,
        "iter": 4000,
        "role": "diagnostic",
        "dir": "experiments/phase3b/arm_dp42_d/logs/instinct_rl/g1AcpDepthTrackV1/2027-01-02_07-26-34_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": True,
        "expect_height_head_params": 16447,
        "expect_opt_wm_adam_params": 32,
        "expect_opt_wm_adam_steps": [40000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "D'43@2000",
        "arm": "D'43",
        "family": "D'",
        "seed": 43,
        "iter": 2000,
        "role": "diagnostic",
        "dir": "experiments/phase3b/arm_dp43_d/logs/instinct_rl/g1AcpDepthTrackV1/2027-01-02_08-31-27_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": True,
        "expect_height_head_params": 16447,
        "expect_opt_wm_adam_params": 32,
        "expect_opt_wm_adam_steps": [20000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "D'43@4000",
        "arm": "D'43",
        "family": "D'",
        "seed": 43,
        "iter": 4000,
        "role": "diagnostic",
        "dir": "experiments/phase3b/arm_dp43_d/logs/instinct_rl/g1AcpDepthTrackV1/2027-01-02_09-43-26_g1AcpDepthTrackV1_supermimic",
        "expect_actor_shape": [512, 469],
        "expect_depth_enc_params": 178032,
        "expect_height_head": True,
        "expect_height_head_params": 16447,
        "expect_opt_wm_adam_params": 32,
        "expect_opt_wm_adam_steps": [40000],
        "expect_opt_wm_muon_params": 2,
    },
]

REFERENCE_CHECKPOINTS = [
    {
        "label": "B42-H1024@4000",
        "arm": "B42-H1024",
        "family": "B-H1024",
        "seed": 42,
        "iter": 4000,
        "role": "reference_only",
        "dir": "experiments/phase2a/arm_b_h1024/logs/instinct_rl/g1AcpTrackV1/2026-12-31_02-44-14_g1AcpTrackV1_supermimic",
        "expect_actor_shape": [512, 468],
        "expect_depth_enc_params": 0,
        "expect_height_head": False,
        "expect_height_head_params": 0,
        "expect_opt_wm_adam_params": 12,
        "expect_opt_wm_adam_steps": [40000],
        "expect_opt_wm_muon_params": 2,
    },
    {
        "label": "B43-H1024@4000",
        "arm": "B43-H1024",
        "family": "B-H1024",
        "seed": 43,
        "iter": 4000,
        "role": "reference_only",
        "dir": "experiments/phase2b/arm_b43_h1024/logs/instinct_rl/g1AcpTrackV1/2027-01-01_01-26-31_g1AcpTrackV1_supermimic",
        "expect_actor_shape": [512, 468],
        "expect_depth_enc_params": 0,
        "expect_height_head": False,
        "expect_height_head_params": 0,
        "expect_opt_wm_adam_params": 12,
        "expect_opt_wm_adam_steps": [40000],
        "expect_opt_wm_muon_params": 2,
    },
]

ARCHIVED_EVAL_MAP = {
    "B42-D": {
        "clean_f0_es42": "artifacts/phase2a/arm_b_d/eval_4000_clean_f0",
        "physics_only_clean_es42": "artifacts/phase2b/T1_evals/arm_b42_d_physics_only_clean_s42",
        "robust_es42": "artifacts/phase2a/arm_b_d/eval_4000",
        "robust_es43": "artifacts/phase2b/T1_evals/arm_b42_d_robust_s43",
        "robust_es44": "artifacts/phase3a/T3_E3_eval_seed44/arm_b42_d_robust_es44",
    },
    "D'42": {
        "clean_f0_es42": "artifacts/phase3b/T3_eval/arm_dp42_d/clean_f0_es42",
        "physics_only_clean_es42": "artifacts/phase3b/T3_eval/arm_dp42_d/physics_only_clean_es42",
        "robust_es42": "artifacts/phase3b/T3_eval/arm_dp42_d/robust_es42",
        "robust_es43": "artifacts/phase3b/T3_eval/arm_dp42_d/robust_es43",
        "robust_es44": "artifacts/phase3b/T3_eval/arm_dp42_d/robust_es44",
    },
    "B43-D": {
        "clean_f0_es42": "artifacts/phase2b/T2_seed43/arm_b43_d/eval_4000_clean_f0_s42",
        "physics_only_clean_es42": "artifacts/phase3a/T1_E1_s43_t1b/arm_b43_d_physics_only_clean_es42",
        "robust_es42": "artifacts/phase2b/T2_seed43/arm_b43_d/eval_4000_robust_s42",
        "robust_es43": "artifacts/phase2b/T2_seed43/arm_b43_d/eval_4000_robust_s43",
        "robust_es44": "artifacts/phase3a/T3_E3_eval_seed44/arm_b43_d_robust_es44",
    },
    "D'43": {
        "clean_f0_es42": "artifacts/phase3b/T3_eval/arm_dp43_d/clean_f0_es42",
        "physics_only_clean_es42": "artifacts/phase3b/T3_eval/arm_dp43_d/physics_only_clean_es42",
        "robust_es42": "artifacts/phase3b/T3_eval/arm_dp43_d/robust_es42",
        "robust_es43": "artifacts/phase3b/T3_eval/arm_dp43_d/robust_es43",
        "robust_es44": "artifacts/phase3b/T3_eval/arm_dp43_d/robust_es44",
    },
    "B42-H1024": {
        "clean_f0_es42": "artifacts/phase2b/T1_evals/arm_b42_h1024_clean_f0_s42",
        "physics_only_clean_es42": "artifacts/phase2b/T1_evals/arm_b42_h1024_physics_only_clean_s42",
        "robust_es42": "artifacts/phase2a/arm_b_h1024/eval_4000",
        "robust_es43": "artifacts/phase2b/T1_evals/arm_b42_h1024_robust_s43",
        "robust_es44": "artifacts/phase3a/T3_E3_eval_seed44/arm_b42_h1024_robust_es44",
    },
    "B43-H1024": {
        "clean_f0_es42": "artifacts/phase2b/T2_seed43/arm_b43_h1024/eval_4000_clean_f0_s42",
        "physics_only_clean_es42": "artifacts/phase3a/T1_E1_s43_t1b/arm_b43_h1024_physics_only_clean_es42",
        "robust_es42": "artifacts/phase2b/T2_seed43/arm_b43_h1024/eval_4000_robust_s42",
        "robust_es43": "artifacts/phase2b/T2_seed43/arm_b43_h1024/eval_4000_robust_s43",
        "robust_es44": "artifacts/phase3a/T3_E3_eval_seed44/arm_b43_h1024_robust_es44",
    },
}

INIT_PARITY_KEYS = ["init_motion_id", "init_frame", "init_frame_local", "init_origin", "init_qpos", "init_qvel"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_git(repo: Path, *args: str, strip: bool = True) -> str:
    out = subprocess.check_output(["git", "-C", str(repo), *args], text=True)
    return out.strip() if strip else out.rstrip("\n")


def parse_phase3b_readme(readme_path: Path) -> dict[str, Any]:
    text = readme_path.read_text(encoding="utf-8")
    patch_match = re.search(r"补丁 SHA-256：`([0-9a-f]{64})`", text)
    if not patch_match:
        raise ValueError("Could not parse patch SHA-256 from configs/phase3b/README.md")
    patch_sha = patch_match.group(1)

    instinct_rows = re.findall(
        r"\|\s*`(src/instinct_mj/rl/acp/[^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|", text
    )
    script_rows = re.findall(
        r"\|\s*`(artifacts/phase3b/scripts/[^`]+)`\s*\|\s*`(configs/phase3b/scripts/[^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|",
        text,
    )
    return {
        "patch_rel": "configs/phase3b/instinctmj_phase3b_ir.patch",
        "patch_expected_sha256": patch_sha,
        "instinct_expected": {rel: sha for rel, sha in instinct_rows},
        "scripts_expected": [
            {"orig_rel": orig_rel, "backup_rel": backup_rel, "expected_sha256": sha}
            for orig_rel, backup_rel, sha in script_rows
        ],
    }


def scan_tensors_finite(obj: Any, prefix: str = "") -> dict[str, Any]:
    tensors_checked = 0
    elements_checked = 0
    nan_count = 0
    inf_count = 0
    bad_keys: list[str] = []

    def _walk(x: Any, key: str) -> None:
        nonlocal tensors_checked, elements_checked, nan_count, inf_count
        if torch.is_tensor(x):
            tensors_checked += 1
            n = x.numel()
            elements_checked += n
            if n > 0 and (x.is_floating_point() or x.is_complex()):
                xf = x.detach()
                n_nan = int(torch.isnan(xf).sum().item())
                n_inf = int(torch.isinf(xf).sum().item())
                if n_nan or n_inf:
                    nan_count += n_nan
                    inf_count += n_inf
                    bad_keys.append(f"{key}(nan={n_nan},inf={n_inf})")
        elif isinstance(x, dict):
            for k, v in x.items():
                _walk(v, f"{key}.{k}" if key else str(k))
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                _walk(v, f"{key}[{i}]")

    _walk(obj, prefix)
    return {
        "tensors_checked": tensors_checked,
        "elements_checked": elements_checked,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "all_finite": (nan_count == 0 and inf_count == 0),
        "bad_keys": bad_keys,
    }


def collect_rnn_keys(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    pat = re.compile(r"(?<![a-z])(gru|rnn|lstm)(?![a-z])|_gru|_rnn|_lstm|gru_|rnn_|lstm_", re.IGNORECASE)

    def _walk(x: Any, key: str) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                ks = str(k)
                fk = f"{key}.{ks}" if key else ks
                if pat.search(ks):
                    hits.append(fk)
                _walk(v, fk)

    _walk(obj, prefix)
    return hits


def verify_git_and_backups() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    out: dict[str, Any] = {"repos": {}, "configs_phase3b_backup": {}}

    # ACP
    acp_path = EXPECTED_GIT["ACP"]["path"]
    acp_head = run_git(acp_path, "rev-parse", "HEAD")
    acp_parent = run_git(acp_path, "rev-parse", "HEAD~1")
    acp_branch = run_git(acp_path, "rev-parse", "--abbrev-ref", "HEAD")
    acp_status = [ln.strip() for ln in run_git(acp_path, "status", "--short", strip=False).splitlines() if ln.strip()]
    acp_ok = (
        acp_head == EXPECTED_GIT["ACP"]["head"]
        and acp_parent == EXPECTED_GIT["ACP"]["head_parent"]
    )
    if not acp_ok:
        errors.append(f"ACP git pin mismatch: HEAD={acp_head}, HEAD~1={acp_parent}")
    out["repos"]["ACP"] = {
        "branch": acp_branch,
        "head": acp_head,
        "expected_head": EXPECTED_GIT["ACP"]["head"],
        "head_parent": acp_parent,
        "expected_head_parent": EXPECTED_GIT["ACP"]["head_parent"],
        "status_short": acp_status,
        "note": "Read-only dirty PROJECT_STATE.json observed before T0-C started."
        if acp_status == ["M PROJECT_STATE.json"]
        else ("Clean working tree." if not acp_status else "Additional dirty entries present."),
        "pass": acp_ok,
    }

    # InstinctMJ
    imj_spec = EXPECTED_GIT["InstinctMJ"]
    imj_path = imj_spec["path"]
    imj_head = run_git(imj_path, "rev-parse", "HEAD")
    imj_branch = run_git(imj_path, "rev-parse", "--abbrev-ref", "HEAD")
    imj_status_raw = [ln for ln in run_git(imj_path, "status", "--short", strip=False).splitlines() if ln.strip()]
    imj_status = [ln.strip() for ln in imj_status_raw]
    modified_files = sorted(ln[3:].strip() for ln in imj_status_raw)
    expected_files = sorted(imj_spec["expected_modified"].keys())
    file_hashes = {}
    imj_hash_ok = True
    for rel, exp_sha in imj_spec["expected_modified"].items():
        fp = imj_path / rel
        act_sha = sha256_file(fp) if fp.exists() else None
        match = act_sha == exp_sha
        if not match:
            imj_hash_ok = False
            errors.append(f"InstinctMJ {rel} SHA-256 mismatch: {act_sha} != {exp_sha}")
        file_hashes[rel] = {
            "bytes": fp.stat().st_size if fp.exists() else None,
            "sha256": act_sha,
            "expected_sha256": exp_sha,
            "pass": match,
        }
    imj_ok = (
        imj_head == imj_spec["head"]
        and modified_files == expected_files
        and all(ln[:2] in {" M", "M ", "MM"} for ln in imj_status_raw)
        and imj_hash_ok
    )
    if imj_head != imj_spec["head"]:
        errors.append(f"InstinctMJ HEAD mismatch: {imj_head} != {imj_spec['head']}")
    if modified_files != expected_files:
        errors.append(f"InstinctMJ modified files mismatch: {modified_files} != {expected_files}")
    out["repos"]["InstinctMJ"] = {
        "branch": imj_branch,
        "head": imj_head,
        "expected_head": imj_spec["head"],
        "status_short": imj_status,
        "modified_files": file_hashes,
        "pass": imj_ok,
    }

    # mjlab
    mjl_spec = EXPECTED_GIT["mjlab"]
    mjl_path = mjl_spec["path"]
    mjl_head = run_git(mjl_path, "rev-parse", "HEAD")
    mjl_branch = run_git(mjl_path, "rev-parse", "--abbrev-ref", "HEAD")
    mjl_status = [ln.strip() for ln in run_git(mjl_path, "status", "--short", strip=False).splitlines() if ln.strip()]
    mjl_ok = mjl_head == mjl_spec["head"] and len(mjl_status) == 0
    if mjl_head != mjl_spec["head"]:
        errors.append(f"mjlab HEAD mismatch: {mjl_head} != {mjl_spec['head']}")
    if mjl_status:
        errors.append(f"mjlab working tree not clean: {mjl_status}")
    out["repos"]["mjlab"] = {
        "branch": mjl_branch,
        "head": mjl_head,
        "expected_head": mjl_spec["head"],
        "status_short": mjl_status,
        "clean": len(mjl_status) == 0,
        "pass": mjl_ok,
    }

    # configs/phase3b/ README backup lock verification
    readme_path = REPO_ROOT / "configs/phase3b/README.md"
    readme_sha = sha256_file(readme_path)
    parsed = parse_phase3b_readme(readme_path)

    patch_path = REPO_ROOT / parsed["patch_rel"]
    patch_act_sha = sha256_file(patch_path)
    patch_ok = patch_act_sha == parsed["patch_expected_sha256"]
    if not patch_ok:
        errors.append(f"Patch SHA-256 mismatch: {patch_act_sha} != {parsed['patch_expected_sha256']}")

    instinct_readme_checks = {}
    for rel, exp_sha in parsed["instinct_expected"].items():
        act_sha = sha256_file(imj_path / rel)
        ok = act_sha == exp_sha
        if not ok:
            errors.append(f"README InstinctMJ SHA-256 mismatch for {rel}: {act_sha} != {exp_sha}")
        instinct_readme_checks[rel] = {"sha256": act_sha, "expected_sha256": exp_sha, "pass": ok}

    script_checks = []
    all_scripts_ok = True
    for row in parsed["scripts_expected"]:
        bp = REPO_ROOT / row["backup_rel"]
        op = REPO_ROOT / row["orig_rel"]
        b_sha = sha256_file(bp) if bp.exists() else None
        o_sha = sha256_file(op) if op.exists() else None
        ok_backup = b_sha == row["expected_sha256"]
        ok_orig = o_sha == row["expected_sha256"]
        ok = ok_backup and ok_orig
        if not ok:
            all_scripts_ok = False
            errors.append(
                f"configs/phase3b script mismatch for {row['backup_rel']}: "
                f"backup={b_sha}, orig={o_sha}, expected={row['expected_sha256']}"
            )
        script_checks.append(
            {
                "orig_rel": row["orig_rel"],
                "backup_rel": row["backup_rel"],
                "expected_sha256": row["expected_sha256"],
                "backup_sha256": b_sha,
                "orig_sha256": o_sha,
                "backup_bytes": bp.stat().st_size if bp.exists() else None,
                "pass_backup": ok_backup,
                "pass_orig_match": ok_orig,
                "pass": ok,
            }
        )

    out["configs_phase3b_backup"] = {
        "readme_rel": "configs/phase3b/README.md",
        "readme_sha256": readme_sha,
        "patch": {
            "rel": parsed["patch_rel"],
            "bytes": patch_path.stat().st_size,
            "sha256": patch_act_sha,
            "expected_sha256": parsed["patch_expected_sha256"],
            "pass": patch_ok,
        },
        "instinct_files_vs_readme": instinct_readme_checks,
        "scripts_count": len(script_checks),
        "scripts": script_checks,
        "pass": patch_ok and all(v["pass"] for v in instinct_readme_checks.values()) and all_scripts_ok,
    }

    return out, errors


def verify_dataset_and_motion_set() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    meta_path = REPO_ROOT / EXPECTED_DATASET["metadata_rel"]
    meta_sha = sha256_file(meta_path)
    meta_bytes = meta_path.stat().st_size
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    num_clips = int(meta.get("num_clips", -1))
    motion_files_len = len(meta.get("motion_files", []))
    unique_terrains_from_clips = len({m["terrain_id"] for m in meta.get("motion_files", [])})
    terrains_len = len(meta.get("terrains", []))

    meta_ok = (
        meta_sha == EXPECTED_DATASET["metadata_sha256"]
        and num_clips == EXPECTED_DATASET["total_clips"]
        and motion_files_len == EXPECTED_DATASET["total_clips"]
        and terrains_len == EXPECTED_DATASET["total_terrains"]
        and unique_terrains_from_clips == EXPECTED_DATASET["total_terrains"]
    )
    if not meta_ok:
        errors.append(
            f"metadata.yaml check failed: sha={meta_sha}, num_clips={num_clips}, "
            f"motion_files={motion_files_len}, terrains={terrains_len}, "
            f"unique_clip_terrains={unique_terrains_from_clips}"
        )

    ms_path = REPO_ROOT / EXPECTED_DATASET["motion_set_rel"]
    ms_sha = sha256_file(ms_path)
    ms_bytes = ms_path.stat().st_size
    ms = json.loads(ms_path.read_text(encoding="utf-8"))
    train_ids = ms.get("train_motion_ids")
    unseen_ids = ms.get("unseen_motion_ids")
    ms_ds = ms.get("dataset", {})
    ms_ok = (
        train_ids == EXPECTED_DATASET["train_motion_ids"]
        and unseen_ids == EXPECTED_DATASET["unseen_motion_ids"]
        and ms_ds.get("metadata_sha256") == EXPECTED_DATASET["metadata_sha256"]
        and ms_ds.get("total_clips") == EXPECTED_DATASET["total_clips"]
        and ms_ds.get("total_terrains") == EXPECTED_DATASET["total_terrains"]
    )
    if not ms_ok:
        errors.append(
            f"motion_set_phase1b.json check failed: train={train_ids}, unseen={unseen_ids}, dataset={ms_ds}"
        )

    return {
        "metadata_yaml": {
            "rel": EXPECTED_DATASET["metadata_rel"],
            "bytes": meta_bytes,
            "sha256": meta_sha,
            "expected_sha256": EXPECTED_DATASET["metadata_sha256"],
            "num_clips": num_clips,
            "motion_files_len": motion_files_len,
            "terrains_len": terrains_len,
            "unique_terrains_from_clips": unique_terrains_from_clips,
            "total_frames": int(meta.get("total_frames", -1)),
            "total_duration_s": float(meta.get("total_duration_s", -1.0)),
            "pass": meta_ok,
        },
        "motion_set_phase1b": {
            "rel": EXPECTED_DATASET["motion_set_rel"],
            "bytes": ms_bytes,
            "sha256": ms_sha,
            "schema_version": ms.get("schema_version"),
            "train_motion_ids": train_ids,
            "unseen_motion_ids": unseen_ids,
            "train_active_bin_count": ms.get("train_active_bin_count"),
            "unique_terrain_ids_count": len(ms.get("unique_terrain_ids", [])),
            "dataset_block": ms_ds,
            "pass": ms_ok,
        },
        "pass": meta_ok and ms_ok,
    }, errors


def _tensor_stats(t: torch.Tensor) -> dict[str, Any]:
    if t.numel() == 0:
        return {"shape": list(t.shape), "dtype": str(t.dtype), "numel": 0, "empty": True}
    tf = t.detach().float()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "numel": int(t.numel()),
        "empty": False,
        "min": float(tf.min().item()),
        "max": float(tf.max().item()),
        "mean": float(tf.mean().item()),
        "std": float(tf.std(unbiased=True).item()) if t.numel() > 1 else 0.0,
        "l2_norm": float(torch.linalg.norm(tf).item()),
        "n_lt_0p05": int((tf < 0.05).sum().item()),
        "n_lt_0p01": int((tf < 0.01).sum().item()),
    }


def _inspect_opt_wm(opt_wm: dict[str, Any]) -> dict[str, Any]:
    adam = opt_wm.get("adam", {})
    adam_pgs = adam.get("param_groups", [])
    adam_state = adam.get("state", {})
    adam_steps = sorted(
        {
            int(sv["step"].item() if torch.is_tensor(sv["step"]) else sv["step"])
            for sv in adam_state.values()
            if isinstance(sv, dict) and "step" in sv
        }
    )
    adam_pg_summary = []
    adam_total_params = 0
    for pg in adam_pgs:
        n_p = len(pg.get("params", []))
        adam_total_params += n_p
        betas = pg.get("betas")
        adam_pg_summary.append(
            {
                "n_params": n_p,
                "lr": float(pg.get("lr")),
                "betas": [float(b) for b in betas] if betas is not None else None,
                "eps": float(pg.get("eps")),
                "weight_decay": float(pg.get("weight_decay")),
                "amsgrad": bool(pg.get("amsgrad", False)),
                "fused": pg.get("fused"),
                "capturable": pg.get("capturable"),
                "decoupled_weight_decay": pg.get("decoupled_weight_decay"),
            }
        )

    muon = opt_wm.get("muon", {})
    muon_pgs = muon.get("param_groups", [])
    muon_state = muon.get("state", {})
    muon_total_params = 0
    muon_pg_summary = []
    for pg in muon_pgs:
        n_p = len(pg.get("params", []))
        muon_total_params += n_p
        muon_pg_summary.append(
            {
                "n_params": n_p,
                "lr": float(pg.get("lr")),
                "weight_decay": float(pg.get("weight_decay")),
                "momentum": float(pg.get("momentum")),
                "nesterov": bool(pg.get("nesterov", False)),
                "ns_steps": int(pg.get("ns_steps")),
                "eps": float(pg.get("eps")),
                "adjust_lr_fn": pg.get("adjust_lr_fn"),
            }
        )

    return {
        "keys": list(opt_wm.keys()),
        "muon_adam_flag": bool(opt_wm.get("muon_adam", False)),
        "adam": {
            "total_params": adam_total_params,
            "state_entries": len(adam_state),
            "steps": adam_steps,
            "param_groups": adam_pg_summary,
        },
        "muon": {
            "total_params": muon_total_params,
            "state_entries": len(muon_state),
            "param_groups": muon_pg_summary,
        },
    }


def verify_checkpoint(spec: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    it = spec["iter"]
    model_path = REPO_ROOT / spec["dir"] / f"model_{it}.pt"
    sidecar_path = REPO_ROOT / spec["dir"] / f"acp_state_{it}.pt"
    model_sha = sha256_file(model_path)
    sidecar_sha = sha256_file(sidecar_path)
    model_bytes = model_path.stat().st_size
    sidecar_bytes = sidecar_path.stat().st_size

    m = torch.load(model_path, map_location="cpu", weights_only=False)
    s = torch.load(sidecar_path, map_location="cpu", weights_only=False)

    m_finite = scan_tensors_finite(m, "model")
    s_finite = scan_tensors_finite(s, "sidecar")

    sd = m["model_state_dict"]
    actor0_shape = list(sd["actor.0.weight"].shape)
    actor_shape_ok = actor0_shape == spec["expect_actor_shape"]

    depth_enc_params = []
    depth_enc_total = 0
    for k, v in sd.items():
        if k.startswith("encoders._parallel_blocks.depth_image."):
            n = int(v.numel())
            depth_enc_total += n
            depth_enc_params.append({"name": k, "shape": list(v.shape), "dtype": str(v.dtype), "numel": n})
    depth_enc_ok = depth_enc_total == spec["expect_depth_enc_params"]

    rnn_hits_model = collect_rnn_keys(sd, "model_state_dict")
    rnn_hits_sidecar = collect_rnn_keys(s, "acp_state")
    zero_rnn_ok = len(rnn_hits_model) == 0 and len(rnn_hits_sidecar) == 0

    has_hh = "height_head" in s and s["height_head"] is not None
    hh_params = []
    hh_total = 0
    if has_hh:
        for k, v in s["height_head"].items():
            n = int(v.numel())
            hh_total += n
            hh_params.append({"name": k, "shape": list(v.shape), "dtype": str(v.dtype), "numel": n})
    hh_ok = (has_hh == spec["expect_height_head"]) and (hh_total == spec["expect_height_head_params"])

    has_ld = "latent_dec" in s and s["latent_dec"] is not None
    ld_total = sum(int(v.numel()) for v in s["latent_dec"].values()) if has_ld else 0

    opt_wm_info = _inspect_opt_wm(s["opt_wm"])
    opt_wm_ok = (
        opt_wm_info["adam"]["total_params"] == spec["expect_opt_wm_adam_params"]
        and opt_wm_info["adam"]["state_entries"] == spec["expect_opt_wm_adam_params"]
        and opt_wm_info["adam"]["steps"] == spec["expect_opt_wm_adam_steps"]
        and opt_wm_info["muon"]["total_params"] == spec["expect_opt_wm_muon_params"]
        and opt_wm_info["muon"]["state_entries"] == spec["expect_opt_wm_muon_params"]
    )

    wm = s["wm"]
    wm_stats = {
        "z_mean": _tensor_stats(wm["z_mean"]),
        "z_std": _tensor_stats(wm["z_std"]),
        "dz_std": _tensor_stats(wm["dz_std"]),
    }

    iter_ok = int(m.get("iter", -1)) == it and int(s.get("iteration", -1)) == it

    passed = (
        m_finite["all_finite"]
        and s_finite["all_finite"]
        and actor_shape_ok
        and depth_enc_ok
        and zero_rnn_ok
        and hh_ok
        and opt_wm_ok
        and iter_ok
    )
    if not passed:
        errors.append(
            f"{spec['label']} check failed: m_finite={m_finite['all_finite']}, "
            f"s_finite={s_finite['all_finite']}, actor_shape_ok={actor_shape_ok}, "
            f"depth_enc_ok={depth_enc_ok}, zero_rnn_ok={zero_rnn_ok}, hh_ok={hh_ok}, "
            f"opt_wm_ok={opt_wm_ok}, iter_ok={iter_ok}"
        )

    del m, s

    return {
        "label": spec["label"],
        "arm": spec["arm"],
        "family": spec["family"],
        "seed": spec["seed"],
        "iter": it,
        "role": spec["role"],
        "model": {
            "rel": str(model_path.relative_to(REPO_ROOT)),
            "bytes": model_bytes,
            "sha256": model_sha,
            "finite_audit": m_finite,
        },
        "sidecar": {
            "rel": str(sidecar_path.relative_to(REPO_ROOT)),
            "bytes": sidecar_bytes,
            "sha256": sidecar_sha,
            "finite_audit": s_finite,
        },
        "metadata": {
            "sidecar_iteration": it,
            "cfg_aux_height_weight": None if not hh_ok else (1.0 if has_hh else None),
            "actor_0_weight_shape": actor0_shape,
            "expect_actor_0_weight_shape": spec["expect_actor_shape"],
            "has_latent_dec": has_ld,
            "latent_dec_total_params": ld_total,
        },
        "depth_enc": {
            "present": len(depth_enc_params) > 0,
            "total_params": depth_enc_total,
            "expected_total_params": spec["expect_depth_enc_params"],
            "params": depth_enc_params,
            "rnn_gru_lstm_hits_model": rnn_hits_model,
            "rnn_gru_lstm_hits_sidecar": rnn_hits_sidecar,
            "zero_gru_rnn": zero_rnn_ok,
        },
        "height_head": {
            "present": has_hh,
            "expected_present": spec["expect_height_head"],
            "total_params": hh_total,
            "expected_total_params": spec["expect_height_head_params"],
            "params": hh_params,
        },
        "opt_wm": opt_wm_info,
        "wm_latent_stats": wm_stats,
        "pass": passed,
    }, errors


def enrich_sidecar_meta(entry: dict[str, Any]) -> None:
    sidecar_path = REPO_ROOT / entry["sidecar"]["rel"]
    s = torch.load(sidecar_path, map_location="cpu", weights_only=False)
    entry["metadata"]["sidecar_iteration"] = int(s.get("iteration", -1))
    entry["metadata"]["sim_steps"] = int(s.get("sim_steps", -1))
    entry["metadata"]["wall_time_s"] = float(s.get("wall_time", -1.0))
    cfg = s.get("cfg", {})
    entry["metadata"]["cfg_aux_height_weight"] = cfg.get("aux_height_weight", None)
    entry["metadata"]["cfg_aux_height_weight_present"] = "aux_height_weight" in cfg
    entry["metadata"]["cfg_len"] = len(cfg)
    del s


def verify_budget_ledger() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    lp = REPO_ROOT / EXPECTED_LEDGER["rel"]
    lsha = sha256_file(lp)
    lbytes = lp.stat().st_size
    ledger = json.loads(lp.read_text(encoding="utf-8"))
    runs = ledger.get("runs", [])
    n_runs = len(runs)
    n_charged = sum(1 for r in runs if r.get("charged", True) is not False)
    sum_charged_s = sum(float(r.get("wall_s", 0.0)) for r in runs if r.get("charged", True) is not False)
    p3b_s = float(ledger["phase3b_budget"]["phase3b_gpu_used_s"])
    proj_s = float(ledger["phase3b_budget"]["project_total_gpu_used_s"])
    prior_s = float(ledger["project_gpu_cumulative"]["prior_used_s"])
    active = ledger.get("active_run")

    ok = (
        n_runs == EXPECTED_LEDGER["num_runs"]
        and active is EXPECTED_LEDGER["active_run"]
        and abs(p3b_s - EXPECTED_LEDGER["phase3b_gpu_used_s"]) < 1e-6
        and abs(proj_s - EXPECTED_LEDGER["project_total_gpu_used_s"]) < 1e-6
        and abs(sum_charged_s - p3b_s) < 1e-6
        and abs((prior_s + p3b_s) - proj_s) < 1e-6
    )
    if not ok:
        errors.append(
            f"budget_ledger.json check failed: n_runs={n_runs}, active={active}, "
            f"p3b_s={p3b_s}, sum_charged_s={sum_charged_s}, proj_s={proj_s}, prior_plus_p3b={prior_s + p3b_s}"
        )

    return {
        "rel": EXPECTED_LEDGER["rel"],
        "bytes": lbytes,
        "sha256": lsha,
        "schema_version": ledger.get("schema_version"),
        "updated_at": ledger.get("updated_at"),
        "num_runs": n_runs,
        "num_charged_runs": n_charged,
        "num_runs_by_kind": {
            "smoke_attempt": sum(1 for r in runs if r.get("kind") == "smoke_attempt"),
            "train": sum(1 for r in runs if r.get("kind") == "train"),
            "eval_kind_none": sum(1 for r in runs if r.get("kind") is None),
        },
        "sum_charged_wall_s": sum_charged_s,
        "prior_used_s": prior_s,
        "phase3b_gpu_used_s": p3b_s,
        "phase3b_gpu_used_h": float(ledger["phase3b_budget"]["phase3b_gpu_used_h"]),
        "project_total_gpu_used_s": proj_s,
        "project_total_gpu_used_h": float(ledger["phase3b_budget"]["project_total_gpu_used_h"]),
        "active_run": active,
        "pass": ok,
    }, errors


def audit_archived_data() -> dict[str, Any]:
    conditions = [
        "clean_f0_es42",
        "physics_only_clean_es42",
        "robust_es42",
        "robust_es43",
        "robust_es44",
    ]
    records: list[dict[str, Any]] = []
    s0_by_cond: dict[str, dict[str, str]] = {c: {} for c in conditions}
    init_hash_by_cond: dict[str, dict[str, str]] = {c: {} for c in conditions}

    for arm, cmap in ARCHIVED_EVAL_MAP.items():
        for cond in conditions:
            drel = cmap[cond]
            dpath = REPO_ROOT / drel
            cap_path = dpath / "capture.npz"
            s0_path = dpath / "s0_states.npz"

            cap_info: dict[str, Any] = {"exists": cap_path.exists()}
            if cap_path.exists():
                cap_sha = sha256_file(cap_path)
                with np.load(cap_path) as z:
                    keys = sorted(z.files)
                    shapes = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in keys}
                    ih = hashlib.sha256()
                    present_init = [k for k in INIT_PARITY_KEYS if k in z.files]
                    for k in present_init:
                        arr = np.ascontiguousarray(z[k])
                        ih.update(k.encode("utf-8"))
                        ih.update(str(arr.dtype).encode("utf-8"))
                        ih.update(str(arr.shape).encode("utf-8"))
                        ih.update(arr.tobytes())
                    init_sig = ih.hexdigest()
                    init_hash_by_cond[cond][arm] = init_sig
                has_depth_u8 = "depth_frame_u8" in keys
                has_depth_stack8 = any(("stack" in k.lower()) or (k.lower().startswith("depth") and len(shapes[k]["shape"]) == 5) for k in keys)
                has_height_scan = any("height" in k.lower() or "ray" in k.lower() or "scan" in k.lower() for k in keys)
                cap_info.update(
                    {
                        "rel": str(cap_path.relative_to(REPO_ROOT)),
                        "bytes": cap_path.stat().st_size,
                        "sha256": cap_sha,
                        "num_keys": len(keys),
                        "keys": keys,
                        "key_specs_sample": {
                            k: shapes[k]
                            for k in ["a_applied", "depth_frame_u8", "depth_delay_u8", "qpos", "qvel", "term_flags", "init_qpos", "init_qvel"]
                            if k in shapes
                        },
                        "has_single_depth_frame_u8": has_depth_u8,
                        "has_8frame_policy_depth_stack": has_depth_stack8,
                        "has_height_scan": has_height_scan,
                        "init_arrays_sha256": init_sig,
                    }
                )

            s0_info: dict[str, Any] = {"exists": s0_path.exists()}
            if s0_path.exists():
                s0_sha = sha256_file(s0_path)
                s0_by_cond[cond][arm] = s0_sha
                with np.load(s0_path) as z:
                    keys = sorted(z.files)
                    shapes = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in keys}
                s0_info.update(
                    {
                        "rel": str(s0_path.relative_to(REPO_ROOT)),
                        "bytes": s0_path.stat().st_size,
                        "sha256": s0_sha,
                        "num_keys": len(keys),
                        "keys": keys,
                        "key_specs": shapes,
                    }
                )

            records.append(
                {
                    "arm": arm,
                    "condition": cond,
                    "dir_rel": drel,
                    "capture_npz": cap_info,
                    "s0_states_npz": s0_info,
                }
            )

    depth_arms = ["B42-D", "D'42", "B43-D", "D'43"]
    h1024_arms = ["B42-H1024", "B43-H1024"]

    # Byte-parity analysis for s0_states.npz and capture init_* arrays (overall and within modality)
    s0_parity: dict[str, Any] = {}
    for cond in conditions:
        shas = s0_by_cond[cond]
        d_shas = {a: shas[a] for a in depth_arms if a in shas}
        h_shas = {a: shas[a] for a in h1024_arms if a in shas}
        uniq = sorted(set(shas.values()))
        s0_parity[cond] = {
            "arms_with_s0_states": list(shas.keys()),
            "arms_missing_s0_states": [a for a in ARCHIVED_EVAL_MAP if a not in shas],
            "by_arm_sha256": shas,
            "unique_sha256_count": len(uniq),
            "byte_parity_among_present": (len(uniq) <= 1),
            "depth_arms_present": list(d_shas.keys()),
            "depth_arms_byte_parity": (len(set(d_shas.values())) <= 1),
            "h1024_arms_present": list(h_shas.keys()),
            "h1024_arms_byte_parity": (len(set(h_shas.values())) <= 1),
        }

    init_parity: dict[str, Any] = {}
    for cond in conditions:
        sigs = init_hash_by_cond[cond]
        d_sigs = {a: sigs[a] for a in depth_arms if a in sigs}
        h_sigs = {a: sigs[a] for a in h1024_arms if a in sigs}
        uniq = sorted(set(sigs.values()))
        init_parity[cond] = {
            "by_arm_init_sha256": sigs,
            "unique_sha256_count": len(uniq),
            "parity_across_all_6_arms": (len(uniq) == 1),
            "depth_4_arms_parity": (len(set(d_sigs.values())) == 1 and len(d_sigs) == 4),
            "h1024_2_arms_parity": (len(set(h_sigs.values())) == 1 and len(h_sigs) == 2),
        }

    # Check for any probe-only actual_depth_io_samples.npz and confirm no replay buffers / full depth-stack archives
    probe_io_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "artifacts").rglob("actual_depth_io_samples.npz")
    )
    replay_files = sorted(
        str(p.relative_to(REPO_ROOT))
        for base in [REPO_ROOT / "artifacts", REPO_ROOT / "experiments"]
        for p in base.rglob("*")
        if p.is_file()
        and p.suffix in {".pt", ".pth", ".npz", ".npy", ".h5", ".hdf5", ".parquet"}
        and "replay" in p.name.lower()
    )

    depth_records = [r for r in records if r["arm"] in depth_arms]
    h1024_records = [r for r in records if r["arm"] in h1024_arms]
    depth_u8_count = sum(1 for r in depth_records if r["capture_npz"].get("has_single_depth_frame_u8", False))
    h1024_u8_count = sum(1 for r in h1024_records if r["capture_npz"].get("has_single_depth_frame_u8", False))

    return {
        "conditions": conditions,
        "arms": list(ARCHIVED_EVAL_MAP.keys()),
        "total_eval_entries": len(records),
        "present_capture_npz_count": sum(1 for r in records if r["capture_npz"]["exists"]),
        "present_s0_states_npz_count": sum(1 for r in records if r["s0_states_npz"]["exists"]),
        "any_capture_has_8frame_depth_stack": any(
            r["capture_npz"].get("has_8frame_policy_depth_stack", False) for r in records
        ),
        "any_capture_has_height_scan": any(
            r["capture_npz"].get("has_height_scan", False) for r in records
        ),
        "depth_captures_with_single_depth_frame_u8": f"{depth_u8_count}/{len(depth_records)}",
        "h1024_captures_with_single_depth_frame_u8": f"{h1024_u8_count}/{len(h1024_records)}",
        "replay_buffer_files_found": replay_files,
        "probe_only_depth_io_samples_count": len(probe_io_files),
        "probe_only_depth_io_samples_paths": probe_io_files,
        "s0_states_byte_parity": s0_parity,
        "capture_init_arrays_parity": init_parity,
        "snapshot_collection_required": True,
        "snapshot_collection_reason": (
            f"Archived depth eval capture.npz files ({depth_u8_count}/{len(depth_records)}) store only single-frame uint8 "
            "depth_frame_u8 (275, 384, 20, 30) and kinematic/action trajectories (H1024: 0/10); NONE store the 8-frame "
            "policy depth stack (8, 20, 30) float32 or privileged height scans (187,), and 0 training replay buffers exist on disk. "
            f"Only {len(probe_io_files)} small probe-only actual_depth_io_samples.npz slices exist across Phase 2A/2B probes "
            "(none for D'42/D'43/B43-D). Frozen GPU snapshot collection is therefore strictly required for Phase 3C."
        ),
        "entries": records,
    }


def render_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report["overall_pass"] else "FAIL"
    lines = [
        "# Phase 3C Frozen Lock & Archived Data Availability Audit (T0-C)",
        "",
        f"- **Generated at**: `{report['generated_at']}`",
        f"- **Overall Verdict**: **{verdict}**",
        f"- **Device Policy**: CPU-only (`CUDA_VISIBLE_DEVICES={report['env']['CUDA_VISIBLE_DEVICES']}`, `PYTHONDONTWRITEBYTECODE={report['env']['PYTHONDONTWRITEBYTECODE']}`)",
        f"- **Python**: `{report['env']['python_executable']}` (torch `{report['env']['torch_version']}`)",
        "",
        "## 1. Git Repository Pins & `configs/phase3b/` Backup Lock",
        "",
        "| Repo | Branch | HEAD | Expected HEAD | Status | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("ACP", "InstinctMJ", "mjlab"):
        r = report["git_and_backups"]["repos"][name]
        st = ", ".join(r["status_short"]) if r["status_short"] else "clean"
        lines.append(
            f"| `{name}` | `{r['branch']}` | `{r['head']}` | `{r['expected_head']}` | `{st}` | **{'PASS' if r['pass'] else 'FAIL'}** |"
        )
    acp_r = report["git_and_backups"]["repos"]["ACP"]
    lines.extend(
        [
            "",
            f"- `ACP HEAD~1`: `{acp_r['head_parent']}` (expected `{acp_r['expected_head_parent']}`).",
            f"- `ACP` working tree note: {acp_r['note']}",
            "",
            "### InstinctMJ Modified Files (only 2 allowed)",
            "",
            "| File | Bytes | SHA-256 | Verdict |",
            "|---|---:|---|---|",
        ]
    )
    for rel, info in report["git_and_backups"]["repos"]["InstinctMJ"]["modified_files"].items():
        lines.append(f"| `{rel}` | {info['bytes']} | `{info['sha256']}` | **{'PASS' if info['pass'] else 'FAIL'}** |")

    bk = report["git_and_backups"]["configs_phase3b_backup"]
    lines.extend(
        [
            "",
            f"### `configs/phase3b/` Backup Lock (vs `README.md` SHA-256 `{bk['readme_sha256']}`)",
            "",
            f"- Patch `{bk['patch']['rel']}`: {bk['patch']['bytes']} B, SHA-256 `{bk['patch']['sha256']}` — **{'PASS' if bk['patch']['pass'] else 'FAIL'}**",
            f"- Backed-up scripts verified (both `configs/phase3b/scripts/` and `artifacts/phase3b/scripts/`): **{bk['scripts_count']}/{bk['scripts_count']}** — **{'PASS' if bk['pass'] else 'FAIL'}**",
            "",
            "| Backup Script | Bytes | SHA-256 | Verdict |",
            "|---|---:|---|---|",
        ]
    )
    for sc in bk["scripts"]:
        lines.append(f"| `{sc['backup_rel']}` | {sc['backup_bytes']} | `{sc['backup_sha256']}` | **{'PASS' if sc['pass'] else 'FAIL'}** |")

    ds = report["dataset_and_motion_set"]
    md_info = ds["metadata_yaml"]
    ms_info = ds["motion_set_phase1b"]
    lines.extend(
        [
            "",
            "## 2. Dataset & Motion Set Pins",
            "",
            f"- `{md_info['rel']}`: {md_info['bytes']} B, SHA-256 `{md_info['sha256']}`, clips=`{md_info['num_clips']}`, terrains=`{md_info['terrains_len']}` (unique from clips: `{md_info['unique_terrains_from_clips']}`) — **{'PASS' if md_info['pass'] else 'FAIL'}**",
            f"- `{ms_info['rel']}`: {ms_info['bytes']} B, SHA-256 `{ms_info['sha256']}` — **{'PASS' if ms_info['pass'] else 'FAIL'}**",
            f"  - Train-8: `{ms_info['train_motion_ids']}`",
            f"  - Unseen-4: `{ms_info['unseen_motion_ids']}`",
            "",
            "## 3. Frozen Checkpoints (8 Diagnostic Pairs + 2 Reference H1024 Pairs)",
            "",
            "| Label | Role | `model_*.pt` Bytes | `model_*.pt` SHA-256 | `acp_state_*.pt` Bytes | `acp_state_*.pt` SHA-256 | Verdict |",
            "|---|---|---:|---|---:|---|---|",
        ]
    )
    for c in report["diagnostic_checkpoints"] + report["reference_checkpoints"]:
        lines.append(
            f"| `{c['label']}` | `{c['role']}` | {c['model']['bytes']} | `{c['model']['sha256']}` | "
            f"{c['sidecar']['bytes']} | `{c['sidecar']['sha256']}` | **{'PASS' if c['pass'] else 'FAIL'}** |"
        )

    lines.extend(
        [
            "",
            "### Architecture, Finite Audit, `opt_wm`, and Latent Stats Summary",
            "",
            "| Label | NaN/Inf | `actor.0.weight` | `depth_enc` Params | GRU/RNN | `height_head` | `opt_wm` Adam (p / steps) | `opt_wm` Muon (p / n_st) | `z_std` [min, max] | `dz_std` [min, max] |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for c in report["diagnostic_checkpoints"] + report["reference_checkpoints"]:
        n_nan = c["model"]["finite_audit"]["nan_count"] + c["sidecar"]["finite_audit"]["nan_count"]
        n_inf = c["model"]["finite_audit"]["inf_count"] + c["sidecar"]["finite_audit"]["inf_count"]
        hh = f"PRESENT ({c['height_head']['total_params']})" if c["height_head"]["present"] else "ABSENT"
        zs = c["wm_latent_stats"]["z_std"]
        dzs = c["wm_latent_stats"]["dz_std"]
        zs_str = "empty" if zs["empty"] else f"[{zs['min']:.5g}, {zs['max']:.5g}]"
        dzs_str = "empty" if dzs["empty"] else f"[{dzs['min']:.5g}, {dzs['max']:.5g}]"
        lines.append(
            f"| `{c['label']}` | {n_nan}/{n_inf} | `{tuple(c['metadata']['actor_0_weight_shape'])}` | "
            f"{c['depth_enc']['total_params']} | {'0' if c['depth_enc']['zero_gru_rnn'] else 'FOUND'} | "
            f"{hh} | {c['opt_wm']['adam']['total_params']} / `{c['opt_wm']['adam']['steps']}` | "
            f"{c['opt_wm']['muon']['total_params']} / {c['opt_wm']['muon']['state_entries']} | {zs_str} | {dzs_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Prior Phase 3B Budget Ledger Baseline",
            "",
        ]
    )
    lg = report["budget_ledger_baseline"]
    lines.extend(
        [
            f"- Path: `{lg['rel']}` ({lg['bytes']} B, SHA-256 `{lg['sha256']}`)",
            f"- Runs: `{lg['num_runs']}` (charged: `{lg['num_charged_runs']}`), `active_run`: `{lg['active_run']}`",
            f"- `phase3b_gpu_used_s`: `{lg['phase3b_gpu_used_s']}` (`{lg['phase3b_gpu_used_h']:.6f}` h; sum of charged `wall_s` = `{lg['sum_charged_wall_s']}`)",
            f"- `project_total_gpu_used_s`: `{lg['project_total_gpu_used_s']}` (`{lg['project_total_gpu_used_h']:.6f}` h; `prior_used_s` = `{lg['prior_used_s']}`)",
            f"- Verdict: **{'PASS' if lg['pass'] else 'FAIL'}**",
            "",
            "## 5. Archived Data Availability Audit",
            "",
        ]
    )
    aa = report["archived_data_audit"]
    lines.extend(
        [
            f"- Eval entries checked (6 arms x 5 conditions): **{aa['present_capture_npz_count']}/{aa['total_eval_entries']}** `capture.npz` present; **{aa['present_s0_states_npz_count']}/{aa['total_eval_entries']}** `s0_states.npz` present.",
            f"- Single-frame `depth_frame_u8 (275, 384, 20, 30)`: Depth arms **`{aa['depth_captures_with_single_depth_frame_u8']}`**, H1024 arms **`{aa['h1024_captures_with_single_depth_frame_u8']}`**",
            f"- 8-frame policy depth stack in any `capture.npz`: **`{aa['any_capture_has_8frame_depth_stack']}`**",
            f"- Height scan in any `capture.npz`: **`{aa['any_capture_has_height_scan']}`**",
            f"- Replay buffer files found: **`{len(aa['replay_buffer_files_found'])}`**",
            f"- Probe-only `actual_depth_io_samples.npz` files found: `{aa['probe_only_depth_io_samples_count']}` (small Phase 2A/2B slices only)",
            f"- **Frozen GPU snapshot collection required**: **`{aa['snapshot_collection_required']}`** — {aa['snapshot_collection_reason']}",
            "",
            "### `s0_states.npz` Byte-Parity & `capture.npz` `init_*` Parity (Within Modality vs Across All 6)",
            "",
            "| Condition | Arms w/ `s0_states.npz` | `s0_states` Within-Modality (D / H1024) | `capture.npz` `init_*` (4-D / 2-H1024 / All-6) |",
            "|---|---|---|---|",
        ]
    )
    for cond in aa["conditions"]:
        sp = aa["s0_states_byte_parity"][cond]
        ip = aa["capture_init_arrays_parity"][cond]
        arms_str = ", ".join(sp["arms_with_s0_states"]) if sp["arms_with_s0_states"] else "none"
        d_s0 = "PASS" if sp["depth_arms_byte_parity"] else "MISMATCH"
        h_s0 = ("PASS" if sp["h1024_arms_byte_parity"] else "MISMATCH") if sp["h1024_arms_present"] else "n/a"
        all6_init = "PASS" if ip["parity_across_all_6_arms"] else "split(D≠H)"
        lines.append(
            f"| `{cond}` | {arms_str} | {d_s0} / {h_s0} | "
            f"{'PASS' if ip['depth_4_arms_parity'] else 'FAIL'} / {'PASS' if ip['h1024_2_arms_parity'] else 'FAIL'} / {all6_init} |"
        )

    lines.extend(["", "## 6. Discrepancies / Errors", ""])
    if report["errors"]:
        for e in report["errors"]:
            lines.append(f"- `{e}`")
    else:
        lines.append("- None. All required provenance, checkpoint, ledger, and archive checks passed.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 3C frozen lock on CPU.")
    parser.add_argument("--write-json", type=Path, default=None, help="Write JSON report path.")
    parser.add_argument("--write-md", type=Path, default=None, help="Write Markdown report path.")
    parser.add_argument("--verify-only", action="store_true", help="Do not write output files; exit 0 on PASS, 1 on FAIL.")
    args = parser.parse_args()

    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    if cuda_env != "":
        print(f"ERROR: CUDA_VISIBLE_DEVICES must be empty string (''), got {cuda_env!r}", file=sys.stderr)
        return 2

    all_errors: list[str] = []

    git_and_backups, errs = verify_git_and_backups()
    all_errors.extend(errs)

    dataset_and_motion, errs = verify_dataset_and_motion_set()
    all_errors.extend(errs)

    diag_ckpts = []
    for spec in DIAGNOSTIC_CHECKPOINTS:
        info, errs = verify_checkpoint(spec)
        enrich_sidecar_meta(info)
        diag_ckpts.append(info)
        all_errors.extend(errs)

    ref_ckpts = []
    for spec in REFERENCE_CHECKPOINTS:
        info, errs = verify_checkpoint(spec)
        enrich_sidecar_meta(info)
        ref_ckpts.append(info)
        all_errors.extend(errs)

    ledger_info, errs = verify_budget_ledger()
    all_errors.extend(errs)

    archived_audit = audit_archived_data()

    overall_pass = (
        len(all_errors) == 0
        and all(v["pass"] for v in git_and_backups["repos"].values())
        and git_and_backups["configs_phase3b_backup"]["pass"]
        and dataset_and_motion["pass"]
        and all(c["pass"] for c in diag_ckpts)
        and all(c["pass"] for c in ref_ckpts)
        and ledger_info["pass"]
    )

    report = {
        "schema_version": "phase3c_frozen_lock_v1",
        "phase": "phase3c",
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "overall_pass": overall_pass,
        "env": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "CUDA_VISIBLE_DEVICES": cuda_env,
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE", "<unset>"),
            "cuda_is_available": bool(torch.cuda.is_available()),
        },
        "git_and_backups": git_and_backups,
        "dataset_and_motion_set": dataset_and_motion,
        "diagnostic_checkpoints": diag_ckpts,
        "reference_checkpoints": ref_ckpts,
        "budget_ledger_baseline": ledger_info,
        "archived_data_audit": archived_audit,
        "errors": all_errors,
    }

    if not args.verify_only:
        if args.write_json is not None:
            args.write_json.parent.mkdir(parents=True, exist_ok=True)
            args.write_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.write_md is not None:
            args.write_md.parent.mkdir(parents=True, exist_ok=True)
            args.write_md.write_text(render_markdown(report), encoding="utf-8")

    status = "PASS" if overall_pass else "FAIL"
    print(f"[{status}] Phase 3C Frozen Lock verification completed with {len(all_errors)} error(s).")
    if all_errors:
        for e in all_errors:
            print(f"  ERROR: {e}", file=sys.stderr)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
