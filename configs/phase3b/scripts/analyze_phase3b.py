#!/usr/bin/env python3
"""Phase 3B Statistical Adjudicator & Plotting Pipeline (Strictly CPU-Only).

Implements the preregistered Phase 3B I-R adjudication, non-inferiority (NI)
evaluation against frozen H1024 baselines, stratified bootstrap 95% CIs, full
co-reporting tables, 200 DPI publication-grade figures, and a non-self-hashing
artifact manifest.

Modes:
  * ``--mode selftest`` : End-to-end deterministic verification on a synthetic
                          Phase 3B workspace (paired with real frozen locks).
  * ``--mode full``     : Full Phase 3B adjudication once T3 evaluations finish.

Hard epistemic & integrity guards enforced throughout:
  * Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""`` forced at module import).
  * Raw ``per_episode.csv`` reduction with exact row, unique-key, finiteness,
    zero-unfinished, and SHA-256 checks.
  * Strict separation of ``robust``, ``physics_only_clean``, ``clean_f0``, and
    midpoint ``eval_2000`` (``eval_2000`` is logging-only, never in G1 or NI).
  * Never confuses evaluation seeds (``es42/43/44``) with training seeds
    (``n_train_seeds = 2``).
  * Exact unrounded win-count G1 adjudication with strict Precedence 1 -> 6
    and independent safety recording even when Rank 2 stop triggers.
  * Never triggers or recommends auto-starting ``seed=44``.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/gpufree-data/ACP")
DEFAULT_OUT_DIR = ROOT / "artifacts/phase3b/T4_analysis"
DEFAULT_SELFTEST_DIR = DEFAULT_OUT_DIR / "selftest"

CANONICAL_ARM_IDS = {42: "arm_dp42_d", 43: "arm_dp43_d"}
OBSERVED_SEED_STAGES = (
    "cfg_seed_assigned",
    "cfg_seed_after_init",
    "runner_cfg_seed_assigned",
    "runner_cfg_seed_after_init",
    "runner_cfg_seed_at_setup_training",
)
AUX_HEAD_PARAM_COUNT = 16447
OPT_WM_ADAM_COUNT_EXPECTED = 32
XI_RESTORE_REQUIRED_VARIANTS = ("physics_only_clean", "clean_f0")
DEFAULT_FROZEN_CHECKPOINTS_REL = Path("artifacts/phase3b/T2_train/frozen_checkpoints_p3b.json")
ALT_FROZEN_CHECKPOINTS_REL = Path("artifacts/phase3b/T3_eval/frozen_checkpoints_p3b.json")

TRAIN_SEEDS = (42, 43)
EVAL_SEEDS_ROBUST = (42, 43, 44)
FINAL_CONDITIONS = (
    ("robust", 42),
    ("robust", 43),
    ("robust", 44),
    ("physics_only_clean", 42),
    ("clean_f0", 42),
)

TRAIN_8 = [636, 310, 621, 812, 45, 831, 846, 62]
TRAIN_6_EXCL_831_846 = [636, 310, 621, 812, 45, 62]
TRAIN_6_EXCL_C621 = [636, 310, 812, 45, 62]
UNSEEN_4_HELD_OUT = [746, 674, 829, 852]
ALL_12 = TRAIN_8 + UNSEEN_4_HELD_OUT

FLOOR_CLIPS = frozenset((45, 829, 852))
WORST_INF_TRAIN_6 = [636, 310, 621, 812, 62]
WORST_INF_TRAIN_8 = [636, 310, 621, 812, 831, 846, 62]

CLIP_LABELS_FALLBACK = {
    636: "636 gap_49cm",
    310: "310 jog_turn",
    621: "621 gap_30cm",
    812: "812 box_50cm",
    45: "45 box_down*",
    831: "831 jump_180",
    846: "846 vault_over",
    62: "62 climb_58",
    746: "746 dbl_gap (U)",
    674: "674 offset_gap (U)",
    829: "829 jump_50* (U)",
    852: "852 vault_75* (U)",
}

# Exact preregistered thresholds (on equal 12x32 strata unless noted)
G1_T6_STRATA_N = 576  # 6 clips * 3 eval seeds * 32 eps
G1_T6_PASS_MIN_GAIN = 29  # >= +5.0 pp (29/576 = +5.034722 pp)
G1_T6_STOP_MAX_GAIN = 11  # < +2.0 pp (11/576 = +1.909722 pp)
G1_C621_STRATA_N = 96  # 1 clip * 3 eval seeds * 32 eps
G1_C621_PASS_MIN_GAIN = 12  # >= +12.5 pp (12/96 = +12.500000 pp)
G1_CF0_T6_STRATA_N = 192  # 6 clips * 1 eval seed * 32 eps
G1_CF0_T6_MIN_GAIN = -9  # >= -5.0 pp (-9/192 = -4.6875 pp; -10/192 = -5.2083 pp fails)
G1_U4_P1_MIN_DELTA = -0.03  # unrounded float64 P1(D') - P1(D) >= -0.03

NI_P2_MIN_PP = -6.0
NI_P1_MIN_DELTA = -0.05
NI_WORST_CLIP_MIN_PP = -25.0

ROLLOUT_CI_NOTE = (
    "Within-checkpoint stratified bootstrap 95% CIs capture fixed-checkpoint "
    "evaluation rollout variance ONLY, NOT cross-training-seed significance "
    "(n_train_seeds = 2). Assumes independent episode sampling across arms within "
    "(clip, eval_seed) strata unless s0 pairing is established."
)
CLEAN_F0_CI_NOTE = (
    "NON-INFERENTIAL: clean_f0 disables stochastic sensor, action, delay, reset, "
    "and physics DR noise; episode-level bootstrap CIs do not reflect stochastic rollout variance."
)
NI_EPISTEMIC_LABEL = "n_train_seeds=2_descriptive_point_estimate_check_NOT_cross_seed_significance"

NUMERIC_CSV_COLS = (
    "frames_survived",
    "num_frames_runtime",
    "progress",
    "survive",
    "success",
    "strict_success",
    "label_agreement",
    "max_xy",
    "unfinished",
)
REQUIRED_CSV_COLS = (
    "motion_id",
    "clip",
    "episode",
    "frames_survived",
    "num_frames_runtime",
    "progress",
    "survive",
    "success",
    "strict_success",
    "label_agreement",
    "max_xy",
    "termination_reason",
    "unfinished",
)

plt.rcParams.update({
    "font.size": 8.6,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "savefig.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Strict JSON / CSV / Hash Helpers
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def write_json_strict(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_sanitize(obj), indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def write_csv_strict(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            clean_r: dict[str, Any] = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, (float, np.floating)):
                    fv = float(v)
                    clean_r[k] = f"{fv:.6f}" if math.isfinite(fv) else ""
                elif isinstance(v, (bool, np.bool_)):
                    clean_r[k] = int(bool(v))
                elif v is None:
                    clean_r[k] = ""
                else:
                    clean_r[k] = v
            w.writerow(clean_r)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Raw CSV Loading & Integrity Validation
# ---------------------------------------------------------------------------
@dataclass
class EvalDataset:
    arm: str
    condition: str  # "robust" | "physics_only_clean" | "clean_f0" | "eval_2000_robust"
    eval_seed: int
    checkpoint_iter: int
    csv_path: Path
    csv_sha256: str
    records: list[dict[str, Any]]
    checkpoint_sha256: str | None = None
    acp_state_sha256: str | None = None
    ok: bool = True
    errors: list[str] | None = None


def _safe_int_binary(raw_val: str, col: str, errs: list[str], row_idx: int) -> int:
    fv = float(raw_val)
    if not math.isfinite(fv) or fv not in (0.0, 1.0):
        errs.append(f"row {row_idx}: {col}={raw_val!r} not in {{0,1}}")
        return 0
    return int(fv)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _resolve_frozen_checkpoints_path(root: Path, frozen_checkpoints_path: Path | None = None) -> Path:
    if frozen_checkpoints_path is not None:
        return frozen_checkpoints_path.resolve()
    primary = (root / DEFAULT_FROZEN_CHECKPOINTS_REL).resolve()
    if primary.is_file():
        return primary
    alt = (root / ALT_FROZEN_CHECKPOINTS_REL).resolve()
    if alt.is_file():
        return alt
    return primary


def _load_and_validate_frozen_checkpoints_lock(
    lock_path: Path,
) -> tuple[dict[tuple[str, int], dict[str, str]], list[str]]:
    """Validate ``frozen_checkpoints_p3b.json`` and return ``{(arm_canon, ckpt_iter): entry}``."""
    errs: list[str] = []
    entries: dict[tuple[str, int], dict[str, str]] = {}
    if not lock_path.is_file():
        return entries, [f"missing frozen_checkpoints_p3b.json: {lock_path}"]
    try:
        doc = load_json(lock_path)
    except Exception as exc:  # noqa: BLE001
        return entries, [f"unreadable frozen_checkpoints_p3b.json ({lock_path}): {exc}"]
    if not isinstance(doc, dict):
        return entries, [f"frozen_checkpoints_p3b.json is not a JSON object: {lock_path}"]
    sv = doc.get("schema_version")
    if sv is not None and sv != "phase3b_frozen_checkpoints_v1":
        errs.append(f"unexpected frozen_checkpoints schema_version={sv!r}")
    arms = doc.get("arms")
    if not isinstance(arms, dict):
        errs.append("frozen_checkpoints_p3b.json missing 'arms' dict")
        return entries, errs

    for seed in TRAIN_SEEDS:
        arm_id = CANONICAL_ARM_IDS[seed]
        arm_canon = f"D'{seed}"
        arm_lock = arms.get(arm_id)
        if not isinstance(arm_lock, dict):
            errs.append(f"frozen_checkpoints_p3b.json missing arm {arm_id!r}")
            continue
        ts = arm_lock.get("train_seed")
        if not _is_strict_int(ts) or int(ts) != seed:
            errs.append(f"frozen_checkpoints {arm_id}: train_seed={ts!r} != {seed}")
        aw = arm_lock.get("aux_height_weight")
        if not _is_finite_number(aw) or float(aw) != 1.0:
            errs.append(f"frozen_checkpoints {arm_id}: aux_height_weight={aw!r} != 1.0")
        ckpts = arm_lock.get("checkpoints")
        if not isinstance(ckpts, dict):
            errs.append(f"frozen_checkpoints {arm_id}: missing 'checkpoints' dict")
            continue
        for ckpt_it in (2000, 4000):
            key_name = f"model_{ckpt_it}.pt"
            cent = ckpts.get(key_name)
            if not isinstance(cent, dict):
                errs.append(f"frozen_checkpoints {arm_id}: missing {key_name}")
                continue
            m_sha = cent.get("model_sha256") if cent.get("model_sha256") is not None else cent.get("checkpoint_sha256")
            s_sha = cent.get("sidecar_sha256") if cent.get("sidecar_sha256") is not None else cent.get("acp_state_sha256")
            if not _is_nonempty_str(m_sha):
                errs.append(f"frozen_checkpoints {arm_id} {key_name}: empty/missing model_sha256")
            if not _is_nonempty_str(s_sha):
                errs.append(f"frozen_checkpoints {arm_id} {key_name}: empty/missing sidecar_sha256")
            if _is_nonempty_str(m_sha) and _is_nonempty_str(s_sha):
                entries[(arm_canon, ckpt_it)] = {
                    "arm_id": arm_id,
                    "train_seed": str(seed),
                    "model_sha256": str(m_sha).strip(),
                    "sidecar_sha256": str(s_sha).strip(),
                }
    return entries, errs


def _collect_meta_field_copies(
    meta_files: list[tuple[str, dict[str, Any]]],
    *,
    top_keys: tuple[str, ...] = (),
    aux_keys: tuple[str, ...] = (),
) -> list[tuple[str, Any]]:
    """Collect every present copy of a logical field across metadata files and ``aux_verification``."""
    copies: list[tuple[str, Any]] = []
    for fname, doc in meta_files:
        for k in top_keys:
            if k in doc:
                copies.append((f"{fname}.{k}", doc[k]))
        auxv_raw = doc.get("aux_verification")
        if isinstance(auxv_raw, dict):
            for k in aux_keys:
                if k in auxv_raw:
                    copies.append((f"{fname}.aux_verification.{k}", auxv_raw[k]))
    return copies


def _values_equal_strict(a: Any, b: Any) -> bool:
    """Compare JSON values while distinguishing booleans from ints (``1 != True``)."""
    return isinstance(a, bool) is isinstance(b, bool) and a == b


def _validate_dprime_metadata(
    eval_dir: Path,
    *,
    arm: str,
    condition: str,
    eval_seed: int,
    checkpoint_iter: int,
    expected_ckpt_sha256: str | None,
    expected_sidecar_sha256: str | None,
    errs: list[str],
) -> tuple[str | None, str | None]:
    """Validate complete D' eval metadata (``run_meta.json``/``eval_meta.json`` + ``output_validation.json``)."""
    rm_path = eval_dir / "run_meta.json"
    em_path = eval_dir / "eval_meta.json"
    meta_files: list[tuple[str, dict[str, Any]]] = []
    for fname, p in (("run_meta.json", rm_path), ("eval_meta.json", em_path)):
        if p.is_file():
            try:
                doc = load_json(p)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"unreadable {fname}: {exc}")
                continue
            if not isinstance(doc, dict):
                errs.append(f"{fname} is not a JSON object")
                continue
            meta_files.append((fname, doc))
    if not meta_files:
        errs.append(f"missing run_meta.json / eval_meta.json in {eval_dir}")
        return None, None

    meta: dict[str, Any] = dict(meta_files[0][1])
    if len(meta_files) > 1:
        second = meta_files[1][1]
        for k in (
            "status", "arm", "arm_id", "train_seed", "checkpoint_iter",
            "eval_variant", "eval_seed", "use_metadata_cache",
            "model_sha256", "checkpoint_sha256", "sidecar_sha256", "acp_state_sha256",
            "aux_height_weight", "height_head_restored", "opt_wm_restored",
            "opt_wm_adam_count", "opt_wm_adam_state_entries",
            "height_head_forward_calls", "height_head_calls",
            "height_head_params", "actor_in_features", "aux_merge_verified",
            "xi_restored_from_sidecar", "xi_restore_required",
        ):
            if (k in meta) != (k in second):
                errs.append(f"metadata key {k!r} present in only one of run_meta.json / eval_meta.json")
            elif k in meta and not _values_equal_strict(meta[k], second[k]):
                errs.append(f"metadata mismatch between run_meta.json and eval_meta.json on {k}")
        if "aux_verification" in meta or "aux_verification" in second:
            av1 = meta.get("aux_verification")
            av2 = second.get("aux_verification")
            if not isinstance(av1, dict) or not isinstance(av2, dict):
                errs.append("metadata mismatch between run_meta.json and eval_meta.json on aux_verification")
            else:
                for ak in sorted(set(av1.keys()) | set(av2.keys())):
                    if (ak in av1) != (ak in av2) or not _values_equal_strict(av1.get(ak), av2.get(ak)):
                        errs.append(f"metadata mismatch between run_meta.json and eval_meta.json on aux_verification.{ak}")
        meta.update({k: v for k, v in second.items() if k not in meta or meta[k] is None})

    if meta.get("status") != "completed":
        errs.append(f"meta status={meta.get('status')!r} != 'completed'")

    expected_train_seed = 42 if "42" in arm else (43 if "43" in arm else None)
    if expected_train_seed is None:
        errs.append(f"cannot determine expected train_seed for arm={arm!r}")
        return None, None
    expected_arm_id = CANONICAL_ARM_IDS[expected_train_seed]

    arm_present = [meta.get(k) for k in ("arm", "arm_id") if meta.get(k) is not None]
    if not arm_present or any(str(v) != expected_arm_id for v in arm_present):
        errs.append(f"meta arm/arm_id={arm_present!r} != expected {expected_arm_id!r}")

    rm_train_seed = meta.get("train_seed")
    if not _is_strict_int(rm_train_seed) or int(rm_train_seed) != expected_train_seed:
        errs.append(f"meta train_seed={rm_train_seed!r} != expected {expected_train_seed}")

    rm_ckpt_iter = meta.get("checkpoint_iter")
    ckpt_str = meta.get("checkpoint") or meta.get("model_path")
    ckpt_name_iter: int | None = None
    if _is_nonempty_str(ckpt_str):
        m_ck = re.match(r"^model_(\d+)\.pt$", Path(str(ckpt_str)).name)
        if m_ck is not None:
            ckpt_name_iter = int(m_ck.group(1))
    if rm_ckpt_iter is not None:
        if not _is_strict_int(rm_ckpt_iter) or int(rm_ckpt_iter) != int(checkpoint_iter):
            errs.append(f"meta checkpoint_iter={rm_ckpt_iter!r} != expected {checkpoint_iter}")
    elif ckpt_name_iter is None:
        errs.append("meta missing checkpoint_iter and valid model_<iter>.pt checkpoint path")
    if ckpt_name_iter is not None and ckpt_name_iter != int(checkpoint_iter):
        errs.append(f"meta checkpoint filename iter={ckpt_name_iter} != expected {checkpoint_iter}")

    rm_var = meta.get("eval_variant")
    expected_var_raw = "robust" if condition == "eval_2000_robust" else condition
    if not _is_nonempty_str(rm_var) or str(rm_var) != expected_var_raw:
        errs.append(f"meta eval_variant={rm_var!r} != expected {expected_var_raw!r}")

    rm_seed = meta.get("eval_seed")
    if not _is_strict_int(rm_seed) or int(rm_seed) != int(eval_seed):
        errs.append(f"meta eval_seed={rm_seed!r} != expected {eval_seed}")

    if meta.get("use_metadata_cache") is not False:
        errs.append(f"meta use_metadata_cache={meta.get('use_metadata_cache')!r} != False")

    m_sha_a = meta.get("model_sha256")
    m_sha_b = meta.get("checkpoint_sha256")
    if m_sha_a is not None and m_sha_b is not None and m_sha_a != m_sha_b:
        errs.append(f"meta model_sha256={m_sha_a!r} != checkpoint_sha256={m_sha_b!r}")
    ckpt_sha = m_sha_a if m_sha_a is not None else m_sha_b
    if not _is_nonempty_str(ckpt_sha):
        errs.append("meta missing/empty model_sha256 / checkpoint_sha256")
        ckpt_sha = None
    else:
        ckpt_sha = str(ckpt_sha).strip()
        if expected_ckpt_sha256 is not None and ckpt_sha != expected_ckpt_sha256:
            errs.append(f"model_sha256 mismatch: {ckpt_sha} != {expected_ckpt_sha256}")

    s_sha_a = meta.get("sidecar_sha256")
    s_sha_b = meta.get("acp_state_sha256")
    if s_sha_a is not None and s_sha_b is not None and s_sha_a != s_sha_b:
        errs.append(f"meta sidecar_sha256={s_sha_a!r} != acp_state_sha256={s_sha_b!r}")
    sidecar_sha = s_sha_a if s_sha_a is not None else s_sha_b
    if not _is_nonempty_str(sidecar_sha):
        errs.append("meta missing/empty sidecar_sha256 / acp_state_sha256")
        sidecar_sha = None
    else:
        sidecar_sha = str(sidecar_sha).strip()
        if expected_sidecar_sha256 is not None and sidecar_sha != expected_sidecar_sha256:
            errs.append(f"sidecar_sha256 mismatch: {sidecar_sha} != {expected_sidecar_sha256}")

    obs = meta.get("observed_seed")
    if not isinstance(obs, dict):
        errs.append("meta missing observed_seed dict")
    else:
        for st_key in OBSERVED_SEED_STAGES:
            sv = obs.get(st_key)
            if not _is_strict_int(sv) or int(sv) != int(eval_seed):
                errs.append(f"observed_seed.{st_key}={sv!r} != expected {eval_seed}")

    for fname, doc in meta_files:
        if "aux_verification" in doc and not isinstance(doc["aux_verification"], dict):
            errs.append(f"{fname} aux_verification is not a JSON object")

    def _require_all_true(label: str, copies: list[tuple[str, Any]]) -> None:
        if not copies:
            errs.append(f"missing required {label}")
            return
        for loc, val in copies:
            if val is not True:
                errs.append(f"{loc}={val!r} != True")

    def _require_all_int(label: str, copies: list[tuple[str, Any]], expected: int) -> None:
        if not copies:
            errs.append(f"missing required {label}")
            return
        for loc, val in copies:
            if not _is_strict_int(val) or int(val) != expected:
                errs.append(f"{loc}={val!r} != {expected}")

    aux_w_copies = _collect_meta_field_copies(
        meta_files,
        top_keys=("aux_height_weight",),
        aux_keys=("aux_height_weight_after_merge",),
    )
    if not aux_w_copies:
        errs.append("missing required aux_height_weight")
    else:
        for loc, val in aux_w_copies:
            if not _is_finite_number(val) or float(val) != 1.0:
                errs.append(f"{loc}={val!r} != 1.0")

    _require_all_true(
        "aux_merge_verified",
        _collect_meta_field_copies(meta_files, top_keys=("aux_merge_verified",), aux_keys=("aux_merge_verified",)),
    )
    _require_all_true(
        "height_head_restored",
        _collect_meta_field_copies(meta_files, top_keys=("height_head_restored",), aux_keys=("height_head_restored",)),
    )
    _require_all_int(
        "opt_wm_adam_count",
        _collect_meta_field_copies(
            meta_files,
            top_keys=("opt_wm_adam_count", "opt_wm_adam_state_entries"),
            aux_keys=("opt_wm_adam_state_entries", "opt_wm_adam_count"),
        ),
        OPT_WM_ADAM_COUNT_EXPECTED,
    )
    _require_all_true(
        "opt_wm_restored",
        _collect_meta_field_copies(meta_files, top_keys=("opt_wm_restored",), aux_keys=("opt_wm_restored",)),
    )
    _require_all_int(
        "height_head_forward_calls",
        _collect_meta_field_copies(
            meta_files,
            top_keys=("height_head_forward_calls", "height_head_calls"),
            aux_keys=("height_head_calls", "height_head_forward_calls"),
        ),
        0,
    )

    xi_rest_copies = _collect_meta_field_copies(
        meta_files,
        top_keys=("xi_restored_from_sidecar",),
        aux_keys=("xi_restored_from_sidecar",),
    )
    xi_req_copies = _collect_meta_field_copies(
        meta_files,
        top_keys=("xi_restore_required",),
        aux_keys=("xi_restore_required",),
    )
    if expected_var_raw in XI_RESTORE_REQUIRED_VARIANTS:
        _require_all_true(f"xi_restored_from_sidecar (variant={expected_var_raw})", xi_rest_copies)
        for loc, val in xi_req_copies:
            if val is not True:
                errs.append(f"{loc}={val!r} != True for variant {expected_var_raw!r}")
    else:
        if len({(type(v), v) for _, v in xi_rest_copies}) > 1:
            errs.append(f"contradictory xi_restored_from_sidecar copies: {xi_rest_copies!r}")
        for loc, val in xi_req_copies:
            if val is not False:
                errs.append(f"{loc}={val!r} != False for variant {expected_var_raw!r}")

    for loc, val in _collect_meta_field_copies(
        meta_files, top_keys=("height_head_params",), aux_keys=("height_head_params",)
    ):
        if val is not None and (not _is_strict_int(val) or int(val) != AUX_HEAD_PARAM_COUNT):
            errs.append(f"{loc}={val!r} != {AUX_HEAD_PARAM_COUNT}")

    for loc, val in _collect_meta_field_copies(
        meta_files, top_keys=("actor_in_features",), aux_keys=("actor_in_features",)
    ):
        if val is not None and (not _is_strict_int(val) or int(val) != 469):
            errs.append(f"{loc}={val!r} != 469")

    ov_path = eval_dir / "output_validation.json"
    if not ov_path.is_file():
        errs.append("missing output_validation.json")
    else:
        try:
            ov = load_json(ov_path)
            if not isinstance(ov, dict) or ov.get("ok") is not True:
                errs.append(f"output_validation.ok={ov.get('ok') if isinstance(ov, dict) else ov!r} != True")
            elif "unfinished_total" in ov and (not _is_strict_int(ov["unfinished_total"]) or int(ov["unfinished_total"]) != 0):
                errs.append(f"output_validation.unfinished_total={ov['unfinished_total']!r} != 0")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"unreadable output_validation.json: {exc}")

    return ckpt_sha, sidecar_sha


def load_and_validate_eval_csv(
    csv_path: Path,
    *,
    arm: str,
    condition: str,
    eval_seed: int,
    checkpoint_iter: int,
    expected_eps_per_clip: int,
    expected_csv_sha256: str | None = None,
    require_run_meta: bool = False,
    expected_ckpt_sha256: str | None = None,
    expected_sidecar_sha256: str | None = None,
) -> EvalDataset:
    """Read raw ``per_episode.csv`` and enforce strict Phase 3B integrity checks."""
    errs: list[str] = []
    if not csv_path.is_file():
        return EvalDataset(
            arm=arm,
            condition=condition,
            eval_seed=eval_seed,
            checkpoint_iter=checkpoint_iter,
            csv_path=csv_path,
            csv_sha256="",
            records=[],
            ok=False,
            errors=[f"missing CSV: {csv_path}"],
        )

    actual_sha = sha256_file(csv_path)
    if expected_csv_sha256 is not None and actual_sha != expected_csv_sha256:
        errs.append(f"csv sha256 mismatch: {actual_sha} != {expected_csv_sha256}")

    records: list[dict[str, Any]] = []
    expected_rows = len(ALL_12) * expected_eps_per_clip
    seen_keys: set[tuple[int, int]] = set()
    by_mid_eps: dict[int, set[int]] = defaultdict(set)

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_CSV_COLS if c not in fieldnames]
        if missing_cols:
            errs.append(f"missing CSV columns: {missing_cols}")
        else:
            for idx, r in enumerate(reader):
                try:
                    mid = int(r["motion_id"])
                    ep = int(r["episode"])
                except (TypeError, ValueError) as exc:
                    errs.append(f"row {idx}: invalid motion_id/episode ({exc})")
                    continue

                if (mid, ep) in seen_keys:
                    errs.append(f"duplicate key (motion_id={mid}, episode={ep})")
                seen_keys.add((mid, ep))
                by_mid_eps[mid].add(ep)

                parsed_num: dict[str, float] = {}
                for col in NUMERIC_CSV_COLS:
                    raw = r.get(col, "")
                    try:
                        fv = float(raw)
                    except (TypeError, ValueError):
                        errs.append(f"row {idx}: non-numeric {col}={raw!r}")
                        fv = float("nan")
                    if not math.isfinite(fv):
                        errs.append(f"row {idx}: non-finite {col}={raw!r}")
                    parsed_num[col] = fv

                raw_unfin = parsed_num["unfinished"]
                if not math.isfinite(raw_unfin) or raw_unfin != 0.0:
                    errs.append(f"row {idx}: unfinished={r.get('unfinished', '')!r} != 0")
                    unfin = 1
                else:
                    unfin = 0

                succ = _safe_int_binary(r["success"], "success", errs, idx) if math.isfinite(parsed_num["success"]) else 0
                strict_s = _safe_int_binary(r["strict_success"], "strict_success", errs, idx) if math.isfinite(parsed_num["strict_success"]) else 0
                surv = _safe_int_binary(r["survive"], "survive", errs, idx) if math.isfinite(parsed_num["survive"]) else 0

                records.append({
                    "motion_id": mid,
                    "clip": str(r["clip"]),
                    "split": "train" if mid in set(TRAIN_8) else "unseen",
                    "episode": ep,
                    "frames_survived": int(round(parsed_num["frames_survived"])) if math.isfinite(parsed_num["frames_survived"]) else 0,
                    "num_frames_runtime": int(round(parsed_num["num_frames_runtime"])) if math.isfinite(parsed_num["num_frames_runtime"]) else 0,
                    "progress": float(parsed_num["progress"]),
                    "survive": surv,
                    "success": succ,
                    "strict_success": strict_s,
                    "label_agreement": float(parsed_num["label_agreement"]),
                    "max_xy": float(parsed_num["max_xy"]),
                    "termination_reason": str(r.get("termination_reason", "")),
                    "unfinished": unfin,
                })

    if len(records) != expected_rows:
        errs.append(f"row count {len(records)} != {expected_rows}")
    if set(by_mid_eps.keys()) != set(ALL_12):
        errs.append(f"motion_id set mismatch: {sorted(by_mid_eps.keys())} != {sorted(ALL_12)}")
    expected_ep_set = set(range(expected_eps_per_clip))
    for m in ALL_12:
        got_eps = by_mid_eps.get(m, set())
        if got_eps != expected_ep_set:
            errs.append(f"motion_id {m}: episodes count={len(got_eps)} != {expected_eps_per_clip}")

    # Optional/required run_meta.json + eval_meta.json + summary cross-checks
    eval_dir = csv_path.parent
    ckpt_sha: str | None = None
    sidecar_sha: str | None = None
    if require_run_meta:
        ckpt_sha, sidecar_sha = _validate_dprime_metadata(
            eval_dir,
            arm=arm,
            condition=condition,
            eval_seed=eval_seed,
            checkpoint_iter=checkpoint_iter,
            expected_ckpt_sha256=expected_ckpt_sha256,
            expected_sidecar_sha256=expected_sidecar_sha256,
            errs=errs,
        )
    else:
        rm_path = eval_dir / "run_meta.json"
        if rm_path.is_file():
            rm = load_json(rm_path)
            if rm.get("status") != "completed":
                errs.append(f"run_meta.status={rm.get('status')!r} != 'completed'")
            rm_seed = rm.get("eval_seed", rm.get("seed"))
            if rm_seed is not None and int(rm_seed) != int(eval_seed):
                errs.append(f"run_meta eval_seed={rm_seed} != expected {eval_seed}")
            rm_var = rm.get("eval_variant", rm.get("mode"))
            expected_var_raw = "robust" if condition == "eval_2000_robust" else condition
            if rm_var is not None and str(rm_var) != expected_var_raw:
                errs.append(f"run_meta eval_variant={rm_var!r} != expected {expected_var_raw!r}")
            ckpt_sha = rm.get("checkpoint_sha256")
            sidecar_sha = rm.get("acp_state_sha256")
            if expected_ckpt_sha256 is not None and ckpt_sha != expected_ckpt_sha256:
                errs.append(f"checkpoint_sha256 mismatch: {ckpt_sha} != {expected_ckpt_sha256}")
            if expected_sidecar_sha256 is not None and sidecar_sha != expected_sidecar_sha256:
                errs.append(f"acp_state_sha256 mismatch: {sidecar_sha} != {expected_sidecar_sha256}")

    # Cross-check robust_eval.json / eval_summary.json against raw CSV if present
    if not errs and records:
        by_clip: dict[str, dict[str, float]] = {}
        for m in ALL_12:
            mrows = [x for x in records if x["motion_id"] == m]
            cname = mrows[0]["clip"]
            by_clip[cname] = {
                "success": float(np.mean([x["success"] for x in mrows])),
                "strict_success": float(np.mean([x["strict_success"] for x in mrows])),
                "progress": float(np.mean([x["progress"] for x in mrows])),
            }
        ov_raw = {k: float(np.mean([v[k] for v in by_clip.values()])) for k in ("success", "strict_success", "progress")}
        for fname, keys in (("robust_eval.json", ("success", "strict_success")), ("eval_summary.json", ("success", "strict_success", "progress"))):
            jp = eval_dir / fname
            if jp.is_file():
                doc = load_json(jp)
                ov_j = doc.get("overall") or {}
                for k in keys:
                    if k in ov_j and abs(float(ov_j[k]) - ov_raw[k]) > 2e-5:
                        errs.append(f"{fname} overall.{k}={ov_j[k]} != raw={ov_raw[k]}")

    return EvalDataset(
        arm=arm,
        condition=condition,
        eval_seed=eval_seed,
        checkpoint_iter=checkpoint_iter,
        csv_path=csv_path,
        csv_sha256=actual_sha,
        records=records,
        checkpoint_sha256=ckpt_sha,
        acp_state_sha256=sidecar_sha,
        ok=len(errs) == 0,
        errors=errs,
    )


def load_frozen_comparators(
    root: Path,
    lock_doc: dict[str, Any],
    *,
    verify_hashes: bool = True,
) -> dict[tuple[str, str, int], EvalDataset]:
    """Load and verify all 22 frozen comparator CSVs keyed by ``(arm, condition, eval_seed)``."""
    out: dict[tuple[str, str, int], EvalDataset] = {}
    csv_map = lock_doc["comparator_baseline_csvs"]
    for key, spec in csv_map.items():
        arm = str(spec["arm"])
        ev = str(spec["eval_variant"])
        es = int(spec["eval_seed"])
        is_mid = "eval_2000" in key
        cond = "eval_2000_robust" if is_mid else ev
        ckpt_iter = 2000 if is_mid else 4000
        exp_eps = int(spec["expected_eps_per_clip"])
        exp_sha = str(spec["sha256"]) if verify_hashes else None
        ds = load_and_validate_eval_csv(
            root / spec["csv_path"],
            arm=arm,
            condition=cond,
            eval_seed=es,
            checkpoint_iter=ckpt_iter,
            expected_eps_per_clip=exp_eps,
            expected_csv_sha256=exp_sha,
            require_run_meta=False,
        )
        out[(arm, cond, es)] = ds
    return out


# ---------------------------------------------------------------------------
# Phase 3B Eval Discovery & Integrity Audit
# ---------------------------------------------------------------------------
def _candidate_eval_dirs(p3b_eval_root: Path, seed: int, condition: str, eval_seed: int) -> list[Path]:
    slug = f"arm_dp{seed}_d"
    if condition == "eval_2000_robust":
        names = [
            f"{slug}_eval_2000_robust_es{eval_seed}",
            f"{slug}_eval_2000_robust_s{eval_seed}",
            f"{slug}_2000_robust_es{eval_seed}",
            f"{slug}_eval2000_robust_es{eval_seed}",
        ]
        cands = [p3b_eval_root / n for n in names]
        cands.append(p3b_eval_root / slug / "eval_2000")
        return cands
    names = [
        f"{slug}_{condition}_es{eval_seed}",
        f"{slug}_{condition}_s{eval_seed}",
        f"{slug}_eval_4000_{condition}_es{eval_seed}",
        f"{slug}_eval_4000_{condition}_s{eval_seed}",
    ]
    cands = [p3b_eval_root / n for n in names]
    cands.append(p3b_eval_root / slug / f"{condition}_es{eval_seed}")
    return cands


def _classify_eval_meta(meta: dict[str, Any], cand_dir: Path) -> tuple[str, str, int] | None:
    """Extract ``(arm_canon, condition, eval_seed)`` from metadata if unambiguous."""
    arm_raw = str(meta.get("arm") or meta.get("arm_id") or "").strip()
    if arm_raw in ("arm_dp42_d", "D'42", "D'42-D"):
        arm_canon = "D'42"
    elif arm_raw in ("arm_dp43_d", "D'43", "D'43-D"):
        arm_canon = "D'43"
    else:
        return None

    ev_raw = meta.get("eval_variant")
    if not _is_nonempty_str(ev_raw):
        return None
    ev = str(ev_raw).strip()

    es = meta.get("eval_seed")
    if not _is_strict_int(es):
        return None
    es_int = int(es)

    ckpt_iter_raw = meta.get("checkpoint_iter")
    ckpt_s = str(meta.get("checkpoint") or meta.get("model_path") or "")
    if _is_strict_int(ckpt_iter_raw):
        is_mid = int(ckpt_iter_raw) == 2000
    elif "model_2000.pt" in ckpt_s:
        is_mid = True
    elif "model_4000.pt" in ckpt_s:
        is_mid = False
    else:
        is_mid = "2000" in cand_dir.name and "4000" not in cand_dir.name

    cond = "eval_2000_robust" if (is_mid and ev == "robust") else ev
    return (arm_canon, cond, es_int)


def _is_within_root(path: Path, root_dir: Path) -> bool:
    try:
        path.resolve().relative_to(root_dir.resolve())
        return True
    except ValueError:
        return False


def _has_symlink_escape(cand_dir: Path, canonical_root: Path) -> bool:
    if os.path.islink(cand_dir):
        return True
    cur = cand_dir
    canon_res = canonical_root.resolve()
    while True:
        if os.path.islink(cur):
            return True
        if cur.resolve() == canon_res:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    return not _is_within_root(cand_dir, canon_res)


def discover_phase3b_evals(
    root: Path,
    *,
    p3b_eval_root: Path | None = None,
    require_run_meta: bool = True,
    frozen_checkpoints_path: Path | None = None,
) -> dict[tuple[str, str, int], EvalDataset]:
    """Locate and validate all 10 formal + 2 midpoint Phase 3B eval datasets."""
    canonical_t3_root = (root / "artifacts/phase3b/T3_eval").resolve()
    eval_root = p3b_eval_root.resolve() if p3b_eval_root is not None else canonical_t3_root
    eval_root_in_canonical = (eval_root == canonical_t3_root) or _is_within_root(eval_root, canonical_t3_root)

    lock_entries: dict[tuple[str, int], dict[str, str]] = {}
    lock_errs: list[str] = []
    if require_run_meta:
        lock_path = _resolve_frozen_checkpoints_path(root, frozen_checkpoints_path)
        lock_entries, lock_errs = _load_and_validate_frozen_checkpoints_lock(lock_path)

    # Aggregate ALL candidate directories under eval_root (and optional T2_train midpoint) BEFORE ambiguity checks.
    discovered_by_key: dict[tuple[str, str, int], list[Path]] = defaultdict(list)
    out_of_root_errs: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    unattributed_cands: list[str] = []
    scanned_dirs: set[Path] = set()

    if eval_root.is_dir():
        for pat in ("run_meta.json", "eval_meta.json", "per_episode.csv"):
            for fp in sorted(eval_root.rglob(pat)):
                if any(part.startswith("_failed_attempt_") for part in fp.parts):
                    continue
                cdir = fp.parent
                if cdir in scanned_dirs:
                    continue
                scanned_dirs.add(cdir)
                if _has_symlink_escape(cdir, canonical_t3_root) or not _is_within_root(cdir, canonical_t3_root):
                    key_guess = None
                    for mf in ("run_meta.json", "eval_meta.json"):
                        if (cdir / mf).is_file():
                            try:
                                key_guess = _classify_eval_meta(load_json(cdir / mf), cdir)
                                break
                            except Exception:  # noqa: BLE001
                                pass
                    msg = f"out-of-root or symlink-escaped eval dir: {cdir} -> {cdir.resolve()}"
                    if key_guess is not None:
                        out_of_root_errs[key_guess].append(msg)
                    else:
                        unattributed_cands.append(msg)
                    continue

                classified = False
                for mf in ("run_meta.json", "eval_meta.json"):
                    if (cdir / mf).is_file():
                        try:
                            meta_doc = load_json(cdir / mf)
                            k_cls = _classify_eval_meta(meta_doc, cdir)
                            if k_cls is not None:
                                discovered_by_key[k_cls].append(cdir.resolve())
                                classified = True
                                break
                        except Exception:  # noqa: BLE001
                            pass
                if not classified:
                    # Match by directory naming convention if metadata was unreadable/wrong so it attaches to the slot
                    matched_name = False
                    for seed in TRAIN_SEEDS:
                        arm_canon = f"D'{seed}"
                        for cond, es in list(FINAL_CONDITIONS) + [("eval_2000_robust", 42)]:
                            named_resolved = [p.resolve() for p in _candidate_eval_dirs(eval_root, seed, cond, es)]
                            if cdir.resolve() in named_resolved:
                                discovered_by_key[(arm_canon, cond, es)].append(cdir.resolve())
                                matched_name = True
                    if not matched_name:
                        unattributed_cands.append(f"unclassified candidate eval dir under T3_eval: {cdir}")

    # Optional midpoint eval_2000 under T2_train/{arm}/eval_2000 if produced there
    t2_root = (root / "artifacts/phase3b/T2_train").resolve()
    for seed in TRAIN_SEEDS:
        arm_id = CANONICAL_ARM_IDS[seed]
        mid_t2 = t2_root / arm_id / "eval_2000"
        if mid_t2.is_dir() and any((mid_t2 / fn).is_file() for fn in ("per_episode.csv", "run_meta.json", "eval_meta.json")):
            if _has_symlink_escape(mid_t2, t2_root):
                out_of_root_errs[(f"D'{seed}", "eval_2000_robust", 42)].append(
                    f"out-of-root or symlink-escaped midpoint eval dir: {mid_t2}"
                )
            else:
                discovered_by_key[(f"D'{seed}", "eval_2000_robust", 42)].append(mid_t2.resolve())

    out: dict[tuple[str, str, int], EvalDataset] = {}
    all_specs = []
    for seed in TRAIN_SEEDS:
        arm_canon = f"D'{seed}"
        for cond, es in FINAL_CONDITIONS:
            all_specs.append((seed, arm_canon, cond, es, 4000, 32))
        all_specs.append((seed, arm_canon, "eval_2000_robust", 42, 2000, 8))

    for seed, arm_canon, cond, es, ckpt_it, n_eps in all_specs:
        key = (arm_canon, cond, es)
        # Aggregate ALL candidate dirs from both explicit name layout and rglob scan before checking ambiguity
        named_cands = []
        if eval_root.is_dir():
            for d in _candidate_eval_dirs(eval_root, seed, cond, es):
                if any((d / fn).is_file() for fn in ("per_episode.csv", "run_meta.json", "eval_meta.json")):
                    if _has_symlink_escape(d, canonical_t3_root) or not _is_within_root(d, canonical_t3_root):
                        out_of_root_errs[key].append(f"out-of-root or symlink-escaped eval dir: {d}")
                    else:
                        named_cands.append(d.resolve())

        all_cands = named_cands + discovered_by_key.get(key, [])
        unique_cands = list(dict.fromkeys(all_cands))

        slot_errs: list[str] = []
        if not eval_root_in_canonical and cond != "eval_2000_robust":
            slot_errs.append(f"formal eval root {eval_root} is outside canonical {canonical_t3_root}")
        elif not eval_root_in_canonical:
            slot_errs.append(f"eval root {eval_root} is outside canonical {canonical_t3_root}")
        slot_errs.extend(out_of_root_errs.get(key, []))
        if len(unique_cands) > 1:
            slot_errs.append(f"ambiguous multiple eval dirs for {key}: {[str(c) for c in unique_cands]}")

        locked_ckpt_sha: str | None = None
        locked_sidecar_sha: str | None = None
        if require_run_meta:
            if lock_errs:
                slot_errs.extend(lock_errs)
            cent = lock_entries.get((arm_canon, ckpt_it))
            if cent is None:
                slot_errs.append(f"missing/invalid frozen_checkpoints_p3b.json entry for {(arm_canon, ckpt_it)}")
            else:
                locked_ckpt_sha = cent["model_sha256"]
                locked_sidecar_sha = cent["sidecar_sha256"]

        if slot_errs:
            chosen_csv = (unique_cands[0] / "per_episode.csv") if unique_cands else (_candidate_eval_dirs(eval_root, seed, cond, es)[0] / "per_episode.csv")
            out[key] = EvalDataset(
                arm=arm_canon,
                condition=cond,
                eval_seed=es,
                checkpoint_iter=ckpt_it,
                csv_path=chosen_csv,
                csv_sha256="",
                records=[],
                ok=False,
                errors=slot_errs,
            )
            continue

        chosen = unique_cands[0] if unique_cands else _candidate_eval_dirs(eval_root, seed, cond, es)[0]
        ds = load_and_validate_eval_csv(
            chosen / "per_episode.csv",
            arm=arm_canon,
            condition=cond,
            eval_seed=es,
            checkpoint_iter=ckpt_it,
            expected_eps_per_clip=n_eps,
            require_run_meta=require_run_meta,
            expected_ckpt_sha256=locked_ckpt_sha,
            expected_sidecar_sha256=locked_sidecar_sha,
        )
        out[key] = ds

    if unattributed_cands:
        for ds in out.values():
            ds.ok = False
            ds.errors = list(ds.errors or []) + list(unattributed_cands)

    # Verify non-empty checkpoint/sidecar consistency across ALL 5 formal evals of each D' seed
    for seed in TRAIN_SEEDS:
        arm_canon = f"D'{seed}"
        formal_dss = [out[(arm_canon, cond, es)] for cond, es in FINAL_CONDITIONS]
        ckpts = [d.checkpoint_sha256 for d in formal_dss]
        sidecars = [d.acp_state_sha256 for d in formal_dss]
        if any(not _is_nonempty_str(x) for x in ckpts):
            for d in formal_dss:
                if d.ok:
                    d.ok = False
                    d.errors = list(d.errors or []) + [f"{arm_canon}: missing/empty model_4000 checkpoint_sha256 in formal eval set"]
        elif len(set(ckpts)) > 1:
            for d in formal_dss:
                d.ok = False
                d.errors = list(d.errors or []) + [f"{arm_canon}: inconsistent model_4000 checkpoint_sha256 across formal evals: {sorted(set(ckpts))}"]

        if any(not _is_nonempty_str(x) for x in sidecars):
            for d in formal_dss:
                if d.ok:
                    d.ok = False
                    d.errors = list(d.errors or []) + [f"{arm_canon}: missing/empty acp_state_4000 sidecar_sha256 in formal eval set"]
        elif len(set(sidecars)) > 1:
            for d in formal_dss:
                d.ok = False
                d.errors = list(d.errors or []) + [f"{arm_canon}: inconsistent acp_state_4000 sha256 across formal evals: {sorted(set(sidecars))}"]

        mid_ds = out[(arm_canon, "eval_2000_robust", 42)]
        nonempty_formal_ckpts = {x for x in ckpts if _is_nonempty_str(x)}
        if mid_ds.ok:
            if not _is_nonempty_str(mid_ds.checkpoint_sha256) or not _is_nonempty_str(mid_ds.acp_state_sha256):
                mid_ds.ok = False
                mid_ds.errors = list(mid_ds.errors or []) + [f"{arm_canon}: eval_2000 missing/empty checkpoint or sidecar sha256"]
            elif mid_ds.checkpoint_sha256 in nonempty_formal_ckpts:
                mid_ds.ok = False
                mid_ds.errors = list(mid_ds.errors or []) + [f"{arm_canon}: eval_2000 checkpoint_sha256 matches formal eval_4000!"]

    return out


# ---------------------------------------------------------------------------
# Episode Reduction & Stratified Bootstrap 95% CIs
# ---------------------------------------------------------------------------
def summarize_records(records: list[dict[str, Any]], mids: list[int]) -> dict[str, Any]:
    """Compute exact unrounded counts, rates, progress, and failure modes over ``mids``."""
    by_mid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    mset = set(mids)
    for r in records:
        if r["motion_id"] in mset:
            by_mid[r["motion_id"]].append(r)

    per_clip: dict[int, dict[str, Any]] = {}
    for m in mids:
        ces = by_mid.get(m, [])
        if not ces:
            continue
        n = len(ces)
        p1 = float(np.mean([e["progress"] for e in ces]))
        w_p2 = int(sum(e["success"] for e in ces))
        w_st = int(sum(e["strict_success"] for e in ces))
        w_sv = int(sum(e["survive"] for e in ces))
        fail_frames = [e["frames_survived"] for e in ces if e["success"] == 0]
        reasons = Counter(e["termination_reason"] for e in ces)
        per_clip[m] = {
            "motion_id": m,
            "clip": ces[0]["clip"],
            "episodes": n,
            "P1_progress": p1,
            "P2_wins": w_p2,
            "P2_success": w_p2 / n,
            "P2_pct": (w_p2 / n) * 100.0,
            "strict_wins": w_st,
            "strict_success": w_st / n,
            "strict_pct": (w_st / n) * 100.0,
            "survive_wins": w_sv,
            "survive": w_sv / n,
            "survive_pct": (w_sv / n) * 100.0,
            "median_fail_frame": float(np.median(fail_frames)) if fail_frames else None,
            "termination_reasons": dict(reasons),
        }

    cs = [per_clip[m] for m in mids if m in per_clip]
    if not cs:
        return {
            "clips": 0,
            "episodes": 0,
            "P1_progress": 0.0,
            "P2_wins": 0,
            "P2_pct": 0.0,
            "strict_wins": 0,
            "strict_pct": 0.0,
            "survive_wins": 0,
            "survive_pct": 0.0,
            "median_fail_frame": None,
            "termination_reasons": {},
            "per_clip": {},
        }
    all_eps = [e for m in mids for e in by_mid.get(m, [])]
    fail_all = [e["frames_survived"] for e in all_eps if e["success"] == 0]
    reasons_all = Counter(e["termination_reason"] for e in all_eps)
    return {
        "clips": len(cs),
        "episodes": int(sum(c["episodes"] for c in cs)),
        "P1_progress": float(np.mean([c["P1_progress"] for c in cs])),
        "P2_wins": int(sum(c["P2_wins"] for c in cs)),
        "P2_pct": float(np.mean([c["P2_pct"] for c in cs])),
        "strict_wins": int(sum(c["strict_wins"] for c in cs)),
        "strict_pct": float(np.mean([c["strict_pct"] for c in cs])),
        "survive_wins": int(sum(c["survive_wins"] for c in cs)),
        "survive_pct": float(np.mean([c["survive_pct"] for c in cs])),
        "median_fail_frame": float(np.median(fail_all)) if fail_all else None,
        "termination_reasons": dict(reasons_all),
        "per_clip": per_clip,
    }


def _pack_strata(
    records_by_es: dict[int, list[dict[str, Any]]],
    mids: list[int],
    metric: str,
) -> list[np.ndarray]:
    """Pack ``(clip x eval_seed)`` strata arrays in deterministic order."""
    mset = set(mids)
    strata: list[np.ndarray] = []
    for es in sorted(records_by_es.keys()):
        by_mid: dict[int, list[float]] = defaultdict(list)
        for r in records_by_es[es]:
            if r["motion_id"] in mset:
                by_mid[r["motion_id"]].append(float(r[metric]))
        for m in mids:
            if m in by_mid and by_mid[m]:
                strata.append(np.asarray(by_mid[m], dtype=np.float64))
    return strata


def _boot_strata_means(strata: list[np.ndarray], rng: np.random.Generator, n_boot: int) -> np.ndarray:
    total = np.zeros(n_boot, dtype=np.float64)
    for arr in strata:
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        total += arr[idx].mean(axis=1)
    return total / float(len(strata))


def bootstrap_stratified_delta(
    ref_by_es: dict[int, list[dict[str, Any]]],
    cand_by_es: dict[int, list[dict[str, Any]]],
    mids: list[int],
    metric: str,
    *,
    n_boot: int = 4000,
    seed: int = 3001,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Compute ``scale * (M(cand) - M(ref))`` stratified by ``clip`` or ``clip x eval_seed``."""
    s_ref = _pack_strata(ref_by_es, mids, metric)
    s_cand = _pack_strata(cand_by_es, mids, metric)
    if len(s_ref) != len(s_cand) or not s_ref:
        raise ValueError(f"Strata mismatch: ref={len(s_ref)} vs cand={len(s_cand)}")
    obs = float(np.mean([a.mean() for a in s_cand]) - np.mean([a.mean() for a in s_ref])) * scale
    rng = np.random.default_rng(seed)
    b_ref = _boot_strata_means(s_ref, rng, n_boot)
    b_cand = _boot_strata_means(s_cand, rng, n_boot)
    diff = (b_cand - b_ref) * scale
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "delta": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n_strata": len(s_ref),
        "n_boot": int(n_boot),
        "strata_kind": "clip_x_eval_seed" if len(ref_by_es) > 1 else "clip",
    }


def _equal_strata_counts(
    by_es_a: dict[int, list[dict[str, Any]]],
    by_es_b: dict[int, list[dict[str, Any]]],
    mids: list[int],
) -> tuple[int, int, int, float, float]:
    """Verify equal strata sizes and return exact integer win counts & unrounded P1 means."""
    wins_a = 0
    wins_b = 0
    total_n = 0
    p1_strata_a: list[float] = []
    p1_strata_b: list[float] = []
    if set(by_es_a.keys()) != set(by_es_b.keys()):
        raise ValueError(f"Eval seed mismatch: {sorted(by_es_a.keys())} != {sorted(by_es_b.keys())}")
    for es in sorted(by_es_a.keys()):
        sa = summarize_records(by_es_a[es], mids)
        sb = summarize_records(by_es_b[es], mids)
        for m in mids:
            ca = sa["per_clip"].get(m)
            cb = sb["per_clip"].get(m)
            if ca is None or cb is None:
                raise ValueError(f"Missing clip {m} at eval_seed={es}")
            if ca["episodes"] != cb["episodes"]:
                raise ValueError(f"Unequal episodes at clip={m}, es={es}: {ca['episodes']} != {cb['episodes']}")
            wins_a += int(ca["P2_wins"])
            wins_b += int(cb["P2_wins"])
            total_n += int(ca["episodes"])
            p1_strata_a.append(float(ca["P1_progress"]))
            p1_strata_b.append(float(cb["P1_progress"]))
    return wins_a, wins_b, total_n, float(np.mean(p1_strata_a)), float(np.mean(p1_strata_b))


# ---------------------------------------------------------------------------
# Preregistered G1 Adjudication (Exact Unrounded Counts, Precedence 1 -> 6)
# ---------------------------------------------------------------------------
def evaluate_g1_seed_from_datasets(
    *,
    seed: int,
    d_robust: dict[int, EvalDataset],
    dp_robust: dict[int, EvalDataset],
    d_cf0: EvalDataset,
    dp_cf0: EvalDataset,
) -> dict[str, Any]:
    """Evaluate all G1 primary & safety checks for one training seed using raw CSVs."""
    required = list(d_robust.values()) + list(dp_robust.values()) + [d_cf0, dp_cf0]
    data_ok = all(ds.ok for ds in required)
    integrity_errors = [
        f"{ds.arm} {ds.condition} es{ds.eval_seed}: {'; '.join(ds.errors or [])}"
        for ds in required
        if not ds.ok
    ]

    result: dict[str, Any] = {
        "train_seed": seed,
        "data_ok": data_ok,
        "integrity_errors": integrity_errors,
        "C_T6": None,
        "C_621": None,
        "S_U4": None,
        "S_CF0": None,
        "T6_STOP_LT2": None,
        "T6_INTERMEDIATE_2_TO_5": None,
        "full_pass": False,
        "safety_intact": None,
    }

    # Compute each check independently if its required datasets are valid
    rob_ok = all(ds.ok for ds in list(d_robust.values()) + list(dp_robust.values()))
    if rob_ok:
        d_rec = {es: ds.records for es, ds in d_robust.items()}
        dp_rec = {es: ds.records for es, ds in dp_robust.items()}

        b_t6_w, dp_t6_w, t6_n, _, _ = _equal_strata_counts(d_rec, dp_rec, TRAIN_6_EXCL_831_846)
        b_621_w, dp_621_w, c621_n, _, _ = _equal_strata_counts(d_rec, dp_rec, [621])
        _, _, u4_n, b_u4_p1, dp_u4_p1 = _equal_strata_counts(d_rec, dp_rec, UNSEEN_4_HELD_OUT)

        if t6_n != G1_T6_STRATA_N or c621_n != G1_C621_STRATA_N:
            result["data_ok"] = False
            result["integrity_errors"].append(f"unexpected strata counts t6={t6_n}, c621={c621_n}")
        else:
            t6_gain = dp_t6_w - b_t6_w
            t6_delta_pp = (t6_gain / t6_n) * 100.0
            c621_gain = dp_621_w - b_621_w
            c621_delta_pp = (c621_gain / c621_n) * 100.0
            u4_delta_p1 = dp_u4_p1 - b_u4_p1

            c_t6 = t6_gain >= G1_T6_PASS_MIN_GAIN
            c_621 = c621_gain >= G1_C621_PASS_MIN_GAIN
            s_u4 = u4_delta_p1 >= G1_U4_P1_MIN_DELTA
            stop_lt2 = t6_gain <= G1_T6_STOP_MAX_GAIN
            inter_2_to_5 = G1_T6_STOP_MAX_GAIN < t6_gain < G1_T6_PASS_MIN_GAIN

            result.update({
                "C_T6": c_t6,
                "C_621": c_621,
                "S_U4": s_u4,
                "T6_STOP_LT2": stop_lt2,
                "T6_INTERMEDIATE_2_TO_5": inter_2_to_5,
                "train_6": {
                    "baseline_wins": b_t6_w,
                    "dp_wins": dp_t6_w,
                    "total": t6_n,
                    "net_gain_wins": t6_gain,
                    "baseline_pct": (b_t6_w / t6_n) * 100.0,
                    "dp_pct": (dp_t6_w / t6_n) * 100.0,
                    "delta_pp": t6_delta_pp,
                    "min_pass_wins": b_t6_w + G1_T6_PASS_MIN_GAIN,
                },
                "c621": {
                    "baseline_wins": b_621_w,
                    "dp_wins": dp_621_w,
                    "total": c621_n,
                    "net_gain_wins": c621_gain,
                    "baseline_pct": (b_621_w / c621_n) * 100.0,
                    "dp_pct": (dp_621_w / c621_n) * 100.0,
                    "delta_pp": c621_delta_pp,
                    "min_pass_wins": b_621_w + G1_C621_PASS_MIN_GAIN,
                },
                "unseen_4_u4": {
                    "total": u4_n,
                    "baseline_P1": b_u4_p1,
                    "dp_P1": dp_u4_p1,
                    "delta_P1": u4_delta_p1,
                },
            })

    if d_cf0.ok and dp_cf0.ok:
        b_cf_w, dp_cf_w, cf_n, _, _ = _equal_strata_counts(
            {42: d_cf0.records},
            {42: dp_cf0.records},
            TRAIN_6_EXCL_831_846,
        )
        if cf_n != G1_CF0_T6_STRATA_N:
            result["data_ok"] = False
            result["integrity_errors"].append(f"unexpected clean_f0 t6 count={cf_n}")
        else:
            cf_gain = dp_cf_w - b_cf_w
            cf_delta_pp = (cf_gain / cf_n) * 100.0
            s_cf0 = cf_gain >= G1_CF0_T6_MIN_GAIN
            result["S_CF0"] = s_cf0
            result["clean_f0_t6"] = {
                "baseline_wins": b_cf_w,
                "dp_wins": dp_cf_w,
                "total": cf_n,
                "net_gain_wins": cf_gain,
                "baseline_pct": (b_cf_w / cf_n) * 100.0,
                "dp_pct": (dp_cf_w / cf_n) * 100.0,
                "delta_pp": cf_delta_pp,
                "min_safe_wins": b_cf_w + G1_CF0_T6_MIN_GAIN,
            }

    if result["S_U4"] is not None and result["S_CF0"] is not None:
        result["safety_intact"] = bool(result["S_U4"] and result["S_CF0"])
    if result["data_ok"] and all(result[k] is not None for k in ("C_T6", "C_621", "S_U4", "S_CF0")):
        result["full_pass"] = bool(result["C_T6"] and result["C_621"] and result["S_U4"] and result["S_CF0"])

    return result


def adjudicate_g1_precedence(
    seed42_res: dict[str, Any],
    seed43_res: dict[str, Any],
    *,
    extra_integrity_ok: bool = True,
    extra_integrity_errors: list[str] | None = None,
) -> dict[str, Any]:
    """Apply exact preregistered G1 Precedence 1 -> 6 across seeds 42 and 43."""
    all_errors = list(extra_integrity_errors or [])
    all_errors.extend(seed42_res.get("integrity_errors") or [])
    all_errors.extend(seed43_res.get("integrity_errors") or [])
    integrity_ok = bool(extra_integrity_ok and seed42_res.get("data_ok") and seed43_res.get("data_ok"))

    safety_checks = {
        "S_U4_42": seed42_res.get("S_U4"),
        "S_U4_43": seed43_res.get("S_U4"),
        "S_CF0_42": seed42_res.get("S_CF0"),
        "S_CF0_43": seed43_res.get("S_CF0"),
    }
    safety_failures = [k for k, v in safety_checks.items() if v is False]
    all_safety_known = all(v is not None for v in safety_checks.values())
    safety_intact: bool | None = (len(safety_failures) == 0) if all_safety_known else None

    if not integrity_ok:
        rank = 1
        verdict = "NO_VERDICT"
        reason = "Required evaluation data missing, duplicate, invalid, or failed integrity checks."
    elif bool(seed42_res["T6_STOP_LT2"]) and bool(seed43_res["T6_STOP_LT2"]):
        rank = 2
        verdict = "G1_NO_GO_STOP"
        reason = (
            "Both seeds 42 and 43 had Train-6 robust gain <= +11/576 (< +2.0 pp); "
            "all safety flags still computed and recorded."
        )
    elif not bool(safety_intact):
        rank = 3
        verdict = "SAFETY_VETO_NO_GO"
        reason = f"Safety check veto triggered: failures={safety_failures}."
    elif bool(seed42_res["full_pass"]) and bool(seed43_res["full_pass"]):
        rank = 4
        verdict = "G1_GO"
        reason = "Safety intact and both seeds 42 and 43 achieved full G1 pass (C_T6 & C_621 & S_U4 & S_CF0)."
    elif (
        (bool(seed42_res["full_pass"]) and bool(seed43_res["T6_INTERMEDIATE_2_TO_5"]))
        or (bool(seed43_res["full_pass"]) and bool(seed42_res["T6_INTERMEDIATE_2_TO_5"]))
    ):
        rank = 5
        verdict = "AMBIGUOUS_INTERMEDIATE"
        reason = (
            "Safety intact, exactly one seed achieved full pass, and the other seed "
            "landed in Train-6 intermediate [12..28] / 576 ([+2.0, +5.0) pp)."
        )
    else:
        rank = 6
        verdict = "INCONCLUSIVE_STOP"
        reason = "Safety intact, neither G1_GO nor AMBIGUOUS_INTERMEDIATE nor dual-seed <+2pp stop satisfied."

    return {
        "verdict": verdict,
        "precedence_rank": rank,
        "reason": reason,
        "integrity_ok": integrity_ok,
        "integrity_errors": all_errors,
        "safety_checks": safety_checks,
        "safety_failures": safety_failures,
        "safety_intact": safety_intact,
        "seed44_eligible_if_separately_authorized": rank in (4, 5),
        "auto_start_seed44": False,
        "seeds": {
            "42": seed42_res,
            "43": seed43_res,
        },
    }


def adjudicate_g1_from_datasets(
    *,
    frozen_ds: dict[tuple[str, str, int], EvalDataset],
    p3b_ds: dict[tuple[str, str, int], EvalDataset],
    extra_integrity_ok: bool = True,
    extra_integrity_errors: list[str] | None = None,
) -> dict[str, Any]:
    """Run exact G1 adjudication directly from frozen & Phase 3B EvalDatasets."""
    seed_results: dict[int, dict[str, Any]] = {}
    for seed in TRAIN_SEEDS:
        b_arm = f"B{seed}-D"
        dp_arm = f"D'{seed}"
        seed_results[seed] = evaluate_g1_seed_from_datasets(
            seed=seed,
            d_robust={es: frozen_ds[(b_arm, "robust", es)] for es in EVAL_SEEDS_ROBUST},
            dp_robust={es: p3b_ds[(dp_arm, "robust", es)] for es in EVAL_SEEDS_ROBUST},
            d_cf0=frozen_ds[(b_arm, "clean_f0", 42)],
            dp_cf0=p3b_ds[(dp_arm, "clean_f0", 42)],
        )
    return adjudicate_g1_precedence(
        seed_results[42],
        seed_results[43],
        extra_integrity_ok=extra_integrity_ok,
        extra_integrity_errors=extra_integrity_errors,
    )


# ---------------------------------------------------------------------------
# Separate Stricter Non-Inferiority (NI) Evaluation (D' vs Frozen H1024)
# ---------------------------------------------------------------------------
def evaluate_ni(
    *,
    frozen_ds: dict[tuple[str, str, int], EvalDataset],
    p3b_ds: dict[tuple[str, str, int], EvalDataset],
    n_boot: int = 4000,
    boot_seed: int = 3001,
) -> dict[str, Any]:
    """Evaluate descriptive stricter NI of ``D'`` vs frozen ``B42/B43-H1024``."""
    ni_sets = [
        ("train_6_excl_831_846", TRAIN_6_EXCL_831_846, WORST_INF_TRAIN_6),
        ("train_8", TRAIN_8, WORST_INF_TRAIN_8),
    ]
    rows: list[dict[str, Any]] = []
    seed_pass: dict[int, bool] = {}

    for seed in TRAIN_SEEDS:
        h_arm = f"B{seed}-H1024"
        dp_arm = f"D'{seed}"
        h_rob = {es: frozen_ds[(h_arm, "robust", es)] for es in EVAL_SEEDS_ROBUST}
        dp_rob = {es: p3b_ds[(dp_arm, "robust", es)] for es in EVAL_SEEDS_ROBUST}
        if not all(ds.ok for ds in list(h_rob.values()) + list(dp_rob.values())):
            seed_pass[seed] = False
            continue

        h_rec = {es: ds.records for es, ds in h_rob.items()}
        dp_rec = {es: ds.records for es, ds in dp_rob.items()}
        all_sets_ok = True

        for s_idx, (set_name, macro_mids, worst_inf_mids) in enumerate(ni_sets):
            # Per-eval-seed rows + CIs (stratified by clip)
            per_es_clip_deltas: dict[int, dict[int, float]] = {}
            for es_idx, es in enumerate(EVAL_SEEDS_ROBUST):
                h_w, dp_w, n_tot, h_p1, dp_p1 = _equal_strata_counts(
                    {es: h_rec[es]}, {es: dp_rec[es]}, macro_mids
                )
                dp2_boot = bootstrap_stratified_delta(
                    {es: h_rec[es]}, {es: dp_rec[es]}, macro_mids, "success",
                    n_boot=n_boot, seed=boot_seed + 5000 + seed * 100 + s_idx * 10 + es_idx, scale=100.0,
                )
                dp1_boot = bootstrap_stratified_delta(
                    {es: h_rec[es]}, {es: dp_rec[es]}, macro_mids, "progress",
                    n_boot=n_boot, seed=boot_seed + 5500 + seed * 100 + s_idx * 10 + es_idx, scale=1.0,
                )
                sh_c = summarize_records(h_rec[es], macro_mids)["per_clip"]
                sdp_c = summarize_records(dp_rec[es], macro_mids)["per_clip"]
                cdiff = {m: sdp_c[m]["P2_pct"] - sh_c[m]["P2_pct"] for m in macro_mids}
                per_es_clip_deltas[es] = cdiff
                worst_m = min(worst_inf_mids, key=lambda m: cdiff[m])
                worst_pp = cdiff[worst_m]
                d_p2_pp = ((dp_w - h_w) / n_tot) * 100.0
                d_p1 = dp_p1 - h_p1
                pt_ok = (d_p2_pp >= NI_P2_MIN_PP) and (d_p1 >= NI_P1_MIN_DELTA) and (worst_pp >= NI_WORST_CLIP_MIN_PP)

                rows.append({
                    "train_seed": seed,
                    "arm_dp": dp_arm,
                    "arm_h": h_arm,
                    "eval_seed": f"es{es}",
                    "clip_set": set_name,
                    "epistemic_label": NI_EPISTEMIC_LABEL,
                    "h_wins": h_w,
                    "dp_wins": dp_w,
                    "total_eps": n_tot,
                    "h_P2_pct": (h_w / n_tot) * 100.0,
                    "dp_P2_pct": (dp_w / n_tot) * 100.0,
                    "delta_P2_pp": d_p2_pp,
                    "delta_P2_ci95_lo_pp": dp2_boot["ci95_lo"],
                    "delta_P2_ci95_hi_pp": dp2_boot["ci95_hi"],
                    "h_P1": h_p1,
                    "dp_P1": dp_p1,
                    "delta_P1": d_p1,
                    "delta_P1_ci95_lo": dp1_boot["ci95_lo"],
                    "delta_P1_ci95_hi": dp1_boot["ci95_hi"],
                    "worst_informative_clip": worst_m,
                    "worst_informative_clip_pp": worst_pp,
                    "worst_informative_set": ",".join(str(x) for x in worst_inf_mids),
                    "ni_point_pass": pt_ok,
                })

            # 3-eval-seed equal-weight mean + CIs (stratified by clip x eval_seed)
            h_w3, dp_w3, n_tot3, h_p1_3, dp_p1_3 = _equal_strata_counts(h_rec, dp_rec, macro_mids)
            dp2_boot3 = bootstrap_stratified_delta(
                h_rec, dp_rec, macro_mids, "success",
                n_boot=n_boot, seed=boot_seed + 6000 + seed * 100 + s_idx * 10, scale=100.0,
            )
            dp1_boot3 = bootstrap_stratified_delta(
                h_rec, dp_rec, macro_mids, "progress",
                n_boot=n_boot, seed=boot_seed + 6500 + seed * 100 + s_idx * 10, scale=1.0,
            )
            mean_cdiff = {
                m: float(np.mean([per_es_clip_deltas[es][m] for es in EVAL_SEEDS_ROBUST]))
                for m in macro_mids
            }
            worst_m3 = min(worst_inf_mids, key=lambda m: mean_cdiff[m])
            worst_pp3 = mean_cdiff[worst_m3]
            d_p2_pp3 = ((dp_w3 - h_w3) / n_tot3) * 100.0
            d_p1_3 = dp_p1_3 - h_p1_3
            pt_ok3 = (d_p2_pp3 >= NI_P2_MIN_PP) and (d_p1_3 >= NI_P1_MIN_DELTA) and (worst_pp3 >= NI_WORST_CLIP_MIN_PP)
            if not pt_ok3:
                all_sets_ok = False

            rows.append({
                "train_seed": seed,
                "arm_dp": dp_arm,
                "arm_h": h_arm,
                "eval_seed": "3seed_mean_es42_43_44",
                "clip_set": set_name,
                "epistemic_label": NI_EPISTEMIC_LABEL,
                "h_wins": h_w3,
                "dp_wins": dp_w3,
                "total_eps": n_tot3,
                "h_P2_pct": (h_w3 / n_tot3) * 100.0,
                "dp_P2_pct": (dp_w3 / n_tot3) * 100.0,
                "delta_P2_pp": d_p2_pp3,
                "delta_P2_ci95_lo_pp": dp2_boot3["ci95_lo"],
                "delta_P2_ci95_hi_pp": dp2_boot3["ci95_hi"],
                "h_P1": h_p1_3,
                "dp_P1": dp_p1_3,
                "delta_P1": d_p1_3,
                "delta_P1_ci95_lo": dp1_boot3["ci95_lo"],
                "delta_P1_ci95_hi": dp1_boot3["ci95_hi"],
                "worst_informative_clip": worst_m3,
                "worst_informative_clip_pp": worst_pp3,
                "worst_informative_set": ",".join(str(x) for x in worst_inf_mids),
                "ni_point_pass": pt_ok3,
            })

        seed_pass[seed] = all_sets_ok

    overall_ni_pass = len(seed_pass) == 2 and all(seed_pass.values())
    return {
        "epistemic_label": NI_EPISTEMIC_LABEL,
        "overall_ni_point_pass": overall_ni_pass,
        "seed_ni_point_pass": {str(k): v for k, v in seed_pass.items()},
        "thresholds": {
            "delta_P2_min_pp": NI_P2_MIN_PP,
            "delta_P1_min": NI_P1_MIN_DELTA,
            "worst_informative_clip_min_pp": NI_WORST_CLIP_MIN_PP,
            "floor_clips_excluded_from_worst_only": sorted(FLOOR_CLIPS),
            "worst_informative_sets": {
                "train_6_excl_831_846": WORST_INF_TRAIN_6,
                "train_8": WORST_INF_TRAIN_8,
            },
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Full Co-Reporting Tables (Macro, Per-Clip, Failure Modes, Clean, Midpoint)
# ---------------------------------------------------------------------------
def build_co_reporting_tables(
    *,
    frozen_ds: dict[tuple[str, str, int], EvalDataset],
    p3b_ds: dict[tuple[str, str, int], EvalDataset],
    n_boot: int = 4000,
    boot_seed: int = 3001,
) -> dict[str, Any]:
    """Generate strictly separated co-reporting tables with stratified 95% CIs."""
    all_ds = {**frozen_ds, **p3b_ds}
    clip_sets = [
        ("train_6_excl_831_846", TRAIN_6_EXCL_831_846, "primary_g1"),
        ("train_8", TRAIN_8, "co_reported_full_train"),
        ("train_6_excl_c621", TRAIN_6_EXCL_C621, "co_reported_excl_c621"),
        ("c621", [621], "primary_g1_c621"),
        ("unseen_4_held_out", UNSEEN_4_HELD_OUT, "safety_u4_only"),
    ]
    arms_order = ("B42-D", "D'42", "B42-H1024", "B43-D", "D'43", "B43-H1024")

    macro_rows: list[dict[str, Any]] = []
    pairwise_dp_vs_d_rows: list[dict[str, Any]] = []
    per_clip_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    midpoint_rows: list[dict[str, Any]] = []

    # 1. Macro summary rows across formal conditions (never mixing eval_2000!)
    for arm in arms_order:
        ts = 42 if "42" in arm else 43
        mod = "height" if arm.endswith("H1024") else ("depth_ir" if arm.startswith("D'") else "depth")
        for set_name, mids, role_note in clip_sets:
            # Per formal condition
            for cond, es in FINAL_CONDITIONS:
                ds = all_ds.get((arm, cond, es))
                if ds is None or not ds.ok:
                    continue
                sm = summarize_records(ds.records, mids)
                n_ep = max(sm["episodes"], 1)
                tr = sm["termination_reasons"]
                macro_rows.append({
                    "arm": arm,
                    "modality": mod,
                    "train_seed": ts,
                    "condition": cond,
                    "eval_seed": f"es{es}",
                    "clip_set": set_name,
                    "epistemic_role": role_note,
                    "clips": sm["clips"],
                    "episodes": sm["episodes"],
                    "P2_wins": sm["P2_wins"],
                    "P2_pct": sm["P2_pct"],
                    "strict_wins": sm["strict_wins"],
                    "strict_pct": sm["strict_pct"],
                    "survive_pct": sm["survive_pct"],
                    "P1_progress": sm["P1_progress"],
                    "median_fail_frame": sm["median_fail_frame"],
                    "ci_note": CLEAN_F0_CI_NOTE if cond == "clean_f0" else ROLLOUT_CI_NOTE,
                })
                failure_rows.append({
                    "arm": arm,
                    "condition": cond,
                    "eval_seed": f"es{es}",
                    "clip_set": set_name,
                    "episodes": sm["episodes"],
                    "P2_pct": sm["P2_pct"],
                    "strict_pct": sm["strict_pct"],
                    "survive_pct": sm["survive_pct"],
                    "P1_progress": sm["P1_progress"],
                    "median_fail_frame": sm["median_fail_frame"],
                    "frac_dataset_exhausted": tr.get("dataset_exhausted", 0) / n_ep,
                    "frac_foot_pos_too_far": sum(v for k, v in tr.items() if "foot_pos_too_far" in k) / n_ep,
                    "frac_base_pos_too_far": sum(v for k, v in tr.items() if "base_pos_too_far" in k) / n_ep,
                    "frac_base_xy_too_far": sum(v for k, v in tr.items() if "base_xy_too_far" in k) / n_ep,
                    "termination_reasons_json": json.dumps(tr, sort_keys=True),
                })

            # Robust 3-eval-seed mean row
            rob_dss = [all_ds.get((arm, "robust", es)) for es in EVAL_SEEDS_ROBUST]
            if all(d is not None and d.ok for d in rob_dss):
                sms = [summarize_records(d.records, mids) for d in rob_dss if d is not None]
                macro_rows.append({
                    "arm": arm,
                    "modality": mod,
                    "train_seed": ts,
                    "condition": "robust",
                    "eval_seed": "3seed_mean_es42_43_44",
                    "clip_set": set_name,
                    "epistemic_role": role_note,
                    "clips": sms[0]["clips"],
                    "episodes": sum(s["episodes"] for s in sms),
                    "P2_wins": sum(s["P2_wins"] for s in sms),
                    "P2_pct": float(np.mean([s["P2_pct"] for s in sms])),
                    "strict_wins": sum(s["strict_wins"] for s in sms),
                    "strict_pct": float(np.mean([s["strict_pct"] for s in sms])),
                    "survive_pct": float(np.mean([s["survive_pct"] for s in sms])),
                    "P1_progress": float(np.mean([s["P1_progress"] for s in sms])),
                    "median_fail_frame": None,
                    "ci_note": ROLLOUT_CI_NOTE,
                })

    # 2. Pairwise D' vs frozen D comparisons with stratified 95% CIs
    for seed in TRAIN_SEEDS:
        b_arm = f"B{seed}-D"
        dp_arm = f"D'{seed}"
        for s_idx, (set_name, mids, role_note) in enumerate(clip_sets):
            # Robust per eval seed + 3-eval-seed mean
            b_rob = {es: all_ds.get((b_arm, "robust", es)) for es in EVAL_SEEDS_ROBUST}
            dp_rob = {es: all_ds.get((dp_arm, "robust", es)) for es in EVAL_SEEDS_ROBUST}
            if all(d is not None and d.ok for d in list(b_rob.values()) + list(dp_rob.values())):
                b_rec = {es: d.records for es, d in b_rob.items() if d is not None}
                dp_rec = {es: d.records for es, d in dp_rob.items() if d is not None}
                for es_idx, es in enumerate(EVAL_SEEDS_ROBUST):
                    bw, dpw, n_tot, bp1, dpp1 = _equal_strata_counts({es: b_rec[es]}, {es: dp_rec[es]}, mids)
                    b_p2 = bootstrap_stratified_delta(
                        {es: b_rec[es]}, {es: dp_rec[es]}, mids, "success",
                        n_boot=n_boot, seed=boot_seed + 1000 + seed * 100 + s_idx * 10 + es_idx, scale=100.0,
                    )
                    b_st = bootstrap_stratified_delta(
                        {es: b_rec[es]}, {es: dp_rec[es]}, mids, "strict_success",
                        n_boot=n_boot, seed=boot_seed + 1300 + seed * 100 + s_idx * 10 + es_idx, scale=100.0,
                    )
                    b_p1 = bootstrap_stratified_delta(
                        {es: b_rec[es]}, {es: dp_rec[es]}, mids, "progress",
                        n_boot=n_boot, seed=boot_seed + 1600 + seed * 100 + s_idx * 10 + es_idx, scale=1.0,
                    )
                    pairwise_dp_vs_d_rows.append({
                        "train_seed": seed,
                        "condition": "robust",
                        "eval_seed": f"es{es}",
                        "clip_set": set_name,
                        "epistemic_role": role_note,
                        "strata_kind": b_p2["strata_kind"],
                        "ci_inferential_status": "rollout_variance_only_unpaired_arms",
                        "baseline_wins": bw,
                        "dp_wins": dpw,
                        "total_eps": n_tot,
                        "net_gain_wins": dpw - bw,
                        "delta_P2_pp": ((dpw - bw) / n_tot) * 100.0,
                        "delta_P2_ci95_lo_pp": b_p2["ci95_lo"],
                        "delta_P2_ci95_hi_pp": b_p2["ci95_hi"],
                        "delta_strict_pp": b_st["delta"],
                        "delta_strict_ci95_lo_pp": b_st["ci95_lo"],
                        "delta_strict_ci95_hi_pp": b_st["ci95_hi"],
                        "delta_P1": dpp1 - bp1,
                        "delta_P1_ci95_lo": b_p1["ci95_lo"],
                        "delta_P1_ci95_hi": b_p1["ci95_hi"],
                    })

                # 3-eval-seed mean
                bw3, dpw3, n_tot3, bp1_3, dpp1_3 = _equal_strata_counts(b_rec, dp_rec, mids)
                b_p2_3 = bootstrap_stratified_delta(
                    b_rec, dp_rec, mids, "success",
                    n_boot=n_boot, seed=boot_seed + 2000 + seed * 100 + s_idx * 10, scale=100.0,
                )
                b_st_3 = bootstrap_stratified_delta(
                    b_rec, dp_rec, mids, "strict_success",
                    n_boot=n_boot, seed=boot_seed + 2300 + seed * 100 + s_idx * 10, scale=100.0,
                )
                b_p1_3 = bootstrap_stratified_delta(
                    b_rec, dp_rec, mids, "progress",
                    n_boot=n_boot, seed=boot_seed + 2600 + seed * 100 + s_idx * 10, scale=1.0,
                )
                pairwise_dp_vs_d_rows.append({
                    "train_seed": seed,
                    "condition": "robust",
                    "eval_seed": "3seed_mean_es42_43_44",
                    "clip_set": set_name,
                    "epistemic_role": role_note,
                    "strata_kind": b_p2_3["strata_kind"],
                    "ci_inferential_status": "rollout_variance_only_unpaired_arms",
                    "baseline_wins": bw3,
                    "dp_wins": dpw3,
                    "total_eps": n_tot3,
                    "net_gain_wins": dpw3 - bw3,
                    "delta_P2_pp": ((dpw3 - bw3) / n_tot3) * 100.0,
                    "delta_P2_ci95_lo_pp": b_p2_3["ci95_lo"],
                    "delta_P2_ci95_hi_pp": b_p2_3["ci95_hi"],
                    "delta_strict_pp": b_st_3["delta"],
                    "delta_strict_ci95_lo_pp": b_st_3["ci95_lo"],
                    "delta_strict_ci95_hi_pp": b_st_3["ci95_hi"],
                    "delta_P1": dpp1_3 - bp1_3,
                    "delta_P1_ci95_lo": b_p1_3["ci95_lo"],
                    "delta_P1_ci95_hi": b_p1_3["ci95_hi"],
                })

            # physics_only_clean es42 and clean_f0 es42
            for cond_idx, cond in enumerate(("physics_only_clean", "clean_f0")):
                bd = all_ds.get((b_arm, cond, 42))
                dpd = all_ds.get((dp_arm, cond, 42))
                if bd is not None and dpd is not None and bd.ok and dpd.ok:
                    bw, dpw, n_tot, bp1, dpp1 = _equal_strata_counts({42: bd.records}, {42: dpd.records}, mids)
                    b_p2 = bootstrap_stratified_delta(
                        {42: bd.records}, {42: dpd.records}, mids, "success",
                        n_boot=n_boot, seed=boot_seed + 3000 + seed * 100 + s_idx * 10 + cond_idx, scale=100.0,
                    )
                    b_st = bootstrap_stratified_delta(
                        {42: bd.records}, {42: dpd.records}, mids, "strict_success",
                        n_boot=n_boot, seed=boot_seed + 3300 + seed * 100 + s_idx * 10 + cond_idx, scale=100.0,
                    )
                    b_p1 = bootstrap_stratified_delta(
                        {42: bd.records}, {42: dpd.records}, mids, "progress",
                        n_boot=n_boot, seed=boot_seed + 3600 + seed * 100 + s_idx * 10 + cond_idx, scale=1.0,
                    )
                    pairwise_dp_vs_d_rows.append({
                        "train_seed": seed,
                        "condition": cond,
                        "eval_seed": "es42",
                        "clip_set": set_name,
                        "epistemic_role": role_note,
                        "strata_kind": b_p2["strata_kind"],
                        "ci_inferential_status": (
                            "non_inferential_deterministic_clean_f0"
                            if cond == "clean_f0"
                            else "rollout_variance_only_unpaired_arms"
                        ),
                        "baseline_wins": bw,
                        "dp_wins": dpw,
                        "total_eps": n_tot,
                        "net_gain_wins": dpw - bw,
                        "delta_P2_pp": ((dpw - bw) / n_tot) * 100.0,
                        "delta_P2_ci95_lo_pp": b_p2["ci95_lo"],
                        "delta_P2_ci95_hi_pp": b_p2["ci95_hi"],
                        "delta_strict_pp": b_st["delta"],
                        "delta_strict_ci95_lo_pp": b_st["ci95_lo"],
                        "delta_strict_ci95_hi_pp": b_st["ci95_hi"],
                        "delta_P1": dpp1 - bp1,
                        "delta_P1_ci95_lo": b_p1["ci95_lo"],
                        "delta_P1_ci95_hi": b_p1["ci95_hi"],
                    })

    # 3. Per-clip 12-action co-reporting (robust 3-eval mean + physics_only_clean + clean_f0)
    for seed in TRAIN_SEEDS:
        b_arm, dp_arm, h_arm = f"B{seed}-D", f"D'{seed}", f"B{seed}-H1024"
        rob_ok = all(
            (all_ds.get((a, "robust", es)) is not None and all_ds[(a, "robust", es)].ok)
            for a in (b_arm, dp_arm, h_arm)
            for es in EVAL_SEEDS_ROBUST
        )
        if not rob_ok:
            continue
        for m in ALL_12:
            split = "train" if m in set(TRAIN_8) else "unseen"
            is_floor = int(m in FLOOR_CLIPS)
            def _mean3_clip(arm_name: str) -> dict[str, float]:
                sms = [summarize_records(all_ds[(arm_name, "robust", es)].records, [m])["per_clip"][m] for es in EVAL_SEEDS_ROBUST]
                return {
                    "P2_pct": float(np.mean([x["P2_pct"] for x in sms])),
                    "P2_wins": int(sum(x["P2_wins"] for x in sms)),
                    "strict_pct": float(np.mean([x["strict_pct"] for x in sms])),
                    "P1": float(np.mean([x["P1_progress"] for x in sms])),
                    "clip": sms[0]["clip"],
                }

            d3 = _mean3_clip(b_arm)
            dp3 = _mean3_clip(dp_arm)
            h3 = _mean3_clip(h_arm)
            row: dict[str, Any] = {
                "train_seed": seed,
                "motion_id": m,
                "clip": d3["clip"],
                "split": split,
                "is_floor_clip": is_floor,
                "D_rob3_P2_pp": d3["P2_pct"],
                "Dp_rob3_P2_pp": dp3["P2_pct"],
                "H_rob3_P2_pp": h3["P2_pct"],
                "Dp_minus_D_rob3_pp": dp3["P2_pct"] - d3["P2_pct"],
                "Dp_minus_H_rob3_pp": dp3["P2_pct"] - h3["P2_pct"],
                "D_rob3_strict_pp": d3["strict_pct"],
                "Dp_rob3_strict_pp": dp3["strict_pct"],
                "H_rob3_strict_pp": h3["strict_pct"],
                "D_rob3_P1": d3["P1"],
                "Dp_rob3_P1": dp3["P1"],
                "H_rob3_P1": h3["P1"],
            }
            for cond, pfx in (("physics_only_clean", "phys"), ("clean_f0", "cf0")):
                for a_lbl, a_name in (("D", b_arm), ("Dp", dp_arm), ("H", h_arm)):
                    ds = all_ds.get((a_name, cond, 42))
                    if ds is not None and ds.ok:
                        cm = summarize_records(ds.records, [m])["per_clip"][m]
                        row[f"{a_lbl}_{pfx}_P2_pp"] = cm["P2_pct"]
                    else:
                        row[f"{a_lbl}_{pfx}_P2_pp"] = None
            per_clip_rows.append(row)

    # 4. Separate midpoint eval_2000 logging-only table (NEVER mixed into G1/NI)
    for seed in TRAIN_SEEDS:
        for arm in (f"B{seed}-D", f"D'{seed}"):
            ds = all_ds.get((arm, "eval_2000_robust", 42))
            if ds is None or not ds.ok:
                continue
            for set_name, mids, _ in clip_sets:
                sm = summarize_records(ds.records, mids)
                midpoint_rows.append({
                    "arm": arm,
                    "train_seed": seed,
                    "checkpoint_iter": 2000,
                    "condition": "eval_2000_robust_logging_only",
                    "eval_seed": "es42",
                    "clip_set": set_name,
                    "clips": sm["clips"],
                    "episodes": sm["episodes"],
                    "P2_wins": sm["P2_wins"],
                    "P2_pct": sm["P2_pct"],
                    "strict_pct": sm["strict_pct"],
                    "P1_progress": sm["P1_progress"],
                })

    return {
        "macro_rows": macro_rows,
        "pairwise_dp_vs_d_rows": pairwise_dp_vs_d_rows,
        "per_clip_rows": per_clip_rows,
        "failure_rows": failure_rows,
        "midpoint_eval_2000_rows": midpoint_rows,
    }


# ---------------------------------------------------------------------------
# Training Curves & T1 Smoke Diagnostics Loaders
# ---------------------------------------------------------------------------
def _read_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        it = rec.get("iter")
        if it is None or int(it) <= 0:
            continue
        dm = rec.get("depth_metrics") or {}
        aux_v = rec.get("wm_aux_height", dm.get("wm/aux_height", rec.get("aux_height")))
        rows.append({
            "iter": int(it),
            "wm_loss": rec.get("wm_loss", dm.get("wm/loss")),
            "wm_recon": rec.get("wm_recon_l1", dm.get("wm/recon")),
            "wm_aux_height": aux_v,
            "wm_latent": rec.get("wm_latent_err_window", dm.get("wm/latent")),
        })
    # Deduplicate keeping last record per iter
    by_it = {r["iter"]: r for r in rows}
    return [by_it[k] for k in sorted(by_it.keys())]


def _is_completed_p3b_train_segment(meta_dir: Path, passive_dir: Path, seed: int) -> bool:
    """Return True only for completed formal Phase 3B training segments matching ``seed``."""
    parts_lower = [p.lower() for p in passive_dir.parts]
    if any(p == "smoke" or "smoke" in p or p.startswith("_failed_attempt_") for p in parts_lower):
        return False

    rm_path = meta_dir / "run_meta.json"
    rr_path = meta_dir / "run_record.json"
    if not rm_path.is_file() and not rr_path.is_file():
        return False

    expected_arm = CANONICAL_ARM_IDS[seed]
    if rm_path.is_file():
        try:
            rm = load_json(rm_path)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(rm, dict) or rm.get("status") != "completed":
            return False
        if "exitcode" in rm and (not _is_strict_int(rm["exitcode"]) or int(rm["exitcode"]) != 0):
            return False
        spec = rm.get("spec") if isinstance(rm.get("spec"), dict) else {}
        mode_val = spec.get("mode", rm.get("mode"))
        if mode_val is not None and str(mode_val) != "formal":
            return False
        arm_val = spec.get("arm", rm.get("arm"))
        seed_val = spec.get("seed", rm.get("seed"))
        if arm_val is None and seed_val is None:
            return False
        if arm_val is not None and str(arm_val) != expected_arm:
            return False
        if seed_val is not None and (not _is_strict_int(seed_val) or int(seed_val) != seed):
            return False
        lr = rm.get("ledger_record")
        if isinstance(lr, dict):
            if lr.get("status") != "completed" or lr.get("validation_ok") is not True:
                return False

    if rr_path.is_file():
        try:
            rr = load_json(rr_path)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(rr, dict):
            return False
        if rr.get("status") != "completed" or rr.get("validation_ok") is not True:
            return False
        if not _is_strict_int(rr.get("exitcode")) or int(rr["exitcode"]) != 0:
            return False
        if rr.get("mode") is not None and str(rr["mode"]) != "formal":
            return False
        if rr.get("arm") is not None and str(rr["arm"]) != expected_arm:
            return False
        if rr.get("seed") is not None and (not _is_strict_int(rr["seed"]) or int(rr["seed"]) != seed):
            return False

    sum_path = passive_dir / "summary.json"
    if sum_path.is_file():
        try:
            ps = load_json(sum_path)
        except Exception:  # noqa: BLE001
            return False
        if not isinstance(ps, dict):
            return False
        if ps.get("status") not in ("final", "completed"):
            return False
        if ps.get("error") is not None or ps.get("interrupt") is not None:
            return False

    return True


def _segment_sort_key(meta_dir: Path, jp: Path) -> tuple[int, float, str]:
    max_it = 0
    start_ep = 0.0
    for mf in ("run_meta.json", "run_record.json"):
        p = meta_dir / mf
        if p.is_file():
            try:
                doc = load_json(p)
                spec = doc.get("spec") if isinstance(doc.get("spec"), dict) else {}
                mi = spec.get("max_iters", doc.get("max_iters"))
                if _is_strict_int(mi):
                    max_it = max(max_it, int(mi))
                se = doc.get("start_epoch")
                if _is_finite_number(se):
                    start_ep = float(se)
            except Exception:  # noqa: BLE001
                pass
    return (max_it, start_ep, str(jp))


def load_training_curves(
    root: Path,
    lock_doc: dict[str, Any],
    *,
    p3b_train_root: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load training WM curves for frozen ``B42-D``/``B43-D`` and completed ``D'42``/``D'43`` segments."""
    curves: dict[str, list[dict[str, Any]]] = {}

    for arm, lock_key in (("B42-D", "b42d_formal_train_summary"), ("B43-D", "b43d_formal_train_summary")):
        pts: list[dict[str, Any]] = []
        segs = (lock_doc.get(lock_key) or {}).get("segments") or []
        for seg in segs:
            if seg.get("status", "completed") != "completed" or seg.get("validation_ok", True) is not True:
                continue
            if "exitcode" in seg and seg["exitcode"] != 0:
                continue
            pdir = seg.get("passive_dir")
            if pdir:
                p = Path(pdir)
                if not p.is_absolute():
                    p = root / p
                pts.extend(_read_metrics_jsonl(p / "metrics_history.jsonl"))
        by_it = {r["iter"]: r for r in pts}
        curves[arm] = [by_it[k] for k in sorted(by_it.keys())]

    t_root = p3b_train_root or (root / "artifacts/phase3b/T2_train")
    for seed in TRAIN_SEEDS:
        arm = f"D'{seed}"
        pts = []
        if t_root.is_dir():
            cand_segments: list[tuple[tuple[int, float, str], Path]] = []
            for jp in sorted(t_root.glob("**/metrics_history.jsonl")):
                passive_dir = jp.parent
                meta_dir = passive_dir.parent if passive_dir.name == "passive" else passive_dir
                if not _is_completed_p3b_train_segment(meta_dir, passive_dir, seed):
                    continue
                cand_segments.append((_segment_sort_key(meta_dir, jp), jp))
            cand_segments.sort(key=lambda item: item[0])
            for _, jp in cand_segments:
                pts.extend(_read_metrics_jsonl(jp))
        by_it = {r["iter"]: r for r in pts}
        curves[arm] = [by_it[k] for k in sorted(by_it.keys())]

    return curves


def _extract_finite_float(d: dict[str, Any], keys: tuple[str, ...], label: str, errs: list[str]) -> float | None:
    for k in keys:
        if k in d:
            val = d[k]
            if not _is_finite_number(val):
                errs.append(f"smoke diagnostics {label} ({k}) is non-finite/invalid: {val!r}")
                return None
            return float(val)
    errs.append(f"smoke diagnostics missing required field {label} (tried {keys})")
    return None


def _parse_horizon_err(raw: Any, errs: list[str]) -> list[float] | None:
    if isinstance(raw, (list, tuple)):
        if len(raw) != 8:
            errs.append(f"latent_rollout_horizon_err list length {len(raw)} != 8")
            return None
        out_l: list[float] = []
        for idx, v in enumerate(raw, start=1):
            if not _is_finite_number(v):
                errs.append(f"latent_rollout_horizon_err[k={idx}]={v!r} is non-finite")
                return None
            out_l.append(float(v))
        return out_l
    if isinstance(raw, dict):
        out_d: list[float] = []
        for idx in range(1, 9):
            key = f"k={idx}"
            if key not in raw:
                errs.append(f"latent_rollout_horizon_err missing horizon key {key!r}")
                return None
            v = raw[key]
            if not _is_finite_number(v):
                errs.append(f"latent_rollout_horizon_err[{key!r}]={v!r} is non-finite")
                return None
            out_d.append(float(v))
        return out_d
    errs.append(f"latent_rollout_horizon_err invalid type: {type(raw).__name__}")
    return None


def _parse_scan_mae(raw: Any, errs: list[str]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        errs.append("smoke diagnostics missing or invalid 'scan_mae' dict")
        return None

    flat_cnt = raw.get("flat_cell_count") if "flat_cell_count" in raw else raw.get("cells_flat")
    edge_cnt = raw.get("edge_cell_count") if "edge_cell_count" in raw else raw.get("cells_edge")
    if not _is_strict_int(flat_cnt) or int(flat_cnt) < 0:
        errs.append(f"scan_mae invalid flat_cell_count={flat_cnt!r}")
    if not _is_strict_int(edge_cnt) or int(edge_cnt) < 0:
        errs.append(f"scan_mae invalid edge_cell_count={edge_cnt!r}")

    flat_empty = raw.get("flat_empty")
    edge_empty = raw.get("edge_empty")
    if not isinstance(flat_empty, bool):
        errs.append(f"scan_mae missing/non-bool flat_empty={flat_empty!r}")
    elif _is_strict_int(flat_cnt) and flat_empty != (int(flat_cnt) == 0):
        errs.append(f"scan_mae flat_empty={flat_empty} inconsistent with flat_cell_count={flat_cnt}")
    if not isinstance(edge_empty, bool):
        errs.append(f"scan_mae missing/non-bool edge_empty={edge_empty!r}")
    elif _is_strict_int(edge_cnt) and edge_empty != (int(edge_cnt) == 0):
        errs.append(f"scan_mae edge_empty={edge_empty} inconsistent with edge_cell_count={edge_cnt}")

    if isinstance(flat_empty, bool) and isinstance(edge_empty, bool) and flat_empty and edge_empty:
        errs.append("scan_mae both flat_empty and edge_empty are True")

    def _parse_stratum(is_empty: Any, pred_keys: tuple[str, ...], const_keys: tuple[str, ...], name: str) -> tuple[float | None, float | None]:
        if is_empty is True:
            p_raw = next((raw[k] for k in pred_keys if k in raw), None)
            c_raw = next((raw[k] for k in const_keys if k in raw), None)
            if p_raw not in (None, "EMPTY"):
                errs.append(f"scan_mae {name}_empty=True requires None/'EMPTY', got pred={p_raw!r}")
            if c_raw not in (None, "EMPTY"):
                errs.append(f"scan_mae {name}_empty=True requires None/'EMPTY', got const0={c_raw!r}")
            return None, None
        p_val = _extract_finite_float(raw, pred_keys, f"scan_mae.pred_{name}_mae", errs)
        c_val = _extract_finite_float(raw, const_keys, f"scan_mae.const0_{name}_mae", errs)
        return p_val, c_val

    pred_flat, const0_flat = _parse_stratum(
        flat_empty,
        ("pred_flat_mae", "mae_pred_flat"),
        ("const0_flat_mae", "mae_zero_flat"),
        "flat",
    )
    pred_edge, const0_edge = _parse_stratum(
        edge_empty,
        ("pred_edge_mae", "mae_pred_edge"),
        ("const0_edge_mae", "mae_zero_edge"),
        "edge",
    )
    if errs:
        return None
    return {
        "flat_cell_count": int(flat_cnt),
        "edge_cell_count": int(edge_cnt),
        "flat_empty": bool(flat_empty),
        "edge_empty": bool(edge_empty),
        "flat_status": "EMPTY" if flat_empty else "NON_EMPTY",
        "edge_status": "EMPTY" if edge_empty else "NON_EMPTY",
        "pred_flat_mae": pred_flat,
        "const0_flat_mae": const0_flat,
        "pred_edge_mae": pred_edge,
        "const0_edge_mae": const0_edge,
    }


def load_t1_smoke_diagnostics(
    root: Path,
    *,
    p3b_smoke_root: Path | None = None,
    smoke_report_path: Path | None = None,
    require_available: bool = False,
) -> dict[str, Any]:
    """Load ONE selected successful T1 smoke report's ``checks['4_diagnostics']['data']`` strictly."""
    s_root = (p3b_smoke_root or (root / "artifacts/phase3b/T1_smoke")).resolve()
    base_err = lambda msg, srcs=None: {
        "available": False,
        "ok": False,
        "interpretation_only": True,
        "source_files": srcs or [],
        "errors": [msg] if isinstance(msg, str) else list(msg),
    }

    selected_path: Path | None = None
    if smoke_report_path is not None:
        cand = smoke_report_path.resolve()
        if not cand.is_file():
            return base_err(f"selected smoke report missing: {cand}")
        selected_path = cand
    else:
        if not s_root.is_dir():
            if require_available:
                return base_err(f"missing T1 smoke directory: {s_root}")
            return {"available": False, "ok": True, "interpretation_only": True, "source_files": [], "errors": []}
        reports = sorted(
            p for p in s_root.rglob("t1_smoke_report.json")
            if not any(part.startswith("_failed_attempt_") for part in p.parts)
        )
        if not reports:
            other_jsons = [
                p for p in s_root.rglob("*.json")
                if not any(part.startswith("_failed_attempt_") for part in p.parts)
            ]
            if require_available or other_jsons:
                return base_err(f"missing t1_smoke_report.json under {s_root}")
            return {"available": False, "ok": True, "interpretation_only": True, "source_files": [], "errors": []}
        if len(reports) > 1:
            return base_err(
                f"mixed/multiple t1_smoke_report.json attempts under {s_root}: {[str(p) for p in reports]}",
                [str(p) for p in reports],
            )
        selected_path = reports[0].resolve()

    try:
        doc = load_json(selected_path)
    except Exception as exc:  # noqa: BLE001
        return base_err(f"unreadable smoke report {selected_path}: {exc}", [str(selected_path)])
    if not isinstance(doc, dict):
        return base_err(f"smoke report {selected_path} is not a JSON object", [str(selected_path)])
    if doc.get("ok") is not True:
        return base_err(f"smoke report {selected_path} has ok={doc.get('ok')!r} != True", [str(selected_path)])

    checks = doc.get("checks")
    if not isinstance(checks, dict) or not isinstance(checks.get("4_diagnostics"), dict):
        return base_err(f"smoke report {selected_path} missing checks['4_diagnostics']", [str(selected_path)])
    chk4 = checks["4_diagnostics"]
    if chk4.get("ok") is not True:
        return base_err(f"smoke report {selected_path} checks['4_diagnostics'].ok={chk4.get('ok')!r} != True", [str(selected_path)])
    data = chk4.get("data")
    if not isinstance(data, dict):
        return base_err(f"smoke report {selected_path} missing checks['4_diagnostics']['data'] dict", [str(selected_path)])

    errs: list[str] = []
    grads_raw = data.get("grads")
    if not isinstance(grads_raw, dict):
        errs.append("smoke diagnostics missing 'grads' dict")
        grads_parsed = {}
    else:
        g_rec = _extract_finite_float(grads_raw, ("encoder_grad_norm_recon", "recon_depth_enc_grad_l2"), "grads.encoder_grad_norm_recon", errs)
        g_aux = _extract_finite_float(grads_raw, ("encoder_grad_norm_aux", "aux_depth_enc_grad_l2"), "grads.encoder_grad_norm_aux", errs)
        g_cos = _extract_finite_float(grads_raw, ("encoder_grad_cosine", "cosine_recon_vs_aux"), "grads.encoder_grad_cosine", errs)
        g_tot = _extract_finite_float(grads_raw, ("total_wm_pre_clip_grad_norm", "total_wm_preclip_grad_l2"), "grads.total_wm_pre_clip_grad_norm", errs)
        grads_parsed = {
            "encoder_grad_norm_recon": g_rec,
            "encoder_grad_norm_aux": g_aux,
            "encoder_grad_cosine": g_cos,
            "total_wm_pre_clip_grad_norm": g_tot,
        }

    losses_raw = data.get("losses")
    if not isinstance(losses_raw, dict):
        errs.append("smoke diagnostics missing 'losses' dict")
        losses_parsed = {}
    else:
        l_rec = _extract_finite_float(losses_raw, ("recon_l1",), "losses.recon_l1", errs)
        l_aux = _extract_finite_float(losses_raw, ("aux_height_loss", "aux_height"), "losses.aux_height_loss", errs)
        l_dyn = _extract_finite_float(losses_raw, ("wm_dynamics_loss", "loss"), "losses.wm_dynamics_loss", errs)
        l_lat = _extract_finite_float(losses_raw, ("latent_loss", "latent"), "losses.latent_loss", errs)
        losses_parsed = {
            "recon_l1": l_rec,
            "aux_height_loss": l_aux,
            "wm_dynamics_loss": l_dyn,
            "latent_loss": l_lat,
        }

    horizon_err = _parse_horizon_err(data.get("latent_rollout_horizon_err"), errs)

    z_disp_raw = data.get("z_dispersion")
    z_disp: float | None = None
    if isinstance(z_disp_raw, dict):
        z_disp = _extract_finite_float(z_disp_raw, ("z_dispersion", "z_tgt_std_mean", "value"), "z_dispersion", errs)
    elif _is_finite_number(z_disp_raw):
        z_disp = float(z_disp_raw)
    else:
        errs.append(f"smoke diagnostics invalid/missing z_dispersion={z_disp_raw!r}")

    scan_mae_parsed = _parse_scan_mae(data.get("scan_mae"), errs)

    if errs:
        return base_err(errs, [str(selected_path)])

    assert horizon_err is not None and z_disp is not None and scan_mae_parsed is not None
    return {
        "available": True,
        "ok": True,
        "interpretation_only": True,
        "source_files": [str(selected_path)],
        "errors": [],
        "grads": grads_parsed,
        "losses": losses_parsed,
        "latent_rollout_horizon_err": horizon_err,
        "latent_rollout_horizon_err_by_k": {f"k={i + 1}": horizon_err[i] for i in range(8)},
        "z_dispersion": z_disp,
        "scan_mae": scan_mae_parsed,
    }


# ---------------------------------------------------------------------------
# Publication-Grade 200 DPI Figures
# ---------------------------------------------------------------------------
def plot_fig1_training_curves(
    curves: dict[str, list[dict[str, Any]]],
    out_path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=dpi)
    specs = [
        (axes[0, 0], "wm_loss", "A. Total WM Loss (wm/loss)"),
        (axes[0, 1], "wm_recon", "B. Depth Reconstruction L1 (wm/recon)"),
        (axes[1, 0], "wm_aux_height", "C. 1-Step Height Aux Loss (wm/aux_height)"),
        (axes[1, 1], "wm_latent", "D. Latent Dynamics Loss (wm/latent)"),
    ]
    styles = [
        ("B42-D", "#94a3b8", "--", "B42-D (frozen)"),
        ("B43-D", "#64748b", ":", "B43-D (frozen)"),
        ("D'42", "#059669", "-", "D'42 (I-R)"),
        ("D'43", "#2563eb", "-", "D'43 (I-R)"),
    ]

    for ax, metric_key, title in specs:
        plotted = 0
        for arm, col, ls, lbl in styles:
            pts = curves.get(arm) or []
            xs = [p["iter"] for p in pts if p.get(metric_key) is not None]
            ys = [float(p[metric_key]) for p in pts if p.get(metric_key) is not None]
            if xs:
                ax.plot(xs, ys, color=col, ls=ls, lw=1.6, label=lbl, alpha=0.92)
                plotted += 1
        ax.axvline(500, color="#dc2626", ls="-.", lw=0.9, alpha=0.65, label="wm_only=500" if metric_key == "wm_loss" else None)
        ax.axvline(2000, color="#d97706", ls="-.", lw=0.9, alpha=0.65, label="resume=2000" if metric_key == "wm_loss" else None)
        if plotted == 0:
            ax.text(0.5, 0.5, f"No {metric_key} records found", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(metric_key)
        if plotted > 0:
            ax.legend(loc="upper right", framealpha=0.92)

    fig.suptitle("Phase 3B I-R Training Curves (D'42 / D'43 vs Frozen B42-D / B43-D, 0 -> 2000 -> 4000)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_g1_margins(
    g1: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=dpi)
    s42 = g1["seeds"]["42"]
    s43 = g1["seeds"]["43"]

    # Panel A: Primary G1 P2 gains (Train-6 & c621)
    ax = axes[0]
    x = np.arange(2)
    bw = 0.32
    if s42.get("train_6") and s43.get("train_6"):
        vals_42 = [s42["train_6"]["delta_pp"], s42["c621"]["delta_pp"]]
        vals_43 = [s43["train_6"]["delta_pp"], s43["c621"]["delta_pp"]]
        b1 = ax.bar(x - bw / 2, vals_42, width=bw * 0.92, color="#059669", label="Seed 42 (D'42 - B42-D)")
        b2 = ax.bar(x + bw / 2, vals_43, width=bw * 0.92, color="#2563eb", label="Seed 43 (D'43 - B43-D)")
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + (0.6 if h >= 0 else -0.8), f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.2)
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(min(ylo - 4.0, -6.0), max(yhi + 6.0, 20.0))
    else:
        ax.text(0.5, 0.5, "Primary robust data\nincomplete", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhline(5.0, color="#059669", ls="--", lw=1.0, label="T6 pass >= +5.0 pp")
    ax.axhline(2.0, color="#dc2626", ls=":", lw=1.1, label="T6 stop < +2.0 pp")
    ax.axhline(12.5, color="#d97706", ls="--", lw=1.0, label="c621 pass >= +12.5 pp")
    ax.set_xticks(x)
    ax.set_xticklabels(["Train-6\n(excl 831/846, /576)", "c621\n(/96)"])
    ax.set_ylabel("D' - D Robust ΔP2 (pp)")
    ax.set_title("A. G1 Primary Endpoints (3-Eval-Seed Mean)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.94)

    # Panel B: Safety S_U4 (Unseen-4 P1)
    ax = axes[1]
    if s42.get("unseen_4_u4") and s43.get("unseen_4_u4"):
        u4_vals = [s42["unseen_4_u4"]["delta_P1"], s43["unseen_4_u4"]["delta_P1"]]
        bars = ax.bar(x, u4_vals, width=0.45, color=["#059669", "#2563eb"])
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + (0.002 if h >= 0 else -0.003), f"{h:+.4f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.6)
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(min(ylo - 0.015, -0.045), max(yhi + 0.015, 0.035))
    else:
        ax.text(0.5, 0.5, "Unseen-4 U4 data\nincomplete", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhline(G1_U4_P1_MIN_DELTA, color="#dc2626", ls="--", lw=1.1, label="S_U4 min >= -0.030")
    ax.set_xticks(x)
    ax.set_xticklabels(["Seed 42", "Seed 43"])
    ax.set_ylabel("Unseen-4 Robust ΔP1")
    ax.set_title("B. Safety Guard S_U4 (Unseen-4 P1)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    # Panel C: Safety S_CF0 (clean_f0 es42 Train-6 P2) + Verdict box
    ax = axes[2]
    if s42.get("clean_f0_t6") and s43.get("clean_f0_t6"):
        cf_vals = [s42["clean_f0_t6"]["delta_pp"], s43["clean_f0_t6"]["delta_pp"]]
        bars = ax.bar(x, cf_vals, width=0.45, color=["#059669", "#2563eb"])
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + (0.6 if h >= 0 else -0.8), f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.6)
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(min(ylo - 3.0, -9.0), max(yhi + 4.5, 10.0))
    else:
        ax.text(0.5, 0.5, "clean_f0 data\nincomplete", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhline(-5.0, color="#dc2626", ls="--", lw=1.1, label="S_CF0 min >= -5.0 pp")
    ax.set_xticks(x)
    ax.set_xticklabels(["Seed 42", "Seed 43"])
    ax.set_ylabel("clean_f0 Train-6 ΔP2 (pp)")
    ax.set_title("C. Safety Guard S_CF0 & G1 Verdict", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    is_go = g1["verdict"] == "G1_GO"
    ax.text(
        0.04, 0.96,
        f"Verdict: {g1['verdict']} (Rank {g1['precedence_rank']})\n"
        f"Safety intact: {g1['safety_intact']}\n"
        f"s44 eligible: {g1['seed44_eligible_if_separately_authorized']}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.2,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#ecfdf5" if is_go else "#fef2f2",
            "edgecolor": "#059669" if is_go else "#dc2626",
        },
    )

    fig.suptitle("Phase 3B Gate G1 Adjudication: D' vs Frozen Same-Seed D (Unrounded Win Counts)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ni_comparison(
    ni: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.1), dpi=dpi)
    rmap = {(r["train_seed"], r["clip_set"], r["eval_seed"]): r for r in ni["rows"]}
    groups = [
        (42, "train_6_excl_831_846", "s42\nTrain-6"),
        (43, "train_6_excl_831_846", "s43\nTrain-6"),
        (42, "train_8", "s42\nTrain-8"),
        (43, "train_8", "s43\nTrain-8"),
    ]
    es_cfg = [
        ("es42", "es42", "#94a3b8"),
        ("es43", "es43", "#60a5fa"),
        ("es44", "es44", "#f59e0b"),
        ("3seed_mean_es42_43_44", "3-eval-seed mean", "#059669"),
    ]
    xg = np.arange(len(groups))
    bw = 0.20

    # Panel A: ΔP2 (D' - H1024) across eval seeds + 95% CI on 3-eval mean
    ax = axes[0]
    all_v = [-6.0, 0.0]
    for i, (ek, lbl, col) in enumerate(es_cfg):
        vals, lo_e, hi_e = [], [], []
        for ts, sn, _ in groups:
            r = rmap.get((ts, sn, ek))
            v = float(r["delta_P2_pp"]) if r else 0.0
            vals.append(v)
            all_v.append(v)
            if r and r.get("delta_P2_ci95_lo_pp") is not None:
                lo_e.append(max(0.0, v - float(r["delta_P2_ci95_lo_pp"])))
                hi_e.append(max(0.0, float(r["delta_P2_ci95_hi_pp"]) - v))
            else:
                lo_e.append(0.0)
                hi_e.append(0.0)
        pos = xg + (i - 1.5) * bw
        bars = ax.bar(pos, vals, width=bw * 0.92, yerr=[lo_e, hi_e], capsize=2.2, color=col, label=lbl, alpha=0.92, ecolor="#1e293b")
        if ek == "3seed_mean_es42_43_44":
            for rect, lo_i, hi_i in zip(bars, lo_e, hi_e):
                h = rect.get_height()
                anc = h + hi_i + 0.8 if h >= 0 else h - lo_i - 0.8
                ax.text(rect.get_x() + rect.get_width() / 2, anc, f"{h:+.1f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=6.8, fontweight="bold")
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhline(NI_P2_MIN_PP, color="#dc2626", ls="--", lw=1.1, label="NI -6.0 pp threshold")
    ax.set_ylim(min(all_v) - 10.0, max(all_v) + 10.0)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylabel("D' - H1024 ΔP2 (pp)")
    ax.set_title("A. Stricter NI ΔP2 Margin Across es42/43/44 (95% Rollout CIs)", fontweight="bold")
    ax.legend(ncol=2, fontsize=6.7, loc="lower left", framealpha=0.94)

    # Panel B: Worst informative clip ΔP2 (3-eval-seed mean) & ΔP1 annotation
    ax = axes[1]
    wcs = []
    p1s = []
    lbls_w = []
    for ts, sn, glbl in groups:
        r = rmap.get((ts, sn, "3seed_mean_es42_43_44"))
        if r:
            wcs.append(float(r["worst_informative_clip_pp"]))
            p1s.append(float(r["delta_P1"]))
            lbls_w.append(f"c{r['worst_informative_clip']}")
        else:
            wcs.append(0.0)
            p1s.append(0.0)
            lbls_w.append("-")
    bars = ax.bar(xg, wcs, width=0.45, color=["#059669" if v >= NI_WORST_CLIP_MIN_PP else "#dc2626" for v in wcs], alpha=0.90)
    for rect, clbl, dp1 in zip(bars, lbls_w, p1s):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + (1.0 if h >= 0 else -1.2), f"{h:+.1f} pp\n({clbl})\nΔP1={dp1:+.3f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=6.8)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhline(NI_WORST_CLIP_MIN_PP, color="#dc2626", ls="--", lw=1.1, label="Worst informative clip >= -25.0 pp")
    ax.set_ylim(min(wcs + [NI_WORST_CLIP_MIN_PP]) - 10.0, max(wcs + [5.0]) + 10.0)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylabel("Worst Informative Clip ΔP2 (pp)")
    ax.set_title(f"B. Worst Informative Clip (Floor {{45,829,852}} Excl.) | NI Pass={ni['overall_ni_point_pass']}", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

    fig.suptitle(
        "Phase 3B Descriptive NI Evaluation: D' vs Frozen H1024 (n_train_seeds=2 point-estimate check, NOT population NI)",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_per_clip_and_clean(
    tables: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.6), dpi=dpi, gridspec_kw={"width_ratios": [1.05, 1.05, 1.2]})
    pc_map = {(int(r["train_seed"]), int(r["motion_id"])): r for r in tables["per_clip_rows"]}

    # Panels A & B: 12-clip heatmaps for D'-D and D'-H1024 (cols: s42, s43, mean2)
    cols = [("s42", 42), ("s43", 43), ("mean2", None)]
    for ax, key_name, ttl in [
        (axes[0], "Dp_minus_D_rob3_pp", "A. Per-Clip D' - D (pp, Rob3)"),
        (axes[1], "Dp_minus_H_rob3_pp", "B. Per-Clip D' - H1024 (pp, Rob3)"),
    ]:
        mat = np.zeros((len(ALL_12), len(cols)), dtype=np.float64)
        for ri, mid in enumerate(ALL_12):
            v42 = float((pc_map.get((42, mid)) or {}).get(key_name, 0.0))
            v43 = float((pc_map.get((43, mid)) or {}).get(key_name, 0.0))
            mat[ri, 0] = v42
            mat[ri, 1] = v43
            mat[ri, 2] = 0.5 * (v42 + v43)
        vmax = max(20.0, float(np.max(np.abs(mat))))
        im = ax.imshow(mat, aspect="auto", cmap="RdBu", vmin=-vmax, vmax=vmax)
        for ri in range(len(ALL_12)):
            for ci in range(len(cols)):
                val = mat[ri, ci]
                txt_col = "white" if abs(val) > 0.62 * vmax else "#0f172a"
                ax.text(ci, ri, f"{val:+.1f}", ha="center", va="center", fontsize=6.9, color=txt_col)
        ax.axhline(7.5, color="#0f172a", lw=1.6)
        ax.set_yticks(np.arange(len(ALL_12)))
        ax.set_yticklabels([CLIP_LABELS_FALLBACK.get(m, str(m)) for m in ALL_12], fontsize=7.0)
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(["Seed 42", "Seed 43", "2-Seed Mean"])
        ax.set_title(ttl, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)

    # Panel C: Train-6 robust vs physics_only_clean vs clean_f0 across D, D', H1024 (2-seed mean)
    ax = axes[2]
    m_map = defaultdict(list)
    for r in tables["macro_rows"]:
        if r["clip_set"] == "train_6_excl_831_846" and (
            (r["condition"] == "robust" and r["eval_seed"] == "3seed_mean_es42_43_44")
            or (r["condition"] in ("physics_only_clean", "clean_f0") and r["eval_seed"] == "es42")
        ):
            m_map[(r["modality"], r["condition"])].append(r)

    conds = ["robust", "physics_only_clean", "clean_f0"]
    clbls = ["robust\n(3-eval)", "physics_only\nclean (es42)", "clean_f0\n(es42)"]
    xc = np.arange(len(conds))
    bw = 0.25
    mods = [
        ("depth", "B-D (frozen)", "#94a3b8", "#475569"),
        ("depth_ir", "D' (I-R)", "#059669", "#064e3b"),
        ("height", "H1024 (frozen)", "#2563eb", "#1e3a8a"),
    ]
    ymax = 0.0
    for mi, (mod, lbl, fc, ec) in enumerate(mods):
        p2s = [float(np.mean([x["P2_pct"] for x in m_map[(mod, c)]])) if m_map[(mod, c)] else 0.0 for c in conds]
        sts = [float(np.mean([x["strict_pct"] for x in m_map[(mod, c)]])) if m_map[(mod, c)] else 0.0 for c in conds]
        ymax = max(ymax, max(p2s))
        pos = xc + (mi - 1.0) * bw
        bars = ax.bar(pos, p2s, width=bw * 0.92, color=fc, edgecolor=ec, alpha=0.55, label=f"{lbl} P2")
        ax.bar(pos, sts, width=bw * 0.92, color=fc, edgecolor=ec, label=f"{lbl} strict")
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls)
    ax.set_ylabel("Train-6 Success / Strict (%)")
    ax.set_ylim(0, max(85.0, ymax + 14.0))
    ax.set_title("C. Train-6 Condition Breakdown (2-Seed Mean)", fontweight="bold")
    ax.legend(ncol=2, fontsize=6.3, loc="upper left", framealpha=0.94)

    fig.suptitle("Phase 3B Per-Clip 12-Action Comparison (*=floor; U=Unseen-4) & Clean Condition Breakdown", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_t1_smoke_diagnostics(
    smoke: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=dpi)
    avail = bool(smoke.get("available")) and bool(smoke.get("ok", True))

    # Panel A: Encoder gradient norms (recon vs aux vs preclip) & cosine + z_dispersion
    ax = axes[0]
    if avail:
        grads = smoke.get("grads")
        if not isinstance(grads, dict):
            plt.close(fig)
            raise ValueError("fig5: missing 'grads' dict in available smoke diagnostics")
        req_g = (
            "encoder_grad_norm_recon",
            "encoder_grad_norm_aux",
            "encoder_grad_cosine",
            "total_wm_pre_clip_grad_norm",
        )
        for gk in req_g:
            if not _is_finite_number(grads.get(gk)):
                plt.close(fig)
                raise ValueError(f"fig5: missing/non-finite grads[{gk!r}]={grads.get(gk)!r}")
        g_rec = float(grads["encoder_grad_norm_recon"])
        g_aux = float(grads["encoder_grad_norm_aux"])
        g_tot = float(grads["total_wm_pre_clip_grad_norm"])
        cos_v = float(grads["encoder_grad_cosine"])
        z_disp = smoke.get("z_dispersion")
        if not _is_finite_number(z_disp):
            plt.close(fig)
            raise ValueError(f"fig5: missing/non-finite z_dispersion={z_disp!r}")

        bars = ax.bar([0, 1, 2], [g_rec, g_aux, g_tot], width=0.52, color=["#64748b", "#059669", "#2563eb"])
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.02 * max(g_rec, g_aux, g_tot, 1.0), f"{h:.3f}", ha="center", va="bottom", fontsize=7.3)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["enc grad\n(recon)", "enc grad\n(aux)", "total WM\npre-clip"])
        ax.set_ylabel("L2 Gradient Norm")
        ax.set_ylim(0, max(g_rec, g_aux, g_tot, 0.5) * 1.25)
        ax.text(
            0.04, 0.94,
            f"grad cosine = {cos_v:+.4f}\nz_dispersion = {float(z_disp):.4f}",
            transform=ax.transAxes, va="top", fontsize=7.3,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
        )
    else:
        err_note = "; ".join(smoke.get("errors") or []) or "T1 smoke diagnostics\nnot available"
        ax.text(0.5, 0.5, f"UNAVAILABLE / REJECTED\n{err_note[:120]}", ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#b91c1c")
    ax.set_title("A. Encoder & WM Gradient Norms (Interp. Only)", fontweight="bold")

    # Panel B: Latent rollout error by horizon k=1..8
    ax = axes[1]
    if avail:
        errs_h: list[str] = []
        vals_h = _parse_horizon_err(smoke.get("latent_rollout_horizon_err"), errs_h)
        if errs_h or vals_h is None or len(vals_h) != 8:
            plt.close(fig)
            raise ValueError(f"fig5: invalid latent_rollout_horizon_err: {errs_h}")
        ks = np.arange(1, 9)
        ax.plot(ks, vals_h, "-o", color="#059669", lw=1.7, ms=4.5)
        for k, v in zip(ks, vals_h):
            ax.text(k, v + 0.03 * max(vals_h + [0.1]), f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(ks)
        ax.set_xlabel("Horizon k")
        ax.set_ylabel("Latent Rollout Error")
        ax.set_ylim(0, max(vals_h + [0.1]) * 1.25)
    else:
        ax.text(0.5, 0.5, "Latent rollout horizon\ndiagnostic unavailable", ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#b91c1c")
    ax.set_title("B. Latent Rollout Error (k=1..8)", fontweight="bold")

    # Panel C: Scan MAE flat vs edge cells vs constant 0.0 m predictor (preserving EMPTY strata!)
    ax = axes[2]
    if avail:
        sc = smoke.get("scan_mae")
        if not isinstance(sc, dict):
            plt.close(fig)
            raise ValueError("fig5: missing 'scan_mae' dict in available smoke diagnostics")
        flat_empty = sc.get("flat_empty")
        edge_empty = sc.get("edge_empty")
        if not isinstance(flat_empty, bool) or not isinstance(edge_empty, bool):
            plt.close(fig)
            raise ValueError("fig5: scan_mae missing bool flat_empty / edge_empty")

        slots = [
            ("Flat pred", sc.get("pred_flat_mae"), flat_empty, "#059669"),
            ("Flat const0", sc.get("const0_flat_mae"), flat_empty, "#94a3b8"),
            ("Edge pred", sc.get("pred_edge_mae"), edge_empty, "#d97706"),
            ("Edge const0", sc.get("const0_edge_mae"), edge_empty, "#cbd5e1"),
        ]
        plotted_vals: list[float] = []
        for idx_s, (lbl_s, raw_v, is_emp, col_s) in enumerate(slots):
            if is_emp:
                if raw_v not in (None, "EMPTY"):
                    plt.close(fig)
                    raise ValueError(f"fig5: empty stratum {lbl_s} has non-empty value {raw_v!r}")
                continue
            if not _is_finite_number(raw_v):
                plt.close(fig)
                raise ValueError(f"fig5: non-empty stratum {lbl_s} missing/non-finite MAE={raw_v!r}")
            fv = float(raw_v)
            plotted_vals.append(fv)
            rect = ax.bar([idx_s], [fv], width=0.62, color=col_s)[0]
            ax.text(rect.get_x() + rect.get_width() / 2, fv + 0.002, f"{fv:.4f}", ha="center", va="bottom", fontsize=7.1)

        ymax_c = max(plotted_vals + [0.05]) * 1.28
        ax.set_ylim(0, ymax_c)
        for idx_s, (lbl_s, _, is_emp, _) in enumerate(slots):
            if is_emp:
                ax.text(idx_s, ymax_c * 0.20, "EMPTY\n(0 cells)", ha="center", va="center", fontsize=6.8, color="#64748b",
                        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"})
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["Flat\npred", "Flat\nconst0", "Edge\npred", "Edge\nconst0"])
        ax.set_ylabel("Height Scan MAE (m)")
    else:
        ax.text(0.5, 0.5, "Flat vs edge scan MAE\nunavailable", ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#b91c1c")
    ax.set_title("C. Height Scan MAE vs Constant Predictor", fontweight="bold")

    fig.suptitle("Phase 3B T1 Smoke Mechanism & Gradient Diagnostics (Interpretation-Only, Non-Gating)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Artifact Manifest & Summary Report Builders
# ---------------------------------------------------------------------------
def build_artifact_manifest(out_dir: Path, *, integrity_ok: bool) -> dict[str, Any]:
    """Build non-self-hashing manifest covering all output files in ``out_dir``."""
    from PIL import Image

    entries: list[dict[str, Any]] = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == "phase3b_artifact_manifest.json":
            continue
        item: dict[str, Any] = {
            "name": p.name,
            "path": str(p),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if p.suffix == ".png":
            with Image.open(p) as im:
                item["width_px"], item["height_px"] = im.size
        elif p.suffix == ".csv":
            with p.open("r", encoding="utf-8") as f:
                item["csv_rows"] = max(0, sum(1 for _ in f) - 1)
        entries.append(item)
    return {
        "schema_version": "phase3b_artifact_manifest_v1",
        "generated_at": _now_iso(),
        "out_dir": str(out_dir),
        "integrity_all_ok": bool(integrity_ok),
        "non_self_hashing": True,
        "artifacts": entries,
    }


def build_markdown_report(summary: dict[str, Any]) -> str:
    g1 = summary["g1_adjudication"]
    ni = summary["ni_evaluation"]
    lines = [
        "# Phase 3B T4 Statistical Adjudication & Analysis Report",
        "",
        f"- **Generated at**: `{summary['generated_at']}` | **Mode**: `{summary['mode']}`",
        f"- **Bootstrap**: `n_boot={summary['n_boot']}`, `boot_seed={summary['boot_seed']}`",
        f"- **CI & Epistemic Scope**: {ROLLOUT_CI_NOTE}",
        f"- **clean_f0 Note**: {CLEAN_F0_CI_NOTE}",
        "",
        "## 1. Gate G1 Adjudication (`D' vs Frozen D`, Unrounded Win Counts)",
        f"- **Verdict**: **`{g1['verdict']}`** (Precedence Rank `{g1['precedence_rank']}`)",
        f"- **Reason**: {g1['reason']}",
        f"- **Integrity OK**: `{g1['integrity_ok']}` | **Safety Intact**: `{g1['safety_intact']}` | "
        f"**`seed44_eligible_if_separately_authorized`**: `{g1['seed44_eligible_if_separately_authorized']}`",
        "",
        "| Seed | Train-6 (`D' / D` wins, Δpp) | `c621` (`D' / D` wins, Δpp) | `S_U4` (`Unseen-4` ΔP1) | `S_CF0` (`clean_f0` Train-6 Δpp) | Full Pass? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for s in ("42", "43"):
        sr = g1["seeds"][s]
        t6 = sr.get("train_6")
        c6 = sr.get("c621")
        u4 = sr.get("unseen_4_u4")
        cf = sr.get("clean_f0_t6")
        t6_s = f"{t6['dp_wins']}/{t6['total']} vs {t6['baseline_wins']}/{t6['total']} ({t6['delta_pp']:+.2f} pp)" if t6 else "MISSING"
        c6_s = f"{c6['dp_wins']}/{c6['total']} vs {c6['baseline_wins']}/{c6['total']} ({c6['delta_pp']:+.2f} pp)" if c6 else "MISSING"
        u4_s = f"{u4['delta_P1']:+.4f} (`{sr['S_U4']}`)" if u4 else "MISSING"
        cf_s = f"{cf['delta_pp']:+.2f} pp (`{sr['S_CF0']}`)" if cf else "MISSING"
        lines.append(f"| `{s}` | {t6_s} | {c6_s} | {u4_s} | {cf_s} | `{sr['full_pass']}` |")

    lines.extend([
        "",
        "## 2. Separate Stricter Non-Inferiority (`D' vs Frozen H1024`, Descriptive Only)",
        f"- **Epistemic Label**: `{ni['epistemic_label']}`",
        f"- **Overall NI Point-Estimate Pass**: `{ni['overall_ni_point_pass']}` (`{ni['seed_ni_point_pass']}`)",
        "",
        "| Seed | Clip Set | 3-Eval Mean ΔP2 (pp) [95% CI] | 3-Eval Mean ΔP1 | Worst Inf. Clip (pp) | NI Point Pass? |",
        "|---|---|---:|---:|---:|:---:|",
    ])
    for r in ni["rows"]:
        if r["eval_seed"] != "3seed_mean_es42_43_44":
            continue
        lines.append(
            f"| `{r['train_seed']}` | `{r['clip_set']}` | "
            f"`{r['delta_P2_pp']:+.2f}` [`{r['delta_P2_ci95_lo_pp']:+.2f}`, `{r['delta_P2_ci95_hi_pp']:+.2f}`] | "
            f"`{r['delta_P1']:+.4f}` | `{r['worst_informative_clip_pp']:+.2f}` (`c{r['worst_informative_clip']}`) | `{r['ni_point_pass']}` |"
        )
    lines.extend(["", "## 3. Generated Figures"])
    for fp in summary.get("generated_figures", []):
        lines.append(f"- `{Path(fp).name}`")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pipeline Runners (full & selftest)
# ---------------------------------------------------------------------------
def run_analysis_pipeline(
    *,
    root: Path,
    out_dir: Path,
    mode: str,
    n_boot: int,
    boot_seed: int,
    dpi: int,
    verify_frozen_hashes: bool = True,
    p3b_eval_root: Path | None = None,
    p3b_train_root: Path | None = None,
    p3b_smoke_root: Path | None = None,
    frozen_checkpoints_path: Path | None = None,
    smoke_report_path: Path | None = None,
    require_smoke_diagnostics: bool = True,
    require_run_meta: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_doc = load_json(root / "artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.json")

    frozen_ds = load_frozen_comparators(root, lock_doc, verify_hashes=verify_frozen_hashes)
    p3b_ds = discover_phase3b_evals(
        root,
        p3b_eval_root=p3b_eval_root,
        require_run_meta=require_run_meta,
        frozen_checkpoints_path=frozen_checkpoints_path,
    )

    extra_errors: list[str] = []
    for k, ds in sorted(frozen_ds.items()):
        if not ds.ok:
            extra_errors.extend(f"frozen {k}: {e}" for e in (ds.errors or []))
    for k, ds in sorted(p3b_ds.items()):
        if not ds.ok:
            extra_errors.extend(f"p3b {k}: {e}" for e in (ds.errors or []))

    # Budget ledger presence/sanity check (non-blocking in selftest if absent, strict in full if present)
    ledger_path = root / "artifacts/phase3b/budget_ledger.json"
    ledger_info: dict[str, Any] = {"present": ledger_path.is_file(), "ok": True, "errors": []}
    if ledger_path.is_file():
        led = load_json(ledger_path)
        if led.get("active_run") is not None:
            ledger_info["ok"] = False
            ledger_info["errors"].append(f"budget_ledger.active_run={led.get('active_run')!r} != None")
            extra_errors.extend(ledger_info["errors"])

    curves = load_training_curves(root, lock_doc, p3b_train_root=p3b_train_root)
    smoke = load_t1_smoke_diagnostics(
        root,
        p3b_smoke_root=p3b_smoke_root,
        smoke_report_path=smoke_report_path,
        require_available=require_smoke_diagnostics,
    )
    if not smoke.get("ok", True):
        extra_errors.extend(f"t1_smoke: {e}" for e in (smoke.get("errors") or []))

    g1 = adjudicate_g1_from_datasets(
        frozen_ds=frozen_ds,
        p3b_ds=p3b_ds,
        extra_integrity_ok=(len(extra_errors) == 0),
        extra_integrity_errors=extra_errors,
    )
    ni = evaluate_ni(frozen_ds=frozen_ds, p3b_ds=p3b_ds, n_boot=n_boot, boot_seed=boot_seed)
    tables = build_co_reporting_tables(frozen_ds=frozen_ds, p3b_ds=p3b_ds, n_boot=n_boot, boot_seed=boot_seed)

    write_csv_strict(out_dir / "phase3b_macro_table.csv", tables["macro_rows"])
    write_csv_strict(out_dir / "phase3b_dp_vs_d_table.csv", tables["pairwise_dp_vs_d_rows"])
    write_csv_strict(out_dir / "phase3b_ni_vs_h1024_table.csv", ni["rows"])
    write_csv_strict(out_dir / "phase3b_per_clip_table.csv", tables["per_clip_rows"])
    write_csv_strict(out_dir / "phase3b_failure_modes_table.csv", tables["failure_rows"])
    write_csv_strict(out_dir / "phase3b_midpoint_eval_2000_logging_only.csv", tables["midpoint_eval_2000_rows"])

    fig_paths = [
        out_dir / "fig1_training_curves_wm_aux.png",
        out_dir / "fig2_g1_primary_and_safety_margins.png",
        out_dir / "fig3_ni_comparison_es42_43_44.png",
        out_dir / "fig4_per_clip_heatmap_and_clean_breakdown.png",
        out_dir / "fig5_t1_smoke_mechanism_and_grads.png",
    ]
    plot_fig1_training_curves(curves, fig_paths[0], dpi)
    plot_fig2_g1_margins(g1, fig_paths[1], dpi)
    plot_fig3_ni_comparison(ni, fig_paths[2], dpi)
    plot_fig4_per_clip_and_clean(tables, fig_paths[3], dpi)
    plot_fig5_t1_smoke_diagnostics(smoke, fig_paths[4], dpi)

    summary = {
        "schema_version": "phase3b_analysis_summary_v1",
        "generated_at": _now_iso(),
        "mode": mode,
        "n_boot": int(n_boot),
        "boot_seed": int(boot_seed),
        "ci_assumptions": {
            "rollout_variance_only": ROLLOUT_CI_NOTE,
            "clean_f0_note": CLEAN_F0_CI_NOTE,
            "ni_epistemic_label": NI_EPISTEMIC_LABEL,
        },
        "integrity_summary": {
            "integrity_ok": g1["integrity_ok"],
            "frozen_csv_count": len(frozen_ds),
            "frozen_csv_ok_count": sum(1 for d in frozen_ds.values() if d.ok),
            "p3b_eval_count": len(p3b_ds),
            "p3b_eval_ok_count": sum(1 for d in p3b_ds.values() if d.ok),
            "budget_ledger": ledger_info,
            "errors": g1["integrity_errors"],
        },
        "g1_adjudication": g1,
        "ni_evaluation": ni,
        "t1_smoke_diagnostics": smoke,
        "generated_figures": [str(p) for p in fig_paths],
    }
    write_json_strict(out_dir / "analysis_summary_p3b.json", summary)
    (out_dir / "phase3b_analysis_summary.md").write_text(build_markdown_report(summary), encoding="utf-8")

    manifest = build_artifact_manifest(out_dir, integrity_ok=bool(g1["integrity_ok"]))
    write_json_strict(out_dir / "phase3b_artifact_manifest.json", manifest)
    return summary


# ---------------------------------------------------------------------------
# Synthetic Self-Test Fixtures
# ---------------------------------------------------------------------------
def write_synthetic_eval_dir(
    eval_dir: Path,
    *,
    arm_id: str,
    eval_variant: str,
    eval_seed: int,
    checkpoint_iter: int,
    wins_by_clip: dict[int, int],
    progress_by_clip: dict[int, float] | None = None,
    n_eps_per_clip: int = 32,
    ckpt_sha: str | None = None,
    sidecar_sha: str | None = None,
    train_seed: int | None = None,
    use_metadata_cache: bool = False,
    observed_seed: dict[str, Any] | None = None,
    aux_height_weight: float = 1.0,
    height_head_restored: bool = True,
    opt_wm_adam_count: int = OPT_WM_ADAM_COUNT_EXPECTED,
    height_head_forward_calls: int = 0,
    opt_wm_restored: bool | None = None,
    aux_merge_verified: bool | None = None,
    xi_restored_from_sidecar: bool | None = None,
    xi_restore_required: bool | None = None,
) -> Path:
    """Write a deterministic valid ``per_episode.csv`` + ``run_meta.json`` + validation JSON."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_set = set(TRAIN_8)
    rows: list[dict[str, Any]] = []
    for m in ALL_12:
        w = int(wins_by_clip.get(m, 0))
        if not (0 <= w <= n_eps_per_clip):
            raise ValueError(f"wins={w} out of [0, {n_eps_per_clip}] for clip {m}")
        p1_target = float(progress_by_clip[m]) if (progress_by_clip and m in progress_by_clip) else None
        for ep in range(n_eps_per_clip):
            succ = 1 if ep < w else 0
            if p1_target is not None:
                prog = p1_target
            else:
                prog = 1.0 if succ else 0.35
            rows.append({
                "motion_id": m,
                "clip": f"clip_{m}",
                "split": "train" if m in train_set else "unseen",
                "episode": ep,
                "frames_survived": 200 if succ else 48,
                "num_frames_runtime": 200,
                "progress": prog,
                "survive": succ,
                "success": succ,
                "strict_success": succ,
                "label_agreement": 0.95,
                "max_xy": 0.20 if succ else 0.50,
                "termination_reason": "dataset_exhausted" if succ else "foot_pos_too_far",
                "unfinished": 0,
            })

    if train_seed is None:
        train_seed = 42 if "42" in arm_id else (43 if "43" in arm_id else 42)
    m_sha = ckpt_sha if ckpt_sha is not None else f"sha_ckpt_{arm_id}_{checkpoint_iter}"
    s_sha = sidecar_sha if sidecar_sha is not None else f"sha_sidecar_{arm_id}_{checkpoint_iter}"
    obs_dict = dict(observed_seed) if observed_seed is not None else {k: int(eval_seed) for k in OBSERVED_SEED_STAGES}

    opt_wm_rest_val = (int(opt_wm_adam_count) == OPT_WM_ADAM_COUNT_EXPECTED) if opt_wm_restored is None else opt_wm_restored
    aux_merge_val = (float(aux_height_weight) == 1.0) if aux_merge_verified is None else aux_merge_verified
    xi_req_val = (eval_variant in XI_RESTORE_REQUIRED_VARIANTS) if xi_restore_required is None else xi_restore_required
    xi_rest_val = True if (xi_restored_from_sidecar is None and eval_variant in XI_RESTORE_REQUIRED_VARIANTS) else xi_restored_from_sidecar

    csv_path = eval_dir / "per_episode.csv"
    write_csv_strict(csv_path, rows)
    write_json_strict(eval_dir / "output_validation.json", {"ok": True, "unfinished_total": 0})
    write_json_strict(eval_dir / "run_meta.json", {
        "arm": arm_id,
        "arm_id": arm_id,
        "train_seed": int(train_seed),
        "checkpoint_iter": int(checkpoint_iter),
        "eval_variant": eval_variant,
        "eval_seed": int(eval_seed),
        "use_metadata_cache": bool(use_metadata_cache),
        "checkpoint": f"model_{checkpoint_iter}.pt",
        "model_sha256": m_sha,
        "checkpoint_sha256": m_sha,
        "sidecar_sha256": s_sha,
        "acp_state_sha256": s_sha,
        "observed_seed": obs_dict,
        "aux_height_weight": float(aux_height_weight),
        "height_head_restored": bool(height_head_restored),
        "opt_wm_restored": opt_wm_rest_val,
        "opt_wm_adam_count": int(opt_wm_adam_count),
        "height_head_forward_calls": int(height_head_forward_calls),
        "xi_restored_from_sidecar": xi_rest_val,
        "aux_verification": {
            "aux_height_weight_after_merge": float(aux_height_weight),
            "aux_merge_verified": aux_merge_val,
            "height_head_restored": bool(height_head_restored),
            "height_head_params": AUX_HEAD_PARAM_COUNT,
            "opt_wm_restored": opt_wm_rest_val,
            "opt_wm_adam_state_entries": int(opt_wm_adam_count),
            "actor_in_features": 469,
            "height_head_calls": int(height_head_forward_calls),
            "xi_restore_required": xi_req_val,
            "xi_restored_from_sidecar": xi_rest_val,
        },
        "status": "completed",
    })
    return csv_path


def write_synthetic_frozen_checkpoints_lock(lock_path: Path) -> dict[str, Any]:
    """Write a valid ``frozen_checkpoints_p3b.json`` matching ``write_synthetic_eval_dir`` defaults."""
    lock = {
        "schema_version": "phase3b_frozen_checkpoints_v1",
        "arms": {},
    }
    for seed in TRAIN_SEEDS:
        arm_id = CANONICAL_ARM_IDS[seed]
        ckpts = {}
        for it in (2000, 4000):
            ckpts[f"model_{it}.pt"] = {
                "model_path": f"experiments/phase3b/{arm_id}/model_{it}.pt",
                "sidecar_path": f"experiments/phase3b/{arm_id}/acp_state_{it}.pt",
                "model_sha256": f"sha_ckpt_{arm_id}_{it}",
                "sidecar_sha256": f"sha_sidecar_{arm_id}_{it}",
            }
        lock["arms"][arm_id] = {
            "train_seed": seed,
            "aux_height_weight": 1.0,
            "checkpoints": ckpts,
        }
    write_json_strict(lock_path, lock)
    return lock


def build_synthetic_phase3b_workspace(mock_root: Path, *, real_root: Path = ROOT) -> Path:
    """Populate a self-contained synthetic Phase 3B workspace paired with real frozen locks."""
    lock_src = real_root / "artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.json"
    lock_doc = load_json(lock_src)
    (mock_root / "artifacts/phase3b/T0_protocol").mkdir(parents=True, exist_ok=True)

    # Reusing real frozen comparator CSVs directly ensures exact SHA-256 verification against real disk files!
    for _, spec in lock_doc["comparator_baseline_csvs"].items():
        src_csv = real_root / spec["csv_path"]
        dst_csv = mock_root / spec["csv_path"]
        dst_csv.parent.mkdir(parents=True, exist_ok=True)
        dst_csv.write_bytes(src_csv.read_bytes())

    # Copy passive logs for B42-D / B43-D if present
    for lock_key in ("b42d_formal_train_summary", "b43d_formal_train_summary"):
        segs = (lock_doc.get(lock_key) or {}).get("segments") or []
        for seg in segs:
            pdir = seg.get("passive_dir")
            if pdir and Path(pdir, "metrics_history.jsonl").is_file():
                rel = Path(pdir).relative_to(real_root)
                dst_p = mock_root / rel
                dst_p.mkdir(parents=True, exist_ok=True)
                (dst_p / "metrics_history.jsonl").write_bytes(Path(pdir, "metrics_history.jsonl").read_bytes())
                seg["passive_dir"] = str(dst_p)

    write_json_strict(mock_root / "artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.json", lock_doc)
    write_synthetic_frozen_checkpoints_lock(mock_root / DEFAULT_FROZEN_CHECKPOINTS_REL)

    # Synthetic D'42 & D'43 evals passing G1 cleanly (T6 >= +30 wins, c621 >= +15 wins, clean_f0 safe, U4 safe)
    eval_root = mock_root / "artifacts/phase3b/T3_eval"
    dp42_wins_rob = {636: 26, 310: 18, 621: 27, 812: 6, 45: 1, 831: 1, 846: 3, 62: 18, 746: 3, 674: 1, 829: 0, 852: 0}
    dp43_wins_rob = {636: 24, 310: 16, 621: 26, 812: 5, 45: 1, 831: 0, 846: 2, 62: 16, 746: 2, 674: 2, 829: 0, 852: 0}
    dp_u4_p1 = {746: 0.55, 674: 0.45, 829: 0.35, 852: 0.30}

    for seed, w_rob in ((42, dp42_wins_rob), (43, dp43_wins_rob)):
        for es in EVAL_SEEDS_ROBUST:
            write_synthetic_eval_dir(
                eval_root / f"arm_dp{seed}_d_robust_es{es}",
                arm_id=f"arm_dp{seed}_d",
                eval_variant="robust",
                eval_seed=es,
                checkpoint_iter=4000,
                wins_by_clip=w_rob,
                progress_by_clip=dp_u4_p1,
            )
        write_synthetic_eval_dir(
            eval_root / f"arm_dp{seed}_d_physics_only_clean_es42",
            arm_id=f"arm_dp{seed}_d",
            eval_variant="physics_only_clean",
            eval_seed=42,
            checkpoint_iter=4000,
            wins_by_clip={m: min(32, v + 5) for m, v in w_rob.items()},
        )
        write_synthetic_eval_dir(
            eval_root / f"arm_dp{seed}_d_clean_f0_es42",
            arm_id=f"arm_dp{seed}_d",
            eval_variant="clean_f0",
            eval_seed=42,
            checkpoint_iter=4000,
            wins_by_clip={636: 30, 310: 26, 621: 32, 812: 12, 45: 2, 831: 0, 846: 2, 62: 24, 746: 4, 674: 4, 829: 0, 852: 0},
        )
        write_synthetic_eval_dir(
            eval_root / f"arm_dp{seed}_d_eval_2000_robust_es42",
            arm_id=f"arm_dp{seed}_d",
            eval_variant="robust",
            eval_seed=42,
            checkpoint_iter=2000,
            wins_by_clip={m: (1 if m in (636, 621) else 0) for m in ALL_12},
            n_eps_per_clip=8,
        )

    # Synthetic D'42/D'43 completed formal training curves under T2_train/run_meta/.../passive/
    for seed in TRAIN_SEEDS:
        arm_id = CANONICAL_ARM_IDS[seed]
        meta_dir = mock_root / f"artifacts/phase3b/T2_train/run_meta/{arm_id}_train_0_to_4000_selftest"
        pdir = meta_dir / "passive"
        pdir.mkdir(parents=True, exist_ok=True)
        write_json_strict(meta_dir / "run_meta.json", {
            "schema_version": "phase3b_train_run_meta_v1",
            "status": "completed",
            "exitcode": 0,
            "start_epoch": 100.0,
            "spec": {"arm": arm_id, "mode": "formal", "seed": seed, "max_iters": 4000},
            "ledger_record": {"arm": arm_id, "mode": "formal", "status": "completed", "validation_ok": True},
        })
        write_json_strict(pdir / "summary.json", {"status": "final", "error": None})
        lines = []
        for it in range(50, 4001, 50):
            decay = math.exp(-it / 1200.0)
            lines.append(json.dumps({
                "iter": it,
                "wm_loss": 0.05 + 0.12 * decay,
                "wm_recon_l1": 0.03 + 0.05 * decay,
                "wm_latent_err_window": 0.012 + 0.02 * decay,
                "depth_metrics": {
                    "wm/recon": 0.03 + 0.05 * decay,
                    "wm/aux_height": 0.04 + 0.14 * decay,
                    "wm/latent": 0.012 + 0.02 * decay,
                },
            }))
        (pdir / "metrics_history.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Synthetic producer-shaped T1 smoke report
    write_json_strict(mock_root / "artifacts/phase3b/T1_smoke/run_selftest/t1_smoke_report.json", {
        "schema_version": "phase3b_t1_smoke_report_v1",
        "ok": True,
        "checks": {
            "4_diagnostics": {
                "ok": True,
                "data": {
                    "grads": {
                        "encoder_grad_norm_recon": 0.42,
                        "encoder_grad_norm_aux": 0.31,
                        "encoder_grad_cosine": 0.18,
                        "total_wm_pre_clip_grad_norm": 0.88,
                    },
                    "losses": {
                        "recon_l1": 0.052,
                        "aux_height_loss": 0.084,
                        "wm_dynamics_loss": 0.115,
                        "latent_loss": 0.021,
                    },
                    "latent_rollout_horizon_err": {
                        f"k={i}": 0.005 + 0.006 * i for i in range(1, 9)
                    },
                    "z_dispersion": 0.29,
                    "scan_mae": {
                        "flat_cell_count": 48,
                        "edge_cell_count": 15,
                        "flat_empty": False,
                        "edge_empty": False,
                        "pred_flat_mae": 0.019,
                        "pred_edge_mae": 0.064,
                        "const0_flat_mae": 0.041,
                        "const0_edge_mae": 0.112,
                    },
                },
            },
        },
    })

    write_json_strict(mock_root / "artifacts/phase3b/budget_ledger.json", {
        "schema_version": "phase3b_budget_ledger_v1",
        "active_run": None,
        "runs": [],
    })
    return mock_root


def run_selftest(
    out_dir: Path,
    *,
    n_boot: int,
    boot_seed: int,
    dpi: int,
    frozen_checkpoints_path: Path | None = None,
    smoke_report_path: Path | None = None,
) -> int:
    with tempfile.TemporaryDirectory(prefix="p3b_analyze_selftest_") as td:
        mock_root = build_synthetic_phase3b_workspace(Path(td), real_root=ROOT)
        summary = run_analysis_pipeline(
            root=mock_root,
            out_dir=out_dir,
            mode="selftest",
            n_boot=min(n_boot, 1000),
            boot_seed=boot_seed,
            dpi=dpi,
            verify_frozen_hashes=True,
            frozen_checkpoints_path=frozen_checkpoints_path,
            smoke_report_path=smoke_report_path,
            require_smoke_diagnostics=True,
            require_run_meta=True,
        )
    print(json.dumps({
        "selftest_ok": True,
        "out_dir": str(out_dir),
        "integrity_ok": summary["integrity_summary"]["integrity_ok"],
        "g1_verdict": summary["g1_adjudication"]["verdict"],
        "ni_overall_pass": summary["ni_evaluation"]["overall_ni_point_pass"],
        "generated_figures": [Path(p).name for p in summary["generated_figures"]],
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("selftest", "full"), default="selftest")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--frozen-checkpoints", default=None, help="Path to frozen_checkpoints_p3b.json")
    ap.add_argument("--smoke-report", default=None, help="Path to selected successful t1_smoke_report.json")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--boot-seed", type=int, default=3001)
    ap.add_argument("--dpi", type=int, default=200)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fc_path = Path(args.frozen_checkpoints).resolve() if args.frozen_checkpoints else None
    sr_path = Path(args.smoke_report).resolve() if args.smoke_report else None
    if args.mode == "selftest":
        out_dir = Path(args.out_dir).resolve() if args.out_dir else DEFAULT_SELFTEST_DIR
        return run_selftest(
            out_dir,
            n_boot=args.n_boot,
            boot_seed=args.boot_seed,
            dpi=args.dpi,
            frozen_checkpoints_path=fc_path,
            smoke_report_path=sr_path,
        )
    out_dir = Path(args.out_dir).resolve() if args.out_dir else DEFAULT_OUT_DIR
    run_analysis_pipeline(
        root=Path(args.root).resolve(),
        out_dir=out_dir,
        mode="full",
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
        dpi=args.dpi,
        verify_frozen_hashes=True,
        frozen_checkpoints_path=fc_path,
        smoke_report_path=sr_path,
        require_smoke_diagnostics=True,
        require_run_meta=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
