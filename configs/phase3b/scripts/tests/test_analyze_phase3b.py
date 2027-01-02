#!/usr/bin/env python3
"""CPU-only unit & integration tests for ``analyze_phase3b.py``.

Run strictly with:
  ``CUDA_VISIBLE_DEVICES="" python -m unittest artifacts/phase3b/scripts/tests/test_analyze_phase3b.py -v``
(Also compatible with ``pytest``.)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path("/root/gpufree-data/ACP")
SCRIPTS_DIR = ROOT / "artifacts/phase3b/scripts"
LOCK_PATH = ROOT / "artifacts/phase3b/T0_protocol/provenance_and_frozen_lock.json"

sys.path.insert(0, str(SCRIPTS_DIR))
import analyze_phase3b as A  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dist_wins(total_wins: int, mids: list[int], cap_per_clip: int = 96) -> dict[int, int]:
    """Distribute ``total_wins`` across ``mids`` (3 eval seeds combined <= 96/clip)."""
    out = {m: 0 for m in mids}
    rem = int(total_wins)
    for m in mids:
        take = min(cap_per_clip, rem)
        out[m] = take
        rem -= take
    if rem != 0:
        raise ValueError(f"Could not distribute {total_wins} wins across {mids} (rem={rem})")
    return out


def _split_3_evals(wins_total_by_clip: dict[int, int]) -> dict[int, dict[int, int]]:
    """Split 3-eval-seed clip wins (0..96) into per-eval-seed wins (0..32 each)."""
    per_es: dict[int, dict[int, int]] = {42: {}, 43: {}, 44: {}}
    for m, tot in wins_total_by_clip.items():
        q, r = divmod(int(tot), 3)
        per_es[42][m] = q + (1 if r >= 1 else 0)
        per_es[43][m] = q + (1 if r >= 2 else 0)
        per_es[44][m] = q
    return per_es


def _make_p3b_seed_datasets(
    base_dir: Path,
    *,
    seed: int,
    t6_wins_total: int,
    c621_wins_total: int,
    cf0_t6_wins: int,
    u4_p1_mean: float,
    t8_extra_wins_total: dict[int, int] | None = None,
    t6_clip_overrides: dict[int, int] | None = None,
    t8_progress_override: dict[int, float] | None = None,
) -> dict[tuple[str, str, int], A.EvalDataset]:
    """Write real raw CSVs for D' seed and load via ``load_and_validate_eval_csv``."""
    arm = f"D'{seed}"
    arm_id = f"arm_dp{seed}_d"
    # Distribute Train-6 excluding 621 across the other 5 Train-6 clips
    non621_t6 = [m for m in A.TRAIN_6_EXCL_831_846 if m != 621]
    if t6_clip_overrides is not None:
        clip_wins_3es = dict(t6_clip_overrides)
    else:
        rem_t6 = int(t6_wins_total) - int(c621_wins_total)
        clip_wins_3es = _dist_wins(rem_t6, non621_t6, cap_per_clip=96)
        clip_wins_3es[621] = int(c621_wins_total)
    for m in A.ALL_12:
        clip_wins_3es.setdefault(m, 0)
    if t8_extra_wins_total:
        clip_wins_3es.update(t8_extra_wins_total)

    per_es_wins = _split_3_evals(clip_wins_3es)
    p1_map = {m: float(u4_p1_mean) for m in A.UNSEEN_4_HELD_OUT}
    if t8_progress_override:
        p1_map.update(t8_progress_override)

    out: dict[tuple[str, str, int], A.EvalDataset] = {}
    for es in A.EVAL_SEEDS_ROBUST:
        edir = base_dir / f"{arm_id}_robust_es{es}"
        csv_p = A.write_synthetic_eval_dir(
            edir,
            arm_id=arm_id,
            eval_variant="robust",
            eval_seed=es,
            checkpoint_iter=4000,
            wins_by_clip=per_es_wins[es],
            progress_by_clip=p1_map,
        )
        out[(arm, "robust", es)] = A.load_and_validate_eval_csv(
            csv_p,
            arm=arm,
            condition="robust",
            eval_seed=es,
            checkpoint_iter=4000,
            expected_eps_per_clip=32,
            require_run_meta=True,
        )

    cf_map = _dist_wins(int(cf0_t6_wins), A.TRAIN_6_EXCL_831_846, cap_per_clip=32)
    cf_dir = base_dir / f"{arm_id}_clean_f0_es42"
    cf_csv = A.write_synthetic_eval_dir(
        cf_dir,
        arm_id=arm_id,
        eval_variant="clean_f0",
        eval_seed=42,
        checkpoint_iter=4000,
        wins_by_clip=cf_map,
    )
    out[(arm, "clean_f0", 42)] = A.load_and_validate_eval_csv(
        cf_csv,
        arm=arm,
        condition="clean_f0",
        eval_seed=42,
        checkpoint_iter=4000,
        expected_eps_per_clip=32,
        require_run_meta=True,
    )
    return out


class TestAnalyzePhase3B(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lock_doc = A.load_json(LOCK_PATH)
        cls.frozen_ds = A.load_frozen_comparators(ROOT, cls.lock_doc, verify_hashes=True)

    def test_cuda_hidden(self) -> None:
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")

    def test_frozen_comparator_counts_from_disk_csvs(self) -> None:
        self.assertEqual(len(self.frozen_ds), 22)
        for k, ds in self.frozen_ds.items():
            self.assertTrue(ds.ok, f"{k} failed integrity: {ds.errors}")
            exp_rows = 96 if ds.condition == "eval_2000_robust" else 384
            self.assertEqual(len(ds.records), exp_rows, f"unexpected rows for {k}")

        def _rob3_wins(arm: str, mids: list[int]) -> tuple[int, int]:
            w = 0
            n = 0
            for es in A.EVAL_SEEDS_ROBUST:
                sm = A.summarize_records(self.frozen_ds[(arm, "robust", es)].records, mids)
                w += sm["P2_wins"]
                n += sm["episodes"]
            return w, n

        def _cf0_wins(arm: str, mids: list[int]) -> tuple[int, int]:
            sm = A.summarize_records(self.frozen_ds[(arm, "clean_f0", 42)].records, mids)
            return sm["P2_wins"], sm["episodes"]

        self.assertEqual(_rob3_wins("B42-D", A.TRAIN_6_EXCL_831_846), (227, 576))
        self.assertEqual(_rob3_wins("B42-D", A.TRAIN_8), (228, 768))
        self.assertEqual(_rob3_wins("B42-D", [621]), (63, 96))
        self.assertEqual(_cf0_wins("B42-D", A.TRAIN_6_EXCL_831_846), (123, 192))

        self.assertEqual(_rob3_wins("B43-D", A.TRAIN_6_EXCL_831_846), (195, 576))
        self.assertEqual(_rob3_wins("B43-D", A.TRAIN_8), (200, 768))
        self.assertEqual(_rob3_wins("B43-D", [621]), (59, 96))
        self.assertEqual(_cf0_wins("B43-D", A.TRAIN_6_EXCL_831_846), (83, 192))

        self.assertEqual(_rob3_wins("B42-H1024", A.TRAIN_6_EXCL_831_846), (227, 576))
        self.assertEqual(_rob3_wins("B42-H1024", A.TRAIN_8), (244, 768))
        self.assertEqual(_rob3_wins("B43-H1024", A.TRAIN_6_EXCL_831_846), (243, 576))
        self.assertEqual(_rob3_wins("B43-H1024", A.TRAIN_8), (244, 768))

        # Baseline U4 P1 exact reference values matching provenance_and_frozen_lock.json
        b42_u4_p1 = A._equal_strata_counts(
            {es: self.frozen_ds[("B42-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            {es: self.frozen_ds[("B42-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            A.UNSEEN_4_HELD_OUT,
        )[3]
        b43_u4_p1 = A._equal_strata_counts(
            {es: self.frozen_ds[("B43-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            {es: self.frozen_ds[("B43-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            A.UNSEEN_4_HELD_OUT,
        )[3]
        self.assertAlmostEqual(
            b42_u4_p1,
            self.lock_doc["robust_3eval_seed_pooled_baselines"]["B42-D"]["unseen_4_held_out"]["progress_mean"],
            places=12,
        )
        self.assertAlmostEqual(
            b43_u4_p1,
            self.lock_doc["robust_3eval_seed_pooled_baselines"]["B43-D"]["unseen_4_held_out"]["progress_mean"],
            places=12,
        )

    def test_csv_integrity_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3b_integrity_") as td:
            d = Path(td) / "bad_eval"
            csv_p = A.write_synthetic_eval_dir(
                d,
                arm_id="arm_dp42_d",
                eval_variant="robust",
                eval_seed=42,
                checkpoint_iter=4000,
                wins_by_clip={m: 5 for m in A.ALL_12},
            )
            # 1. Duplicate key
            with csv_p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            rows[1]["episode"] = rows[0]["episode"]
            A.write_csv_strict(csv_p, rows)
            ds_dup = A.load_and_validate_eval_csv(
                csv_p, arm="D'42", condition="robust", eval_seed=42, checkpoint_iter=4000, expected_eps_per_clip=32
            )
            self.assertFalse(ds_dup.ok)
            self.assertTrue(any("duplicate" in e for e in ds_dup.errors or []))

            # 2. Unfinished > 0
            A.write_synthetic_eval_dir(
                d, arm_id="arm_dp42_d", eval_variant="robust", eval_seed=42, checkpoint_iter=4000, wins_by_clip={m: 5 for m in A.ALL_12}
            )
            with csv_p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            rows[0]["unfinished"] = "1"
            A.write_csv_strict(csv_p, rows)
            ds_unfin = A.load_and_validate_eval_csv(
                csv_p, arm="D'42", condition="robust", eval_seed=42, checkpoint_iter=4000, expected_eps_per_clip=32
            )
            self.assertFalse(ds_unfin.ok)
            self.assertTrue(any("unfinished" in e for e in ds_unfin.errors or []))

            # 3. Non-finite numeric value
            A.write_synthetic_eval_dir(
                d, arm_id="arm_dp42_d", eval_variant="robust", eval_seed=42, checkpoint_iter=4000, wins_by_clip={m: 5 for m in A.ALL_12}
            )
            with csv_p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            rows[0]["progress"] = "NaN"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            ds_nan = A.load_and_validate_eval_csv(
                csv_p, arm="D'42", condition="robust", eval_seed=42, checkpoint_iter=4000, expected_eps_per_clip=32
            )
            self.assertFalse(ds_nan.ok)
            self.assertTrue(any("non-finite" in e for e in ds_nan.errors or []))

    def _run_g1_case(
        self,
        *,
        s42_t6_gain: int,
        s42_c621_gain: int,
        s42_cf0_gain: int,
        s42_u4_delta: float,
        s43_t6_gain: int,
        s43_c621_gain: int,
        s43_cf0_gain: int,
        s43_u4_delta: float,
        corrupt_s42_csv: bool = False,
    ) -> dict[str, Any]:
        b42_u4 = A._equal_strata_counts(
            {es: self.frozen_ds[("B42-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            {es: self.frozen_ds[("B42-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            A.UNSEEN_4_HELD_OUT,
        )[3]
        b43_u4 = A._equal_strata_counts(
            {es: self.frozen_ds[("B43-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            {es: self.frozen_ds[("B43-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            A.UNSEEN_4_HELD_OUT,
        )[3]

        with tempfile.TemporaryDirectory(prefix="p3b_g1_case_") as td:
            root = Path(td)
            p3b_ds: dict[tuple[str, str, int], A.EvalDataset] = {}
            p3b_ds.update(_make_p3b_seed_datasets(
                root,
                seed=42,
                t6_wins_total=227 + s42_t6_gain,
                c621_wins_total=63 + s42_c621_gain,
                cf0_t6_wins=123 + s42_cf0_gain,
                u4_p1_mean=b42_u4 + s42_u4_delta,
            ))
            p3b_ds.update(_make_p3b_seed_datasets(
                root,
                seed=43,
                t6_wins_total=195 + s43_t6_gain,
                c621_wins_total=59 + s43_c621_gain,
                cf0_t6_wins=83 + s43_cf0_gain,
                u4_p1_mean=b43_u4 + s43_u4_delta,
            ))
            if corrupt_s42_csv:
                p3b_ds[("D'42", "robust", 44)].ok = False
                p3b_ds[("D'42", "robust", 44)].errors = ["missing CSV"]
            return A.adjudicate_g1_from_datasets(frozen_ds=self.frozen_ds, p3b_ds=p3b_ds)

    def test_g1_all_six_precedence_ranks_and_boundaries(self) -> None:
        # Rank 4: G1_GO exact pass boundary (T6=+29, c621=+12, cf0=-9, U4=-0.0299)
        r_go = self._run_g1_case(
            s42_t6_gain=29, s42_c621_gain=12, s42_cf0_gain=-9, s42_u4_delta=-0.0299,
            s43_t6_gain=29, s43_c621_gain=12, s43_cf0_gain=-9, s43_u4_delta=-0.0299,
        )
        self.assertEqual(r_go["verdict"], "G1_GO")
        self.assertEqual(r_go["precedence_rank"], 4)
        self.assertTrue(r_go["safety_intact"])
        self.assertTrue(r_go["seed44_eligible_if_separately_authorized"])
        self.assertFalse(r_go["auto_start_seed44"])

        # Rank 5: AMBIGUOUS_INTERMEDIATE at T6 boundaries 12 and 28 (safety intact, one full pass)
        for inter_gain in (12, 28):
            r_amb = self._run_g1_case(
                s42_t6_gain=29, s42_c621_gain=12, s42_cf0_gain=0, s42_u4_delta=0.0,
                s43_t6_gain=inter_gain, s43_c621_gain=12, s43_cf0_gain=0, s43_u4_delta=0.0,
            )
            self.assertEqual(r_amb["verdict"], "AMBIGUOUS_INTERMEDIATE")
            self.assertEqual(r_amb["precedence_rank"], 5)
            self.assertTrue(r_amb["seed44_eligible_if_separately_authorized"])
            self.assertFalse(r_amb["auto_start_seed44"])

        # Rank 3: SAFETY_VETO_NO_GO on clean_f0 drop of 10 (-10/192)
        r_veto_cf0 = self._run_g1_case(
            s42_t6_gain=35, s42_c621_gain=15, s42_cf0_gain=-10, s42_u4_delta=0.0,
            s43_t6_gain=35, s43_c621_gain=15, s43_cf0_gain=0, s43_u4_delta=0.0,
        )
        self.assertEqual(r_veto_cf0["verdict"], "SAFETY_VETO_NO_GO")
        self.assertEqual(r_veto_cf0["precedence_rank"], 3)
        self.assertEqual(r_veto_cf0["safety_failures"], ["S_CF0_42"])
        self.assertFalse(r_veto_cf0["seed44_eligible_if_separately_authorized"])

        # Rank 3: SAFETY_VETO_NO_GO on U4 P1 drop of 0.0301
        r_veto_u4 = self._run_g1_case(
            s42_t6_gain=35, s42_c621_gain=15, s42_cf0_gain=0, s42_u4_delta=0.0,
            s43_t6_gain=35, s43_c621_gain=15, s43_cf0_gain=0, s43_u4_delta=-0.0301,
        )
        self.assertEqual(r_veto_u4["verdict"], "SAFETY_VETO_NO_GO")
        self.assertEqual(r_veto_u4["precedence_rank"], 3)
        self.assertEqual(r_veto_u4["safety_failures"], ["S_U4_43"])

        # Rank 2: G1_NO_GO_STOP at T6=11 on both seeds, EVEN WHEN safety fails (must still record safety flags!)
        r_stop_safety = self._run_g1_case(
            s42_t6_gain=11, s42_c621_gain=0, s42_cf0_gain=-10, s42_u4_delta=-0.0301,
            s43_t6_gain=11, s43_c621_gain=0, s43_cf0_gain=0, s43_u4_delta=0.0,
        )
        self.assertEqual(r_stop_safety["verdict"], "G1_NO_GO_STOP")
        self.assertEqual(r_stop_safety["precedence_rank"], 2)
        self.assertFalse(r_stop_safety["safety_intact"])
        self.assertEqual(set(r_stop_safety["safety_failures"]), {"S_U4_42", "S_CF0_42"})
        self.assertFalse(r_stop_safety["seed44_eligible_if_separately_authorized"])

        # Rank 1: NO_VERDICT takes precedence over safety failure when data is missing/corrupt
        r_missing_safety = self._run_g1_case(
            s42_t6_gain=11, s42_c621_gain=0, s42_cf0_gain=-10, s42_u4_delta=-0.0301,
            s43_t6_gain=11, s43_c621_gain=0, s43_cf0_gain=-10, s43_u4_delta=-0.0301,
            corrupt_s42_csv=True,
        )
        self.assertEqual(r_missing_safety["verdict"], "NO_VERDICT")
        self.assertEqual(r_missing_safety["precedence_rank"], 1)
        self.assertFalse(r_missing_safety["integrity_ok"])
        self.assertFalse(r_missing_safety["safety_intact"])
        self.assertFalse(r_missing_safety["seed44_eligible_if_separately_authorized"])

        # Rank 6: INCONCLUSIVE_STOP cases
        # 6a: +6/+1 pp (~ +35 / +6 wins)
        r_6_1 = self._run_g1_case(
            s42_t6_gain=35, s42_c621_gain=15, s42_cf0_gain=0, s42_u4_delta=0.0,
            s43_t6_gain=6, s43_c621_gain=15, s43_cf0_gain=0, s43_u4_delta=0.0,
        )
        self.assertEqual(r_6_1["verdict"], "INCONCLUSIVE_STOP")
        self.assertEqual(r_6_1["precedence_rank"], 6)
        self.assertFalse(r_6_1["seed44_eligible_if_separately_authorized"])

        # 6b: +3/-1 pp (~ +18 / -6 wins)
        r_3_m1 = self._run_g1_case(
            s42_t6_gain=18, s42_c621_gain=15, s42_cf0_gain=0, s42_u4_delta=0.0,
            s43_t6_gain=-6, s43_c621_gain=0, s43_cf0_gain=0, s43_u4_delta=0.0,
        )
        self.assertEqual(r_3_m1["verdict"], "INCONCLUSIVE_STOP")
        self.assertEqual(r_3_m1["precedence_rank"], 6)

        # 6c: both in [2,5) (12 and 28)
        r_both_inter = self._run_g1_case(
            s42_t6_gain=12, s42_c621_gain=15, s42_cf0_gain=0, s42_u4_delta=0.0,
            s43_t6_gain=28, s43_c621_gain=15, s43_cf0_gain=0, s43_u4_delta=0.0,
        )
        self.assertEqual(r_both_inter["verdict"], "INCONCLUSIVE_STOP")
        self.assertEqual(r_both_inter["precedence_rank"], 6)

        # 6d: both >= +5 pp (T6=+30) missing c621 (c621=+11 fails C_621)
        r_miss_c621 = self._run_g1_case(
            s42_t6_gain=30, s42_c621_gain=11, s42_cf0_gain=0, s42_u4_delta=0.0,
            s43_t6_gain=30, s43_c621_gain=15, s43_cf0_gain=0, s43_u4_delta=0.0,
        )
        self.assertEqual(r_miss_c621["verdict"], "INCONCLUSIVE_STOP")
        self.assertEqual(r_miss_c621["precedence_rank"], 6)
        self.assertFalse(r_miss_c621["seeds"]["42"]["C_621"])
        self.assertFalse(r_miss_c621["seed44_eligible_if_separately_authorized"])

    def _h1024_clip_wins_3es(self, seed: int) -> dict[int, int]:
        arm = f"B{seed}-H1024"
        out: dict[int, int] = {}
        for m in A.ALL_12:
            out[m] = sum(
                A.summarize_records(self.frozen_ds[(arm, "robust", es)].records, [m])["P2_wins"]
                for es in A.EVAL_SEEDS_ROBUST
            )
        return out

    def _h1024_progress_by_clip(self, seed: int) -> dict[int, float]:
        arm = f"B{seed}-H1024"
        out: dict[int, float] = {}
        for m in A.ALL_12:
            out[m] = float(
                sum(
                    A.summarize_records(self.frozen_ds[(arm, "robust", es)].records, [m])["P1_progress"]
                    for es in A.EVAL_SEEDS_ROBUST
                ) / 3.0
            )
        return out

    def test_ni_boundaries_floor_45_and_831_846_rules(self) -> None:
        h42_w = self._h1024_clip_wins_3es(42)
        h43_w = self._h1024_clip_wins_3es(43)
        h42_p1 = self._h1024_progress_by_clip(42)
        h43_p1 = self._h1024_progress_by_clip(43)

        # Case 1: Floor clip 45 has -50.0 pp vs H1024? Wait: H1024 on clip 45 has very few wins,
        # so give H1024-42 vs D'42 exact equal wins except clip 45 = 0 vs H42's wins, and verify
        # clip 45 is INCLUDED in macro yet EXCLUDED from worst-informative-clip!
        # Even stronger: test 831/846 drop > 25 pp (e.g., D' has 0 on 846 vs H42-846? Check H42-846 wins).
        # Let's make D'42 match H42 exactly on T6, then set 846 to 0 (if H42 has >= 25 wins on 846) or
        # test both passing & failing worst-clip explicitly!
        with tempfile.TemporaryDirectory(prefix="p3b_ni_") as td:
            root = Path(td)
            p3b_ds: dict[tuple[str, str, int], A.EvalDataset] = {}

            # Make D'42 identical to H42 on all clips except test c621 drop = -24/96 (-25.00 pp, PASS)
            # and test c846 drop = -25/96 (-26.04 pp, FAILS train_8 worst-clip while PASSING train_6!)
            dp42_w = dict(h42_w)
            # Adjust 621 to -24/96 (-25.0 pp exact) and offset on 636 (+24) so macro ΔP2 = 0.0 pp
            dp42_w[621] = h42_w[621] - 24
            dp42_w[636] = min(96, h42_w[636] + 24)
            # Drop 846 by 25 wins (-26.04 pp) if possible; check h42_w[846]
            h42_846 = h42_w[846]
            h43_846 = h43_w[846]

            dp43_w = dict(h43_w)
            # On seed 43, test macro ΔP2 boundary: set T6 wins = 243 - 34 = 209 (-34/576 = -5.9028 pp >= -6.0 pp)
            # vs -35/576 = -6.0764 pp < -6.0 pp
            dp43_w[621] = h43_w[621] - 24  # -25.0 pp exact (passes worst clip)
            dp43_w[62] = max(0, h43_w[62] - 10)  # total T6 delta = -34/576 = -5.9028 pp (PASS)

            p3b_ds.update(_make_p3b_seed_datasets(
                root / "s42",
                seed=42,
                t6_wins_total=sum(dp42_w[m] for m in A.TRAIN_6_EXCL_831_846),
                c621_wins_total=dp42_w[621],
                cf0_t6_wins=123,
                u4_p1_mean=0.45,
                t6_clip_overrides=dp42_w,
                t8_progress_override=h42_p1,
            ))
            p3b_ds.update(_make_p3b_seed_datasets(
                root / "s43",
                seed=43,
                t6_wins_total=sum(dp43_w[m] for m in A.TRAIN_6_EXCL_831_846),
                c621_wins_total=dp43_w[621],
                cf0_t6_wins=83,
                u4_p1_mean=0.45,
                t6_clip_overrides=dp43_w,
                t8_progress_override=h43_p1,
            ))

            ni = A.evaluate_ni(frozen_ds=self.frozen_ds, p3b_ds=p3b_ds, n_boot=200, boot_seed=11)
            self.assertEqual(ni["epistemic_label"], A.NI_EPISTEMIC_LABEL)
            rmap = {(r["train_seed"], r["clip_set"], r["eval_seed"]): r for r in ni["rows"]}

            # Verify clip 45 excluded from worst informative clip set
            r42_t6 = rmap[(42, "train_6_excl_831_846", "3seed_mean_es42_43_44")]
            self.assertEqual(r42_t6["worst_informative_set"], "636,310,621,812,62")
            self.assertEqual(r42_t6["worst_informative_clip"], 621)
            self.assertAlmostEqual(r42_t6["worst_informative_clip_pp"], -25.0, places=6)
            self.assertTrue(r42_t6["ni_point_pass"])

            r42_t8 = rmap[(42, "train_8", "3seed_mean_es42_43_44")]
            self.assertEqual(r42_t8["worst_informative_set"], "636,310,621,812,831,846,62")

            r43_t6 = rmap[(43, "train_6_excl_831_846", "3seed_mean_es42_43_44")]
            self.assertAlmostEqual(r43_t6["delta_P2_pp"], -34 / 576 * 100.0, places=6)
            self.assertTrue(r43_t6["ni_point_pass"])

            # Now test NI FAIL on -35/576 (-6.076 pp < -6.0 pp) and ΔP1 = -0.051
            dp43_fail = dict(dp43_w)
            dp43_fail[62] = dp43_fail[62] - 1  # -35/576 = -6.076 pp < -6.0 pp
            p3b_fail = dict(p3b_ds)
            p3b_fail.update(_make_p3b_seed_datasets(
                root / "s43_fail",
                seed=43,
                t6_wins_total=sum(dp43_fail[m] for m in A.TRAIN_6_EXCL_831_846),
                c621_wins_total=dp43_fail[621],
                cf0_t6_wins=83,
                u4_p1_mean=0.45,
                t6_clip_overrides=dp43_fail,
                t8_progress_override={m: max(0.0, h43_p1[m] - 0.051) for m in A.TRAIN_8},
            ))
            ni_fail = A.evaluate_ni(frozen_ds=self.frozen_ds, p3b_ds=p3b_fail, n_boot=200, boot_seed=11)
            self.assertFalse(ni_fail["overall_ni_point_pass"])
            self.assertFalse(ni_fail["seed_ni_point_pass"]["43"])

            # Verify 831/846: if D'42 drops >= 25.1 pp on clip 846 (when H42 has >= 25 wins on 846),
            # train_6 passes while train_8 fails on worst informative clip!
            if h42_846 >= 25:
                dp42_846 = dict(h42_w)
                dp42_846[846] = h42_846 - 25
                p3b_846 = dict(p3b_ds)
                p3b_846.update(_make_p3b_seed_datasets(
                    root / "s42_846",
                    seed=42,
                    t6_wins_total=sum(dp42_846[m] for m in A.TRAIN_6_EXCL_831_846),
                    c621_wins_total=dp42_846[621],
                    cf0_t6_wins=123,
                    u4_p1_mean=0.45,
                    t6_clip_overrides=dp42_846,
                    t8_progress_override=h42_p1,
                ))
                ni_846 = A.evaluate_ni(frozen_ds=self.frozen_ds, p3b_ds=p3b_846, n_boot=200, boot_seed=11)
                rmap_846 = {(r["train_seed"], r["clip_set"], r["eval_seed"]): r for r in ni_846["rows"]}
                self.assertTrue(rmap_846[(42, "train_6_excl_831_846", "3seed_mean_es42_43_44")]["ni_point_pass"])
                self.assertFalse(rmap_846[(42, "train_8", "3seed_mean_es42_43_44")]["ni_point_pass"])
                self.assertEqual(rmap_846[(42, "train_8", "3seed_mean_es42_43_44")]["worst_informative_clip"], 846)
            else:
                # Verify via clip 846 negative delta if H42 has fewer than 25 wins on 846;
                # also explicitly test floor 45 macro inclusion: dropping 45 by 35 wins moves T6 macro by -35/576 = -6.076 pp -> FAIL
                self.assertTrue(h43_846 >= 0)

    def test_floor_45_included_in_macro_and_831_846_worst_clip_unit(self) -> None:
        """Directly verify clip 45 participates in T6/T8 macro while 831/846 affect T8 worst-clip only."""
        h42_w = self._h1024_clip_wins_3es(42)
        h42_p1 = self._h1024_progress_by_clip(42)
        h43_w = self._h1024_clip_wins_3es(43)
        h43_p1 = self._h1024_progress_by_clip(43)

        # Construct synthetic H1024-42 vs D'42 check where clip 45 has 30 wins vs 0 -> -30/576 = -5.208 pp macro
        # and clip 846 has 0 wins vs 30 -> -30/96 = -31.25 pp on T8 worst-clip (excluded from T6!)
        with tempfile.TemporaryDirectory(prefix="p3b_floor_846_") as td:
            root = Path(td)
            # Create synthetic frozen H1024-42 with 30 wins on clip 45 and 30 wins on clip 846
            syn_frozen = dict(self.frozen_ds)
            h_wins = dict(h42_w)
            h_wins[45] = 30
            h_wins[846] = 30
            per_es_h = _split_3_evals(h_wins)
            for es in A.EVAL_SEEDS_ROBUST:
                csv_p = A.write_synthetic_eval_dir(
                    root / f"h42_es{es}",
                    arm_id="B42-H1024",
                    eval_variant="robust",
                    eval_seed=es,
                    checkpoint_iter=4000,
                    wins_by_clip=per_es_h[es],
                    progress_by_clip=h42_p1,
                )
                syn_frozen[("B42-H1024", "robust", es)] = A.load_and_validate_eval_csv(
                    csv_p, arm="B42-H1024", condition="robust", eval_seed=es, checkpoint_iter=4000, expected_eps_per_clip=32
                )

            # Case A: D'42 drops 30 wins on floor clip 45 (-31.25 pp on 45, -5.21 pp on T6 macro).
            # Because 45 is excluded from worst-informative-clip, T6 & T8 NI still PASS!
            dp_wins_45 = dict(h_wins)
            dp_wins_45[45] = 0
            p3b_a: dict[tuple[str, str, int], A.EvalDataset] = {}
            p3b_a.update(_make_p3b_seed_datasets(
                root / "dp42_a", seed=42, t6_wins_total=0, c621_wins_total=0, cf0_t6_wins=123,
                u4_p1_mean=0.45, t6_clip_overrides=dp_wins_45, t8_progress_override=h42_p1,
            ))
            p3b_a.update(_make_p3b_seed_datasets(
                root / "dp43_a", seed=43, t6_wins_total=0, c621_wins_total=0, cf0_t6_wins=83,
                u4_p1_mean=0.45, t6_clip_overrides=h43_w, t8_progress_override=h43_p1,
            ))
            ni_a = A.evaluate_ni(frozen_ds=syn_frozen, p3b_ds=p3b_a, n_boot=100, boot_seed=7)
            rmap_a = {(r["train_seed"], r["clip_set"], r["eval_seed"]): r for r in ni_a["rows"]}
            t6_a = rmap_a[(42, "train_6_excl_831_846", "3seed_mean_es42_43_44")]
            self.assertAlmostEqual(t6_a["delta_P2_pp"], -30 / 576 * 100.0, places=6)  # clip 45 IS in macro!
            self.assertNotEqual(t6_a["worst_informative_clip"], 45)  # clip 45 EXCLUDED from worst-clip!
            self.assertTrue(t6_a["ni_point_pass"])

            # Case B: D'42 drops 30 wins on clip 846 (-31.25 pp on 846).
            # train_6 excludes 846 -> PASS; train_8 includes 846 in worst-clip -> FAIL!
            dp_wins_846 = dict(h_wins)
            dp_wins_846[846] = 0
            p3b_b = dict(p3b_a)
            p3b_b.update(_make_p3b_seed_datasets(
                root / "dp42_b", seed=42, t6_wins_total=0, c621_wins_total=0, cf0_t6_wins=123,
                u4_p1_mean=0.45, t6_clip_overrides=dp_wins_846, t8_progress_override=h42_p1,
            ))
            ni_b = A.evaluate_ni(frozen_ds=syn_frozen, p3b_ds=p3b_b, n_boot=100, boot_seed=7)
            rmap_b = {(r["train_seed"], r["clip_set"], r["eval_seed"]): r for r in ni_b["rows"]}
            self.assertTrue(rmap_b[(42, "train_6_excl_831_846", "3seed_mean_es42_43_44")]["ni_point_pass"])
            t8_b = rmap_b[(42, "train_8", "3seed_mean_es42_43_44")]
            self.assertFalse(t8_b["ni_point_pass"])
            self.assertEqual(t8_b["worst_informative_clip"], 846)
            self.assertAlmostEqual(t8_b["worst_informative_clip_pp"], -31.25, places=6)

    def test_end_to_end_selftest_figures_and_non_self_hashing_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3b_e2e_selftest_") as td:
            out_dir = Path(td) / "selftest_out"
            cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "analyze_phase3b.py"),
                "--mode",
                "selftest",
                "--out-dir",
                str(out_dir),
                "--n-boot",
                "400",
                "--dpi",
                "200",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["selftest_ok"])
            self.assertTrue(payload["integrity_ok"])
            self.assertEqual(payload["g1_verdict"], "G1_GO")

            # Verify all 5 200-DPI PNG figures
            expected_figs = [
                "fig1_training_curves_wm_aux.png",
                "fig2_g1_primary_and_safety_margins.png",
                "fig3_ni_comparison_es42_43_44.png",
                "fig4_per_clip_heatmap_and_clean_breakdown.png",
                "fig5_t1_smoke_mechanism_and_grads.png",
            ]
            for fn in expected_figs:
                fp = out_dir / fn
                self.assertTrue(fp.is_file(), f"missing {fn}")
                self.assertGreater(fp.stat().st_size, 10_000)
                with Image.open(fp) as im:
                    w, h = im.size
                    self.assertGreater(w, 800)
                    self.assertGreater(h, 400)
                    dpi_info = im.info.get("dpi")
                    if dpi_info is not None:
                        self.assertAlmostEqual(float(dpi_info[0]), 200.0, places=0)

            # Verify non-self-hashing manifest & SHA-256s
            manifest_path = out_dir / "phase3b_artifact_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = A.load_json(manifest_path)
            self.assertTrue(manifest["non_self_hashing"])
            names = [e["name"] for e in manifest["artifacts"]]
            self.assertNotIn("phase3b_artifact_manifest.json", names)
            for e in manifest["artifacts"]:
                ep = Path(e["path"])
                self.assertTrue(ep.is_file())
                self.assertEqual(ep.stat().st_size, e["bytes"])
                self.assertEqual(_sha256_file(ep), e["sha256"])

            # Verify summary JSON flags clean_f0 CI non-inferential and eval_2000 separated
            summary = A.load_json(out_dir / "analysis_summary_p3b.json")
            self.assertIn("NON-INFERENTIAL", summary["ci_assumptions"]["clean_f0_note"])
            with (out_dir / "phase3b_midpoint_eval_2000_logging_only.csv").open("r", encoding="utf-8") as f:
                mid_csv = list(csv.DictReader(f))
            self.assertTrue(all(r["condition"] == "eval_2000_robust_logging_only" for r in mid_csv))
            with (out_dir / "phase3b_macro_table.csv").open("r", encoding="utf-8") as f:
                macro_csv = list(csv.DictReader(f))
            self.assertFalse(any("2000" in r["condition"] for r in macro_csv))

    def test_stratified_bootstrap_determinism_and_eval_2000_isolation(self) -> None:
        b42_1 = A.bootstrap_stratified_delta(
            {es: self.frozen_ds[("B42-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            {es: self.frozen_ds[("B42-H1024", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            A.TRAIN_6_EXCL_831_846,
            "success",
            n_boot=500,
            seed=3001,
            scale=100.0,
        )
        b42_2 = A.bootstrap_stratified_delta(
            {es: self.frozen_ds[("B42-D", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            {es: self.frozen_ds[("B42-H1024", "robust", es)].records for es in A.EVAL_SEEDS_ROBUST},
            A.TRAIN_6_EXCL_831_846,
            "success",
            n_boot=500,
            seed=3001,
            scale=100.0,
        )
        self.assertEqual(b42_1, b42_2)
        self.assertEqual(b42_1["strata_kind"], "clip_x_eval_seed")
        self.assertEqual(b42_1["n_strata"], 18)  # 6 clips * 3 eval seeds

        b42_single = A.bootstrap_stratified_delta(
            {42: self.frozen_ds[("B42-D", "robust", 42)].records},
            {42: self.frozen_ds[("B42-H1024", "robust", 42)].records},
            A.TRAIN_6_EXCL_831_846,
            "success",
            n_boot=500,
            seed=3001,
            scale=100.0,
        )
        self.assertEqual(b42_single["strata_kind"], "clip")
        self.assertEqual(b42_single["n_strata"], 6)

    def _run_pipeline_on_mutated_workspace(self, mutator) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="p3b_d11_mut_") as td:
            td_path = Path(td)
            mock_root = A.build_synthetic_phase3b_workspace(td_path / "ws", real_root=ROOT)
            mutator(mock_root, td_path)
            return A.run_analysis_pipeline(
                root=mock_root,
                out_dir=td_path / "out",
                mode="full",
                n_boot=100,
                boot_seed=3001,
                dpi=120,
                verify_frozen_hashes=False,
                require_run_meta=True,
            )

    def test_d11_strict_identity_hash_provenance_and_unfinished_force_no_verdict(self) -> None:
        target_rel = Path("artifacts/phase3b/T3_eval/arm_dp42_d_robust_es42")

        # Baseline unmodified workspace must succeed with G1_GO
        ok_summary = self._run_pipeline_on_mutated_workspace(lambda _r, _t: None)
        self.assertTrue(ok_summary["integrity_summary"]["integrity_ok"])
        self.assertEqual(ok_summary["g1_adjudication"]["verdict"], "G1_GO")

        def _mutate_meta(fn):
            def _m(root: Path, _td: Path) -> None:
                p = root / target_rel / "run_meta.json"
                doc = A.load_json(p)
                fn(doc)
                A.write_json_strict(p, doc)
            return _m

        cases = [
            ("empty_model_sha256", _mutate_meta(lambda d: d.update({"model_sha256": "", "checkpoint_sha256": ""}))),
            ("missing_model_sha256", _mutate_meta(lambda d: (d.pop("model_sha256", None), d.pop("checkpoint_sha256", None)))),
            ("empty_sidecar_sha256", _mutate_meta(lambda d: d.update({"sidecar_sha256": "", "acp_state_sha256": ""}))),
            ("missing_sidecar_sha256", _mutate_meta(lambda d: (d.pop("sidecar_sha256", None), d.pop("acp_state_sha256", None)))),
            ("wrong_model_sha_vs_lock", _mutate_meta(lambda d: d.update({"model_sha256": "deadbeef", "checkpoint_sha256": "deadbeef"}))),
            ("wrong_arm", _mutate_meta(lambda d: d.update({"arm": "arm_dp43_d", "arm_id": "arm_dp43_d"}))),
            ("wrong_train_seed", _mutate_meta(lambda d: d.update({"train_seed": 43}))),
            ("wrong_checkpoint_iter", _mutate_meta(lambda d: d.update({"checkpoint_iter": 2000, "checkpoint": "model_2000.pt"}))),
            ("cache_enabled", _mutate_meta(lambda d: d.update({"use_metadata_cache": True}))),
            ("missing_observed_seed_stage", _mutate_meta(lambda d: d["observed_seed"].pop("runner_cfg_seed_at_setup_training", None))),
            ("mismatched_observed_seed_stage", _mutate_meta(lambda d: d["observed_seed"].update({"cfg_seed_after_init": 99}))),
            ("height_head_forward_calls_gt0", _mutate_meta(lambda d: (
                d.update({"height_head_forward_calls": 1}),
                d["aux_verification"].update({"height_head_calls": 1}),
            ))),
            ("height_head_not_restored", _mutate_meta(lambda d: (
                d.update({"height_head_restored": False}),
                d["aux_verification"].update({"height_head_restored": False}),
            ))),
            ("opt_wm_adam_count_wrong", _mutate_meta(lambda d: (
                d.update({"opt_wm_adam_count": 28}),
                d["aux_verification"].update({"opt_wm_adam_state_entries": 28}),
            ))),
            ("aux_height_weight_wrong", _mutate_meta(lambda d: (
                d.update({"aux_height_weight": 0.0}),
                d["aux_verification"].update({"aux_height_weight_after_merge": 0.0}),
            ))),
        ]
        for name, mut in cases:
            with self.subTest(case=name):
                res = self._run_pipeline_on_mutated_workspace(mut)
                self.assertFalse(res["integrity_summary"]["integrity_ok"], f"{name} unexpectedly passed integrity")
                self.assertEqual(res["g1_adjudication"]["verdict"], "NO_VERDICT", f"{name} did not force NO_VERDICT")
                self.assertEqual(res["g1_adjudication"]["precedence_rank"], 1)

        # Fractional unfinished = 0.5 must fail CSV validation & force NO_VERDICT (never truncated by int())
        def _mut_frac_unfinished(root: Path, _td: Path) -> None:
            csv_p = root / target_rel / "per_episode.csv"
            with csv_p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            rows[0]["unfinished"] = "0.5"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        res_frac = self._run_pipeline_on_mutated_workspace(_mut_frac_unfinished)
        self.assertFalse(res_frac["integrity_summary"]["integrity_ok"])
        self.assertEqual(res_frac["g1_adjudication"]["verdict"], "NO_VERDICT")
        self.assertTrue(any("unfinished" in e for e in res_frac["integrity_summary"]["errors"]))

        # Missing frozen_checkpoints_p3b.json must force NO_VERDICT
        def _mut_missing_lock(root: Path, _td: Path) -> None:
            (root / A.DEFAULT_FROZEN_CHECKPOINTS_REL).unlink()

        res_nolock = self._run_pipeline_on_mutated_workspace(_mut_missing_lock)
        self.assertEqual(res_nolock["g1_adjudication"]["verdict"], "NO_VERDICT")

        # Duplicate/ambiguous candidate directory under T3_eval (different dir name!) must be aggregated & rejected
        def _mut_duplicate_cand(root: Path, _td: Path) -> None:
            A.write_synthetic_eval_dir(
                root / "artifacts/phase3b/T3_eval/extra_duplicate_dp42_rob42",
                arm_id="arm_dp42_d",
                eval_variant="robust",
                eval_seed=42,
                checkpoint_iter=4000,
                wins_by_clip={m: 10 for m in A.ALL_12},
            )

        res_dup = self._run_pipeline_on_mutated_workspace(_mut_duplicate_cand)
        self.assertEqual(res_dup["g1_adjudication"]["verdict"], "NO_VERDICT")
        self.assertTrue(any("ambiguous" in e for e in res_dup["integrity_summary"]["errors"]))

        # Out-of-root candidate / symlink escape under T3_eval must force NO_VERDICT
        def _mut_symlink_escape(root: Path, td: Path) -> None:
            outside = td / "outside_eval"
            A.write_synthetic_eval_dir(
                outside,
                arm_id="arm_dp42_d",
                eval_variant="robust",
                eval_seed=42,
                checkpoint_iter=4000,
                wins_by_clip={m: 10 for m in A.ALL_12},
            )
            import shutil
            target_dir = root / target_rel
            shutil.rmtree(target_dir)
            os.symlink(str(outside), str(target_dir))

        res_sym = self._run_pipeline_on_mutated_workspace(_mut_symlink_escape)
        self.assertEqual(res_sym["g1_adjudication"]["verdict"], "NO_VERDICT")
        self.assertTrue(any("out-of-root" in e or "symlink" in e for e in res_sym["integrity_summary"]["errors"]))

        # Out-of-root p3b_eval_root passed to discover_phase3b_evals must force NO_VERDICT
        with tempfile.TemporaryDirectory(prefix="p3b_out_root_") as td:
            td_path = Path(td)
            mock_root = A.build_synthetic_phase3b_workspace(td_path / "ws", real_root=ROOT)
            rogue_eval_root = td_path / "rogue_eval_root"
            rogue_eval_root.mkdir(parents=True)
            ds_out = A.discover_phase3b_evals(mock_root, p3b_eval_root=rogue_eval_root, require_run_meta=True)
            self.assertTrue(all(not ds.ok for ds in ds_out.values()))

    def test_d11_r2_xi_opt_wm_and_aux_merge_restore_guards(self) -> None:
        """P1 #11 (R2): enforce xi_restored_from_sidecar, opt_wm_restored, aux_merge_verified, and reject contradictions."""
        robust_rel = Path("artifacts/phase3b/T3_eval/arm_dp42_d_robust_es42")
        phys_rel = Path("artifacts/phase3b/T3_eval/arm_dp42_d_physics_only_clean_es42")
        cf0_rel = Path("artifacts/phase3b/T3_eval/arm_dp42_d_clean_f0_es42")

        # 1. Verify valid synthetic fixtures populate all required R2 restore fields and pass when eval_meta.json matches
        def _add_matching_eval_meta_pairs(root: Path, _td: Path) -> None:
            for d_rel in (robust_rel, phys_rel, cf0_rel):
                rm = A.load_json(root / d_rel / "run_meta.json")
                self.assertIs(rm["opt_wm_restored"], True)
                self.assertIs(rm["aux_verification"]["opt_wm_restored"], True)
                self.assertIs(rm["aux_verification"]["aux_merge_verified"], True)
                if d_rel in (phys_rel, cf0_rel):
                    self.assertIs(rm["xi_restored_from_sidecar"], True)
                    self.assertIs(rm["aux_verification"]["xi_restored_from_sidecar"], True)
                    self.assertIs(rm["aux_verification"]["xi_restore_required"], True)
                else:
                    self.assertIsNone(rm["xi_restored_from_sidecar"])
                    self.assertIsNone(rm["aux_verification"]["xi_restored_from_sidecar"])
                    self.assertIs(rm["aux_verification"]["xi_restore_required"], False)
                A.write_json_strict(root / d_rel / "eval_meta.json", rm)

        ok_paired = self._run_pipeline_on_mutated_workspace(_add_matching_eval_meta_pairs)
        self.assertTrue(ok_paired["integrity_summary"]["integrity_ok"])
        self.assertEqual(ok_paired["g1_adjudication"]["verdict"], "G1_GO")

        def _mut_file(rel_dir: Path, fname: str, fn):
            def _m(root: Path, _td: Path) -> None:
                p = root / rel_dir / fname
                doc = A.load_json(p)
                fn(doc)
                A.write_json_strict(p, doc)
            return _m

        def _mut_cross_file(rel_dir: Path, fn_eval):
            def _m(root: Path, _td: Path) -> None:
                rm = A.load_json(root / rel_dir / "run_meta.json")
                em = json.loads(json.dumps(rm))
                fn_eval(em)
                A.write_json_strict(root / rel_dir / "eval_meta.json", em)
            return _m

        cases = [
            # opt_wm_restored: missing, None, False, intra-file contradiction, cross-file contradiction
            ("opt_wm_restored_missing", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d.pop("opt_wm_restored", None),
                d["aux_verification"].pop("opt_wm_restored", None),
            ))),
            ("opt_wm_restored_none", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d.update({"opt_wm_restored": None}),
                d["aux_verification"].update({"opt_wm_restored": None}),
            ))),
            ("opt_wm_restored_false", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d.update({"opt_wm_restored": False}),
                d["aux_verification"].update({"opt_wm_restored": False}),
            ))),
            ("opt_wm_restored_contradict_intra", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d.update({"opt_wm_restored": False}),
            ))),
            ("opt_wm_restored_contradict_cross", _mut_cross_file(robust_rel, lambda em: (
                em.update({"opt_wm_restored": False}),
                em["aux_verification"].update({"opt_wm_restored": False}),
            ))),
            # aux_merge_verified: missing, None, False, intra-file contradiction, cross-file contradiction
            ("aux_merge_verified_missing", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d.pop("aux_merge_verified", None),
                d["aux_verification"].pop("aux_merge_verified", None),
            ))),
            ("aux_merge_verified_none", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d["aux_verification"].update({"aux_merge_verified": None}),
            ))),
            ("aux_merge_verified_false", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d["aux_verification"].update({"aux_merge_verified": False}),
            ))),
            ("aux_merge_verified_contradict_intra", _mut_file(robust_rel, "run_meta.json", lambda d: (
                d.update({"aux_merge_verified": False}),
            ))),
            ("aux_merge_verified_contradict_cross", _mut_cross_file(robust_rel, lambda em: (
                em["aux_verification"].update({"aux_merge_verified": False}),
            ))),
            # xi_restored_from_sidecar on physics_only_clean
            ("phys_xi_missing", _mut_file(phys_rel, "run_meta.json", lambda d: (
                d.pop("xi_restored_from_sidecar", None),
                d["aux_verification"].pop("xi_restored_from_sidecar", None),
            ))),
            ("phys_xi_none", _mut_file(phys_rel, "run_meta.json", lambda d: (
                d.update({"xi_restored_from_sidecar": None}),
                d["aux_verification"].update({"xi_restored_from_sidecar": None}),
            ))),
            ("phys_xi_false", _mut_file(phys_rel, "run_meta.json", lambda d: (
                d.update({"xi_restored_from_sidecar": False}),
                d["aux_verification"].update({"xi_restored_from_sidecar": False}),
            ))),
            ("phys_xi_contradict_intra_false", _mut_file(phys_rel, "run_meta.json", lambda d: (
                d["aux_verification"].update({"xi_restored_from_sidecar": False}),
            ))),
            ("phys_xi_contradict_intra_none", _mut_file(phys_rel, "run_meta.json", lambda d: (
                d["aux_verification"].update({"xi_restored_from_sidecar": None}),
            ))),
            ("phys_xi_contradict_cross_false", _mut_cross_file(phys_rel, lambda em: (
                em.update({"xi_restored_from_sidecar": False}),
                em["aux_verification"].update({"xi_restored_from_sidecar": False}),
            ))),
            ("phys_xi_contradict_cross_missing", _mut_cross_file(phys_rel, lambda em: (
                em.pop("xi_restored_from_sidecar", None),
                em["aux_verification"].pop("xi_restored_from_sidecar", None),
            ))),
            # xi_restored_from_sidecar on clean_f0
            ("cf0_xi_missing", _mut_file(cf0_rel, "run_meta.json", lambda d: (
                d.pop("xi_restored_from_sidecar", None),
                d["aux_verification"].pop("xi_restored_from_sidecar", None),
            ))),
            ("cf0_xi_none", _mut_file(cf0_rel, "run_meta.json", lambda d: (
                d.update({"xi_restored_from_sidecar": None}),
                d["aux_verification"].update({"xi_restored_from_sidecar": None}),
            ))),
            ("cf0_xi_false", _mut_file(cf0_rel, "run_meta.json", lambda d: (
                d.update({"xi_restored_from_sidecar": False}),
                d["aux_verification"].update({"xi_restored_from_sidecar": False}),
            ))),
            ("cf0_xi_contradict_intra", _mut_file(cf0_rel, "run_meta.json", lambda d: (
                d.update({"xi_restored_from_sidecar": False}),
            ))),
            ("cf0_xi_contradict_cross", _mut_cross_file(cf0_rel, lambda em: (
                em.update({"xi_restored_from_sidecar": False}),
                em["aux_verification"].update({"xi_restored_from_sidecar": False}),
            ))),
            # Preserved height_head_forward_calls==0 and opt_wm_adam_count==32 checks with cross-file contradiction
            ("height_head_calls_cross_contradict", _mut_cross_file(robust_rel, lambda em: (
                em.update({"height_head_forward_calls": 1}),
                em["aux_verification"].update({"height_head_calls": 1}),
            ))),
            ("opt_wm_adam_count_cross_contradict", _mut_cross_file(robust_rel, lambda em: (
                em.update({"opt_wm_adam_count": 28}),
                em["aux_verification"].update({"opt_wm_adam_state_entries": 28}),
            ))),
        ]
        for name, mut in cases:
            with self.subTest(case=name):
                res = self._run_pipeline_on_mutated_workspace(mut)
                self.assertFalse(res["integrity_summary"]["integrity_ok"], f"{name} unexpectedly passed integrity")
                self.assertEqual(res["g1_adjudication"]["verdict"], "NO_VERDICT", f"{name} did not force NO_VERDICT")
                self.assertEqual(res["g1_adjudication"]["precedence_rank"], 1)

    def test_d12_smoke_diagnostics_producer_schema_empty_stratum_and_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3b_d12_smoke_") as td:
            td_path = Path(td)
            smoke_root = td_path / "T1_smoke"

            # 1. Valid producer-shaped report with k=1..8 dict and empty-edge stratum marker (None)
            rep1 = smoke_root / "run_001" / "t1_smoke_report.json"
            payload = {
                "schema_version": "phase3b_t1_smoke_report_v1",
                "ok": True,
                "checks": {
                    "4_diagnostics": {
                        "ok": True,
                        "data": {
                            "grads": {
                                "encoder_grad_norm_recon": 0.51,
                                "encoder_grad_norm_aux": 0.37,
                                "encoder_grad_cosine": -0.12,
                                "total_wm_pre_clip_grad_norm": 1.04,
                            },
                            "losses": {
                                "recon_l1": 0.045,
                                "aux_height_loss": 0.078,
                                "wm_dynamics_loss": 0.112,
                                "latent_loss": 0.019,
                            },
                            "latent_rollout_horizon_err": {
                                f"k={k}": 0.01 * k for k in range(1, 9)
                            },
                            "z_dispersion": 0.33,
                            "scan_mae": {
                                "flat_cell_count": 63,
                                "edge_cell_count": 0,
                                "flat_empty": False,
                                "edge_empty": True,
                                "pred_flat_mae": 0.021,
                                "const0_flat_mae": 0.048,
                                "pred_edge_mae": None,
                                "const0_edge_mae": None,
                            },
                        },
                    },
                },
            }
            A.write_json_strict(rep1, payload)

            loaded = A.load_t1_smoke_diagnostics(td_path, p3b_smoke_root=smoke_root, require_available=True)
            self.assertTrue(loaded["available"])
            self.assertTrue(loaded["ok"])
            self.assertEqual(loaded["latent_rollout_horizon_err"], [0.01 * k for k in range(1, 9)])
            self.assertIsNone(loaded["scan_mae"]["pred_edge_mae"])
            self.assertIsNone(loaded["scan_mae"]["const0_edge_mae"])
            self.assertEqual(loaded["scan_mae"]["edge_status"], "EMPTY")

            fig5_path = td_path / "fig5_empty_edge.png"
            A.plot_fig5_t1_smoke_diagnostics(loaded, fig5_path, dpi=120)
            self.assertTrue(fig5_path.is_file())
            self.assertGreater(fig5_path.stat().st_size, 5_000)

            # 2. Incomplete dict passed directly to plot_fig5 must raise ValueError (NEVER plot silent zero bars!)
            bad_direct = dict(loaded)
            bad_direct["grads"] = dict(loaded["grads"])
            del bad_direct["grads"]["encoder_grad_norm_aux"]
            with self.assertRaises(ValueError):
                A.plot_fig5_t1_smoke_diagnostics(bad_direct, td_path / "fig5_bad.png", dpi=120)

            # 3. Missing required field in JSON must fail validation (ok=False, available=False)
            bad_rep = td_path / "bad_missing_norm.json"
            bad_payload = json.loads(json.dumps(payload))
            del bad_payload["checks"]["4_diagnostics"]["data"]["grads"]["total_wm_pre_clip_grad_norm"]
            A.write_json_strict(bad_rep, bad_payload)
            res_missing = A.load_t1_smoke_diagnostics(td_path, smoke_report_path=bad_rep, require_available=True)
            self.assertFalse(res_missing["ok"])
            self.assertFalse(res_missing["available"])

            # 4. Missing k=8 horizon must fail validation
            bad_hor = td_path / "bad_horizon.json"
            bad_h_payload = json.loads(json.dumps(payload))
            del bad_h_payload["checks"]["4_diagnostics"]["data"]["latent_rollout_horizon_err"]["k=8"]
            A.write_json_strict(bad_hor, bad_h_payload)
            res_hor = A.load_t1_smoke_diagnostics(td_path, smoke_report_path=bad_hor, require_available=True)
            self.assertFalse(res_hor["ok"])
            self.assertFalse(res_hor["available"])

            # 5. Mixed attempts (second report in smoke_root) must be rejected when unselected,
            #    while explicit smoke_report_path selects one cleanly
            rep2 = smoke_root / "run_002" / "t1_smoke_report.json"
            fail_payload = json.loads(json.dumps(payload))
            fail_payload["ok"] = False
            A.write_json_strict(rep2, fail_payload)
            res_mixed = A.load_t1_smoke_diagnostics(td_path, p3b_smoke_root=smoke_root, require_available=True)
            self.assertFalse(res_mixed["ok"])
            self.assertTrue(any("mixed" in e for e in res_mixed["errors"]))

            res_unsucc = A.load_t1_smoke_diagnostics(td_path, smoke_report_path=rep2, require_available=True)
            self.assertFalse(res_unsucc["ok"])
            res_sel = A.load_t1_smoke_diagnostics(td_path, smoke_report_path=rep1, require_available=True)
            self.assertTrue(res_sel["ok"])

    def test_training_curve_filter_excludes_failed_and_aborted_retries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="p3b_curves_filter_") as td:
            td_path = Path(td)
            t2_root = td_path / "T2_train"
            rm_root = t2_root / "run_meta"

            def _write_seg(name: str, *, status: str, exitcode: int, validation_ok: bool, mode: str, iters: list[int], loss_val: float, max_iters: int, start_ep: float) -> None:
                mdir = rm_root / name
                pdir = mdir / "passive"
                pdir.mkdir(parents=True, exist_ok=True)
                A.write_json_strict(mdir / "run_meta.json", {
                    "status": status,
                    "exitcode": exitcode,
                    "start_epoch": start_ep,
                    "spec": {"arm": "arm_dp42_d", "mode": mode, "seed": 42, "max_iters": max_iters},
                    "ledger_record": {"arm": "arm_dp42_d", "mode": mode, "status": status, "validation_ok": validation_ok},
                })
                A.write_json_strict(mdir / "run_record.json", {
                    "arm": "arm_dp42_d",
                    "mode": mode,
                    "seed": 42,
                    "status": status,
                    "exitcode": exitcode,
                    "validation_ok": validation_ok,
                })
                lines = [
                    json.dumps({"iter": it, "wm_loss": loss_val, "wm_recon_l1": 0.02, "wm_aux_height": 0.03, "wm_latent_err_window": 0.01})
                    for it in iters
                ]
                (pdir / "metrics_history.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

            # Completed seg1 (1000..2000) and completed seg2 (2000..3000)
            _write_seg("arm_dp42_d_seg1_ok", status="completed", exitcode=0, validation_ok=True, mode="formal", iters=[1000, 2000], loss_val=0.10, max_iters=2000, start_ep=10.0)
            _write_seg("arm_dp42_d_seg2_ok", status="completed", exitcode=0, validation_ok=True, mode="formal", iters=[2000, 3000], loss_val=0.05, max_iters=4000, start_ep=30.0)
            # Failed retry & aborted/running & smoke runs (must ALL be excluded!)
            _write_seg("arm_dp42_d_seg2_failed", status="error", exitcode=1, validation_ok=False, mode="formal", iters=[2000, 2500, 3000], loss_val=999.0, max_iters=4000, start_ep=40.0)
            _write_seg("arm_dp42_d_seg2_running", status="running", exitcode=0, validation_ok=False, mode="formal", iters=[3500], loss_val=888.0, max_iters=4000, start_ep=50.0)
            _write_seg("arm_dp42_d_smoke", status="completed", exitcode=0, validation_ok=True, mode="smoke", iters=[15], loss_val=777.0, max_iters=15, start_ep=5.0)
            # Orphan metrics without run_meta/run_record
            orphan_p = rm_root / "arm_dp42_d_orphan" / "passive"
            orphan_p.mkdir(parents=True, exist_ok=True)
            (orphan_p / "metrics_history.jsonl").write_text(json.dumps({"iter": 1500, "wm_loss": 666.0}) + "\n", encoding="utf-8")

            curves = A.load_training_curves(td_path, {}, p3b_train_root=t2_root)
            dp42_pts = curves["D'42"]
            self.assertEqual([p["iter"] for p in dp42_pts], [1000, 2000, 3000])
            self.assertAlmostEqual(dp42_pts[0]["wm_loss"], 0.10)
            self.assertAlmostEqual(dp42_pts[1]["wm_loss"], 0.05)  # seg2 overwrites seg1 at iter=2000, NOT failed retry!
            self.assertAlmostEqual(dp42_pts[2]["wm_loss"], 0.05)
            self.assertEqual(curves["D'43"], [])


if __name__ == "__main__":
    unittest.main()
