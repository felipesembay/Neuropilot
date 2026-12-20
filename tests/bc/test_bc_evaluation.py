"""Automated tests for E05-I3 statistical baselines, evaluation framework, and runtime guards.

Covers:
- Exact Mean and Median computation on train only (zero leakage between splits)
- Causal Persistence baseline (no future observations, never crosses segments or sessions,
  excludes first observation of every segment)
- Hand-verified metric calculations (MAE, MSE, RMSE, Bias=pred-true, R^2, Pearson r,
  Active-MAE/RMSE, Neutral-MAE, Direction Agreement, range-normalized NMAE/NRMSE)
- Undefined correlations recorded as None (never artificial 0.0)
- Empty subsets / empty active subsets returning None gracefully
- Reproducible ablation (`full_train` vs `no_i5_d_freeflight`) without modifying snapshot
- Holdout protection (`test` and `ood` blocked by default)
- Runtime snapshot guard detecting concurrent session locks, incomplete markers, or mid-run edits
- Preservation of real data integrity
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from neuropilot.bc.evaluation.baselines import (
    MeanBaseline,
    MedianBaseline,
    NeutralBaseline,
    PersistenceBaseline,
)
from neuropilot.bc.evaluation.metrics import (
    AXIS_CENTERS,
    AXIS_SPANS,
    HoldoutProtectedError,
    compute_axis_metrics,
    enforce_split_access,
    evaluate_predictions,
)
from neuropilot.bc.manifest import SnapshotStaleOrRevokedError
from neuropilot.bc.snapshot import (
    SnapshotIntegrityError,
    verified_snapshot_guard,
)
from neuropilot.recorder import session_guard as guard

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"
)
REAL_SESSIONS_ROOT = REPO_ROOT / "data" / "sessions"


class TestEvaluationMetricsHandVerified(unittest.TestCase):
    def test_hand_verified_metrics_and_bias_sign_and_range_normalization(self) -> None:
        # Axis: throttle (center=0.5, span=1.0, active iff |y - 0.5| > 0.05)
        # y_true = [0.50 (neutral), 0.70 (active, +), 0.30 (active, -), 0.90 (active, +)]
        # y_pred = [0.50 (0),       0.80 (+),         0.40 (-),         0.60 (+)]
        # diff = y_pred - y_true = [0.0, +0.1, +0.1, -0.3]
        yt = np.array([0.50, 0.70, 0.30, 0.90], dtype=np.float64)
        yp = np.array([0.50, 0.80, 0.40, 0.60], dtype=np.float64)

        m = compute_axis_metrics(yt, yp, "throttle")
        self.assertEqual(m["n_samples"], 4)
        self.assertAlmostEqual(m["mae"], (0.0 + 0.1 + 0.1 + 0.3) / 4.0, places=9)
        self.assertAlmostEqual(m["mse"], (0.0 + 0.01 + 0.01 + 0.09) / 4.0, places=9)
        self.assertAlmostEqual(m["rmse"], math.sqrt(0.11 / 4.0), places=9)
        # Bias = mean(y_pred - y_true) = (0.0 + 0.1 + 0.1 - 0.3) / 4 = -0.025
        self.assertAlmostEqual(m["bias"], -0.025, places=9)
        # Active samples: indices 1, 2, 3 -> abs_diff = [0.1, 0.1, 0.3]
        self.assertEqual(m["active_count"], 3)
        self.assertEqual(m["neutral_count"], 1)
        self.assertAlmostEqual(m["active_mae"], (0.1 + 0.1 + 0.3) / 3.0, places=9)
        self.assertAlmostEqual(m["active_rmse"], math.sqrt((0.01 + 0.01 + 0.09) / 3.0), places=9)
        self.assertAlmostEqual(m["neutral_mae"], 0.0, places=9)
        # Direction agreement relative to 0.5: signs match on all 4 samples (0==0, +==+, -==-, +==+)
        self.assertAlmostEqual(m["direction_agreement"], 1.0, places=9)
        self.assertAlmostEqual(m["direction_agreement_active"], 1.0, places=9)
        # Range-normalized for throttle (span=1.0)
        self.assertAlmostEqual(m["nmae"], m["mae"] / 1.0, places=9)
        self.assertAlmostEqual(m["nrmse"], m["rmse"] / 1.0, places=9)

        # Now check bipolar axis normalization (yaw span=2.0)
        yt_y = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        yp_y = np.array([-0.3, 0.0, 0.3], dtype=np.float64)
        my = compute_axis_metrics(yt_y, yp_y, "yaw")
        self.assertEqual(AXIS_SPANS["yaw"], 2.0)
        self.assertAlmostEqual(my["mae"], 0.4 / 3.0, places=9)
        self.assertAlmostEqual(my["nmae"], my["mae"] / 2.0, places=9)
        self.assertAlmostEqual(my["nrmse"], my["rmse"] / 2.0, places=9)
        self.assertAlmostEqual(my["pearson_r"], 1.0, places=9)
        self.assertAlmostEqual(my["r2"], 1.0 - (0.08 / 0.5), places=9)

    def test_constant_predictions_return_none_for_pearson_r_not_zero(self) -> None:
        yt = np.array([0.2, 0.5, 0.8, 1.0], dtype=np.float64)
        yp = np.array([0.7, 0.7, 0.7, 0.7], dtype=np.float64)
        m = compute_axis_metrics(yt, yp, "throttle")
        self.assertIsNone(m["pearson_r"])
        self.assertIsNotNone(m["r2"])

    def test_empty_and_empty_active_subsets_return_none(self) -> None:
        m_empty = compute_axis_metrics(np.array([]), np.array([]), "pitch")
        self.assertEqual(m_empty["n_samples"], 0)
        self.assertIsNone(m_empty["mae"])
        self.assertIsNone(m_empty["rmse"])
        self.assertIsNone(m_empty["pearson_r"])
        self.assertIsNone(m_empty["active_mae"])

        # All neutral samples (within +-0.05 of 0.0) -> active_count == 0
        yt_neu = np.array([-0.02, 0.0, 0.04, -0.05], dtype=np.float64)
        yp_neu = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        m_neu = compute_axis_metrics(yt_neu, yp_neu, "roll")
        self.assertEqual(m_neu["active_count"], 0)
        self.assertIsNone(m_neu["active_mae"])
        self.assertIsNone(m_neu["active_rmse"])
        self.assertIsNone(m_neu["active_nmae"])
        self.assertIsNone(m_neu["direction_agreement_active"])
        self.assertEqual(m_neu["neutral_count"], 4)
        self.assertIsNotNone(m_neu["neutral_mae"])


class TestStatisticalBaselinesAndHoldoutGuard(unittest.TestCase):
    def test_mean_and_median_fit_exclusively_on_train_without_leakage(self) -> None:
        y_train = np.array([
            [0.2, -0.5, 0.0, 0.1],
            [0.8, 0.5, 0.0, 0.1],
            [0.8, 0.5, 0.9, -0.8],
        ], dtype=np.float64)
        b_mean = MeanBaseline().fit(y_train)
        b_med = MedianBaseline().fit(y_train)
        b_neu = NeutralBaseline().fit(y_train)

        np.testing.assert_allclose(b_mean.predict(2)[0], [0.6, 0.5 / 3.0, 0.3, -0.2], atol=1e-9)
        np.testing.assert_allclose(b_med.predict(2)[0], [0.8, 0.5, 0.0, 0.1], atol=1e-9)
        np.testing.assert_allclose(b_neu.predict(2)[0], [0.5, 0.0, 0.0, 0.0], atol=1e-9)

    def test_persistence_is_strictly_causal_and_never_crosses_segments_or_sessions(self) -> None:
        # Session A seg 0: 3 frames; Session A seg 1 (after cut): 2 frames; Session B seg 0: 1 frame (excluded!)
        y = np.array([
            [0.1, 0.0, 0.0, 0.0],  # A, seg 0, t=100 (first of seg -> excluded)
            [0.2, 0.1, 0.0, 0.0],  # A, seg 0, t=200 (pred should be 0.1)
            [0.3, 0.2, 0.0, 0.0],  # A, seg 0, t=300 (pred should be 0.2)
            [0.9, -0.5, 0.0, 0.0], # A, seg 1, t=900 (first of seg -> excluded, must NOT use 0.3!)
            [0.8, -0.4, 0.0, 0.0], # A, seg 1, t=1000 (pred should be 0.9)
            [0.5, 0.5, 0.0, 0.0],  # B, seg 0, t=100 (single-frame seg -> 0 pairs)
        ], dtype=np.float64)
        sids = ["A", "A", "A", "A", "A", "B"]
        segs = [0, 0, 0, 1, 1, 0]
        caps = [100, 200, 300, 900, 1000, 100]

        pers = PersistenceBaseline()
        idx, yt_al, yp_al = pers.predict_aligned(y, session_ids=sids, segment_ids=segs, capture_ns=caps)
        self.assertEqual(idx.tolist(), [1, 2, 4])
        np.testing.assert_allclose(yt_al[:, 0], [0.2, 0.3, 0.8])
        np.testing.assert_allclose(yp_al[:, 0], [0.1, 0.2, 0.9])

    def test_holdout_protection_blocks_test_and_ood_by_default(self) -> None:
        enforce_split_access("val")
        enforce_split_access("train")
        with self.assertRaises(HoldoutProtectedError):
            enforce_split_access("test")
        with self.assertRaises(HoldoutProtectedError):
            enforce_split_access("ood")
        # Explicit opt-in succeeds (for E05-I7 only)
        enforce_split_access("test", allow_holdout_eval=True)
        enforce_split_access("ood", allow_holdout_eval=True)

    def test_evaluate_predictions_by_session_and_by_map(self) -> None:
        yt = np.array([
            [0.8, 0.2, 0.0, 0.0],
            [0.6, -0.2, 0.1, 0.0],
            [0.7, 0.0, -0.1, 0.2],
        ], dtype=np.float64)
        yp = np.array([
            [0.7, 0.1, 0.0, 0.0],
            [0.7, 0.1, 0.0, 0.0],
            [0.7, 0.1, 0.0, 0.0],
        ], dtype=np.float64)
        res = evaluate_predictions(
            yt, yp, session_ids=["s1", "s1", "s2"], maps=["freestyle", "freestyle", "warehouse"]
        )
        self.assertEqual(set(res["by_session"].keys()), {"s1", "s2"})
        self.assertEqual(set(res["by_map"].keys()), {"freestyle", "warehouse"})
        self.assertEqual(res["by_session"]["s1"]["macro"]["n_samples"], 2)
        self.assertEqual(res["by_session"]["s2"]["macro"]["n_samples"], 1)


class TestRuntimeGuardAndAblationReproducibility(unittest.TestCase):
    @unittest.skipUnless(OFFICIAL_SNAPSHOT.is_dir(), "Official BC snapshot not present")
    def test_reproducible_ablation_on_official_snapshot_without_modifying_snapshot(self) -> None:
        from scripts.run_bc_baselines import run_baselines

        with tempfile.TemporaryDirectory(prefix="neuropilot_bc00_ablation_") as tmp:
            exp_root = Path(tmp)
            r1 = run_baselines(
                config_path=REPO_ROOT / "configs" / "bc" / "experiment_v0.json",
                snapshot_dir=OFFICIAL_SNAPSHOT,
                experiments_root=exp_root,
                eval_split="val",
                run_id="run_a",
            )
            r2 = run_baselines(
                config_path=REPO_ROOT / "configs" / "bc" / "experiment_v0.json",
                snapshot_dir=OFFICIAL_SNAPSHOT,
                experiments_root=exp_root,
                eval_split="val",
                run_id="run_b",
            )
            m1 = json.loads((r1 / "metrics.json").read_text(encoding="utf-8"))
            m2 = json.loads((r2 / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(m1["regimes"], m2["regimes"])
            self.assertEqual(m1["regimes"]["full_train"]["train_samples"], 7207)
            self.assertEqual(m1["regimes"]["no_i5_d_freeflight"]["train_samples"], 6004)
            self.assertNotIn("i5_d_freeflight", m1["regimes"]["no_i5_d_freeflight"]["train_sessions"])
            # Refuses overwriting existing run_id
            with self.assertRaises(FileExistsError):
                run_baselines(
                    config_path=REPO_ROOT / "configs" / "bc" / "experiment_v0.json",
                    snapshot_dir=OFFICIAL_SNAPSHOT,
                    experiments_root=exp_root,
                    eval_split="val",
                    run_id="run_a",
                )

    @unittest.skipUnless(OFFICIAL_SNAPSHOT.is_dir(), "Official BC snapshot not present")
    def test_runtime_snapshot_guard_detects_midrun_tampering_and_concurrent_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_rt_guard_") as tmp:
            tmp_path = Path(tmp)
            snap_copy = tmp_path / "snap"
            shutil.copytree(OFFICIAL_SNAPSHOT, snap_copy)
            sess_copy = tmp_path / "sessions"
            sess_copy.mkdir()
            for sid in ("demo_002_freestyle", "i5_d_freeflight", "i5_c_controlled", "20261214-161027", "20261213-162128"):
                shutil.copytree(REAL_SESSIONS_ROOT / sid, sess_copy / sid)

            # 1. Mid-run snapshot modification is caught on exit
            with self.assertRaises(SnapshotIntegrityError):
                with verified_snapshot_guard(snap_copy, sessions_root=sess_copy) as (_m, _chk):
                    (snap_copy / "extra_unexpected_file.txt").write_text("tamper", encoding="utf-8")
            (snap_copy / "extra_unexpected_file.txt").unlink()

            # 2. Concurrent exclusive lock on a source session is caught immediately
            with guard.session_lock(sess_copy / "i5_c_controlled", read=False):
                with self.assertRaises(SnapshotStaleOrRevokedError):
                    with verified_snapshot_guard(snap_copy, sessions_root=sess_copy):
                        pass

            # 3. Incomplete curation marker on source session is caught immediately
            marker = sess_copy / "i5_c_controlled" / guard.CURATION
            marker.write_text("", encoding="utf-8")
            try:
                with self.assertRaises(SnapshotStaleOrRevokedError):
                    with verified_snapshot_guard(snap_copy, sessions_root=sess_copy):
                        pass
            finally:
                marker.unlink()


if __name__ == "__main__":
    unittest.main()
