"""Automated tests for E05-I6.1: Metrics v2.0 audit fixes & Activity/Axis-Weighted BC (V4-A/B/C).

Covers all Section 15 mandatory checks:
- Equivalence with original SmoothL1Loss when all weights = 1.0 (value and gradients)
- Axis-only weighting (V4-B), activity-only weighting (V4-A), combined weighting (V4-C)
- Loss normalization invariance, target-only weight dependency (never uses predictions)
- Neutral targets, active targets, boundary |target-center|==0.05, and 100%-neutral batches
- Finite gradients and CUDA AMP FP16
- Invalid configurations (negative, zero, NaN, Inf, bool weights)
- Checkpoints, resume, backward compatibility, and strict selection by UNWEIGHTED val_loss
- Diagnostic-only checkpoints separated from official best.pt
- Phase A bug regressions:
  * Active F1 with zero positive predictions (TP=0, FP=0, FN>0 -> F1=0.0, never None/N/A)
  * Event F1 with zero predicted episodes (n_true>0, n_pred=0 -> F1=0.0, never None/N/A)
  * Action Onset Delay strictly bounded by ±150 ms in primary onset_tolerance mode (no -600 ms!)
  * Interval-overlap diagnostic separated from primary onset-matched metrics
- Aligned comparison (602 and 595 targets) and holdout protection (test/ood locked)
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from neuropilot.bc.evaluation.activity_metrics import (
    ACTIVITY_METRICS_VERSION,
    compute_activity_and_natural_piloting_metrics,
)
from neuropilot.bc.evaluation.compare_bc01_v4 import compare_bc01_v3_vs_v4
from neuropilot.bc.evaluation.event_metrics import (
    EVENT_METRICS_VERSION,
    evaluate_temporal_events,
    extract_axis_episodes,
    match_episodes_one_to_one,
)
from neuropilot.bc.evaluation.metrics import HoldoutProtectedError
from neuropilot.bc.models.cnn import CompactCNN, CompactCNNConfig
from neuropilot.bc.training.config import BCTrainingConfig, load_training_config
from neuropilot.bc.training.losses import (
    ActivityAxisWeightedSmoothL1Loss,
    SmoothL1PerAxisLoss,
    compute_dataset_weighting_diagnostics,
)
from neuropilot.bc.training.trainer import load_checkpoint, train_bc_model

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2"
REAL_SESSIONS_ROOT = REPO_ROOT / "data" / "sessions"
V4_CONFIG_FILES = (
    "bc01_v4a_activity_seed42.json",
    "bc01_v4b_axis_seed42.json",
    "bc01_v4c_combined_seed42.json",
)


class TestPhaseAMetricsAuditV2(unittest.TestCase):
    def test_active_f1_with_zero_positive_predictions_returns_zero_not_none(self) -> None:
        """Reproduces Phase A1 bug: collapsed model (TP=0, FP=0, FN>0) must get F1=0.0, not N/A."""
        # Pitch & roll have active true targets; model predicts exact neutral 0.0 everywhere.
        y_true = np.array([
            [0.80,  0.30,  0.40, -0.50],
            [0.50,  0.00,  0.00,  0.00],
            [0.20, -0.40, -0.30,  0.60],
            [0.50,  0.00,  0.00,  0.00],
        ], dtype=np.float64)
        y_pred = np.array([
            [0.80,  0.30,  0.00,  0.00],  # collapsed on pitch & roll
            [0.50,  0.00,  0.00,  0.00],
            [0.20, -0.40,  0.00,  0.00],
            [0.50,  0.00,  0.00,  0.00],
        ], dtype=np.float64)
        res = compute_activity_and_natural_piloting_metrics(y_true, y_pred)
        self.assertEqual(res["metrics_version"], ACTIVITY_METRICS_VERSION)

        for ax in ("pitch", "roll"):
            a = res["per_axis"][ax]
            self.assertEqual(a["confusion_matrix"], {"tp": 0, "fp": 0, "fn": 2, "tn": 2})
            self.assertIsNone(a["active_precision"])
            self.assertEqual(a["active_recall"], 0.0)
            self.assertEqual(a["active_f1"], 0.0)  # MUST be 0.0, NOT None!
            self.assertEqual(a["denominators"]["f1_denominator"], 2)

        # Macro MUST include all 4 axes: (1.0 + 1.0 + 0.0 + 0.0) / 4 = 0.5 (never inflated to 1.0!)
        mc = res["macro"]
        self.assertEqual(mc["macro_active_f1_n_axes"], 4)
        self.assertEqual(mc["pitch_roll_active_f1_n_axes"], 2)
        self.assertAlmostEqual(mc["macro_active_f1"], 0.5, places=6)
        self.assertAlmostEqual(mc["pitch_roll_active_f1"], 0.0, places=6)

        # Truly undefined case: TP=FP=FN=0 -> F1=None; TP=0, FP>0, FN=0 -> F1=0.0
        yt_zero = np.array([[0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]])
        yp_fp = np.array([[0.5, 0.3, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]])
        res_u = compute_activity_and_natural_piloting_metrics(yt_zero, yp_fp)
        self.assertIsNone(res_u["per_axis"]["pitch"]["active_f1"])  # TP=FP=FN=0
        self.assertEqual(res_u["per_axis"]["yaw"]["active_f1"], 0.0)  # TP=0, FP=1, FN=0
        self.assertIsNone(res_u["per_axis"]["yaw"]["active_recall"])

    def test_event_f1_with_undetected_episodes_and_strict_onset_tolerance_no_600ms_delay(self) -> None:
        """Reproduces Phase A2 & A3 bugs:
        - Undetected episodes (n_true>0, n_pred=0) must give Event F1=0.0, not None.
        - Long predicted episode starting -600 ms earlier than true episode must NOT match under ±150 ms onset tolerance.
        """
        n = 30
        sids = ["s1"] * n
        segs = [0] * n
        caps = [i * 50_000_000 for i in range(n)]  # 50 ms step (20 Hz)

        y_true = np.zeros((n, 4), dtype=np.float64)
        y_pred = np.zeros((n, 4), dtype=np.float64)
        y_true[:, 0] = 0.5
        y_pred[:, 0] = 0.5

        # Throttle: true episode starts at frame 14 (700 ms) through 25;
        # pred episode starts at frame 2 (100 ms) through 25 -> onset diff = -600 ms, yet overlaps heavily!
        y_true[14:26, 0] = 0.90
        y_pred[2:26, 0] = 0.90

        # Yaw: true episode at frames 10..15 (500 ms); pred starts at frame 12 (600 ms) -> +100 ms (valid <= 150 ms!)
        y_true[10:16, 1] = 0.40
        y_pred[12:17, 1] = 0.35

        # Pitch & Roll: true episodes exist, model predicts ZERO active episodes (collapsed!)
        y_true[5:9, 2] = 0.50
        y_true[18:22, 3] = -0.50

        ev = evaluate_temporal_events(
            y_true, y_pred, session_ids=sids, segment_ids=segs, capture_ns=caps, tolerance_ms=150.0
        )
        self.assertEqual(ev["metrics_version"], EVENT_METRICS_VERSION)
        self.assertEqual(ev["matching_mode"], "onset_tolerance")

        # 1. Throttle: -600 ms onset diff MUST NOT match in primary ±150 ms onset mode!
        th = ev["per_axis"]["throttle"]
        self.assertEqual(th["matched_episodes"], 0)
        self.assertEqual(th["event_f1"], 0.0)
        self.assertIsNone(th["onset_delay_ms"]["mean"])
        # Separately, interval_overlap_diagnostic DOES match it and clearly labels the -600 ms difference!
        self.assertEqual(th["interval_overlap_diagnostic"]["matched_episodes"], 1)
        self.assertAlmostEqual(th["interval_overlap_diagnostic"]["onset_delay_mean_ms"], -600.0, places=3)

        # 2. Yaw: +100 ms onset diff IS within ±150 ms -> matched with exact +100 ms delay!
        yw = ev["per_axis"]["yaw"]
        self.assertEqual(yw["matched_episodes"], 1)
        self.assertAlmostEqual(yw["event_f1"], 1.0, places=6)
        self.assertAlmostEqual(yw["onset_delay_ms"]["mean"], 100.0, places=3)
        self.assertTrue(yw["onset_delay_ms"]["within_onset_tolerance"])
        self.assertLessEqual(yw["onset_delay_ms"]["max_abs_ms"], 150.0)

        # 3. Pitch & Roll: n_true=1, n_pred=0 -> Event F1 = 0.0 (NOT None!), Precision=None, Recall=0.0
        for ax in ("pitch", "roll"):
            ax_ev = ev["per_axis"][ax]
            self.assertEqual(ax_ev["n_true_episodes"], 1)
            self.assertEqual(ax_ev["n_pred_episodes"], 0)
            self.assertEqual(ax_ev["missed_episodes"], 1)
            self.assertIsNone(ax_ev["event_precision"])
            self.assertEqual(ax_ev["event_recall"], 0.0)
            self.assertEqual(ax_ev["event_f1"], 0.0)

        # 4. Macro includes all 4 axes: (0 + 1 + 0 + 0) / 4 = 0.25
        self.assertEqual(ev["macro"]["macro_event_f1_n_axes"], 4)
        self.assertAlmostEqual(ev["macro"]["macro_event_f1"], 0.25, places=6)
        self.assertAlmostEqual(ev["macro"]["pitch_roll_event_f1"], 0.0, places=6)

        # Direct boundary check: exactly ±150 ms matches; ±200 ms does NOT match
        g = extract_axis_episodes(y_true[:, 1], axis="yaw", session_ids=sids, segment_ids=segs, capture_ns=caps)
        yp_150 = np.zeros(n)
        yp_150[13:18] = 0.4  # +150 ms exactly
        p150 = extract_axis_episodes(yp_150, axis="yaw", session_ids=sids, segment_ids=segs, capture_ns=caps)
        m150 = match_episodes_one_to_one(g, p150, tolerance_ms=150.0, matching_mode="onset_tolerance")
        self.assertEqual(m150["matched_episodes"], 1)
        self.assertAlmostEqual(m150["onset_delay_ms"]["mean"], 150.0, places=3)

        yp_200 = np.zeros(n)
        yp_200[14:19] = 0.4  # +200 ms -> outside ±150 ms
        p200 = extract_axis_episodes(yp_200, axis="yaw", session_ids=sids, segment_ids=segs, capture_ns=caps)
        m200 = match_episodes_one_to_one(g, p200, tolerance_ms=150.0, matching_mode="onset_tolerance")
        self.assertEqual(m200["matched_episodes"], 0)


class TestActivityAxisWeightedSmoothL1Loss(unittest.TestCase):
    def test_exact_equivalence_with_original_smooth_l1_when_all_weights_one(self) -> None:
        torch.manual_seed(42)
        preds = torch.randn(16, 4, requires_grad=True)
        preds_ref = preds.detach().clone().requires_grad_(True)
        targets = torch.rand(16, 4)
        targets[:, 1:] = targets[:, 1:] * 2.0 - 1.0

        loss_fn = ActivityAxisWeightedSmoothL1Loss(
            beta=0.10, axis_weights=(1.0, 1.0, 1.0, 1.0), active_weight=1.0, neutral_weight=1.0
        )
        det = loss_fn.compute_detailed(preds, targets)
        ref = F.smooth_l1_loss(preds_ref, targets, beta=0.10, reduction="mean")

        self.assertAlmostEqual(float(det["weighted_loss"].item()), float(ref.item()), places=6)
        self.assertAlmostEqual(float(det["unweighted_loss"].item()), float(ref.item()), places=6)

        det["weighted_loss"].backward()
        ref.backward()
        self.assertTrue(torch.allclose(preds.grad, preds_ref.grad, atol=1e-6))

    def test_v4a_v4b_v4c_exact_math_normalization_and_target_only_dependency(self) -> None:
        # Row 0: throttle=0.54 (NEUTRAL), yaw=0.05 (exact boundary -> NEUTRAL), pitch=0.30 (ACTIVE), roll=-0.20 (ACTIVE)
        # Row 1: throttle=0.80 (ACTIVE), yaw=-0.40 (ACTIVE), pitch=0.00 (NEUTRAL), roll=0.02 (NEUTRAL)
        targets = torch.tensor([
            [0.54,  0.05,  0.30, -0.20],
            [0.80, -0.40,  0.00,  0.02],
        ], dtype=torch.float32)
        preds_a = torch.tensor([
            [0.50,  0.00,  0.00,  0.00],
            [0.60,  0.00,  0.10, -0.10],
        ], dtype=torch.float32, requires_grad=True)
        preds_b = torch.tensor([
            [0.95, -0.90,  0.90,  0.90],
            [0.10,  0.90, -0.90,  0.90],
        ], dtype=torch.float32)

        elem = F.smooth_l1_loss(preds_a.detach(), targets, beta=0.10, reduction="none")
        active_expected = torch.tensor([
            [False, False, True, True],
            [True, True, False, False],
        ])

        for aw, act_w, neu_w in (
            ((1.0, 1.0, 1.0, 1.0), 3.0, 1.0),  # V4-A
            ((1.0, 1.0, 2.0, 2.0), 1.0, 1.0),  # V4-B
            ((1.0, 1.0, 2.0, 2.0), 3.0, 1.0),  # V4-C
        ):
            fn = SmoothL1PerAxisLoss(beta=0.10, axis_weights=aw, active_weight=act_w, neutral_weight=neu_w)
            w1, act1 = fn.compute_weights(targets)
            self.assertTrue(torch.equal(act1, active_expected))

            # Changing predictions must NOT change computed weights
            det_a = fn.compute_detailed(preds_a, targets)
            det_b = fn.compute_detailed(preds_b, targets)
            self.assertAlmostEqual(det_a["weight_sum"], det_b["weight_sum"], places=6)

            expected_w = torch.tensor(aw).view(1, 4) * torch.where(active_expected, act_w, neu_w)
            expected_loss = float((expected_w * elem).sum() / expected_w.sum())
            self.assertAlmostEqual(float(det_a["weighted_loss"].item()), expected_loss, places=6)

            # Scale invariance: multiplying all axis weights by 5.0 yields identical normalized loss
            fn_scaled = SmoothL1PerAxisLoss(
                beta=0.10, axis_weights=tuple(5.0 * x for x in aw), active_weight=act_w, neutral_weight=neu_w
            )
            self.assertAlmostEqual(
                float(fn_scaled.compute_detailed(preds_a, targets)["weighted_loss"].item()),
                expected_loss,
                places=6,
            )

    def test_all_neutral_batch_finite_gradients_and_amp_fp16(self) -> None:
        targets = torch.tensor([[0.50, 0.0, 0.0, 0.0], [0.52, -0.02, 0.01, -0.03]], dtype=torch.float32)
        preds = torch.tensor([[0.60, 0.1, -0.2, 0.3], [0.40, -0.1, 0.1, -0.1]], dtype=torch.float32, requires_grad=True)
        fn = SmoothL1PerAxisLoss(beta=0.10, axis_weights=(1.0, 1.0, 2.0, 2.0), active_weight=3.0, neutral_weight=1.0)
        det = fn.compute_detailed(preds, targets)
        self.assertTrue(torch.isfinite(det["weighted_loss"]))
        det["weighted_loss"].backward()
        self.assertTrue(torch.isfinite(preds.grad).all())

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            m = CompactCNN(CompactCNNConfig()).to(dev).train()
            x = torch.randn(4, 3, 126, 224, device=dev)
            t = torch.tensor([
                [0.50, 0.0, 0.0, 0.0],
                [0.90, 0.5, -0.6, 0.7],
                [0.50, 0.0, 0.0, 0.0],
                [0.10, -0.3, 0.2, -0.4],
            ], device=dev)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                out = m(x)
                d = fn.compute_detailed(out, t)
            self.assertTrue(torch.isfinite(d["weighted_loss"]))
            d["weighted_loss"].backward()
            for p in m.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_invalid_weight_configs_rejected(self) -> None:
        for bad in (-1.0, 0.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                SmoothL1PerAxisLoss(active_weight=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                SmoothL1PerAxisLoss(neutral_weight=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                SmoothL1PerAxisLoss(axis_weights=(1.0, 1.0, bad, 1.0))  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                BCTrainingConfig(active_weight=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SmoothL1PerAxisLoss(active_threshold=-0.01)
        with self.assertRaises(ValueError):
            BCTrainingConfig(active_threshold=-0.01)

    def test_dataset_weighting_diagnostics_sum_to_one(self) -> None:
        y = np.array([
            [0.8, 0.2, 0.5, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, -0.4],
        ])
        d = compute_dataset_weighting_diagnostics(y, axis_weights=(1, 1, 2, 2), active_weight=3.0, neutral_weight=1.0)
        share_sum = sum(d["per_axis"][ax]["effective_weight_share_of_objective"] for ax in ("throttle", "yaw", "pitch", "roll"))
        self.assertAlmostEqual(share_sum, 1.0, places=5)
        self.assertAlmostEqual(
            d["overall"]["effective_active_weight_share"] + d["overall"]["effective_neutral_weight_share"],
            1.0,
            places=5,
        )


class TestV4ConfigsSelectionResumeAndComparison(unittest.TestCase):
    def test_official_v4_json_configs_preserve_v3_hyperparameters(self) -> None:
        v3 = load_training_config(REPO_ROOT / "configs" / "bc" / "bc01_v3_full_seed42.json")
        expected = {
            "bc01_v4a_activity_seed42.json": ((1.0, 1.0, 1.0, 1.0), 3.0, 1.0),
            "bc01_v4b_axis_seed42.json": ((1.0, 1.0, 2.0, 2.0), 1.0, 1.0),
            "bc01_v4c_combined_seed42.json": ((1.0, 1.0, 2.0, 2.0), 3.0, 1.0),
        }
        for fname, (aw, act_w, neu_w) in expected.items():
            cfg = load_training_config(REPO_ROOT / "configs" / "bc" / fname)
            self.assertEqual(cfg.experiment_id, "BC-01")
            self.assertEqual(cfg.model, v3.model)
            self.assertEqual(cfg.snapshot_dir, v3.snapshot_dir)
            self.assertEqual(cfg.seed, 42)
            self.assertEqual(cfg.batch_size, 64)
            self.assertEqual(cfg.lr, v3.lr)
            self.assertEqual(cfg.weight_decay, v3.weight_decay)
            self.assertEqual(cfg.smooth_l1_beta, 0.1)
            self.assertEqual(cfg.selection_metric, "val_loss")
            self.assertEqual(cfg.axis_weights, aw)
            self.assertEqual(cfg.active_weight, act_w)
            self.assertEqual(cfg.neutral_weight, neu_w)

    def test_unweighted_val_loss_selection_diagnostic_checkpoints_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            v4c = load_training_config(REPO_ROOT / "configs" / "bc" / "bc01_v4c_combined_seed42.json")
            smoke_cfg = replace(
                v4c,
                snapshot_dir=str(V3_SNAPSHOT),
                sessions_root=str(REAL_SESSIONS_ROOT),
                models_root=str(tmp / "models"),
                experiments_root=str(tmp / "experiments"),
                device="cpu",
                amp=False,
                batch_size=8,
                num_workers=0,
                persistent_workers=False,
                epochs=1,
            )
            res1 = train_bc_model(smoke_cfg, run_id="v4c_smoke", enable_ansi=False, max_train_batches=2, max_val_batches=2)
            self.assertEqual(res1.status, "completed")

            # Verify official best.pt is selected by UNWEIGHTED val_loss, NOT weighted val_loss!
            row1 = res1.history[0]
            self.assertAlmostEqual(res1.best_val_loss, row1["val_unweighted_loss"], places=5)
            self.assertNotAlmostEqual(row1["val_unweighted_loss"], row1["val_weighted_loss"], places=4)
            self.assertEqual(res1.run_state["checkpoints"]["best.pt"]["selection_criterion"], "val_unweighted_loss")

            # Verify diagnostic checkpoints exist and are explicitly marked diagnostic_only=True, auto_selected=False
            diag_w = res1.model_dir / "diagnostic_best_weighted_loss.pt"
            diag_a = res1.model_dir / "diagnostic_best_active_mae.pt"
            self.assertTrue(diag_w.is_file())
            self.assertTrue(diag_a.is_file())
            cw = load_checkpoint(diag_w, map_location="cpu")
            ca = load_checkpoint(diag_a, map_location="cpu")
            self.assertTrue(cw["diagnostic_only"])
            self.assertFalse(cw["auto_selected"])
            self.assertTrue(ca["diagnostic_only"])
            self.assertFalse(ca["auto_selected"])

            # Verify weighting diagnostics & loss contributions persisted
            self.assertTrue((res1.model_dir / "loss_weighting_diagnostics.json").is_file())
            self.assertTrue((res1.experiment_dir / "loss_contributions.json").is_file())

            # Resume to epoch 2 cleanly
            res2 = train_bc_model(
                replace(smoke_cfg, epochs=2),
                resume_from=res1.last_checkpoint_path,
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            self.assertEqual(res2.epochs_completed, 2)
            self.assertEqual(len(res2.history), 2)

    def test_v3_vs_v4_comparator_aligned_602_595_and_holdout_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            experiments = tmp / "experiments"
            inputs = dict(snapshot_dir=V3_SNAPSHOT, sessions_root=REAL_SESSIONS_ROOT,
                          experiments_bc01_dir=experiments, models_bc01_dir=tmp / "models")
            axes = ("throttle", "yaw", "pitch", "roll")
            keys = ["session_id", "map", "segment_id", "frame_id", "capture_ns"]
            val = pq.read_table(V3_SNAPSHOT / "index.parquet", columns=[*keys, *axes],
                                filters=[("split", "=", "val")])
            # Deterministic stand-ins for predictions, keyed to the actual validation targets.
            predictions = val.select(keys)
            for axis in axes:
                predictions = predictions.append_column(f"y_true_{axis}", val[axis])
                predictions = predictions.append_column(f"y_pred_{axis}", val[axis])

            def add_run(run_id):
                run = experiments / run_id
                run.mkdir(parents=True)
                (run / "run_state.json").write_text(json.dumps({"status": "completed", "promotable": True}))
                pq.write_table(predictions, run / "predictions.parquet")

            add_run("bc01_v3_full_seed42")
            scenarios = [
                ([], ["V3"], ["V4-A", "V4-B", "V4-C"]),
                (["bc01_v4a_activity_seed42", "bc01_v4c_combined_seed42"], ["V3", "V4-A", "V4-C"], ["V4-B"]),
                (["bc01_v4b_axis_seed42"], ["V3", "V4-A", "V4-B", "V4-C"], []),
            ]
            for additions, available, pending in scenarios:
                with self.subTest(available=available):
                    for run_id in additions:
                        add_run(run_id)
                    out = tmp / f"comparison_{len(available)}"
                    comp = compare_bc01_v3_vs_v4(**inputs, output_dir=out, eval_split="val")
                    self.assertEqual(comp["available_variants"], available)
                    self.assertEqual(comp["pending_variants"], pending)
                    self.assertEqual(comp["full_eval_n_samples"], 602)
                    self.assertEqual(comp["aligned_eval_n_samples"], 595)
                    for variant in available:
                        result = comp["results_by_variant"][variant]
                        self.assertEqual(result["full_602"]["n_samples"], 602)
                        self.assertEqual(result["aligned_595"]["n_samples"], 595)
                    self.assertTrue((out / "bc01_v3_vs_v4_comparison.md").is_file())
                    self.assertTrue((out / "v3_vs_v4_summary.csv").is_file())

            for locked in ("test", "ood"):
                out = tmp / f"blocked_{locked}"
                with self.assertRaises(HoldoutProtectedError):
                    compare_bc01_v3_vs_v4(**inputs, output_dir=out, eval_split=locked)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
