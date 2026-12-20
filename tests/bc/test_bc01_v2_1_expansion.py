"""Automated tests for E05-I4.1 BC-01 V2.1 incremental dataset expansion and V1 vs V2.1 comparison.

Authorized tests only (no full experimental training):
- Mutually exclusive throttle bands (exact boundary coverage, zero double-counting)
- Intrasegment first differences, autocorrelation, cross-correlation, and pulse stats
- Official V2.1 snapshot integrity, V1 snapshot preservation, distinct train-only normalizations,
  zero cross-split provenance leakage, and exclusion of ineligible/non-Freestyle sessions
- V2.1 JSON configs identical in architecture/hyperparameters to V1
- Minimal 2-batch smoke test verifying optimizer_steps_to_best, batches_per_epoch, peak_ram_rss_mib,
  V2.1 baseline recalculation, holdout protection, and compare_v1_vs_v2_1 report/plot generation
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pyarrow.parquet as pq
import torch

from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint
from neuropilot.bc.evaluation.compare_versions import compare_v1_vs_v2_1
from neuropilot.bc.evaluation.dataset_comparison import (
    THROTTLE_BAND_LABELS,
    analyze_command_population,
    assign_throttle_band_indices,
)
from neuropilot.bc.evaluation.metrics import HoldoutProtectedError
from neuropilot.bc.snapshot import load_and_verify_snapshot
from neuropilot.bc.training.config import load_training_config
from neuropilot.bc.training.trainer import train_bc_model

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"
V2_1_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f"
REAL_SESSIONS = REPO_ROOT / "data" / "sessions"


class TestThrottleBandsAndTemporalAnalytics(unittest.TestCase):
    def test_mutually_exclusive_throttle_bands_boundaries_zero_double_counting(self) -> None:
        boundary_vals = np.array([0.0, 0.05, 0.050001, 0.249999, 0.25, 0.449999, 0.45, 0.50, 0.55, 0.550001, 0.749999, 0.75, 0.949999, 0.95, 1.0])
        idxs = assign_throttle_band_indices(boundary_vals)
        self.assertEqual(idxs.tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6])

        # Full population sum must equal N exactly
        rng = np.random.default_rng(7)
        random_vals = np.concatenate([boundary_vals, rng.uniform(0.0, 1.0, size=500)])
        targets = np.zeros((random_vals.size, 4), dtype=np.float64)
        targets[:, 0] = random_vals
        caps = np.arange(random_vals.size, dtype=np.int64) * 50_000_000
        res = analyze_command_population(
            targets,
            session_ids=["s1"] * random_vals.size,
            segment_ids=[0] * random_vals.size,
            capture_ns=caps,
        )
        total_band_count = sum(res["throttle_bands"][k]["count"] for k in THROTTLE_BAND_LABELS)
        self.assertEqual(total_band_count, random_vals.size)

    def test_intrasegment_transitions_pulses_and_crosscorr_do_not_cross_segments(self) -> None:
        # Two segments: seg 0 has 3 samples at low throttle (0.0), seg 1 has 3 samples at high throttle (1.0).
        # Because they are in different segments, there must be ZERO inter-band transitions between them!
        targets = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.5, 0.0],
            [1.0, 0.0, 0.5, 0.0],
            [1.0, 0.0, 0.5, 0.0],
        ], dtype=np.float64)
        res = analyze_command_population(
            targets,
            session_ids=["s1", "s1", "s1", "s1", "s1", "s1"],
            segment_ids=[0, 0, 0, 1, 1, 1],
            capture_ns=np.array([0, 50_000_000, 100_000_000, 500_000_000, 550_000_000, 600_000_000], dtype=np.int64),
        )
        self.assertEqual(res["n_segments"], 2)
        self.assertEqual(res["throttle_band_transitions"]["band_change_count"], 0)
        self.assertEqual(res["throttle_pulses"]["low_le_0_05"]["pulse_count"], 1)
        self.assertEqual(res["throttle_pulses"]["high_sat_ge_0_95"]["pulse_count"], 1)


@unittest.skipUnless(V1_SNAPSHOT.is_dir() and V2_1_SNAPSHOT.is_dir(), "V1 and V2.1 snapshots required")
class TestV21SnapshotConfigsAndComparisonSmoke(unittest.TestCase):
    def test_v1_preserved_and_v2_1_snapshot_verified_with_separate_normalization(self) -> None:
        m1 = load_and_verify_snapshot(V1_SNAPSHOT, sessions_root=REAL_SESSIONS, verify_source_eligibility=True)
        m2 = load_and_verify_snapshot(V2_1_SNAPSHOT, sessions_root=REAL_SESSIONS, verify_source_eligibility=True)

        self.assertEqual(m1["snapshot_id"], "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249")
        self.assertEqual(m2["snapshot_id"], "bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f")
        self.assertNotEqual(m1["manifest_digest"], m2["manifest_digest"])
        # Normalization computed strictly on each version's train split
        self.assertNotEqual(m1["normalization"]["mean"], m2["normalization"]["mean"])

        # Check exact splits in V2.1 index.parquet
        tbl = pq.read_table(V2_1_SNAPSHOT / "index.parquet", columns=["split", "session_id"])
        pairs = set(zip(tbl["split"].to_pylist(), tbl["session_id"].to_pylist()))
        train_sids = {sid for sp, sid in pairs if sp == "train"}
        val_sids = {sid for sp, sid in pairs if sp == "val"}
        all_indexed_sids = {sid for _, sid in pairs}

        self.assertEqual(train_sids, {"demo_002_freestyle", "i5_d_freeflight", "v2_takeoff_landing_01"})
        self.assertEqual(val_sids, {"i5_c_controlled"})
        # Ineligible / non-Freestyle sessions MUST NOT be indexed
        for forbidden in ("v2_takeoff_landing_02", "v2_takeoff_landing_03_warehouse", "i5_a_idle_r2", "i5_b_axes"):
            self.assertNotIn(forbidden, all_indexed_sids)

        ds_tr = BCDataset(V2_1_SNAPSHOT, split="train", sequence_length=1, verify_source_eligibility=False, manifest=m2)
        ds_va = BCDataset(V2_1_SNAPSHOT, split="val", sequence_length=1, verify_source_eligibility=False, manifest=m2)
        self.assertEqual(len(ds_tr), 13209)
        self.assertEqual(len(ds_va), 602)

    def test_v2_1_configs_match_v1_hyperparameters_exactly(self) -> None:
        for seed in (42, 123, 2026):
            c1 = load_training_config(REPO_ROOT / "configs" / "bc" / f"bc01_v1_full_seed{seed}.json")
            c2 = load_training_config(REPO_ROOT / "configs" / "bc" / f"bc01_v2_1_full_seed{seed}.json")
            self.assertEqual(c2.seed, seed)
            self.assertEqual(c2.regime, "v2_1_full_train")
            self.assertIn("bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f", c2.snapshot_dir)
            # All model & training hyperparameters must match V1 identically
            self.assertEqual(c1.model, c2.model)
            self.assertEqual(c1.batch_size, c2.batch_size)
            self.assertEqual(c1.num_workers, c2.num_workers)
            self.assertEqual(c1.pin_memory, c2.pin_memory)
            self.assertEqual(c1.epochs, c2.epochs)
            self.assertEqual(c1.early_stopping_patience, c2.early_stopping_patience)
            self.assertEqual(c1.optimizer, c2.optimizer)
            self.assertEqual(c1.lr, c2.lr)
            self.assertEqual(c1.weight_decay, c2.weight_decay)
            self.assertEqual(c1.loss, c2.loss)
            self.assertEqual(c1.smooth_l1_beta, c2.smooth_l1_beta)
            self.assertEqual(c1.axis_weights, c2.axis_weights)
            self.assertEqual(c1.scheduler, c2.scheduler)
            self.assertEqual(c1.lr_factor, c2.lr_factor)
            self.assertEqual(c1.lr_patience, c2.lr_patience)
            self.assertEqual(c1.amp, c2.amp)
            self.assertEqual(c1.augmentations, c2.augmentations)

    def test_v2_1_smoke_training_telemetry_eval_and_v1_comparison_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_v2_1_smoke_") as tmp:
            tmp_path = Path(tmp)
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            base_v2 = load_training_config(REPO_ROOT / "configs" / "bc" / "bc01_v2_1_full_seed42.json")
            cfg_v2 = replace(
                base_v2,
                snapshot_dir=str(V2_1_SNAPSHOT),
                sessions_root=str(REAL_SESSIONS),
                models_root=str(tmp_path / "models"),
                experiments_root=str(tmp_path / "experiments"),
                device=device_str,
                amp=(device_str == "cuda"),
                batch_size=16,
                num_workers=0,
                persistent_workers=False,
                epochs=2,
            )
            res_v2 = train_bc_model(
                cfg_v2,
                run_id="smoke_v2_1_s42",
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            self.assertEqual(res_v2.status, "completed")
            self.assertTrue(res_v2.promotable)

            # Verify new telemetry fields (batches_per_epoch, optimizer_steps_to_best, peak_ram_rss_mib)
            m_v2 = json.loads((res_v2.model_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(m_v2["batches_per_epoch"], 2)
            self.assertGreaterEqual(m_v2["optimizer_steps_to_best"], 2)
            self.assertGreater(m_v2["peak_ram_rss_mib"], 0.0)

            # Evaluate V2.1 checkpoint on val (and verify holdouts blocked)
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res_v2.best_checkpoint_path, eval_split="test")
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res_v2.best_checkpoint_path, eval_split="ood")

            ev_v2 = evaluate_checkpoint(
                res_v2.best_checkpoint_path,
                eval_split="val",
                device_str=device_str,
                batch_size=64,
                save_worst_frames=False,
            )
            self.assertEqual(ev_v2["full_eval_samples"], 602)
            self.assertEqual(ev_v2["baseline_train_samples"], 13209)

            # Create a 1-epoch V1 smoke run in the same temp dir to test compare_v1_vs_v2_1 end-to-end
            base_v1 = load_training_config(REPO_ROOT / "configs" / "bc" / "bc01_v1_full_seed42.json")
            cfg_v1 = replace(
                base_v1,
                snapshot_dir=str(V1_SNAPSHOT),
                sessions_root=str(REAL_SESSIONS),
                models_root=str(tmp_path / "models"),
                experiments_root=str(tmp_path / "experiments"),
                device=device_str,
                amp=(device_str == "cuda"),
                batch_size=16,
                num_workers=0,
                persistent_workers=False,
                epochs=1,
            )
            res_v1 = train_bc_model(
                cfg_v1,
                run_id="smoke_v1_s42",
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            ev_v1 = evaluate_checkpoint(
                res_v1.best_checkpoint_path,
                eval_split="val",
                device_str=device_str,
                batch_size=64,
                save_worst_frames=False,
            )
            self.assertEqual(ev_v1["baseline_train_samples"], 7207)

            comp = compare_v1_vs_v2_1(
                experiments_bc01_dir=tmp_path / "experiments" / "BC-01",
                models_bc01_dir=tmp_path / "models" / "BC-01",
                output_dir=tmp_path / "experiments" / "BC-01" / "comparison_v1_vs_v2_1",
                dataset_comparison_json=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "v2_1_dataset_analysis" / "dataset_comparison_v1_vs_v2_1.json",
            )
            self.assertEqual(comp["v1_runs_count"], 1)
            self.assertEqual(comp["v2_runs_count"], 1)
            self.assertEqual(len(comp["per_seed_collapse_diagnostics"]), 8)  # 2 versions * 4 axes
            self.assertTrue(Path(comp["report_md_path"]).is_file())
            self.assertTrue(Path(comp["report_txt_path"]).is_file())
            # Individual comparison plots must all exist
            for fn in (
                "v1_vs_v2_1_mae.svg",
                "v1_vs_v2_1_rmse.svg",
                "v1_vs_v2_1_active_mae.svg",
                "v1_vs_v2_1_std_ratio.svg",
                "v1_vs_v2_1_active_amp_ratio.svg",
                "v1_vs_v2_1_learning_curves.svg",
            ):
                self.assertTrue((tmp_path / "experiments" / "BC-01" / "comparison_v1_vs_v2_1" / "plots" / fn).is_file())


if __name__ == "__main__":
    unittest.main()
