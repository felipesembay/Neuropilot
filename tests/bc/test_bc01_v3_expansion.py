"""Automated functional and integration tests for E05-I4.2 BC-01 V3 diversified expansion.

Authorized scope only (zero full trainings):
- Official V3 snapshot integrity + preservation of V1 and V2.1 snapshots
- Train-only V3 normalization distinct from V1/V2.1; zero leakage; Forest & E03 sessions excluded
- V3 seed JSON configs match V1/V2.1 architecture & hyperparameters exactly
- Minimal 2-batch smoke test verifying V3 baseline recalculation (N_train=36,629),
  holdout blocking (test/ood), complementary validation holdout refusal & missing-session handling,
  and 3-way V1 vs V2.1 vs V3 comparison report & SVG generation
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import pyarrow.parquet as pq
import torch

from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint
from neuropilot.bc.evaluation.compare_v1_v2_1_v3 import compare_v1_v2_1_v3
from neuropilot.bc.evaluation.complementary_eval import evaluate_checkpoints_on_complementary_sessions
from neuropilot.bc.evaluation.metrics import HoldoutProtectedError
from neuropilot.bc.snapshot import load_and_verify_snapshot
from neuropilot.bc.training.config import load_training_config
from neuropilot.bc.training.trainer import train_bc_model

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"
V2_1_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f"
V3_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2"
REAL_SESSIONS = REPO_ROOT / "data" / "sessions"


@unittest.skipUnless(
    V1_SNAPSHOT.is_dir() and V2_1_SNAPSHOT.is_dir() and V3_SNAPSHOT.is_dir(),
    "V1, V2.1, and V3 snapshots required",
)
class TestV3SnapshotConfigsAndComparator(unittest.TestCase):
    def test_v1_v2_1_preserved_and_v3_snapshot_verified_no_leakage(self) -> None:
        m1 = load_and_verify_snapshot(V1_SNAPSHOT, sessions_root=REAL_SESSIONS, verify_source_eligibility=True)
        m2 = load_and_verify_snapshot(V2_1_SNAPSHOT, sessions_root=REAL_SESSIONS, verify_source_eligibility=True)
        m3 = load_and_verify_snapshot(V3_SNAPSHOT, sessions_root=REAL_SESSIONS, verify_source_eligibility=True)

        self.assertEqual(len({m1["manifest_digest"], m2["manifest_digest"], m3["manifest_digest"]}), 3)
        self.assertNotEqual(m3["normalization"]["mean"], m2["normalization"]["mean"])
        self.assertNotEqual(m3["normalization"]["mean"], m1["normalization"]["mean"])

        tbl = pq.read_table(V3_SNAPSHOT / "index.parquet", columns=["split", "session_id"])
        pairs = set(zip(tbl["split"].to_pylist(), tbl["session_id"].to_pylist()))
        train_sids = {sid for sp, sid in pairs if sp == "train"}
        val_sids = {sid for sp, sid in pairs if sp == "val"}
        all_indexed = {sid for _, sid in pairs}

        expected_train = {
            "demo_002_freestyle",
            "i5_d_freeflight",
            "v2_takeoff_landing_01",
            "v3_pitch_01",
            "v3_pitch_01_1",
            "v3_roll_01",
            "v3_yaw_01",
            "v3_descent_01",
            "v3_obstacles_01",
            "v3_freeflight_01",
        }
        self.assertEqual(train_sids, expected_train)
        self.assertEqual(val_sids, {"i5_c_controlled"})
        # Forest session and E03 tests MUST NOT be indexed
        for excl in ("v2_takeoff_landing_02", "i5_a_idle_r2", "i5_b_axes", "i5_b_axes_r2", "i5_b_roll"):
            self.assertNotIn(excl, all_indexed)

        ds_tr = BCDataset(V3_SNAPSHOT, split="train", sequence_length=1, verify_source_eligibility=False, manifest=m3)
        ds_va = BCDataset(V3_SNAPSHOT, split="val", sequence_length=1, verify_source_eligibility=False, manifest=m3)
        self.assertEqual(len(ds_tr), 36629)
        self.assertEqual(len(ds_va), 602)

    def test_v3_seed_configs_match_frozen_v1_hyperparameters(self) -> None:
        for seed in (42, 123, 2026):
            c1 = load_training_config(REPO_ROOT / "configs" / "bc" / f"bc01_v1_full_seed{seed}.json")
            c3 = load_training_config(REPO_ROOT / "configs" / "bc" / f"bc01_v3_full_seed{seed}.json")
            self.assertEqual(c3.seed, seed)
            self.assertEqual(c3.regime, "v3_full_train")
            self.assertIn("bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2", c3.snapshot_dir)
            self.assertEqual(c1.model, c3.model)
            self.assertEqual(c1.batch_size, c3.batch_size)
            self.assertEqual(c1.num_workers, c3.num_workers)
            self.assertEqual(c1.pin_memory, c3.pin_memory)
            self.assertEqual(c1.epochs, c3.epochs)
            self.assertEqual(c1.early_stopping_patience, c3.early_stopping_patience)
            self.assertEqual(c1.optimizer, c3.optimizer)
            self.assertEqual(c1.lr, c3.lr)
            self.assertEqual(c1.weight_decay, c3.weight_decay)
            self.assertEqual(c1.loss, c3.loss)
            self.assertEqual(c1.smooth_l1_beta, c3.smooth_l1_beta)
            self.assertEqual(c1.axis_weights, c3.axis_weights)
            self.assertEqual(c1.scheduler, c3.scheduler)
            self.assertEqual(c1.amp, c3.amp)
            self.assertEqual(c1.augmentations, c3.augmentations)

    def test_v3_smoke_training_eval_complementary_guards_and_3way_comparator(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_v3_smoke_") as tmp:
            tmp_path = Path(tmp)
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            base_v3 = load_training_config(REPO_ROOT / "configs" / "bc" / "bc01_v3_full_seed42.json")
            cfg_v3 = replace(
                base_v3,
                snapshot_dir=str(V3_SNAPSHOT),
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
            res_v3 = train_bc_model(
                cfg_v3,
                run_id="smoke_v3_s42",
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            self.assertEqual(res_v3.status, "completed")
            self.assertTrue(res_v3.promotable)

            # Holdouts strictly blocked
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res_v3.best_checkpoint_path, eval_split="test")
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res_v3.best_checkpoint_path, eval_split="ood")

            ev_v3 = evaluate_checkpoint(
                res_v3.best_checkpoint_path,
                eval_split="val",
                device_str=device_str,
                batch_size=64,
                save_worst_frames=False,
            )
            self.assertEqual(ev_v3["full_eval_samples"], 602)
            self.assertEqual(ev_v3["baseline_train_samples"], 36629)

            # Complementary evaluator handles missing sessions cleanly and blocks locked holdouts
            locked_fixture = tmp_path / "20261214-161027"
            locked_fixture.mkdir()
            comp_missing = evaluate_checkpoints_on_complementary_sessions(
                checkpoint_paths=[res_v3.best_checkpoint_path],
                session_dirs=[tmp_path / "val_takeoff_landing_01", locked_fixture],
                output_dir=tmp_path / "comp_out",
                device_str=device_str,
            )
            self.assertEqual(comp_missing["sessions_evaluated"], [])
            self.assertIn("20261214-161027", comp_missing["ineligible_sessions"])
            self.assertEqual(len(comp_missing["missing_sessions"]), 1)

            # Also create a 1-epoch V1 smoke run in tmp_path to exercise 3-way comparator plots & MD/TXT/JSON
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
            res_v1 = train_bc_model(cfg_v1, run_id="smoke_v1_s42", enable_ansi=False, max_train_batches=2, max_val_batches=2)
            evaluate_checkpoint(res_v1.best_checkpoint_path, eval_split="val", device_str=device_str, batch_size=64, save_worst_frames=False)

            comp = compare_v1_v2_1_v3(
                experiments_bc01_dir=tmp_path / "experiments" / "BC-01",
                models_bc01_dir=tmp_path / "models" / "BC-01",
                output_dir=tmp_path / "experiments" / "BC-01" / "comparison_v1_v2_1_v3",
                dataset_comparison_json=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "v3_dataset_analysis" / "dataset_comparison_v1_v2_1_v3.json",
            )
            self.assertEqual(comp["runs_count"]["V1"], 1)
            self.assertEqual(comp["runs_count"]["V3"], 1)
            self.assertTrue(Path(comp["report_md_path"]).is_file())
            self.assertTrue(Path(comp["report_txt_path"]).is_file())
            for fn in (
                "v1_v2_1_v3_mae.svg",
                "v1_v2_1_v3_rmse.svg",
                "v1_v2_1_v3_active_mae.svg",
                "v1_v2_1_v3_std_ratio.svg",
                "v1_v2_1_v3_active_amp_ratio.svg",
                "v1_v2_1_v3_learning_curves.svg",
            ):
                self.assertTrue((tmp_path / "experiments" / "BC-01" / "comparison_v1_v2_1_v3" / "plots" / fn).is_file())


if __name__ == "__main__":
    unittest.main()
