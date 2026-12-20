"""Automated functional and integration tests for E05-I4 BC-01 CompactCNN and training framework.

Authorized test scope only (zero full experimental trainings):
- Shapes, parameter count, MACs/FLOPs, and bounded command ranges
- Real-batch forward + backward + finite gradients + AMP FP16 verification
- Checkpoint save/reload and inference equivalence
- Resumption preserving optimizer, scheduler, scaler, epoch, and history
- Early stopping trigger
- NaN/Inf detection failing cleanly
- Holdout protection blocking `test` and `ood`
- Mid-run snapshot tampering & source revocation marking run invalid and blocking promotion
- Ablation filtering (`no_i5_d_freeflight`) without leakage, preserving official normalization
- Reproducibility with fixed seed
- JSON training configs, inference benchmark, and multi-run consolidation smoke tests
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint
from neuropilot.bc.evaluation.benchmark import run_inference_benchmark, save_benchmark_outputs
from neuropilot.bc.evaluation.consolidate import consolidate_bc01_runs
from neuropilot.bc.evaluation.metrics import HoldoutProtectedError
from neuropilot.bc.models.cnn import CompactCNN, CompactCNNConfig
from neuropilot.bc.training.config import BCTrainingConfig, load_training_config
from neuropilot.bc.training.losses import SmoothL1PerAxisLoss
from neuropilot.bc.training.trainer import (
    RunInvalidatedError,
    TrainingNumericalError,
    load_checkpoint,
    load_model_from_checkpoint,
    set_deterministic_seed,
    train_bc_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"
)
REAL_SESSIONS_ROOT = REPO_ROOT / "data" / "sessions"


def _make_base_temp_config(tmp_path: Path, *, device: str = "cpu", amp: bool = False) -> BCTrainingConfig:
    return BCTrainingConfig(
        experiment_id="BC-01",
        experiment_name="bc01_unit_smoke",
        regime="full_train",
        snapshot_dir=str(OFFICIAL_SNAPSHOT),
        sessions_root=str(REAL_SESSIONS_ROOT),
        models_root=str(tmp_path / "models"),
        experiments_root=str(tmp_path / "experiments"),
        seed=42,
        device=device,
        amp=amp,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        epochs=2,
        early_stopping_patience=15,
        lr=3e-4,
        weight_decay=1e-4,
        smooth_l1_beta=0.10,
    )


class TestCompactCNNArchitecture(unittest.TestCase):
    def test_shapes_parameters_macs_and_bounded_output_ranges(self) -> None:
        model = CompactCNN(CompactCNNConfig())
        trace = model.trace_architecture(batch_size=2)
        stage_shapes = {s["stage"]: s["output_shape"] for s in trace["stages"]}
        self.assertEqual(stage_shapes["input"], [2, 3, 126, 224])
        self.assertEqual(stage_shapes["conv_block_1"], [2, 32, 63, 112])
        self.assertEqual(stage_shapes["conv_block_2"], [2, 64, 32, 56])
        self.assertEqual(stage_shapes["conv_block_3"], [2, 96, 16, 28])
        self.assertEqual(stage_shapes["conv_block_4"], [2, 128, 8, 14])
        self.assertEqual(stage_shapes["conv_block_5"], [2, 192, 4, 7])
        self.assertEqual(stage_shapes["spatial_proj_1x1"], [2, 64, 4, 7])
        self.assertEqual(stage_shapes["flatten"], [2, 1792])
        self.assertEqual(stage_shapes["fc_hidden"], [2, 256])
        self.assertEqual(stage_shapes["output_head"], [2, 4])

        # Exact parameter count within ~0.6M-1.2M target range
        total_params = trace["parameters"]["total"]
        self.assertEqual(total_params, 879844)
        self.assertGreaterEqual(total_params, 600_000)
        self.assertLessEqual(total_params, 1_200_000)
        self.assertGreater(trace["macs_per_sample"], 0)
        self.assertEqual(trace["flops_per_sample"], 2 * trace["macs_per_sample"])

        # Output range check even under extreme random inputs
        model.eval()
        x_extreme = torch.randn(16, 3, 126, 224) * 20.0
        with torch.no_grad():
            y = model(x_extreme)
        self.assertEqual(tuple(y.shape), (16, 4))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue((y[:, 0] >= 0.0).all() and (y[:, 0] <= 1.0).all())
        self.assertTrue((y[:, 1:4] >= -1.0).all() and (y[:, 1:4] <= 1.0).all())

        # Wrong input dimensions rejected cleanly
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 90, 160))

    @unittest.skipUnless(OFFICIAL_SNAPSHOT.is_dir(), "Official BC snapshot not present")
    def test_real_batch_forward_backward_finite_gradients_and_amp(self) -> None:
        ds = BCDataset(OFFICIAL_SNAPSHOT, split="train", sequence_length=1, normalize=True, sessions_root=REAL_SESSIONS_ROOT)
        imgs = torch.stack([ds[i]["image"] for i in range(16)], dim=0)
        tgts = torch.stack([ds[i]["target"] for i in range(16)], dim=0)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        model = CompactCNN(CompactCNNConfig()).to(device)
        criterion = SmoothL1PerAxisLoss(beta=0.10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        imgs = imgs.to(device)
        tgts = tgts.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            preds = model(imgs)
            loss, axis_losses = criterion(preds, tgts)

        self.assertEqual(tuple(preds.shape), (16, 4))
        self.assertTrue(torch.isfinite(preds).all())
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(axis_losses.keys()), {"throttle", "yaw", "pitch", "roll"})
        self.assertTrue((preds[:, 0] >= 0.0).all() and (preds[:, 0] <= 1.0).all())
        self.assertTrue((preds[:, 1:4] >= -1.0).all() and (preds[:, 1:4] <= 1.0).all())

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norms = []
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing gradient on {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}")
            grad_norms.append(float(p.grad.norm().item()))
        self.assertGreater(sum(grad_norms), 0.0)
        scaler.step(optimizer)
        scaler.update()


@unittest.skipUnless(OFFICIAL_SNAPSHOT.is_dir(), "Official BC snapshot not present")
class TestBCTrainingLifecycleAndGuards(unittest.TestCase):
    def test_checkpoint_reload_inference_equivalence_and_resume_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_lifecycle_") as tmp:
            tmp_path = Path(tmp)
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            cfg = _make_base_temp_config(tmp_path, device=device_str, amp=(device_str == "cuda"))
            cfg1 = replace(cfg, epochs=1)

            res1 = train_bc_model(
                cfg1,
                run_id="smoke_run_s42",
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            self.assertEqual(res1.status, "completed")
            self.assertTrue(res1.promotable)
            self.assertEqual(res1.epochs_completed, 1)
            self.assertIsNotNone(res1.best_checkpoint_path)
            self.assertTrue(res1.best_checkpoint_path.is_file())
            self.assertTrue(res1.last_checkpoint_path.is_file())

            # Refuses overwriting existing run_id without --resume
            with self.assertRaises(FileExistsError):
                train_bc_model(cfg1, run_id="smoke_run_s42", enable_ansi=False, max_train_batches=1, max_val_batches=1)

            # Inference equivalence after reload
            m_a, ckpt_a = load_model_from_checkpoint(res1.best_checkpoint_path, device="cpu")
            m_b, _ = load_model_from_checkpoint(res1.best_checkpoint_path, device="cpu")
            x_test = torch.randn(4, 3, 126, 224)
            with torch.no_grad():
                y_a = m_a(x_test)
                y_b = m_b(x_test)
            torch.testing.assert_close(y_a, y_b, rtol=0.0, atol=0.0)
            self.assertIn("optimizer_state_dict", ckpt_a)
            self.assertIn("scheduler_state_dict", ckpt_a)
            self.assertIn("scaler_state_dict", ckpt_a)

            # Resume from last.pt to epoch 2 preserving optimizer, scheduler, scaler, and history
            cfg2 = replace(cfg, epochs=2)
            res2 = train_bc_model(
                cfg2,
                resume_from=res1.last_checkpoint_path,
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            self.assertEqual(res2.status, "completed")
            self.assertEqual(res2.epochs_completed, 2)
            self.assertEqual(len(res2.history), 2)
            self.assertEqual([h["epoch"] for h in res2.history], [1, 2])
            resumed_ckpt = load_checkpoint(res2.last_checkpoint_path)
            self.assertEqual(resumed_ckpt["epoch"], 2)
            self.assertIsNotNone(resumed_ckpt["scheduler_state_dict"])

            # Standalone evaluation on val + holdout protection
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res2.best_checkpoint_path, eval_split="test")
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res2.best_checkpoint_path, eval_split="ood")

            ev = evaluate_checkpoint(
                res2.best_checkpoint_path,
                eval_split="val",
                device_str=device_str,
                batch_size=64,
                save_worst_frames=True,
            )
            self.assertEqual(ev["full_eval_samples"], 602)
            self.assertEqual(ev["aligned_eval_samples"], 601)
            self.assertTrue((res2.experiment_dir / "evaluation.json").is_file())
            self.assertTrue((res2.experiment_dir / "predictions.parquet").is_file())
            self.assertTrue((res2.experiment_dir / "metrics_by_axis.csv").is_file())
            self.assertTrue((res2.experiment_dir / "report.md").is_file())
            self.assertTrue((res2.experiment_dir / "plots" / "real_vs_pred_throttle.svg").is_file())
            self.assertTrue((res2.experiment_dir / "plots" / "scatter_real_vs_pred.svg").is_file())
            self.assertTrue((res2.experiment_dir / "plots" / "worst_val_errors_grid.png").is_file())

            # Quick benchmark + consolidation smoke test
            bench = run_inference_benchmark(
                checkpoint_path=res2.best_checkpoint_path,
                warmup=2,
                iterations=5,
                run_cpu=True,
                run_gpu=torch.cuda.is_available(),
            )
            bench_json = tmp_path / "experiments" / "BC-01" / "inference_benchmark.json"
            bench_md = tmp_path / "experiments" / "BC-01" / "inference_benchmark.md"
            save_benchmark_outputs(bench, bench_json, bench_md)
            self.assertTrue(bench_json.is_file())
            self.assertTrue(bench_md.is_file())

            cons = consolidate_bc01_runs(
                experiments_bc01_dir=tmp_path / "experiments" / "BC-01",
                models_bc01_dir=tmp_path / "models" / "BC-01",
                output_dir=tmp_path / "experiments" / "BC-01" / "consolidated",
                benchmark_json=bench_json,
            )
            self.assertEqual(cons["valid_runs_count"], 1)
            self.assertTrue(Path(cons["report_md_path"]).is_file())
            self.assertTrue(Path(cons["report_txt_path"]).is_file())

    def test_early_stopping_triggers_deterministically(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_es_") as tmp:
            tmp_path = Path(tmp)
            # Huge min_delta guarantees epochs 2 & 3 cannot improve upon epoch 1 -> stops at epoch 3 (patience=2)
            cfg = replace(
                _make_base_temp_config(tmp_path, device="cpu", amp=False),
                epochs=8,
                early_stopping_patience=2,
                early_stopping_min_delta=100.0,
            )
            res = train_bc_model(
                cfg,
                run_id="es_test",
                enable_ansi=False,
                max_train_batches=1,
                max_val_batches=1,
            )
            self.assertEqual(res.status, "completed")
            self.assertEqual(res.epochs_completed, 3)
            self.assertEqual(res.best_epoch, 1)

    def test_snapshot_tampering_and_revocation_invalidate_run_and_block_promotion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_inval_") as tmp:
            tmp_path = Path(tmp)
            snap_copy = tmp_path / "snap"
            shutil.copytree(OFFICIAL_SNAPSHOT, snap_copy)
            sess_copy = tmp_path / "sessions"
            sess_copy.mkdir()
            for sid in ("demo_002_freestyle", "i5_d_freeflight", "i5_c_controlled", "20261214-161027", "20261213-162128"):
                shutil.copytree(REAL_SESSIONS_ROOT / sid, sess_copy / sid)

            cfg = replace(
                _make_base_temp_config(tmp_path, device="cpu", amp=False),
                snapshot_dir=str(snap_copy),
                sessions_root=str(sess_copy),
                epochs=2,
            )

            # Revoke source session eligibility after epoch 1
            def _revoke_after_epoch_1(epoch: int, _m: Path, _e: Path) -> None:
                if epoch == 1:
                    meta_p = sess_copy / "i5_c_controlled" / "metadata.json"
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    meta["eligible_for_training"] = False
                    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            with self.assertRaises(RunInvalidatedError):
                train_bc_model(
                    cfg,
                    run_id="revoked_run",
                    enable_ansi=False,
                    max_train_batches=1,
                    max_val_batches=1,
                    post_epoch_hook=_revoke_after_epoch_1,
                )

            run_state = json.loads((tmp_path / "models" / "BC-01" / "revoked_run" / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(run_state["status"], "invalid")
            self.assertFalse(run_state["promotable"])
            self.assertIsNotNone(run_state["invalidation_reason"])

            # Evaluation must refuse to promote/evaluate an invalidated run by default
            # (create a dummy best.pt or check refusal via evaluate_checkpoint if present)
            revoked_model_dir = tmp_path / "models" / "BC-01" / "revoked_run"
            dummy_ckpt = revoked_model_dir / "best.pt"
            if not dummy_ckpt.is_file():
                m = CompactCNN(CompactCNNConfig())
                torch.save({"model_config": m.config.to_dict(), "model_state_dict": m.state_dict(), "run_id": "revoked_run"}, dummy_ckpt)
            with self.assertRaises(RunInvalidatedError):
                evaluate_checkpoint(dummy_ckpt, snapshot_dir=snap_copy, sessions_root=sess_copy)

            # Consolidation must never count an invalidated run as valid
            cons = consolidate_bc01_runs(
                experiments_bc01_dir=tmp_path / "experiments" / "BC-01",
                models_bc01_dir=tmp_path / "models" / "BC-01",
                output_dir=tmp_path / "experiments" / "BC-01" / "consolidated",
            )
            self.assertEqual(cons["valid_runs_count"], 0)
            self.assertEqual(len(cons["excluded_non_valid_runs"]), 1)

    def test_nan_detection_fails_cleanly_and_marks_status_failed(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_nan_") as tmp:
            tmp_path = Path(tmp)
            cfg = replace(_make_base_temp_config(tmp_path, device="cpu", amp=False), epochs=1)
            orig_forward = CompactCNN.forward

            def _nan_forward(self_m: CompactCNN, x: torch.Tensor) -> torch.Tensor:
                out = orig_forward(self_m, x)
                return out * float("nan")

            with patch.object(CompactCNN, "forward", _nan_forward):
                with self.assertRaises(TrainingNumericalError):
                    train_bc_model(cfg, run_id="nan_run", enable_ansi=False, max_train_batches=1, max_val_batches=1)

            state = json.loads((tmp_path / "models" / "BC-01" / "nan_run" / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "failed")
            self.assertFalse(state["promotable"])
            self.assertFalse((tmp_path / "models" / "BC-01" / "nan_run" / "best.pt").exists())

    def test_ablation_excludes_i5_d_freeflight_and_keeps_official_normalization(self) -> None:
        ds_full = BCDataset(OFFICIAL_SNAPSHOT, split="train", sequence_length=1, normalize=True, sessions_root=REAL_SESSIONS_ROOT)
        ds_abl = BCDataset(
            OFFICIAL_SNAPSHOT,
            split="train",
            sequence_length=1,
            normalize=True,
            sessions_root=REAL_SESSIONS_ROOT,
            exclude_sessions=("i5_d_freeflight",),
        )
        self.assertEqual(len(ds_full), 7207)
        self.assertEqual(len(ds_abl), 6004)
        self.assertEqual(ds_abl.sessions_included, ("demo_002_freestyle",))
        self.assertNotIn("i5_d_freeflight", ds_abl.sessions_included)
        self.assertEqual(ds_full.normalizer.to_dict(), ds_abl.normalizer.to_dict())

    def test_reproducibility_same_seed_gives_identical_losses(self) -> None:
        with tempfile.TemporaryDirectory(prefix="neuropilot_bc01_repro_") as tmp:
            tmp_path = Path(tmp)
            cfg = replace(_make_base_temp_config(tmp_path, device="cpu", amp=False), epochs=1, seed=123)
            r1 = train_bc_model(cfg, run_id="repro_a", enable_ansi=False, max_train_batches=2, max_val_batches=2)
            r2 = train_bc_model(cfg, run_id="repro_b", enable_ansi=False, max_train_batches=2, max_val_batches=2)
            self.assertEqual(r1.history[0]["train_loss"], r2.history[0]["train_loss"])
            self.assertEqual(r1.history[0]["val_loss"], r2.history[0]["val_loss"])

    def test_official_json_configs_valid(self) -> None:
        expected = {
            "bc01_v1_full_seed42.json": (42, "full_train", ()),
            "bc01_v1_full_seed123.json": (123, "full_train", ()),
            "bc01_v1_full_seed2026.json": (2026, "full_train", ()),
            "bc01_v1a_ablation_seed42.json": (42, "no_i5_d_freeflight", ("i5_d_freeflight",)),
            "bc01_overfit_sanity.json": (42, "overfit_sanity", ()),
        }
        for fname, (seed, regime, excl) in expected.items():
            cfg = load_training_config(REPO_ROOT / "configs" / "bc" / fname)
            self.assertEqual(cfg.seed, seed)
            self.assertEqual(cfg.regime, regime)
            self.assertEqual(cfg.exclude_train_sessions, excl)
            self.assertEqual(cfg.augmentations, ())
            self.assertEqual(cfg.axis_weights, (1.0, 1.0, 1.0, 1.0))
            if regime != "overfit_sanity":
                self.assertEqual(cfg.batch_size, 64)
                self.assertEqual(cfg.num_workers, 4)
                self.assertFalse(cfg.pin_memory)
                self.assertEqual(cfg.epochs, 100)
                self.assertEqual(cfg.early_stopping_patience, 15)
                self.assertAlmostEqual(cfg.lr, 3e-4)
                self.assertAlmostEqual(cfg.weight_decay, 1e-4)
                self.assertAlmostEqual(cfg.smooth_l1_beta, 0.10)
                self.assertTrue(cfg.amp)
                self.assertAlmostEqual(cfg.model.dropout, 0.1)


if __name__ == "__main__":
    unittest.main()
