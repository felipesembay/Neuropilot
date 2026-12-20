"""Regression tests for Etapa 05 independent audit fixes (HIGH-1, MEDIUM-1, MEDIUM-2, MEDIUM-5, LOW-2, V5 CLI)."""

from __future__ import annotations

import contextlib
from dataclasses import replace
import importlib.util
import io
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neuropilot.bc.action_representation import ActionRepresentation
from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.bc01_eval import verify_predictions_parquet_integrity
from neuropilot.bc.evaluation.diagnostics import (
    compute_overfitting_diagnostics,
    compute_prediction_diagnostics,
)
from neuropilot.bc.evaluation.plots import plot_learning_curves, plot_loss_by_axis
from neuropilot.bc.models.cnn import CompactCNNConfig
from neuropilot.bc.training.config import load_training_config
from neuropilot.bc.training.trainer import (
    get_checkpoint_inference_contract,
    load_checkpoint,
    load_model_from_checkpoint,
    sha256_file,
    train_bc_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V0_CONFIG_PATH = REPO_ROOT / "configs" / "bc" / "bc01_v1_full_seed42.json"


class TestOverfittingDiagnosticsRevision(unittest.TestCase):
    """HIGH-1: Never divide or subtract incompatible train/val loss scales."""

    def test_conventional_v1_v3_uses_physical_unweighted_space(self) -> None:
        hist = [
            {"epoch": 1, "train_loss": 0.120, "val_loss": 0.100},
            {"epoch": 2, "train_loss": 0.080, "val_loss": 0.095},
            {"epoch": 3, "train_loss": 0.040, "val_loss": 0.120},
        ]
        ov = compute_overfitting_diagnostics(hist)
        self.assertEqual(ov["diagnostics_revision"], "2.1")
        self.assertTrue(ov["comparable"])
        self.assertEqual(ov["comparison_space"], "physical_unweighted")
        self.assertEqual(ov["best_epoch"], 2)
        self.assertAlmostEqual(ov["val_over_train_at_best_epoch"], 0.095 / 0.080, places=5)
        self.assertAlmostEqual(ov["val_over_train_at_final_epoch"], 0.120 / 0.040, places=5)

    def test_v4_weighted_uses_unweighted_comparable_and_separates_weighted_space(self) -> None:
        hist = [
            {
                "epoch": 1,
                "train_loss": 0.160,
                "train_weighted_loss": 0.160,
                "train_unweighted_loss": 0.110,
                "val_loss": 0.105,
                "val_unweighted_loss": 0.105,
                "val_weighted_loss": 0.150,
            },
            {
                "epoch": 2,
                "train_loss": 0.155654,
                "train_weighted_loss": 0.155654,
                "train_unweighted_loss": 0.107070,
                "val_loss": 0.100421,
                "val_unweighted_loss": 0.100421,
                "val_weighted_loss": 0.145805,
            },
            {
                "epoch": 17,
                "train_loss": 0.041140,
                "train_weighted_loss": 0.041140,
                "train_unweighted_loss": 0.035066,
                "val_loss": 0.137880,
                "val_unweighted_loss": 0.137880,
                "val_weighted_loss": 0.185682,
            },
        ]
        ov = compute_overfitting_diagnostics(hist, is_weighted_loss=True)
        self.assertTrue(ov["comparable"])
        self.assertEqual(ov["comparison_space"], "physical_unweighted")
        # Must NOT compute 0.100421 / 0.155654 (= 0.6452)! Must use unweighted / unweighted (= 0.9379).
        self.assertAlmostEqual(ov["val_over_train_at_best_epoch"], 0.100421 / 0.107070, places=4)
        self.assertAlmostEqual(ov["val_over_train_at_final_epoch"], 0.137880 / 0.035066, places=4)
        self.assertIsNotNone(ov["optimization_space"])
        self.assertEqual(ov["optimization_space"]["space"], "weighted_optimization_space")
        self.assertAlmostEqual(
            ov["optimization_space"]["val_over_train_at_best_epoch"], 0.145805 / 0.155654, places=4
        )
        self.assertAlmostEqual(
            ov["optimization_space"]["val_over_train_at_final_epoch"], 0.185682 / 0.041140, places=4
        )

    def test_v4_weighted_without_unweighted_train_marks_incomparable(self) -> None:
        hist = [
            {"epoch": 1, "train_loss": 0.160, "val_loss": 0.100},
            {"epoch": 2, "train_loss": 0.050, "val_loss": 0.130},
        ]
        ov = compute_overfitting_diagnostics(hist, is_weighted_loss=True)
        self.assertFalse(ov["comparable"])
        self.assertIsNone(ov["val_over_train_at_best_epoch"])
        self.assertIsNone(ov["val_over_train_at_final_epoch"])
        self.assertIsNone(ov["train_loss_at_best_epoch"])
        self.assertIsNotNone(ov["unavailability_reason"])

    def test_v5_normalized_uses_val_normalized_loss_and_separates_physical_val(self) -> None:
        hist = [
            {
                "epoch": 11,
                "train_loss": 0.066285,
                "val_loss": 0.098967,
                "val_normalized_loss": 0.135785,
                "train_loss_throttle": 0.21,
                "val_loss_throttle": 0.25,
                "train_loss_yaw": 0.02,
                "val_loss_yaw": 0.04,
                "train_loss_pitch": 0.02,
                "val_loss_pitch": 0.03,
                "train_loss_roll": 0.02,
                "val_loss_roll": 0.03,
            },
            {
                "epoch": 26,
                "train_loss": 0.031117,
                "val_loss": 0.126283,
                "val_normalized_loss": 0.166826,
                "train_loss_throttle": 0.10,
                "val_loss_throttle": 0.34,
                "train_loss_yaw": 0.01,
                "val_loss_yaw": 0.05,
                "train_loss_pitch": 0.01,
                "val_loss_pitch": 0.04,
                "train_loss_roll": 0.01,
                "val_loss_roll": 0.04,
            },
        ]
        ov = compute_overfitting_diagnostics(hist, action_representation="normalized_tanh")
        self.assertTrue(ov["comparable"])
        self.assertEqual(ov["comparison_space"], "normalized_optimization_space")
        # True V5-B normalized ratio at best epoch is 2.0485 (NOT 1.493!) and 5.3612 at final epoch!
        self.assertAlmostEqual(ov["val_over_train_at_best_epoch"], 0.135785 / 0.066285, places=4)
        self.assertAlmostEqual(ov["val_over_train_at_final_epoch"], 0.166826 / 0.031117, places=4)
        self.assertAlmostEqual(ov["physical_validation"]["best_val_loss"], 0.098967, places=6)
        self.assertAlmostEqual(ov["physical_validation"]["val_degradation_after_best"], 0.126283 - 0.098967, places=6)

        with tempfile.TemporaryDirectory() as td:
            lc_svg = plot_learning_curves(hist, Path(td) / "lc.svg", title="V5-B Learning Curves")
            ax_svg = plot_loss_by_axis(hist, Path(td) / "ax.svg", title="V5-B Loss by Axis")
            lc_txt = lc_svg.read_text(encoding="utf-8")
            ax_txt = ax_svg.read_text(encoding="utf-8")
            self.assertIn("Espaco Normalizado Equivalente", lc_txt)
            self.assertIn("Espaco Fisico (Selecao Oficial best.pt", lc_txt)
            self.assertIn("train norm. omitido", ax_txt)

    def test_v5_normalized_missing_val_normalized_loss_never_divides_incompatible_scales(self) -> None:
        hist = [
            {"epoch": 1, "train_loss": 0.16, "val_loss": 0.095},
            {"epoch": 2, "train_loss": 0.05, "val_loss": 0.110},
        ]
        ov = compute_overfitting_diagnostics(hist, action_representation="normalized_sigmoid")
        self.assertFalse(ov["comparable"])
        self.assertIsNone(ov["val_over_train_at_best_epoch"])
        self.assertIsNone(ov["val_over_train_at_final_epoch"])
        self.assertIsNone(ov["comparable_val_loss_at_best_epoch"])
        self.assertIsNotNone(ov["physical_validation"]["best_val_loss"])


class TestInferenceContractAndLegacyCheckpoints(unittest.TestCase):
    """MEDIUM-1: Unambiguous physical contract on model(x) & compatibility with untouched legacy checkpoints."""

    def test_real_legacy_checkpoints_return_physical_bounds_and_no_double_decode(self) -> None:
        models_root = REPO_ROOT / "models" / "behavioral_cloning"
        if not models_root.is_dir():
            self.skipTest("Local model checkpoints directory not present.")

        candidate_paths = [
            models_root / "BC-01" / "bc01_v3_full_seed42" / "best.pt",
            models_root / "BC-01" / "bc01_v4c_combined_seed42" / "best.pt",
            models_root / "BC-01" / "bc01_v5a_scale_seed42" / "best.pt",
            models_root / "BC-01" / "bc01_v5b_tanh_seed42" / "best.pt",
            models_root / "BC-02" / "bc02_resnet18_v3_full_seed42" / "best.pt",
            models_root / "BC-03" / "bc03_mobilenetv3_v3_full_seed42" / "best.pt",
            models_root / "BC-04" / "bc04_gru_v3_full_seed42" / "best.pt",
            models_root / "BC-05" / "bc05_lstm_v3_full_seed42" / "best.pt",
        ]
        checked = 0
        for path in candidate_paths:
            if not path.is_file():
                continue
            model, ckpt = load_model_from_checkpoint(path, device="cpu")
            contract = get_checkpoint_inference_contract(ckpt)
            self.assertEqual(contract["public_output_space"], "physical")
            self.assertTrue(contract["forward_returns_physical"])
            self.assertFalse(contract["apply_external_throttle_decode"])
            self.assertEqual(contract["target_order"], list(TARGET_ORDER))
            self.assertTrue(contract["legacy_checkpoint_metadata"])

            seq_len = int(contract["sequence_length"])
            x = torch.randn(2, seq_len, 3, 126, 224) if seq_len > 1 else torch.randn(2, 3, 126, 224)
            with torch.no_grad():
                y_phys = model(x)
            self.assertEqual(tuple(y_phys.shape), (2, 4))
            self.assertTrue(torch.isfinite(y_phys).all())
            self.assertTrue(((y_phys[:, 0] >= 0.0) & (y_phys[:, 0] <= 1.0)).all())
            self.assertTrue(((y_phys[:, 1:] >= -1.0) & (y_phys[:, 1:] <= 1.0)).all())

            # For V5 normalized models, verify internal forward_represented -> decode equivalence
            # and prove that decoding a second time corrupts throttle!
            rep = ActionRepresentation(contract["internal_representation"])
            if rep != ActionRepresentation.PHYSICAL:
                with torch.no_grad():
                    y_repr = model.forward_represented(x)
                    y_decoded_once = rep.decode(y_repr)
                    y_decoded_twice = rep.decode(y_phys)
                self.assertTrue(torch.allclose(y_phys, y_decoded_once, atol=1e-6))
                self.assertFalse(torch.allclose(y_phys[:, 0], y_decoded_twice[:, 0], atol=1e-4))
            checked += 1

        self.assertGreater(checked, 0, "Expected at least one local legacy checkpoint to verify.")


class TestResumeReproducibilityAndStepAccounting(unittest.TestCase):
    """MEDIUM-2 & LOW-2: Exact DataLoader RNG resume, clean interrupt boundary, legacy fallback, AMP step accounting."""

    def test_continuous_vs_mid_epoch_interrupt_and_resume_exact_equivalence(self) -> None:
        if not V0_CONFIG_PATH.is_file():
            self.skipTest("Official V0 config not present.")
        base_cfg = load_training_config(V0_CONFIG_PATH)
        if not Path(base_cfg.snapshot_dir).is_dir():
            self.skipTest("Local V0 snapshot not present.")

        from neuropilot.bc.training import trainer as trainer_mod

        orig_build_dl = trainer_mod.build_dataloader

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_cfg(exp_sub: str, epochs: int = 2) -> object:
                return replace(
                    base_cfg,
                    models_root=str(root / exp_sub / "models"),
                    experiments_root=str(root / exp_sub / "experiments"),
                    seed=77,
                    device="cpu",
                    amp=False,
                    epochs=epochs,
                    batch_size=4,
                    num_workers=0,
                    pin_memory=False,
                    persistent_workers=False,
                    early_stopping_patience=10,
                    model=CompactCNNConfig(
                        conv_channels=(8, 12, 16, 16, 16),
                        proj_channels=8,
                        fc_hidden=16,
                        dropout=0.0,
                        action_representation=ActionRepresentation.PHYSICAL,
                    ),
                )

            # 1. Continuous 2-epoch reference run (capture exact train batch frame_id order!)
            cont_batches: list[list[int]] = []

            class _RecordingLoader:
                def __init__(self, inner, sink: list[list[int]], interrupt_at_ep2_batch: int | None = None):
                    self._inner = inner
                    self._sink = sink
                    self._interrupt_at_ep2_batch = interrupt_at_ep2_batch
                    self._epochs_iterated = 0

                def __len__(self):
                    return len(self._inner)

                def __iter__(self):
                    self._epochs_iterated += 1
                    ep_batches: list[list[int]] = []
                    self._sink.append(ep_batches)
                    for idx, batch in enumerate(self._inner, start=1):
                        if idx <= 3:
                            ep_batches.append([int(v) for v in batch["frame_id"].tolist()])
                        yield batch
                        if (
                            self._interrupt_at_ep2_batch is not None
                            and self._epochs_iterated == 2
                            and idx == self._interrupt_at_ep2_batch
                        ):
                            os.kill(os.getpid(), signal.SIGINT)

            def _wrap_record(sink: list[list[int]], interrupt_at_ep2_batch: int | None = None):
                def _fn(ds, **kwargs):
                    dl = orig_build_dl(ds, **kwargs)
                    if ds.split == "train":
                        return _RecordingLoader(dl, sink, interrupt_at_ep2_batch=interrupt_at_ep2_batch)
                    return dl

                return _fn

            with patch.object(trainer_mod, "build_dataloader", side_effect=_wrap_record(cont_batches)):
                res_cont = train_bc_model(
                    _make_cfg("cont", epochs=2),
                    run_id="run_test",
                    enable_ansi=False,
                    max_train_batches=3,
                    max_val_batches=2,
                )
            self.assertEqual(res_cont.status, "completed")
            self.assertEqual(res_cont.epochs_completed, 2)
            self.assertEqual(len(cont_batches), 2)
            self.assertEqual(len(cont_batches[0]), 3)
            self.assertEqual(len(cont_batches[1]), 3)
            cont_ckpt = load_checkpoint(res_cont.last_checkpoint_path)
            self.assertIn("dataloader_generator", cont_ckpt["rng_state"])
            self.assertFalse(get_checkpoint_inference_contract(cont_ckpt)["legacy_checkpoint_metadata"])

            # 2. Interrupted mid-epoch 2 (after batch 1 of epoch 2)
            int_batches: list[list[int]] = []
            with patch.object(trainer_mod, "build_dataloader", side_effect=_wrap_record(int_batches, interrupt_at_ep2_batch=1)):
                res_int = train_bc_model(
                    _make_cfg("int", epochs=2),
                    run_id="run_test",
                    enable_ansi=False,
                    max_train_batches=3,
                    max_val_batches=2,
                )

            self.assertEqual(res_int.status, "interrupted")
            self.assertFalse(res_int.promotable)
            self.assertEqual(res_int.epochs_completed, 1)
            self.assertEqual(res_int.run_state.get("interrupted_in_epoch"), 2)
            self.assertEqual(res_int.run_state.get("last_completed_epoch"), 1)
            self.assertIsNotNone(res_int.last_checkpoint_path)
            ckpt_after_int = load_checkpoint(res_int.last_checkpoint_path)
            # `last.pt` MUST remain at clean epoch 1 boundary (not corrupted with partial epoch 2 weights)
            self.assertEqual(ckpt_after_int["epoch"], 1)
            self.assertEqual(len(ckpt_after_int["history"]), 1)
            self.assertEqual(ckpt_after_int["global_step"], 3)
            self.assertEqual(ckpt_after_int["optimizer_steps_attempted"], 3)
            self.assertEqual(ckpt_after_int["optimizer_steps_skipped_amp"], 0)

            # 3. Resume from clean epoch 1 checkpoint to epoch 2 -> MUST match continuous run exactly!
            resumed_ep2_batches: list[list[int]] = []
            with patch.object(trainer_mod, "build_dataloader", side_effect=_wrap_record(resumed_ep2_batches)):
                res_resumed = train_bc_model(
                    _make_cfg("int", epochs=2),
                    resume_from=res_int.last_checkpoint_path,
                    enable_ansi=False,
                    max_train_batches=3,
                    max_val_batches=2,
                )
            self.assertEqual(res_resumed.status, "completed")
            self.assertEqual(res_resumed.epochs_completed, 2)
            self.assertEqual(res_resumed.run_state.get("resume_mode"), "exact_rng_state")

            # Exact sampling order in epoch 2 MUST match continuous run's epoch 2!
            self.assertEqual(resumed_ep2_batches[0], cont_batches[1])

            resumed_ckpt = load_checkpoint(res_resumed.last_checkpoint_path)
            self.assertEqual(resumed_ckpt["epoch"], cont_ckpt["epoch"])
            self.assertEqual(resumed_ckpt["global_step"], cont_ckpt["global_step"])
            self.assertEqual(resumed_ckpt["optimizer_steps_attempted"], cont_ckpt["optimizer_steps_attempted"])
            self.assertEqual(resumed_ckpt["optimizer_steps_skipped_amp"], cont_ckpt["optimizer_steps_skipped_amp"])

            self.assertAlmostEqual(
                res_resumed.history[1]["train_loss"], res_cont.history[1]["train_loss"], places=6
            )
            self.assertAlmostEqual(
                res_resumed.history[1]["val_loss"], res_cont.history[1]["val_loss"], places=6
            )
            for k in cont_ckpt["model_state_dict"]:
                self.assertTrue(
                    torch.equal(cont_ckpt["model_state_dict"][k], resumed_ckpt["model_state_dict"][k]),
                    f"Model weight mismatch on '{k}' after exact resume!",
                )
            self.assertEqual(cont_ckpt["scheduler_state_dict"], resumed_ckpt["scheduler_state_dict"])
            self.assertEqual(cont_ckpt["scaler_state_dict"], resumed_ckpt["scaler_state_dict"])

            # 4. Legacy checkpoint without `dataloader_generator` in rng_state resumes cleanly with explicit mode
            legacy_ckpt_path = root / "legacy" / "models" / "BC-01" / "run_test" / "last.pt"
            legacy_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            legacy_payload = dict(ckpt_after_int)
            legacy_rng = dict(ckpt_after_int["rng_state"])
            legacy_rng.pop("dataloader_generator", None)
            legacy_payload["rng_state"] = legacy_rng
            torch.save(legacy_payload, legacy_ckpt_path)

            legacy_ep2_batches: list[list[int]] = []
            with patch.object(trainer_mod, "build_dataloader", side_effect=_wrap_record(legacy_ep2_batches)):
                res_leg = train_bc_model(
                    _make_cfg("legacy", epochs=2),
                    resume_from=legacy_ckpt_path,
                    enable_ansi=False,
                    max_train_batches=3,
                    max_val_batches=2,
                )
            self.assertEqual(res_leg.status, "completed")
            self.assertEqual(res_leg.epochs_completed, 2)
            self.assertEqual(res_leg.run_state.get("resume_mode"), "legacy_without_dataloader_rng")
            # Must NOT silently replay epoch-1 batch order on epoch 2!
            self.assertNotEqual(legacy_ep2_batches[0], cont_batches[0])

    def test_amp_skipped_optimizer_step_is_counted_separately_from_effective_updates(self) -> None:
        if not V0_CONFIG_PATH.is_file() or not torch.cuda.is_available():
            self.skipTest("CUDA or official V0 config not available for AMP step-skip test.")
        base_cfg = load_training_config(V0_CONFIG_PATH)
        if not Path(base_cfg.snapshot_dir).is_dir():
            self.skipTest("Local V0 snapshot not present.")

        with tempfile.TemporaryDirectory() as td:
            cfg = replace(
                base_cfg,
                models_root=str(Path(td) / "models"),
                experiments_root=str(Path(td) / "experiments"),
                seed=42,
                device="cuda",
                amp=True,
                epochs=1,
                batch_size=4,
                num_workers=0,
                pin_memory=False,
                persistent_workers=False,
                model=CompactCNNConfig(
                    conv_channels=(8, 12, 16, 16, 16),
                    proj_channels=8,
                    fc_hidden=16,
                    dropout=0.0,
                ),
            )
            orig_scaler_cls = torch.amp.GradScaler
            call_count = {"n": 0}

            class _SimulatedBackoffScaler:
                def __init__(self, *args, **kwargs):
                    self._inner = orig_scaler_cls(*args, **kwargs)
                    self._fake_scale = 65536.0

                def scale(self, loss):
                    return self._inner.scale(loss)

                def unscale_(self, opt):
                    self._inner.unscale_(opt)

                def get_scale(self):
                    return self._fake_scale

                def step(self, opt):
                    call_count["n"] += 1
                    # Simulate AMP inf/nan overflow skip on batch 1 (scale drops), normal step on batch 2
                    if call_count["n"] == 1:
                        return None
                    return self._inner.step(opt)

                def update(self):
                    if call_count["n"] == 1:
                        self._fake_scale *= 0.5
                    self._inner.update()

                def state_dict(self):
                    return self._inner.state_dict()

                def load_state_dict(self, sd):
                    self._inner.load_state_dict(sd)

            with patch("torch.amp.GradScaler", side_effect=lambda *a, **kw: _SimulatedBackoffScaler(*a, **kw)):
                res = train_bc_model(
                    cfg,
                    run_id="amp_skip_test",
                    enable_ansi=False,
                    max_train_batches=2,
                    max_val_batches=1,
                )
            self.assertEqual(res.status, "completed")
            timing = res.run_state["timing"]
            self.assertEqual(timing["optimizer_steps_attempted"], 2)
            self.assertEqual(timing["optimizer_steps_skipped_amp"], 1)
            self.assertEqual(timing["optimizer_steps_total"], 1)
            self.assertEqual(res.history[0]["optimizer_steps_attempted"], 2)
            self.assertEqual(res.history[0]["optimizer_steps_skipped_amp"], 1)
            self.assertEqual(res.history[0]["optimizer_steps_total"], 1)


class TestPredictionsIntegrityAndSessionElapsed(unittest.TestCase):
    """MEDIUM-5: SHA-256 verification on predictions.parquet & per-session elapsed_s in top_errors."""

    def test_verify_predictions_parquet_integrity_verified_tampered_and_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pred_path = Path(td) / "predictions.parquet"
            pred_path.write_bytes(b"parquet-payload-v1")
            digest = sha256_file(pred_path)

            # 1. Verified match
            res_ok = verify_predictions_parquet_integrity(
                pred_path,
                {"predictions_parquet_sha256": digest, "predictions_parquet_bytes": pred_path.stat().st_size},
            )
            self.assertEqual(res_ok["status"], "verified_against_evaluation_checksum")
            self.assertEqual(res_ok["recorded_sha256"], digest)
            self.assertEqual(res_ok["current_sha256"], digest)

            # 2. Tampered file fails closed
            pred_path.write_bytes(b"parquet-payload-TAMPERED")
            with self.assertRaises(ValueError):
                verify_predictions_parquet_integrity(
                    pred_path,
                    {"predictions_parquet_sha256": digest},
                )

            # 3. Legacy artifact without recorded checksum explicitly reports historical absence
            res_leg = verify_predictions_parquet_integrity(pred_path, {"checkpoint_sha256": "abc"})
            self.assertEqual(res_leg["status"], "historical_unverified_checksum_absent")
            self.assertIsNone(res_leg["recorded_sha256"])
            self.assertEqual(res_leg["current_sha256_at_comparison"], sha256_file(pred_path))
            self.assertIn("retroactive", res_leg["note"])

    def test_top_errors_elapsed_s_is_computed_per_session(self) -> None:
        # Two sessions with completely different monotonic clock origins (8000 seconds apart)
        y_true = np.array([
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.9, 0.0],  # huge error in session B at +0.05s from session B start
        ])
        y_pred = np.array([
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.5, 0.0, -0.9, 0.0],
        ])
        session_ids = ["sess_A", "sess_A", "sess_B", "sess_B"]
        segment_ids = [0, 0, 0, 0]
        frame_ids = [0, 1, 0, 1]
        capture_ns = [
            1_000_000_000_000,
            1_000_050_000_000,
            9_000_000_000_000,
            9_000_050_000_000,
        ]
        diag = compute_prediction_diagnostics(
            y_true,
            y_pred,
            session_ids=session_ids,
            segment_ids=segment_ids,
            frame_ids=frame_ids,
            capture_ns=capture_ns,
            top_k_errors=2,
        )
        top0 = diag["top_errors"][0]
        self.assertEqual(top0["session_id"], "sess_B")
        self.assertEqual(top0["frame_id"], 1)
        # Must be 0.05s (relative to sess_B start), NOT 8000.05s!
        self.assertAlmostEqual(top0["elapsed_s"], 0.05, places=3)


class TestCompareBC01V5ProgressFeedback(unittest.TestCase):
    """Section 8: Verify scripts/compare_bc01_v5.py emits flushed progress feedback in isolated execution."""

    def test_compare_v5_isolated_execution_prints_progress_and_integrity_status(self) -> None:
        script_path = REPO_ROOT / "scripts" / "compare_bc01_v5.py"
        spec = importlib.util.spec_from_file_location("compare_bc01_v5_mod", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        if not (mod.MODELS / "bc01_v3_full_seed42" / "best.pt").is_file():
            self.skipTest("Local V3 checkpoint not present for isolated comparator progress test.")

        def _complementary_fixture(path, *, expected_capture_sha256):
            return dict(
                session_id=path.name,
                targets=np.zeros((8, 4), dtype=np.float64),
                segment_ids=[0] * 8,
                frame_ids=list(range(8)),
                capture_ns=list(range(0, 400_000_000, 50_000_000)),
                frames_rgb_uint8=np.zeros((8, 126, 224, 3), dtype=np.uint8),
                original_mp4_sha256=expected_capture_sha256,
                semantic_digest="fixture",
                eligible_frames=8,
            )

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "cmp_out"
            buf = io.StringIO()
            with (
                patch.object(mod, "RUNS", {"V3": "bc01_v3_full_seed42"}),
                patch.object(mod, "_load_verified_complementary_session", side_effect=_complementary_fixture),
                contextlib.redirect_stdout(buf),
            ):
                mod.compare(out_dir, torch.device("cpu"), allow_pending=False)
            out = buf.getvalue()
            self.assertIn("Iniciando comparacao BC-01 V3/V4/V5", out)
            self.assertIn("Verificando integridade do snapshot congelado V3", out)
            self.assertIn("Verificando integridade dos checkpoints oficiais", out)
            self.assertIn("Avaliando checkpoint [1/1] V3", out)
            self.assertIn("Integridade de predictions.parquet (V3): historical_unverified_checksum_absent", out)
            self.assertIn("Inferencia na sessao complementar [1/2]", out)
            self.assertIn("Comparacao finalizada com sucesso", out)
            self.assertTrue((out_dir / "comparison.md").is_file())
            self.assertTrue((out_dir / "comparison.json").is_file())
            self.assertTrue((out_dir / "metrics_by_axis.csv").is_file())


if __name__ == "__main__":
    unittest.main()
