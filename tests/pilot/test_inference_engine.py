"""Unit & controlled offline equivalence tests for E06-I1 Real-Time Inference Engine.

Uses isolated synthetic fixtures by default, plus optional non-holdout verification
against local V3 checkpoints (NEVER touching protected test/ood holdouts).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from neuropilot.bc.action_representation import ActionRepresentation
from neuropilot.bc.models.registry import build_model_from_config
from neuropilot.bc.training.trainer import load_model_from_checkpoint, sha256_file
from neuropilot.bc.transforms import RGBNormalizer, rgb_uint8_to_tensor
from neuropilot.pilot.config import REPO_ROOT, ShadowRuntimeConfig
from neuropilot.pilot.contracts import PhysicalCommand, PilotSafetyError
from neuropilot.pilot.inference import RealTimeInferenceEngine
from neuropilot.pilot.model_loader import (
    CheckpointTrustError,
    LoadedPilotModel,
    inspect_checkpoint,
    load_validated_model,
)
from neuropilot.pilot.preprocessing import FramePreprocessor


def _save_synthetic_checkpoint(
    models_root: Path,
    run_id: str,
    *,
    architecture: str = "CompactCNN",
    sequence_length: int = 1,
    action_representation: str = "physical_sigmoid",
    filename: str = "best.pt",
    corrupt_sha: bool = False,
) -> Path:
    run_dir = models_root / "BC-01" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model_cfg: dict[str, object] = {
        "architecture": architecture,
        "input_height": 126,
        "input_width": 224,
        "dropout": 0.0,
    }
    if architecture == "CompactCNN":
        model_cfg["action_representation"] = action_representation
    elif architecture in ("CompactCNNGRU", "CompactCNNLSTM"):
        model_cfg["sequence_length"] = sequence_length
    model = build_model_from_config(model_cfg, load_pretrained=False)
    model.eval()
    ckpt_path = run_dir / filename
    serialized_cfg = model.config.to_dict() if hasattr(model, "config") and hasattr(model.config, "to_dict") else model_cfg
    payload: dict[str, object] = {
        "model_state_dict": model.state_dict(),
        "model_config": serialized_cfg,
        "normalization": {
            "mean": [0.5, 0.5, 0.5],
            "std": [0.25, 0.25, 0.25],
            "policy": "synthetic_unit_test",
        },
        "epoch": 5,
        "best_epoch": 5,
        "seed": 42,
        "target_hz": 20,
        "sequence_length": sequence_length,
        "snapshot_id": "synthetic_v3",
        "snapshot_manifest_digest": "0" * 64,
    }
    if architecture == "CompactCNN":
        payload["action_contract"] = ActionRepresentation(action_representation).metadata()
    torch.save(payload, ckpt_path)
    digest = "f" * 64 if corrupt_sha else sha256_file(ckpt_path)
    (run_dir / "run_state.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "completed",
                "promotable": True,
                "checkpoints": {"best.pt": {"sha256": digest}},
                "best_epoch": 5,
            }
        ),
        encoding="utf-8",
    )
    return ckpt_path


class TestInferenceContractsAndEngine(unittest.TestCase):
    def test_config_forbids_actuation(self) -> None:
        with self.assertRaises(PilotSafetyError):
            ShadowRuntimeConfig(mode="autonomous", actuation_enabled=False)
        with self.assertRaises(PilotSafetyError):
            ShadowRuntimeConfig(mode="shadow_only", actuation_enabled=True)

    def test_physical_command_bounds_and_finiteness(self) -> None:
        cmd = PhysicalCommand(throttle=0.5, yaw=-0.25, pitch=0.1, roll=0.0)
        self.assertEqual(cmd.as_tuple(), (0.5, -0.25, 0.1, 0.0))
        with self.assertRaises(PilotSafetyError):
            PhysicalCommand(throttle=1.2, yaw=0.0, pitch=0.0, roll=0.0)
        with self.assertRaises(PilotSafetyError):
            PhysicalCommand(throttle=-0.1, yaw=0.0, pitch=0.0, roll=0.0)
        with self.assertRaises(PilotSafetyError):
            PhysicalCommand(throttle=0.5, yaw=float("nan"), pitch=0.0, roll=0.0)
        with self.assertRaises(PilotSafetyError):
            PhysicalCommand(throttle=0.5, yaw=0.0, pitch=float("inf"), roll=0.0)

    def test_untrusted_external_and_non_best_checkpoints_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            outside_root = root / "external"
            ext_ckpt = _save_synthetic_checkpoint(outside_root, "ext_run")
            with self.assertRaises(CheckpointTrustError):
                load_validated_model(ext_ckpt, device="cpu", models_root=models_root)

            last_ckpt = _save_synthetic_checkpoint(models_root, "run_last", filename="last.pt")
            with self.assertRaises(CheckpointTrustError):
                load_validated_model(last_ckpt, device="cpu", models_root=models_root)

            bad_sha = _save_synthetic_checkpoint(models_root, "run_corrupt", corrupt_sha=True)
            with self.assertRaises(CheckpointTrustError):
                load_validated_model(bad_sha, device="cpu", models_root=models_root)

    def test_preprocessing_matches_bc_transforms_exactly(self) -> None:
        norm = RGBNormalizer(mean=(0.562217, 0.652098, 0.680809), std=(0.269816, 0.173881, 0.233058))
        prep = FramePreprocessor(input_height=126, input_width=224, normalizer=norm, sequence_length=1)
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 256, size=(126, 224, 3), dtype=np.uint8)
        out = prep.push_and_build(frame, capture_ns=1_000_000_000)
        self.assertIsNotNone(out)
        assert out is not None
        expected = rgb_uint8_to_tensor(frame, norm).unsqueeze(0)
        self.assertEqual(tuple(out.tensor.shape), (1, 3, 126, 224))
        self.assertLess(float(torch.max(torch.abs(out.tensor - expected))), 1e-7)

    def test_temporal_causal_buffer_enforces_window_and_monotonicity(self) -> None:
        norm = RGBNormalizer(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
        prep = FramePreprocessor(input_height=126, input_width=224, normalizer=norm, sequence_length=8)
        frame = np.zeros((126, 224, 3), dtype=np.uint8)
        for i in range(7):
            self.assertIsNone(prep.push_and_build(frame, capture_ns=1_000_000_000 + i * 50_000_000))
        ready = prep.push_and_build(frame, capture_ns=1_000_000_000 + 7 * 50_000_000)
        self.assertIsNotNone(ready)
        assert ready is not None
        self.assertEqual(tuple(ready.tensor.shape), (1, 8, 3, 126, 224))
        with self.assertRaises(PilotSafetyError):
            prep.push_and_build(frame, capture_ns=1_000_000_000 + 6 * 50_000_000)

    def test_v3_v5a_v5b_compatibility_and_zero_double_throttle_decode(self) -> None:
        """Regression proof: V3, V5-A (normalized_sigmoid), and V5-B (normalized_tanh) match
        `load_model_from_checkpoint()` bit-for-bit with ZERO double inverse transform."""
        with tempfile.TemporaryDirectory() as td:
            models_root = Path(td) / "models"
            exp_root = Path(td) / "experiments"
            rng = np.random.default_rng(123)
            frame = rng.integers(0, 256, size=(126, 224, 3), dtype=np.uint8)

            for run_id, rep in (
                ("bc01_v3_synth", "physical_sigmoid"),
                ("bc01_v5a_synth", "normalized_sigmoid"),
                ("bc01_v5b_synth", "normalized_tanh"),
            ):
                ckpt = _save_synthetic_checkpoint(models_root, run_id, action_representation=rep)
                loaded = load_validated_model(ckpt, device="cpu", models_root=models_root, experiments_root=exp_root)
                self.assertEqual(loaded.contract["public_output_space"], "physical")
                self.assertTrue(loaded.contract["forward_returns_physical"])
                self.assertFalse(loaded.contract["apply_external_throttle_decode"])

                engine = RealTimeInferenceEngine(loaded, precision="fp32")
                res = engine.predict_frame(frame, capture_ns=1_000_000_000)
                self.assertTrue(res.valid)
                assert res.command is not None

                # Direct reference from official BC loader
                ref_model, ref_payload = load_model_from_checkpoint(ckpt, device="cpu")
                ref_norm = RGBNormalizer.from_dict(ref_payload["normalization"])
                x_ref = rgb_uint8_to_tensor(frame, ref_norm).unsqueeze(0)
                with torch.inference_mode():
                    y_ref = ref_model(x_ref).squeeze(0).numpy()

                pred_arr = np.array(res.command.as_tuple(), dtype=np.float64)
                np.testing.assert_allclose(pred_arr, y_ref, atol=1e-6, rtol=0.0)

                # Explicit check that a double decode ((t + 1) / 2) would differ whenever t != 1.0
                if abs(float(y_ref[0]) - 1.0) > 1e-4:
                    double_decoded = (float(y_ref[0]) + 1.0) / 2.0
                    self.assertGreater(abs(res.command.throttle - double_decoded), 1e-5)

    def test_temporal_model_engine_returns_invalid_until_context_ready(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            models_root = Path(td) / "models"
            ckpt = _save_synthetic_checkpoint(
                models_root, "bc04_synth", architecture="CompactCNNGRU", sequence_length=4
            )
            loaded = load_validated_model(ckpt, device="cpu", models_root=models_root, experiments_root=Path(td))
            eng = RealTimeInferenceEngine(loaded, precision="fp32")
            frame = np.full((126, 224, 3), 100, dtype=np.uint8)
            for i in range(3):
                r = eng.predict_frame(frame, capture_ns=1_000_000_000 + i * 50_000_000)
                self.assertFalse(r.valid)
                self.assertEqual(r.invalid_reason, "insufficient_temporal_context")
            r4 = eng.predict_frame(frame, capture_ns=1_000_000_000 + 3 * 50_000_000)
            self.assertTrue(r4.valid)
            self.assertIsNotNone(r4.command)

    def test_inference_exception_captured_safely(self) -> None:
        class _BrokenModel(torch.nn.Module):
            def forward(self, _x):
                return torch.tensor([[float("nan"), 0.0, 0.0, 0.0]])

        with tempfile.TemporaryDirectory() as td:
            models_root = Path(td) / "models"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_broken")
            loaded = load_validated_model(ckpt, device="cpu", models_root=models_root, experiments_root=Path(td))
            broken = LoadedPilotModel(
                descriptor=loaded.descriptor,
                model=_BrokenModel(),
                normalizer=loaded.normalizer,
                device=torch.device("cpu"),
                input_shape=loaded.input_shape,
                contract=loaded.contract,
            )
            eng = RealTimeInferenceEngine(broken, precision="fp32")
            res = eng.predict_frame(np.zeros((126, 224, 3), dtype=np.uint8), capture_ns=1_000_000_000)
            self.assertFalse(res.valid)
            self.assertIsNone(res.command)
            self.assertIn("PilotSafetyError", res.invalid_reason or "")

    def test_real_official_candidates_offline_equivalence_if_present(self) -> None:
        """Test A: verify exact offline numerical equivalence on real official best.pt checkpoints
        using synthetic + non-holdout images (NEVER accessing test/ood holdouts)."""
        models_root = REPO_ROOT / "models" / "behavioral_cloning"
        exp_root = REPO_ROOT / "experiments" / "behavioral_cloning"
        candidates = (
            "bc01_v3_full_seed42",
            "bc01_v5b_tanh_seed42",
            "bc01_v5a_scale_seed42",
            "bc01_v4c_combined_seed42",
            "bc03_mobilenetv3_seed42",
        )
        if not (models_root / "BC-01" / "bc01_v5b_tanh_seed42" / "best.pt").is_file():
            self.skipTest("Local official BC checkpoints not present in workspace.")

        rng = np.random.default_rng(2026)
        sample_frames = [rng.integers(0, 256, size=(126, 224, 3), dtype=np.uint8) for _ in range(4)]

        for cid in candidates:
            loaded = load_validated_model(cid, device="cpu", models_root=models_root, experiments_root=exp_root)
            try:
                eng = RealTimeInferenceEngine(loaded, precision="fp32")
                ref_model, ref_payload = load_model_from_checkpoint(
                    REPO_ROOT / loaded.descriptor.checkpoint_relpath, device="cpu"
                )
                ref_norm = RGBNormalizer.from_dict(ref_payload["normalization"])
                for idx, fr in enumerate(sample_frames):
                    out = eng.predict_frame(fr, capture_ns=1_000_000_000 + idx * 50_000_000)
                    self.assertTrue(out.valid)
                    assert out.command is not None
                    with torch.inference_mode():
                        ref_y = ref_model(rgb_uint8_to_tensor(fr, ref_norm).unsqueeze(0)).squeeze(0).numpy()
                    np.testing.assert_allclose(
                        np.array(out.command.as_tuple(), dtype=np.float64),
                        ref_y,
                        atol=1e-6,
                        rtol=0.0,
                    )
            finally:
                loaded.unload()


if __name__ == "__main__":
    unittest.main()
