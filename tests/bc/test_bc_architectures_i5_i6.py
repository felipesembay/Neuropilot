"""Comprehensive automated tests for E05-I5/I6 visual & temporal BC architectures, metrics, and pipelines.

Covers all Section 19 mandatory checks:
- Forward pass, input/output shapes, bounded command ranges, finite gradients, AMP FP16
- Configurable T in {4, 8, 16} for BC-04 (GRU) and BC-05 (LSTM), unidirectional enforcement
- Pretrained ResNet18 (BC-02) and MobileNetV3-Small (BC-03): freeze policies, frozen BN eval lock,
  differential LR param groups, ImageNet normalization, provenance metadata + file SHA-256
- Model registry & invalid configuration rejection
- Serialization, checkpoint reload equivalence, backward compatibility with legacy BC-01 v1.0 checkpoints
- Resume with gradient accumulation and differential LR on real V3 snapshot (few batches only)
- Strict temporal causality, segment boundaries, zero leakage, exact target alignment
- Activity metrics (confusion matrix, precision/recall/F1, FAR/FNR, direction/intensity, throttle bands)
- Temporal episode metrics (intrasegment extraction, one-to-one matching, delay vs anticipation vs missed)
- Common-target aligned cross-architecture comparison + holdout protection (test/ood locked)
- All 12 official JSON configs validation + V1/V2.1/V3 snapshot integrity
- Inference benchmark (batch_size=1) including verified FP32 equivalence for visual feature cache
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.activity_metrics import compute_activity_and_natural_piloting_metrics
from neuropilot.bc.evaluation.architecture_comparison import compare_bc_architectures
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint
from neuropilot.bc.evaluation.benchmark import run_inference_benchmark
from neuropilot.bc.evaluation.event_metrics import (
    evaluate_temporal_events,
    extract_axis_episodes,
    match_episodes_one_to_one,
)
from neuropilot.bc.evaluation.metrics import HoldoutProtectedError
from neuropilot.bc.models import (
    CompactCNN,
    CompactCNNConfig,
    CompactCNNGRU,
    CompactCNNGRUConfig,
    CompactCNNLSTM,
    CompactCNNLSTMConfig,
    MobileNetV3SmallBC,
    MobileNetV3SmallBCConfig,
    ResNet18BC,
    ResNet18BCConfig,
    build_model_from_config,
    get_model_input_shape,
    list_registered_architectures,
    resolve_architecture_name,
)
from neuropilot.bc.snapshot import load_and_verify_snapshot
from neuropilot.bc.training.config import BCTrainingConfig, load_training_config
from neuropilot.bc.training.losses import SmoothL1PerAxisLoss
from neuropilot.bc.training.trainer import load_model_from_checkpoint, train_bc_model
from neuropilot.bc.transforms import IMAGENET_NORMALIZER, resolve_normalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_SNAPSHOT = REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2"
REAL_SESSIONS_ROOT = REPO_ROOT / "data" / "sessions"
OFFICIAL_I5_I6_CONFIGS = (
    "bc04_gru_t8_seed42.json",
    "bc04_gru_t8_seed123.json",
    "bc04_gru_t8_seed2026.json",
    "bc05_lstm_t8_seed42.json",
    "bc05_lstm_t8_seed123.json",
    "bc05_lstm_t8_seed2026.json",
    "bc02_resnet18_seed42.json",
    "bc02_resnet18_seed123.json",
    "bc02_resnet18_seed2026.json",
    "bc03_mobilenetv3_seed42.json",
    "bc03_mobilenetv3_seed123.json",
    "bc03_mobilenetv3_seed2026.json",
)


class TestNewArchitecturesAndRegistry(unittest.TestCase):
    def test_registry_selection_and_invalid_architecture(self) -> None:
        regs = list_registered_architectures()
        for name in ("CompactCNN", "ResNet18BC", "MobileNetV3SmallBC", "CompactCNNGRU", "CompactCNNLSTM"):
            self.assertIn(name, regs)
        self.assertEqual(resolve_architecture_name("resnet18"), "ResNet18BC")
        self.assertEqual(resolve_architecture_name("mobilenetv3"), "MobileNetV3SmallBC")
        self.assertEqual(resolve_architecture_name("cnn_gru"), "CompactCNNGRU")
        self.assertEqual(resolve_architecture_name("cnn_lstm"), "CompactCNNLSTM")
        with self.assertRaises(ValueError):
            resolve_architecture_name("TransformerMagic9000")

    def test_forward_shapes_bounds_and_finite_gradients_all_four_new_models(self) -> None:
        crit = SmoothL1PerAxisLoss(beta=0.1)
        specs = [
            {"architecture": "CompactCNNGRU", "sequence_length": 4},
            {"architecture": "CompactCNNGRU", "sequence_length": 8},
            {"architecture": "CompactCNNGRU", "sequence_length": 16},
            {"architecture": "CompactCNNLSTM", "sequence_length": 4},
            {"architecture": "CompactCNNLSTM", "sequence_length": 8},
            {"architecture": "CompactCNNLSTM", "sequence_length": 16},
            {"architecture": "ResNet18BC", "pretrained": True, "freeze_policy": "partial_finetune"},
            {"architecture": "MobileNetV3SmallBC", "pretrained": True, "freeze_policy": "partial_finetune"},
        ]
        for cfg_dict in specs:
            model = build_model_from_config(cfg_dict, load_pretrained=True)
            model.train()
            in_shape = get_model_input_shape(model, batch_size=2)
            x = torch.randn(*in_shape)
            tgt = torch.tensor([[0.5, 0.1, -0.2, 0.3], [0.8, -0.4, 0.5, -0.1]], dtype=torch.float32)
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 4))
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue((out[:, 0] >= 0.0).all() and (out[:, 0] <= 1.0).all())
            self.assertTrue((out[:, 1:] >= -1.0).all() and (out[:, 1:] <= 1.0).all())

            loss, _ = crit(out, tgt)
            loss.backward()
            has_grad = False
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, f"Missing grad on trainable param {name}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name}")
                    has_grad = True
                else:
                    self.assertIsNone(p.grad, f"Frozen param {name} unexpectedly received grad")
            self.assertTrue(has_grad)

            tr = model.trace_architecture(batch_size=1)
            self.assertGreater(tr["parameters"]["total"], 0)
            self.assertGreater(tr["macs_per_sample"], 0)
            self.assertEqual(tr["flops_per_sample"], 2 * tr["macs_per_sample"])

    def test_gru_vs_lstm_structural_equivalence_and_independent_sequence_reset(self) -> None:
        gru = CompactCNNGRU(CompactCNNGRUConfig(sequence_length=8))
        lstm = CompactCNNLSTM(CompactCNNLSTMConfig(sequence_length=8))
        pg = gru.count_parameters()
        pl = lstm.count_parameters()
        self.assertEqual(pg["encoder"], pl["encoder"])
        self.assertEqual(pg["head"], pl["head"])
        self.assertGreater(pl["temporal"], pg["temporal"])

        # Independent sequences must produce identical outputs regardless of call order (no leaked hidden state)
        gru.eval()
        lstm.eval()
        x1 = torch.randn(1, 8, 3, 126, 224)
        x2 = torch.randn(1, 8, 3, 126, 224)
        with torch.no_grad():
            y1_a = gru(x1)
            _ = gru(x2)
            y1_b = gru(x1)
            self.assertTrue(torch.allclose(y1_a, y1_b, atol=1e-6))

            z1_a = lstm(x1)
            _ = lstm(x2)
            z1_b = lstm(x1)
            self.assertTrue(torch.allclose(z1_a, z1_b, atol=1e-6))

    def test_transfer_learning_freeze_policies_frozen_bn_eval_and_metadata(self) -> None:
        for cls, cfg_cls in ((ResNet18BC, ResNet18BCConfig), (MobileNetV3SmallBC, MobileNetV3SmallBCConfig)):
            m_frozen = cls(cfg_cls(pretrained=True, freeze_policy="frozen_backbone"), load_pretrained=True)
            m_partial = cls(cfg_cls(pretrained=True, freeze_policy="partial_finetune"), load_pretrained=True)
            m_full = cls(cfg_cls(pretrained=True, freeze_policy="full_finetune"), load_pretrained=True)

            pf = m_frozen.count_parameters()
            pp = m_partial.count_parameters()
            pu = m_full.count_parameters()
            self.assertEqual(pf["total"], pp["total"])
            self.assertEqual(pp["total"], pu["total"])
            self.assertEqual(pf["trainable"], pf["head"])
            self.assertGreater(pp["trainable"], pf["trainable"])
            self.assertLess(pp["trainable"], pu["trainable"])
            self.assertEqual(pu["trainable"], pu["total"])

            # Frozen BatchNorm2d must stay in eval mode even when model.train() is called
            m_partial.train()
            for mod in m_partial.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    params = list(mod.parameters())
                    if params and all(not p.requires_grad for p in params):
                        self.assertFalse(mod.training)

            meta = m_partial.get_pretrained_metadata()
            self.assertTrue(meta["pretrained"])
            self.assertEqual(meta["weights_id"], "IMAGENET1K_V1")
            self.assertIsNotNone(meta["weights_file_sha256"])
            self.assertEqual(len(meta["weights_file_sha256"]), 64)
            self.assertEqual(meta["normalization"]["mean"], [0.485, 0.456, 0.406])
            self.assertEqual(meta["normalization"]["std"], [0.229, 0.224, 0.225])

            groups = m_partial.get_parameter_groups(backbone_lr=1e-4, head_lr=3e-4)
            self.assertEqual(len(groups), 2)
            self.assertEqual(groups[0]["lr"], 1e-4)
            self.assertEqual(groups[1]["lr"], 3e-4)

    def test_invalid_configs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CompactCNNGRUConfig(bidirectional=True)
        with self.assertRaises(ValueError):
            CompactCNNLSTMConfig(bidirectional=True)
        with self.assertRaises(ValueError):
            CompactCNNGRUConfig(sequence_length=3)
        with self.assertRaises(ValueError):
            ResNet18BCConfig(freeze_policy="magic_freeze")
        with self.assertRaises(ValueError):
            # Sequence length mismatch between training config and model
            BCTrainingConfig(
                experiment_id="BC-04",
                sequence_length=1,
                model=CompactCNNGRUConfig(sequence_length=8),
            )
        with self.assertRaises(ValueError):
            # Pretrained model with non-ImageNet normalization must be rejected
            BCTrainingConfig(
                experiment_id="BC-02",
                normalization_policy="official_snapshot_v3_train_only",
                sequence_length=1,
                model=ResNet18BCConfig(pretrained=True),
            )
        with self.assertRaises(ValueError):
            BCTrainingConfig(grad_accum_steps=0)
        with self.assertRaises(ValueError):
            BCTrainingConfig(backbone_lr=0.0)

    def test_amp_fp16_cuda_forward_and_backward_all_four_new_models(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dev = torch.device("cuda:0")
        crit = SmoothL1PerAxisLoss(beta=0.1)
        for arch in ("CompactCNNGRU", "CompactCNNLSTM", "ResNet18BC", "MobileNetV3SmallBC"):
            model = build_model_from_config({"architecture": arch}, load_pretrained=False).to(dev).train()
            x = torch.randn(*get_model_input_shape(model, batch_size=2), device=dev)
            tgt = torch.zeros(2, 4, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                out = model(x)
                loss, _ = crit(out, tgt)
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            torch.cuda.synchronize(dev)


class TestActivityAndEventMetrics(unittest.TestCase):
    def test_activity_confusion_matrix_direction_intensity_and_undefined_cases(self) -> None:
        # Axis yaw: center 0.0, active threshold 0.05
        # idx 0: true=+0.4 (act), pred=+0.3 (act, same dir) -> TP
        # idx 1: true=-0.6 (act, extreme), pred=+0.2 (act, wrong dir) -> TP (active) but wrong dir
        # idx 2: true=+0.3 (act), pred=0.01 (neut) -> FN
        # idx 3: true=0.01 (neut), pred=0.20 (act) -> FP
        # idx 4: true=0.00 (neut), pred=-0.02 (neut) -> TN
        y_true = np.array([
            [0.8, +0.40, 0.00, 0.00],
            [0.2, -0.60, 0.00, 0.00],
            [0.5, +0.30, 0.00, 0.00],
            [0.6, +0.01, 0.00, 0.00],
            [0.9,  0.00, 0.00, 0.00],
        ], dtype=np.float64)
        y_pred = np.array([
            [0.75, +0.30, 0.00, 0.00],
            [0.25, +0.20, 0.00, 0.00],
            [0.50, +0.01, 0.00, 0.00],
            [0.58, +0.20, 0.00, 0.00],
            [0.85, -0.02, 0.00, 0.00],
        ], dtype=np.float64)
        sids = ["s1"] * 5
        segs = [0] * 5
        caps = [i * 50_000_000 for i in range(5)]

        res = compute_activity_and_natural_piloting_metrics(
            y_true, y_pred, session_ids=sids, segment_ids=segs, capture_ns=caps
        )
        yaw = res["per_axis"]["yaw"]
        self.assertEqual(yaw["confusion_matrix"], {"tp": 2, "fp": 1, "fn": 1, "tn": 1})
        self.assertAlmostEqual(yaw["active_precision"], 2 / 3, places=6)
        self.assertAlmostEqual(yaw["active_recall"], 2 / 3, places=6)
        self.assertAlmostEqual(yaw["active_f1"], 2 / 3, places=6)
        self.assertAlmostEqual(yaw["false_activation_rate"], 0.5, places=6)
        self.assertAlmostEqual(yaw["false_negative_rate"], 1 / 3, places=6)
        self.assertAlmostEqual(yaw["direction_and_intensity"]["direction_accuracy_on_both_active"], 0.5, places=6)
        self.assertEqual(yaw["direction_and_intensity"]["direction_accuracy_on_both_active_den"], 2)
        self.assertEqual(yaw["direction_and_intensity"]["extreme_count"], 1)

        # Pitch has zero active samples -> recall, FNR, and direction accuracy on true active must be None!
        pitch = res["per_axis"]["pitch"]
        self.assertIsNone(pitch["active_recall"])
        self.assertIsNone(pitch["false_negative_rate"])
        self.assertIsNone(pitch["direction_and_intensity"]["direction_accuracy_on_true_active"])

        # Throttle power bands & transitions present and documented
        self.assertIn("power_bands", res["throttle_power_analysis"])
        self.assertIn("transitions", res["throttle_power_analysis"])
        self.assertEqual(res["per_axis"]["throttle"]["activity_definition_note"], "statistical_center_reference_not_zero_power")

    def test_temporal_episode_extraction_one_to_one_matching_and_delay_vs_anticipation(self) -> None:
        # 20 frames @ 50 ms each; segment boundary between idx 9 and 10
        n = 20
        sids = ["s1"] * n
        segs = [0] * 10 + [1] * 10
        caps = [i * 50_000_000 for i in range(10)] + [1_000_000_000 + i * 50_000_000 for i in range(10)]

        y_true = np.zeros((n, 4), dtype=np.float64)
        y_pred = np.zeros((n, 4), dtype=np.float64)
        y_true[:, 0] = 0.5
        y_pred[:, 0] = 0.5

        # Seg 0: true pitch episode at frames 2..4 (+0.5); pred episode delayed by +100ms at frames 4..6 (+0.4)
        y_true[2:5, 2] = 0.5
        y_pred[4:7, 2] = 0.4
        # Seg 0: true roll episode at frames 7..9 (-0.6), crosses segment boundary? No, seg 1 frame 10 is separate!
        y_true[7:10, 3] = -0.6
        y_true[10:12, 3] = -0.6  # Separate episode in segment 1!
        # Pred anticipates seg 0 roll by -50ms (frames 6..8) and misses seg 1 roll completely
        y_pred[6:9, 3] = -0.5
        # Pred also emits a spurious roll episode in seg 1 at frames 16..17
        y_pred[16:18, 3] = +0.3

        # Verify segment boundary splits roll into 2 true episodes
        roll_eps = extract_axis_episodes(y_true[:, 3], axis="roll", session_ids=sids, segment_ids=segs, capture_ns=caps)
        self.assertEqual(len(roll_eps), 2)
        self.assertEqual(roll_eps[0].segment_id, 0)
        self.assertEqual(roll_eps[1].segment_id, 1)

        ev = evaluate_temporal_events(y_true, y_pred, session_ids=sids, segment_ids=segs, capture_ns=caps, tolerance_ms=150.0)
        p_ev = ev["per_axis"]["pitch"]
        self.assertEqual(p_ev["matched_episodes"], 1)
        self.assertAlmostEqual(p_ev["onset_delay_ms"]["mean"], +100.0, places=3)
        self.assertEqual(p_ev["onset_delay_ms"]["n_delayed"], 1)
        self.assertEqual(p_ev["onset_delay_ms"]["n_anticipated"], 0)

        r_ev = ev["per_axis"]["roll"]
        self.assertEqual(r_ev["n_true_episodes"], 2)
        self.assertEqual(r_ev["n_pred_episodes"], 2)
        self.assertEqual(r_ev["matched_episodes"], 1)
        self.assertEqual(r_ev["missed_episodes"], 1)
        self.assertEqual(r_ev["spurious_episodes"], 1)
        self.assertAlmostEqual(r_ev["onset_delay_ms"]["mean"], -50.0, places=3)
        self.assertEqual(r_ev["onset_delay_ms"]["n_anticipated"], 1)

        # Verify one-to-one matching prevents duplicate counting when 2 predicted episodes overlap 1 true episode
        y_pred_dup = np.zeros(10, dtype=np.float64)
        y_true_one = np.zeros(10, dtype=np.float64)
        y_true_one[2:8] = 0.5
        y_pred_dup[2:4] = 0.4
        y_pred_dup[6:8] = 0.4
        g_eps = extract_axis_episodes(y_true_one, axis="pitch", session_ids=["s"] * 10, segment_ids=[0] * 10, capture_ns=[i * 50_000_000 for i in range(10)])
        p_eps = extract_axis_episodes(y_pred_dup, axis="pitch", session_ids=["s"] * 10, segment_ids=[0] * 10, capture_ns=[i * 50_000_000 for i in range(10)])
        m = match_episodes_one_to_one(g_eps, p_eps, tolerance_ms=150.0)
        self.assertEqual(m["n_true_episodes"], 1)
        self.assertEqual(m["n_pred_episodes"], 2)
        self.assertEqual(m["matched_episodes"], 1)
        self.assertEqual(m["spurious_episodes"], 1)


class TestRealV3IntegrationCheckpointsAndComparison(unittest.TestCase):
    def test_all_12_official_configs_valid_and_v3_snapshot_integrity_and_causality(self) -> None:
        manifest = load_and_verify_snapshot(V3_SNAPSHOT, sessions_root=REAL_SESSIONS_ROOT, verify_source_eligibility=True)
        for fname in OFFICIAL_I5_I6_CONFIGS:
            cfg = load_training_config(REPO_ROOT / "configs" / "bc" / fname)
            self.assertEqual(Path(cfg.snapshot_dir).name, V3_SNAPSHOT.name)
            self.assertEqual(cfg.effective_batch_size, 64)
            self.assertEqual(cfg.axis_weights, (1.0, 1.0, 1.0, 1.0))
            self.assertEqual(cfg.loss, "smooth_l1")
            self.assertAlmostEqual(cfg.smooth_l1_beta, 0.10)

        # Verify causal ordering, segment integrity, and exact target alignment for T=8 on val
        ds_t1 = BCDataset(V3_SNAPSHOT, split="val", sequence_length=1, normalize=False, verify_source_eligibility=False, manifest=manifest)
        ds_t8 = BCDataset(V3_SNAPSHOT, split="val", sequence_length=8, normalize=True, verify_source_eligibility=False, manifest=manifest)
        self.assertEqual(len(ds_t1), 602)
        self.assertEqual(len(ds_t8), 595)

        t1_by_key = {
            (m["session_id"], m["segment_id"], m["frame_id"], m["capture_ns"]): m
            for m in (ds_t1.get_sample_metadata(i) for i in range(len(ds_t1)))
        }
        for idx in (0, len(ds_t8) // 2, len(ds_t8) - 1):
            win_meta = ds_t8.get_window_metadata(idx)
            self.assertEqual(len(win_meta), 8)
            sids = {m["session_id"] for m in win_meta}
            segs = {m["segment_id"] for m in win_meta}
            self.assertEqual(len(sids), 1)
            self.assertEqual(len(segs), 1)
            caps = [m["capture_ns"] for m in win_meta]
            self.assertEqual(caps, sorted(caps))
            self.assertTrue(all(caps[i] < caps[i + 1] for i in range(len(caps) - 1)))
            sample = ds_t8[idx]
            self.assertEqual(tuple(sample["image"].shape), (8, 3, 126, 224))
            last = win_meta[-1]
            self.assertEqual(sample["frame_id"], last["frame_id"])
            ref = t1_by_key[(last["session_id"], last["segment_id"], last["frame_id"], last["capture_ns"])]
            np.testing.assert_allclose(
                sample["target"].numpy(),
                [ref["throttle"], ref["yaw"], ref["pitch"], ref["roll"]],
                atol=1e-6,
            )

        # Verify ImageNet normalizer vs snapshot normalizer produce distinct normalized tensors
        norm_snap, _ = resolve_normalizer("official_snapshot_v3_train_only", manifest["normalization"])
        norm_imnet, _ = resolve_normalizer("imagenet_official", manifest["normalization"])
        self.assertEqual(norm_imnet, IMAGENET_NORMALIZER)
        self.assertNotEqual(norm_snap.mean, norm_imnet.mean)

    def test_legacy_bc01_v1_0_checkpoint_backward_compatibility(self) -> None:
        legacy_ckpt = REPO_ROOT / "models" / "behavioral_cloning" / "BC-01" / "bc01_v3_full_seed42" / "best.pt"
        if legacy_ckpt.is_file():
            model, ckpt = load_model_from_checkpoint(legacy_ckpt, device="cpu")
            self.assertIsInstance(model, CompactCNN)
            self.assertEqual(ckpt.get("checkpoint_format_version"), "1.0")
            out = model(torch.randn(1, 3, 126, 224))
            self.assertEqual(tuple(out.shape), (1, 4))
        else:
            # Fallback synthetic v1.0 checkpoint check
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "legacy.pt"
                m = CompactCNN(CompactCNNConfig())
                torch.save({"checkpoint_format_version": "1.0", "model_config": m.config.to_dict(), "model_state_dict": m.state_dict()}, p)
                loaded, _ = load_model_from_checkpoint(p, device="cpu")
                self.assertIsInstance(loaded, CompactCNN)

    def test_temporal_gru_and_pretrained_resnet_train_resume_eval_and_common_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. BC-04 GRU T=8 smoke train (1 epoch, 2 batches, grad_accum=2) + resume (epoch 2) + eval
            gru_cfg = BCTrainingConfig(
                config_version="1.1",
                experiment_id="BC-04",
                experiment_name="bc04_unit_smoke",
                regime="v3_temporal_t8",
                snapshot_dir=str(V3_SNAPSHOT),
                sessions_root=str(REAL_SESSIONS_ROOT),
                models_root=str(tmp / "models"),
                experiments_root=str(tmp / "experiments"),
                normalization_policy="official_snapshot_v3_train_only",
                sequence_length=8,
                seed=42,
                device="cpu",
                amp=False,
                batch_size=4,
                grad_accum_steps=2,
                num_workers=0,
                pin_memory=False,
                persistent_workers=False,
                epochs=1,
                grad_clip_norm=1.0,
                model=CompactCNNGRUConfig(sequence_length=8),
            )
            res1 = train_bc_model(gru_cfg, run_id="gru_smoke_s42", enable_ansi=False, max_train_batches=2, max_val_batches=2)
            self.assertEqual(res1.status, "completed")
            self.assertEqual(res1.run_state["timing"]["optimizer_steps_total"], 1)  # 2 batches / accum 2 = 1 step
            self.assertIsNotNone(res1.best_checkpoint_path)

            # Checkpoint reload equivalence
            m_reloaded, ckpt = load_model_from_checkpoint(res1.best_checkpoint_path, device="cpu")
            self.assertEqual(ckpt["checkpoint_format_version"], "1.1")
            self.assertEqual(ckpt["sequence_length"], 8)
            self.assertIn("inference_config", ckpt)
            self.assertIsInstance(m_reloaded, CompactCNNGRU)

            # Resume to epoch 2
            gru_cfg_ep2 = replace(gru_cfg, epochs=2)
            res2 = train_bc_model(
                gru_cfg_ep2,
                resume_from=res1.last_checkpoint_path,
                enable_ansi=False,
                max_train_batches=2,
                max_val_batches=2,
            )
            self.assertEqual(res2.epochs_completed, 2)
            self.assertEqual(res2.run_state["timing"]["optimizer_steps_total"], 2)

            # Evaluate BC-04 on val & verify holdout protection
            ev_gru = evaluate_checkpoint(
                res2.best_checkpoint_path,
                eval_split="val",
                device_str="cpu",
                batch_size=16,
                save_worst_frames=False,
            )
            self.assertEqual(ev_gru["full_eval_samples"], 595)
            self.assertEqual(ev_gru["common_t8_aligned"]["n_samples"], 595)
            self.assertIn("activity_metrics", ev_gru)
            self.assertIn("event_metrics", ev_gru)
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res2.best_checkpoint_path, eval_split="test", device_str="cpu")
            with self.assertRaises(HoldoutProtectedError):
                evaluate_checkpoint(res2.best_checkpoint_path, eval_split="ood", device_str="cpu")

            # 2. BC-02 ResNet18 T=1 smoke train (1 epoch, 2 batches) with ImageNet norm + differential LR + eval
            res_cfg = BCTrainingConfig(
                config_version="1.1",
                experiment_id="BC-02",
                experiment_name="bc02_unit_smoke",
                regime="v3_partial_finetune",
                snapshot_dir=str(V3_SNAPSHOT),
                sessions_root=str(REAL_SESSIONS_ROOT),
                models_root=str(tmp / "models"),
                experiments_root=str(tmp / "experiments"),
                normalization_policy="imagenet_official",
                sequence_length=1,
                seed=42,
                device="cpu",
                amp=False,
                batch_size=4,
                grad_accum_steps=1,
                num_workers=0,
                pin_memory=False,
                persistent_workers=False,
                epochs=1,
                lr=3e-4,
                backbone_lr=1e-4,
                model=ResNet18BCConfig(pretrained=True, freeze_policy="partial_finetune"),
            )
            res_r = train_bc_model(res_cfg, run_id="res_smoke_s42", enable_ansi=False, max_train_batches=2, max_val_batches=2)
            self.assertEqual(res_r.status, "completed")
            ev_res = evaluate_checkpoint(
                res_r.best_checkpoint_path,
                eval_split="val",
                device_str="cpu",
                batch_size=32,
                save_worst_frames=False,
            )
            self.assertEqual(ev_res["full_eval_samples"], 602)
            self.assertEqual(ev_res["common_t8_aligned"]["n_samples"], 595)

            # 3. Cross-architecture aligned comparison over BC-02 (T=1) vs BC-04 (T=8) on identical 595 targets
            comp = compare_bc_architectures(
                snapshot_dir=V3_SNAPSHOT,
                sessions_root=REAL_SESSIONS_ROOT,
                experiments_root=tmp / "experiments",
                models_root=tmp / "models",
                output_dir=tmp / "comparison",
                eval_split="val",
            )
            self.assertEqual(comp["common_aligned_n_samples"], 595)
            self.assertEqual(comp["available_architectures"], ["BC-02", "BC-04"])
            self.assertIn("BC-05", comp["pending_architectures"])
            self.assertTrue((tmp / "comparison" / "architecture_comparison_report.md").is_file())
            self.assertTrue((tmp / "comparison" / "architecture_summary_aligned.csv").is_file())
            self.assertGreater(len(comp["plots"]), 0)
            with self.assertRaises(HoldoutProtectedError):
                compare_bc_architectures(
                    snapshot_dir=V3_SNAPSHOT,
                    sessions_root=REAL_SESSIONS_ROOT,
                    experiments_root=tmp / "experiments",
                    models_root=tmp / "models",
                    output_dir=tmp / "comparison_blocked",
                    eval_split="test",
                )

    def test_inference_benchmark_with_cached_feature_equivalence(self) -> None:
        bench = run_inference_benchmark(
            architecture="CompactCNNGRU",
            sequence_length=8,
            warmup=2,
            iterations=5,
            run_cpu=True,
            run_gpu=torch.cuda.is_available(),
            benchmark_feature_cache=True,
        )
        self.assertEqual(bench["sequence_length"], 8)
        self.assertEqual(bench["input_shape"], [1, 8, 3, 126, 224])
        self.assertIn("cpu_fp32", bench["inference_pure"])
        if torch.cuda.is_available():
            self.assertIn("gpu_fp32", bench["inference_pure"])
            self.assertIn("gpu_amp_fp16", bench["inference_pure"])
            self.assertIsNotNone(bench["transfer_d2h_gpu"])
            cf = bench["cached_visual_feature_benchmark"]
            self.assertIsNotNone(cf)
            self.assertTrue(cf["numerical_equivalence_passed"])
            self.assertLess(cf["numerical_equivalence_fp32_max_abs_diff"], 1e-5)


if __name__ == "__main__":
    unittest.main()
