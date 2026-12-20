from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import json
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from neuropilot.bc.action_representation import ActionRepresentation as Rep, V3_DIGEST
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint
from neuropilot.bc.evaluation.metrics import HoldoutProtectedError
from neuropilot.bc.models.cnn import CompactCNNConfig
from neuropilot.bc.training.config import load_training_config
from neuropilot.bc.training.trainer import load_model_from_checkpoint, train_bc_model

from scripts import compare_bc01_v5 as comparison

ROOT = Path(__file__).resolve().parents[2]


def complementary_fixture(path, *, expected_capture_sha256):
    # Deliberately identical segment/frame numbers across sessions to exercise pooling.
    return dict(session_id=path.name, targets=np.zeros((8, 4)), segment_ids=[0]*8,
                frame_ids=list(range(8)), capture_ns=list(range(0, 400_000_000, 50_000_000)),
                frames_rgb_uint8=np.zeros((8, 126, 224, 3), dtype=np.uint8),
                original_mp4_sha256=expected_capture_sha256, semantic_digest="fixture", eligible_frames=8)


class TestActionRepresentation(unittest.TestCase):
    def test_round_trip_and_equivalence(self):
        physical = torch.linspace(0, 1, 9).unsqueeze(1).repeat(1, 4)
        for rep in (Rep.SCALE, Rep.TANH):
            represented = rep.encode(physical)
            torch.testing.assert_close(represented[:, 0], torch.linspace(-1, 1, 9))
            torch.testing.assert_close(represented[:, 1:], physical[:, 1:])
            torch.testing.assert_close(rep.decode(represented), physical)
        logits = torch.linspace(-12, 12, 17).unsqueeze(1).repeat(1, 4)
        torch.testing.assert_close(Rep.SCALE.decode(Rep.SCALE.activate(logits)), Rep.PHYSICAL.activate(logits))
        torch.testing.assert_close(Rep.TANH.activate(logits), logits.tanh())
        self.assertEqual(CompactCNNConfig.from_dict({}).action_representation, Rep.PHYSICAL)

    def test_config_and_weight_protection(self):
        for name in ('v5a_scale', 'v5b_tanh'):
            config = load_training_config(ROOT / f'configs/bc/bc01_{name}_seed42.json')
            with self.assertRaises(ValueError):
                replace(config, active_weight=3.)

    def test_train_selection_resume_and_physical_inference(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        for name in ('v5a_scale', 'v5b_tanh'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                config = load_training_config(ROOT / f'configs/bc/bc01_{name}_seed42.json')
                config = replace(config, models_root=td+'/models', experiments_root=td+'/runs',
                                 device=device, amp=device=='cuda', epochs=1, batch_size=4,
                                 num_workers=0, persistent_workers=False)
                kwargs = dict(max_train_batches=1, max_val_batches=1, enable_ansi=False)
                result = train_bc_model(config, run_id='smoke', **kwargs)
                model, ckpt = load_model_from_checkpoint(result.best_checkpoint_path)
                rep = config.model.action_representation
                self.assertEqual(ckpt['action_contract'], rep.metadata())
                self.assertEqual(ckpt['snapshot_manifest_digest'], V3_DIGEST)
                self.assertEqual(model.count_parameters()['total'], 879844)
                best = result.history[0]
                self.assertAlmostEqual(result.best_val_loss, best['val_loss'], places=5)
                self.assertGreater(best['val_normalized_loss'], best['val_loss'])
                x = torch.randn(2, 3, 126, 224)
                torch.testing.assert_close(model(x), rep.decode(rep.activate(model.forward_raw(x))))
                self.assertTrue((model(x)[:, 0] >= 0).all() and (model(x).abs() <= 1).all())
                manifest = json.loads((Path(config.snapshot_dir)/"snapshot_manifest.json").read_text())
                ids = {r["session_id"] for r in manifest["sessions"]}
                self.assertTrue(ids.isdisjoint({"val_takeoff_landing_01", "val_obstacles_01"}))
                ds = BCDataset(Path(config.snapshot_dir), split="val", manifest=manifest)
                images = torch.stack([ds[i]["image"] for i in range(4)]).to(device)
                targets = torch.stack([ds[i]["target"] for i in range(4)]).to(device)
                model.to(device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device=="cuda"):
                    physical = model(images)
                    official = F.smooth_l1_loss(physical, targets, beta=.1)
                    diagnostic = F.smooth_l1_loss(rep.encode(physical), rep.encode(targets), beta=.1)
                self.assertAlmostEqual(best["val_loss"], official.item(), places=5)
                self.assertAlmostEqual(best["val_normalized_loss"], diagnostic.item(), places=5)
                for locked in ("test", "ood"):
                    with self.assertRaises(HoldoutProtectedError):
                        evaluate_checkpoint(result.best_checkpoint_path, eval_split=locked)
                output = result.experiment_dir
                metrics = evaluate_checkpoint(result.best_checkpoint_path, output_dir=output, device_str=device,
                                              save_worst_frames=False)
                predictions = pq.read_table(output/"predictions.parquet")
                real = torch.tensor(predictions["y_true_throttle"].to_pylist())
                predicted = torch.tensor(predictions["y_pred_throttle"].to_pylist())
                torch.testing.assert_close(real[:4], targets[:, 0].cpu())
                torch.testing.assert_close(predicted[:4], physical[:, 0].cpu(), atol=.001, rtol=.001)
                self.assertAlmostEqual(metrics["full_split"]["BC-01"]["per_axis"]["throttle"]["mae"],
                                       (predicted-real).abs().mean().item(), places=5)
                self.assertIsNotNone(ckpt["loss_contribution_history"][0]["first_finite_head_weight_gradient_l2"])
                variant = "V5-A" if rep == Rep.SCALE else "V5-B"
                with patch.multiple(comparison, MODELS=result.model_dir.parent, EXPERIMENTS=output.parent,
                                    RUNS={variant: "smoke"}, _load_verified_complementary_session=complementary_fixture):
                    destination = Path(td)/"comparison"
                    comparison.compare(destination, device, allow_pending=False)
                    scores = json.loads((destination/"comparison.json").read_text())["populations"]
                    self.assertEqual(scores["complementares_global"][variant]["n_samples"], 16)
                    self.assertEqual(scores["i5_c_controlled_595"][variant]["n_samples"], 595)
                    self.assertEqual(scores["i5_c_controlled_602"][variant]["n_samples"], 602)
                resumed = train_bc_model(replace(config, epochs=2), resume_from=result.last_checkpoint_path, **kwargs)
                self.assertEqual(resumed.epochs_completed, 2)
                self.assertAlmostEqual(resumed.best_val_loss, min(r['val_loss'] for r in resumed.history), places=5)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required for AMP FP16')
    def test_amp_gradient(self):
        for rep in (Rep.TANH, Rep.SCALE):
            linear = torch.nn.Linear(8, 4).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                logits = linear(torch.randn(4, 8, device='cuda'))
                self.assertEqual(logits.dtype, torch.float16)
                loss = F.smooth_l1_loss(rep.activate(logits), rep.encode(torch.rand(4, 4, device='cuda')), beta=.1)
            loss.backward()
            self.assertTrue(torch.isfinite(linear.weight.grad).all())
